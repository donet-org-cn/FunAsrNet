using System.Buffers;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace FunAsrNet;

/// <summary>共享 RKNN 设备的 MeloTTS 波形生成卷积，使用独立的权重和工作区。</summary>
public sealed unsafe partial class Rk3568EncoderBackend
{
    // 同一卷积核的独立执行与融合执行必须使用相同的矩阵形状和布局。
    private static readonly int[] MeloTiles = [32, 48, 64, 80, 96, 112, 128, 160, 192, 224, 256];
    private static readonly int[] LargeChannelTiles = [128, 192, 256, 384, 512, 640, 704];
    private static readonly int[] LongTiles = [128, 256, 512, 768, 1024];
    private static readonly int[] WideTiles = [512, 1024, 2048];
    private static readonly int[] NarrowTiles = [1024, 2048, 4096, 8192];
    private readonly Dictionary<(int K, int N, int MaxRows, bool Native), Projection> _meloPlans = [];
    private Dictionary<Tensor, Weight?>? _meloWeights;
    private long _meloRuns, _meloBytes;
    private TensorMath? _meloMath;
    private ProjectionWorker? _meloWorker;

    /// <summary>合成专用的设备提交数，不计入识别的投影计数。</summary>
    internal long MeloRuns => Interlocked.Read(ref _meloRuns);
    /// <summary>设备上的合成卷积权重缓存字节数。</summary>
    internal long MeloBytes => Interlocked.Read(ref _meloBytes);

    /// <summary>只允许固定模型的常量卷积使用 FP16，保留原始 FP32 张量供回退。</summary>
    /// <param name="model">已由合成前端校验的模型。</param>
    /// <param name="threads">主机布局转换的线程数。</param>
    internal void EnableMelo(OnnxModel model, int threads)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (IsRk3588 || _compensated || _meloWeights is not null || model.Metadata.GetValueOrDefault("model_type") != "melo-vits")
            {
                throw new InvalidOperationException("需要独立的 MeloTTS 模型和 RK3568 FP16 模式。");
            }
            _meloMath = new TensorMath(Math.Min(threads, 2)) { ShortWait = true };
            _meloWeights = new(ReferenceEqualityComparer.Instance);
            foreach (var node in model.Nodes)
            {
                // 文本、音素和时长预测保持原精度，避免舍入改变音频长度。
                if ((node.Op is "Conv" or "ConvTranspose") && node.Inputs.Length >= 2
                    && (node.Name.StartsWith("/dec/", StringComparison.Ordinal) || node.Name.StartsWith("/flow/", StringComparison.Ordinal))
                    && model.Constants.TryGetValue(node.Inputs[1], out var weight))
                {
                    _meloWeights.TryAdd(weight, null);
                }
            }
        }
    }

    /// <summary>卷积权重从输出、输入、抽头转成输出、抽头、输入。只转换一次。</summary>
    /// <param name="tensor">常量卷积核。</param>
    internal static Weight MeloKernel(Tensor tensor)
    {
        int n = tensor.Shape[0], channels = tensor.Shape[1], taps = tensor.Shape[2];
        var data = new float[tensor.Count];
        for (int o = 0; o < n; ++o)
        {
            for (int c = 0; c < channels; ++c)
            {
                for (int t = 0; t < taps; ++t)
                {
                    data[(o * taps + t) * channels + c] = tensor.Data[(o * channels + c) * taps + t];
                }
            }
        }
        return new Weight("melo.conv", [channels * taps, n]) { Values = data };
    }

    /// <summary>把 NCL 的相邻采样行转成时间主序后只做一次半精度转换，补零区域由调用者提供。</summary>
    /// <param name="source">输入张量。</param>
    /// <param name="target">连续时间行。</param>
    /// <param name="math">线程组。</param>
    private static bool PackMeloInput(Tensor source, Half[] target, TensorMath math)
    {
        int c = source.Shape[1], length = source.Shape[2];
        int bad = 0;
        math.For((length + 127) / 128, block =>
        {
            int start = block * 128, end = Math.Min(length, start + 128);
            float[] buffer = ArrayPool<float>.Shared.Rent(128 * c);
            try
            {
                for (int col = 0; col < c; col += 4)
                {
                    int t = start;
                    for (; t <= end - 4; t += 4)
                    {
                        int pos = col * length + t;
                        TensorMath.StoreTransposed(
                            Vector128.LoadUnsafe(ref source.Data[pos]),
                            Vector128.LoadUnsafe(ref source.Data[pos + length]),
                            Vector128.LoadUnsafe(ref source.Data[pos + length * 2]),
                            Vector128.LoadUnsafe(ref source.Data[pos + length * 3]),
                            buffer, (t - start) * c + col, c);
                    }
                    for (; t < end; t++)
                    {
                        for (int lane = 0; lane < 4; ++lane)
                        {
                            buffer[(t - start) * c + col + lane] = source.Data[(col + lane) * length + t];
                        }
                    }
                }
                int count = (end - start) * c;
                if (!Rk3568Activation.TryWriteHalf(buffer.AsSpan(0, count), target.AsSpan(start * c, count)))
                {
                    Interlocked.Exchange(ref bad, 1);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(buffer);
            }
        });
        return bad == 0;
    }

    /// <summary>用连续时间行填充一个设备块，边界外的抽头及末尾无效行填零。</summary>
    /// <param name="x">时间主序激活。</param>
    /// <param name="input">设备映射区。</param>
    /// <param name="offset">当前块第一帧。</param>
    /// <param name="rows">实际输出行数。</param>
    /// <param name="c">输入通道数。</param>
    /// <param name="taps">抽头数。</param>
    /// <param name="dilation">抽头间距。</param>
    /// <param name="pad">左填充长度。</param>
    internal static void MeloWindow(ReadOnlySpan<Half> x, Span<Half> input, int offset, int rows, int c, int taps, int dilation, int pad)
    {
        int k = c * taps;
        for (int i = 0; i < rows; ++i)
        {
            int start = (offset + i - pad) * c;
            var row = input.Slice(i * k, k);
            if (dilation == 1 && start >= 0 && start <= x.Length - k)
            {
                x.Slice(start, k).CopyTo(row);
                continue;
            }
            for (int t = 0; t < taps; ++t)
            {
                int from = start + t * dilation * c;
                var dest = row.Slice(t * c, c);
                if ((uint)from < (uint)x.Length)
                {
                    x.Slice(from, c).CopyTo(dest);
                }
                else
                {
                    dest.Clear();
                }
            }
        }
        input[(rows * k)..].Clear();
    }

    /// <summary>读回行主序输出，融合偏置相加和时间转置。</summary>
    /// <param name="source">设备上的 FP32 结果。</param>
    /// <param name="offset">当前时间块的起点。</param>
    /// <param name="rows">有效输出时间行数。</param>
    /// <param name="bias">原精度偏置。</param>
    /// <param name="output">按通道存储的输出。</param>
    private static void ReadMelo(ReadOnlySpan<float> source, int offset, int rows, float[]? bias, Tensor output)
    {
        int n = output.Shape[1], length = output.Shape[2];
        for (int col = 0; col < n; col += 4)
        {
            var add = bias is null ? Vector128<float>.Zero : Vector128.LoadUnsafe(ref bias[col]);
            int t = 0;
            for (; t <= rows - 4; t += 4)
            {
                int pos = t * n + col;
                TensorMath.StoreTransposed(
                    Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(source[pos..])) + add,
                    Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(source[(pos + n)..])) + add,
                    Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(source[(pos + 2 * n)..])) + add,
                    Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(source[(pos + 3 * n)..])) + add,
                    output.Data, col * length + offset + t, length);
            }
            for (; t < rows; t++)
            {
                for (int lane = 0; lane < 4; ++lane)
                {
                    output.Data[(col + lane) * length + offset + t] = source[t * n + col + lane] + (bias?[col + lane] ?? 0);
                }
            }
        }
    }

    /// <summary>将四个相邻声道交错。设备原生布局的同一组在时间轴上连续。</summary>
    /// <param name="source">按声道存放的张量。</param>
    /// <param name="target">按四声道分组的 FP16 缓冲。</param>
    /// <param name="math">负责转换的工作线程。</param>
    /// <param name="alpha">若给定，在转换前按模型的负数系数完成激活。</param>
    internal static bool PackMeloNative(Tensor source, Half[] target, TensorMath math, float? alpha = null)
    {
        int channels = source.Shape[1], length = source.Shape[2];
        int bad = 0;
        math.For(channels / 4, group =>
        {
            int pos = group * 4 * length;
            float[] temp = ArrayPool<float>.Shared.Rent(2048);
            try
            {
                for (int row = 0; row < length; row += 512)
                {
                    int count = Math.Min(512, length - row);
                    int i = 0;
                    if (System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported)
                    {
                        fixed (float* buf = temp)
                        {
                            for (; i <= count - 4; i += 4)
                            {
                                int at = pos + row + i;
                                System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.StoreVectorAndZip(buf + i * 4, (
                                    Vector128.LoadUnsafe(ref source.Data[at]),
                                    Vector128.LoadUnsafe(ref source.Data[at + length]),
                                    Vector128.LoadUnsafe(ref source.Data[at + 2 * length]),
                                    Vector128.LoadUnsafe(ref source.Data[at + 3 * length])));
                            }
                        }
                    }
                    for (; i < count; i++)
                    {
                        for (int lane = 0; lane < 4; ++lane)
                        {
                            temp[i * 4 + lane] = source.Data[pos + lane * length + row + i];
                        }
                    }
                    if (alpha is { } scale)
                    {
                        var values = temp.AsSpan(0, count * 4);
                        TensorOps.LeakyReluBlock(values, values, scale);
                    }
                    if (!Rk3568Activation.TryWriteHalf(temp.AsSpan(0, count * 4), target.AsSpan(pos + row * 4, count * 4)))
                    {
                        Interlocked.Exchange(ref bad, 1);
                        break;
                    }
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(temp);
            }
        });
        return bad == 0;
    }

    /// <summary>按设备原生布局展开一个四声道组。仅清空越界及末块的无效采样。</summary>
    /// <param name="source">交错的四声道音频特征。</param>
    /// <param name="target">一个抽头的设备工作区。</param>
    /// <param name="start">窗口的首个时间点，可位于有效范围之前。</param>
    /// <param name="rows">当前设备块的有效输出行数。</param>
    internal static void CopyMeloGroup(ReadOnlySpan<Half> source, Span<Half> target, int start, int rows)
    {
        int left = Math.Clamp(-start, 0, rows);
        int right = Math.Clamp(source.Length / 4 - start, left, rows);
        target[..(left * 4)].Clear();
        if (right > left)
        {
            source.Slice((start + left) * 4, (right - left) * 4).CopyTo(target[(left * 4)..]);
        }
        target[(right * 4)..].Clear();
    }

    /// <summary>从设备原生布局读出四点并转置到通道连续的张量。</summary>
    /// <param name="source">按时间交错的四声道设备输出。</param>
    /// <param name="offset">本块的时间起点。</param>
    /// <param name="rows">有效采样数。</param>
    /// <param name="bias">卷积偏置。</param>
    /// <param name="output">连续的主机输出。</param>
    /// <param name="col">这一组的第一个通道。</param>
    /// <param name="skip">可选的同形状原精度残差。</param>
    private static void ReadMeloNative(ReadOnlySpan<float> source, int offset, int rows, float[]? bias, Tensor output, int col, float[]? skip)
    {
        int length = output.Shape[2];
        var add = bias is null ? Vector128<float>.Zero : Vector128.LoadUnsafe(ref bias[col]);
        int t = 0;
        fixed (float* ptr = source)
        {
            for (; t <= rows - 4; t += 4)
            {
                var (a, b, c, d) = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.Load4xVector128AndUnzip(ptr + t * 4);
                int at = col * length + offset + t;
                a += Vector128.Create(add.GetElement(0));
                b += Vector128.Create(add.GetElement(1));
                c += Vector128.Create(add.GetElement(2));
                d += Vector128.Create(add.GetElement(3));
                if (skip is not null)
                {
                    a += Vector128.LoadUnsafe(ref skip[at]);
                    b += Vector128.LoadUnsafe(ref skip[at + length]);
                    c += Vector128.LoadUnsafe(ref skip[at + 2 * length]);
                    d += Vector128.LoadUnsafe(ref skip[at + 3 * length]);
                }
                a.StoreUnsafe(ref output.Data[at]);
                b.StoreUnsafe(ref output.Data[at + length]);
                c.StoreUnsafe(ref output.Data[at + 2 * length]);
                d.StoreUnsafe(ref output.Data[at + 3 * length]);
            }
        }
        for (; t < rows; t++)
        {
            for (int lane = 0; lane < 4; ++lane)
            {
                int to = (col + lane) * length + offset + t;
                float v = source[t * 4 + lane] + (bias?[col + lane] ?? 0);
                output.Data[to] = skip is null ? v : v + skip[to];
            }
        }
    }

    /// <summary>把交错后的连续特征窗口直接复制到 RKNN，省去运行库的输入输出重排。</summary>
    /// <param name="plan">已选择行数的设备矩阵上下文。</param>
    /// <param name="matrix">已上传的设备权重。</param>
    /// <param name="input">原始输入张量。</param>
    /// <param name="packed">按四通道分组的半精度输入。</param>
    /// <param name="bias">按通道排列的偏置。</param>
    /// <param name="output">保存最终结果的张量。</param>
    /// <param name="taps">卷积核抽头数。</param>
    /// <param name="dilation">相邻抽头的时间间隔。</param>
    /// <param name="pad">时间轴左侧补零长度。</param>
    /// <param name="capacity">设备支持的最大行数。</param>
    /// <param name="intermediate">融合时存放第一层激活的缓冲区。</param>
    /// <param name="alpha">负值的激活缩放系数。</param>
    /// <param name="skip">与输出同形状的残差。</param>
    /// <param name="phases">同一行同时生成四个相邻采样点。</param>
    /// <param name="split">将第一层激活按时间相位保存。</param>
    private bool ConvolveNative(Projection plan, nint matrix, Tensor input, Half[] packed, Tensor? bias, Tensor output, int taps, int dilation, int pad, int capacity,
        Half[]? intermediate = null, float alpha = 0, float[]? skip = null, bool phases = false, bool split = false)
    {
        int length = input.Shape[2], channels = input.Shape[1], frames = output.Shape[2] / (phases ? 4 : 1);
        int bad = 0;
        int blocks = frames / capacity;
        if (blocks > 0 && frames % capacity >= capacity * 7 / 8)
        {
            blocks++;
        }
        // 块间轮换两组缓冲。后台只接触已提交的一组，主机只读写另外一组。
        if (blocks >= 2)
        {
            _meloWorker ??= new ProjectionWorker();
            plan.SelectRows(capacity);
            plan.PrepareSecond();
            Fill(0, capacity, capacity, false);
            for (int block = 0; block < blocks; ++block)
            {
                bool other = (block & 1) != 0;
                _meloWorker.Submit(plan, matrix, other);
                try
                {
                    if (block > 0)
                    {
                        Read((block - 1) * capacity, capacity, capacity, !other);
                    }
                    if (block + 1 < blocks)
                    {
                        Fill((block + 1) * capacity, Math.Min(capacity, frames - (block + 1) * capacity), capacity, !other);
                    }
                }
                finally
                {
                    _meloWorker.Wait();
                }
                Interlocked.Increment(ref _meloRuns);
            }
            Read((blocks - 1) * capacity, Math.Min(capacity, frames - (blocks - 1) * capacity), capacity, (blocks & 1) == 0);
        }
        for (int start = blocks >= 2 ? blocks * capacity : 0; start < frames; start += capacity)
        {
            int count = Math.Min(frames - start, capacity);
            int tile = plan.SelectRows(count);
            Fill(start, count, tile, false);
            plan.Execute(matrix);
            Interlocked.Increment(ref _meloRuns);
            Read(start, count, tile, false);
        }
        return bad == 0;

        // <summary>填充本块需要的所有抽头。</summary>
        // <param name="start">当前块在时间轴上的起点。</param>
        // <param name="count">块内有效行数。</param>
        // <param name="tile">包含补零行的设备块长度。</param>
        // <param name="other">是否选用第二组映射。</param>
        void Fill(int start, int count, int tile, bool other)
        {
            _meloMath!.For(channels / 4, group =>
            {
                var source = packed.AsSpan(group * length * 4, length * 4);
                var dest = other ? plan.OtherInput : plan.Input;
                for (int t = 0; t < taps; t++)
                {
                    int pos = (t * channels + group * 4) * tile;
                    if (phases)
                    {
                        int at = t - pad;
                        CopyMeloGroup(source.Slice((at & 3) * length, length), dest.Slice(pos, tile * 4), start + (at >> 2), count);
                    }
                    else
                    {
                        CopyMeloGroup(source, dest.Slice(pos, tile * 4), start + t * dilation - pad, count);
                    }
                }
            });
        }

        // <summary>读取本块的激活或最终值。</summary>
        // <param name="start">当前块在时间轴上的起点。</param>
        // <param name="count">块内有效行数。</param>
        // <param name="tile">包含补零行的设备块长度。</param>
        // <param name="other">是否选用第二组映射。</param>
        void Read(int start, int count, int tile, bool other)
        {
            if (phases)
            {
                _meloMath!.For(channels, channel =>
                {
                    int pos = channel * length + start * 4;
                    var values = other ? plan.OtherOutput : plan.Output;
                    ReadMeloPhase(values[(channel * tile * 4)..], bias!.Data[channel], skip!.AsSpan(pos, count * 4), output.Data.AsSpan(pos, count * 4));
                });
                return;
            }
            _meloMath!.For(output.Shape[1] / 4, group =>
            {
                var source = (other ? plan.OtherOutput : plan.Output)[(group * tile * 4)..];
                if (intermediate is null)
                {
                    ReadMeloNative(source, start, count, bias?.Data, output, group * 4, skip);
                }
                else if (!ActivateMelo(source, split ? intermediate.AsSpan(group * length * 4 + start, length * 3 + count) : intermediate.AsSpan((group * length + start) * 4, count * 4),
                    bias!.Data.AsSpan(group * 4), alpha, split ? length : 0))
                {
                    Interlocked.Exchange(ref bad, 1);
                }
            });
        }
    }

    /// <summary>保持残差块在单算子与融合路径中的设备映射一致。</summary>
    /// <param name="channels">残差块通道数。</param>
    private static int[] ResidualTiles(int channels) => channels switch
    {
        16 => NarrowTiles,
        <= 64 => WideTiles,
        256 => LargeChannelTiles,
        _ => LongTiles
    };

    /// <summary>同一形状的所有卷积层共享输入输出映射，区分原生与行主序布局。</summary>
    /// <param name="k">展开后的输入宽度。</param>
    /// <param name="n">输出通道数。</param>
    /// <param name="tiles">从小到大排列的可选行数。</param>
    /// <param name="native">是否使用四通道交错布局。</param>
    private Projection MeloPlan(int k, int n, int[] tiles, bool native)
    {
        var key = (k, n, tiles[^1], native);
        if (!_meloPlans.TryGetValue(key, out var plan))
        {
            _meloPlans.Add(key, plan = new Projection(k, n, false, tiles, native));
        }
        return plan;
    }

    /// <summary>仅首次访问构建打包权重，后续调用复用设备侧矩阵。</summary>
    /// <param name="plan">已选择行数的设备矩阵上下文。</param>
    /// <param name="kernel">模型的只读常量卷积核。</param>
    private nint MeloMatrix(Projection plan, Tensor kernel)
    {
        var weight = _meloWeights![kernel] ?? MeloKernel(kernel);
        nint matrix = plan.GetWeight(weight, ref _meloBytes, roundMelo: true);
        if (matrix != 0)
        {
            _meloWeights[kernel] = weight;
            weight.Values = null;
        }
        return matrix;
    }

    /// <summary>分块提交合成卷积，常量与设备绑定均受同一把锁保护。</summary>
    /// <param name="input">单批次 NCL 激活。</param>
    /// <param name="kernel">共享模型中的卷积权重。</param>
    /// <param name="bias">可选偏置。</param>
    /// <param name="node">步幅、膨胀和填充选项。</param>
    /// <param name="output">只有成功时才返回结果。</param>
    private bool TryMeloConvolution(Tensor input, Tensor kernel, Tensor? bias, OnnxNode node, out Tensor? output)
    {
        output = null;
        if (input.Rank != 3 || kernel.Rank != 3 || input.Shape[0] != 1 || input.Shape[1] != kernel.Shape[1]
            || node.Int("group", 1) != 1 || node.Ints("strides", [1])[0] != 1)
        {
            return false;
        }
        int c = input.Shape[1], length = input.Shape[2], n = kernel.Shape[0], taps = kernel.Shape[2], k = c * taps;
        int dilation = node.Ints("dilations", [1])[0];
        var pads = node.Ints("pads", [0, 0]);
        int frames = length + pads[0] + pads[1] - (taps - 1) * dilation;
        if (n is < 16 or > 1024 || n % 8 != 0 || c <= 0 || c % 16 != 0 || k is < 48 or > 4096
            || (long)c * taps != k || n * k != kernel.Count || length <= 0 || (long)c * length != input.Count
            || frames < 32 || (long)frames * n * k < 8000000 || bias is not null && bias.Count != n)
        {
            return false;
        }
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_meloWeights!.ContainsKey(kernel))
            {
                return false;
            }
            bool native = c == n && n <= 256;
            int[] tiles = c == n && n <= 256 ? ResidualTiles(c) : MeloTiles;
            var plan = MeloPlan(k, n, tiles, native);
            nint matrix = MeloMatrix(plan, kernel);
            if (matrix == 0)
            {
                return false;
            }
            Half[] packed = ArrayPool<Half>.Shared.Rent(input.Count);
            try
            {
                if (!(native ? PackMeloNative(input, packed, _meloMath!) : PackMeloInput(input, packed, _meloMath!)))
                {
                    return false;
                }
                var result = Tensor.ForOverwrite([1, n, frames]);
                output = result;
                if (native)
                {
                    ConvolveNative(plan, matrix, input, packed, bias, result, taps, dilation, pads[0], tiles[^1]);
                    return true;
                }
                for (int offset = 0; offset < frames; offset += tiles[^1])
                {
                    int count = Math.Min(frames - offset, tiles[^1]);
                    plan.SelectRows(count);
                    int start = offset;
                    int blocks = (count + 63) / 64;
                    _meloMath!.For(blocks, block =>
                    {
                        int row = block * 64;
                        int size = Math.Min(64, count - row);
                        var buffer = plan.Input[(row * k)..];
                        MeloWindow(packed.AsSpan(0, input.Count), block == blocks - 1 ? buffer : buffer[..(size * k)],
                            start + row, size, c, taps, dilation, pads[0]);
                    });
                    plan.Execute(matrix);
                    Interlocked.Increment(ref _meloRuns);
                    _meloMath.For(blocks, block =>
                    {
                        int row = block * 64;
                        ReadMelo(plan.Output[(row * n)..], start + row, Math.Min(64, count - row), bias?.Data, result);
                    });
                }
                return true;
            }
            finally
            {
                ArrayPool<Half>.Shared.Return(packed);
            }
        }
    }
}
