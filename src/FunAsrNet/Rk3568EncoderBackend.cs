using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using static FunAsrNet.RknnNative;

namespace FunAsrNet;

/// <summary>RK3568 编码器投影。复用固定大小的 RKNN 工作区，只缓存可精确表示的 F16 权重。</summary>
public sealed unsafe class Rk3568EncoderBackend : IFloatComputeBackend, IReluProjectionBackend, IDisposable
{
    private static readonly int[] Tiles = [8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 176, 192, 208, 224, 240, 256];
    private const long WeightLimit = 512L << 20;
    private static readonly bool UncachedWeights = Environment.GetEnvironmentVariable("FUNASRNET_RKNN_UNCACHED_WEIGHTS") == "1";
    private readonly Dictionary<(int Columns, int Rows), Projection> _plans = [];
    private readonly bool _compensated;
    /// <summary>共享只读的汉字候选投影，未显式加载时为空。</summary>
    internal MandarinDraft? Draft
    {
        get;
    }
    /// <summary>是否为普通话短录音加载了基于声学特征的候选预测层。</summary>
    public bool DraftEnabled => Draft is not null;
    private readonly object _gate = new();
    private bool _disposed;
    private long _runs, _weightBytes;

    /// <summary>核对板型和 RKNN 2.3.2 的 ARM64 ABI，避免跨芯片误用打包权重。</summary>
    /// <param name="compensated">启用额外的 F16 残差投影，提升与 CPU 激活的数值一致性。</param>
    public Rk3568EncoderBackend(bool compensated = true)
    {
        _compensated = compensated;
        if (!OperatingSystem.IsLinux() || RuntimeInformation.ProcessArchitecture != Architecture.Arm64
            || sizeof(MatrixInfo) != 64 || sizeof(MatrixAttribute) != 332 || sizeof(TensorMemory) != 40)
        {
            throw new PlatformNotSupportedException("RK3568 requires Linux ARM64 and the RKNN 2.3.2 ABI.");
        }
        string? compatible = new[] { "/proc/device-tree/compatible", "/sys/firmware/devicetree/base/compatible", "/run/funasrnet-soc-compatible" }.FirstOrDefault(File.Exists);
        if (compatible is null || !File.ReadAllText(compatible).Split('\0').Contains("rockchip,rk3568"))
        {
            throw new PlatformNotSupportedException("Unable to verify RK3568 from the device-tree compatible property.");
        }
        if (Environment.GetEnvironmentVariable("FUNASRNET_RKNN_DRAFT") is { Length: > 0 } path)
        {
            Draft = new MandarinDraft(path);
        }
    }

    /// <summary>服务健康状态中报告的实际后端。</summary>
    public string Name => _compensated ? "rk3568-npu-encoder" : "rk3568-npu-encoder-fp16";
    /// <summary>已成功完成的设备矩阵调用数。</summary>
    public long DeviceRuns => Interlocked.Read(ref _runs);
    /// <summary>已缓存的原生布局权重字节数。</summary>
    public long CachedWeightBytes => Interlocked.Read(ref _weightBytes);

    /// <summary>把编码器投影送到 NPU，其余形状保留原有 CPU 路径。</summary>
    /// <param name="input">连续的 FP32 激活行。</param>
    /// <param name="frames">真实输入行数。</param>
    /// <param name="weight">只读编码器权重。</param>
    /// <param name="bias">累加到 FP32 输出的可选偏置。</param>
    /// <param name="output">调用方的输出缓冲。</param>
    /// <returns>完整写入结果时为真。</returns>
    public bool TryLinear(float[] input, int frames, Weight weight, Weight? bias, float[] output)
    {
        int k = weight.Columns, n = weight.Rows;
        if (frames < 8 || !Supported(weight, bias) || input.LongLength != (long)frames * k || output.LongLength != (long)frames * n)
        {
            return false;
        }
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var plan = Plan(weight);
            nint matrix = plan.GetWeight(weight, ref _weightBytes);
            if (matrix == 0 || (_compensated && !Rk3568Activation.InRange(input)))
            {
                return false;
            }
            for (int row = 0; row < frames; row += Tiles[^1])
            {
                int count = Math.Min(Tiles[^1], frames - row);
                if (!plan.Run(matrix, input.AsSpan(row * k, count * k), count, k, n, bias?.Values, output.AsSpan(row * n, count * n)))
                {
                    return false;
                }
                Interlocked.Increment(ref _runs);
            }
            return true;
        }
    }

    /// <summary>检查矩阵布局和设备支持的编码器通道数。</summary>
    /// <param name="weight">模型矩阵。</param>
    /// <param name="bias">可选偏置。</param>
    private static bool Supported(Weight weight, Weight? bias) =>
        weight.Shape.Length == 2 && !weight.IsTransient && weight.Quantized is null
        && weight.Columns is >= 128 and <= 4096 && weight.Rows is >= 128 and <= 4096
        && weight.Columns % 16 == 0 && weight.Rows % 8 == 0 && (bias is null || bias.Values?.Length == weight.Rows)
        && (weight.Name.StartsWith("audio_encoder.", StringComparison.Ordinal) || weight.Name.StartsWith("audio_adaptor.", StringComparison.Ordinal)
            || weight.Name.StartsWith("audio_draft.", StringComparison.Ordinal));

    /// <summary>在后端锁内取得指定通道数对应的设备工作区。</summary>
    /// <param name="weight">决定设备输入和输出宽度的矩阵。</param>
    private Projection Plan(Weight weight)
    {
        var key = (weight.Columns, weight.Rows);
        if (!_plans.TryGetValue(key, out var plan))
        {
            plan = new Projection(weight.Columns, weight.Rows, _compensated);
            _plans.Add(key, plan);
        }
        return plan;
    }

    /// <summary>在映射缓冲之间完成两层投影的偏置、ReLU 和激活转换。</summary>
    /// <param name="input">第一层连续的有效输入帧。</param>
    /// <param name="frames">有效帧数。</param>
    /// <param name="first">第一层只读权重。</param>
    /// <param name="firstBias">第一层可选偏置。</param>
    /// <param name="second">第二层只读权重。</param>
    /// <param name="secondBias">第二层可选偏置。</param>
    /// <param name="output">两层成功后才写入的结果。</param>
    public bool TryReluProjection(float[] input, int frames, Weight first, Weight? firstBias, Weight second, Weight? secondBias, float[] output)
    {
        if (_compensated || frames < 8 || frames > Tiles[^1] || !Supported(first, firstBias) || !Supported(second, secondBias)
            || first.Rows != second.Columns || input.Length != frames * first.Columns || output.Length != frames * second.Rows)
        {
            return false;
        }
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            var left = Plan(first);
            var right = Plan(second);
            nint firstMatrix = left.GetWeight(first, ref _weightBytes), secondMatrix = right.GetWeight(second, ref _weightBytes);
            if (firstMatrix == 0 || secondMatrix == 0)
            {
                return false;
            }
            left.SelectRows(frames);
            right.SelectRows(frames);
            if (!Rk3568Activation.TryWriteHalf(input, left.Input))
            {
                return false;
            }
            left.Execute(firstMatrix);
            Interlocked.Increment(ref _runs);
            if (!Rk3568Activation.ReluRows(left.Output, firstBias?.Values, right.Input, frames, first.Rows))
            {
                return false;
            }
            right.Execute(secondMatrix);
            Interlocked.Increment(ref _runs);
            right.ReadOutput(frames, second.Rows, secondBias?.Values, output);
            return true;
        }
    }

    /// <summary>本后端仅处理编码器矩阵，卷积由现有内核负责。</summary>
    /// <param name="input">卷积输入。</param>
    /// <param name="weight">卷积核。</param>
    /// <param name="bias">可选偏置。</param>
    /// <param name="node">卷积属性。</param>
    /// <param name="output">返回空引用以使用 CPU。</param>
    public bool TryConvolution(Tensor input, Tensor weight, Tensor? bias, OnnxNode node, out Tensor? output)
    {
        output = null;
        return false;
    }

    /// <summary>等待当前调用结束并释放全部设备内存。</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            foreach (var plan in _plans.Values)
            {
                plan.Dispose();
            }
            _plans.Clear();
            Interlocked.Exchange(ref _weightBytes, 0);
            _disposed = true;
        }
    }

    /// <summary>共享同一内外通道数的固定行块和按权重对象索引的设备缓存。</summary>
    private sealed class Projection : IDisposable
    {
        internal ulong Context;
        private readonly MatrixAttributes[] _attributes = new MatrixAttributes[Tiles.Length];
        private readonly MatrixShape[] _shapes = new MatrixShape[Tiles.Length];
        private int _current = -1;
        private readonly nint[] _inputs = new nint[Tiles.Length], _outputs = new nint[Tiles.Length];
        private readonly Dictionary<Weight, nint> _weights = [];
        private readonly bool _compensated;

        /// <summary>一次分配输入和输出，两个 FP16 分量沿行维批处理。</summary>
        /// <param name="k">输入通道数。</param>
        /// <param name="n">输出通道数。</param>
        /// <param name="compensated">是否为残差分量分配额外的矩阵行。</param>
        internal Projection(int k, int n, bool compensated)
        {
            _compensated = compensated;
            int components = compensated ? 2 : 1;
            var info = new MatrixInfo { Type = 1, BLayout = 1 };
            try
            {
                for (int i = 0; i < Tiles.Length; i++)
                {
                    _shapes[i] = new MatrixShape { M = components * Tiles[i], K = k, N = n };
                }
                fixed (MatrixShape* shapes = _shapes)
                fixed (MatrixAttributes* attributes = _attributes)
                {
                    Success(rknn_matmul_create_dynamic_shape(out Context, ref info, Tiles.Length, shapes, attributes), "create dynamic encoder projection");
                }
                for (int i = 0; i < Tiles.Length; i++)
                {
                    ref var attr = ref _attributes[i];
                    if (attr.A.Size != components * Tiles[i] * k * sizeof(Half) || attr.B.Size != k * n * sizeof(Half)
                        || attr.C.Size != components * Tiles[i] * n * sizeof(float))
                    {
                        throw new InvalidDataException("Unsupported RK3568 native matrix strides.");
                    }
                }
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        /// <summary>分配当前设备上下文的映射内存并验证地址。</summary>
        /// <param name="bytes">运行库报告的缓冲字节数。</param>
        /// <param name="uncached">仅为常驻权重请求非缓存映射。</param>
        private nint Allocate(uint bytes, bool uncached = false)
        {
            const ulong nonCacheable = 2;
            nint memory = uncached ? rknn_create_mem2(Context, bytes, nonCacheable) : rknn_create_mem(Context, bytes);
            if (memory == 0)
            {
                throw new OutOfMemoryException($"RKNN could not allocate {bytes} bytes.");
            }
            if (((TensorMemory*)memory)->Address == 0 || ((TensorMemory*)memory)->Size < bytes)
            {
                _ = rknn_destroy_mem(Context, memory);
                throw new InvalidDataException("Invalid RKNN memory mapping.");
            }
            return memory;
        }

        /// <summary>按芯片原生八行、十六列小块打包，只接受无损的权重转换。</summary>
        /// <param name="weight">来自当前模型的只读权重。</param>
        /// <param name="cachedBytes">后端全部形状的权重缓存用量。</param>
        internal nint GetWeight(Weight weight, ref long cachedBytes)
        {
            if (_weights.TryGetValue(weight, out nint cached))
            {
                return cached;
            }
            uint bytes = _attributes[0].B.Size;
            if (cachedBytes + bytes > WeightLimit)
            {
                return 0;
            }
            nint memory = Allocate(bytes, UncachedWeights);
            try
            {
                Half* packed = (Half*)((TensorMemory*)memory)->Address;
                int k = weight.Columns;
                var rows = new float[8 * k];
                for (int channel = 0; channel < weight.Rows; channel += 8)
                {
                    for (int lane = 0; lane < 8; lane++)
                    {
                        weight.CopyRow(channel + lane, rows.AsSpan(lane * k, k));
                    }
                    for (int col = 0; col < k; col += 16)
                    {
                        for (int lane = 0; lane < 8; lane++)
                        {
                            int offset = channel * k + col * 8 + lane * 16;
                            if (!Rk3568Activation.TryWriteWeight(rows.AsSpan(lane * k + col, 16), new Span<Half>(packed + offset, 16)))
                            {
                                _weights.Add(weight, 0);
                                return 0;
                            }
                        }
                    }
                }
                if (!UncachedWeights)
                {
                    Success(rknn_mem_sync(Context, memory, 1), "upload encoder weight");
                }
                _weights.Add(weight, memory);
                Interlocked.Add(ref cachedBytes, bytes);
                cached = memory;
                memory = 0;
                return cached;
            }
            finally
            {
                if (memory != 0)
                {
                    _ = rknn_destroy_mem(Context, memory);
                }
            }
        }

        /// <summary>同时运行高位和残差投影，以 FP32 合并并累加偏置。</summary>
        /// <param name="matrix">已打包并映射的原生布局权重。</param>
        /// <param name="input">当前时间块的连续激活。</param>
        /// <param name="rows">有效行数。</param>
        /// <param name="k">输入通道数。</param>
        /// <param name="n">输出通道数。</param>
        /// <param name="bias">每个输出通道的偏置。</param>
        /// <param name="output">当前块有效行的目的存储。</param>
        internal bool Run(nint matrix, ReadOnlySpan<float> input, int rows, int k, int n, float[]? bias, Span<float> output)
        {
            int tile = SelectRows(rows);
            if (_compensated)
            {
                Rk3568Activation.WriteRows(input, Input, tile * k);
            }
            else if (!Rk3568Activation.TryWriteHalf(input, Input))
            {
                return false;
            }
            Execute(matrix);
            ReadOutput(rows, n, bias, output);
            return true;
        }

        /// <summary>当前设备形状的可写 FP16 输入。</summary>
        internal Span<Half> Input => new((void*)((TensorMemory*)_inputs[_current])->Address, checked((int)_attributes[_current].A.Size / sizeof(Half)));

        /// <summary>完成设备到主机同步的 FP32 输出。</summary>
        internal ReadOnlySpan<float> Output => new((void*)((TensorMemory*)_outputs[_current])->Address, checked((int)_attributes[_current].C.Size / sizeof(float)));

        /// <summary>选择容纳当前帧数的最小设备矩阵。</summary>
        /// <param name="rows">有效帧数。</param>
        internal int SelectRows(int rows)
        {
            int slot = Array.BinarySearch(Tiles, rows);
            if (slot < 0)
            {
                slot = ~slot;
            }
            ref var attr = ref _attributes[slot];
            int tile = Tiles[slot];
            if (_current != slot)
            {
                if (_inputs[slot] == 0)
                {
                    _inputs[slot] = Allocate(attr.A.Size);
                }
                if (_outputs[slot] == 0)
                {
                    _outputs[slot] = Allocate(attr.C.Size);
                }
                Success(rknn_matmul_set_dynamic_shape(Context, ref _shapes[slot]), "select encoder row count");
                Success(rknn_matmul_set_io_mem(Context, _outputs[slot], ref attr.C), "bind encoder output");
                _current = slot;
            }
            return tile;
        }

        /// <summary>同步已准备好的激活，并执行一次设备矩阵乘法。</summary>
        /// <param name="matrix">已经转换为设备布局的权重。</param>
        internal void Execute(nint matrix)
        {
            int slot = _current;
            ref var attr = ref _attributes[slot];
            Success(rknn_matmul_set_io_mem(Context, matrix, ref attr.B), "bind encoder weight");
            Success(rknn_mem_sync(Context, _inputs[slot], 1), "upload encoder activation");
            Success(rknn_matmul_set_io_mem(Context, _inputs[slot], ref attr.A), "prepare encoder input");
            Success(rknn_matmul_run(Context), "execute encoder projection");
            Success(rknn_mem_sync(Context, _outputs[slot], 2), "download encoder projection");
        }

        /// <summary>把有效的结果行和偏置写入调用方缓冲。</summary>
        /// <param name="rows">有效帧数。</param>
        /// <param name="n">输出通道数。</param>
        /// <param name="bias">可选的通道偏置。</param>
        /// <param name="output">行主序结果。</param>
        internal void ReadOutput(int rows, int n, float[]? bias, Span<float> output)
        {
            int tile = Tiles[_current];
            ref float high = ref MemoryMarshal.GetReference(Output);
            ref float target = ref MemoryMarshal.GetReference(output);
            for (int row = 0; row < rows; row++)
            {
                for (int col = 0; col < n; col += 4)
                {
                    nuint at = (nuint)(row * n + col);
                    var result = Vector128.LoadUnsafe(ref high, at);
                    if (_compensated)
                    {
                        result += Vector128.LoadUnsafe(ref high, at + (nuint)(tile * n)) * (1f / Rk3568Activation.Scale);
                    }
                    if (bias is not null)
                    {
                        result += Vector128.LoadUnsafe(ref bias[0], (nuint)col);
                    }
                    result.StoreUnsafe(ref target, at);
                }
            }
        }

        /// <summary>先释放设备内存，然后销毁拥有这些映射的上下文。</summary>
        public void Dispose()
        {
            if (Context == 0)
            {
                return;
            }
            foreach (nint buffer in _weights.Values)
            {
                if (buffer != 0)
                {
                    _ = rknn_destroy_mem(Context, buffer);
                }
            }
            foreach (nint buffer in _outputs)
            {
                if (buffer != 0)
                {
                    _ = rknn_destroy_mem(Context, buffer);
                }
            }
            foreach (nint buffer in _inputs)
            {
                if (buffer != 0)
                {
                    _ = rknn_destroy_mem(Context, buffer);
                }
            }
            _ = rknn_matmul_destroy(Context);
            Context = 0;
        }
    }
}
