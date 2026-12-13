using System.Buffers;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace FunAsrNet;

/// <summary>将 MeloTTS 上采样转置卷积映射为设备矩阵乘法。</summary>
public sealed unsafe partial class Rk3568EncoderBackend
{
    /// <summary>将上采样卷积的抽头展平为输出列。</summary>
    /// <param name="kernel">形状为输入通道、输出通道、抽头的常量。</param>
    internal static Weight UpsampleKernel(Tensor kernel)
    {
        int channels = kernel.Shape[0], columns = kernel.Shape[1] * kernel.Shape[2];
        var data = new float[kernel.Count];
        for (int i = 0; i < channels; ++i)
        {
            for (int j = 0; j < columns; ++j)
            {
                data[j * channels + i] = kernel.Data[i * columns + j];
            }
        }
        return new Weight("melo.up", [channels, columns]) { Values = data };
    }

    /// <summary>按通道累加设备的原生四列分组，逐输入点保持重叠区的累加顺序。</summary>
    /// <param name="source">当前通道按每四个抽头一组的设备输出。</param>
    /// <param name="tile">设备块的完整行数。</param>
    /// <param name="offset">本块首个输入点。</param>
    /// <param name="count">有效输入点数。</param>
    /// <param name="taps">卷积核的抽头数。</param>
    /// <param name="dest">已填充偏置的单通道输出。</param>
    internal static void AddMeloUpsample(ReadOnlySpan<float> source, int tile, int offset, int count, int taps, Span<float> dest)
    {
        int stride = taps == 16 ? 8 : 2;
        if (taps is not (8 or 16) || count < 0 || tile < count || offset < 0 || offset > dest.Length / stride - count
            || (long)taps * tile > source.Length)
        {
            throw new ArgumentException("上采样块超出输入或输出边界。");
        }
        ref float raw = ref MemoryMarshal.GetReference(source);
        ref float output = ref MemoryMarshal.GetReference(dest);
        for (int t = 0; t < count; ++t)
        {
            int pos = (offset + t) * stride - (taps - stride) / 2;
            if (pos < 0 || pos + taps > dest.Length)
            {
                for (int j = Math.Max(0, -pos); j < Math.Min(taps, dest.Length - pos); ++j)
                {
                    dest[pos + j] += source[(j / 4 * tile + t) * 4 + j % 4];
                }
                continue;
            }
            for (int j = 0; j < taps; j += 4)
            {
                var result = Vector128.LoadUnsafe(ref raw, (nuint)(j * tile + t * 4)) + Vector128.LoadUnsafe(ref output, (nuint)(pos + j));
                result.StoreUnsafe(ref output, (nuint)(pos + j));
            }
        }
    }

    /// <summary>加速 MeloTTS 前三层转置卷积，短小卷积保留 CPU 实现。</summary>
    /// <param name="input">语音特征。</param>
    /// <param name="kernel">模型常量。</param>
    /// <param name="bias">可选偏置。</param>
    /// <param name="output">上采样后的张量。</param>
    internal bool TryMeloUpsample(Tensor input, Tensor kernel, Tensor? bias, out Tensor? output)
    {
        output = null;
        if (input.Rank != 3 || kernel.Rank != 3 || input.Shape[0] != 1)
        {
            return false;
        }
        int c = input.Shape[1], frames = input.Shape[2], n = kernel.Shape[1], taps = kernel.Shape[2];
        int stride = taps == 16 ? 8 : 2;
        if (_meloWeights is null || kernel.Shape[0] != c || (c, taps) is not ((256, 16) or (512, 16) or (128, 8))
            || n != c / 2 || frames < 32 || (long)c * frames != input.Count || c * n * taps != kernel.Count
            || bias is not null && bias.Count != n)
        {
            return false;
        }
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (!_meloWeights.TryGetValue(kernel, out var weight))
            {
                return false;
            }
            int[] tiles = taps == 8 ? LongTiles : MeloTiles;
            var plan = MeloPlan(c, n * taps, tiles, true);
            weight ??= UpsampleKernel(kernel);
            nint matrix = plan.GetWeight(weight, ref _meloBytes, roundMelo: true);
            if (matrix == 0)
            {
                return false;
            }
            _meloWeights[kernel] = weight;
            weight.Values = null;
            Half[] packed = ArrayPool<Half>.Shared.Rent(input.Count);
            try
            {
                if (!PackMeloNative(input, packed, _meloMath!))
                {
                    return false;
                }
                int length = checked(frames * stride);
                var result = Tensor.ForOverwrite([1, n, length]);
                output = result;
                for (int i = 0; i < n; ++i)
                {
                    output.Data.AsSpan(i * length, length).Fill(bias?.Data[i] ?? 0);
                }
                for (int offset = 0; offset < frames; offset += tiles[^1])
                {
                    int count = Math.Min(frames - offset, tiles[^1]);
                    int tile = plan.SelectRows(count);
                    for (int i = 0; i < c; i += 4)
                    {
                        CopyMeloGroup(packed.AsSpan(i * frames, frames * 4), plan.Input.Slice(i * tile, tile * 4), offset, count);
                    }
                    plan.Execute(matrix);
                    Interlocked.Increment(ref _meloRuns);
                    int start = offset;
                    _meloMath!.For(n, channel =>
                    {
                        AddMeloUpsample(plan.Output[(channel * taps * tile)..], tile, start, count, taps,
                            result.Data.AsSpan(channel * length, length));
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
