using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace FunAsrNet;

/// <summary>相邻的四个输出采样点共享同一个卷积窗口。</summary>
public sealed unsafe partial class Rk3568EncoderBackend
{
    private readonly Dictionary<Tensor, Weight> _phaseWeights = new(ReferenceEqualityComparer.Instance);

    /// <summary>同一卷积核沿着时间轴平移四次，保留通道和抽头顺序。</summary>
    /// <param name="kernel">输出、输入、时间排列的卷积核。</param>
    internal static Weight FourPhaseKernel(Tensor kernel)
    {
        int c = kernel.Shape[0], taps = kernel.Shape[2], width = (taps + 3) * c;
        var data = new float[4 * c * width];
        for (int phase = 0; phase < 4; phase++)
        {
            for (int output = 0; output < c; ++output)
            {
                for (int input = 0; input < c; ++input)
                {
                    for (int t = 0; t < taps; t++)
                    {
                        data[(output * 4 + phase) * width + (phase + t) * c + input] = kernel.Data[(output * c + input) * taps + t];
                    }
                }
            }
        }
        return new Weight("melo.phase4", [width, c * 4]) { Values = data };
    }

    /// <summary>独立缓存展开的四相权重，回退路径仍可使用原卷积权重。</summary>
    /// <param name="plan">四相矩阵上下文。</param>
    /// <param name="kernel">只读卷积核。</param>
    private nint PhaseMatrix(Projection plan, Tensor kernel)
    {
        var weight = _phaseWeights.GetValueOrDefault(kernel) ?? FourPhaseKernel(kernel);
        nint matrix = plan.GetWeight(weight, ref _meloBytes, roundMelo: true);
        if (matrix != 0)
        {
            _phaseWeights[kernel] = weight;
            weight.Values = null;
        }
        return matrix;
    }

    /// <summary>将时间点按模四余数重排，后续窗口只需连续复制。</summary>
    /// <param name="source">四通道交错半精度值。</param>
    /// <param name="target">按时间相位分开存储的目标。</param>
    /// <param name="stride">相邻相位的半精度元素间距。</param>
    internal static void SplitMeloPhases(ReadOnlySpan<Half> source, Span<Half> target, int stride)
    {
        if (stride < 0 || stride % 4 != 0 || source.Length % 16 != 0 ||
            source.Length / 4 > stride || target.Length < 3L * stride + source.Length / 4)
        {
            throw new ArgumentException("四相输入长度或目标步幅无效。");
        }
        var x = MemoryMarshal.Cast<Half, ulong>(source);
        var y = MemoryMarshal.Cast<Half, ulong>(target);
        int step = stride / 4, i = 0;
        if (System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported)
        {
            fixed (ulong* ptr = x)
            {
                for (; i <= x.Length - 8; i += 8)
                {
                    var (a, b, c, d) = System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.Load4xVector128AndUnzip(ptr + i);
                    a.StoreUnsafe(ref y[i / 4]);
                    b.StoreUnsafe(ref y[i / 4 + step]);
                    c.StoreUnsafe(ref y[i / 4 + 2 * step]);
                    d.StoreUnsafe(ref y[i / 4 + 3 * step]);
                }
            }
        }
        for (; i < x.Length; i++)
        {
            y[(i & 3) * step + i / 4] = x[i];
        }
    }

    /// <summary>每行四个相邻点已连续排列，合并原偏置及残差。</summary>
    /// <param name="source">一个输出通道的一组时间行。</param>
    /// <param name="bias">当前通道的偏置。</param>
    /// <param name="skip">残差的连续片段。</param>
    /// <param name="target">输出的连续片段。</param>
    internal static void ReadMeloPhase(ReadOnlySpan<float> source, float bias, ReadOnlySpan<float> skip, Span<float> target)
    {
        if (target.Length % 4 != 0 || source.Length < target.Length || skip.Length < target.Length)
        {
            throw new ArgumentException("每个采样组需要四个输出和对应残差。");
        }
        var add = Vector128.Create(bias);
        for (int at = 0; at < target.Length; at += 4)
        {
            var sum = Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(source), (nuint)at) + add;
            (sum + Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(skip), (nuint)at)).StoreUnsafe(ref MemoryMarshal.GetReference(target), (nuint)at);
        }
    }
}
