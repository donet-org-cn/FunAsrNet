using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace FunAsrNet;

/// <summary>将 FP32 激活拆成两个 FP16 分量，第二个分量先放大再传输，减少低位下溢。</summary>
internal static class Rk3568Activation
{
    internal const float Scale = 2048f;

    /// <summary>过大或非有限的激活交由原 FP32 路径计算。</summary>
    /// <param name="input">待检查的真实输入，不包含填充。</param>
    internal static bool InRange(ReadOnlySpan<float> input)
    {
        int i = 0;
        ref float first = ref MemoryMarshal.GetReference(input);
        var maximum = Vector128<uint>.Zero;
        for (; i <= input.Length - 4; i += 4)
        {
            var magnitude = Vector128.LoadUnsafe(ref first, (nuint)i).AsUInt32() & Vector128.Create(0x7fffffffU);
            maximum = Vector128.Max(maximum, magnitude);
        }
        if (Vector128.GreaterThanAny(maximum, Vector128.Create(0x477fe000U)))
        {
            return false;
        }
        for (; i < input.Length; ++i)
        {
            if (!(MathF.Abs(input[i]) <= 65504f))
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>使用最近偶数舍入生成四个 binary16 位型，包括半精度非规格数和负零。</summary>
    /// <param name="values">有限且在半精度范围内的四个 FP32 输入。</param>
    private static Vector128<uint> PackHalf(Vector128<float> values)
    {
        var bits = values.AsUInt32();
        var magnitude = bits & Vector128.Create(0x7fffffffU);
        var normal = (magnitude + Vector128.Create(0xfffU) + ((magnitude >> 13) & Vector128.Create(1U)) - Vector128.Create(0x38000000U)) >> 13;
        // 在 0.5 附近，FP32 相邻值的间距恰为 2^-24，与 binary16 的非规格数一致。
        var small = (magnitude.AsSingle() + Vector128.Create(0.5f)).AsUInt32() - Vector128.Create(0x3f000000U);
        return ((bits >> 16) & Vector128.Create(0x8000U)) | Vector128.ConditionalSelect(
            Vector128.LessThan(magnitude, Vector128.Create(0x38800000U)), small, normal);
    }

    /// <summary>边验证边写入一行原生权重，仅接受可以无损表示的有限值。</summary>
    /// <param name="input">行内连续的原始模型权重。</param>
    /// <param name="output">对应的设备内存范围。</param>
    internal static bool TryWriteWeight(ReadOnlySpan<float> input, Span<Half> output)
    {
        ref float source = ref MemoryMarshal.GetReference(input);
        ref ushort target = ref MemoryMarshal.GetReference(MemoryMarshal.Cast<Half, ushort>(output));
        int i = 0;
        for (; i <= input.Length - 8; i += 8)
        {
            var a = Vector128.LoadUnsafe(ref source, (nuint)i);
            var b = Vector128.LoadUnsafe(ref source, (nuint)(i + 4));
            var absA = a.AsUInt32() & Vector128.Create(0x7fffffffU);
            var absB = b.AsUInt32() & Vector128.Create(0x7fffffffU);
            var small = Vector128.Min(absA, absB);
            if (Vector128.LessThanAny(small, Vector128.Create(0x38800000U))
                || Vector128.GreaterThanAny(Vector128.Max(absA, absB), Vector128.Create(0x477fe000U))
                || !Vector128.EqualsAll((absA | absB) & Vector128.Create(0x1fffU), Vector128<uint>.Zero))
            {
                for (int j = i; j < i + 8; j++)
                {
                    if (!float.IsFinite(input[j]) || (float)(Half)input[j] != input[j])
                    {
                        return false;
                    }
                }
            }
            Vector128.Narrow(PackHalf(a), PackHalf(b)).StoreUnsafe(ref target, (nuint)i);
        }
        for (; i < input.Length; i++)
        {
            Half half = (Half)input[i];
            if (!float.IsFinite(input[i]) || (float)half != input[i])
            {
                return false;
            }
            output[i] = half;
        }
        return true;
    }

    /// <summary>正常数按最近偶数向量舍入，零和非规格数通过 Half 处理。</summary>
    /// <param name="values">四个绝对值处于 F16 有限范围的输入。</param>
    /// <param name="rounded">每个分量舍入后的 FP32 展开值。</param>
    private static Vector128<uint> Pack(Vector128<float> values, out Vector128<float> rounded)
    {
        var bits = values.AsUInt32();
        var abs = bits & Vector128.Create(0x7fffffffU);
        var zeros = Vector128.Equals(abs, Vector128<uint>.Zero);
        var normal = Vector128.GreaterThanOrEqual(abs, Vector128.Create(0x38800000U));
        var sign = bits & Vector128.Create(0x80000000U);
        var magnitude = (abs + Vector128.Create(0xfffU) + ((abs >> 13) & Vector128.Create(1U))) & Vector128.Create(0xffffe000U);
        var packed = (sign >> 16) | Vector128.ConditionalSelect(zeros, Vector128<uint>.Zero, (magnitude - Vector128.Create(0x38000000U)) >> 13);
        rounded = (sign | magnitude).AsSingle();
        uint mask = (zeros | normal).ExtractMostSignificantBits();
        if (mask != 15)
        {
            for (int lane = 0; lane < 4; lane++)
            {
                if ((mask & (1U << lane)) == 0)
                {
                    Half value = (Half)values[lane];
                    packed = packed.WithElement(lane, BitConverter.HalfToUInt16Bits(value));
                    rounded = rounded.WithElement(lane, (float)value);
                }
            }
        }
        return packed;
    }

    /// <summary>在同一遍历内生成高位与残差的连续行矩阵。</summary>
    /// <param name="input">原始 FP32 激活。</param>
    /// <param name="output">运行库映射的输入缓冲。</param>
    /// <param name="stride">每个分量的元素数，包含填充。</param>
    internal static void WriteRows(ReadOnlySpan<float> input, Span<Half> output, int stride)
    {
        ref float src = ref MemoryMarshal.GetReference(input);
        ref ushort destination = ref MemoryMarshal.GetReference(MemoryMarshal.Cast<Half, ushort>(output));
        int i = 0;
        for (; i <= input.Length - 8; i += 8)
        {
            var a = Vector128.LoadUnsafe(ref src, (nuint)i);
            var b = Vector128.LoadUnsafe(ref src, (nuint)(i + 4));
            var ah = Pack(a, out var ar);
            var bh = Pack(b, out var br);
            Vector128.Narrow(ah, bh).StoreUnsafe(ref destination, (nuint)i);
            var low = Vector128.Narrow(Pack((a - ar) * Scale, out _), Pack((b - br) * Scale, out _));
            low.StoreUnsafe(ref destination, (nuint)(i + stride));
        }
        for (; i < input.Length; i++)
        {
            output[i] = (Half)input[i];
            output[i + stride] = (Half)((input[i] - (float)output[i]) * Scale);
        }
        output[input.Length..stride].Clear();
        output[(stride + input.Length)..].Clear();
    }

    /// <summary>检查范围并转换，原生路径只扫一遍输入。失败时调用方不提交设备任务。</summary>
    /// <param name="input">行主序的 FP32 激活。</param>
    /// <param name="output">包含补零行的 FP16 缓冲。</param>
    internal static unsafe bool TryWriteHalf(ReadOnlySpan<float> input, Span<Half> output)
    {
        if (Arm64Kernels.Enabled && input.Length > 0 && input.Length % 16 == 0 && output.Length >= input.Length)
        {
            output[input.Length..].Clear();
            fixed (float* src = input)
            fixed (Half* dst = output)
            {
                return Arm64Kernels.HalfBlock(src, dst, input.Length) <= 0x477fe000U;
            }
        }
        if (!InRange(input))
        {
            return false;
        }
        WriteHalf(input, output);
        return true;
    }

    /// <summary>以标准 binary16 舍入写入单分量的快速投影激活。</summary>
    /// <param name="input">需要转换的有限 FP32 输入。</param>
    /// <param name="output">实际提交的缓冲区，尾行使用零。</param>
    internal static void WriteHalf(ReadOnlySpan<float> input, Span<Half> output)
    {
        ref float source = ref MemoryMarshal.GetReference(input);
        ref ushort target = ref MemoryMarshal.GetReference(MemoryMarshal.Cast<Half, ushort>(output));
        int i = 0;
        for (; i <= input.Length - 8; i += 8)
        {
            var a = PackHalf(Vector128.LoadUnsafe(ref source, (nuint)i));
            var b = PackHalf(Vector128.LoadUnsafe(ref source, (nuint)(i + 4)));
            Vector128.Narrow(a, b).StoreUnsafe(ref target, (nuint)i);
        }
        for (; i < input.Length; i++)
        {
            output[i] = (Half)input[i];
        }
        output[input.Length..].Clear();
    }

    /// <summary>在两个行主序投影之间直接传递加偏置和 ReLU 后的半精度激活。</summary>
    /// <param name="source">第一层设备映射的 FP32 输出。</param>
    /// <param name="bias">第一层各输出通道的偏置。</param>
    /// <param name="destination">第二层设备的 FP16 输入，含补齐行。</param>
    /// <param name="rows">有效行数。</param>
    /// <param name="width">中间通道数，须为八的倍数。</param>
    internal static unsafe bool ReluRows(ReadOnlySpan<float> source, float[]? bias, Span<Half> destination, int rows, int width)
    {
        if (Arm64Kernels.Enabled && rows > 0 && width > 0 && width % 16 == 0 && bias?.Length == width
            && (long)rows * width <= Math.Min(source.Length, destination.Length))
        {
            destination[(rows * width)..].Clear();
            fixed (float* data = source, offset = bias)
            fixed (Half* target = destination)
            {
                return Arm64Kernels.ReluBlock(data, target, offset, rows, width) <= 0x477fe000U;
            }
        }
        ref float src = ref MemoryMarshal.GetReference(source);
        ref ushort dst = ref MemoryMarshal.GetReference(MemoryMarshal.Cast<Half, ushort>(destination));
        var maximum = Vector128<uint>.Zero;
        for (int row = 0; row < rows; row++)
        {
            for (int col = 0; col < width; col += 8)
            {
                nuint i = (nuint)(row * width + col);
                var a = Vector128.LoadUnsafe(ref src, i);
                var b = Vector128.LoadUnsafe(ref src, i + 4);
                if (bias is not null)
                {
                    a += Vector128.LoadUnsafe(ref bias[col]);
                    b += Vector128.LoadUnsafe(ref bias[col + 4]);
                }
                a = Vector128.Max(Vector128<float>.Zero, a);
                b = Vector128.Max(Vector128<float>.Zero, b);
                maximum = Vector128.Max(maximum, Vector128.Max(Vector128.Abs(a).AsUInt32(), Vector128.Abs(b).AsUInt32()));
                Vector128.Narrow(PackHalf(a), PackHalf(b)).StoreUnsafe(ref dst, i);
            }
        }
        destination[(rows * width)..].Clear();
        return !Vector128.GreaterThanAny(maximum, Vector128.Create(0x477fe000U));
    }

}
