using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace FunAsrNet;

/// <summary>在输出通道间共享 Q8 激活加载与整数归约，保持逐块浮点累加顺序。</summary>
public sealed partial class TensorMath
{
    /// <summary>同时计算四个输出行，在 SIMD 通道内分别缩放并累加。</summary>
    /// <param name="q">已量化且不含负一百二十八的单帧输入。</param>
    /// <param name="scales">输入每三十二项的缩放值。</param>
    /// <param name="w">经过尺寸检查的行主序 Q8 权重。</param>
    /// <param name="bias">可选输出偏置。</param>
    /// <param name="output">具有完整输出行数的结果。</param>
    /// <param name="row">线程负责的第一个输出行。</param>
    /// <param name="end">线程负责的排他结束行。</param>
    /// <param name="offsetAt">单帧 VNNI 输入修正项在缩放缓冲中的起点，负值使用原始有符号点积。</param>
    private static void QuantizedRows4Avx(sbyte[] q, float[] scales, Weight w, Weight? bias, float[] output, int row, int end, int offsetAt)
    {
        int n = w.Columns, blocks = n / 32;
        ref sbyte weights = ref MemoryMarshal.GetArrayDataReference(w.Quantized!);
        ref sbyte input = ref MemoryMarshal.GetArrayDataReference(q);
        ref float ws = ref MemoryMarshal.GetArrayDataReference(w.Scales!);
        ref float xs = ref MemoryMarshal.GetArrayDataReference(scales);
        for (; row + 3 < end; row += 4)
        {
            var sum = Vector128<float>.Zero;
            for (int block = 0; block < blocks; block++)
            {
                int at = row * n + block * 32, scaleAt = row * blocks + block;
                var x = Vector256.LoadUnsafe(ref input, (nuint)(block * 32));
                var wa = Vector256.LoadUnsafe(ref weights, (nuint)at);
                var wb = Vector256.LoadUnsafe(ref weights, (nuint)(at + n));
                var wc = Vector256.LoadUnsafe(ref weights, (nuint)(at + n * 2));
                var wd = Vector256.LoadUnsafe(ref weights, (nuint)(at + n * 3));
                Vector128<float> dot;
                if (AvxVnni.IsSupported && offsetAt >= 0)
                {
                    dot = QuantizedReduce4Avx(UnsignedWeightDot(wa, x), UnsignedWeightDot(wb, x), UnsignedWeightDot(wc, x), UnsignedWeightDot(wd, x))
                        - Vector128.Create(Unsafe.Add(ref xs, offsetAt + block));
                }
                else
                {
                    dot = QuantizedReduce4Avx(QuantizedPartialAvx(wa, x), QuantizedPartialAvx(wb, x), QuantizedPartialAvx(wc, x), QuantizedPartialAvx(wd, x));
                }
                var scale = Vector128.Create(Unsafe.Add(ref ws, scaleAt), Unsafe.Add(ref ws, scaleAt + blocks), Unsafe.Add(ref ws, scaleAt + blocks * 2), Unsafe.Add(ref ws, scaleAt + blocks * 3));
                sum += dot * scale * Vector128.Create(Unsafe.Add(ref xs, block));
            }
            if (bias?.Values is not null)
            {
                sum = Vector128.LoadUnsafe(ref MemoryMarshal.GetArrayDataReference(bias.Values), (nuint)row) + sum;
            }
            sum.StoreUnsafe(ref MemoryMarshal.GetArrayDataReference(output), (nuint)row);
        }
        for (; row < end; row++)
        {
            float sum = 0;
            for (int block = 0; block < blocks; block++)
            {
                var weight = Vector256.LoadUnsafe(ref weights, (nuint)(row * n + block * 32));
                var x = Vector256.LoadUnsafe(ref input, (nuint)(block * 32));
                sum += QuantizedBlockAvx(Avx2.Abs(weight), weight, x) * Unsafe.Add(ref ws, row * blocks + block) * Unsafe.Add(ref xs, block);
            }
            output[row] = (bias?.Values?[row] ?? 0) + sum;
        }
    }

    /// <summary>每个输入块共享一次 128 乘激活和，量化整数及修正项均可用 FP32 精确表示。</summary>
    /// <param name="input">仅含一帧的已量化输入。</param>
    /// <param name="scales">前半段保留原缩放，后半段写入偏移修正。</param>
    /// <param name="blocks">一帧的三十二项块数。</param>
    private static void PrepareSingleVnniOffsets(sbyte[] input, float[] scales, int blocks)
    {
        ref sbyte source = ref MemoryMarshal.GetArrayDataReference(input);
        for (int i = 0; i < blocks; i++)
        {
            var x = Vector256.LoadUnsafe(ref source, (nuint)(i * 32));
            scales[blocks + i] = Vector256.Sum(AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, Vector256.Create((byte)128), x));
        }
    }

    /// <summary>将有符号权重平移一百二十八，共享的偏移修正在每块归约后一次扣除。</summary>
    /// <param name="weight">保留原始字节且可含负一百二十八的权重。</param>
    /// <param name="input">同一块有符号激活。</param>
    /// <returns>八个精确整数部分和。</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> UnsignedWeightDot(Vector256<sbyte> weight, Vector256<sbyte> input)
        => AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, weight.AsByte() ^ Vector256.Create((byte)128), input);

    /// <summary>先在两个一百二十八位半区各自归约四行，再合并半区，减少提取及加法指令。</summary>
    /// <param name="a">第一行的八组精确整数部分和。</param>
    /// <param name="b">第二行的八组精确整数部分和。</param>
    /// <param name="c">第三行的八组精确整数部分和。</param>
    /// <param name="d">第四行的八组精确整数部分和。</param>
    /// <returns>四行完整整数和转换的单精度向量，转换前不作浮点运算。</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> QuantizedReduce4Avx(Vector256<int> a, Vector256<int> b, Vector256<int> c, Vector256<int> d)
    {
        var paired = Avx2.HorizontalAdd(Avx2.HorizontalAdd(a, b), Avx2.HorizontalAdd(c, d));
        return Vector128.ConvertToSingle(paired.GetLower() + paired.GetUpper());
    }

    /// <summary>计算八组四项整数点积，推迟归约以便多个输出行共享后续 SIMD 运算。</summary>
    /// <param name="weight">含原始符号的权重，可含负一百二十八。</param>
    /// <param name="input">只包含负一百二十七至一百二十七的激活。</param>
    /// <returns>每四项一组的精确整数部分和。</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> QuantizedPartialAvx(Vector256<sbyte> weight, Vector256<sbyte> input)
    {
        var absolute = Avx2.Abs(weight);
        var signed = Avx2.Sign(input, weight);
        return AvxVnni.IsSupported
            ? AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, absolute, signed)
            : Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(absolute, signed), Vector256.Create((short)1));
    }
}
