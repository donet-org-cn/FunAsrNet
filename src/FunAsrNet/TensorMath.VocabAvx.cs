using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace FunAsrNet;

/// <summary>单帧词表投影，按四个输出通道顺序读取交错的原始 Q8 权重。</summary>
public sealed partial class TensorMath
{
    /// <summary>先广播每组激活，再用 AVX-VNNI 同时求出四行整数内积。</summary>
    /// <param name="input">一帧原始激活。</param>
    /// <param name="weight">按四行、四字节分组交错的 Q8 矩阵。</param>
    /// <param name="bias">可选的输出偏置。</param>
    /// <param name="output">行数为四的倍数的结果缓冲。</param>
    private void InterleavedVocab(float[] input, Weight weight, Weight? bias, float[] output)
    {
        int width = weight.Columns, blocks = width / 32;
        var quantized = new sbyte[width];
        var scales = new float[blocks * 2];
        Quantize(input, quantized, scales.AsSpan(0, blocks));
        PrepareSingleVnniOffsets(quantized, scales, blocks);
        var pairs = new Vector256<sbyte>[width / 8];
        for (int i = 0; i < pairs.Length; i++)
        {
            var words = MemoryMarshal.Cast<sbyte, int>(quantized.AsSpan(i * 8, 8));
            pairs[i] = Vector256.Create(Vector128.Create(words[0]), Vector128.Create(words[1])).AsSByte();
        }
        For((weight.Rows + 31) / 32, task =>
        {
            ref sbyte weights = ref MemoryMarshal.GetArrayDataReference(weight.Quantized!);
            ref float weightScales = ref MemoryMarshal.GetArrayDataReference(weight.Scales!);
            var shift = Vector256.Create((byte)128);
            int end = Math.Min((task + 1) * 32, weight.Rows);
            for (int row = task * 32; row < end; row += 4)
            {
                var sum = Vector128<float>.Zero;
                for (int block = 0; block < blocks; block++)
                {
                    nuint at = (nuint)(row * width + block * 128);
                    int pair = block * 4;
                    var a = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, Vector256.LoadUnsafe(ref weights, at).AsByte() ^ shift, pairs[pair]);
                    var b = AvxVnni.MultiplyWideningAndAdd(Vector256<int>.Zero, Vector256.LoadUnsafe(ref weights, at + 32).AsByte() ^ shift, pairs[pair + 1]);
                    a = AvxVnni.MultiplyWideningAndAdd(a, Vector256.LoadUnsafe(ref weights, at + 64).AsByte() ^ shift, pairs[pair + 2]);
                    b = AvxVnni.MultiplyWideningAndAdd(b, Vector256.LoadUnsafe(ref weights, at + 96).AsByte() ^ shift, pairs[pair + 3]);
                    var partial = a + b;
                    var dot = Vector128.ConvertToSingle(partial.GetLower() + partial.GetUpper()) - Vector128.Create(scales[blocks + block]);
                    var ws = Vector128.LoadUnsafe(ref weightScales, (nuint)(row * blocks + block * 4));
                    sum += dot * ws * Vector128.Create(scales[block]);
                }
                if (bias?.Values is { } offsets)
                {
                    sum = Vector128.LoadUnsafe(ref offsets[row]) + sum;
                }
                sum.StoreUnsafe(ref output[row]);
            }
        });
    }
}
