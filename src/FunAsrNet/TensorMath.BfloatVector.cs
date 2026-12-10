using System.Buffers;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace FunAsrNet;

/// <summary>单 token 投影在寄存器中恢复权重的 FP32 原位模式，减小连续读取量。</summary>
public sealed partial class TensorMath
{
    /// <summary>只在整份矩阵可无损表示时使用紧凑权重，沿用四行内核的点积顺序。</summary>
    /// <param name="input">调用方提供的一帧解码器输入。</param>
    /// <param name="weight">模型发布后只读的解码器权重。</param>
    /// <param name="packed">低半字已验证全零的模型权重。</param>
    /// <returns>与行主序单帧投影相同的各通道输出。</returns>
    private float[] DecoderVector(float[] input, Weight weight, ushort[] packed)
    {
        int width = weight.Columns, rows = weight.Rows;
        long start = LinearMeasured is null ? 0 : Stopwatch.GetTimestamp();
        var output = TensorWorkspace.Allocate(rows);
        For((rows + 15) / 16, task =>
        {
            int end = Math.Min(rows, (task + 1) * 16);
            for (int row = task * 16; row < end; row += 4)
            {
                var a = Vector256<float>.Zero;
                var b = a;
                var c = a;
                var d = a;
                ref ushort source = ref packed[row * width];
                for (int k = 0; k < width; k += 8)
                {
                    var x = Vector256.LoadUnsafe(ref input[k]);
                    a += x * ExpandBfloat(ref source, k);
                    b += x * ExpandBfloat(ref source, k + width);
                    c += x * ExpandBfloat(ref source, k + width * 2);
                    d += x * ExpandBfloat(ref source, k + width * 3);
                }
                output[row] = 0f + Vector128.Sum(a.GetLower() + a.GetUpper());
                output[row + 1] = 0f + Vector128.Sum(b.GetLower() + b.GetUpper());
                output[row + 2] = 0f + Vector128.Sum(c.GetLower() + c.GetUpper());
                output[row + 3] = 0f + Vector128.Sum(d.GetLower() + d.GetUpper());
            }
        });
        LinearMeasured?.Invoke($"F32 1x{width}x{rows} {weight.Name}", Stopwatch.GetElapsedTime(start).TotalMilliseconds);
        return output;
    }

    /// <summary>将八个高半字恢复为原 FP32 位模式。</summary>
    /// <param name="source">首行的首元素引用。</param>
    /// <param name="offset">按半字计的读取偏移。</param>
    /// <returns>供原 FP32 运算使用的八个权重。</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ExpandBfloat(ref ushort source, int offset)
        => (Avx2.ConvertToVector256Int32(Vector128.LoadUnsafe(ref source, (nuint)offset)) << 16).AsSingle();

    /// <summary>预填充借用一层 FP32 临时权重以重用分块矩阵内核，层间共用缓冲。</summary>
    /// <param name="input">按帧排列的输入激活。</param>
    /// <param name="frames">本次投影使用的输入帧数。</param>
    /// <param name="weight">含矩阵形状和名称的只读模型权重。</param>
    /// <param name="words">只保留高半字的精确 FP32 值。</param>
    /// <returns>按帧排列的完整输出。</returns>
    private float[] BfloatPrefill(float[] input, int frames, Weight weight, ushort[] words)
    {
        long start = LinearMeasured is null ? 0 : Stopwatch.GetTimestamp();
        var values = ArrayPool<float>.Shared.Rent(words.Length);
        try
        {
            const int chunkSize = 32768;
            For(1 + (words.Length - 1) / chunkSize, index =>
            {
                int offset = index * chunkSize;
                Weight.ExpandBfloat(words.AsSpan(offset, Math.Min(chunkSize, words.Length - offset)), values.AsSpan(offset));
            });
            var expanded = new Weight(weight.Name, weight.Shape) { Values = values };
            if (frames < 16)
            {
                return Linear(input, frames, expanded);
            }
            var output = TensorWorkspace.Allocate(checked(frames * weight.Rows));
            PackedFloatLinearAvx(input, frames, expanded, null, output);
            LinearMeasured?.Invoke($"F32 {frames}x{weight.Columns}x{weight.Rows} {weight.Name}", Stopwatch.GetElapsedTime(start).TotalMilliseconds);
            return output;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(values);
        }
    }
}
