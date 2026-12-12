using System.Runtime.Intrinsics;

namespace FunAsrNet;

/// <summary>单 token 的分组查询注意力，两个查询头共享同一组键值的加载。</summary>
public sealed partial class TensorMath
{
    /// <summary>对每个 KV 头同时计算两个查询头，按每个时间位置自身的因果边界限制读取。</summary>
    /// <param name="query">当前批次连续的查询向量。</param>
    /// <param name="keys">按时间、KV 头、通道排列的只读缓存。</param>
    /// <param name="values">与键布局一致的只读值缓存。</param>
    /// <param name="frames">缓存中的有效时间帧数。</param>
    /// <param name="kvHeads">KV 头数，查询头数必须为其两倍。</param>
    /// <param name="size">每个头的通道数。</param>
    /// <param name="output">最后若干个查询位置的注意力输出。</param>
    /// <param name="active">需要计算的尾部查询行数。</param>
    /// <returns>支持并完成计算时为 true，否则输出保持不变。</returns>
    internal bool TryDecoderAttentionPair(float[] query, float[] keys, float[] values, int frames, int kvHeads, int size, float[] output, int active = 1)
    {
        if (!Simd || !(Vector256.IsHardwareAccelerated || System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported)
            || frames < 1 || kvHeads < 1 || size < 1 || active < 1 || active > frames)
        {
            return false;
        }
        int stride = checked(kvHeads * size);
        if (output.Length != checked(2 * stride * active) || query.Length < output.Length || query.Length % (2 * stride) != 0
            || keys.Length < checked(frames * stride) || values.Length < checked(frames * stride))
        {
            throw new ArgumentException("成对查询注意力尺寸不一致。");
        }
        float divisor = MathF.Sqrt(size);
        For(kvHeads * active, index =>
        {
            int end = frames - active + index / kvHeads + 1;
            Span<float> scores = stackalloc float[end * 2];
            int dest = index * size * 2, qo = query.Length - output.Length + dest, ko = index % kvHeads * size, source = 0;
            for (; source + 3 < end; source += 4)
            {
                AttentionScores2x4(query, qo, keys, ko + source * stride, size, stride, size, scores.Slice(source), end, divisor);
            }
            for (; source < end; source++)
            {
                scores[source] = AudioKernels.Dot(query.AsSpan(qo, size), keys.AsSpan(ko + source * stride, size)) / divisor;
                scores[end + source] = AudioKernels.Dot(query.AsSpan(qo + size, size), keys.AsSpan(ko + source * stride, size)) / divisor;
            }
            Softmax(scores[..end]);
            Softmax(scores[end..]);
            if (!Vector256.IsHardwareAccelerated)
            {
                AttentionValues2(scores, values, ko, stride, output, dest, size, size, end);
                return;
            }
            int done = AttentionValues2Avx(scores, values, ko, stride, output, dest, size, size, end);
            if (done < size)
            {
                AttentionValues(scores[..end], values, ko + done, stride, output.AsSpan(dest + done, size - done), true);
                AttentionValues(scores[end..], values, ko + done, stride, output.AsSpan(dest + size + done, size - done), true);
            }
        });
        return true;
    }
}
