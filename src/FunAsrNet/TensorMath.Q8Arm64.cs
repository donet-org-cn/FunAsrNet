using System.Buffers;

namespace FunAsrNet;

/// <summary>Linux ARM64 下按四帧重排解码器激活，单帧直接使用原缓冲。</summary>
public sealed partial class TensorMath
{
    /// <summary>量化各帧并在多投影之间共享同一次打包，浮点运算顺序不变。</summary>
    /// <param name="input">行主序解码器输入。</param>
    /// <param name="frames">输入帧数。</param>
    /// <param name="weights">已经按四个输出通道交错的权重。</param>
    /// <param name="outputs">各投影的输出缓冲。</param>
    /// <returns>仅在全部投影都符合内核布局且已写入时返回真。</returns>
    private unsafe bool TryArm64Projections(float[] input, int frames, Weight[] weights, float[][] outputs)
    {
        const int tile = 32;
        int width = weights[0].Columns;
        if (width <= 0 || width % 32 != 0 || frames <= 0 || (long)frames * width != input.Length)
        {
            return false;
        }
        int groups = width / 32;
        int blocks = 0;
        for (int i = 0; i < weights.Length; i++)
        {
            var w = weights[i];
            if (!w.QuantizedInterleaved || w.Columns != width || w.Rows < tile || w.Rows % tile != 0
                || w.Quantized?.LongLength != (long)w.Rows * width || w.Scales?.LongLength != (long)w.Rows * groups
                || outputs[i].LongLength != (long)frames * w.Rows || w.Rows > int.MaxValue / sizeof(float))
            {
                return false;
            }
            blocks += w.Rows / tile;
        }

        int padded = frames % 4 <= 1 ? frames : checked((frames + 3) & ~3);
        int length = checked(padded * width);
        var q = ArrayPool<sbyte>.Shared.Rent(length);
        var scales = ArrayPool<float>.Shared.Rent(length / 32);
        try
        {
            PackArm64Rows(input, width, frames, q.AsSpan(0, length), scales.AsSpan(0, length / 32));
            MultiplyArm64Rows(q, scales, weights, outputs, frames, width, blocks, tile);
            return true;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(scales);
            ArrayPool<sbyte>.Shared.Return(q);
        }
    }

    /// <summary>沿用单行量化规则，尾部不满四行时清空未使用的通道。</summary>
    /// <param name="input">原始激活。</param>
    /// <param name="width">输入通道数。</param>
    /// <param name="frames">有效行数。</param>
    /// <param name="q">交错排列的字节及补齐区。</param>
    /// <param name="scales">同布局的分组缩放。</param>
    private static void PackArm64Rows(float[] input, int width, int frames, Span<sbyte> q, Span<float> scales)
    {
        if (frames == 1)
        {
            Quantize(input, q, scales);
            return;
        }
        int groups = width / 32;
        Span<sbyte> row = width <= 4096 ? stackalloc sbyte[width] : new sbyte[width];
        Span<float> factors = groups <= 128 ? stackalloc float[groups] : new float[groups];
        if (frames % 4 is 2 or 3)
        {
            q[^checked(4 * width)..].Clear();
            scales[^checked(4 * groups)..].Clear();
        }
        for (int t = 0; t < frames; t++)
        {
            var values = input.AsSpan(t * width, width);
            if (t == frames - 1 && t % 4 == 0)
            {
                Quantize(values, q[(t * width)..], scales[(t * groups)..]);
                break;
            }
            Quantize(values, row, factors);
            for (int g = 0; g < groups; g++)
            {
                int target = (t & ~3) * groups + 4 * g + t % 4;
                row.Slice(g * 32, 32).CopyTo(q.Slice(target * 32, 32));
                scales[target] = factors[g];
            }
        }
    }

    /// <summary>按 32 个通道调度任务，短批次分小块处理以便多行共用一级缓存。</summary>
    /// <param name="q">打包的激活。</param>
    /// <param name="scales">激活缩放。</param>
    /// <param name="weights">交错权重。</param>
    /// <param name="outputs">投影输出。</param>
    /// <param name="frames">有效行数。</param>
    /// <param name="width">输入通道数。</param>
    /// <param name="blocks">任务总数。</param>
    /// <param name="tile">每个任务负责的连续输出通道数。</param>
    private unsafe void MultiplyArm64Rows(sbyte[] q, float[] scales, Weight[] weights, float[][] outputs, int frames, int width, int blocks, int tile)
    {
        int groups = width / 32;
        int step = frames > 4 && (width >= 2048 || frames <= 12) ? 8 : tile;
        For(blocks, block =>
        {
            int i = 0;
            while (block >= weights[i].Rows / tile)
            {
                block -= weights[i++].Rows / tile;
            }
            var w = weights[i];
            int offset = block * tile;
            fixed (sbyte* pw = &w.Quantized![offset * width], px = q)
            fixed (float* ps = &w.Scales![offset * groups], psc = scales, py = &outputs[i][offset])
            {
                for (int r = 0; r < tile; r += step)
                {
                    int t = 0;
                    for (; t + 1 < frames; t += 4)
                    {
                        int shape = (Math.Min(4, frames - t) << 16) | (step / 4);
                        Arm64Kernels.Four(pw + r * width, ps + r * groups, px + t * width, psc + t * groups,
                            py + t * w.Rows + r, groups, shape, w.Rows * sizeof(float));
                    }
                    if (t < frames)
                    {
                        Arm64Kernels.Single(pw + r * width, ps + r * groups, px + t * width, psc + t * groups,
                            py + t * w.Rows + r, groups, step / 4);
                    }
                }
            }
        });
    }
}
