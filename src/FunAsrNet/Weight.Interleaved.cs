namespace FunAsrNet;

/// <summary>
/// 模型权重及其计算布局；加载完成后只允许在发布前准备布局。
/// </summary>
public sealed partial class Weight
{
    /// <summary>
    /// 权重是否已经转换为浮点交错通道布局。
    /// </summary>
    public bool FloatInterleaved
    {
        get; private set;
    }
    /// <summary>
    /// 权重是否已经转换为 Q8 交错通道布局。
    /// </summary>
    public bool QuantizedInterleaved
    {
        get; private set;
    }
    /// <summary>ARM 点积先合并两个缩放值，x86 词表保留行主序的逐次乘法顺序。</summary>
    internal bool CombineQuantizedScales
    {
        get; private set;
    }

    // 只允许在模型准备阶段、发布到推理线程之前调用。
    // 替换原数组，使进程仅常驻一份权重布局。
    /// <summary>
    /// 在发布模型前将权重改为交错布局，替换原数组以避免常驻双份权重。
    /// </summary>
    /// <param name="combineScales">计算 Q8 投影时是否先乘权重和激活的缩放值。</param>
    internal void PrepareInterleaved(bool combineScales = true)
    {
        if (Shape.Length != 2 || FloatInterleaved || QuantizedInterleaved)
        {
            return;
        }

        int n = Columns, m = Rows;
        if (Values is not null)
        {
            var packed = new float[checked((m + 7) / 8 * 8 * n)];
            var values = Values;
            for (int first = 0; first < m; first += 8)
            {
                int count = Math.Min(8, m - first);
                for (int k = 0; k < n; ++k)
                {
                    for (int lane = 0; lane < count; lane++)
                    {
                        packed[first * n + k * 8 + lane] = values[(first + lane) * n + k];
                    }
                }
            }

            Values = packed;
            FloatInterleaved = true;
        }
        else
        {
            if (n % 32 != 0)
            {
                throw new ArgumentException("Q8 interleaving requires complete blocks");
            }

            var packed = new sbyte[checked((m + 3) / 4 * 4 * n)];
            var scales = new float[packed.Length / 32];
            var words = System.Runtime.InteropServices.MemoryMarshal.Cast<sbyte, int>(Quantized.AsSpan());
            var destination = System.Runtime.InteropServices.MemoryMarshal.Cast<sbyte, int>(packed.AsSpan());
            int wordsPerRow = n / 4, blocksPerRow = n / 32;
            for (int first = 0; first < m; first += 4)
            {
                int count = Math.Min(4, m - first);
                for (int k = 0; k < wordsPerRow; k++)
                {
                    for (int lane = 0; lane < count; lane++)
                    {
                        destination[first * wordsPerRow + k * 4 + lane] = words[(first + lane) * wordsPerRow + k];
                    }
                }

                for (int block = 0; block < blocksPerRow; block++)
                {
                    for (int lane = 0; lane < count; lane++)
                    {
                        scales[first * blocksPerRow + block * 4 + lane] = Scales![(first + lane) * blocksPerRow + block];
                    }
                }
            }

            Quantized = packed;
            Scales = scales;
            CombineQuantizedScales = combineScales;
            QuantizedInterleaved = true;
        }
    }

    /// <summary>
    /// 从交错布局还原指定权重行到连续输出区。
    /// </summary>
    /// <param name="index">从零开始的行、元素或任务索引。</param>
    /// <param name="destination">由调用方提供且容量足够的输出视图。</param>
    private void CopyInterleavedRow(int index, Span<float> destination)
    {
        if (index < 0 || index >= Rows || destination.Length < Columns)
        {
            throw new ArgumentException("Invalid weight row");
        }

        if (FloatInterleaved)
        {
            for (int k = 0; k < Columns; ++k)
            {
                destination[k] = Values![index / 8 * 8 * Columns + k * 8 + index % 8];
            }
        }
        else
        {
            for (int k = 0; k < Columns; ++k)
            {
                destination[k] = Quantized![index / 4 * 4 * Columns + k / 4 * 16 + index % 4 * 4 + k % 4] * Scales![index / 4 * 4 * (Columns / 32) + k / 32 * 4 + index % 4];
            }
        }
    }
}
