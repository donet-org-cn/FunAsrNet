using System.Buffers;

namespace FunAsrNet;

/// <summary>ARM64 一维卷积，十六个连续时间点共享输入面板和 FP32 原始权重。</summary>
public static partial class TensorOps
{
    /// <summary>按时间分块展开卷积感受野，直接写回 NCL 输出。</summary>
    /// <param name="x">连续的 NCL 输入。</param>
    /// <param name="w">按输出、组内输入和卷积抽头排列的卷积核。</param>
    /// <param name="bias">可选输出偏置。</param>
    /// <param name="y">已分配的 NCL 输出。</param>
    /// <param name="groups">卷积分组数。</param>
    /// <param name="dilation">相邻抽头的时间间隔。</param>
    /// <param name="padLeft">左侧填充点数。</param>
    /// <param name="math">计算线程组。</param>
    private static void PackedConv1DArm(Tensor x, Tensor w, Tensor? bias, Tensor y, int groups, int dilation, int padLeft, TensorMath math)
    {
        int length = x.Shape[2], outLength = y.Shape[2], channels = w.Shape[1], taps = w.Shape[2];
        int width = channels * taps, outputs = w.Shape[0], perGroup = outputs / groups;
        int tiles = (outLength + 15) / 16;
        math.For(x.Shape[0] * groups * tiles, task =>
        {
            int time = task % tiles * 16, group = task / tiles % groups, batch = task / tiles / groups;
            int count = Math.Min(16, outLength - time);
            var panel = ArrayPool<float>.Shared.Rent(width * 16);
            try
            {
                for (int channel = 0; channel < channels; channel++)
                {
                    int source = ((batch * groups + group) * channels + channel) * length;
                    for (int tap = 0; tap < taps; tap++)
                    {
                        int start = time + tap * dilation - padLeft;
                        var slice = panel.AsSpan((channel * taps + tap) * 16, 16);
                        if (start >= 0 && start <= length - 16)
                        {
                            x.Data.AsSpan(source + start, 16).CopyTo(slice);
                        }
                        else
                        {
                            slice.Clear();
                            int first = Math.Max(0, -start), end = Math.Min(16, length - start);
                            if (end > first)
                            {
                                x.Data.AsSpan(source + start + first, end - first).CopyTo(slice[first..]);
                            }
                        }
                    }
                }
                int endChannel = (group + 1) * perGroup;
                for (int row = group * perGroup; row < endChannel; row += 4)
                {
                    TensorMath.Float16x4(w.Data, row * width, panel, 0, y.Data,
                        (batch * outputs + row) * outLength + time, width, outLength, bias?.Data, row, count);
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(panel);
            }
        });
    }
}
