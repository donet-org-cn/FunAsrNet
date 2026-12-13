using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.Arm;

namespace FunAsrNet.Checks;

/// <summary>核对分组点积、补齐的多帧尾部和独立执行的词表行。</summary>
internal static class Arm64ProjectionChecks
{
    /// <summary>对比相同量化输入的标量分组点积与融合乘加，覆盖两个投影共用激活的情况。</summary>
    /// <param name="check">检查入口。</param>
    internal static void Run(Action<bool, string> check)
    {
        check(MandarinDraft.Collapse(['甲', '乙', '丙'], [0, 1, 1, 2, 0], [30, 23, 23, 25, 40], [3, 2, 2, 1, 0]) == "甲乙",
            "单帧强峰、重复字符、弱峰和静音的候选筛选");
        {
            string path = Path.GetTempFileName();
            try
            {
                foreach (byte[] bytes in new byte[][] { "bad!"u8.ToArray(), [70, 65, 68, 49, 1, 0, 0, 0], [70, 65, 68, 49, 255, 255, 255, 127] })
                {
                    File.WriteAllBytes(path, bytes);
                    bool rejected = false;
                    try
                    {
                        _ = new MandarinDraft(path);
                    }
                    catch (InvalidDataException)
                    {
                        rejected = true;
                    }
                    check(rejected, "草稿权重格式、长度和行数检查");
                }
            }
            finally
            {
                File.Delete(path);
            }
        }
        if (!Dp.IsSupported)
        {
            return;
        }
        var math = new TensorMath(4);
        var rng = new Random(704);
        foreach (int width in new[] { 32, 96, 1024, 3072 })
        {
            const int rows = 64;
            var data = new sbyte[width * rows];
            rng.NextBytes(MemoryMarshal.AsBytes(data.AsSpan()));
            data[0] = sbyte.MinValue;
            var sw = Enumerable.Range(0, data.Length / 32).Select(i => i % 5 == 0 ? 0 : rng.NextSingle() * 0.005f).ToArray();
            var w = new Weight("test", [width, rows]) { Quantized = data, Scales = sw };
            w.PrepareInterleaved();
            foreach (int frames in new[] { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18, 24, 26, 30, 31, 32 })
            {
                float[] x = Enumerable.Range(0, frames * width).Select(i => i >= 32 && i < 64 ? 0f : rng.NextSingle() - 0.5f).ToArray();
                var q = new sbyte[x.Length];
                var sx = new float[q.Length / 32];
                TensorMath.Quantize(x, q, sx);
                var single = math.Linear(x, frames, w);
                var many = math.LinearMany(x, frames, [w, w]);
                for (int t = 0; t < frames; t++)
                {
                    for (int r = 0; r < rows; r++)
                    {
                        float sum = 0;
                        for (int col = 0; col < width; col += 32)
                        {
                            int dot = 0;
                            for (int i = 0; i < 32; i++)
                            {
                                dot += data[r * width + col + i] * q[t * width + col + i];
                            }
                            sum = MathF.FusedMultiplyAdd(dot, sw[(r * width + col) / 32] * sx[(t * width + col) / 32], sum);
                        }
                        int at = t * rows + r, expected = BitConverter.SingleToInt32Bits(sum + 0f);
                        check(BitConverter.SingleToInt32Bits(single[at]) == expected
                            && BitConverter.SingleToInt32Bits(many[0][at]) == expected
                            && BitConverter.SingleToInt32Bits(many[1][at]) == expected, "ARM Q8 逐组累加与多帧投影逐位一致");
                    }
                }
            }
        }
    }
}
