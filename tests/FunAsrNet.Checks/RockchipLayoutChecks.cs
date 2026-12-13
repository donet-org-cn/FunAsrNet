using System.Runtime.InteropServices;

namespace FunAsrNet.Checks;

/// <summary>不依赖设备验证两种原生布局、按核拆分和精确回退。</summary>
internal static class RockchipLayoutChecks
{
    /// <summary>把打包后的每个有效元素与原始行主序数组核对。</summary>
    /// <param name="check">断言记录回调。</param>
    internal static void Run(Action<bool, string> check)
    {
        foreach (int n in new[] { 128, 512, 1024, 1536, 2048, 4096 })
        {
            for (int cores = 1; cores <= 3; cores++)
            {
                int last = 0;
                for (int i = 1; i <= cores; i++)
                {
                    int end = Rk3568EncoderBackend.ChannelStart(n, cores, i);
                    check(end % 16 == 0 && end > last && end <= n, "RK3588 输出通道对齐且不重叠");
                    last = end;
                }
                check(last == n, "多核切分完整覆盖所有通道");
            }
        }
        var math = new TensorMath(1);
        foreach (int blocks in new[] { 0, 1, 2, 9, 10, 11, 12, 19, 20, 37 })
        {
            math.StreamSchedule = TensorMath.StreamMode.Listening;
            check(math.ActiveVocabBlocks(blocks) == blocks, "监听时使用完整的设备前缀");
            math.StreamSchedule = TensorMath.StreamMode.CatchUp;
            check(math.ActiveVocabBlocks(blocks) == Math.Min(10, blocks), "追赶时只缩小前缀，不越过已分配的权重");
            math.StreamSchedule = TensorMath.StreamMode.Default;
            check(math.ActiveVocabBlocks(blocks) == blocks, "后续独立请求恢复原有设备分配");
        }
        var random = new Random(3588);
        var original = new sbyte[4096 * 1024];
        random.NextBytes(MemoryMarshal.AsBytes(original.AsSpan()));
        var scales = Enumerable.Range(0, original.Length / 32).Select(_ => random.NextSingle()).ToArray();
        var w = new Weight("output.weight", [1024, 4096]) { Quantized = original.ToArray(), Scales = scales.ToArray() };
        var expected = new Weight("output.weight", [1024, 4096]) { Quantized = original, Scales = scales };
        expected.PrepareInterleaved();
        w.PrepareInterleaved(inPlace: true);
        check(w.Quantized!.AsSpan().SequenceEqual(expected.Quantized) && w.Scales!.AsSpan().SequenceEqual(expected.Scales),
            "词表就地重排与原始布局转换逐项相同");
        foreach (bool wide in new[] { false, true })
        {
            int batch = wide ? 4 : 16, lanes = wide ? 32 : 16, a = wide ? 16 : 8;
            var packed = new sbyte[4096 * batch * 32];
            for (int start = 0; start < 32; start += batch)
            {
                Rk3568EncoderBackend.PackVocabulary(w.Quantized, packed, 0, start, batch, lanes);
                bool equal = true;
                for (int r = 0; r < 4096; r++)
                {
                    for (int g = 0; g < batch; g++)
                    {
                        int at = ((r / lanes * batch + g) * lanes + r % lanes) * 32;
                        equal &= packed.AsSpan(at, 32).SequenceEqual(original.AsSpan(r * 1024 + (g + start) * 32, 32));
                    }
                }
                check(equal, "原生词表权重逐组保持完整");
            }
            foreach (int frames in new[] { 1, 4, 9, 13 })
            {
                int rows = frames * batch;
                var activation = new sbyte[rows * batch * 32];
                Rk3568EncoderBackend.PackGroups(original, activation, frames, 32 - batch, batch, wide);
                bool equal = true;
                for (int row = 0; row < rows; row++)
                {
                    for (int k = 0; k < batch * 32; k++)
                    {
                        int at = (k / a * rows + row) * a + k % a;
                        int src = row / batch * 1024 + (32 - batch) * 32 + k;
                        equal &= activation[at] == (k / 32 == row % batch ? original[src] : 0);
                    }
                }
                check(equal, "对角激活隔离每个分组，未使用的位置补零");
            }
        }
        var halves = Enumerable.Range(0, 64).Select(i => (Half)(i * 0.25f)).ToArray();
        var tensor = new Weight("audio_encoder.sample", [32, 2]) { HalfStorage = halves };
        check(tensor.Row(1).SequenceEqual(halves.Skip(32).Select(x => (float)x)) && tensor.HalfStorage != null,
            "按行读取紧凑权重不展开整个矩阵");
        check(tensor.Values!.SequenceEqual(halves.Select(x => (float)x)) && tensor.HalfStorage == null,
            "完整回退精确展开权重");
    }
}
