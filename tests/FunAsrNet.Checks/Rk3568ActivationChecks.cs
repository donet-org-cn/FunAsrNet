namespace FunAsrNet.Checks;

/// <summary>对照标量 Half 检查 RK3568 输入的双分量编码与回退范围。</summary>
internal static class Rk3568ActivationChecks
{
    /// <summary>覆盖半精度全部有限位型、相邻浮点数、平局、尾行以及越界值。</summary>
    /// <param name="check">数值检查的断言入口。</param>
    internal static void Run(Action<bool, string> check)
    {
        CheckMelo(check);
        var samples = new List<float>();
        for (int bits = 0; bits <= ushort.MaxValue; bits++)
        {
            float value = (float)BitConverter.UInt16BitsToHalf((ushort)bits);
            if (float.IsFinite(value))
            {
                samples.Add(value);
                samples.Add(float.Clamp(MathF.BitIncrement(value), -65504f, 65504f));
                samples.Add(float.Clamp(MathF.BitDecrement(value), -65504f, 65504f));
                float adjacent = (float)BitConverter.UInt16BitsToHalf((ushort)(bits + 1));
                if (float.IsFinite(adjacent))
                {
                    samples.Add((value + adjacent) * 0.5f);
                }
            }
        }
        var random = new Random(3568);
        for (int i = 0; i < 8193; i++)
        {
            samples.Add((random.NextSingle() - 0.5f) * 12);
        }
        float[] input = samples.ToArray();
        int stride = input.Length + 13;
        var output = Enumerable.Repeat((Half)(-1f), stride * 2).ToArray();
        Rk3568Activation.WriteRows(input, output, stride);
        var single = new Half[stride];
        Rk3568Activation.WriteHalf(input, single);
        var padded = new float[(input.Length + 15) & ~15];
        input.CopyTo(padded, 0);
        var converted = Enumerable.Repeat((Half)1, padded.Length + 32).ToArray();
        check(Rk3568Activation.TryWriteHalf(padded, converted), "融合检查和 FP16 转换允许有限输入");
        check(converted.AsSpan(padded.Length).ToArray().All(x => x == (Half)0), "单分量转换清空对齐行");
        check(Rk3568Activation.InRange(input), "有限 F16 范围内的激活允许使用 NPU");
        for (int i = 0; i < input.Length; i++)
        {
            Half expected = (Half)input[i];
            Half residual = (Half)((input[i] - (float)expected) * Rk3568Activation.Scale);
            check(BitConverter.HalfToUInt16Bits(converted[i]) == BitConverter.HalfToUInt16Bits(expected)
                && BitConverter.HalfToUInt16Bits(single[i]) == BitConverter.HalfToUInt16Bits(expected)
                && BitConverter.HalfToUInt16Bits(output[i]) == BitConverter.HalfToUInt16Bits(expected)
                && BitConverter.HalfToUInt16Bits(output[i + stride]) == BitConverter.HalfToUInt16Bits(residual), "设备布局与标量高位、残差位模式一致");
        }
        for (int group = 0; group < 2; group++)
        {
            check(output.AsSpan(group * stride + input.Length, stride - input.Length).ToArray().All(value => value == (Half)0), "补齐的设备输入行为零");
        }
        foreach (float value in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity, 65505f, -65505f })
        {
            check(!Rk3568Activation.InRange([0, 0, value, 0, 0]) && !Rk3568Activation.InRange([0, 0, 0, 0, value]), "异常激活在向量和尾部都回退");
        }
        foreach (float value in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity, 65505f, -65505f })
        {
            padded[^1] = value;
            check(!Rk3568Activation.TryWriteHalf(padded, converted), "融合检查拒绝越界的最后一个通道");
        }
        var exact = Enumerable.Range(0, 65536).Select(i => (float)BitConverter.UInt16BitsToHalf((ushort)i)).Where(float.IsFinite).ToArray();
        var weights = new Half[exact.Length];
        foreach (float[]? bias in new float[]?[] { null, [-1f, 0f, 0.5f, -0f, 1f, -0.25f, 2f, 0f], new float[16], Enumerable.Range(0, 2048).Select(i => i % 9 - 4.5f).ToArray() })
        {
            const int rows = 7;
            int width = bias?.Length ?? 8;
            var source = Enumerable.Range(0, rows * width).Select(i => i % 5 == 0 ? -0f : (i - 27f) / 11).ToArray();
            var next = Enumerable.Repeat((Half)7, 8 * width).ToArray();
            check(Rk3568Activation.ReluRows(source, bias, next, rows, width), "行主序的投影中间激活在有效范围内");
            for (int i = 0; i < next.Length; i++)
            {
                Half expected = i >= source.Length ? (Half)0 : (Half)MathF.Max(0f, bias is null ? source[i] : source[i] + bias[i % width]);
                check(BitConverter.HalfToUInt16Bits(next[i]) == BitConverter.HalfToUInt16Bits(expected), "融合偏置和激活与原始舍入及补零一致");
            }
            source[^1] = float.PositiveInfinity;
            check(!Rk3568Activation.ReluRows(source, bias, next, rows, width), "第二次投影遇到无穷大时回退");
        }
        check(Rk3568Activation.TryWriteWeight(exact, weights)
            && weights.Select(BitConverter.HalfToUInt16Bits).SequenceEqual(exact.Select(v => BitConverter.HalfToUInt16Bits((Half)v))), "全部有限权重位型都可无损上传");
        foreach (float value in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity, 65505f, MathF.BitIncrement(1f), float.Epsilon })
        {
            foreach (int index in new[] { 0, 5, 8 })
            {
                float[] invalid = Enumerable.Repeat(1f, 9).ToArray();
                invalid[index] = value;
                check(!Rk3568Activation.TryWriteWeight(invalid, weights), "非有限或有舍入损失的权重必须回退");
            }
        }
    }

    /// <summary>检查合成卷积核、膨胀卷积及跨设备块的上采样叠加，不需要板卡。</summary>
    /// <param name="check">数值检查的断言入口。</param>
    private static void CheckMelo(Action<bool, string> check)
    {
        var w = new Tensor(Enumerable.Range(0, 24).Select(i => i + 0.25f).ToArray(), [2, 4, 3]);
        var packed = Rk3568EncoderBackend.MeloKernel(w);
        for (int i = 0; i < w.Count; ++i)
        {
            check(packed.Values![i / 12 * 12 + i % 3 * 4 + i / 3 % 4] == w.Data[i], "卷积核顺序应为输出、抽头、输入");
        }
        Half[] samples = Enumerable.Range(1, 7 * 16).Select(i => (Half)i).ToArray();
        foreach (int dilation in new[] { 1, 2, 5 })
        {
            Half[] tile = Enumerable.Repeat((Half)99, 8 * 3 * 16).ToArray();
            Rk3568EncoderBackend.MeloWindow(samples, tile, 1, 6, 16, 3, dilation, dilation);
            for (int i = 0; i < tile.Length; ++i)
            {
                int frame = 1 + i / 48 + (i / 16 % 3 - 1) * dilation;
                Half expected = i < 6 * 48 && frame is >= 0 and < 7 ? samples[frame * 16 + i % 16] : (Half)0;
                check(tile[i] == expected, "抽头越过输入或超出有效块时必须填零");
            }
        }
        CheckMeloUpsample(check);
        CheckMeloNative(check);
        CheckMeloPhases(check);
        CheckMeloPair(check);
    }

    /// <summary>核对两种步长的通道重排、块间重叠与两端裁剪。</summary>
    /// <param name="check">数值检查的断言入口。</param>
    private static void CheckMeloUpsample(Action<bool, string> check)
    {
        foreach (int taps in new[] { 8, 16 })
        {
            int stride = taps == 8 ? 2 : 8;
            int pad = (taps - stride) / 2;
            var kernel = new Tensor(Enumerable.Range(0, 3 * 2 * taps).Select(i => (float)i).ToArray(), [3, 2, taps]);
            var packed = Rk3568EncoderBackend.UpsampleKernel(kernel);
            for (int i = 0; i < kernel.Count; ++i)
            {
                check(packed.Values![i % (2 * taps) * 3 + i / (2 * taps)] == kernel.Data[i], "上采样的投影列顺序必须与模型一致");
            }
            const int tile = 4;
            var result = Enumerable.Repeat(1f, 7 * stride).ToArray();
            var expected = result.ToArray();
            for (int offset = 0; offset < 7; offset += tile)
            {
                int count = Math.Min(tile, 7 - offset);
                float[] source = Enumerable.Repeat(float.NaN, tile * taps).ToArray();
                for (int t = 0; t < count; ++t)
                {
                    for (int j = 0; j < taps; ++j)
                    {
                        float sample = (offset + t) * taps + j + 1;
                        source[(j / 4 * tile + t) * 4 + j % 4] = sample;
                        int pos = (offset + t) * stride + j - pad;
                        if ((uint)pos < expected.Length)
                        {
                            expected[pos] += sample;
                        }
                    }
                }
                Rk3568EncoderBackend.AddMeloUpsample(source, tile, offset, count, taps, result);
            }
            check(result.SequenceEqual(expected), "转置卷积保留偏置、重叠及尾块的有效点");
        }
    }

    /// <summary>以标量为参照检查交错布局、补零、融合激活和溢出回退。</summary>
    /// <param name="check">数值检查的断言入口。</param>
    private static void CheckMeloNative(Action<bool, string> check)
    {
        var math = new TensorMath(2) { ShortWait = true };
        const int length = 517;
        var data = new Tensor(Enumerable.Range(0, 16 * length).Select(i => (i - 12) / 17f).ToArray(), [1, 16, length]);
        var packed = new Half[data.Count];
        check(Rk3568EncoderBackend.PackMeloNative(data, packed, math), "可表示的张量可转换为设备布局");
        for (int i = 0; i < packed.Length; ++i)
        {
            int channel = i / (4 * length) * 4 + i % 4;
            check(packed[i] == (Half)data.Data[channel * length + i / 4 % length], "四通道组的时间顺序和舍入应与标量一致");
        }
        check(Rk3568EncoderBackend.PackMeloNative(data, packed, math, 0.1f), "交错前可融合负斜率激活");
        for (int i = 0; i < packed.Length; ++i)
        {
            int channel = i / (4 * length) * 4 + i % 4;
            float value = data.Data[channel * length + i / 4 % length];
            check(packed[i] == (Half)(value < 0 ? value * 0.1f : value), "激活不能在半精度舍入后执行");
        }
        data.Data[^1] = float.NaN;
        check(!Rk3568EncoderBackend.PackMeloNative(data, packed, math), "最后一组遇到非数应回退");
        foreach (int start in new[] { -20, -2, 0, 511, 518 })
        {
            var target = Enumerable.Repeat((Half)99, 16 * 4).ToArray();
            Rk3568EncoderBackend.CopyMeloGroup(packed.AsSpan(0, 4 * length), target, start, 13);
            for (int i = 0; i < target.Length; ++i)
            {
                int pos = start * 4 + i;
                check(target[i] == (i < 52 && (uint)pos < 4 * length ? packed[pos] : (Half)0), "首末边界与整块剩余区域必须填零");
            }
        }
        float[] bias = [-2, 0.5f, 3, 0];
        var input = Enumerable.Range(0, 524).Select(i => (i - 257) / 33f).ToArray();
        var output = new Half[input.Length];
        check(Rk3568EncoderBackend.ActivateMelo(input, output, bias, 0.1f), "跨越临时缓冲区边界仍可完成激活");
        for (int i = 0; i < input.Length; ++i)
        {
            float expected = input[i] + bias[i % 4];
            check(output[i] == (Half)(expected >= 0 ? expected : expected * 0.1f), "偏置、激活和舍入的计算顺序一致");
        }
        input[^1] = 65505;
        check(!Rk3568EncoderBackend.ActivateMelo(input, output, bias, 0.1f), "激活超出范围时必须回退");
    }

    /// <summary>只允许无分支且连接关系匹配的残差块使用融合。</summary>
    /// <param name="check">数值检查的断言入口。</param>
    private static void CheckMeloPair(Action<bool, string> check)
    {
        var first = new OnnxNode("/dec/resblocks.0/a", "Conv", ["x", "w", "b"], ["a"], []);
        var activation = new OnnxNode("relu", "LeakyRelu", ["a"], ["r"], []);
        var second = new OnnxNode("/dec/resblocks.0/b", "Conv", ["r", "w2", "b2"], ["c"], []);
        var add = new OnnxNode("sum", "Add", ["c", "skip"], ["out"], []);
        var uses = new Dictionary<string, int> { ["a"] = 1, ["r"] = 1, ["c"] = 1 };
        check(Rk3568EncoderBackend.IsMeloPair(first, activation, second, add, uses), "完整的残差块应进入融合");
        check(!Rk3568EncoderBackend.IsMeloPair(first, activation, second, add with
        {
            Inputs = ["other", "skip"]
        }, uses), "不能跨过没有连接的节点");
        uses["r"] = 2;
        check(!Rk3568EncoderBackend.IsMeloPair(first, activation, second, add, uses), "其他消费者需要激活时必须保留中间结果");
    }

    /// <summary>模拟四相矩阵乘，核对跨块、补零、偏置和残差的处理顺序。</summary>
    /// <param name="check">数值检查的断言入口。</param>
    private static void CheckMeloPhases(Action<bool, string> check)
    {
        const int length = 516, cut = 512, channels = 4;
        float[] bias = [-1, 0.5f, 1, -2];
        float[] x = Enumerable.Range(0, length * channels).Select(i => (float)(i % 17 - 9)).ToArray();
        var packed = new Half[x.Length];
        check(Rk3568EncoderBackend.ActivateMelo(x, packed.AsSpan(0, 3 * length + cut), bias, 0.125f, length), "首块按四个相位写出");
        check(Rk3568EncoderBackend.ActivateMelo(x.AsSpan(4 * cut), packed.AsSpan(cut), bias, 0.125f, length), "尾块保留之前的相位数据");
        foreach (int taps in new[] { 3, 7, 11 })
        {
            int width = (taps + 3) * channels;
            var kernel = new Tensor(Enumerable.Range(0, channels * channels * taps).Select(i => (float)(i % 7 - 3)).ToArray(), [channels, channels, taps]);
            float[] w = Rk3568EncoderBackend.FourPhaseKernel(kernel).Values!;
            var cols = new Half[width * length / 4];
            for (int tap = 0; tap < taps + 3; tap++)
            {
                int shift = tap - taps / 2;
                Rk3568EncoderBackend.CopyMeloGroup(packed.AsSpan((shift & 3) * length, length),
                    cols.AsSpan(tap * length, length), shift >> 2, length / 4);
            }
            for (int output = 0; output < channels; output++)
            {
                var sums = new float[length];
                var expected = new float[length];
                for (int t = 0; t < length; t++)
                {
                    for (int k = 0; k < width; k++)
                    {
                        int column = k / channels * length + (t / 4) * channels + k % channels;
                        sums[t] += (float)cols[column] * w[(output * 4 + (t & 3)) * width + k];
                    }
                    for (int tap = 0; tap < taps; tap++)
                    {
                        int pos = t + tap - taps / 2;
                        if ((uint)pos >= length)
                        {
                            continue;
                        }
                        for (int input = 0; input < channels; input++)
                        {
                            float v = x[pos * channels + input] + bias[input];
                            expected[t] += (v < 0 ? v * 0.125f : v) * kernel.Data[(output * channels + input) * taps + tap];
                        }
                    }
                    expected[t] += bias[output] + x[t];
                }
                var result = new float[length];
                Rk3568EncoderBackend.ReadMeloPhase(sums, bias[output], x, result);
                check(result.AsSpan().SequenceEqual(expected), "四相卷积与逐点卷积一致，首尾无跨相污染");
            }
        }
        check(!Rk3568EncoderBackend.ActivateMelo(x, packed, bias, 0.125f, length - 4), "拒绝相互重叠的相位");
        x[^1] = float.PositiveInfinity;
        check(!Rk3568EncoderBackend.ActivateMelo(x, packed, bias, 0.125f, length), "尾块包含无穷值时回退");
    }
}
