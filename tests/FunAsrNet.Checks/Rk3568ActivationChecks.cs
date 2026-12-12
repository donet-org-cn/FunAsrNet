namespace FunAsrNet.Checks;

/// <summary>对照标量 Half 检查 RK3568 输入的双分量编码与回退范围。</summary>
internal static class Rk3568ActivationChecks
{
    /// <summary>覆盖半精度全部有限位型、相邻浮点数、平局、尾行以及越界值。</summary>
    /// <param name="check">数值检查的断言入口。</param>
    internal static void Run(Action<bool, string> check)
    {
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
}
