using System.Runtime.InteropServices;
using FunAsrNet.Vulkan;

namespace FunAsrNet.Benchmarks;

/// <summary>验证原精度分组、专用矩阵内核及 GPU 缓存重新上传的正确性。</summary>
internal static class FloatGpuChecks
{
    /// <summary>与通用 FP32 着色器及独立 CPU 参考比较，包含尾部和缓存淘汰。</summary>
    /// <param name="gpu">调用方拥有的真实 GPU 后端，最低工作量设置为零。</param>
    /// <returns>完成的数值断言数量。</returns>
    internal static int Run(VulkanFloatBackend gpu)
    {
        string? option = Environment.GetEnvironmentVariable("FUNASRNET_VULKAN_SPECIALIZED_FLOAT");
        VulkanFloatBackend reference;
        try
        {
            Environment.SetEnvironmentVariable("FUNASRNET_VULKAN_SPECIALIZED_FLOAT", "0");
            reference = new VulkanFloatBackend(4L * 1024 * 1024) { MinimumOperations = 0 };
        }
        finally
        {
            Environment.SetEnvironmentVariable("FUNASRNET_VULKAN_SPECIALIZED_FLOAT", option);
        }
        using var lifetime = reference;
        var math = new TensorMath(4) { FloatBackend = gpu };
        var original = new TensorMath(4) { FloatBackend = reference };
        var random = new Random(211109);
        int checks = CheckPacked(math) + CheckPacked(original);
        foreach (int frames in new[] { 1, 3, 17, 33 })
        {
            foreach (int width in new[] { 19, 65, 513, 1024, 1057, 3073 })
            {
                var input = Enumerable.Range(0, width * frames).Select(_ => (float)(random.NextDouble() - 0.5)).ToArray();
                var weights = new[] { 7, 65, 129 }.Select(rows => new Weight("float-gpu-group", [width, rows])
                {
                    Values = Enumerable.Range(0, width * rows).Select(_ => (float)(random.NextDouble() - 0.5)).ToArray()
                }).ToArray();
                float[][] grouped = math.LinearMany(input, frames, weights);
                for (int which = 0; which < weights.Length; which++)
                {
                    float[] separate = math.Linear(input, frames, weights[which]);
                    float[] prior = original.Linear(input, frames, weights[which]);
                    for (int i = 0; i < separate.Length; i++)
                    {
                        if (BitConverter.SingleToInt32Bits(grouped[which][i]) != BitConverter.SingleToInt32Bits(separate[i]))
                        {
                            throw new InvalidDataException("FP32 合并与独立 GPU 投影的位结果不同。");
                        }
                        if (!float.IsFinite(separate[i]) || Math.Abs(separate[i] - prior[i]) > 0.0002 * Math.Max(1, Math.Abs(prior[i])))
                        {
                            throw new InvalidDataException("FP32 专用内核超过原始精度容差。");
                        }
                        if (frames >= 16 && BitConverter.SingleToInt32Bits(separate[i]) != BitConverter.SingleToInt32Bits(prior[i]))
                        {
                            throw new InvalidDataException("FP32 分块矩阵改变了逐列 FMA 顺序。");
                        }
                        checks += 3;
                    }
                }
                var pressure = new Weight("eviction-pressure", [1024, 896]) { Values = new float[1024 * 896] };
                math.Linear(new float[1024], 1, pressure);
                var repeated = math.LinearMany(input, frames, weights);
                for (int which = 0; which < weights.Length; which++)
                {
                    for (int i = 0; i < repeated[which].Length; i++)
                    {
                        if (BitConverter.SingleToInt32Bits(repeated[which][i]) != BitConverter.SingleToInt32Bits(grouped[which][i]))
                        {
                            throw new InvalidDataException("FP32 分组权重淘汰后重新上传结果不同。");
                        }
                        checks++;
                    }
                }
            }
        }
        return checks;
    }

    /// <summary>对照同一 GPU 管线上的完整和紧凑权重，覆盖单帧、预填充和混合精度来源的分组。</summary>
    /// <param name="math">使用专用或通用 Vulkan 管线的线性算子。</param>
    /// <returns>通过逐位比较的浮点输出数量。</returns>
    private static int CheckPacked(TensorMath math)
    {
        const int width = 1024, rows = 64;
        var random = new Random(1210);
        var full = new Weight[2];
        var compact = new Weight[2];
        for (int i = 0; i < full.Length; i++)
        {
            var values = Enumerable.Range(0, width * rows).Select(_ =>
                BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(random.NextSingle() - 0.5f) & 0xffff0000u)).ToArray();
            full[i] = new Weight("full-gpu", [width, rows]) { Values = values };
            compact[i] = new Weight("compact-gpu", [width, rows]);
            using var stream = new MemoryStream(MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
            compact[i].ReadCompactFloat(stream, values.Length);
        }
        Weight[] mixed = [compact[0], full[1]];
        var bias = new Weight("bias-gpu", [rows]) { Values = Enumerable.Repeat(0.125f, rows).ToArray() };
        int count = 0;
        foreach (int frames in new[] { 1, 3, 7, 16, 33 })
        {
            var input = Enumerable.Range(0, frames * width).Select(_ => random.NextSingle() - 0.5f).ToArray();
            var expected = math.LinearMany(input, frames, full);
            foreach (var group in new[] { compact, mixed })
            {
                var actual = math.LinearMany(input, frames, group);
                for (int i = 0; i < actual.Length; i++)
                {
                    count += CompareBits(expected[i], actual[i]);
                }
            }
            count += CompareBits(math.Linear(input, frames, full[0], bias), math.Linear(input, frames, compact[0], bias));
            if (compact.Any(weight => weight.BfloatWords is null))
            {
                throw new InvalidDataException("紧凑 GPU 计算展开了主机权重。");
            }
        }
        // 公开访问物化主机数组后，已经上传的同组权重仍以设备缓存的实际格式读取。
        _ = compact[0].Values;
        var one = Enumerable.Repeat(0.125f, width).ToArray();
        count += CompareBits(math.LinearMany(one, 1, full)[0], math.LinearMany(one, 1, compact)[0]);
        return count;
    }

    /// <summary>比较包括浮点符号位在内的完整 GPU 输出。</summary>
    /// <param name="expected">同一管线读取常规 FP32 权重的参考输出。</param>
    /// <param name="actual">同一管线读取紧凑权重的输出。</param>
    /// <returns>通过比较的元素数。</returns>
    private static int CompareBits(float[] expected, float[] actual)
    {
        if (!MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
        {
            throw new InvalidDataException("GPU 紧凑权重改变了投影结果。");
        }
        return actual.Length;
    }
}
