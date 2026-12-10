using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using FunAsrNet;

namespace FunAsrNet.Checks;

/// <summary>逐位对照紧凑权重、完整 FP32 投影和加载器的回退。</summary>
internal static class BfloatProjectionChecks
{
    /// <summary>覆盖完整 FP32 位模式、分块读取、共享数组和真实解码矩阵形状。</summary>
    /// <param name="check">记录数值断言和失败原因。</param>
    internal static void Run(Action<bool, string> check)
    {
        var bitPatterns = Enumerable.Range(0, 65536).Select(i => (uint)i << 16).ToArray();
        foreach (int altered in new[] { -1, 0, 32773, 65535 })
        {
            var bits = (uint[])bitPatterns.Clone();
            if (altered >= 0)
            {
                bits[altered] |= 1;
            }
            var w = new Weight("exact-words", [256, 256]);
            using var stream = new MemoryStream(MemoryMarshal.AsBytes(bits.AsSpan()).ToArray());
            w.ReadCompactFloat(stream, bits.Length);
            check((w.BfloatWords is not null) == (altered == -1), "低半字含非零位时回退到原矩阵");
            var shared = new float[4][];
            Parallel.For(0, shared.Length, i => shared[i] = w.Values!);
            check(shared.All(values => ReferenceEquals(values, shared[0])), "并发读取返回同一个可访问的浮点数组");
            check(w.BfloatWords is null && bits.AsSpan().SequenceEqual(MemoryMarshal.Cast<float, uint>(shared[0].AsSpan())), "所有高半字及回退的低位逐位还原");
        }

        if (!Avx2.IsSupported || !Fma.IsSupported)
        {
            return;
        }
        const int width = 128, rows = 20;
        var random = new Random(12102026);
        var values = Enumerable.Range(0, width * rows).Select(_ =>
            BitConverter.UInt32BitsToSingle(BitConverter.SingleToUInt32Bits(random.NextSingle() - 0.5f) & 0xffff0000u)).ToArray();
        var reference = new Weight("full", [width, rows]) { Values = values };
        var compact = new Weight("compact", [width, rows]);
        using var source = new MemoryStream(MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
        compact.ReadCompactFloat(source, values.Length);
        check(compact.Row(rows - 1).AsSpan().SequenceEqual(reference.Row(rows - 1)) && compact.BfloatWords is not null, "读取单行只展开该行");
        var math = new TensorMath(4);
        foreach (int frames in new[] { 1, 2, 3, 4, 15, 16, 17, 32, 35 })
        {
            var input = Enumerable.Range(0, frames * width).Select(_ => random.NextSingle() - 0.5f).ToArray();
            var expected = math.Linear(input, frames, reference);
            var actual = math.Linear(input, frames, compact);
            check(MemoryMarshal.AsBytes(actual.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())), $"紧凑 FP32 投影逐位一致，帧数 {frames}");
        }
        compact.Values![0] = 12345.25f;
        var firstColumn = new float[width];
        firstColumn[0] = 1;
        check(math.Linear(firstColumn, 1, compact)[0] == 12345.25f, "读取并修改公开权重后不使用旧的紧凑表示");
    }
}
