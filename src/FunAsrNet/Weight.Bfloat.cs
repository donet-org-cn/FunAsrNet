using System.Buffers;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace FunAsrNet;

/// <summary>原 FP32 矩阵的低十六位全为零时，仅保留高半字，读取原数组时无损展开。</summary>
public sealed partial class Weight
{
    private volatile float[]? _floatValues;
    private volatile ushort[]? _bfloatWords;
    internal volatile Half[]? HalfStorage;

    /// <summary>获取尚未物化的只读紧凑矩阵；外部取得原数组后所有计算均使用该数组。</summary>
    internal ushort[]? BfloatWords => _bfloatWords;

    /// <summary>取得实际存储的浮点矩阵，供后端选择无损上传布局。</summary>
    internal Array? FloatStorage => (Array?)_bfloatWords ?? (Array?)HalfStorage ?? _floatValues;

    /// <summary>仅在回退到 CPU 或显式读取全部权重时展开设备矩阵。</summary>
    private float[]? MaterializeHalf()
    {
        if (HalfStorage is not { } halves)
        {
            return _floatValues;
        }
        lock (halves)
        {
            if (_floatValues is null)
            {
                var values = GC.AllocateUninitializedArray<float>(halves.Length);
                TensorMath.ConvertHalfToSingle(halves, values);
                _floatValues = values;
                HalfStorage = null;
            }
            return _floatValues;
        }
    }

    /// <summary>分批读取 FP32 矩阵；首个不能精确压缩的值使整份矩阵切回原始存储。</summary>
    /// <param name="stream">已定位到矩阵起点的模型流。</param>
    /// <param name="count">已校验的矩阵元素数量。</param>
    internal void ReadCompactFloat(Stream stream, int count)
    {
        const int chunkSize = 32 * 1024;
        var buffer = ArrayPool<uint>.Shared.Rent(chunkSize);
        try
        {
            ushort[]? packed = null;
            for (int start = 0; start < count;)
            {
                var block = buffer.AsSpan(0, Math.Min(chunkSize, count - start));
                stream.ReadExactly(MemoryMarshal.AsBytes(block));
                if (!HasZeroLowWords(block))
                {
                    var values = GC.AllocateUninitializedArray<float>(count);
                    if (packed is not null)
                    {
                        ExpandBfloat(packed.AsSpan(0, start), values);
                    }
                    MemoryMarshal.Cast<uint, float>(block).CopyTo(values.AsSpan(start));
                    stream.ReadExactly(MemoryMarshal.AsBytes(values.AsSpan(start + block.Length)));
                    _floatValues = values;
                    return;
                }
                packed ??= GC.AllocateUninitializedArray<ushort>(count);
                PackHighWords(block, packed.AsSpan(start, block.Length));
                start += block.Length;
            }
            _bfloatWords = packed;
        }
        finally
        {
            ArrayPool<uint>.Shared.Return(buffer);
        }
    }

    /// <summary>检查低半字，包含负零、次正规数及 NaN 的原始位模式。</summary>
    /// <param name="bits">尚未转换的 FP32 位模式。</param>
    /// <returns>每个值能用高十六位精确表示时为真。</returns>
    private static bool HasZeroLowWords(ReadOnlySpan<uint> bits)
    {
        ref uint source = ref MemoryMarshal.GetReference(bits);
        int i = 0;
        for (; i <= bits.Length - 8; i += 8)
        {
            if ((Vector256.LoadUnsafe(ref source, (nuint)i) & Vector256.Create(0xffffu)) != Vector256<uint>.Zero)
            {
                return false;
            }
        }
        for (; i < bits.Length; i++)
        {
            if ((bits[i] & 0xffff) != 0)
            {
                return false;
            }
        }
        return true;
    }

    /// <summary>保留已通过精确检查的高半字。</summary>
    /// <param name="bits">浮点数的原始位模式。</param>
    /// <param name="packed">长度与输入相同的输出区。</param>
    private static void PackHighWords(ReadOnlySpan<uint> bits, Span<ushort> packed)
    {
        ref uint source = ref MemoryMarshal.GetReference(bits);
        int i = 0;
        for (; i <= bits.Length - 16; i += 16)
        {
            var lo = Vector256.LoadUnsafe(ref source, (nuint)i) >> 16;
            var hi = Vector256.LoadUnsafe(ref source, (nuint)(i + 8)) >> 16;
            Vector256.Narrow(lo, hi).StoreUnsafe(ref packed[i]);
        }
        for (; i < bits.Length; i++)
        {
            packed[i] = (ushort)(bits[i] >> 16);
        }
    }

    /// <summary>按需恢复可公开访问的 FP32 数组，共享同一权重的调用者收到同一个引用。</summary>
    /// <returns>完整原数组；量化权重没有浮点存储时为空。</returns>
    private float[]? MaterializeBfloat()
    {
        var words = _bfloatWords;
        if (words is null)
        {
            return _floatValues;
        }
        lock (words)
        {
            if (_floatValues is null)
            {
                var values = GC.AllocateUninitializedArray<float>(words.Length);
                ExpandBfloat(words, values);
                _floatValues = values;
                _bfloatWords = null;
            }
            return _floatValues;
        }
    }

    /// <summary>将存储的高半字还原至完整 FP32 位模式。</summary>
    /// <param name="words">一段完整矩阵或连续行。</param>
    /// <param name="values">足以容纳所有恢复值的输出区。</param>
    internal static void ExpandBfloat(ReadOnlySpan<ushort> words, Span<float> values)
    {
        ref ushort source = ref MemoryMarshal.GetReference(words);
        int i = 0;
        for (; i <= words.Length - 16; i += 16)
        {
            var packed = Vector256.LoadUnsafe(ref source, (nuint)i);
            (Vector256.WidenLower(packed).AsUInt32() << 16).AsSingle().StoreUnsafe(ref values[i]);
            (Vector256.WidenUpper(packed).AsUInt32() << 16).AsSingle().StoreUnsafe(ref values[i + 8]);
        }
        for (; i < words.Length; i++)
        {
            values[i] = BitConverter.UInt32BitsToSingle((uint)words[i] << 16);
        }
    }
}
