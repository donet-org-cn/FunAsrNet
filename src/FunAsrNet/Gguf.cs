using System.Text;
using System.Runtime.InteropServices;
using System.Buffers;

namespace FunAsrNet;

/// <summary>
/// 读取 GGUF v2/v3 元数据和张量；维度采用最内层优先的 GGML 顺序。
/// </summary>
public sealed class Gguf
{
    /// <summary>
    /// GGUF 元数据集合，模型发布后按只读方式使用。
    /// </summary>
    public Dictionary<string, object> Metadata { get; } = new(StringComparer.Ordinal);
    /// <summary>
    /// 按名称索引的模型权重，布局准备必须在发布给工作线程前完成。
    /// </summary>
    public Dictionary<string, Weight> Tensors { get; } = new(StringComparer.Ordinal);

    /// <summary>
    /// 读取整数元数据或节点属性，缺失时使用默认值。
    /// </summary>
    /// <param name="key">GGUF 元数据键或命令行选项名。</param>
    /// <param name="fallback">键或属性不存在时采用的默认值。</param>
    /// <returns>计算得到的整数结果。</returns>
    public int Int(string key, int fallback) => Metadata.TryGetValue(key, out var v) ? Convert.ToInt32(v) : fallback;
    /// <summary>
    /// 读取浮点元数据或节点属性，缺失时使用默认值。
    /// </summary>
    /// <param name="key">GGUF 元数据键或命令行选项名。</param>
    /// <param name="fallback">键或属性不存在时采用的默认值。</param>
    /// <returns>计算得到的标量数值。</returns>
    public float Float(string key, float fallback) => Metadata.TryGetValue(key, out var v) ? Convert.ToSingle(v) : fallback;
    /// <summary>按模型权重名称取得已加载的张量。</summary>
    /// <param name="key">GGUF 中的权重名称。</param>
    /// <returns>由模型拥有的权重；发布给并发上下文后不得修改。</returns>
    public Weight this[string key] => Tensors[key];
    /// <summary>
    /// 读取 GGUF v2/v3 元数据和张量；维度采用最内层优先的 GGML 顺序。
    /// </summary>
    /// <param name="path">输入或输出文件的路径。</param>
    public Gguf(string path) : this(path, false)
    {
    }

    /// <summary>可选保留编码器的原始半精度矩阵，以减少设备推理时的主机常驻内存。</summary>
    /// <param name="path">模型文件路径。</param>
    /// <param name="compactEncoder">仅延后展开原始 F16 编码器投影权重。</param>
    public Gguf(string path, bool compactEncoder)
    {
        bool compactProjection = System.Runtime.Intrinsics.X86.Avx2.IsSupported
            && Environment.GetEnvironmentVariable("FUNASRNET_BF16_CACHE") != "0"
            && Environment.GetEnvironmentVariable("FUNASRNET_LEGACY_KERNELS") != "1"
            && Environment.GetEnvironmentVariable("FUNASRNET_FLOAT_ROWS4") != "0";
        bool profile = Environment.GetEnvironmentVariable("FUNASRNET_PROFILE_LOAD") == "1";
        var timer = profile ? System.Diagnostics.Stopwatch.StartNew() : null;
        long readTicks = 0, unpackTicks = 0, allocateTicks = 0;
        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream, Encoding.UTF8);
        if (reader.ReadUInt32() != 0x46554747)
        {
            throw new InvalidDataException("Not a GGUF model");
        }

        uint version = reader.ReadUInt32();
        if (version is not (2 or 3))
        {
            throw new NotSupportedException($"GGUF version {version}");
        }

        int tensorCount = checked((int)reader.ReadUInt64()), metadataCount = checked((int)reader.ReadUInt64());
        for (int i = 0; i < metadataCount; ++i)
        {
            Metadata.Add(ReadString(reader), ReadValue(reader, reader.ReadUInt32()));
        }

        var descriptors = new List<(string Name, int[] Shape, uint Type, long Offset)>();
        for (int i = 0; i < tensorCount; ++i)
        {
            string name = ReadString(reader);
            int dimensions = checked((int)reader.ReadUInt32());
            if (dimensions is < 1 or > 4)
            {
                throw new InvalidDataException("Invalid tensor rank");
            }

            int[] shape = new int[dimensions];
            for (int j = 0; j < shape.Length; ++j)
            {
                shape[j] = checked((int)reader.ReadUInt64());
            }

            descriptors.Add((name, shape, reader.ReadUInt32(), checked((long)reader.ReadUInt64())));
        }

        int alignment = Int("general.alignment", 32);
        if (alignment <= 0)
        {
            throw new InvalidDataException("Invalid alignment");
        }

        long dataStart = (stream.Position + alignment - 1) / alignment * alignment;
        if (profile)
        {
            Console.Error.WriteLine($"GGUF metadata {Path.GetFileName(path)}: {timer!.Elapsed.TotalSeconds:F6}s");
        }
        foreach (var d in descriptors)
        {
            int count = 1;
            foreach (int n in d.Shape)
            {
                count = checked(count * n);
            }

            stream.Position = checked(dataStart + d.Offset);
            var weight = new Weight(d.Name, d.Shape);
            if (d.Type == 0)
            {
                if (compactProjection && d.Shape.Length == 2 && count >= 65536 && d.Shape[0] % 16 == 0 && d.Shape[1] % 4 == 0
                    && (d.Name.StartsWith("blk.", StringComparison.Ordinal) || d.Name == "output.weight"))
                {
                    weight.ReadCompactFloat(stream, count);
                }
                else
                {
                    weight.Values = GC.AllocateUninitializedArray<float>(count);
                    stream.ReadExactly(MemoryMarshal.AsBytes(weight.Values.AsSpan()));
                }
            }
            else if (d.Type == 1 && compactEncoder && d.Shape.Length == 2 && count >= 65536
                && (d.Name.StartsWith("audio_encoder.", StringComparison.Ordinal) || d.Name.StartsWith("audio_adaptor.", StringComparison.Ordinal)))
            {
                var halves = GC.AllocateUninitializedArray<Half>(count);
                stream.ReadExactly(MemoryMarshal.AsBytes(halves.AsSpan()));
                weight.HalfStorage = halves;
            }
            else if (d.Type == 1)
            {
                weight.Values = GC.AllocateUninitializedArray<float>(count);
                byte[] raw = ArrayPool<byte>.Shared.Rent(128 * 1024);
                try
                {
                    for (int offset = 0; offset < count;)
                    {
                        int items = Math.Min(count - offset, raw.Length / 2);
                        var bytes = raw.AsSpan(0, items * 2);
                        stream.ReadExactly(bytes);
                        TensorMath.ConvertHalfToSingle(MemoryMarshal.Cast<byte, Half>(bytes), weight.Values.AsSpan(offset, items));
                        offset += items;
                    }
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(raw);
                }
            }
            else if (d.Type == 8)
            {
                if (d.Shape[0] % 32 != 0)
                {
                    throw new InvalidDataException("Q8_0 row not aligned");
                }

                int blocks = count / 32;
                long tick = profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                weight.Quantized = GC.AllocateUninitializedArray<sbyte>(count);
                weight.Scales = GC.AllocateUninitializedArray<float>(blocks);
                if (profile)
                {
                    allocateTicks += System.Diagnostics.Stopwatch.GetTimestamp() - tick;
                }
                byte[] raw = ArrayPool<byte>.Shared.Rent(34 * 4096);
                try
                {
                    for (int offset = 0; offset < blocks;)
                    {
                        int batch = Math.Min(blocks - offset, raw.Length / 34);
                        var bytes = raw.AsSpan(0, batch * 34);
                        tick = profile ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                        stream.ReadExactly(bytes);
                        if (profile)
                        {
                            readTicks += System.Diagnostics.Stopwatch.GetTimestamp() - tick;
                            tick = System.Diagnostics.Stopwatch.GetTimestamp();
                        }
                        TensorMath.UnpackQ8Model(bytes, weight.Quantized.AsSpan(offset * 32, batch * 32), weight.Scales.AsSpan(offset, batch));
                        if (profile)
                        {
                            unpackTicks += System.Diagnostics.Stopwatch.GetTimestamp() - tick;
                        }
                        offset += batch;
                    }
                }
                finally
                {
                    ArrayPool<byte>.Shared.Return(raw);
                }
            }
            else
            {
                throw new NotSupportedException($"Tensor {d.Name}: GGML type {d.Type}; use the preserved F16 encoder / Q8_0 decoder");
            }

            Tensors.Add(d.Name, weight);
        }
        if (profile)
        {
            Console.Error.WriteLine($"GGUF total {Path.GetFileName(path)}: {timer!.Elapsed.TotalSeconds:F6}s; Q8 read/allocate/unpack {readTicks / (double)System.Diagnostics.Stopwatch.Frequency:F6}/{allocateTicks / (double)System.Diagnostics.Stopwatch.Frequency:F6}/{unpackTicks / (double)System.Diagnostics.Stopwatch.Frequency:F6}s");
        }
    }

    /// <summary>
    /// 读取 GGUF 长度前缀 UTF-8 字符串。
    /// </summary>
    /// <param name="reader">用于读取 GGUF 数据的二进制读取器。</param>
    /// <returns>完成处理后的文本。</returns>
    private static string ReadString(BinaryReader reader)
    {
        int n = checked((int)reader.ReadUInt64());
        if (n > 64 * 1024 * 1024)
        {
            throw new InvalidDataException("Oversized GGUF string");
        }

        if (n <= 256)
        {
            // 词表和合并规则主要是短字符串，避免每项再分配一个临时字节数组。
            Span<byte> buffer = stackalloc byte[n];
            reader.BaseStream.ReadExactly(buffer);
            return Encoding.UTF8.GetString(buffer);
        }

        byte[] bytes = reader.ReadBytes(n);
        if (bytes.Length != n)
        {
            throw new EndOfStreamException();
        }

        return Encoding.UTF8.GetString(bytes);
    }

    /// <summary>
    /// 根据 GGUF 类型标签读取一个元数据值。
    /// </summary>
    /// <param name="r">用于读取 GGUF 数据的二进制读取器。</param>
    /// <param name="type">GGUF 元数据的类型标签。</param>
    /// <returns>调用成功时返回的结果；失败通过异常报告。</returns>
    private static object ReadValue(BinaryReader r, uint type) => type switch
    {
        0 => r.ReadByte(),
        1 => r.ReadSByte(),
        2 => r.ReadUInt16(),
        3 => r.ReadInt16(),
        4 => r.ReadUInt32(),
        5 => r.ReadInt32(),
        6 => r.ReadSingle(),
        7 => r.ReadBoolean(),
        8 => ReadString(r),
        9 => ReadArray(r),
        10 => r.ReadUInt64(),
        11 => r.ReadInt64(),
        12 => r.ReadDouble(),
        _ => throw new InvalidDataException($"Unknown GGUF metadata type {type}")
    };
    /// <summary>
    /// 根据元素类型和长度读取 GGUF 元数据数组。
    /// </summary>
    /// <param name="r">用于读取 GGUF 数据的二进制读取器。</param>
    /// <returns>调用成功时返回的结果；失败通过异常报告。</returns>
    private static object[] ReadArray(BinaryReader r)
    {
        uint type = r.ReadUInt32();
        int n = checked((int)r.ReadUInt64());
        var result = new object[n];
        for (int i = 0; i < n; ++i)
        {
            result[i] = ReadValue(r, type);
        }

        return result;
    }
}

/// <summary>
/// 模型权重及其计算布局；加载完成后只允许在发布前准备布局。
/// </summary>
/// <param name="name">待访问的命名权重、属性或跟踪项目。</param>
/// <param name="shape">按行主序排列的目标维度数组。</param>
public sealed partial class Weight(string name, int[] shape)
{
    /// <summary>
    /// 模型中的唯一权重名称。
    /// </summary>
    public string Name { get; } = name;
    /// <summary>是否仅供本次投影使用；GPU 应复用临时上传缓冲，而非把动态矩阵保留在权重缓存。</summary>
    public bool IsTransient
    {
        get; internal set;
    }
    /// <summary>
    /// 张量维度数组；视图共享时不得通过修改维度破坏其他使用者。
    /// </summary>
    public int[] Shape { get; } = shape;
    /// <summary>
    /// 可访问的 FP32 权重数组，首次访问紧凑矩阵时按原位模式展开。
    /// </summary>
    public float[]? Values
    {
        get => _floatValues ?? MaterializeHalf() ?? MaterializeBfloat();
        internal set
        {
            HalfStorage = null;
            _bfloatWords = null;
            _floatValues = value;
        }
    }
    /// <summary>
    /// Q8 权重整数存储；对应的缩放因子位于 Scales。
    /// </summary>
    public sbyte[]? Quantized
    {
        get; internal set;
    }
    /// <summary>
    /// Q8 权重每 32 个元素的缩放因子。
    /// </summary>
    public float[]? Scales
    {
        get; internal set;
    }
    /// <summary>
    /// 每个权重行的元素数量。
    /// </summary>
    public int Columns => Shape[0];
    /// <summary>
    /// 权重矩阵的输出通道数量。
    /// </summary>
    public int Rows => Shape.Length > 1 ? Shape[1] : 1;

    /// <summary>
    /// 读取指定权重行并还原为浮点数组。
    /// </summary>
    /// <param name="index">从零开始的行、元素或任务索引。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    public float[] Row(int index)
    {
        var row = new float[Columns];
        CopyRow(index, row);
        return row;
    }

    /// <summary>
    /// 将指定权重行解码到调用方缓冲区，避免返回数组分配。
    /// </summary>
    /// <param name="index">从零开始的行、元素或任务索引。</param>
    /// <param name="destination">由调用方提供且容量足够的输出视图。</param>
    public void CopyRow(int index, Span<float> destination)
    {
        if (FloatInterleaved || QuantizedInterleaved)
        {
            CopyInterleavedRow(index, destination);
            return;
        }

        if (HalfStorage is { } halves)
        {
            TensorMath.ConvertHalfToSingle(halves.AsSpan(index * Columns, Columns), destination[..Columns]);
            return;
        }
        if (BfloatWords is { } words)
        {
            ExpandBfloat(words.AsSpan(index * Columns, Columns), destination[..Columns]);
            return;
        }
        if (Values is not null)
        {
            Values.AsSpan(index * Columns, Columns).CopyTo(destination);
            return;
        }

        int offset = index * Columns;
        for (int j = 0; j < Columns; ++j)
        {
            destination[j] = Quantized![offset + j] * Scales![(offset + j) / 32];
        }
    }
}
