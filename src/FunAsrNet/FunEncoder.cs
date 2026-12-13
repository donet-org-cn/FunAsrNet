using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace FunAsrNet;

/// <summary>
/// Fun-ASR 音频编码器，保留 F16 权重语义并使用托管矩阵内核。
/// </summary>
public sealed class FunEncoder
{
    private readonly Gguf _model;
    private readonly TensorMath _math;
    private readonly int _width, _heads, _kernel, _layers, _tpLayers, _adaptorLayers, _adaptorHeads;
    private static float[] _positions = [];
    private static readonly object PositionLock = new();
    /// <summary>
    /// 音频编码器输出嵌入的通道数量。
    /// </summary>
    public int OutputWidth
    {
        get;
    }
    /// <summary>
    /// 可选的中间张量观察回调，仅供验证使用；开启后会产生额外快照分配。
    /// </summary>
    public Action<string, float[]>? Trace
    {
        get; set;
    }

    /// <summary>
    /// Fun-ASR 音频编码器，保留 F16 权重语义并使用托管矩阵内核。
    /// </summary>
    /// <param name="model">已加载的模型及其权重；发布给并发上下文后不得修改权重。</param>
    /// <param name="math">用于矩阵与向量运算的托管计算内核。</param>
    public FunEncoder(Gguf model, TensorMath math)
    {
        _model = model;
        _math = math;
        // 交错浮点内核使用 ARM64 NEON；x64 保留行主序以使用 AVX2/FMA，避免标量回退。
        if (math.Simd && math.Optimized && AdvSimd.Arm64.IsSupported && math.FloatBackend is not Rk3568EncoderBackend
            && Environment.GetEnvironmentVariable("FUNASRNET_INTERLEAVE") != "0" && Environment.GetEnvironmentVariable("FUNASRNET_FLOAT_INTERLEAVE") != "0")
        {
            foreach (var w in model.Tensors.Values)
            {
                if (w.Shape.Length == 2 && w.Columns >= 128 && w.Rows >= 128)
                {
                    w.PrepareInterleaved();
                }
            }
        }

        _width = model.Int("funasr.enc.output_size", 512);
        _heads = model.Int("funasr.enc.attention_heads", 4);
        _kernel = model.Int("funasr.enc.kernel_size", 11);
        _layers = model.Int("funasr.enc.num_blocks", 50);
        _tpLayers = model.Int("funasr.enc.tp_blocks", 20);
        OutputWidth = model.Int("funasr.adp.llm_dim", 1024);
        _adaptorLayers = model.Int("funasr.adp.n_layer", 2);
        _adaptorHeads = model.Int("funasr.adp.attention_heads", 8);
    }

    /// <summary>
    /// 根据模型指定层的参数执行编码器归一化。
    /// </summary>
    /// <param name="x">连续存储的输入张量或向量。</param>
    /// <param name="prefix">模型层的名称前缀。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    private float[] Norm(float[] x, string prefix)
    {
        long start = _math.LinearMeasured is null ? 0 : System.Diagnostics.Stopwatch.GetTimestamp();
        var result = _math.NormalizeRows(x, _model[prefix + ".weight"].Columns, _model[prefix + ".weight"].Values!, _model[prefix + ".bias"].Values!, 1e-5f);
        _math.LinearMeasured?.Invoke($"EncNorm {x.Length} {prefix}", System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds);
        return result;
    }

    /// <summary>
    /// 计算多头注意力的分数、归一化概率与加权值。
    /// </summary>
    /// <param name="q">查询张量或分组量化后的激活缓冲区。</param>
    /// <param name="k">按帧和注意力头排列的键张量。</param>
    /// <param name="v">按帧排列的值张量或待归约向量。</param>
    /// <param name="frames">输入或输出的时间帧数，具体布局由所在算子定义。</param>
    /// <param name="width">每一输入行的元素数量。</param>
    /// <param name="heads">注意力头数量。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    private float[] Attention(float[] q, float[] k, float[] v, int frames, int width, int heads)
    {
        long start = _math.LinearMeasured is null ? 0 : System.Diagnostics.Stopwatch.GetTimestamp();
        var result = _math.Attention(q, k, v, frames, width, heads);
        _math.LinearMeasured?.Invoke($"EncAttention {frames}x{width}x{heads}", System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds);
        return result;
    }

    /// <summary>
    /// 根据模型指定层的权重执行编码器线性投影。
    /// </summary>
    /// <param name="x">连续存储的输入张量或向量。</param>
    /// <param name="frames">输入或输出的时间帧数，具体布局由所在算子定义。</param>
    /// <param name="prefix">模型层的名称前缀。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    private float[] Linear(float[] x, int frames, string prefix) => _math.Linear(x, frames, _model[prefix + ".weight"], _model[prefix + ".bias"]);
    /// <summary>
    /// 将拼接后的滤波器组特征映射为解码器可接受的音频表示。
    /// </summary>
    /// <param name="fbank">按帧排列的滤波器组特征。</param>
    /// <param name="frames">输入或输出的时间帧数，具体布局由所在算子定义。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    public float[] Encode(float[] fbank, int frames) => Encode(fbank, frames, frames, Trace);

    /// <summary>保留全部输入的注意力上下文，仅在最后的适配层裁去解码器不读取的输出行。</summary>
    /// <param name="fbank">完整的声学特征。</param>
    /// <param name="frames">双向编码器的输入帧数。</param>
    /// <param name="outputRows">解码器实际读取的连续前缀行数。</param>
    /// <param name="observer">需要完整中间张量时接收快照的观察者。</param>
    /// <param name="draft">启用候选预测时接收汉字草稿，原有编码和观察点不变。</param>
    /// <param name="previewOnly">为真时只产生临时汉字候选，跳过音频适配层。</param>
    /// <param name="cancellationToken">在编码层之间检查的取消令牌。</param>
    internal float[] Encode(float[] fbank, int frames, int outputRows, Action<string, float[]>? observer = null, Action<string>? draft = null,
        bool previewOnly = false, CancellationToken cancellationToken = default)
    {
        if (frames < 1 || frames > 1024 || fbank.Length != frames * 560 || outputRows < 1 || outputRows > frames)
        {
            throw new ArgumentException("Encoder accepts up to 61 seconds per segment");
        }

        var x = TensorWorkspace.Copy(fbank);
        float scale = MathF.Sqrt(_width);
        var positions = Positions(frames);
        for (int i = 0; i < x.Length; ++i)
        {
            x[i] = x[i] * scale + positions[i];
        }

        var previous = x;
        x = Sanm(x, frames, "audio_encoder.encoders0.0.", false);
        TensorWorkspace.Release(previous);
        observer?.Invoke("encoder0", x);
        for (int i = 0; i < _layers - 1; ++i)
        {
            cancellationToken.ThrowIfCancellationRequested();
            previous = x;
            x = Sanm(x, frames, $"audio_encoder.encoders.{i}.", true);
            TensorWorkspace.Release(previous);
        }

        previous = x;
        x = Norm(x, "audio_encoder.after_norm");
        TensorWorkspace.Release(previous);
        observer?.Invoke("after_norm", x);
        var early = draft is null ? null : TensorWorkspace.Copy(x);
        for (int i = 0; i < _tpLayers; ++i)
        {
            cancellationToken.ThrowIfCancellationRequested();
            previous = x;
            x = Sanm(x, frames, $"audio_encoder.tp_encoders.{i}.", true);
            TensorWorkspace.Release(previous);
        }

        previous = x;
        x = Norm(x, "audio_encoder.tp_norm");
        TensorWorkspace.Release(previous);
        observer?.Invoke("tp_norm", x);
        if (early is not null)
        {
            if (_math.FloatBackend is Rk3568EncoderBackend { Draft: { } predictor } backend)
            {
                draft!(predictor.Propose(backend, early, x, frames));
            }
            TensorWorkspace.Release(early);
        }
        cancellationToken.ThrowIfCancellationRequested();
        if (previewOnly)
        {
            TensorWorkspace.Release(x);
            return [];
        }
        x = ReluProjection(x, frames, "audio_adaptor.linear1", "audio_adaptor.linear2");
        for (int i = 0; i < _adaptorLayers; ++i)
        {
            cancellationToken.ThrowIfCancellationRequested();
            string p = $"audio_adaptor.blocks.{i}.";
            var h = Norm(x, p + "norm1");
            // 成对注意力内核的奇数尾行使用另一种归约顺序。保留一个完整行块使所需行逐位相同。
            int active = frames;
            if (observer is null && i == _adaptorLayers - 1 && _math.UseBlockAttention(frames)
                && (_math.FloatBackend is Rk3568EncoderBackend || _math.FloatBackend is null && System.Runtime.Intrinsics.X86.Avx2.IsSupported))
            {
                active = Math.Min(frames, (outputRows + 15) / 16 * 16);
            }
            var queryInput = active == frames ? h : TensorWorkspace.Copy(h.AsSpan(0, active * OutputWidth));
            var q = Linear(queryInput, active, p + "self_attn.linear_q");
            if (active != frames)
            {
                TensorWorkspace.Release(queryInput);
            }
            var k = Linear(h, frames, p + "self_attn.linear_k");
            var v = Linear(h, frames, p + "self_attn.linear_v");
            TensorWorkspace.Release(h);
            var a = active == frames ? Attention(q, k, v, frames, OutputWidth, _adaptorHeads)
                : _math.BlockAttention(q, k, v, frames, OutputWidth, _adaptorHeads);
            TensorWorkspace.Release(q);
            TensorWorkspace.Release(k);
            TensorWorkspace.Release(v);
            previous = a;
            a = Linear(a, active, p + "self_attn.linear_out");
            TensorWorkspace.Release(previous);
            if (active != frames)
            {
                previous = x;
                x = TensorWorkspace.Copy(x.AsSpan(0, active * OutputWidth));
                TensorWorkspace.Release(previous);
            }
            TensorMath.Add(x, a);
            TensorWorkspace.Release(a);
            previous = x;
            x = FeedForward(x, active, p);
            TensorWorkspace.Release(previous);
        }

        observer?.Invoke("adaptor", x);
        return x;
    }

    /// <summary>按需扩展固定声学位置编码。发布后的表只读，可由多个识别上下文共享。</summary>
    /// <param name="frames">需要的时间位置数。</param>
    private static float[] Positions(int frames)
    {
        var table = Volatile.Read(ref _positions);
        if (table.Length >= frames * 560)
        {
            return table;
        }
        lock (PositionLock)
        {
            table = _positions;
            int previous = table.Length / 560;
            if (previous < frames)
            {
                int capacity = Math.Min(1024, Math.Max(frames, previous * 2));
                Array.Resize(ref table, capacity * 560);
                double inc = Math.Log(10000) / 279;
                for (int i = 0; i < 280; i++)
                {
                    double frequency = Math.Exp(-i * inc);
                    for (int t = previous; t < capacity; t++)
                    {
                        double phase = (t + 1) * frequency;
                        table[t * 560 + i] = (float)Math.Sin(phase);
                        table[t * 560 + 280 + i] = (float)Math.Cos(phase);
                    }
                }
                Volatile.Write(ref _positions, table);
            }
            return table;
        }
    }

    /// <summary>
    /// 执行 SANM 层的注意力、记忆与残差计算。
    /// </summary>
    /// <param name="input">当前操作的输入数据，在操作完成前不得由其他任务修改。</param>
    /// <param name="frames">输入或输出的时间帧数，具体布局由所在算子定义。</param>
    /// <param name="p">模型层的名称前缀。</param>
    /// <param name="residual">是否叠加残差分支。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    private float[] Sanm(float[] input, int frames, string p, bool residual)
    {
        var h = Norm(input, p + "norm1");
        var qkv = Linear(h, frames, p + "self_attn.linear_q_k_v");
        TensorWorkspace.Release(h);
        var q = TensorWorkspace.Allocate(frames * _width);
        var k = TensorWorkspace.Allocate(q.Length);
        var v = TensorWorkspace.Allocate(q.Length);
        bool packed = _math.FloatBackend is not IAttentionComputeBackend && _math.UseBlockAttention(frames);
        int size = _width / _heads;
        for (int t = 0; t < frames; ++t)
        {
            qkv.AsSpan(t * _width * 3, _width).CopyTo(q.AsSpan(t * _width));
            if (packed)
            {
                for (int head = 0; head < _heads; head++)
                {
                    int from = (t * 3 + 1) * _width + head * size, to = (head * frames + t) * size;
                    qkv.AsSpan(from, size).CopyTo(k.AsSpan(to));
                    qkv.AsSpan(from + _width, size).CopyTo(v.AsSpan(to));
                }
            }
            else
            {
                qkv.AsSpan((t * 3 + 1) * _width, _width).CopyTo(k.AsSpan(t * _width));
                qkv.AsSpan((t * 3 + 2) * _width, _width).CopyTo(v.AsSpan(t * _width));
            }
        }

        long fsmnStart = _math.LinearMeasured is null ? 0 : System.Diagnostics.Stopwatch.GetTimestamp();
        var fsmn = TensorWorkspace.Allocate(v.Length);
        var kernel = _model[p + "self_attn.fsmn_block.weight"].Values!;
        _math.For(frames, t => MemoryFilterRow(qkv, kernel, fsmn, t, frames, _width, _kernel, _math.Simd, 3 * _width, 2 * _width));
        TensorWorkspace.Release(qkv);
        _math.LinearMeasured?.Invoke($"EncFsmn {frames}x{_width} {p}", System.Diagnostics.Stopwatch.GetElapsedTime(fsmnStart).TotalMilliseconds);
        long attentionStart = _math.LinearMeasured is null ? 0 : System.Diagnostics.Stopwatch.GetTimestamp();
        var a = packed ? _math.PackedAttention(q, k, v, frames, _width, _heads) : _math.Attention(q, k, v, frames, _width, _heads);
        _math.LinearMeasured?.Invoke($"EncAttention {frames}x{_width}x{_heads}", System.Diagnostics.Stopwatch.GetElapsedTime(attentionStart).TotalMilliseconds);
        TensorWorkspace.Release(q);
        TensorWorkspace.Release(k);
        TensorWorkspace.Release(v);
        var x = Linear(a, frames, p + "self_attn.linear_out");
        TensorMath.Add(x, fsmn);
        TensorWorkspace.Release(a);
        TensorWorkspace.Release(fsmn);
        if (residual)
        {
            TensorMath.Add(x, input);
        }

        var result = FeedForward(x, frames, p);
        TensorWorkspace.Release(x);
        return result;
    }

    /// <summary>在寄存器内依次累加 SANM 的各个抽头，每个输出位置只写一次。</summary>
    /// <param name="values">按时间排列的值向量。</param>
    /// <param name="weights">按抽头排列的逐通道滤波器。</param>
    /// <param name="output">与输入形状相同的结果。</param>
    /// <param name="time">当前输出帧号。</param>
    /// <param name="frames">输入帧数。</param>
    /// <param name="width">每帧的通道数。</param>
    /// <param name="taps">滤波器的抽头数。</param>
    /// <param name="simd">是否使用硬件向量。</param>
    /// <param name="stride">相邻输入帧的元素跨度，零表示连续。</param>
    /// <param name="offset">第一帧值通道的起始位置。</param>
    internal static void MemoryFilterRow(float[] values, float[] weights, float[] output, int time, int frames, int width, int taps, bool simd, int stride = 0, int offset = 0)
    {
        int shift = time - (taps - 1) / 2, first = Math.Max(0, -shift), end = Math.Min(taps, frames - shift);
        int row = time * width, channel = 0;
        stride = stride == 0 ? width : stride;
        int valueRow = offset + time * stride;
        if (simd && Vector128.IsHardwareAccelerated)
        {
            for (; channel <= width - 16; channel += 16)
            {
                int at = row + channel;
                var a = Vector128.LoadUnsafe(ref values[valueRow + channel]);
                var b = Vector128.LoadUnsafe(ref values[valueRow + channel + 4]);
                var c = Vector128.LoadUnsafe(ref values[valueRow + channel + 8]);
                var d = Vector128.LoadUnsafe(ref values[valueRow + channel + 12]);
                for (int tap = first; tap < end; tap++)
                {
                    int source = offset + (shift + tap) * stride + channel, weight = tap * width + channel;
                    a += Vector128.LoadUnsafe(ref values[source]) * Vector128.LoadUnsafe(ref weights[weight]);
                    b += Vector128.LoadUnsafe(ref values[source + 4]) * Vector128.LoadUnsafe(ref weights[weight + 4]);
                    c += Vector128.LoadUnsafe(ref values[source + 8]) * Vector128.LoadUnsafe(ref weights[weight + 8]);
                    d += Vector128.LoadUnsafe(ref values[source + 12]) * Vector128.LoadUnsafe(ref weights[weight + 12]);
                }
                a.StoreUnsafe(ref output[at]);
                b.StoreUnsafe(ref output[at + 4]);
                c.StoreUnsafe(ref output[at + 8]);
                d.StoreUnsafe(ref output[at + 12]);
            }
        }
        for (; channel < width; channel++)
        {
            float sum = values[valueRow + channel];
            for (int tap = first; tap < end; tap++)
            {
                sum += values[offset + (shift + tap) * stride + channel] * weights[tap * width + channel];
            }
            output[row + channel] = sum;
        }
    }

    /// <summary>
    /// 执行编码器前馈网络与残差更新。
    /// </summary>
    /// <param name="x">连续存储的输入张量或向量。</param>
    /// <param name="frames">输入或输出的时间帧数，具体布局由所在算子定义。</param>
    /// <param name="p">模型层的名称前缀。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    private float[] FeedForward(float[] x, int frames, string p)
    {
        var h = Norm(x, p + "norm2");
        h = ReluProjection(h, frames, p + "feed_forward.w_1", p + "feed_forward.w_2");
        TensorMath.Add(h, x);
        return h;
    }

    /// <summary>优先让连续投影在同一次设备提交完成，CPU 保留逐算子执行。</summary>
    /// <param name="input">只读输入，本方法在不再使用时释放工作区引用。</param>
    /// <param name="frames">输入行数。</param>
    /// <param name="first">第一层名称前缀。</param>
    /// <param name="second">第二层名称前缀。</param>
    /// <returns>独立的最终输出。</returns>
    private float[] ReluProjection(float[] input, int frames, string first, string second)
    {
        if (_math.FloatBackend is IReluProjectionBackend backend)
        {
            long started = _math.LinearMeasured is null ? 0 : System.Diagnostics.Stopwatch.GetTimestamp();
            var output = TensorWorkspace.Allocate(checked(frames * _model[second + ".weight"].Rows));
            if (backend.TryReluProjection(input, frames, _model[first + ".weight"], _model[first + ".bias"], _model[second + ".weight"], _model[second + ".bias"], output))
            {
                _math.LinearMeasured?.Invoke($"EncReluProjection {frames} {first}", System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds);
                TensorWorkspace.Release(input);
                return output;
            }
            TensorWorkspace.Release(output);
        }
        var intermediate = Linear(input, frames, first);
        TensorWorkspace.Release(input);
        Relu(intermediate);
        var result = Linear(intermediate, frames, second);
        TensorWorkspace.Release(intermediate);
        return result;
    }

    /// <summary>
    /// 原位将负数截断为零，实施 ReLU 激活。
    /// </summary>
    /// <param name="x">连续存储的输入张量或向量。</param>
    private static void Relu(float[] x)
    {
        int i = 0;
        if (Vector128.IsHardwareAccelerated)
        {
            for (; i <= x.Length - 4; i += 4)
            {
                Vector128.Max(Vector128<float>.Zero, Vector128.LoadUnsafe(ref x[i])).StoreUnsafe(ref x[i]);
            }
        }

        for (; i < x.Length; ++i)
        {
            x[i] = Math.Max(0, x[i]);
        }
    }
}
