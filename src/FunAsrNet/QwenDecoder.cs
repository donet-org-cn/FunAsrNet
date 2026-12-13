using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;

namespace FunAsrNet;

/// <summary>
/// Qwen3 解码器，包含分组查询注意力、半分割 RoPE、Q/K RMSNorm 与 SwiGLU。
/// </summary>
public sealed class QwenDecoder
{
    private readonly Gguf _model;
    private readonly TensorMath _math;
    private readonly int _width, _heads, _kvHeads, _headSize, _layers, _capacity;
    private readonly float _epsilon, _ropeBase;
    private readonly float[][] _keys, _values;
    private readonly float[] _ropeCos, _ropeSin;
    private readonly Weight[][] _qkvWeights, _gateUpWeights;
    private int _position;
    private int[]? _cachedPrefix;
    private int _cacheFrames;
    /// <summary>所有相关投影均支持单行与多行一致的 ARM 分组点积。</summary>
    internal bool CanVerifyDraft
    {
        get;
    }
    /// <summary>
    /// 与当前 Qwen 模型配套的字节级分词器。
    /// </summary>
    public ByteBpe Tokenizer
    {
        get;
    }
    /// <summary>
    /// 解码器隐藏层通道数量。
    /// </summary>
    public int Width => _width;
    /// <summary>
    /// 可选的中间张量观察回调，仅供验证使用；开启后会产生额外快照分配。
    /// </summary>
    public Action<string, float[]>? Trace
    {
        get; set;
    }

    /// <summary>
    /// Qwen3 解码器，包含分组查询注意力、半分割 RoPE、Q/K RMSNorm 与 SwiGLU。
    /// </summary>
    /// <param name="model">已加载的模型及其权重；发布给并发上下文后不得修改权重。</param>
    /// <param name="math">用于矩阵与向量运算的托管计算内核。</param>
    /// <param name="capacity">缓存或队列容量上限。</param>
    public QwenDecoder(Gguf model, TensorMath math, int capacity = 2048)
    {
        _model = model;
        _math = math;
        _capacity = capacity;
        // ARM SDOT 使用交错投影，x86 VNNI 仅为单帧词表准备交错布局。
        if (math.Simd && math.Optimized && Dp.IsSupported && Environment.GetEnvironmentVariable("FUNASRNET_INTERLEAVE") != "0")
        {
            foreach (var w in model.Tensors.Values)
            {
                if (w.Quantized is not null && w.Name != "token_embd.weight")
                {
                    w.PrepareInterleaved(inPlace: math.FloatBackend is Rk3568EncoderBackend);
                }
            }
        }
        else if (math.Simd && math.Optimized && math.FloatBackend is null && System.Runtime.Intrinsics.X86.AvxVnni.IsSupported
            && Environment.GetEnvironmentVariable("FUNASRNET_INTERLEAVE") != "0" && Environment.GetEnvironmentVariable("FUNASRNET_Q8_VOCAB") != "0"
            && model.Tensors.TryGetValue("output.weight", out var vocab) && vocab.Quantized is not null && vocab.Rows % 4 == 0)
        {
            vocab.PrepareInterleaved(combineScales: false);
        }

        _width = model.Int("qwen3.embedding_length", 1024);
        _heads = model.Int("qwen3.attention.head_count", 16);
        _kvHeads = model.Int("qwen3.attention.head_count_kv", 8);
        _headSize = model.Int("qwen3.attention.key_length", 128);
        _layers = model.Int("qwen3.block_count", 28);
        _epsilon = model.Float("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
        // 多行与单行均按相同的 32 列分组执行 SDOT 和 FP32 FMLA。
        CanVerifyDraft = Dp.IsSupported && math.Simd && math.Optimized && _layers > 1
            && math.FloatBackend is Rk3568EncoderBackend { DraftEnabled: true }
            && model.Tensors.TryGetValue("output.weight", out var head) && head.QuantizedInterleaved
            && model.Tensors.Values.Where(w => w.Name.StartsWith("blk.", StringComparison.Ordinal) && w.Shape.Length == 2)
                .All(w => w.QuantizedInterleaved);
        _qkvWeights = new Weight[_layers][];
        _gateUpWeights = new Weight[_layers][];
        for (int layer = 0; layer < _layers; ++layer)
        {
            string p = $"blk.{layer}.";
            _qkvWeights[layer] = [model[p + "attn_q.weight"], model[p + "attn_k.weight"], model[p + "attn_v.weight"]];
            _gateUpWeights[layer] = [model[p + "ffn_gate.weight"], model[p + "ffn_up.weight"]];
        }

        _ropeBase = model.Float("qwen3.rope.freq_base", 1000000);
        _ropeCos = new float[capacity * _headSize / 2];
        _ropeSin = new float[_ropeCos.Length];
        int half = _headSize / 2;
        var frequencies = new float[half];
        for (int i = 0; i < half; ++i)
        {
            frequencies[i] = MathF.Pow(_ropeBase, -2f * i / _headSize);
        }
        for (int t = 0; t < capacity; ++t)
        {
            for (int i = 0; i < half; ++i)
            {
                float angle = t * frequencies[i];
                _ropeCos[t * half + i] = MathF.Cos(angle);
                _ropeSin[t * half + i] = MathF.Sin(angle);
            }
        }

        if (_heads % _kvHeads != 0)
        {
            throw new InvalidDataException("Invalid GQA head counts");
        }

        _keys = new float[_layers][];
        _values = new float[_layers][];
        _cacheFrames = Math.Min(capacity, 256);
        for (int i = 0; i < _layers; ++i)
        {
            _keys[i] = new float[_cacheFrames * _kvHeads * _headSize];
            _values[i] = new float[_keys[i].Length];
        }

        Tokenizer = new ByteBpe(model);
    }

    /// <summary>
    /// 重置解码位置和 KV 历史，开始一次独立识别。
    /// </summary>
    public void Reset()
    {
        _position = 0;
        _cachedPrefix = null;
    }
    /// <summary>
    /// 计算并缓存固定提示词前缀，减少每次识别的重复解码。
    /// </summary>
    /// <param name="tokens">按序排列的 token ID。</param>
    /// <param name="cancellationToken">切换热词时允许取消预填充。</param>
    internal void CachePrefix(int[] tokens, CancellationToken cancellationToken)
    {
        if (_cachedPrefix is not null && tokens.AsSpan().SequenceEqual(_cachedPrefix))
        {
            _position = tokens.Length;
            return;
        }

        // 先清空标记，防止取消后误用尚未写完整的 KV。每个工作上下文最多保留一个前缀。
        Reset();
        Forward(Embed(tokens), tokens.Length, 0, true, cancellationToken);
        _cachedPrefix = tokens;
    }
    /// <summary>
    /// 根据 token ID 读取解码器嵌入向量。
    /// </summary>
    /// <param name="tokens">按序排列的 token ID。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    public float[] Embed(ReadOnlySpan<int> tokens)
    {
        var x = TensorWorkspace.Allocate(tokens.Length * _width);
        for (int i = 0; i < tokens.Length; ++i)
        {
            _model["token_embd.weight"].CopyRow(tokens[i], x.AsSpan(i * _width, _width));
        }

        return x;
    }

    /// <summary>
    /// 执行一批输入嵌入的自回归解码并更新该上下文的 KV 缓存。
    /// </summary>
    /// <param name="embeddings">按时间排列的解码器输入嵌入。</param>
    /// <param name="frames">输入或输出的时间帧数，具体布局由所在算子定义。</param>
    /// <param name="outputLogits">是否计算最后一个位置的词表输出分数。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    public float[] Decode(float[] embeddings, int frames, bool outputLogits = true) =>
        Forward(embeddings, frames, outputLogits ? 1 : 0, true);

    /// <summary>可在解码层间取消的单行词表计算。</summary>
    /// <param name="embeddings">当前输入嵌入。</param>
    /// <param name="frames">输入行数。</param>
    /// <param name="cancellationToken">已断开或过期请求的取消令牌。</param>
    /// <returns>最后一行的完整词表分数。</returns>
    internal float[] Decode(float[] embeddings, int frames, CancellationToken cancellationToken) =>
        Forward(embeddings, frames, 1, true, cancellationToken);

    /// <summary>执行因果解码。核验草稿时从最后若干个位置同时读取完整的原模型词表。</summary>
    /// <param name="embeddings">连续的输入嵌入。</param>
    /// <param name="frames">输入行数。</param>
    /// <param name="logitRows">末尾需要计算词表分数的行数。</param>
    /// <param name="emit">普通解码立即通知观察者，批核验由调用方逐行通知。</param>
    /// <param name="cancellationToken">在各层之间检查的取消令牌。</param>
    private float[] Forward(float[] embeddings, int frames, int logitRows, bool emit, CancellationToken cancellationToken = default)
    {
        if (frames < 1 || embeddings.Length != frames * _width || _position + frames > _capacity)
        {
            throw new ArgumentException("Decoder context exhausted or invalid embeddings");
        }

        float[] x = embeddings;
        int finalFrames = frames;
        int kvWidth = _kvHeads * _headSize, qWidth = _heads * _headSize;
        if (_position + frames > _cacheFrames)
        {
            _cacheFrames = Math.Min(_capacity, Math.Max(_cacheFrames * 2, _position + frames));
            for (int i = 0; i < _layers; ++i)
            {
                Array.Resize(ref _keys[i], _cacheFrames * kvWidth);
                Array.Resize(ref _values[i], _cacheFrames * kvWidth);
            }
        }

        for (int layer = 0; layer < _layers; ++layer)
        {
            cancellationToken.ThrowIfCancellationRequested();
            string p = $"blk.{layer}.";
            float[] h = Norm(x, _width, p + "attn_norm.weight");
            var projections = _math.LinearMany(h, frames, _qkvWeights[layer]);
            TensorWorkspace.Release(h);
            float[] q = projections[0], k = projections[1], v = projections[2];
            var previous = q;
            q = Norm(q, _headSize, p + "attn_q_norm.weight");
            TensorWorkspace.Release(previous);
            previous = k;
            k = Norm(k, _headSize, p + "attn_k_norm.weight");
            TensorWorkspace.Release(previous);
            Rope(q, frames, _heads);
            Rope(k, frames, _kvHeads);
            var kc = _keys[layer];
            var vc = _values[layer];
            long kvStart = StartMeasure();
            // 基线使用 F16 KV 缓存；此处保留完全一致的半精度舍入。
            TensorMath.RoundHalfCopy(k, kc.AsSpan(_position * kvWidth));
            TensorMath.RoundHalfCopy(v, vc.AsSpan(_position * kvWidth));
            EndMeasure($"DecHalf {frames}", kvStart);
            TensorWorkspace.Release(k);
            TensorWorkspace.Release(v);
            int active = frames;
            // 最后一层的历史位置只供后续查询读取 K/V；词表投影只使用最后一行。
            if (layer == _layers - 1 && _layers > 1 && frames > 1 && _math.Simd && _math.Optimized
                && (_math.FloatBackend is null || _math.FloatBackend is Rk3568EncoderBackend)
                && (Dp.IsSupported || System.Runtime.Intrinsics.X86.Avx2.IsSupported)
                && _gateUpWeights[layer].All(w => w.Quantized is not null && w.Rows % 4 == 0)
                && _model[p + "ffn_down.weight"].Quantized is not null && _model[p + "ffn_down.weight"].Rows % 4 == 0
                && _model[p + "attn_output.weight"].Quantized is not null && _model[p + "attn_output.weight"].Rows % 4 == 0)
            {
                if (logitRows == 0)
                {
                    TensorWorkspace.Release(q);
                    TensorWorkspace.Release(x);
                    _position += frames;
                    return [];
                }
                // 保留最后一组所用的批处理内核，避免改变块尾的浮点归约顺序。
                int tail = (frames - 1) % 4 + 1;
                active = Dp.IsSupported && !_gateUpWeights[layer][0].QuantizedInterleaved ? frames
                    : System.Runtime.Intrinsics.X86.Avx2.IsSupported && tail == 4 && frames >= 8 ? 8 : tail;
                active = Math.Max(active, logitRows);
            }
            finalFrames = active;
            var attn = TensorWorkspace.Allocate(active * qWidth, clear: true);
            long attentionStart = StartMeasure();
            if ((frames != 1 && !AdvSimd.Arm64.IsSupported) || _heads != _kvHeads * 2
                || !_math.TryDecoderAttentionPair(q, kc, vc, _position + frames, _kvHeads, _headSize, attn, active))
            {
                _math.For(
                    active * _heads,
                    index =>
                    {
                        int t = index / _heads + frames - active, head = index % _heads, kh = head / (_heads / _kvHeads), end = _position + t + 1;
                        Span<float> scores = stackalloc float[end];
                        int qo = t * qWidth + head * _headSize;
                        for (int s = 0; s < end; ++s)
                        {
                            scores[s] = AudioKernels.Dot(q.AsSpan(qo, _headSize), kc.AsSpan(s * kvWidth + kh * _headSize, _headSize), _math.Simd) / MathF.Sqrt(_headSize);
                        }

                        TensorMath.Softmax(scores);
                        TensorMath.AttentionValues(scores, vc, kh * _headSize, kvWidth, attn.AsSpan(qo - (frames - active) * qWidth, _headSize), _math.Simd);
                    });
            }
            EndMeasure($"DecAttention {frames}", attentionStart);
            TensorWorkspace.Release(q);
            var a = Linear(attn, active, p + "attn_output.weight");
            if (active < frames)
            {
                for (int i = 0; i < a.Length; i++)
                {
                    a[i] += x[(frames - active) * _width + i];
                }
            }
            else
            {
                TensorMath.Add(a, x);
            }
            TensorWorkspace.Release(attn);
            if (!ReferenceEquals(x, embeddings))
            {
                TensorWorkspace.Release(x);
            }

            h = Norm(a, _width, p + "ffn_norm.weight");
            var gateUp = _math.LinearMany(h, active, _gateUpWeights[layer]);
            var gate = gateUp[0];
            var up = gateUp[1];
            TensorWorkspace.Release(h);
            long activationStart = StartMeasure();
            _math.DecoderSilu(gate, up);
            EndMeasure($"DecSwiGLU {frames}", activationStart);
            TensorWorkspace.Release(up);
            x = Linear(gate, active, p + "ffn_down.weight");
            TensorMath.Add(x, a);
            TensorWorkspace.Release(gate);
            TensorWorkspace.Release(a);
            if (_position == 0 && layer == 0)
            {
                Trace?.Invoke("qwen_layer0", x);
            }
        }

        _position += frames;
        if (logitRows == 0)
        {
            TensorWorkspace.Release(x);
            return [];
        }

        var last = TensorWorkspace.Copy(x.AsSpan((finalFrames - logitRows) * _width, logitRows * _width));
        TensorWorkspace.Release(x);
        var lastInput = last;
        last = Norm(last, _width, "output_norm.weight");
        TensorWorkspace.Release(lastInput);
        cancellationToken.ThrowIfCancellationRequested();
        var logits = Linear(last, logitRows, _model.Tensors.ContainsKey("output.weight") ? "output.weight" : "token_embd.weight");
        TensorWorkspace.Release(last);
        if (emit)
        {
            Trace?.Invoke("logits", logits);
        }
        return logits;
    }

    /// <summary>在真实输入后追加候选，只提交被原始贪心算法逐一验证的前缀。</summary>
    /// <param name="input">已确认的提示词、音频或上一步纠正的 token 嵌入。</param>
    /// <param name="proposal">下一段的候选 token。</param>
    /// <param name="tokens">存放本轮已通过核验的输出。</param>
    /// <param name="maxTokens">本次识别的 token 上限。</param>
    /// <param name="observe">是否把实际贪心步骤的词表分数交给观察者。</param>
    /// <param name="predictions">批次内每个位置的贪心候选，首个错误后的内容只可用于下次推测。</param>
    /// <param name="cancellationToken">请求取消令牌。</param>
    /// <returns>遇到结束标记或达到上限时返回真。</returns>
    internal bool Verify(float[] input, ReadOnlySpan<int> proposal, List<int> tokens, int maxTokens, bool observe, Span<int> predictions, CancellationToken cancellationToken = default)
    {
        int prefix = input.Length / _width;
        if (!CanVerifyDraft || prefix <= 0 || input.Length != prefix * _width || _position + prefix > _capacity)
        {
            throw new InvalidOperationException("Invalid speculative decode context");
        }
        int count = Math.Min(proposal.Length, Math.Min(_capacity - _position - prefix, maxTokens - tokens.Count));
        predictions[(count + 1)..].Fill(-1);
        int start = _position + prefix;
        var combined = input;
        if (count != 0)
        {
            combined = TensorWorkspace.Allocate((prefix + count) * _width);
            input.CopyTo(combined, 0);
            for (int i = 0; i < count; ++i)
            {
                _model["token_embd.weight"].CopyRow(proposal[i], combined.AsSpan((prefix + i) * _width, _width));
            }
            TensorWorkspace.Release(input);
        }
        var batch = Forward(combined, prefix + count, count + 1, false, cancellationToken);
        TensorWorkspace.Release(combined);
        int vocab = _model["output.weight"].Rows;
        try
        {
            for (int i = 0; i <= count; ++i)
            {
                predictions[i] = GreedyRow(batch.AsSpan(i * vocab, vocab));
            }
            for (int i = 0; i <= count; ++i)
            {
                // 只让后续的因果注意力看到已验证的键值。错误后缀会被下次写入覆盖。
                _position = start + i;
                var row = batch.AsSpan(i * vocab, vocab);
                if (observe)
                {
                    Trace?.Invoke("logits", row.ToArray());
                }
                if (tokens.Count == maxTokens)
                {
                    return true;
                }
                int token = predictions[i];
                if (Tokenizer.IsEnd(token))
                {
                    return true;
                }
                tokens.Add(token);
                if (i == count || proposal[i] != token)
                {
                    return false;
                }
            }
            throw new InvalidOperationException("Missing verification logits");
        }
        finally
        {
            TensorWorkspace.Release(batch);
        }
    }

    /// <summary>
    /// 选择概率分数最大的 token，保持确定性的贪心解码。
    /// </summary>
    /// <param name="logits">模型的词表输出分数。</param>
    /// <returns>计算得到的整数结果。</returns>
    public static int Greedy(float[] logits) => GreedyRow(logits);

    /// <summary>从一行完整词表中选择最大值，平分时保留较小的编号。</summary>
    /// <param name="logits">该时间位置的连续词表分数。</param>
    private static int GreedyRow(Span<float> logits)
    {
        int best = 0, i = 1;
        // 首项为 NaN 时，旧算法的所有比较均为 false，必须仍返回零。
        if (logits.Length > 0 && !float.IsNaN(logits[0]))
        {
            if (Vector256.IsHardwareAccelerated)
            {
                for (; i <= logits.Length - 8; i += 8)
                {
                    if (Vector256.GreaterThanAny(Vector256.LoadUnsafe(ref logits[i]), Vector256.Create(logits[best])))
                    {
                        for (int j = i; j < i + 8; ++j)
                        {
                            if (logits[j] > logits[best])
                            {
                                best = j;
                            }
                        }
                    }
                }
            }
            if (Vector128.IsHardwareAccelerated)
            {
                for (; i <= logits.Length - 4; i += 4)
                {
                    if (Vector128.GreaterThanAny(Vector128.LoadUnsafe(ref logits[i]), Vector128.Create(logits[best])))
                    {
                        for (int j = i; j < i + 4; ++j)
                        {
                            if (logits[j] > logits[best])
                            {
                                best = j;
                            }
                        }
                    }
                }
            }
        }
        for (; i < logits.Length; ++i)
        {
            if (logits[i] > logits[best])
            {
                best = i;
            }
        }

        return best;
    }

    /// <summary>
    /// 使用模型中命名权重对输入帧执行线性投影。
    /// </summary>
    /// <param name="x">连续存储的输入张量或向量。</param>
    /// <param name="frames">输入或输出的时间帧数，具体布局由所在算子定义。</param>
    /// <param name="name">待访问的命名权重、属性或跟踪项目。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    private float[] Linear(float[] x, int frames, string name) => _math.Linear(x, frames, _model[name]);
    /// <summary>
    /// 在性能跟踪开启时取得算子计时起点。
    /// </summary>
    /// <returns>调用成功时返回的结果；失败通过异常报告。</returns>
    private long StartMeasure() => _math.LinearMeasured is null ? 0 : System.Diagnostics.Stopwatch.GetTimestamp();
    /// <summary>
    /// 记录指定算子的累计耗时。
    /// </summary>
    /// <param name="name">待访问的命名权重、属性或跟踪项目。</param>
    /// <param name="started">计时开始的 Stopwatch 时间戳。</param>
    private void EndMeasure(string name, long started) => _math.LinearMeasured?.Invoke(name, System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds);
    /// <summary>
    /// 使用命名缩放参数执行 RMS 归一化。
    /// </summary>
    /// <param name="x">连续存储的输入张量或向量。</param>
    /// <param name="width">每一输入行的元素数量。</param>
    /// <param name="name">待访问的命名权重、属性或跟踪项目。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    private float[] Norm(float[] x, int width, string name)
    {
        long start = StartMeasure();
        var result = _math.NormalizeRows(x, width, _model[name].Values!, null, _epsilon, true);
        EndMeasure($"DecNorm {x.Length / width}x{width}", start);
        return result;
    }

    /// <summary>
    /// 按当前序列位置原位施加半分割旋转位置编码。
    /// </summary>
    /// <param name="x">连续存储的输入张量或向量。</param>
    /// <param name="frames">输入或输出的时间帧数，具体布局由所在算子定义。</param>
    /// <param name="heads">注意力头数量。</param>
    private void Rope(float[] x, int frames, int heads)
    {
        long start = StartMeasure();
        int half = _headSize / 2;
        for (int t = 0; t < frames; ++t)
        {
            int position = (_position + t) * half;
            var cosine = _ropeCos.AsSpan(position, half);
            var sine = _ropeSin.AsSpan(position, half);
            for (int h = 0; h < heads; ++h)
            {
                TensorMath.RotateHalf(x.AsSpan((t * heads + h) * _headSize, half * 2), cosine, sine, _math.Simd);
            }
        }

        EndMeasure($"DecRope {frames}", start);
    }
}
