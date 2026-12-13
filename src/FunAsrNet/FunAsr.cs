using System.Diagnostics;
using System.Text.RegularExpressions;

namespace FunAsrNet;

/// <summary>
/// 一次识别产生的文本、音频时长、推理计时与生成 token 数。
/// </summary>
/// <param name="Text">识别得到的文本。</param>
/// <param name="AudioSeconds">输入音频时长，单位为秒。</param>
/// <param name="EncoderSeconds">编码器与特征阶段计时，单位为秒。</param>
/// <param name="DecoderSeconds">解码器计时，单位为秒。</param>
/// <param name="GeneratedTokens">本次输出的 token 数量。</param>
public sealed record AsrResult(
    string Text,
    double AudioSeconds,
    double EncoderSeconds,
    double DecoderSeconds,
    int GeneratedTokens)
{
    /// <summary>
    /// 提示词与音频嵌入预填充耗时，单位为秒。
    /// </summary>
    public double PrefillSeconds
    {
        get; init;
    }
    /// <summary>
    /// 逐 token 自回归生成耗时，单位为秒。
    /// </summary>
    public double GenerationSeconds
    {
        get; init;
    }
    /// <summary>
    /// 编码与解码阶段的总耗时，单位为秒。
    /// </summary>
    public double TotalSeconds => EncoderSeconds + DecoderSeconds;
    /// <summary>
    /// 识别总耗时除以音频时长；小于一表示计算快于音频播放。
    /// </summary>
    public double RealTimeFactor => TotalSeconds / AudioSeconds;

    /// <summary>本段编码、候选及解码词表实际完成的设备矩阵调用次数。</summary>
    public long NpuRuns
    {
        get; init;
    }
    /// <summary>本段解码词表实际完成的设备矩阵调用次数，包含在总次数中。</summary>
    public long DecoderNpuRuns
    {
        get; init;
    }
}

/// <summary>
/// 纯 C# 识别上下文；同一实例须串行使用，不同实例可共享只读模型权重。
/// </summary>
public sealed class FunAsr
{
    private readonly FilterBank _fbank = new();
    private readonly TensorWorkspace _workspace = new();
    private readonly FunEncoder _encoder;
    private readonly QwenDecoder _decoder;
    private readonly TensorMath _math;
    private readonly int[] _prefix, _suffix;
    private const string PromptStart = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n";
    /// <summary>允许在已加载可选候选层的 RK3568 后端核验普通话草稿。关闭后使用逐词贪心路径。</summary>
    public bool UseDraft { get; set; } = true;
    /// <summary>
    /// 是否缓存固定提示词前缀；应在开始识别前完成配置。
    /// </summary>
    public bool CachePrompt { get; set; } = Environment.GetEnvironmentVariable("FUNASRNET_DISABLE_PROMPT_CACHE") != "1";
    /// <summary>
    /// 是否复用同步识别作用域内的临时张量。
    /// </summary>
    public bool ReuseBuffers { get; set; } = Environment.GetEnvironmentVariable("FUNASRNET_WORKSPACE") != "0";

    /// <summary>可选计算后端，须在首次识别前配置；支持的 Q8 后端保留原权重与分组量化语义。</summary>
    public IFloatComputeBackend? FloatBackend
    {
        get => _math.FloatBackend;
        set => _math.FloatBackend = value;
    }
    /// <summary>
    /// 可选的中间张量观察回调，仅供验证使用；开启后会产生额外快照分配。
    /// </summary>
    public Action<string, float[]>? Trace
    {
        get; set;
    }
    /// <summary>
    /// 可选的线性投影性能观察回调，参数为权重名称和耗时秒数。
    /// </summary>
    public Action<string, double>? LinearMeasured
    {
        get => _math.LinearMeasured; set => _math.LinearMeasured = value;
    }

    /// <summary>
    /// 纯 C# 识别上下文；同一实例须串行使用，不同实例可共享只读模型权重。
    /// </summary>
    /// <param name="encoderPath">F16 或 F32 编码器 GGUF 文件路径。</param>
    /// <param name="decoderPath">Q8_0 或原值展开为 FP32 的解码器 GGUF 文件路径。</param>
    /// <param name="threads">算子使用的最大计算线程数。</param>
    /// <param name="simd">是否启用当前硬件支持的向量化路径。</param>
    public FunAsr(string encoderPath, string decoderPath, int threads = 4, bool simd = true) : this(new Gguf(encoderPath), new Gguf(decoderPath), threads, simd)
    {
    }

    /// <summary>
    /// 纯 C# 识别上下文；同一实例须串行使用，不同实例可共享只读模型权重。
    /// </summary>
    /// <param name="encoderModel">已加载并将在发布前完成布局准备的编码器模型。</param>
    /// <param name="decoderModel">已加载并将在发布前完成布局准备的解码器模型。</param>
    /// <param name="threads">算子使用的最大计算线程数。</param>
    /// <param name="simd">是否启用当前硬件支持的向量化路径。</param>
    public FunAsr(Gguf encoderModel, Gguf decoderModel, int threads = 4, bool simd = true) : this(encoderModel, decoderModel, threads, simd, null)
    {
    }

    /// <summary>在选择编码器的 CPU 权重布局前配置计算后端。</summary>
    /// <param name="encoderModel">共享的编码器模型。</param>
    /// <param name="decoderModel">共享的解码器模型。</param>
    /// <param name="threads">CPU 计算线程数。</param>
    /// <param name="simd">是否允许使用 SIMD。</param>
    /// <param name="floatBackend">初始化前即可使用的浮点投影后端，生命周期由调用方管理。</param>
    public FunAsr(Gguf encoderModel, Gguf decoderModel, int threads, bool simd, IFloatComputeBackend? floatBackend)
    {
        var math = _math = new TensorMath(threads, simd) { FloatBackend = floatBackend };
        _encoder = new FunEncoder(encoderModel, math);
        _decoder = new QwenDecoder(decoderModel, math);
        _decoder.Trace = EmitTrace;
        _prefix = _decoder.Tokenizer.Encode(PromptStart + "语音转写：");
        _suffix = _decoder.Tokenizer.Encode("<|im_end|>\n<|im_start|>assistant\n");
    }

    /// <summary>
    /// 将 16 kHz 单声道采样编码并贪心解码为文本；该实例不得同时执行另一识别任务。
    /// </summary>
    /// <param name="pcm16k">16 kHz 单声道浮点采样，在同步推理返回前须保持有效。</param>
    /// <param name="maxTokens">本次最多生成的 token 数，用于限制解码时间与缓存占用。</param>
    /// <returns>识别文本、音频时长、编码与解码计时，以及生成 token 数。</returns>
    public AsrResult Transcribe(ReadOnlySpan<float> pcm16k, int maxTokens = 128) => Transcribe(pcm16k, maxTokens, default);

    /// <summary>只计算 NPU 汉字候选，供界面临时显示，不修改解码器状态。</summary>
    /// <param name="pcm16k">16 kHz 单声道音频。</param>
    /// <param name="cancellationToken">预览被替换时取消计算。</param>
    /// <returns>未经解码器核验的临时文字及编码计时。</returns>
    internal AsrResult PreviewMandarin(ReadOnlySpan<float> pcm16k, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        using var workspace = _workspace.Enter(ReuseBuffers);
        using var affinity = _math.PinCaller();
        var watch = Stopwatch.StartNew();
        var fbank = _fbank.Compute(pcm16k, out int frames);
        string text = string.Empty;
        long before = Rk3568EncoderBackend.ThreadRuns;
        if (frames >= 8)
        {
            _encoder.Encode(fbank, frames, frames, draft: value => text = value, previewOnly: true, cancellationToken: cancellationToken);
        }
        return new AsrResult(text, pcm16k.Length / 16000.0, watch.Elapsed.TotalSeconds, 0, 0)
        {
            NpuRuns = Rk3568EncoderBackend.ThreadRuns - before
        };
    }

    /// <summary>按完整识别路径转写，允许在编码层与解码轮次之间放弃过期任务。</summary>
    /// <param name="pcm16k">16 kHz 单声道音频。</param>
    /// <param name="maxTokens">解码长度上限。</param>
    /// <param name="cancellationToken">会话结束或预览作废时取消识别。</param>
    /// <param name="progress">可选回调，仅通知被原模型核验过的有效前缀。</param>
    /// <param name="hotwords">经过校验的本次请求专有名词，不做识别后替换。</param>
    /// <param name="catchUp">网页实时识别的积压与停录信号，不改变候选核验规则。</param>
    /// <returns>完整转写结果和耗时。</returns>
    internal AsrResult Transcribe(ReadOnlySpan<float> pcm16k, int maxTokens, CancellationToken cancellationToken, Action<string>? progress = null, string? hotwords = null, Func<bool>? catchUp = null)
    {
        using var workspace = _workspace.Enter(ReuseBuffers);
        using var affinity = _math.PinCaller();
        var watch = Stopwatch.StartNew();
        var fbank = _fbank.Compute(pcm16k, out int frames);
        EmitTrace("fbank", fbank);
        int ol = 1 + (frames - 1) / 2;
        ol = 1 + (ol - 1) / 2;
        int audioTokens = (ol - 1) / 2 + 1;
        string draft = string.Empty;
        bool speculate = UseDraft && _decoder.CanVerifyDraft && _math.FloatBackend is Rk3568EncoderBackend { DraftEnabled: true }
            && _math.Optimized && CachePrompt && frames is >= 16 and <= 256 && maxTokens > 1;
        long before = Rk3568EncoderBackend.ThreadRuns;
        var audio = _encoder.Encode(fbank, frames, audioTokens, Trace is null ? null : EmitTrace,
            speculate ? value => draft = value : null, cancellationToken: cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        long npuRuns = Rk3568EncoderBackend.ThreadRuns - before;
        double encoderTime = watch.Elapsed.TotalSeconds;
        int[] prompt = string.IsNullOrEmpty(hotwords) ? _prefix : _decoder.Tokenizer.Encode(
            PromptStart + "请根据语音内容转写，参考上下文中的专有名词。\n\n**上下文信息：**\n\n热词列表：[" + hotwords + "]\n语音转写：");
        if (CachePrompt)
        {
            _decoder.CachePrefix(prompt, cancellationToken);
        }

        int prefixLength = CachePrompt ? 0 : prompt.Length;
        int count = prefixLength + audioTokens + _suffix.Length, width = _decoder.Width;
        var embeddings = TensorWorkspace.Allocate(count * width);
        if (!CachePrompt)
        {
            var prefix = _decoder.Embed(prompt);
            prefix.CopyTo(embeddings, 0);
            TensorWorkspace.Release(prefix);
        }

        audio.AsSpan(0, audioTokens * width).CopyTo(embeddings.AsSpan(prefixLength * width));
        var suffix = _decoder.Embed(_suffix);
        suffix.CopyTo(embeddings, (prefixLength + audioTokens) * width);
        TensorWorkspace.Release(suffix);
        TensorWorkspace.Release(audio);
        if (!CachePrompt)
        {
            _decoder.Reset();
        }

        List<int> tokens = [];
        int reported = 0;
        double prefillTime;
        if (draft.Length > 1)
        {
            var window = new DraftWindow(_decoder.Tokenizer, draft);
            bool done = VerifyDraft(embeddings, window, tokens, maxTokens, cancellationToken, catchUp);
            prefillTime = watch.Elapsed.TotalSeconds - encoderTime;
            while (!done)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (progress is not null)
                {
                    ReportPrefix(tokens, ref reported, progress);
                }
                done = VerifyDraft(_decoder.Embed([tokens[^1]]), window, tokens, maxTokens, cancellationToken, catchUp);
            }
        }
        else
        {
            var logits = _decoder.Decode(embeddings, count, cancellationToken);
            prefillTime = watch.Elapsed.TotalSeconds - encoderTime;
            for (int i = 0; i < maxTokens; ++i)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int token = QwenDecoder.Greedy(logits);
                if (_decoder.Tokenizer.IsEnd(token))
                {
                    break;
                }

                tokens.Add(token);
                if (progress is not null)
                {
                    ReportPrefix(tokens, ref reported, progress);
                }
                TensorWorkspace.Release(logits);
                logits = _decoder.Decode(_decoder.Embed([token]), 1, cancellationToken);
            }
        }

        string text = DecodeText(tokens);
        double decoderTime = watch.Elapsed.TotalSeconds - encoderTime;
        return new AsrResult(text, pcm16k.Length / 16000.0, encoderTime, decoderTime, tokens.Count)
        {
            NpuRuns = Rk3568EncoderBackend.ThreadRuns - before,
            DecoderNpuRuns = Rk3568EncoderBackend.ThreadRuns - before - npuRuns,
            PrefillSeconds = prefillTime,
            GenerationSeconds = decoderTime - prefillTime

        };
    }

    /// <summary>按最终句相同的规则清理已经核验的词元。</summary>
    /// <param name="tokens">已经提交的贪心输出。</param>
    /// <returns>解码后的文字。</returns>
    private string DecodeText(List<int> tokens)
    {
        string text = _decoder.Tokenizer.Decode(tokens);
        text = Regex.Replace(text, @"<[^>]*>|\[[^\]]*\]|/sil|endofbreak|FFFF|[\]&|Ｏ＆｜]", "");
        return Regex.Replace(text, @"\s+", " ").Trim();
    }

    /// <summary>按小批次报告已核验文字，避免展示不完整的 UTF-8 字符或控制标记。</summary>
    /// <param name="tokens">已经提交的贪心输出。</param>
    /// <param name="reported">已报告的词元数。</param>
    /// <param name="progress">进度回调。</param>
    private void ReportPrefix(List<int> tokens, ref int reported, Action<string> progress)
    {
        if (tokens.Count - reported < 2)
        {
            return;
        }
        string text = DecodeText(tokens);
        if (text.Length != 0 && !text.AsSpan().ContainsAny('\uFFFD', '<', '['))
        {
            progress(text);
            reported = tokens.Count;
        }
    }

    /// <summary>限制推测窗口，记录核验的实际工作量，始终使用原始完整词表。</summary>
    /// <param name="input">已确认部分的嵌入。</param>
    /// <param name="window">当前请求的未核验候选窗口。</param>
    /// <param name="tokens">到目前为止原始贪心算法选出的 token。</param>
    /// <param name="maxTokens">输出长度限制。</param>
    /// <param name="cancellationToken">停止已失效的预览或断线请求。</param>
    /// <param name="catchUp">每个核验批次开始前获取当前会话的实时压力。</param>
    private bool VerifyDraft(float[] input, DraftWindow window, List<int> tokens, int maxTokens, CancellationToken cancellationToken, Func<bool>? catchUp)
    {
        int before = tokens.Count;
        var proposal = window.Next(maxTokens - before);
        Span<int> predictions = stackalloc int[proposal.Length + 1];
        long start = LinearMeasured is null ? 0 : Stopwatch.GetTimestamp();
        bool done;
        try
        {
            if (catchUp is not null && Arm64Kernels.UseEight && FloatBackend is Rk3568EncoderBackend { IsRk3588: false, VocabBlocks: >= 12 })
            {
                _math.StreamSchedule = catchUp() ? TensorMath.StreamMode.CatchUp : TensorMath.StreamMode.Listening;
            }
            done = _decoder.Verify(input, proposal, tokens, maxTokens, Trace is not null, predictions, cancellationToken);
        }
        finally
        {
            _math.StreamSchedule = TensorMath.StreamMode.Default;
        }
        if (!done)
        {
            int end = predictions.IndexOf(-1);
            window.Advance(end < 0 ? predictions : predictions[..end], tokens.Count - before);
        }
        LinearMeasured?.Invoke($"Draft {proposal.Length}/{tokens.Count - before}", Stopwatch.GetElapsedTime(start).TotalMilliseconds);
        return done;
    }

    // 观察者可能跨请求保存数据，因此跟踪输出必须使用独立快照。
    /// <summary>
    /// 向跟踪观察者发布独立快照，避免暴露可复用的临时张量。
    /// </summary>
    /// <param name="name">待访问的命名权重、属性或跟踪项目。</param>
    /// <param name="values">按顺序排列的浮点数据。</param>
    private void EmitTrace(string name, float[] values)
    {
        if (Trace is { } observer)
        {
            observer(name, (float[])values.Clone());
        }
    }
}
