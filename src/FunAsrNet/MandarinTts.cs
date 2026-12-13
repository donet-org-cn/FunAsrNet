using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace FunAsrNet;

/// <summary>
/// 中文发音词典前端，完成短语匹配、三声变调与音素编码。
/// </summary>
public sealed class MandarinFrontend
{
    private readonly Dictionary<string, string> _lexicon;
    private readonly Dictionary<string, int[]> _symbols;
    private readonly int _longest;
    private readonly bool _huayanTones;
    // 只合并常见词的重音，不按固定字数切词，保留原词典中已有的多音字读法。
    private static readonly HashSet<string> StressGroups = new(StringComparer.Ordinal)
    {
        "你好", "您好", "欢迎", "致电", "请问", "请您", "可以", "帮忙", "谢谢", "再见", "稍等", "稍后",
        "查询", "办理", "联系", "需要", "问题", "提供", "确认", "收到", "已经", "正在", "成功", "完成",
        "现在", "我们", "你们", "大家", "早上", "晚上", "上午", "下午", "天气", "很好", "高兴", "认识",
        "非常", "特别", "如果", "因为", "所以", "但是", "出去", "回来", "回家", "吃饭", "朋友", "喜欢",
        "水果", "想要", "语音", "合成", "文字", "系统", "测试", "使用", "智能", "设备", "消息", "信息"
    };
    /// <summary>
    /// 中文发音词典前端，完成短语匹配、三声变调与音素编码。
    /// </summary>
    /// <param name="lexiconPath">中文短语发音词典 JSON 文件路径。</param>
    /// <param name="configPath">模型音素表和配置 JSON 文件路径。</param>
    public MandarinFrontend(string lexiconPath, string configPath)
    {
        _lexicon = JsonSerializer.Deserialize(File.ReadAllText(lexiconPath), MandarinJsonContext.Default.Lexicon)!;
        using var config = JsonDocument.Parse(File.ReadAllText(configPath));
        _symbols = config.RootElement.GetProperty("phoneme_id_map").Deserialize(MandarinJsonContext.Default.Symbols)!;
        _longest = _lexicon.Keys.Max(k => k.Length);
        _huayanTones = _lexicon.GetValueOrDefault("好") == "χˈɑu2" && _symbols.ContainsKey("ɜ");
    }

    /// <summary>
    /// 按最长短语匹配生成音素字符串，并处理跨短语三声变调。
    /// </summary>
    /// <param name="text">待编码、识别或合成的文本。</param>
    /// <returns>完成处理后的文本。</returns>
    public string Phonemize(string text) => Phonemize(text, false);

    /// <summary>按词典类型选择变调规则，华严自然朗读在词内保留一个主要重音。</summary>
    /// <param name="text">待处理的中文文本。</param>
    /// <param name="natural">是否启用华严的上下文读音与停顿处理。</param>
    /// <returns>音素序列。</returns>
    internal string Phonemize(string text, bool natural)
    {
        natural &= _huayanTones;
        text = text.Normalize(NormalizationForm.FormKC);
        var normalized = new StringBuilder();
        foreach (char c in text)
        {
            // InvariantGlobalization 下 FormKC 可能保留全角数字。
            int digit = c is >= '０' and <= '９' ? c - '０' : c - '0';
            normalized.Append((uint)digit < 10 ? "零一二三四五六七八九"[digit] : c);
        }

        string original = text;
        text = normalized.ToString();
        var pieces = new List<string>();
        var joinNext = natural ? new HashSet<int>() : null;
        var digits = natural ? new HashSet<int>() : null;
        for (int i = 0; i < text.Length;)
        {
            char c = text[i];
            if (char.IsWhiteSpace(c))
            {
                ++i;
                continue;
            }

            string punctuation = c switch
            {
                '，' or ',' or '、' => ",",
                '。' or '.' => ".",
                '！' or '!' => "!",
                '？' or '?' => "?",
                '：' or ':' => ":",
                '；' or ';' => ";",
                _ => ""
            };
            if (punctuation.Length != 0)
            {
                pieces.Add(punctuation);
                ++i;
                continue;
            }

            if (c is '“' or '”' or '「' or '」' or '（' or '）' or '(' or ')' or '"' or '\'')
            {
                ++i;
                continue;
            }

            string? phones = null;
            int consumed = 0;
            for (int length = Math.Min(_longest, text.Length - i); length > 0; --length)
            {
                if (_lexicon.TryGetValue(text.Substring(i, length), out phones))
                {
                    consumed = length;
                    break;
                }
            }

            if (phones is null)
            {
                throw new ArgumentException($"Unsupported pronunciation at U+{(int)c:X4} ({c}); add it to the lexicon");
            }

            if (natural)
            {
                // 原词典的“一会儿”包含英文字母和数字的读音；“欢迎”中的“欢”被标成了轻声。
                if (consumed == 3 && text.AsSpan(i, 3).SequenceEqual("一会儿"))
                {
                    phones = "jiɜχˈuei5ər";
                }
                if (char.IsAsciiDigit(original[i]) || original[i] is >= '０' and <= '９')
                {
                    digits!.Add(pieces.Count);
                }
                if (consumed == 1 && i + 1 < text.Length && StressGroups.Contains(text.Substring(i, 2))
                    && !joinNext!.Contains(pieces.Count - 1))
                {
                    if (text[i] == '欢' && text[i + 1] == '迎')
                    {
                        phones = "χˈua5n";
                    }
                    joinNext.Add(pieces.Count);
                }
            }
            pieces.Add(phones);
            i += consumed;
        }

        if (pieces.Count == 0)
        {
            throw new ArgumentException("Text contains no pronounceable content");
        }

        if (natural)
        {
            return ApplyProsody(pieces, joinNext!, digits!);
        }

        // 跨词典词条进行三声变调；短语词条内部的读音已经确定。
        for (int i = 0; i + 1 < pieces.Count; ++i)
        {
            if (Regex.IsMatch(pieces[i], "3[^1-5]*$") && Regex.IsMatch(pieces[i + 1], "^[^1-5]*3"))
            {
                pieces[i] = Regex.Replace(pieces[i], "3([^1-5]*)$", "2$1");
            }
        }

        return string.Join(' ', pieces);
    }

    /// <summary>匹配华严词典的声调符号，在标点处断开连读，号码仍逐位朗读。</summary>
    /// <param name="pieces">已完成词典匹配的音素片段。</param>
    /// <param name="joinNext">与后一个音节组成一个重音组的位置。</param>
    /// <param name="digits">需要逐位朗读的数字位置。</param>
    /// <returns>带词间停顿的音素串。</returns>
    private static string ApplyProsody(List<string> pieces, HashSet<int> joinNext, HashSet<int> digits)
    {
        var output = new StringBuilder();
        const string marks = ",.!?:;";
        const string tones = "125ɜ";
        for (int i = 0; i < pieces.Count; i++)
        {
            string part = pieces[i];
            bool mark = part.Length == 1 && marks.Contains(part[0]);
            if (i > 0 && !mark && !joinNext.Contains(i - 1))
            {
                string previous = pieces[i - 1];
                output.Append(previous.Length == 1 && marks.Contains(previous[0]) ? "  " : " ");
            }

            // 例如“你/好”的末、首声调均标为 2，前字变成与“麻”相同的 ɜ。
            int last = part.AsSpan().LastIndexOfAny(tones);
            if (last >= 0 && part[last] == '2' && i + 1 < pieces.Count && !digits.Contains(i) && !digits.Contains(i + 1))
            {
                string next = pieces[i + 1];
                int first = next.AsSpan().IndexOfAny(tones);
                if (first >= 0 && next[first] == '2')
                {
                    part = part[..last] + 'ɜ' + part[(last + 1)..];
                }
            }
            bool join = joinNext.Contains(i) && i + 1 < pieces.Count && pieces[i + 1].Contains('ˈ');
            output.Append(join ? part.Replace("ˈ", "") : part);
        }
        return output.ToString();
    }

    /// <summary>
    /// 将中文文本转换为模型的音素 ID 序列，含边界与间隔符。
    /// </summary>
    /// <param name="text">待编码、识别或合成的文本。</param>
    /// <returns>按输出顺序排列的整数数组。</returns>
    public int[] Encode(string text) => Encode(text, false);

    /// <summary>使用指定的中文韵律规则生成模型输入。</summary>
    /// <param name="text">待编码文本。</param>
    /// <param name="natural">是否启用自然朗读。</param>
    /// <returns>顺序排列的模型音素编号。</returns>
    internal int[] Encode(string text, bool natural)
    {
        string phonemes = Phonemize(text, natural);
        var ids = new List<int>();
        ids.AddRange(_symbols["^"]);
        ids.AddRange(_symbols["_"]);
        foreach (var rune in phonemes.EnumerateRunes())
        {
            if (!_symbols.TryGetValue(rune.ToString(), out var values))
            {
                throw new ArgumentException($"Model does not support phoneme {rune}");
            }

            ids.AddRange(values);
            ids.AddRange(_symbols["_"]);
        }

        ids.AddRange(_symbols["$"]);
        return ids.ToArray();
    }
}

/// <summary>
/// 中文语音合成上下文；同一实例须串行调用，不同上下文可共享只读权重。
/// </summary>
public sealed class MandarinTts
{
    private readonly ManagedOnnx _engine;
    private readonly Func<string, int[]> _encode;
    private readonly MandarinFrontend? _huayan;
    private readonly MeloFrontend? _melo;
    private readonly bool _icefall;
    /// <summary>可选计算后端，须在首次合成前配置，调用方须保持其生命周期覆盖全部合成。</summary>
    public IFloatComputeBackend? FloatBackend
    {
        get => _engine.FloatBackend;
        set => _engine.FloatBackend = value;
    }
    /// <summary>
    /// 当前模型原生采样率，重采样必须使用此值。
    /// </summary>
    public int NativeSampleRate { get; } = SampleRate;
    /// <summary>
    /// 当前模型可选择的发音人数，编号从零开始。
    /// </summary>
    public int SpeakerCount { get; } = 1;
    /// <summary>
    /// Huayan 模型原生输出采样率，固定为 22,050 Hz。
    /// </summary>
    public const int SampleRate = 22050;
    /// <summary>
    /// 单发音人中文语音合成上下文；同一实例须串行调用，输出为 22,050 Hz 浮点音频。
    /// </summary>
    /// <param name="modelPath">Huayan ONNX 模型文件路径。</param>
    /// <param name="lexiconPath">中文短语发音词典 JSON 文件路径。</param>
    /// <param name="threads">算子使用的最大计算线程数。</param>
    public MandarinTts(string modelPath, string lexiconPath, int threads = 4) : this(new OnnxModel(modelPath), lexiconPath, modelPath + ".json", threads)
    {
    }

    /// <summary>
    /// 单发音人中文语音合成上下文；同一实例须串行调用，输出为 22,050 Hz 浮点音频。
    /// </summary>
    /// <param name="model">已加载的模型及其权重；发布给并发上下文后不得修改权重。</param>
    /// <param name="lexiconPath">中文短语发音词典 JSON 文件路径。</param>
    /// <param name="configPath">模型音素表和配置 JSON 文件路径。</param>
    /// <param name="threads">算子使用的最大计算线程数。</param>
    public MandarinTts(OnnxModel model, string lexiconPath, string configPath, int threads = 4)
    {
        // 实测 Huayan 声码器的长窄张量更适合行主序矩阵内核。
        _engine = new ManagedOnnx(model, new TensorMath(threads) { Optimized = false });
        _huayan = new MandarinFrontend(lexiconPath, configPath);
        _encode = _huayan.Encode;
    }

    /// <summary>为固定的中英双语 MeloTTS 导出创建独立的推理上下文。</summary>
    /// <param name="model">带中英模型元数据的 ONNX 权重。</param>
    /// <param name="frontend">与权重匹配的共享词典。</param>
    /// <param name="threads">最大计算线程数。</param>
    internal MandarinTts(OnnxModel model, MeloFrontend frontend, int threads = 4)
    {
        var meta = model.Metadata;
        if (!model.Inputs.SequenceEqual(new[] { "x", "x_lengths", "tones", "sid", "noise_scale", "length_scale", "noise_scale_w" })
            || meta.GetValueOrDefault("model_type") != "melo-vits" || meta.GetValueOrDefault("sample_rate") != "44100"
            || meta.GetValueOrDefault("n_speakers") != "1" || meta.GetValueOrDefault("speaker_id") != "1"
            || meta.GetValueOrDefault("add_blank") != "1" || meta.GetValueOrDefault("tone_start") != "0"
            || meta.GetValueOrDefault("lang_id") != "3")
        {
            throw new InvalidDataException("当前 MeloTTS 适配器需要配套的中英单发音人模型。");
        }
        _engine = new ManagedOnnx(model, new TensorMath(threads) { Optimized = false });
        _melo = frontend;
        _encode = text => frontend.Encode(text).Phones;
        NativeSampleRate = 44100;
    }

    /// <summary>
    /// 创建 AISHELL3 多发音人推理上下文，共享权重及只读拼音词典。
    /// </summary>
    /// <param name="model">已加载的 Icefall VITS 模型与元数据。</param>
    /// <param name="frontend">与模型配套的只读音素编码器。</param>
    /// <param name="threads">张量计算的最大线程数。</param>
    public MandarinTts(OnnxModel model, IcefallFrontend frontend, int threads = 4)
    {
        if (!model.Inputs.SequenceEqual(new[] { "tokens", "tokens_lens", "noise_scale", "alpha", "noise_scale_dur", "speaker" }))
        {
            throw new InvalidDataException("当前 AISHELL3 适配器不支持该模型的输入契约。");
        }

        _engine = new ManagedOnnx(model, new TensorMath(threads) { Optimized = false });
        _encode = frontend.Encode;
        _icefall = true;
        NativeSampleRate = int.Parse(model.Metadata["sample_rate"], System.Globalization.CultureInfo.InvariantCulture);
        SpeakerCount = int.Parse(model.Metadata["n_speakers"], System.Globalization.CultureInfo.InvariantCulture);
    }

    /// <summary>
    /// 按当前模型原生采样率生成单声道语音；长文本按句段处理后合并。
    /// </summary>
    /// <param name="text">待编码、识别或合成的文本。</param>
    /// <param name="speed">语速倍率，范围 0.5 到 2，1 为默认语速。</param>
    /// <param name="seed">随机种子；相同模型、文本、参数和运行环境可重复生成。</param>
    /// <param name="noise">潜变量随机度，范围 0 到 2，默认 0.667。</param>
    /// <param name="durationNoise">时长随机度，范围 0 到 2，默认 0.8。</param>
    /// <param name="speakerId">模型内部发音人编号，须在零到发音人数减一之间。</param>
    /// <returns>原生采样率的单声道浮点数组，生命期由调用方管理。</returns>
    public float[] Synthesize(string text, float speed = 1, int seed = 1, float noise = 0.667f, float durationNoise = 0.8f, int speakerId = 0) =>
        Synthesize(text, speed, seed, noise, durationNoise, speakerId, false);

    /// <summary>在同一个合成实例上按请求选择发音规则，不修改共享模型状态。</summary>
    /// <param name="text">待朗读的文本。</param>
    /// <param name="speed">语速倍率。</param>
    /// <param name="seed">随机种子。</param>
    /// <param name="noise">潜变量随机度。</param>
    /// <param name="durationNoise">时长随机度。</param>
    /// <param name="speakerId">发音人编号。</param>
    /// <param name="natural">是否启用华严自然朗读。</param>
    /// <returns>模型原生采样率下的音频。</returns>
    internal float[] Synthesize(string text, float speed, int seed, float noise, float durationNoise, int speakerId, bool natural)
    {
        if (string.IsNullOrWhiteSpace(text)
            || text.Length > 200
            || speed is < 0.5f or > 2
            || !float.IsFinite(speed)
            || seed < 0
            || !float.IsFinite(noise)
            || noise is < 0 or > 2
            || !float.IsFinite(durationNoise)
            || durationNoise is < 0 or > 2)
        {
            throw new ArgumentException("文本长度须为 1–200 字符，语速 0.5–2，种子非负，两项随机度须为 0–2 的有限数值");
        }

        if (text.Length > 40)
        {
            return SynthesizeChunks(text, speed, seed, noise, durationNoise, speakerId, natural).SelectMany(x => x).ToArray();
        }

        return SynthesizePart(text, speed, seed, noise, durationNoise, speakerId, natural);
    }

    /// <summary>
    /// 预先验证文本长度与发音词典覆盖，避免发送音频后才发现不支持的字符。
    /// </summary>
    /// <param name="text">待编码、识别或合成的文本。</param>
    public void ValidateText(string text) => ValidateText(text, false);

    /// <summary>预先验证选定朗读方式的音素。</summary>
    /// <param name="text">待合成文本。</param>
    /// <param name="natural">是否启用华严自然朗读。</param>
    internal void ValidateText(string text, bool natural)
    {
        if (string.IsNullOrWhiteSpace(text) || text.Length > 200)
        {
            throw new ArgumentException("Use 1..200 characters per request");
        }

        if (natural && _huayan is not null)
        {
            _huayan.Encode(text, true);
        }
        else
        {
            _encode(text);
        }
    }

    /// <summary>
    /// 按标点和长度切分文本，逐段生成浮点音频；枚举期间独占该合成上下文。
    /// </summary>
    /// <param name="text">待编码、识别或合成的文本。</param>
    /// <param name="speed">语速倍率，范围 0.5 到 2，1 为默认语速。</param>
    /// <param name="seed">随机种子；相同模型、文本、参数和运行环境可重复生成。</param>
    /// <param name="noise">潜变量随机度，范围 0 到 2，默认 0.667。</param>
    /// <param name="durationNoise">时长随机度，范围 0 到 2，默认 0.8。</param>
    /// <param name="speakerId">模型内部发音人编号；所有句段保持同一编号。</param>
    /// <returns>按播放顺序产生的原生采样率单声道音频块。</returns>
    public IEnumerable<float[]> SynthesizeChunks(string text, float speed = 1, int seed = 1, float noise = 0.667f, float durationNoise = 0.8f, int speakerId = 0) =>
        SynthesizeChunks(text, speed, seed, noise, durationNoise, speakerId, false);

    /// <summary>按同一种朗读规则分段合成长文本。</summary>
    /// <param name="text">待合成的文本。</param>
    /// <param name="speed">语速倍率。</param>
    /// <param name="seed">随机种子。</param>
    /// <param name="noise">潜变量随机度。</param>
    /// <param name="durationNoise">时长随机度。</param>
    /// <param name="speakerId">发音人编号。</param>
    /// <param name="natural">是否启用华严自然朗读。</param>
    /// <returns>按播放顺序产生的音频块。</returns>
    private IEnumerable<float[]> SynthesizeChunks(string text, float speed, int seed, float noise, float durationNoise, int speakerId, bool natural)
    {
        if (string.IsNullOrWhiteSpace(text)
            || text.Length > 200
            || speed is < 0.5f or > 2
            || !float.IsFinite(speed)
            || seed < 0
            || !float.IsFinite(noise)
            || noise is < 0 or > 2
            || !float.IsFinite(durationNoise)
            || durationNoise is < 0 or > 2)
        {
            throw new ArgumentException("文本长度须为 1–200 字符，语速 0.5–2，种子非负，两项随机度须为 0–2 的有限数值");
        }

        var chunk = new StringBuilder();
        int index = 0;
        foreach (char c in text)
        {
            chunk.Append(c);
            if (chunk.Length >= 24 || c is '，' or '。' or '！' or '？' or '；' or ',' or '.' or '!' or '?' or ';')
            {
                string part = chunk.ToString();
                chunk.Clear();
                if (part.Any(char.IsLetterOrDigit))
                {
                    yield return SynthesizePart(part, speed, unchecked(seed + index++) & int.MaxValue, noise, durationNoise, speakerId, natural);
                }
            }
        }

        if (chunk.ToString().Any(char.IsLetterOrDigit))
        {
            yield return SynthesizePart(chunk.ToString(), speed, unchecked(seed + index) & int.MaxValue, noise, durationNoise, speakerId, natural);
        }
    }

    /// <summary>
    /// 将短句编码为音素，并向当前 VITS 模型传入发音人及合成参数。
    /// </summary>
    /// <param name="text">待编码、识别或合成的文本。</param>
    /// <param name="speed">语速倍率，范围 0.5 到 2，1 为默认语速。</param>
    /// <param name="seed">随机种子；相同模型、文本、参数和运行环境可重复生成。</param>
    /// <param name="noise">潜变量随机度，范围 0 到 2，默认 0.667。</param>
    /// <param name="durationNoise">时长随机度，范围 0 到 2，默认 0.8。</param>
    /// <param name="speakerId">模型内部发音人编号。</param>
    /// <param name="natural">是否启用华严自然朗读。</param>
    /// <returns>当前短句的原生采样率单声道浮点采样。</returns>
    private float[] SynthesizePart(string text, float speed, int seed, float noise, float durationNoise, int speakerId, bool natural)
    {
        if ((uint)speakerId >= (uint)SpeakerCount)
        {
            throw new ArgumentOutOfRangeException(nameof(speakerId), $"发音人编号须为 0–{SpeakerCount - 1}。");
        }

        var melo = _melo?.Encode(text);
        int[] ids = melo?.Phones ?? (natural && _huayan is not null ? _huayan.Encode(text, true) : _encode(text));
        var tokens = new Tensor(ids.Select(i => (float)i).ToArray(), [1, ids.Length], true);
        var length = new Tensor([(float)ids.Length], [1], true);
        Dictionary<string, Tensor> inputs = melo.HasValue
            ? new()
            {
                ["x"] = tokens,
                ["x_lengths"] = length,
                ["tones"] = new(melo.Value.Tones.Select(i => (float)i).ToArray(), [1, ids.Length], true),
                // 本导出的中文发音人在原始训练模型中是 1 号，对外仍按单发音人从 0 开始。
                ["sid"] = new([1], [1], true),
                ["noise_scale"] = new([noise], [1]),
                ["length_scale"] = new([1 / speed], [1]),
                ["noise_scale_w"] = new([durationNoise], [1])
            }
            : _icefall
            ? new()
            {
                ["tokens"] = tokens,
                ["tokens_lens"] = length,
                ["noise_scale"] = new([noise], [1]),
                ["alpha"] = new([1 / speed], [1]),
                ["noise_scale_dur"] = new([durationNoise], [1]),
                ["speaker"] = new([(float)speakerId], [1], true)
            }
            : new()
            {
                ["input"] = tokens,
                ["input_lengths"] = length,
                ["scales"] = new([noise, 1 / speed, durationNoise], [3])
            };
        var outputs = _engine.Run(inputs, seed);
        var audio = outputs.Values.First().Data;
        if (audio.Any(x => !float.IsFinite(x)))
        {
            throw new InvalidDataException("TTS generated non-finite samples");
        }

        return audio;
    }
}
