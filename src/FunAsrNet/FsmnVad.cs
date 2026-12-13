namespace FunAsrNet;

/// <summary>
/// 具有独立历史状态的因果 FSMN 检测器；特征拼接使用 20 ms 前视。
/// </summary>
public sealed class FsmnVad
{
    private readonly Gguf _model;
    private readonly TensorMath _math = new(1);
    private readonly FilterBank _bank = new();
    private readonly int _layers, _projection, _order;
    private readonly float[][] _memory;
    private readonly float[] _samples = new float[400];
    private readonly Queue<float[]> _features = new();
    private int _sampleCount, _memoryPosition;
    private bool _started, _finished;
    /// <summary>
    /// 具有独立历史状态的因果 FSMN 检测器；特征拼接使用 20 ms 前视。
    /// </summary>
    /// <param name="model">已加载的模型及其权重；发布给并发上下文后不得修改权重。</param>
    public FsmnVad(Gguf model)
    {
        _model = model;
        _layers = model.Int("vad.fsmn_layers", 4);
        _projection = model.Int("vad.proj_dim", 128);
        _order = model.Int("vad.lorder", 20);
        if (model.Int("vad.lfr_m", 5) != 5 || model.Int("vad.lfr_n", 1) != 1)
        {
            throw new NotSupportedException("VAD expects LFR 5/1");
        }

        _memory = Enumerable.Range(0, _layers).Select(_ => new float[_order * _projection]).ToArray();
    }

    /// <summary>
    /// 接收单声道采样并保留跨帧历史，返回新增帧的静音概率。
    /// </summary>
    /// <param name="samples">目标单声道采样缓冲区。</param>
    /// <param name="final">是否为最后一批输入；为 true 时刷新内部尾部状态。</param>
    /// <returns>调用成功时返回的结果；失败通过异常报告。</returns>
    public List<float> Feed(ReadOnlySpan<float> samples, bool final = false)
    {
        if (_finished)
        {
            throw new InvalidOperationException("VAD already flushed");
        }

        List<float> scores = [];
        foreach (float sample in samples)
        {
            _samples[_sampleCount++] = sample;
            if (_sampleCount != 400)
            {
                continue;
            }

            var feature = _bank.Compute80(_samples, out _);
            if (!_started)
            {
                _features.Enqueue(feature);
                _features.Enqueue(feature);
                _started = true;
            }

            _features.Enqueue(feature);
            Drain(scores);
            Array.Copy(_samples, 160, _samples, 0, 240);
            _sampleCount = 240;
        }

        if (final && _started && _features.Count > 0)
        {
            var last = _features.Last();
            _features.Enqueue(last);
            Drain(scores);
            _features.Enqueue(last);
            Drain(scores);
        }

        _finished = final;
        return scores;
    }

    /// <summary>
    /// 将已积累的特征推进 FSMN 网络，追加可输出的检测分数。
    /// </summary>
    /// <param name="scores">注意力分数或 VAD 静音概率的存储区。</param>
    private void Drain(List<float> scores)
    {
        while (_features.Count >= 5)
        {
            float[] features = new float[400];
            int offset = 0;
            foreach (var f in _features.Take(5))
            {
                f.CopyTo(features, offset);
                offset += 80;
            }

            _features.Dequeue();
            scores.Add(Score(features));
        }
    }

    /// <summary>
    /// 根据拼接后的特征计算当前帧的静音概率。
    /// </summary>
    /// <param name="features">按时间排列的输入特征。</param>
    /// <returns>计算得到的标量数值。</returns>
    public float Score(float[] features)
    {
        var shift = _model["cmvn.shift"].Values!;
        var scale = _model["cmvn.scale"].Values!;
        for (int i = 0; i < features.Length; ++i)
        {
            features[i] = (features[i] + shift[i]) * scale[i];
        }

        var h = Linear(features, "encoder.in_linear1.linear");
        h = Linear(h, "encoder.in_linear2.linear");
        Relu(h);
        for (int layer = 0; layer < _layers; ++layer)
        {
            string p = $"encoder.fsmn.{layer}.";
            var z = _math.Linear(h, 1, _model[p + "linear.linear.weight"]);
            var memory = _memory[layer];
            z.CopyTo(memory, _memoryPosition * _projection);
            var kernel = _model[p + "fsmn_block.conv_left.weight"].Values!;
            var acc = (float[])z.Clone();
            for (int k = 0; k < _order; ++k)
            {
                int at = (_memoryPosition + k + 1) % _order * _projection;
                for (int d = 0; d < _projection; ++d)
                {
                    acc[d] += memory[at + d] * kernel[k * _projection + d];
                }
            }

            h = Linear(acc, p + "affine.linear");
            Relu(h);
        }

        _memoryPosition = (_memoryPosition + 1) % _order;
        h = Linear(h, "encoder.out_linear1.linear");
        h = Linear(h, "encoder.out_linear2.linear");
        TensorMath.Softmax(h);
        return h[0];
    }

    /// <summary>
    /// 执行 VAD 模型指定层的线性变换。
    /// </summary>
    /// <param name="x">连续存储的输入张量或向量。</param>
    /// <param name="p">模型层的名称前缀。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    private float[] Linear(float[] x, string p) => _math.Linear(x, 1, _model[p + ".weight"], _model[p + ".bias"]);
    /// <summary>
    /// 原位将负数截断为零，实施 ReLU 激活。
    /// </summary>
    /// <param name="x">连续存储的输入张量或向量。</param>
    private static void Relu(float[] x)
    {
        for (int i = 0; i < x.Length; ++i)
        {
            x[i] = Math.Max(0, x[i]);
        }
    }
}

/// <summary>
/// 使用 16 kHz 采样位置表示的语音句段，结束位置不包含在区间内。
/// </summary>
/// <param name="StartSample">句段的起始采样位置。</param>
/// <param name="EndSample">句段的结束采样位置，不包含该采样。</param>
public readonly record struct SpeechSegment(long StartSample, long EndSample);
/// <summary>
/// 有界电话语音端点检测器，维护起止投票与静音计时。
/// </summary>
/// <param name="silenceMilliseconds">判定句段结束所需的静音时长，单位为毫秒。</param>
/// <param name="maxSegmentMilliseconds">单个语音句段的最大时长，单位为毫秒。</param>
public sealed class PhoneEndpoint(int silenceMilliseconds = 600, int maxSegmentMilliseconds = 12000)
{
    private readonly int[] _votes = new int[20];
    private int _voteAt, _sum, _silence, _speech;
    private long _frame, _previousEnd, _start = -1;
    private int _bestPause;
    private bool _shortened, _hadPause;
    private long _split;

    /// <summary>仅网页长语音在句中停顿处提前提交，原有端点策略保持不变。</summary>
    internal bool Adaptive
    {
        get; init;
    }

    /// <summary>按静音开始前的有效句长选择阈值，避免在同一次停顿中改变预判边界。</summary>
    private int SilenceThreshold
    {
        get
        {
            int threshold = Math.Max(1, silenceMilliseconds / 10 - 15);
            if (!Adaptive)
            {
                return threshold;
            }

            long frames = _frame - _silence - _start;
            return Math.Min(threshold, frames switch
            {
                // 连续朗读后的首次换气可能位于短语内部，等待更明确的停顿。
                >= 500 when !_hadPause => threshold,
                >= 580 => 16,
                >= 525 => 20,
                // 两段紧接且中间没有换气时，让较长的连续语音在最近一次停顿结束。
                >= 400 when _shortened && _start == _previousEnd && !_hadPause => 18,
                >= 400 => 26,
                >= 300 when !_shortened || _start == _previousEnd => 26,
                // 连续说话且已经多次换气，避免仍按完整静音阈值等待到八秒强切。
                >= 320 when _hadPause => 32,
                >= 180 when _shortened && _start == _previousEnd && _hadPause => 36,
                _ => threshold
            });
        }
    }

    /// <summary>保留短促句尾。预判和真实端点均使用下一帧的位置计算同一边界。</summary>
    private long PauseEnd
    {
        get
        {
            // 多次换气的短句将多余静音留给下一段，避免挤占下一句的起声缓冲。
            int tail = Adaptive && _shortened && _hadPause && _frame - _silence - _start is >= 320 and < 400
                && _start > _previousEnd ? 5 : 10;
            return Math.Max(_start + 1, _frame - _silence + Math.Min(_silence - 1, tail));
        }
    }

    /// <summary>
    /// 当前未闭合语音句段的起始采样位置；无活动句段时为 -1。
    /// </summary>
    public long ActiveStartSample => _start < 0 ? -1 : _start * 160;

    /// <summary>当前静音已经连续持续的帧数，每帧 10 毫秒。</summary>
    internal int SilentFrames => _silence;

    /// <summary>若静音持续到阈值，预测 Step 将返回的边界。此时帧计数已指向下一帧。</summary>
    internal SpeechSegment? Anticipated => _start >= 0 && _silence >= (Adaptive && _frame - _start >= 300 ? 20 : 30) && silenceMilliseconds >= 500
        ? new SpeechSegment(ActiveStartSample, PauseEnd * 160)
        : null;

    /// <summary>
    /// 推进一帧端点判定，并在满足结束条件时返回完整句段。
    /// </summary>
    /// <param name="silenceProbability">当前帧属于静音的概率。</param>
    /// <returns>达到端点时返回闭合句段，否则为空。</returns>
    public SpeechSegment? Step(float silenceProbability)
    {
        int vote = silenceProbability <= 0.25f ? 1 : 0;
        _sum -= _votes[_voteAt];
        _votes[_voteAt] = vote;
        _sum += vote;
        _voteAt = (_voteAt + 1) % 20;
        int change;
        if (_speech == 0 && _sum >= 15)
        {
            _speech = 1;
            change = 3;
        }
        else if (_speech == 1 && _sum <= 15)
        {
            _speech = 0;
            change = 1;
        }
        else
        {
            change = _speech == 0 ? 0 : 2;
        }

        if (change == 3 && _start < 0)
        {
            _start = Math.Max(_previousEnd, _frame - 40);
            // 特征帧按六帧一组拼接。长静音后或两句间空隙不足一组时，补回最多半组起声上下文。
            if (Adaptive && _previousEnd > 0 && (!_shortened || _start - _previousEnd < 6))
            {
                _start = Math.Max(_previousEnd, _start - 3);
            }
        }
        else if (change == 3 && _silence >= 10)
        {
            _hadPause = true;
        }

        if (change != 0)
        {
            _silence = 0;
        }
        else
        {
            ++_silence;
        }

        ++_frame;
        if (_start < 0)
        {
            return null;
        }
        if (_silence >= SilenceThreshold)
        {
            _shortened = Adaptive && _silence < Math.Max(1, silenceMilliseconds / 10 - 15);
            return Emit(PauseEnd);
        }
        if (!Adaptive)
        {
            return (_frame - _start) * 10 >= maxSegmentMilliseconds ? Emit(_frame - 1) : null;
        }

        // 保存较晚的短停顿。当说话人一直不停时，回到停顿中间切句，后半段沿用当前 VAD 状态。
        if (_frame - _start - _silence >= 500 && _silence >= Math.Max(10, _bestPause))
        {
            _bestPause = _silence;
            _split = _frame - _silence / 2;
        }
        if ((_frame - _start) * 10 < Math.Min(_silence >= 16 ? 8800 : 8000, maxSegmentMilliseconds))
        {
            return null;
        }

        long split = _bestPause > 0 ? _split : _frame;
        var result = new SpeechSegment(_start * 160, split * 160);
        _previousEnd = _start = split;
        _shortened = true;
        _hadPause = false;
        _bestPause = 0;
        return result;
    }

    /// <summary>
    /// 在输入结束时刷新尚未闭合的语音句段。
    /// </summary>
    /// <param name="totalSamples">已经接收的 16 kHz 采样总数。</param>
    /// <returns>待闭合的末尾句段；没有语音时为空。</returns>
    public SpeechSegment? Flush(long totalSamples)
    {
        if (_start < 0)
        {
            return null;
        }
        long end = (totalSamples + 159) / 160;
        // 停录时已经安静至少 300 ms 且没有新的起声趋势，沿用提前解码的同一边界。
        // 若末尾仍有持续的语音票，即使还不足以触发新句，也必须保留至最后一个样本。
        if (Adaptive && _silence >= 30 && _sum <= 2 && Anticipated.HasValue)
        {
            end = Math.Min(end, PauseEnd);
        }
        return Emit(end);
    }
    /// <summary>
    /// 结束当前句段并更新端点检测状态。
    /// </summary>
    /// <param name="end">句段结束采样位置，不包含该位置。</param>
    /// <returns>调用成功时返回的结果；失败通过异常报告。</returns>
    private SpeechSegment Emit(long end)
    {
        var result = new SpeechSegment(_start * 160, end * 160);
        _previousEnd = end;
        _hadPause = false;
        _bestPause = 0;
        _start = -1;
        _sum = 0;
        _silence = 0;
        _speech = 0;
        _voteAt = 0;
        Array.Clear(_votes);
        return result;
    }
}
