using System.Diagnostics;
using System.Threading.Channels;

namespace FunAsrNet;

/// <summary>
/// 实时转写的状态或文本事件，计时单位为秒。
/// </summary>
/// <param name="Event">事件类型，例如 ready、partial、final 或 done。</param>
/// <param name="Text">识别得到的文本。</param>
/// <param name="ElapsedSeconds">自会话开始经过的秒数。</param>
/// <param name="AudioStartSeconds">当前句段在音频中的起始秒数。</param>
/// <param name="AudioEndSeconds">当前句段在音频中的结束秒数。</param>
/// <param name="InferenceSeconds">本句段的推理耗时，单位为秒。</param>
public sealed record SpeechEvent(
    string Event,
    string Text,
    double ElapsedSeconds,
    double? AudioStartSeconds = null,
    double? AudioEndSeconds = null,
    double? InferenceSeconds = null)
{
    /// <summary>网页实时模式的分项计时；旧版事件不携带此字段。</summary>
    [System.Text.Json.Serialization.JsonIgnore(Condition = System.Text.Json.Serialization.JsonIgnoreCondition.WhenWritingNull)]
    public SpeechTiming? Timing
    {
        get; init;
    }
}

/// <summary>实时转写任务的各阶段计时。端点确认和推理可能重叠。</summary>
/// <param name="Draft">是否为未经完整解码的候选文字。</param>
/// <param name="EndpointSeconds">音频末尾到确认句段之间已接收的音频秒数。</param>
/// <param name="WaitSeconds">任务提交到返回中扣除模型推理的时间，包含调度与排队。</param>
/// <param name="EncoderSeconds">特征和编码耗时。</param>
/// <param name="DecoderSeconds">完整解码耗时。</param>
/// <param name="Precomputed">是否复用了与实际端点完全相同的提前识别结果。</param>
public sealed record SpeechTiming(bool Draft, double EndpointSeconds, double WaitSeconds, double EncoderSeconds, double DecoderSeconds, bool Precomputed)
{
    /// <summary>该结果对应的识别投影次数。复用预计算结果时不会重复调用设备。</summary>
    public long NpuRuns
    {
        get; init;
    }
    /// <summary>当前句段中用于解码词表计算的 NPU 调用次数。</summary>
    public long DecoderNpuRuns
    {
        get; init;
    }
}

/// <summary>
/// 单生产者实时音频会话；句段异步识别，过期预览被更新的预览替换。
/// </summary>
public sealed class PhoneStream : IAsyncDisposable
{
    /// <summary>
    /// 携带任务结果与取消状态的队列项。
    /// </summary>
    /// <param name="Pcm">当前任务独占持有的音频池缓冲租约。</param>
    /// <param name="Start">句段的起始采样位置。</param>
    /// <param name="End">句段的结束采样位置，不包含该位置。</param>
    /// <param name="Final">是否为不可再替换的最终句段。</param>
    /// <param name="Epoch">预览所属的句段代数，用于丢弃过期预览结果。</param>
    /// <param name="PreviewCancellation">预览独有的取消源；最终句段为空并使用会话取消令牌。</param>
    private sealed record Job(PooledAudioBuffer Pcm, long Start, long End, bool Final, int Epoch, CancellationTokenSource? PreviewCancellation) : IDisposable
    {
        /// <summary>启动排队时的单调时间戳。</summary>
        internal long Created { get; } = Stopwatch.GetTimestamp();
        /// <summary>等待端点确认期间收到的额外音频时长。</summary>
        internal double EndpointSeconds
        {
            get; init;
        }
        /// <summary>是否正在提前识别可能闭合的句段。</summary>
        internal bool Anticipated
        {
            get; init;
        }
        /// <summary>仅允许同一次发声且两侧采样点完全相同的完整识别结果被复用。</summary>
        /// <param name="final">已确认的最终句段。</param>
        /// <returns>是否可以复用。</returns>
        internal bool Matches(Job final) => Anticipated && final.Final && Epoch == final.Epoch && Start == final.Start && End == final.End;

        private readonly object _lifetime = new();
        private bool _disposed;
        /// <summary>安全取消过期预览，不归还仍由推理任务使用的音频。</summary>
        internal void CancelPreview()
        {
            lock (_lifetime)
            {
                if (!_disposed)
                {
                    PreviewCancellation?.Cancel();
                }
            }
        }
        /// <summary>在任务已结束或尚未提交时归还音频，并与并发取消安全协调。</summary>
        public void Dispose()
        {
            lock (_lifetime)
            {
                if (_disposed)
                {
                    return;
                }
                _disposed = true;
                PreviewCancellation?.Dispose();
                Pcm.Dispose();
            }
        }
    }
    private readonly Func<ReadOnlyMemory<float>, CancellationToken, Action<string>?, Func<bool>, Task<AsrResult>> _transcribe;
    private readonly Func<ReadOnlyMemory<float>, CancellationToken, Task<AsrResult>>? _draft;
    private SpeechSegment? _anticipated;
    private readonly CancellationTokenSource _stop;
    private readonly FsmnVad _vad;
    private readonly PhoneEndpoint _endpoint;
    private readonly Func<SpeechEvent, Task> _emit;
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private readonly float[] _ring = new float[16000 * 32];
    private readonly Channel<bool> _signal = Channel.CreateBounded<bool>(1);
    private readonly Queue<Job> _finals = new();
    private readonly object _sync = new();
    private readonly Task _worker;
    private readonly bool _partials;
    private readonly bool _pauseOnly;
    private Job? _preview;
    private Job? _activePreview;
    private bool _decodingFinal;
    private volatile bool _finished;
    private int _epoch;
    private long _received, _lastPreview;
    private volatile Exception? _failure;
    /// <summary>
    /// 单生产者实时音频会话；句段异步识别，过期预览被更新的预览替换。
    /// </summary>
    /// <param name="asr">独占使用的识别上下文。</param>
    /// <param name="vadModel">只读的 FSMN VAD 模型；检测历史由各会话独立维护。</param>
    /// <param name="emit">异步发送会话事件的回调；接收方应保持事件顺序。</param>
    /// <param name="partials">是否生成可能被后续结果修订的预览文本。</param>
    /// <param name="silenceMilliseconds">判定句段结束所需的静音时长，单位为毫秒。</param>
    public PhoneStream(
        FunAsr asr,
        Gguf vadModel,
        Func<SpeechEvent, Task> emit,
        bool partials = false,
        int silenceMilliseconds = 1200) : this((pcm, _) => Task.FromResult(asr.Transcribe(pcm.Span)), vadModel, emit, partials, silenceMilliseconds)
    {
    }

    /// <summary>
    /// 单生产者实时音频会话；句段异步识别，过期预览被更新的预览替换。
    /// </summary>
    /// <param name="transcribe">借用音频视图并异步返回识别结果的调度回调。</param>
    /// <param name="vadModel">只读的 FSMN VAD 模型；检测历史由各会话独立维护。</param>
    /// <param name="emit">异步发送会话事件的回调；接收方应保持事件顺序。</param>
    /// <param name="partials">是否生成可能被后续结果修订的预览文本。</param>
    /// <param name="silenceMilliseconds">判定句段结束所需的静音时长，单位为毫秒。</param>
    /// <param name="cancellationToken">用于取消排队、读取或异步等待的令牌。</param>
    public PhoneStream(
        Func<ReadOnlyMemory<float>, CancellationToken, Task<AsrResult>> transcribe,
        Gguf vadModel,
        Func<SpeechEvent, Task> emit,
        bool partials = false,
        int silenceMilliseconds = 1200,
        CancellationToken cancellationToken = default) : this((pcm, token, _, _) => transcribe(pcm, token), vadModel, emit, partials, silenceMilliseconds, cancellationToken, null)
    {
    }

    /// <summary>网页实时模式可单独调度轻量候选，最终句始终使用完整识别器。</summary>
    /// <param name="transcribe">完整识别回调，最后一个参数在停录或句段积压时返回真。</param>
    /// <param name="vadModel">只读语音检测模型。</param>
    /// <param name="emit">顺序发送事件的回调。</param>
    /// <param name="partials">是否启用预览。</param>
    /// <param name="silenceMilliseconds">确认端点的静音毫秒数。</param>
    /// <param name="cancellationToken">会话取消令牌。</param>
    /// <param name="draft">仅用于临时预览的识别器，空值保留原调度策略。</param>
    /// <param name="adaptive">长句优先选择自然停顿，限制重复预览。</param>
    /// <param name="pauseOnly">自适应模式下只在停顿时提前识别，保留最终解码时的已核验前缀。</param>
    internal PhoneStream(
        Func<ReadOnlyMemory<float>, CancellationToken, Action<string>?, Func<bool>, Task<AsrResult>> transcribe,
        Gguf vadModel,
        Func<SpeechEvent, Task> emit,
        bool partials,
        int silenceMilliseconds,
        CancellationToken cancellationToken,
        Func<ReadOnlyMemory<float>, CancellationToken, Task<AsrResult>>? draft,
        bool adaptive = false,
        bool pauseOnly = false)
    {
        _draft = partials ? draft : null;
        _transcribe = transcribe;
        _stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        _vad = new FsmnVad(vadModel);
        _endpoint = new PhoneEndpoint(silenceMilliseconds) { Adaptive = adaptive };
        _pauseOnly = adaptive && pauseOnly;
        _emit = emit;
        _partials = partials;
        _worker = Task.Run(Work);
    }

    /// <summary>
    /// 将当前帧同步写入会话缓冲并推进 VAD；异步任务使用另行持有的句段快照。
    /// </summary>
    /// <param name="pcm">单声道浮点音频采样。</param>
    public void Feed(ReadOnlySpan<float> pcm)
    {
        if (_finished)
        {
            throw new InvalidOperationException("Stream has ended");
        }

        if (_failure is not null)
        {
            throw new InvalidOperationException("Recognition worker failed", _failure);
        }

        if (pcm.Length > 16000)
        {
            throw new ArgumentException("Feed at most one second per call");
        }

        foreach (float x in pcm)
        {
            _ring[_received++ % _ring.Length] = x;
        }

        foreach (float score in _vad.Feed(pcm))
        {
            var segment = _endpoint.Step(score);
            if (segment.HasValue)
            {
                EnqueueFinal(segment.Value);
            }
        }

        if (_partials && _endpoint.ActiveStartSample >= 0)
        {
            Preview();
        }
    }

    /// <summary>说话时更新候选，停顿时尝试在不改变端点的前提下提前解码。</summary>
    private void Preview()
    {
        long start = _endpoint.ActiveStartSample;
        var candidate = _draft is null ? null : _endpoint.Anticipated;
        if (candidate.HasValue && _anticipated == candidate)
        {
            return;
        }

        Job? obsolete, active;
        lock (_sync)
        {
            active = _activePreview;
            obsolete = _preview;
            if (_draft is null)
            {
                if (_received - _lastPreview < 24000 || _received - start < 12000)
                {
                    return;
                }
            }
            else if (!candidate.HasValue && !_anticipated.HasValue)
            {
                // 恢复说话时仍须在下方取消旧的端点任务，不能直接跳过整个 Preview。
                if (_pauseOnly)
                {
                    return;
                }
                // 在长语音模式下，每段最多发起两次完整预览。识别上一段时不积压新的预览。
                long interval = _endpoint.Adaptive ? (_lastPreview <= start ? 12800 : 35200)
                    : _lastPreview <= start ? 14400 : Math.Max(16000, (_received - start) / 4);
                if ((_endpoint.Adaptive && (_decodingFinal || _received - start > 64000))
                    || _endpoint.SilentFrames >= 10 || active is not null || obsolete is not null || _finals.Count != 0
                    || _received - Math.Max(start, _lastPreview) < interval)
                {
                    return;
                }
            }

            bool resumed = _anticipated.HasValue && !candidate.HasValue;
            _anticipated = candidate;
            _preview = resumed ? null : Snapshot(start, candidate?.EndSample ?? _received, false, candidate.HasValue);
            if (!resumed)
            {
                _lastPreview = _received;
                _signal.Writer.TryWrite(true);
            }
        }
        obsolete?.CancelPreview();
        obsolete?.Dispose();
        active?.CancelPreview();
    }

    /// <summary>
    /// 刷新输入尾部并等待最终句段完成，然后发送完成事件。
    /// </summary>
    /// <returns>表示操作完成、取消或失败的异步任务。</returns>
    public async Task CompleteAsync()
    {
        if (!_finished)
        {
            foreach (float score in _vad.Feed([], true))
            {
                var segment = _endpoint.Step(score);
                if (segment.HasValue)
                {
                    EnqueueFinal(segment.Value);
                }
            }

            var trailing = _endpoint.Flush(_received);
            if (trailing.HasValue)
            {
                EnqueueFinal(trailing.Value);
            }

            Job? obsolete, active;
            lock (_sync)
            {
                _finished = true;
                obsolete = _preview;
                _preview = null;
                active = _activePreview;
            }
            obsolete?.CancelPreview();
            obsolete?.Dispose();
            active?.CancelPreview();
            _signal.Writer.TryWrite(true);
        }

        await _worker;
        if (_failure is not null)
        {
            throw new InvalidOperationException("Recognition worker failed", _failure);
        }
    }

    /// <summary>
    /// 从环形缓冲复制有效句段到池缓冲，保证排队推理期间的数据所有权。
    /// </summary>
    /// <param name="start">起始采样位置或输入偏移。</param>
    /// <param name="end">句段结束采样位置，不包含该位置。</param>
    /// <param name="final">是否为最后一批输入；为 true 时刷新内部尾部状态。</param>
    /// <param name="anticipated">是否提前计算尚未确认的句段。</param>
    /// <returns>携带音频快照的识别任务。</returns>
    private Job Snapshot(long start, long end, bool final, bool anticipated = false)
    {
        end = Math.Min(end, _received);
        start = Math.Max(0, start);
        if (start < _received - _ring.Length)
        {
            throw new InvalidOperationException("Audio ring exhausted; input exceeded recognition capacity");
        }

        var pcm = new PooledAudioBuffer(checked((int)(end - start)));
        int offset = (int)(start % _ring.Length), first = Math.Min(pcm.Memory.Length, _ring.Length - offset);
        _ring.AsSpan(offset, first).CopyTo(pcm.Memory.Span);
        _ring.AsSpan(0, pcm.Memory.Length - first).CopyTo(pcm.Memory.Span[first..]);
        return new(pcm, start, end, final, _epoch, final ? null : CancellationTokenSource.CreateLinkedTokenSource(_stop.Token))
        {
            Anticipated = anticipated,
            EndpointSeconds = (_received - end) / 16000.0
        };
    }

    /// <summary>
    /// 提交最终句段并淘汰过期预览；队列满时停止积累音频。
    /// </summary>
    /// <param name="segment">已经闭合的语音句段。</param>
    private void EnqueueFinal(SpeechSegment segment)
    {
        var job = Snapshot(segment.StartSample, segment.EndSample, true);
        if (job.Pcm.Memory.Length < 400)
        {
            job.Dispose();
            return;
        }
        Job? obsolete, active;
        lock (_sync)
        {
            if (_finals.Count >= 4)
            {
                job.Dispose();
                throw new InvalidOperationException("Recognition is overloaded (four queued segments)");
            }

            ++_epoch;
            obsolete = _preview;
            _preview = null;
            active = _activePreview;
            _anticipated = null;
            if (_draft is not null)
            {
                _lastPreview = 0;
            }
            if (active?.Matches(job) == true)
            {
                // 正在推理的候选已被真实端点确认，不再允许结束会话或后续预览淘汰它。
                _activePreview = active = null;
            }
            _finals.Enqueue(job);
        }
        obsolete?.CancelPreview();
        obsolete?.Dispose();
        active?.CancelPreview();
        _signal.Writer.TryWrite(true);
    }

    /// <summary>在核验批次之间检查排队和响应预算，长段应给随后到达的短句留出计算时间。</summary>
    /// <param name="job">仍在解码的句段。</param>
    /// <returns>停录、已有后续句段、长段或接近等待上限时返回真。</returns>
    private bool NeedsCatchUp(Job job)
    {
        return CatchUpForLatency(_finished, job.End - job.Start, Stopwatch.GetElapsedTime(job.Created).TotalSeconds)
            || HasFollowingSegment(job);
    }

    /// <summary>按音频长度和任务已用时间决定是否启用完整的核验算力。</summary>
    /// <param name="finished">是否已停录。</param>
    /// <param name="samples">本段的 16 kHz 单声道采样数。</param>
    /// <param name="elapsed">从任务入队到当前轮次的秒数。</param>
    /// <returns>需要优先控制响应时间时为真。</returns>
    internal static bool CatchUpForLatency(bool finished, long samples, double elapsed) =>
        finished || samples >= 5 * 16000 || elapsed >= Math.Clamp(samples / 16000.0 * 0.75, 1.5, 2.25);

    /// <summary>核验当前任务之后是否还有需要独立计算的句段。</summary>
    /// <param name="job">仍在解码的任务。</param>
    /// <returns>存在额外的排队推理任务时为真。</returns>
    private bool HasFollowingSegment(Job job)
    {
        lock (_sync)
        {
            // 已确认的同一句只等复用当前结果，不需要第二次解码。
            return _finals.Count > 1 || _finals.TryPeek(out var next) && !job.Matches(next);
        }
    }

    /// <summary>单独发送已确认端点的解码进度。慢客户端只保留最近一条，推理线程不会等网络。</summary>
    /// <param name="job">已确认端点的完整推理任务。</param>
    /// <returns>最终识别结果。</returns>
    private async Task<AsrResult> DecodeWithProgressAsync(Job job)
    {
        var progress = Channel.CreateBounded<string>(new BoundedChannelOptions(1)
        {
            SingleReader = true,
            SingleWriter = true,
            FullMode = BoundedChannelFullMode.DropOldest
        });
        using var stop = CancellationTokenSource.CreateLinkedTokenSource(_stop.Token);
        var task = _transcribe(job.Pcm.Memory, stop.Token, text => progress.Writer.TryWrite(text), () => NeedsCatchUp(job));
        try
        {
            while (!task.IsCompleted)
            {
                var next = progress.Reader.WaitToReadAsync(stop.Token).AsTask();
                if (await Task.WhenAny(task, next) == task || !await next)
                {
                    break;
                }
                if (progress.Reader.TryRead(out string? text))
                {
                    await _emit(new("partial", text, _clock.Elapsed.TotalSeconds, job.Start / 16000.0, job.End / 16000.0));
                }
            }
            return await task;
        }
        finally
        {
            progress.Writer.TryComplete();
            if (!task.IsCompleted)
            {
                // 网络先失败时，仍必须等工作池停止使用借入的音频再归还缓冲区。
                stop.Cancel();
                await ((Task)task).ConfigureAwait(ConfigureAwaitOptions.SuppressThrowing);
            }
        }
    }

    /// <summary>
    /// 依次处理该会话的句段与预览任务，并在任务结束后归还音频租约。
    /// </summary>
    /// <returns>表示操作完成、取消或失败的异步任务。</returns>
    private async Task Work()
    {
        (Job Source, AsrResult Result, double Wait)? completed = null;
        try
        {
            while (true)
            {
                await _signal.Reader.ReadAsync();
                while (true)
                {
                    Job? job;
                    bool finished;
                    lock (_sync)
                    {
                        job = _finals.Count > 0 ? _finals.Dequeue() : _preview;
                        _decodingFinal = job?.Final == true;
                        if (job == _preview)
                        {
                            _preview = null;
                        }
                        if (job is not null && !job.Final)
                        {
                            _activePreview = job;
                        }
                        finished = _finished;
                    }

                    if (job is null)
                    {
                        if (finished)
                        {
                            await _emit(new("done", "", _clock.Elapsed.TotalSeconds));
                            return;
                        }

                        break;
                    }

                    try
                    {
                        bool draft = _draft is not null && !job.Final && !job.Anticipated;
                        bool reuse = completed?.Source.Matches(job) == true;
                        var token = job.PreviewCancellation?.Token ?? _stop.Token;
                        var result = reuse ? completed!.Value.Result
                            : draft ? await _draft!(job.Pcm.Memory, token)
                            : job.Final && _draft is not null ? await DecodeWithProgressAsync(job)
                            : await _transcribe(job.Pcm.Memory, token, null, () => NeedsCatchUp(job));
                        double wait = reuse ? completed!.Value.Wait
                            : Math.Max(0, Stopwatch.GetElapsedTime(job.Created).TotalSeconds - result.TotalSeconds);
                        completed = job.Anticipated ? (job, result, wait) : null;
                        if (job.Final || (!job.Anticipated && (!draft || result.Text.Length > 0)
                            && job.PreviewCancellation?.IsCancellationRequested != true && job.Epoch == Volatile.Read(ref _epoch)))
                        {
                            await _emit(new(job.Final ? "final" : "partial", result.Text, _clock.Elapsed.TotalSeconds, job.Start / 16000.0, job.End / 16000.0, result.TotalSeconds)
                            {
                                Timing = _draft is null ? null : new SpeechTiming(draft && !_endpoint.Adaptive, job.EndpointSeconds, wait, result.EncoderSeconds, result.DecoderSeconds, reuse)
                                {
                                    NpuRuns = result.NpuRuns,
                                    DecoderNpuRuns = result.DecoderNpuRuns
                                }
                            });
                        }
                    }
                    catch (OperationCanceledException exception) when (!job.Final && job.PreviewCancellation?.IsCancellationRequested == true
                        && exception.CancellationToken == job.PreviewCancellation.Token && !_stop.IsCancellationRequested)
                    {
                        // 只丢弃预览的局部取消；会话取消仍由外层报告并终止工作。
                    }
                    finally
                    {
                        if (!job.Final)
                        {
                            lock (_sync)
                            {
                                if (ReferenceEquals(_activePreview, job))
                                {
                                    _activePreview = null;
                                }
                            }
                        }
                        job.Dispose();
                    }
                }
            }
        }
        catch (Exception e)
        {
            _failure = e;
        }
    }

    /// <summary>
    /// 停止接收工作并异步释放所持资源，等待正在使用的缓冲区安全归还。
    /// </summary>
    /// <returns>表示操作完成、取消或失败的异步任务。</returns>
    public async ValueTask DisposeAsync()
    {
        // 连接断开会取消排队任务；已经开始的 CPU 推理须完成后才能安全归还缓冲区。
        _stop.Cancel();
        Job? obsolete, active;
        Job[] finals;
        lock (_sync)
        {
            _finished = true;
            obsolete = _preview;
            _preview = null;
            active = _activePreview;
            finals = _finals.ToArray();
            _finals.Clear();
        }
        obsolete?.CancelPreview();
        obsolete?.Dispose();
        active?.CancelPreview();
        foreach (var job in finals)
        {
            job.Dispose();
        }
        _signal.Writer.TryWrite(true);
        await _worker;
        _stop.Dispose();
    }
}

/// <summary>
/// 维护跨帧 PCM 字节与重采样历史的电话音频解码器，每条会话使用独立实例。
/// </summary>
public sealed class PhoneAudioDecoder
{
    private readonly AudioCodec _codec;
    private readonly PolyphaseResampler? _resampler;
    private readonly short[] _pcm = new short[8000];
    private readonly float[] _floats = new float[8000];
    private int _carry = -1;
    private bool _finished;
    /// <summary>
    /// 维护跨帧 PCM 字节与重采样历史的电话音频解码器，每条会话使用独立实例。
    /// </summary>
    /// <param name="codec">PCM16、A-law 或 μ-law 输入编码。</param>
    /// <param name="sampleRate">输入或输出采样率，单位为 Hz。</param>
    public PhoneAudioDecoder(AudioCodec codec, int sampleRate)
    {
        if (!Enum.IsDefined(codec)
            || sampleRate is not (8000 or 16000 or 22050 or 24000 or 32000 or 44100 or 48000 or 96000)
            || codec != AudioCodec.Pcm16 && sampleRate != 8000)
        {
            throw new ArgumentException("G.711 requires 8000 Hz; PCM supports 8000/16000/22050/24000/32000/44100/48000/96000 Hz mono");
        }

        _codec = codec;
        if (sampleRate != 16000)
        {
            _resampler = new(sampleRate, 16000);
        }
    }

    /// <summary>
    /// 解码当前电话音频帧并转换到 16 kHz，保留跨帧字节和滤波器历史。
    /// </summary>
    /// <param name="bytes">当前调用拥有或借用的字节数据。</param>
    /// <param name="final">是否为最后一批输入；为 true 时刷新内部尾部状态。</param>
    /// <returns>按计算顺序排列的浮点结果数组。</returns>
    public float[] Decode(ReadOnlySpan<byte> bytes, bool final = false)
    {
        var output = new float[GetMaxOutput(bytes.Length)];
        int count = Decode(bytes, output, final);
        return count == output.Length ? output : output.AsSpan(0, count).ToArray();
    }

    /// <summary>
    /// 估算输入对应的输出容量上界，用于提前租用缓冲区。
    /// </summary>
    /// <param name="byteCount">本帧输入字节数。</param>
    /// <returns>足以容纳本次解码或重采样输出的采样数量上界。</returns>
    public int GetMaxOutput(int byteCount)
    {
        if (byteCount is < 0 or > 8000)
        {
            throw new ArgumentOutOfRangeException(nameof(byteCount));
        }

        int count = _codec == AudioCodec.Pcm16 ? (byteCount + 1) / 2 : byteCount;
        return _resampler?.GetMaxOutput(count) ?? count;
    }

    /// <summary>
    /// 解码当前电话音频帧并转换到 16 kHz，保留跨帧字节和滤波器历史。
    /// </summary>
    /// <param name="bytes">当前调用拥有或借用的字节数据。</param>
    /// <param name="destination">由调用方提供且容量足够的输出视图。</param>
    /// <param name="final">是否为最后一批输入；为 true 时刷新内部尾部状态。</param>
    /// <returns>计算得到的整数结果。</returns>
    public int Decode(ReadOnlySpan<byte> bytes, Span<float> destination, bool final = false)
    {
        if (_finished)
        {
            throw new InvalidOperationException("Audio already flushed");
        }

        if (bytes.Length > 8000)
        {
            throw new ArgumentException("Use short audio frames");
        }

        if (destination.Length < GetMaxOutput(bytes.Length))
        {
            throw new ArgumentException("Destination too small");
        }

        ReadOnlySpan<short> pcm;
        if (_codec != AudioCodec.Pcm16)
        {
            Span<short> values = _pcm.AsSpan(0, bytes.Length);
            G711.Decode(bytes, values, _codec == AudioCodec.Pcma);
            pcm = values;
        }
        else if (_carry < 0 && bytes.Length % 2 == 0 && BitConverter.IsLittleEndian)
        {
            // 常见的完整 PCM16 帧直接借用网络缓冲区，不再复制到 short[]。
            pcm = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, short>(bytes);
        }
        else
        {
            Span<short> values = _pcm.AsSpan(0, (bytes.Length + (_carry >= 0 ? 1 : 0)) / 2);
            int read = 0, written = 0;
            if (_carry >= 0 && bytes.Length > 0)
            {
                values[written++] = unchecked((short)(_carry | bytes[read++] << 8));
                _carry = -1;
            }

            for (; read + 1 < bytes.Length; read += 2)
            {
                values[written++] = unchecked((short)(bytes[read] | bytes[read + 1] << 8));
            }

            if (read < bytes.Length)
            {
                _carry = bytes[read];
            }

            if (final && _carry >= 0)
            {
                throw new InvalidDataException("Truncated PCM16 sample");
            }

            pcm = values;
        }

        _finished = final;
        if (_resampler is null)
        {
            AudioKernels.Pcm16ToFloat(pcm, destination);
            return pcm.Length;
        }

        Span<float> floats = _floats.AsSpan(0, pcm.Length);
        AudioKernels.Pcm16ToFloat(pcm, floats);
        return _resampler.Process(floats, destination, final);
    }
}
