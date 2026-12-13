using System.Collections.Concurrent;
using FunAsrNet;

namespace FunAsrNet.Checks;

/// <summary>验证过期预览排队取消、运行中音频所有权和最终句事件顺序。</summary>
internal static class PhonePreviewCancellationChecks
{
    /// <summary>使用确定性微型 VAD 与受控推理任务，避免依赖正式模型或 CPU 基准。</summary>
    /// <param name="check">记录断言及其说明的回调。</param>
    /// <returns>全部调度检查完成后结束的任务。</returns>
    internal static async Task RunAsync(Action<bool, string> check)
    {
        CheckBoundaries(check);
        CheckDraftAlignment(check);
        check(!PhoneStream.CatchUpForLatency(false, 79999, 0.5), "五秒以内的短语在预算内先用低占用路径");
        check(PhoneStream.CatchUpForLatency(false, 80000, 0.5), "长段首轮优先避免下一句积压");
        check(PhoneStream.CatchUpForLatency(false, 64000, 2.25), "普通句段在等待上限切换");
        check(PhoneStream.CatchUpForLatency(true, 16000, 0), "停录信号优先于时间预算");
        check(!PhoneStream.CatchUpForLatency(false, 16000, 1.49) && PhoneStream.CatchUpForLatency(false, 16000, 1.5),
            "极短句等待下限稳定");
        var model = CreateSpeechVad();
        using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        await CheckQueuedAsync(model, check, deadline.Token);
        await CheckRunningAsync(model, check, deadline.Token);
        await CheckReplacementAsync(model, check, deadline.Token);
        await CheckStopAsync(model, check, deadline.Token);
        await CheckLiveAsync(check, deadline.Token, false);
        await CheckLiveAsync(check, deadline.Token, true);
        await CheckLiveAsync(check, deadline.Token, false, pauseOnly: true);
        await CheckLiveAsync(check, deadline.Token, true, pauseOnly: true);
    }

    /// <summary>用微型字节词表检查候选漏字与重复字，不依赖外部模型文件。</summary>
    /// <param name="check">记录断言及其说明的回调。</param>
    private static void CheckDraftAlignment(Action<bool, string> check)
    {
        var model = CreateSpeechVad();
        var symbols = new char[256];
        int extra = 0;
        for (int i = 0; i < symbols.Length; ++i)
        {
            symbols[i] = (char)(i is >= 33 and <= 126 or >= 161 and <= 172 or >= 174 ? i : 256 + extra++);
        }
        string[] terms = "孩子来了田山水地口，。？！、：；".Select(c => c.ToString()).Append("孩子们").ToArray();
        var pieces = terms.Select(t => new string(System.Text.Encoding.UTF8.GetBytes(t).Select(b => symbols[b]).ToArray())).ToArray();
        model.Metadata["tokenizer.ggml.tokens"] = pieces.Append("<|im_end|>").ToArray();
        model.Metadata["tokenizer.ggml.merges"] = pieces.Where(piece => piece.Length == 3)
            .SelectMany(piece => new[] { piece.Insert(1, " ")[..3], piece.Insert(2, " ") }).Distinct().ToArray();
        var tokenizer = new ByteBpe(model);
        var missing = new DraftWindow(tokenizer, "孩子来了");
        missing.Advance([tokenizer.Encode("孩子们").Single(), tokenizer.Encode("子").Single()], 1);
        check(tokenizer.Decode(missing.Next(8)) == "来了。", "合并词元只消耗匹配部分，保留漏字之后的候选");
        var repeated = new DraftWindow(tokenizer, "田山水地口水");
        repeated.Advance(tokenizer.Encode("水山水"), 1);
        check(tokenizer.Decode(repeated.Next(8)) == "山水地口水。", "后文仍对齐时不应跳过同字前的候选");
    }

    /// <summary>验证持续静音时复用完整推理，恢复说话时取消旧推理并保留全部输入。</summary>
    /// <param name="check">断言回调。</param>
    /// <param name="deadline">测试超时令牌。</param>
    /// <param name="resume">是否在端点确认之前继续说话。</param>
    /// <param name="pauseOnly">只在停顿时提前识别，持续说话期间不运行预览。</param>
    /// <returns>事件序列验证完成后结束。</returns>
    private static async Task CheckLiveAsync(Action<bool, string> check, CancellationToken deadline, bool resume, bool pauseOnly = false)
    {
        var vad = CreateSpeechVad();
        var events = new ConcurrentQueue<SpeechEvent>();
        var preview = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var early = new TaskCompletionSource<CancellationToken>(TaskCreationOptions.RunContinuationsAsynchronously);
        var release = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var progress = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        Func<bool>? pressure = null;
        bool? listening = null, ended = null;
        int calls = 0, draftCalls = 0;
        await using var stream = new PhoneStream(async (pcm, token, report, catchUp) =>
        {
            if (++calls == 1)
            {
                pressure = catchUp;
                listening = !catchUp();
                early.SetResult(token);
                await release.Task.WaitAsync(token);
                ended = catchUp();
            }
            else
            {
                report!("verified");
                await progress.Task.WaitAsync(token);
            }
            return Result("final:" + pcm.Length, pcm.Length);
        }, vad, message =>
        {
            events.Enqueue(message);
            if (message.Timing?.Draft == true)
            {
                preview.TrySetResult();
            }
            if (message.Text == "verified")
            {
                progress.TrySetResult();
            }
            return Task.CompletedTask;
        }, true, 900, deadline, (pcm, _) =>
        {
            Interlocked.Increment(ref draftCalls);
            return Task.FromResult(Result("draft", pcm.Length));
        }, adaptive: pauseOnly, pauseOnly: pauseOnly);

        FeedSeconds(stream, 1);
        if (!pauseOnly)
        {
            await preview.Task.WaitAsync(deadline);
        }
        vad.Tensors["encoder.out_linear2.linear.bias"].Values = [10f, -10f];
        stream.Feed(new float[8000]);
        var earlyToken = await early.Task.WaitAsync(deadline);
        check(listening == true, "预先识别从监听状态开始");
        check(pauseOnly ? events.IsEmpty && Volatile.Read(ref draftCalls) == 0 : events.Count == 1 && events.First().Text == "draft",
            "A pending endpoint allows only the requested previews");
        if (resume)
        {
            vad.Tensors["encoder.out_linear2.linear.bias"].Values = [-10f, 10f];
        }
        stream.Feed(new float[8000]);
        check(resume || pressure?.Invoke() == false, "同一端点的确认任务只复用当前结果，不计作积压");
        Task complete = stream.CompleteAsync();
        check(earlyToken.IsCancellationRequested == resume, "Early inference survives exactly matching final boundaries only");
        release.SetResult();
        await complete.WaitAsync(deadline);
        var final = events.Single(e => e.Event == "final");
        check(resume || ended == true, "停录后尚未完成的核验可以切换到追赶模式");
        check(calls == (resume ? 2 : 1) && final.Timing?.Precomputed == !resume, "A matching prediction avoids one full decode");
        check(final.Text == "final:" + (int)Math.Round(final.AudioEndSeconds!.Value * 16000), "Only exact samples can become final");
        check(!resume || final.Text == "final:32000" && progress.Task.IsCompletedSuccessfully, "Resuming speech preserves all input and emits verified progress");
        check(events.Last().Event == "done" && events.ToArray()[^2].Event == "final", "Draft and progress cannot overwrite final text");
    }

    /// <summary>占用全局池，确认最终句能取消排队预览而不执行多余模型调用。</summary>
    /// <param name="model">始终判定语音的确定性微型 VAD。</param>
    /// <param name="check">记录断言及其说明的回调。</param>
    /// <param name="deadline">检查超时令牌。</param>
    /// <returns>检查完成后结束的任务。</returns>
    private static async Task CheckQueuedAsync(Gguf model, Action<bool, string> check, CancellationToken deadline)
    {
        await using var pool = new BoundedInferencePool<object>([new object()], 4);
        using var release = new ManualResetEventSlim();
        var busy = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var previewQueued = new TaskCompletionSource<CancellationToken>(TaskCreationOptions.RunContinuationsAsynchronously);
        var finalQueued = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var events = new ConcurrentQueue<SpeechEvent>();
        int submitted = 0, executed = 0;
        var blocker = pool.RunAsync(_ =>
        {
            busy.SetResult();
            if (!release.Wait(10000))
            {
                throw new TimeoutException();
            }
            return 1;
        });
        await busy.Task.WaitAsync(deadline);
        await using var stream = new PhoneStream((pcm, token) =>
        {
            int call = Interlocked.Increment(ref submitted);
            var result = pool.RunAsync(_ =>
            {
                Interlocked.Increment(ref executed);
                return Result("final", pcm.Length);
            }, token);
            if (call == 1)
            {
                previewQueued.SetResult(token);
            }
            else
            {
                finalQueued.TrySetResult();
            }
            return result;
        }, model, message => { events.Enqueue(message); return Task.CompletedTask; }, true);
        try
        {
            FeedSeconds(stream, 2);
            CancellationToken previewToken = await previewQueued.Task.WaitAsync(deadline);
            Task complete = stream.CompleteAsync();
            await finalQueued.Task.WaitAsync(deadline);
            check(previewToken.IsCancellationRequested && executed == 0, "Final cancels queued preview before any obsolete inference executes");
            release.Set();
            await blocker.WaitAsync(deadline);
            await complete.WaitAsync(deadline);
            check(executed == 1 && submitted == 2, "Queued preview cancellation leaves exactly one final inference");
            check(events.Select(message => message.Event).SequenceEqual(new[] { "final", "done" }), "Queued preview cancellation publishes final then done without stale partial");
        }
        finally
        {
            release.Set();
        }
    }

    /// <summary>确认运行中取消仍持有音频，最终句必须等安全返回后开始。</summary>
    /// <param name="model">始终判定语音的确定性微型 VAD。</param>
    /// <param name="check">记录断言及其说明的回调。</param>
    /// <param name="deadline">检查超时令牌。</param>
    /// <returns>检查完成后结束的任务。</returns>
    private static async Task CheckRunningAsync(Gguf model, Action<bool, string> check, CancellationToken deadline)
    {
        await using var pool = new BoundedInferencePool<object>([new object()], 4);
        using var release = new ManualResetEventSlim();
        var previewStarted = new TaskCompletionSource<CancellationToken>(TaskCreationOptions.RunContinuationsAsynchronously);
        var events = new ConcurrentQueue<SpeechEvent>();
        int submitted = 0;
        bool audioPreserved = false;
        await using var stream = new PhoneStream((pcm, token) =>
        {
            int call = Interlocked.Increment(ref submitted);
            return pool.RunAsync(_ =>
            {
                if (call == 1)
                {
                    float expected = pcm.Span[0];
                    previewStarted.SetResult(token);
                    if (!release.Wait(10000))
                    {
                        throw new TimeoutException();
                    }
                    audioPreserved = pcm.Span[0] == expected && pcm.Span[^1] == expected;
                }
                return Result(call == 1 ? "obsolete" : "final", pcm.Length);
            }, token);
        }, model, message => { events.Enqueue(message); return Task.CompletedTask; }, true);
        try
        {
            FeedSeconds(stream, 2);
            CancellationToken previewToken = await previewStarted.Task.WaitAsync(deadline);
            Task complete = stream.CompleteAsync();
            check(previewToken.IsCancellationRequested && !complete.IsCompleted && submitted == 1, "Running preview cancellation retains borrowed audio until synchronous inference exits");
            release.Set();
            await complete.WaitAsync(deadline);
            check(audioPreserved && submitted == 2, "Running canceled preview releases safely before final inference");
            check(events.Select(message => message.Event).SequenceEqual(new[] { "final", "done" }), "Running canceled preview never publishes stale text");
        }
        finally
        {
            release.Set();
        }
    }

    /// <summary>确认新预览安全替换被全局队列阻塞的旧预览。</summary>
    /// <param name="model">始终判定语音的确定性微型 VAD。</param>
    /// <param name="check">记录断言及其说明的回调。</param>
    /// <param name="deadline">检查超时令牌。</param>
    /// <returns>检查完成后结束的任务。</returns>
    private static async Task CheckReplacementAsync(Gguf model, Action<bool, string> check, CancellationToken deadline)
    {
        var previewQueued = new TaskCompletionSource<CancellationToken>(TaskCreationOptions.RunContinuationsAsynchronously);
        var replacementQueued = new TaskCompletionSource<CancellationToken>(TaskCreationOptions.RunContinuationsAsynchronously);
        int submitted = 0;
        await using var stream = new PhoneStream(async (pcm, token) =>
        {
            int call = Interlocked.Increment(ref submitted);
            if (call == 1)
            {
                previewQueued.SetResult(token);
            }
            else if (call == 2)
            {
                replacementQueued.SetResult(token);
            }
            else
            {
                return Result("final", pcm.Length);
            }
            await Task.Delay(Timeout.Infinite, token);
            throw new InvalidOperationException("Canceled preview unexpectedly continued");
        }, model, _ => Task.CompletedTask, true);
        FeedSeconds(stream, 2);
        CancellationToken original = await previewQueued.Task.WaitAsync(deadline);
        FeedSeconds(stream, 2);
        CancellationToken replacement = await replacementQueued.Task.WaitAsync(deadline);
        check(original.IsCancellationRequested && !replacement.IsCancellationRequested, "New preview cancels obsolete queued preview while retaining latest preview");
        await stream.CompleteAsync().WaitAsync(deadline);
        check(replacement.IsCancellationRequested && submitted == 3, "Complete cancels latest preview and still recognizes final segment");
    }

    /// <summary>确认会话取消不会被当作预览局部取消吞掉或发送成功完成事件。</summary>
    /// <param name="model">始终判定语音的确定性微型 VAD。</param>
    /// <param name="check">记录断言及其说明的回调。</param>
    /// <param name="deadline">检查超时令牌。</param>
    /// <returns>检查完成后结束的任务。</returns>
    private static async Task CheckStopAsync(Gguf model, Action<bool, string> check, CancellationToken deadline)
    {
        using var stop = new CancellationTokenSource();
        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var events = new ConcurrentQueue<SpeechEvent>();
        await using var stream = new PhoneStream(async (pcm, token) =>
        {
            started.SetResult();
            await Task.Delay(Timeout.Infinite, token);
            return Result("unexpected", pcm.Length);
        }, model, message => { events.Enqueue(message); return Task.CompletedTask; }, true, cancellationToken: stop.Token);
        FeedSeconds(stream, 2);
        await started.Task.WaitAsync(deadline);
        stop.Cancel();
        bool rejected = false;
        try
        {
            await stream.CompleteAsync().WaitAsync(deadline);
        }
        catch (InvalidOperationException exception) when (exception.InnerException is OperationCanceledException)
        {
            rejected = true;
        }
        check(rejected && events.IsEmpty, "Session cancellation is propagated without false final or done events");
    }

    /// <summary>构造始终为语音的微型 VAD，测试只覆盖调度而不依赖实际声学模型。</summary>
    /// <returns>具有最小线性层和确定性输出概率的独立模型。</returns>
    private static Gguf CreateSpeechVad()
    {
        string path = Path.GetTempFileName();
        Gguf model;
        try
        {
            using (var writer = new BinaryWriter(File.Create(path)))
            {
                writer.Write(0x46554747U);
                writer.Write(3U);
                writer.Write(0UL);
                writer.Write(0UL);
            }
            model = new Gguf(path);
        }
        finally
        {
            File.Delete(path);
        }
        model.Metadata.Add("vad.fsmn_layers", 0);
        model.Metadata.Add("vad.proj_dim", 1);
        model.Metadata.Add("vad.lorder", 1);
        model.Tensors.Add("cmvn.shift", new("cmvn.shift", [400])
        {
            Values = new float[400]
        });
        model.Tensors.Add("cmvn.scale", new("cmvn.scale", [400])
        {
            Values = new float[400]
        });
        AddLinear(model, "encoder.in_linear1.linear", 400, 1);
        AddLinear(model, "encoder.in_linear2.linear", 1, 1);
        AddLinear(model, "encoder.out_linear1.linear", 1, 1);
        AddLinear(model, "encoder.out_linear2.linear", 1, 2);
        model.Tensors["encoder.out_linear2.linear.bias"].Values = [-10f, 10f];
        return model;
    }

    /// <summary>添加输出为零的最小线性层。</summary>
    /// <param name="model">接收测试权重的模型。</param>
    /// <param name="name">线性层名称前缀。</param>
    /// <param name="width">输入宽度。</param>
    /// <param name="rows">输出宽度。</param>
    private static void AddLinear(Gguf model, string name, int width, int rows)
    {
        model.Tensors.Add(name + ".weight", new(name + ".weight", [width, rows])
        {
            Values = new float[width * rows]
        });
        model.Tensors.Add(name + ".bias", new(name + ".bias", [rows])
        {
            Values = new float[rows]
        });
    }

    /// <summary>输入指定秒数的有效音频，每次不超过服务允许的一秒。</summary>
    /// <param name="stream">接收音频的独立会话。</param>
    /// <param name="seconds">输入秒数。</param>
    private static void FeedSeconds(PhoneStream stream, int seconds)
    {
        float[] audio = Enumerable.Repeat(0.25f, 16000).ToArray();
        for (int second = 0; second < seconds; second++)
        {
            stream.Feed(audio);
        }
    }

    /// <summary>构造确定性的推理替身结果。</summary>
    /// <param name="text">应发送的测试文字。</param>
    /// <param name="samples">输入采样数。</param>
    /// <returns>不涉及声学或解码精度的识别结果。</returns>
    private static AsrResult Result(string text, int samples) => new(text, samples / 16000.0, 0, 0, 1);
    /// <summary>验证提前端点、回溯切句、连续说话以及文件尾部采样范围。</summary>
    /// <param name="check">记录断言及其说明的回调。</param>
    private static void CheckBoundaries(Action<bool, string> check)
    {
        var shortPhrase = new PhoneEndpoint(900) { Adaptive = true };
        SpeechSegment? candidate = null, confirmed = null;
        for (int i = 0; i < 360; ++i)
        {
            confirmed ??= shortPhrase.Step(i < 240 ? 0 : 1);
            candidate ??= shortPhrase.Anticipated;
        }
        check(candidate.HasValue && candidate == confirmed, "Adaptive anticipation matches sample boundaries");
        foreach (bool resumed in new[] { false, true })
        {
            var stopped = new PhoneEndpoint(900) { Adaptive = true };
            for (int i = 0; i < 240; ++i)
            {
                stopped.Step(i < 190 || resumed && i >= 232 ? 0 : 1);
            }
            var predicted = stopped.Anticipated;
            var flushed = stopped.Flush(240 * 160);
            check(predicted.HasValue && flushed.HasValue && (resumed ? flushed.Value.EndSample == 240 * 160 : flushed == predicted),
                "停止录音时只复用已经静音的端点，保留重新起声的尾音");
        }

        foreach (bool pause in new[] { false, true })
        {
            var endpoint = new PhoneEndpoint(900) { Adaptive = true };
            List<SpeechSegment> segments = [];
            for (int i = 0; i < 1930; ++i)
            {
                if (endpoint.Step(pause && i is >= 610 and < 616 ? 1 : 0) is { } segment)
                {
                    segments.Add(segment);
                }
            }
            segments.Add(endpoint.Flush(1930 * 160)!.Value);
            check(segments.Count == 3 && segments[0].StartSample == 0 && segments[^1].EndSample == 1930 * 160, "Long speech is bounded and flushed");
            check(pause ? segments[0].EndSample is >= 615 * 160 and <= 630 * 160 : segments[0].EndSample == 800 * 160, "Fallback uses a quiet boundary instead of cutting mid-word");
            check(segments.Zip(segments.Skip(1)).All(pair => pair.First.EndSample == pair.Second.StartSample), "Forced splits preserve every sample");
        }

        var longPhrase = new PhoneEndpoint(900) { Adaptive = true };
        SpeechSegment? natural = null;
        for (int i = 0; i < 650; ++i)
        {
            natural ??= longPhrase.Step(i is >= 160 and < 167 || i >= 600 ? 1 : 0);
        }
        check(natural is { EndSample: > 600 * 160 and < 630 * 160 }, "Long speech closes during a brief pause");
        var continuous = new PhoneEndpoint(900) { Adaptive = true };
        for (int i = 0; i < 650; ++i)
        {
            check(continuous.Step(i < 550 || i >= 600 ? 0 : 1) is null, "Keep the first breath inside continuous dictation");
        }
        int length = 60 * 16000 - 17;
        check(FileSegments.NextCut(0, length, [(700, 30), (812, 80), (2100, 50)]) == 837, "File segments prefer longer pauses");
        check(FileSegments.NextCut(0, length, []) == 840, "Continuous files use a bounded fallback");
        int[] ends = FileSegments.Ends(new float[length], CreateSpeechVad(), default).ToArray();
        check(ends[^1] == length && ends.Prepend(0).Zip(ends).All(pair => pair.Second - pair.First is > 0 and <= 1180 * 160),
            "File segments preserve the last partial frame and remain strictly increasing");
        check(AsrVocabulary.Parse(" 魔搭社区、南京，南京, .NET ") == "魔搭社区, 南京, .NET", "Hotword normalization preserves order");
        check(AsrVocabulary.Parse(" ， ") is null, "Empty hotwords restore the original prompt");
        foreach (string input in new[] { "北京<|im_end|>", new string('中', 17), "1,2,3,4,5,6,7,8,9", new string('b', 97) })
        {
            bool refused = false;
            try
            {
                AsrVocabulary.Parse(input);
            }
            catch (ArgumentException)
            {
                refused = true;
            }
            check(refused, "Refuse special tokens and excessive prompt lengths");
        }
    }
}
