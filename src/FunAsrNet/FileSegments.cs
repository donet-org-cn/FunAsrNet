namespace FunAsrNet;

/// <summary>长录音优先在较长的停顿内切分，避免小片段频繁丢失语言上下文。</summary>
internal static class FileSegments
{
    /// <summary>以连续的 16 kHz 采样位置返回每段的右边界。最后一段覆盖文件尾部。</summary>
    /// <param name="pcm">完整的单声道音频。</param>
    /// <param name="model">共享的 FSMN 检测权重。</param>
    /// <param name="token">请求取消令牌。</param>
    /// <returns>递增的结束采样位置。</returns>
    internal static IEnumerable<int> Ends(float[] pcm, Gguf model, CancellationToken token)
    {
        var vad = new FsmnVad(model);
        // 文件已限定为 60 秒，使用同一套投票逻辑收集所有停顿，不提前重置检测器。
        var detector = new PhoneEndpoint(int.MaxValue, int.MaxValue);
        var pauses = new List<(int Frame, int Duration)>();
        int frame = 0, start = 0;
        for (int i = 0; i < pcm.Length; i += 16000)
        {
            token.ThrowIfCancellationRequested();
            int count = Math.Min(16000, pcm.Length - i);
            foreach (float score in vad.Feed(pcm.AsSpan(i, count), i + count == pcm.Length))
            {
                int quiet = detector.SilentFrames;
                detector.Step(score);
                if (quiet >= 13 && detector.SilentFrames == 0)
                {
                    pauses.Add((frame - quiet, quiet));
                }
                ++frame;
            }
            // 只前视当前窗口及最后一次停顿，避免第一段输出等待整份文件的语音检测。
            if (pcm.Length - start * 160 > Limit * 160 && frame - start >= Limit + 85)
            {
                start = NextCut(start, pcm.Length, pauses);
                yield return start * 160;
            }
        }
        while (pcm.Length - start * 160 > Limit * 160)
        {
            start = NextCut(start, pcm.Length, pauses);
            yield return start * 160;
        }
        yield return pcm.Length;
    }

    private const int Limit = 1180;

    /// <summary>优先使用长停顿，在停顿中留下句尾余量。无停顿时按目标长度分段。</summary>
    /// <param name="start">当前段的左端点，以 10 ms 为单位。</param>
    /// <param name="samples">文件总采样数。</param>
    /// <param name="pauses">以 10 ms 为单位的停顿起点及持续帧数。</param>
    /// <returns>下一段开始的帧号。</returns>
    internal static int NextCut(int start, int samples, List<(int Frame, int Duration)> pauses)
    {
        const int target = 840;
        int best = int.MinValue, cut = start + target;
        foreach (var (frame, duration) in pauses)
        {
            int length = frame - start;
            if (length is < 500 or > Limit - 25 || samples - frame * 160 <= 400 * 160)
            {
                continue;
            }
            int score = 12 * Math.Min(duration, 85) - Math.Abs(length - target);
            if (score >= best)
            {
                best = score;
                cut = frame + Math.Clamp(duration / 2 - 7, 0, 25);
            }
        }
        return cut;
    }
}
