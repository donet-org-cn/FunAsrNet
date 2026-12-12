using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace FunAsrNet.Benchmarks;

/// <summary>在同一块 RK3568 上逐步校验原始贪心生成和候选核验，任何差异都导致非零退出。</summary>
internal static class DraftParity
{
    /// <summary>复用同一上下文，覆盖提示词缓存、错误分支的键值覆盖及多请求切换。</summary>
    /// <param name="models">包含原始编码器和解码器的目录。</param>
    /// <param name="folder">待检查的单声道录音目录。</param>
    /// <param name="caps">是否对每条录音额外校验短输出上限。</param>
    /// <param name="emit">接收逐请求校验记录。</param>
    internal static void Run(string models, string folder, bool caps, Action<object> emit)
    {
        using var npu = new Rk3568EncoderBackend(compensated: false);
        var engine = new FunAsr(new Gguf(Path.Combine(models, "funasr-encoder-f16.gguf")),
            new Gguf(Path.Combine(models, "qwen3-0.6b-q8_0.gguf")), 4, true, npu);
        if (!npu.DraftEnabled || !engine.CachePrompt)
        {
            throw new InvalidOperationException("需要配置 FUNASRNET_RKNN_DRAFT 并启用固定提示词缓存。");
        }
        engine.Transcribe(new float[32000], 2);
        int verified = 0;
        foreach (string file in Directory.EnumerateFiles(folder, "*.wav").Order(StringComparer.Ordinal))
        {
            var (pcm, rate) = AudioFile.ReadWave(file);
            var samples = AudioFile.Resample(pcm, rate, 16000);
            foreach (int cap in caps ? new[] { 128, 2, 5, 1, 0 } : new[] { 128 })
            {
                verified += Compare(engine, npu, samples, Path.GetFileName(file), cap, emit);
            }
        }
        if (verified == 0)
        {
            throw new InvalidOperationException("没有实际核验过候选。请检查设备、权重、输入和运行时配置。");
        }
    }

    /// <summary>比较每一个有效观察点的名称和原始浮点字节散列，包括停止位置的词表输出。</summary>
    /// <param name="engine">已预热的同一个识别上下文。</param>
    /// <param name="npu">加载了汉字候选层的设备。</param>
    /// <param name="samples">重采样后的完整录音。</param>
    /// <param name="name">用于报告的文件名。</param>
    /// <param name="cap">双方使用的相同词元上限。</param>
    /// <param name="emit">逐请求结果。</param>
    private static int Compare(FunAsr engine, Rk3568EncoderBackend npu, float[] samples, string name, int cap, Action<object> emit)
    {
        var reference = new List<(string Name, string Hash)>();
        var batches = new List<string>();
        int step = 0;
        engine.Trace = (point, values) =>
        {
            string hash = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(values.AsSpan())));
            if (!engine.UseDraft)
            {
                reference.Add((point, hash));
                return;
            }
            if (step >= reference.Count || reference[step] != (point, hash))
            {
                throw new InvalidDataException($"{name} maxTokens={cap} 第 {step} 个观察点 {point} 不一致。");
            }
            step++;
        };
        engine.LinearMeasured = (operation, _) =>
        {
            if (operation.StartsWith("Draft ", StringComparison.Ordinal))
            {
                batches.Add(operation);
            }
        };
        engine.UseDraft = false;
        long before = npu.DeviceRuns;
        var a = engine.Transcribe(samples, cap);
        long baselineRuns = npu.DeviceRuns - before;
        engine.UseDraft = true;
        before = npu.DeviceRuns;
        var b = engine.Transcribe(samples, cap);
        long draftRuns = npu.DeviceRuns - before;
        if (a.Text != b.Text || a.GeneratedTokens != b.GeneratedTokens || reference.Count != step
            || batches.Count > 0 && draftRuns <= baselineRuns)
        {
            throw new InvalidDataException($"{name} maxTokens={cap} 的文本、词元数、观察点数量或设备计数异常。");
        }
        int logits = reference.Count(point => point.Name == "logits");
        emit(new
        {
            name,
            cap,
            b.Text,
            b.GeneratedTokens,
            step,
            logits,
            baselineRuns,
            draftRuns,
            batches
        });
        return batches.Count;
    }
}
