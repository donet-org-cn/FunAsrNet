using System.Net;
using System.Net.Http.Json;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;

namespace FunAsrNet.DemoChecks;

/// <summary>
/// 检查已安装多发音人服务的参数边界、并发选择和电话输出。
/// </summary>
internal static class MultivoiceDemoChecks
{
    /// <summary>
    /// 使用现有 HTTP 或证书固定的 HTTPS 客户端执行多发音人验收。
    /// </summary>
    /// <param name="http">连接目标服务的客户端。</param>
    /// <param name="cancellationToken">控制整批检查的取消标记。</param>
    internal static async Task RunAsync(HttpClient http, CancellationToken cancellationToken)
    {
        using var document = JsonDocument.Parse(await http.GetStringAsync("/tts/voices", cancellationToken));
        bool accelerated = document.RootElement.GetProperty("meloNpu").GetBoolean();
        using var wrongVoice = await http.PostAsJsonAsync("/tts", new
        {
            text = "你好",
            useNpu = true
        }, cancellationToken);
        Check(wrongVoice.StatusCode == HttpStatusCode.BadRequest, "其他音色不能静默接受 MeloTTS 加速");
        var voices = document.RootElement.GetProperty("voices").EnumerateArray().ToArray();
        var melo = voices.SingleOrDefault(voice => voice.GetProperty("id").GetString() == "melo-zh");
        if (melo.ValueKind != JsonValueKind.Undefined)
        {
            Check(melo.GetProperty("sampleRate").GetInt32() == 44100 && melo.GetProperty("speakers").GetArrayLength() == 1,
                "MeloTTS 发音人和原生采样率");
            using var response = await http.PostAsJsonAsync("/tts", new
            {
                text = "你好，欢迎致电。",
                voiceId = "melo-zh",
                sampleRate = 44100
            }, cancellationToken);
            response.EnsureSuccessStatusCode();
            using var stream = new MemoryStream(await response.Content.ReadAsByteArrayAsync(cancellationToken));
            var speech = AudioFile.ReadWave(stream);
            Check(response.Headers.GetValues("X-TTS-Backend").Single() == "cpu", "不指定后端时保留原精度");
            Check(speech.Rate == 44100 && speech.Samples.Length >= 22050 && speech.Samples.Any(x => Math.Abs(x) > 0.01f), "MeloTTS 非静音 WAV");
            using var fast = await http.PostAsJsonAsync("/tts", new
            {
                text = "你好，欢迎致电。",
                voiceId = "melo-zh",
                sampleRate = 44100,
                useNpu = true
            }, cancellationToken);
            if (accelerated)
            {
                fast.EnsureSuccessStatusCode();
                Check(fast.Headers.GetValues("X-TTS-Backend").Single() == "rk3568-fp16", "响应应标明混合精度后端");
                using var audio = new MemoryStream(await fast.Content.ReadAsByteArrayAsync(cancellationToken));
                var wave = AudioFile.ReadWave(audio);
                Check(wave.Rate == speech.Rate && wave.Samples.Length == speech.Samples.Length, "合成加速保持采样率和发音时长");
                double signal = speech.Samples.Sum(x => (double)x * x);
                double error = speech.Samples.Zip(wave.Samples).Sum(pair => Math.Pow(pair.First - pair.Second, 2));
                Check(error < signal * 0.001, "相同随机种子的合成加速信噪比应高于 30 dB");
            }
            else
            {
                Check(fast.StatusCode == HttpStatusCode.BadRequest, "未开启设备加速时应拒绝显式请求");
            }
            using var invalid = await http.PostAsJsonAsync("/tts", new
            {
                text = "你好",
                voiceId = "melo-zh",
                speakerId = 1
            }, cancellationToken);
            Check(invalid.StatusCode == HttpStatusCode.BadRequest, "MeloTTS 外部发音人编号只接受 0");
        }
        var aishell = voices.SingleOrDefault(voice => voice.GetProperty("id").GetString() == "aishell3");
        if (aishell.ValueKind == JsonValueKind.Undefined)
        {
            Console.WriteLine("SKIP 未安装可选 AISHELL3 模型");
            return;
        }

        Check(aishell.GetProperty("speakerIds").EnumerateArray().Select(id => id.GetInt32()).SequenceEqual(Enumerable.Range(0, 174)), "174 个真实发音人编号");
        Check(aishell.GetProperty("speakers").GetArrayLength() == 174 && aishell.GetProperty("sampleRate").GetInt32() == 8000, "发音人详情与原生 8kHz");
        foreach (int speaker in new[] { -1, 174 })
        {
            using var response = await http.PostAsJsonAsync("/tts", new
            {
                text = "您好",
                voiceId = "aishell3",
                speakerId = speaker
            }, cancellationToken);
            Check(response.StatusCode == HttpStatusCode.BadRequest, $"拒绝 AISHELL3 越界编号 {speaker}");
        }

        var outputs = await Task.WhenAll(new[] { 50, 75, 150 }.Select(speaker => GenerateAsync(http, speaker, cancellationToken)));
        Check(!outputs[0].SequenceEqual(outputs[1]) && !outputs[1].SequenceEqual(outputs[2]), "并发请求使用不同发音人");
        byte[] repeated = await GenerateAsync(http, 50, cancellationToken);
        Check(outputs[0].SequenceEqual(repeated), "跨发音人请求保持确定性");
        var presets = new HashSet<string> { WaveformHash(outputs[1]) };
        foreach (int speaker in new[] { 25, 31, 173 })
        {
            byte[] wav = await GenerateAsync(http, speaker, cancellationToken);
            presets.Add(WaveformHash(wav));
        }
        Check(presets.Count == 4, "网页四个普通话快捷音色分别生成不同的波形");
        foreach (string format in new[] { "pcma", "pcmu", "pcm16" })
        {
            using var response = await http.PostAsJsonAsync("/tts/stream", new
            {
                text = "您好，欢迎致电。",
                voiceId = "aishell3",
                speakerId = 50,
                sampleRate = 8000,
                format
            }, cancellationToken);
            response.EnsureSuccessStatusCode();
            byte[] audio = await response.Content.ReadAsByteArrayAsync(cancellationToken);
            Check(audio.Length > 1600 && response.Headers.GetValues("X-Audio-Sample-Rate").Single() == "8000", $"多发音人流式 {format}");
        }
    }

    /// <summary>排除 WAV 头和元数据，只对解码后的音频样本计算散列。</summary>
    /// <param name="wav">接口返回的完整文件。</param>
    private static string WaveformHash(byte[] wav)
    {
        using var stream = new MemoryStream(wav);
        var samples = AudioFile.ReadWave(stream).Samples;
        return Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(samples.AsSpan())));
    }

    /// <summary>
    /// 生成同一句话并检查响应中的 WAV 采样率和非静音波形。
    /// </summary>
    /// <param name="http">连接目标服务的客户端。</param>
    /// <param name="speaker">本次请求使用的发音人编号。</param>
    /// <param name="cancellationToken">控制请求等待的取消标记。</param>
    /// <returns>供确定性与音色差异检查的完整 WAV 数据。</returns>
    private static async Task<byte[]> GenerateAsync(HttpClient http, int speaker, CancellationToken cancellationToken)
    {
        using var response = await http.PostAsJsonAsync("/tts", new
        {
            text = "您好，欢迎致电，请问有什么可以帮您？",
            voiceId = "aishell3",
            speakerId = speaker,
            sampleRate = 8000,
            format = "wav"
        }, cancellationToken);
        response.EnsureSuccessStatusCode();
        byte[] audio = await response.Content.ReadAsByteArrayAsync(cancellationToken);
        using var stream = new MemoryStream(audio);
        var speech = AudioFile.ReadWave(stream);
        Check(speech.Rate == 8000 && speech.Samples.Length > 8000 && speech.Samples.Any(x => Math.Abs(x) > 0.001f)
            && response.Headers.GetValues("X-TTS-Backend").Single() == "cpu", $"发音人 {speaker} 原采样率非静音 WAV 输出");
        Console.WriteLine($"TTS aishell3/{speaker}: inference={response.Headers.GetValues("X-Inference-Seconds").Single()}s audio={response.Headers.GetValues("X-Audio-Seconds").Single()}s");
        return audio;
    }

    /// <summary>
    /// 输出成功检查，或在条件失败时终止验收。
    /// </summary>
    /// <param name="condition">必须满足的检查条件。</param>
    /// <param name="name">检查项目名称。</param>
    private static void Check(bool condition, string name)
    {
        if (!condition)
        {
            throw new InvalidDataException(name);
        }

        Console.WriteLine($"PASS {name}");
    }
}
