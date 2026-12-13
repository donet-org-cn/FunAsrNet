using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace FunAsrNet.Benchmarks;

/// <summary>在同一输入上比较 CPU 和 Rockchip 配置。预热、跟踪、计时分开记录。</summary>
internal static class RockchipAsr
{
    /// <summary>依次建立各配置，串行复用模型。CPU 与设备的权重布局不同，需单独运行。</summary>
    /// <param name="args">模型目录、采样文件、板型、重复次数和一个或多个调度参数组。</param>
    /// <param name="emit">逐条输出 JSON。</param>
    internal static void Run(string[] args, Action<object> emit)
    {
        if (args.Length < 6 || args[3] is not ("rk3568" or "rk3588" or "cpu")
            || !int.TryParse(args[4], out int repeats) || repeats is < 1 or > 100)
        {
            throw new ArgumentException("用法 rockchip-asr MODELS WAV cpu|rk3568|rk3588 REPEATS THREADS,CORES,SPLIT,BLOCKS [...]");
        }
        bool cpu = args[3] == "cpu";
        var (audio, rate) = AudioFile.ReadWave(args[2]);
        var samples = AudioFile.Resample(audio, rate, 16000);
        if (samples.Length < 96000)
        {
            throw new ArgumentException("输入需要至少 6 秒。");
        }
        var encoder = new Gguf(Path.Combine(args[1], "funasr-encoder-f16.gguf"), !cpu);
        var decoder = new Gguf(Path.Combine(args[1], "qwen3-0.6b-q8_0.gguf"));
        var reference = new Dictionary<int, string>();
        using var process = Process.GetCurrentProcess();
        foreach (var config in args.Skip(5))
        {
            var values = config.Split(',').Select(v => int.Parse(v, CultureInfo.InvariantCulture)).ToArray();
            if (values.Length != 4 || values[0] is < 1 or > 64 || cpu && values.Skip(1).Any(x => x != 0))
            {
                throw new ArgumentException("核对线程、NPU 核数、分片门槛和词表块数。CPU 后三项应为 0。");
            }
            using var device = cpu ? null : new Rk3568EncoderBackend(false, args[3] == "rk3588", values[1])
            {
                SplitMinChannels = values[2],
                VocabBlocks = values[3]
            };
            var engine = new FunAsr(encoder, decoder, values[0], true, device);
            GC.Collect(2, GCCollectionMode.Forced, true, true);
            for (int i = 0; i < repeats + 4; i++)
            {
                bool trace = i is >= 1 and <= 3;
                int seconds = i switch
                {
                    2 => 4,
                    3 => 2,
                    _ => 6
                };
                string phase = i == 0 ? "warmup" : trace ? "verify" : "measure";
                const string thermal = "/sys/class/thermal/thermal_zone0/temp";
                if (File.Exists(thermal) && int.Parse(File.ReadAllText(thermal), CultureInfo.InvariantCulture) >= 85000)
                {
                    throw new InvalidOperationException("温度达到 85°C，结束本轮。");
                }
                using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                int steps = 0;
                engine.Trace = trace ? (key, tensor) =>
                {
                    if (key == "logits")
                    {
                        steps++;
                        hash.AppendData(MemoryMarshal.AsBytes(tensor.AsSpan()));
                    }
                }
                : null;
                var before = process.TotalProcessorTime;
                long start = Stopwatch.GetTimestamp();
                var result = engine.Transcribe(samples.AsSpan(0, seconds * 16000), 64);
                double elapsed = Stopwatch.GetElapsedTime(start).TotalSeconds;
                double cpuSeconds = (process.TotalProcessorTime - before).TotalSeconds;
                string? digest = trace ? Convert.ToHexString(hash.GetHashAndReset()) : null;
                emit(new
                {
                    backend = device?.Name ?? "cpu",
                    config,
                    phase,
                    round = i,
                    seconds,
                    elapsed,
                    cpuSeconds,
                    result.EncoderSeconds,
                    result.DecoderSeconds,
                    result.NpuRuns,
                    result.DecoderNpuRuns,
                    result.Text,
                    steps,
                    digest
                });
                if (trace && (steps == 0 || !cpu && !reference.TryAdd(seconds, digest!) && reference[seconds] != digest))
                {
                    throw new InvalidDataException($"配置 {config} 的 {seconds} 秒词表校验失败。");
                }
                if (device is not null && (result.NpuRuns == 0 || device.VocabBlocks > 0 && result.DecoderNpuRuns == 0))
                {
                    throw new InvalidOperationException("设备未执行请求的投影。");
                }
                Thread.Sleep(120);
            }
        }
    }
}
