using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace FunAsrNet.Server;

/// <summary>按需采集 Linux 整机资源。所有浏览器共用一次采样，慢连接只接收最新快照。</summary>
internal sealed class DeviceTelemetry : BackgroundService
{
    private const string NpuLoad = "/run/funasrnet-npu-load";
    private int _subscribers;
    private volatile object? _latest;

    /// <summary>每秒推送一条不含语音或识别文本的设备快照。</summary>
    /// <param name="context">当前事件流请求。</param>
    /// <param name="runtime">读取工作池忙闲状态的服务实例。</param>
    /// <returns>浏览器断开连接时完成。</returns>
    internal async Task StreamAsync(HttpContext context, SpeechRuntime runtime)
    {
        var response = context.Response;
        response.ContentType = "text/event-stream";
        response.Headers.CacheControl = "no-store";
        response.Headers["X-Accel-Buffering"] = "no";
        var token = context.RequestAborted;
        Interlocked.Increment(ref _subscribers);
        try
        {
            await response.WriteAsync("retry: 2000\n\n", token);
            await response.Body.FlushAsync(token);
            using var timer = new PeriodicTimer(TimeSpan.FromSeconds(1));
            do
            {
                object? snapshot = _latest;
                if (snapshot is null)
                {
                    continue;
                }

                var message = JsonSerializer.Serialize(new
                {
                    device = snapshot,
                    asrBusy = runtime.Asr.ActiveCount > 0,
                    ttsBusy = runtime.Tts.ActiveCount > 0,
                    queued = runtime.Asr.QueuedCount + runtime.Tts.QueuedCount,
                    sessions = runtime.Options.MaxSessions - runtime.Sessions.CurrentCount,
                    npuRuns = runtime.Npu?.DeviceRuns,
                    decoderNpuRuns = runtime.Npu?.DecoderRuns,
                    meloNpuRuns = runtime.Npu?.MeloRuns
                });
                await response.WriteAsync($"data: {message}\n\n", token);
                await response.Body.FlushAsync(token);
            }
            while (await timer.WaitForNextTickAsync(token));
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
            // 关闭页面时正常结束推送。
        }
        finally
        {
            Interlocked.Decrement(ref _subscribers);
        }
    }

    /// <summary>以 200 毫秒间隔采集驱动负载，报告最近一秒平均值与峰值。</summary>
    /// <param name="stoppingToken">应用停止令牌。</param>
    /// <returns>服务停止时结束的后台任务。</returns>
    protected override async Task ExecuteAsync(CancellationToken stoppingToken)
    {
        using var timer = new PeriodicTimer(TimeSpan.FromMilliseconds(200));
        using var process = Process.GetCurrentProcess();
        (long Total, long Idle, int Cores)? previous = null;
        TimeSpan previousCpu = default;
        long lastProcessSample = 0;
        int ticks = 0, count = 0, peak = 0;
        int[] sums = [];
        while (await timer.WaitForNextTickAsync(stoppingToken))
        {
            if (Volatile.Read(ref _subscribers) == 0)
            {
                _latest = null;
                previous = null;
                lastProcessSample = 0;
                ticks = count = peak = 0;
                sums = [];
                continue;
            }

            if (OperatingSystem.IsLinux() && ParseNpu(Read(NpuLoad)) is { } load)
            {
                if (sums.Length != load.Length)
                {
                    sums = new int[load.Length];
                    count = peak = 0;
                }
                for (int i = 0; i < sums.Length; i++)
                {
                    sums[i] += load[i];
                    peak = Math.Max(peak, load[i]);
                }
                ++count;
            }
            if (++ticks < 5 && _latest is not null)
            {
                continue;
            }

            var current = ReadCpu();
            double? busy = null;
            if (previous is { } last && current is { } now && now.Total > last.Total && now.Idle >= last.Idle)
            {
                busy = Math.Round(Math.Clamp(100.0 - 100.0 * (now.Idle - last.Idle) / (now.Total - last.Total), 0, 100), 1);
            }
            // 与整板 /proc/stat 的分母一致，进程 CPU 时间按整机在线核数折算。
            long stamp = Stopwatch.GetTimestamp();
            var processCpu = process.TotalProcessorTime;
            double? serviceCpu = null;
            if (lastProcessSample != 0 && current is { Cores: > 0 } sample && processCpu >= previousCpu)
            {
                double elapsed = Stopwatch.GetElapsedTime(lastProcessSample, stamp).TotalSeconds;
                if (elapsed > 0)
                {
                    serviceCpu = Math.Round(Math.Clamp((processCpu - previousCpu).TotalSeconds * 100 / (elapsed * sample.Cores), 0, 100), 1);
                }
            }
            lastProcessSample = stamp;
            previousCpu = processCpu;
            previous = current;
            var memory = ReadMemory();
            _latest = new
            {
                timestamp = DateTimeOffset.UtcNow,
                cpu = busy,
                serviceCpu,
                cpuMHz = Frequency("/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq", 1000),
                npu = count > 0 ? Math.Round(sums.Average() / count, 1) : (double?)null,
                npuPerCore = count > 0 ? sums.Select(x => Math.Round((double)x / count, 1)).ToArray() : null,
                npuPeak = count > 0 ? peak : (int?)null,
                npuMHz = Frequency("/sys/class/devfreq/fde40000.npu/cur_freq", 1000000)
                    ?? Frequency("/sys/class/devfreq/fdab0000.npu/cur_freq", 1000000),
                usedKiB = memory?.Used,
                totalKiB = memory?.Total
            };
            ticks = count = peak = 0;
            Array.Clear(sums);
        }
    }

    /// <summary>读取可选的内核节点，未挂载或权限不足时报告无数据。</summary>
    /// <param name="path">固定的内核节点路径。</param>
    /// <param name="firstLine">是否只读取首行。</param>
    /// <returns>文本或空值。</returns>
    private static string? Read(string path, bool firstLine = true)
    {
        if (!OperatingSystem.IsLinux() || !File.Exists(path))
        {
            return null;
        }
        try
        {
            using var reader = File.OpenText(path);
            return firstLine ? reader.ReadLine() : reader.ReadToEnd();
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>读取整机累计计时，忽略已经计入用户时间的虚拟机字段。</summary>
    /// <returns>总计时和空闲计时，单位一致。</returns>
    private static (long Total, long Idle, int Cores)? ReadCpu()
    {
        string[]? lines = Read("/proc/stat", false)?.Split('\n');
        var fields = lines?[0].Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (fields is not { Length: >= 9 } || fields[0] != "cpu")
        {
            return null;
        }
        long total = 0, idle = 0;
        for (int i = 1; i <= 8; ++i)
        {
            if (!long.TryParse(fields[i], CultureInfo.InvariantCulture, out long value))
            {
                return null;
            }
            total += value;
            if (i is 4 or 5)
            {
                idle += value;
            }
        }
        int cores = 0;
        foreach (string line in lines!)
        {
            if (line.Length > 3 && line.StartsWith("cpu", StringComparison.Ordinal) && char.IsAsciiDigit(line[3]))
            {
                cores++;
            }
        }
        return (total, idle, cores);
    }

    /// <summary>以可用内存为基准，避免把可回收文件缓存当成使用量。</summary>
    /// <returns>已使用和总内存，单位 KiB。</returns>
    private static (long Used, long Total)? ReadMemory()
    {
        long total = 0;
        foreach (string line in Read("/proc/meminfo", false)?.Split('\n') ?? [])
        {
            string[] fields = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (fields.Length < 2 || !long.TryParse(fields[1], CultureInfo.InvariantCulture, out long value))
            {
                continue;
            }
            if (fields[0] == "MemTotal:")
            {
                total = value;
            }
            if (fields[0] == "MemAvailable:" && value >= 0 && total > 0 && value <= total)
            {
                return (total - value, total);
            }
        }
        return null;
    }

    /// <summary>解析 RK3568 单核和 RK3588 逐核负载，拒绝缺失、重复或乱序的核心。</summary>
    /// <param name="line">驱动提供的负载行。</param>
    internal static int[]? ParseNpu(string? line)
    {
        const string prefix = "NPU load:";
        if (line is null || !line.StartsWith(prefix, StringComparison.Ordinal))
        {
            return null;
        }
        string[] fields = line[prefix.Length..].Trim().TrimEnd(',').Split(',', StringSplitOptions.TrimEntries);
        if (fields.Length is not (1 or 3))
        {
            return null;
        }
        var result = new int[fields.Length];
        for (int i = 0; i < fields.Length; i++)
        {
            string field = fields[i];
            if (fields.Length > 1)
            {
                string header = $"Core{i}:";
                if (!field.StartsWith(header, StringComparison.Ordinal))
                {
                    return null;
                }
                field = field[header.Length..].Trim();
            }
            if (!field.EndsWith('%') || !int.TryParse(field.AsSpan(0, field.Length - 1), CultureInfo.InvariantCulture, out int load)
                || load is < 0 or > 100)
            {
                return null;
            }
            result[i] = load;
        }
        return result;
    }

    /// <summary>统一显示处理器的当前频率。</summary>
    /// <param name="path">频率节点。</param>
    /// <param name="divisor">原始读数换算到兆赫的除数。</param>
    /// <returns>当前频率，单位 MHz。</returns>
    private static long? Frequency(string path, int divisor) =>
        long.TryParse(Read(path), CultureInfo.InvariantCulture, out long value) && value > 0 ? value / divisor : null;
}
