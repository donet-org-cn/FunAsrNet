using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

/// <summary>通过 Linux DRM 的只读查询检查 RK3568 和 RK3588 驱动，无需加载 RKNN 用户态库。</summary>
internal static class RknpuInfo
{
    // 4.19 厂商内核 rknpu_ioctl.h 中的 DRM_IOCTL_RKNPU_ACTION。
    // _IOWR('d', DRM_COMMAND_BASE + 0, struct rknpu_action)，两个 32 位无符号字段。
    private const uint ActionRequest = 0xc0086440;

    /// <summary>厂商驱动的操作编号与查询结果。</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct DriverQuery
    {
        internal uint Flags;
        internal uint Value;
    }

    /// <summary>通过已打开的渲染节点查询驱动信息。</summary>
    /// <param name="file">经设备树与驱动名核验的节点。</param>
    /// <param name="request">DRM 操作编号。</param>
    /// <param name="query">查询类型和返回值。</param>
    [DllImport("libc", EntryPoint = "ioctl", SetLastError = true)]
    private static extern int Ioctl(SafeFileHandle file, nuint request, ref DriverQuery query);

    /// <summary>仅查询驱动版本和当前时钟，不提交计算或修改设备状态。</summary>
    internal static object Read()
    {
        if (!OperatingSystem.IsLinux() || RuntimeInformation.ProcessArchitecture != Architecture.Arm64
            || !Directory.Exists("/sys/class/drm"))
        {
            throw new PlatformNotSupportedException("npu-info requires Linux ARM64 with an RK3568 or RK3588 DRM render node.");
        }
        foreach (string path in Directory.EnumerateDirectories("/sys/class/drm", "renderD*"))
        {
            string node = Path.Combine("/dev/dri", Path.GetFileName(path));
            string uevent = Path.Combine(path, "device/uevent");
            if (!File.Exists(node) || !File.Exists(uevent))
            {
                continue;
            }
            var properties = File.ReadAllLines(uevent);
            if (!properties.Contains("DRIVER=RKNPU") || !properties.Any(line =>
                    line.StartsWith("OF_COMPATIBLE_", StringComparison.Ordinal) &&
                    (line.EndsWith("=rockchip,rk3568-rknpu", StringComparison.Ordinal) || line.EndsWith("=rockchip,rk3588-rknpu", StringComparison.Ordinal))))
            {
                continue;
            }
            using var file = File.OpenHandle(node, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            var version = new DriverQuery { Flags = 1 };
            if (Ioctl(file, ActionRequest, ref version) != 0)
            {
                throw new IOException($"RKNPU_GET_DRV_VERSION failed, errno={Marshal.GetLastPInvokeError()}");
            }
            uint code = version.Value;
            var clock = new DriverQuery { Flags = 2 };
            return new
            {
                node,
                driver = "RKNPU",
                driverVersion = $"{code / 10000}.{code / 100 % 100}.{code % 100}",
                frequencyHz = Ioctl(file, ActionRequest, ref clock) == 0 ? clock.Value : (uint?)null
            };
        }
        throw new PlatformNotSupportedException("No verified RK3568 or RK3588 RKNPU render node found.");
    }
}
