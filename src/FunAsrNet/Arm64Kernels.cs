using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.Arm;

namespace FunAsrNet;

/// <summary>显式选择的 Linux ARM64 加速库。未启用时不加载任何本地组件。</summary>
internal static unsafe class Arm64Kernels
{
    private const string Library = "libfunasrnet_arm64.so";
    internal static readonly bool Enabled = OperatingSystem.IsLinux() && AdvSimd.Arm64.IsSupported && Dp.IsSupported
        && Environment.GetEnvironmentVariable("FUNASRNET_ARM64_KERNELS") == "1";

    /// <summary>按原有 32 元素分组顺序计算一帧的四通道点积。</summary>
    /// <param name="w">交错权重。</param>
    /// <param name="sw">权重分组比例。</param>
    /// <param name="x">量化激活。</param>
    /// <param name="sx">激活分组比例。</param>
    /// <param name="y">有效输出首地址。</param>
    /// <param name="groups">每行分组数。</param>
    /// <param name="quartets">输出通道组数。</param>
    [DllImport(Library, EntryPoint = "fun_q8_one")]
    internal static extern void Single(sbyte* w, float* sw, sbyte* x, float* sx, float* y, int groups, int quartets);

    /// <summary>共享同一块权重计算二至四帧预填充，最后一块只写入有效帧。</summary>
    /// <param name="w">交错权重。</param>
    /// <param name="sw">权重分组比例。</param>
    /// <param name="x">按分组和帧交错的激活。</param>
    /// <param name="sx">激活分组比例。</param>
    /// <param name="y">有效输出首地址。</param>
    /// <param name="groups">每行分组数。</param>
    /// <param name="shape">低十六位为输出通道组数，高十六位为有效帧数。</param>
    /// <param name="stride">相邻帧输出的字节跨度。</param>
    [DllImport(Library, EntryPoint = "fun_q8_four")]
    internal static extern void Four(sbyte* w, float* sw, sbyte* x, float* sx, float* y, int groups, int shape, int stride);

    /// <summary>只有明确启用且本地库支持八帧入口时才选择它，兼容旧版共享库。</summary>
    internal static readonly bool UseEight = Enabled && Environment.GetEnvironmentVariable("FUNASRNET_Q8_EIGHT") == "1"
        && SupportsEight();

    /// <summary>核实可选的八帧内核是否来自实际部署的动态库。</summary>
    /// <returns>动态库包含匹配的入口时返回真。</returns>
    private static bool SupportsEight()
    {
        if (!NativeLibrary.TryLoad(Library, typeof(Arm64Kernels).Assembly, null, out nint library))
        {
            return false;
        }
        try
        {
            return NativeLibrary.TryGetExport(library, "fun_q8_eight", out _);
        }
        finally
        {
            NativeLibrary.Free(library);
        }
    }

    /// <summary>共享同一块权重计算六至八帧预填充，最后一块只写入有效帧。</summary>
    /// <param name="w">交错权重。</param>
    /// <param name="sw">权重分组比例。</param>
    /// <param name="x">按分组和帧交错的激活。</param>
    /// <param name="sx">激活分组比例。</param>
    /// <param name="y">有效输出首地址。</param>
    /// <param name="groups">每行分组数。</param>
    /// <param name="shape">低十六位为输出通道组数，高十六位为有效帧数。</param>
    /// <param name="stride">相邻帧输出的字节跨度。</param>
    [DllImport(Library, EntryPoint = "fun_q8_eight")]
    internal static extern void Eight(sbyte* w, float* sw, sbyte* x, float* sx, float* y, int groups, int shape, int stride);

    /// <summary>把整块激活舍入为半精度，同时计算绝对值最大位型。</summary>
    /// <param name="source">输入首地址。</param>
    /// <param name="target">输出首地址。</param>
    /// <param name="count">正数且为 16 的倍数。</param>
    [DllImport(Library, EntryPoint = "fun_half")]
    internal static extern uint HalfBlock(float* source, Half* target, int count);

    /// <summary>计算偏置、ReLU 及半精度转换，同时检查输出范围。</summary>
    /// <param name="source">设备输出首地址。</param>
    /// <param name="target">下一投影输入首地址。</param>
    /// <param name="bias">逐通道偏置。</param>
    /// <param name="rows">正数，表示有效帧数。</param>
    /// <param name="width">正数且为 16 的倍数。</param>
    [DllImport(Library, EntryPoint = "fun_relu_half")]
    internal static extern uint ReluBlock(float* source, Half* target, float* bias, int rows, int width);
}
