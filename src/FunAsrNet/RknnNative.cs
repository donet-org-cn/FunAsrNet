using System.Runtime.InteropServices;

namespace FunAsrNet;

/// <summary>Rockchip RKNN 2.3.2 的 ARM64 矩阵和设备内存接口。</summary>
internal static unsafe class RknnNative
{
    /// <summary>RKNN 动态行数矩阵的逻辑尺寸。</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct MatrixShape
    {
        public int M, K, N;
    }

    /// <summary>创建同一权重、多个输入行数的设备上下文。</summary>
    /// <param name="context">返回的上下文。</param>
    /// <param name="info">类型和原生布局配置。</param>
    /// <param name="count">支持的形状数。</param>
    /// <param name="shapes">支持的形状数组。</param>
    /// <param name="attributes">返回的每种形状的三个缓冲属性。</param>
    [DllImport("librknnrt.so", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int rknn_matmul_create_dynamic_shape(out ulong context, ref MatrixInfo info, int count, MatrixShape* shapes, MatrixAttributes* attributes);

    /// <summary>切换到上下文创建时指定的行数。</summary>
    /// <param name="context">已创建的设备上下文。</param>
    /// <param name="shape">本次使用的逻辑尺寸。</param>
    [DllImport("librknnrt.so", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int rknn_matmul_set_dynamic_shape(ulong context, ref MatrixShape shape);

    /// <summary>把独立矩阵上下文绑定到一颗计算核心。</summary>
    /// <param name="context">已创建的矩阵上下文。</param>
    /// <param name="mask">单核掩码，依次为一、二或四。</param>
    [DllImport("librknnrt.so", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int rknn_matmul_set_core_mask(ulong context, int mask);

    /// <summary>与 RKNN 2.3.2 ARM64 矩阵配置 ABI 对应的值类型。</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct MatrixInfo
    {
        public int M, K, N, Type;
        public short BLayout, BQuantType, ACLayout, ACQuantType;
        public int Domain;
        public short GroupSize;
        public fixed byte Reserved[34];
    }

    /// <summary>矩阵输入或输出的尺寸、类型与布局信息。</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct MatrixAttribute
    {
        public fixed byte Name[256];
        public uint DimensionCount;
        public fixed uint Dimensions[16];
        public uint Size;
        public int Type;
    }

    /// <summary>三份矩阵属性，由运行库填充。</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct MatrixAttributes
    {
        public MatrixAttribute A, B, C;
    }

    /// <summary>RKNN 分配的内存描述符，所有权由运行库管理。</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct TensorMemory
    {
        public nint Address;
        public ulong PhysicalAddress;
        public int FileDescriptor, Offset;
        public uint Size, Flags;
        public nint PrivateData;
    }

    /// <summary>创建一个 F16 输入、F32 输出的矩阵上下文。</summary>
    /// <param name="context">返回的 ARM64 上下文句柄，成功后须销毁。</param>
    /// <param name="info">待计算的尺寸和布局。</param>
    /// <param name="attributes">返回的三个矩阵属性。</param>
    /// <returns>零表示成功，其他值为 RKNN 错误码。</returns>
    [DllImport("librknnrt.so", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int rknn_matmul_create(out ulong context, ref MatrixInfo info, out MatrixAttributes attributes);

    /// <summary>分配与当前上下文关联的设备内存。</summary>
    /// <param name="context">已创建的上下文。</param>
    /// <param name="size">请求分配的字节数。</param>
    /// <returns>内存描述符指针，失败时为零。</returns>
    [DllImport("librknnrt.so", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nint rknn_create_mem(ulong context, uint size);

    /// <summary>为只写一次的权重申请非缓存映射，避免每次绑定都刷新缓存。</summary>
    /// <param name="context">当前矩阵乘上下文。</param>
    /// <param name="size">申请的字节数。</param>
    /// <param name="flags">RKNN 内存分配标志。</param>
    [DllImport("librknnrt.so", CallingConvention = CallingConvention.Cdecl)]
    internal static extern nint rknn_create_mem2(ulong context, ulong size, ulong flags);

    /// <summary>把设备内存绑定到一个矩阵输入或输出。</summary>
    /// <param name="context">已创建的矩阵上下文。</param>
    /// <param name="memory">仍由运行库管理的内存描述符。</param>
    /// <param name="attribute">所绑定输入或输出的属性。</param>
    /// <returns>零表示成功，其他值为 RKNN 错误码。</returns>
    [DllImport("librknnrt.so", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int rknn_matmul_set_io_mem(ulong context, nint memory, ref MatrixAttribute attribute);

    /// <summary>同步 CPU 与设备缓存，确保复制内容可见。</summary>
    /// <param name="context">与内存关联的矩阵上下文。</param>
    /// <param name="memory">要同步的内存描述符。</param>
    /// <param name="mode">一表示同步至设备，二表示同步回 CPU。</param>
    /// <returns>零表示成功，其他值为 RKNN 错误码。</returns>
    [DllImport("librknnrt.so", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int rknn_mem_sync(ulong context, nint memory, int mode);

    /// <summary>阻塞运行矩阵乘法，默认使用厂商自动核心选择。</summary>
    /// <param name="context">已绑定三个矩阵的上下文。</param>
    /// <returns>零表示成功，其他值为 RKNN 错误码。</returns>
    [DllImport("librknnrt.so", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int rknn_matmul_run(ulong context);

    /// <summary>释放运行库分配的设备内存。</summary>
    /// <param name="context">内存所属的上下文。</param>
    /// <param name="memory">待释放的内存描述符，释放后不再访问。</param>
    /// <returns>零表示成功，其他值为 RKNN 错误码。</returns>
    [DllImport("librknnrt.so", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int rknn_destroy_mem(ulong context, nint memory);

    /// <summary>销毁矩阵上下文，调用前先释放其内存。</summary>
    /// <param name="context">待销毁的上下文句柄。</param>
    /// <returns>零表示成功，其他值为 RKNN 错误码。</returns>
    [DllImport("librknnrt.so", CallingConvention = CallingConvention.Cdecl)]
    internal static extern int rknn_matmul_destroy(ulong context);

    /// <summary>检查运行库返回值，失败时停止探针。</summary>
    /// <param name="code">RKNN 返回的错误码。</param>
    /// <param name="operation">便于诊断的操作名称。</param>
    internal static void Success(int code, string operation)
    {
        if (code != 0)
        {
            throw new InvalidOperationException($"{operation}: RKNN error {code}");
        }
    }
}
