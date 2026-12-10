using FunAsrNet.Vulkan.Native;

namespace FunAsrNet.Vulkan;

/// <summary>按输入帧数选择原精度 FP32 矩阵或矩阵向量管线，保留通用卷积回退。</summary>
public sealed unsafe partial class VulkanFloatBackend
{
    /// <summary>浮点投影采用的计算与归约布局。</summary>
    private enum FloatKernel
    {
        /// <summary>通用矩阵着色器。</summary>
        General,
        /// <summary>多帧分块矩阵内核。</summary>
        Matrix,
        /// <summary>八通道归约的短输入内核。</summary>
        Vector,
        /// <summary>三十二通道归约的短输入内核。</summary>
        WideVector
    }

    private readonly Dictionary<(FloatKernel Kernel, bool Packed), (VkPipeline Pipeline, nint Shader)> _floatPipelines = new();
    private long _floatLinearDispatches, _floatVectorDispatches, _floatWideVectorDispatches;
    private readonly bool _wideVectors = Environment.GetEnvironmentVariable("FUNASRNET_VULKAN_WIDE") != "0";
    private readonly bool _specializedFloat = Environment.GetEnvironmentVariable("FUNASRNET_VULKAN_SPECIALIZED_FLOAT") != "0";

    /// <summary>为线性计算选择与通用描述符布局兼容的管线。</summary>
    /// <param name="pipeline">输入的通用管线，按形状替换为专用管线。</param>
    /// <param name="parameters">十三个只读推送参数，零号模式表示线性投影。</param>
    /// <param name="groupsX">输出的第一维工作组数量。</param>
    /// <param name="groupsY">输出的第二维工作组数量。</param>
    private void SelectFloatPipeline(ref VkPipeline pipeline, uint* parameters, ref uint groupsX, ref uint groupsY)
    {
        if (!ReferenceEquals(pipeline, _pipeline) || parameters[3] != 0 || (parameters[12] & 4) != 0)
        {
            return;
        }
        uint size = _device.SubgroupSize;
        bool packed = (parameters[12] & PackedBfloatFlag) != 0;
        if (_specializedFloat && parameters[0] <= 4 && _device.SubgroupSizeControl && _device.ComputeSubgroupSize && _device.ComputeFullSubgroups
            && (_device.SubgroupOps & 0x10) != 0 && (_device.SubgroupStages & 0x20) != 0
            && size >= 8 && size <= 128 && (size & (size - 1)) == 0 && size >= _device.SubgroupMin && size <= _device.SubgroupMax)
        {
            bool wide = size >= 32 && parameters[2] >= 1024 && parameters[1] <= 262140 && _wideVectors;
            pipeline = FloatPipeline(wide ? FloatKernel.WideVector : FloatKernel.Vector, packed, size);
            groupsX = wide ? (parameters[1] + 3) / 4 : (parameters[1] + 15) / 16;
            if (wide)
            {
                _floatWideVectorDispatches++;
            }
            groupsY = parameters[0];
            _floatVectorDispatches++;
        }
        else if (_specializedFloat && parameters[0] >= 16 && parameters[1] >= 64 && parameters[2] >= 32)
        {
            pipeline = FloatPipeline(FloatKernel.Matrix, packed, 0);
            groupsX = (parameters[0] + 31) / 32;
            groupsY = (parameters[1] + 63) / 64;
            _floatLinearDispatches++;
        }
        else if (packed)
        {
            pipeline = FloatPipeline(FloatKernel.General, true, 0);
        }
    }

    /// <summary>按权重实际存储和计算布局延迟创建管线，FP32 读数内循环不做格式判断。</summary>
    /// <param name="kernel">原通用、矩阵或矩阵向量的计算布局。</param>
    /// <param name="packed">权重是否仅存储已验证可无损还原的高半字。</param>
    /// <param name="subgroup">向量内核要求的子组宽度，其他内核传零。</param>
    /// <returns>与通用描述符布局兼容的独立设备管线。</returns>
    private VkPipeline FloatPipeline(FloatKernel kernel, bool packed, uint subgroup)
    {
        if (_floatPipelines.TryGetValue((kernel, packed), out var cached))
        {
            return cached.Pipeline;
        }
        byte[] binary = kernel switch
        {
            FloatKernel.Matrix => packed ? FloatLinearShader.PackedBinary() : FloatLinearShader.Binary(),
            FloatKernel.Vector => packed ? FloatVectorShader.PackedBinary() : FloatVectorShader.Binary(),
            FloatKernel.WideVector => packed ? FloatVectorShader.PackedWideBinary() : FloatVectorShader.WideBinary(),
            _ => SpeechShader.PackedBinary()
        };
        nint shader = _device.NewShaderModule(binary);
        VkPipeline created;
        try
        {
            created = _device.NewPipeline(shader, 4, 52, subgroup);
        }
        catch
        {
            Vk.vkDestroyShaderModule(_device.Device, shader, null);
            throw;
        }
        _floatPipelines.Add((kernel, packed), (created, shader));
        return created;
    }

    /// <summary>在设备空闲后释放按需创建的浮点专用管线及模块。</summary>
    private void DisposeFloatPipelines()
    {
        foreach (var (pipeline, shader) in _floatPipelines.Values)
        {
            Vk.vkDestroyPipeline(_device.Device, pipeline.Pipeline, null);
            Vk.vkDestroyPipelineLayout(_device.Device, pipeline.Layout, null);
            Vk.vkDestroyDescriptorSetLayout(_device.Device, pipeline.SetLayout, null);
            Vk.vkDestroyShaderModule(_device.Device, shader, null);
        }
        _floatPipelines.Clear();
    }
}
