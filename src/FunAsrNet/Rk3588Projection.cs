namespace FunAsrNet;

/// <summary>使用独立的 RK3588 矩阵上下文，沿输出通道拆分投影，保留完整的输入归约维度。</summary>
public sealed unsafe partial class Rk3568EncoderBackend
{
    private readonly Dictionary<(int K, int N), CoreGroup> _groups = [];
    /// <summary>只对每层输出通道数达到该值的矩阵启用多核分片。</summary>
    public int SplitMinChannels
    {
        get;
        init => field = value is >= 0 and <= 4096 ? value : throw new ArgumentOutOfRangeException(nameof(value));
    } = 1536;
    private readonly List<ProjectionWorker> _lanes = [];

    /// <summary>将列分成 16 通道对齐的连续片段，余数分配给前面的核心。</summary>
    /// <param name="columns">输出通道总数。</param>
    /// <param name="cores">参与计算的核心数。</param>
    /// <param name="index">片段序号，包含末尾哨兵。</param>
    internal static int ChannelStart(int columns, int cores, int index)
    {
        int blocks = columns / 16;
        return (blocks / cores * index + Math.Min(index, blocks % cores)) * 16;
    }

    /// <summary>同一矩阵形状的独立计算上下文和每核输出区间。</summary>
    private sealed class CoreGroup : IDisposable
    {
        internal readonly Projection[] Plans;
        internal readonly nint[] Matrices;
        internal readonly int[] Offsets;

        /// <summary>按输出片段独立绑定单核掩码，避免多核掩码退回单核。</summary>
        /// <param name="k">补齐后的输入宽度。</param>
        /// <param name="n">总输出宽度。</param>
        /// <param name="cores">选用的核心数。</param>
        /// <param name="compensated">是否保留激活残差分量。</param>
        internal CoreGroup(int k, int n, int cores, bool compensated)
        {
            Plans = new Projection[cores];
            Matrices = new nint[cores];
            Offsets = new int[cores + 1];
            try
            {
                for (int i = 0; i < cores; i++)
                {
                    Offsets[i + 1] = ChannelStart(n, cores, i + 1);
                    Plans[i] = new Projection(k, Offsets[i + 1] - Offsets[i], compensated, coreMask: 1 << i);
                }
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        /// <summary>销毁成功创建的所有上下文。</summary>
        public void Dispose()
        {
            foreach (var plan in Plans)
            {
                plan?.Dispose();
            }
        }
    }

    /// <summary>按有效权重选择设备上下文，并为每个核心准备对应的权重区间。</summary>
    /// <param name="weight">当前层的原始权重。</param>
    private CoreGroup? Prepare3588(Weight weight)
    {
        int k = (weight.Columns + 31) & ~31, n = weight.Rows;
        if (!_groups.TryGetValue((k, n), out var group))
        {
            group = new CoreGroup(k, n, n >= SplitMinChannels ? Cores : 1, _compensated);
            _groups.Add((k, n), group);
        }
        while (_lanes.Count < group.Plans.Length - 1)
        {
            _lanes.Add(new ProjectionWorker());
        }
        for (int i = 0; i < group.Plans.Length; i++)
        {
            group.Matrices[i] = group.Plans[i].GetWeight(weight, ref _weightBytes, start: group.Offsets[i]);
            if (group.Matrices[i] == 0)
            {
                return null;
            }
        }
        return group;
    }

    /// <summary>把第一个上下文已准备好的输入发送到同组各核心，等待全部结果。</summary>
    /// <param name="group">负责当前投影的一个或多个设备上下文。</param>
    /// <param name="count">有效行数。</param>
    private void Execute3588(CoreGroup group, int count)
    {
        var first = group.Plans[0];
        int pending = 0;
        try
        {
            for (int i = 1; i < group.Plans.Length; i++)
            {
                var other = group.Plans[i];
                other.SelectRows(count);
                first.Input.CopyTo(other.Input);
                _lanes[i - 1].Submit(other, group.Matrices[i], false);
                pending++;
            }
            first.Execute(group.Matrices[0]);
            RecordRun();
        }
        finally
        {
            Exception? failure = null;
            for (int i = 0; i < pending; i++)
            {
                try
                {
                    _lanes[i].Wait();
                    RecordRun();
                }
                catch (Exception ex)
                {
                    failure ??= ex;
                }
            }
            if (failure is not null)
            {
                throw new InvalidOperationException("RK3588 projection failed.", failure);
            }
        }
    }

    /// <summary>将每个分片的 FP32 结果直接写成下一投影所需的 FP16 激活，省去完整中间张量。</summary>
    /// <param name="input">第一层输入。</param>
    /// <param name="frames">有效行数。</param>
    /// <param name="first">第一层投影。</param>
    /// <param name="bias">第一层偏置。</param>
    /// <param name="second">第二层投影。</param>
    /// <param name="secondBias">第二层可选偏置。</param>
    /// <param name="output">完整结果。</param>
    private bool Relu3588(float[] input, int frames, Weight first, float[]? bias, Weight second, float[]? secondBias, float[] output)
    {
        if (!Arm64Kernels.Enabled || bias is null || first.Columns % 32 != 0 || first.Rows % 32 != 0
            || second.Rows % 16 != 0 || second.Rows >= SplitMinChannels && Cores > 1
            || (first.Columns == second.Columns && first.Rows == second.Rows))
        {
            return false;
        }
        var left = Prepare3588(first);
        var right = Prepare3588(second);
        if (left is null || right is null)
        {
            return false;
        }
        left.Plans[0].SelectRows(frames);
        if (!Rk3568Activation.TryWriteHalf(input, left.Plans[0].Input))
        {
            return false;
        }
        Execute3588(left, frames);
        var target = right.Plans[0];
        target.SelectRows(frames);
        var activation = target.Input;
        activation[(frames * first.Rows)..].Clear();
        fixed (Half* dest = activation)
        fixed (float* offset = bias)
        {
            for (int i = 0; i < left.Plans.Length; i++)
            {
                int start = left.Offsets[i], width = left.Offsets[i + 1] - start;
                fixed (float* source = left.Plans[i].Output)
                {
                    // 每个分片包含 16 的整数倍个通道。多核输出按整行跨度交错写入。
                    int batch = width == first.Rows ? frames : 1;
                    for (int row = 0; row < frames; row += batch)
                    {
                        if (Arm64Kernels.ReluBlock(source + row * width, dest + row * first.Rows + start,
                            offset + start, batch, width) > 0x477fe000U)
                        {
                            return false;
                        }
                    }
                }
            }
        }
        target.Execute(right.Matrices[0]);
        RecordRun();
        target.ReadOutput(frames, second.Rows, secondBias, output);
        return true;
    }

    /// <summary>按通道并行，所有任务完成后才允许复用投影区和释放权重。</summary>
    /// <param name="input">行主序输入。</param>
    /// <param name="frames">音频帧数。</param>
    /// <param name="weight">当前权重。</param>
    /// <param name="bias">可选偏置。</param>
    /// <param name="output">合并后的行主序输出。</param>
    private bool Project3588(float[] input, int frames, Weight weight, float[]? bias, float[] output)
    {
        int width = weight.Columns, k = (width + 31) & ~31, n = weight.Rows;
        if (n % 16 != 0 || (_compensated && !Rk3568Activation.InRange(input)))
        {
            return false;
        }
        var group = Prepare3588(weight);
        if (group is null)
        {
            return false;
        }
        for (int row = 0; row < frames; row += Tiles[^1])
        {
            int count = Math.Min(Tiles[^1], frames - row);
            var first = group.Plans[0];
            int tile = first.SelectRows(count);
            ReadOnlySpan<float> data = input.AsSpan(row * width, count * width);
            if (k != width)
            {
                var padded = new float[count * k];
                for (int j = 0; j < count; j++)
                {
                    data.Slice(j * width, width).CopyTo(padded.AsSpan(j * k));
                }
                data = padded;
            }
            if (_compensated)
            {
                Rk3568Activation.WriteRows(data, first.Input, tile * k);
            }
            else if (!Rk3568Activation.TryWriteHalf(data, first.Input))
            {
                return false;
            }
            Execute3588(group, count);
            for (int i = 0; i < group.Plans.Length; i++)
            {
                int start = group.Offsets[i], length = group.Offsets[i + 1] - start;
                group.Plans[i].ReadOutput(count, length, bias, output.AsSpan(row * n), n, start);
            }
        }
        return true;
    }
}
