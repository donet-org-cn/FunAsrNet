using System.Buffers;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace FunAsrNet;

/// <summary>在 MeloTTS 残差块中直接复用 RKNN 的四通道交错布局。</summary>
public sealed unsafe partial class Rk3568EncoderBackend
{
    /// <summary>单个设备线程串行执行的已绑定投影。</summary>
    private interface IProjectionJob
    {
        /// <summary>写入指定的设备输出缓冲，完成同步后返回。</summary>
        /// <param name="matrix">常驻权重映射。</param>
        /// <param name="alternate">是否使用第二组映射。</param>
        void Execute(nint matrix, bool alternate);
    }

    /// <summary>在后台只运行阻塞式设备调用，调用方可以同时准备下一块独立输入。</summary>
    private sealed class ProjectionWorker : IDisposable
    {
        private readonly AutoResetEvent _start = new(false);
        private readonly AutoResetEvent _done = new(false);
        private readonly Thread _thread;
        private IProjectionJob? _plan;
        private Exception? _failure;
        private nint _matrix;
        private bool _alternate;

        /// <summary>为需要与前台并行的设备上下文创建常驻线程。</summary>
        internal ProjectionWorker()
        {
            _thread = new Thread(Run) { IsBackground = true, Name = "RK-MatMul" };
            _thread.Start();
        }

        /// <summary>发布已经准备好的输入，缓冲区只在完成后复用。</summary>
        /// <param name="plan">已选择行数的设备矩阵上下文。</param>
        /// <param name="matrix">已上传的设备权重。</param>
        /// <param name="alternate">是否提交第二组映射。</param>
        internal void Submit(IProjectionJob plan, nint matrix, bool alternate)
        {
            _plan = plan;
            _matrix = matrix;
            _alternate = alternate;
            _start.Set();
        }

        /// <summary>设备完成后主机才读取本轮输出。</summary>
        internal void Wait()
        {
            _done.WaitOne();
            if (_failure is { } failure)
            {
                _failure = null;
                throw new InvalidOperationException("RKNN 矩阵执行失败。", failure);
            }
        }

        /// <summary>串行使用同一 RKNN 上下文。</summary>
        private void Run()
        {
            while (true)
            {
                _start.WaitOne();
                if (_plan is null)
                {
                    return;
                }
                try
                {
                    _plan.Execute(_matrix, _alternate);
                }
                catch (Exception exception)
                {
                    _failure = exception;
                }
                _done.Set();
            }
        }

        /// <summary>后端锁保证退出时没有尚未取回的任务。</summary>
        public void Dispose()
        {
            _plan = null;
            _start.Set();
            _thread.Join();
            _start.Dispose();
            _done.Dispose();
        }
    }

    /// <summary>只接受两个输入输出等宽、时间长度相同的卷积。</summary>
    /// <param name="first">第一层卷积。</param>
    /// <param name="activation">两层卷积之间的激活节点。</param>
    /// <param name="second">第二层卷积。</param>
    /// <param name="add">将残差加回的节点。</param>
    /// <param name="uses">中间结果的引用计数。</param>
    internal static bool IsMeloPair(OnnxNode first, OnnxNode activation, OnnxNode second, OnnxNode add, Dictionary<string, int> uses)
    {
        if (first.Op != "Conv" || activation.Op != "LeakyRelu" || second.Op != "Conv" || add.Op != "Add"
            || first.Inputs.Length != 3 || activation.Inputs.Length != 1 || second.Inputs.Length != 3 || add.Inputs.Length != 2
            || first.Outputs.Length != 1 || activation.Outputs.Length != 1 || second.Outputs.Length != 1 || add.Outputs.Length != 1
            || !first.Name.StartsWith("/dec/resblocks.", StringComparison.Ordinal)
            || !second.Name.StartsWith("/dec/resblocks.", StringComparison.Ordinal))
        {
            return false;
        }
        return activation.Inputs[0] == first.Outputs[0] && second.Inputs[0] == activation.Outputs[0] && add.Inputs[0] == second.Outputs[0]
            && uses.GetValueOrDefault(first.Outputs[0]) == 1 && uses.GetValueOrDefault(activation.Outputs[0]) == 1
            && uses.GetValueOrDefault(second.Outputs[0]) == 1;
    }

    /// <summary>确认膨胀和对称填充保持输入的时间长度。</summary>
    /// <param name="node">待校验的卷积节点。</param>
    /// <param name="taps">卷积核抽头数。</param>
    /// <param name="dilation">相邻抽头的时间间隔。</param>
    private static bool SameLength(OnnxNode node, int taps, out int dilation)
    {
        dilation = node.Ints("dilations", [1])[0];
        var pads = node.Ints("pads", [0, 0]);
        return node.Int("group", 1) == 1 && node.Ints("strides", [1])[0] == 1 && dilation is >= 1 and <= 16
            && pads.Length == 2 && pads[0] == pads[1] && pads[0] == taps / 2 * dilation;
    }

    /// <summary>在激活和下一层之间保留原生排列，第二次读回同步叠加残差。</summary>
    /// <param name="first">第一层卷积。</param>
    /// <param name="activation">两层卷积之间的激活节点。</param>
    /// <param name="second">第二层卷积。</param>
    /// <param name="add">将残差加回的节点。</param>
    /// <param name="values">当前可用的张量集合。</param>
    /// <param name="preActivation">可融合到输入排列的单消费者激活。</param>
    /// <param name="output">保存最终结果的张量。</param>
    internal bool TryMeloPair(OnnxNode first, OnnxNode activation, OnnxNode second, OnnxNode add,
        Dictionary<string, Tensor> values, OnnxNode? preActivation, out Tensor? output)
    {
        output = null;
        string inputName = preActivation is null ? first.Inputs[0] : preActivation.Inputs[0];
        if (!values.TryGetValue(inputName, out var x) || !values.TryGetValue(add.Inputs[1], out var skip)
            || !values.TryGetValue(first.Inputs[1], out var w1) || !values.TryGetValue(second.Inputs[1], out var w2)
            || !values.TryGetValue(first.Inputs[2], out var b1) || !values.TryGetValue(second.Inputs[2], out var b2)
            || w1.Integer || w2.Integer || b1.Integer || b2.Integer || b1.Rank != 1
            || x.Rank != 3 || x.Shape[0] != 1 || x.Shape[1] is not (16 or 32 or 64 or 128 or 256)
            || !x.Shape.SequenceEqual(skip.Shape) || x.Count != skip.Count || x.Integer || skip.Integer || w1.Rank != 3
            || !w1.Shape.SequenceEqual(w2.Shape) || !b1.Shape.SequenceEqual(b2.Shape))
        {
            return false;
        }
        int c = x.Shape[1], length = x.Shape[2], taps = w1.Shape[2];
        if (taps is not (3 or 7 or 11) || length < 256 || (long)length * c != x.Count
            || w1.Shape[0] != c || w1.Shape[1] != c || w1.Count != c * taps * c || w2.Count != w1.Count
            || b1.Count != c || b2.Count != c || !SameLength(first, taps, out int d1) || !SameLength(second, taps, out int d2))
        {
            return false;
        }
        float alpha = activation.Float("alpha", 0.01f);
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_meloWeights is null || !_meloWeights.ContainsKey(w1) || !_meloWeights.ContainsKey(w2))
            {
                return false;
            }
            int[] tiles = ResidualTiles(c);
            var plan = MeloPlan(c * taps, c, tiles, true);
            bool phase = c <= 64 && d2 == 1 && (length & 3) == 0;
            int[] nextTiles = phase ? (c == 16 ? WideTiles : LongTiles) : tiles;
            var nextPlan = phase ? MeloPlan(c * (taps + 3), c * 4, nextTiles, true) : plan;
            nint a = MeloMatrix(plan, w1), b = phase ? PhaseMatrix(nextPlan, w2) : MeloMatrix(plan, w2);
            if (a == 0 || b == 0)
            {
                return false;
            }
            var pool = ArrayPool<Half>.Shared;
            var input = pool.Rent(x.Count);
            var mid = pool.Rent(x.Count);
            try
            {
                if (!PackMeloNative(x, input, _meloMath!, preActivation?.Float("alpha", 0.01f)))
                {
                    return false;
                }
                var y = Tensor.ForOverwrite(x.Shape);
                if (!ConvolveNative(plan, a, x, input, b1, y, taps, d1, taps / 2 * d1, tiles[^1], mid, alpha, null, split: phase))
                {
                    TensorWorkspace.Release(y.Data);
                    return false;
                }
                ConvolveNative(nextPlan, b, x, mid, b2, y, phase ? taps + 3 : taps, d2, taps / 2 * d2, nextTiles[^1], null, 0, skip.Data, phase);
                output = y;
                return true;
            }
            finally
            {
                pool.Return(input);
                pool.Return(mid);
            }
        }
    }

    /// <summary>读出连续四通道结果，完成偏置和激活后转换到第二层输入。</summary>
    /// <param name="source">按设备布局排列的投影结果。</param>
    /// <param name="target">下一层需要的交错半精度输入。</param>
    /// <param name="bias">按通道排列的偏置。</param>
    /// <param name="alpha">负值的激活缩放系数。</param>
    /// <param name="phaseStride">每相间距，零表示按时间连续存储。</param>
    internal static bool ActivateMelo(ReadOnlySpan<float> source, Span<Half> target, ReadOnlySpan<float> bias, float alpha, int phaseStride = 0)
    {
        if (phaseStride < 0 || phaseStride % 4 != 0 ||
            phaseStride != 0 && (3L * phaseStride >= target.Length || 4L * phaseStride < target.Length))
        {
            return false;
        }
        int size = phaseStride == 0 ? target.Length : (target.Length - 3 * phaseStride) * 4;
        if (source.Length < size || size % 4 != 0 || bias.Length < 4 || phaseStride != 0 && size % 16 != 0)
        {
            return false;
        }
        var add = Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(bias));
        var scale = Vector128.Create(alpha);
        Span<float> temp = stackalloc float[512];
        Span<Half> converted = stackalloc Half[512];
        for (int at = 0; at < size; at += temp.Length)
        {
            int count = Math.Min(temp.Length, size - at);
            for (int j = 0; j < count; j += 4)
            {
                var value = Vector128.LoadUnsafe(ref MemoryMarshal.GetReference(source), (nuint)(at + j)) + add;
                Vector128.ConditionalSelect(Vector128.GreaterThanOrEqual(value, Vector128<float>.Zero), value, value * scale)
                    .StoreUnsafe(ref MemoryMarshal.GetReference(temp), (nuint)j);
            }
            if (!Rk3568Activation.TryWriteHalf(temp[..count], phaseStride == 0 ? target.Slice(at, count) : converted[..count]))
            {
                return false;
            }
            if (phaseStride > 0)
            {
                SplitMeloPhases(converted[..count], target[(at / 4)..], phaseStride);
            }
        }
        return true;
    }
}
