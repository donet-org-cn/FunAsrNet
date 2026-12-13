using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using static FunAsrNet.RknnNative;

namespace FunAsrNet;

/// <summary>在 CPU 核验其余词表时，按 Q8_0 原分组执行独立的 NPU 整数点积。</summary>
public sealed unsafe partial class Rk3568EncoderBackend
{
    internal const int VocabTile = 4096;
    private const int VocabWidth = 1024, Groups = VocabWidth / 32, MaxVerify = 13;
    private VocabularyPlan? _vocabulary;
    private long _decoderRuns;
    private int _vocabBlocks;

    /// <summary>解码时分给 NPU 的完整词表块数，每块含 4096 个词元。零关闭，最多 37 块。</summary>
    public int VocabBlocks
    {
        get => _vocabBlocks;
        init => _vocabBlocks = value is >= 0 and <= 37 ? value : throw new ArgumentOutOfRangeException(nameof(value));
    }

    /// <summary>成功同步到主机的解码矩阵数，包含在设备总数中。</summary>
    public long DecoderRuns => Interlocked.Read(ref _decoderRuns);

    /// <summary>在同步识别线程接收并行任务的设备计数。</summary>
    /// <param name="runs">当前任务完成的矩阵调用次数。</param>
    internal static void AddThreadRuns(int runs) => _threadRuns += runs;

    /// <summary>仅切分启用分组缩放合并的原始 Qwen 词表，保留全部词元及贪心选择。</summary>
    /// <param name="weight">当前交错权重。</param>
    /// <param name="frames">解码位置数。</param>
    internal bool CanSplitVocabulary(Weight weight, int frames) =>
        weight.Name == "output.weight" && weight.Columns == VocabWidth && weight.Rows == 151936
        && weight.CombineQuantizedScales && frames is > 0 and <= MaxVerify && AdvSimd.Arm64.IsSupported;

    /// <summary>完成一个验证批次的前缀通道。共享上下文只能在设备锁内操作。</summary>
    /// <param name="weight">只读的 Q8 词表。</param>
    /// <param name="input">本次前向计算的归一化激活。</param>
    /// <param name="frames">有效时间行数。</param>
    /// <param name="output">与 CPU 共用的不相交词表区间。</param>
    /// <param name="blocks">设备承担的完整前缀块数，必须与 CPU 跳过的区间相同。</param>
    internal int ProjectVocabulary(Weight weight, float[] input, int frames, float[] output, int blocks)
    {
        if (blocks < 1 || blocks > VocabBlocks)
        {
            throw new ArgumentOutOfRangeException(nameof(blocks));
        }
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_vocabulary is not null && !ReferenceEquals(_vocabulary.Weight, weight))
            {
                _vocabulary.Dispose();
                _vocabulary = null;
            }
            _vocabulary ??= new VocabularyPlan(this, weight);
            return _vocabulary.Run(this, input, frames, output, blocks);
        }
    }

    /// <summary>从四路 SDOT 布局还原每个通道的 32 字节原始分组，按硬件输出通道块排列。</summary>
    /// <param name="source">交错整型权重。</param>
    /// <param name="packed">单次设备提交的常驻权重。</param>
    /// <param name="first">起始输出通道。</param>
    /// <param name="group">起始分组。</param>
    /// <param name="batch">每个任务同时计算的分组数。</param>
    /// <param name="lanes">芯片原生输出宽度。</param>
    internal static void PackVocabulary(ReadOnlySpan<sbyte> source, Span<sbyte> packed, int first, int group, int batch, int lanes)
    {
        var src = MemoryMarshal.Cast<sbyte, int>(source);
        var dest = MemoryMarshal.Cast<sbyte, int>(packed);
        for (int row = 0; row < VocabTile; row += lanes)
        {
            for (int g = 0; g < batch; g++)
            {
                for (int lane = 0; lane < lanes; lane++)
                {
                    int origin = (first + row + (lane & ~3)) * (VocabWidth / 4) + (group + g) * 32 + lane % 4;
                    int offset = (row * batch + g * lanes + lane) * 8;
                    for (int i = 0; i < 8; i++)
                    {
                        dest[offset + i] = src[origin + 4 * i];
                    }
                }
            }
        }
    }

    /// <summary>每一行只保留一个原始分组，防止硬件提前把不同缩放的部分和相加。</summary>
    /// <param name="q">行主序激活。</param>
    /// <param name="target">已清零的原生设备输入。</param>
    /// <param name="frames">实际解码行数。</param>
    /// <param name="first">首个激活分组。</param>
    /// <param name="batch">每次计算的分组数。</param>
    /// <param name="wide">是否使用 RK3588 的十六字节布局。</param>
    internal static void PackGroups(ReadOnlySpan<sbyte> q, Span<sbyte> target, int frames, int first, int batch, bool wide)
    {
        int lanes = wide ? 16 : 8;
        for (int g = 0; g < batch; g++)
        {
            for (int t = 0; t < frames; t++)
            {
                for (int i = 0; i < 32; i += lanes)
                {
                    int offset = (g * 32 + i) * frames * batch + (t * batch + g) * lanes;
                    q.Slice(t * VocabWidth + (first + g) * 32 + i, lanes).CopyTo(target.Slice(offset, lanes));
                }
            }
        }
    }

    /// <summary>用动态行数复用矩阵上下文，输入与输出按行数独立绑定。</summary>
    private sealed class VocabularyPlan : IDisposable, IProjectionJob
    {
        private readonly int _batch;
        private readonly MatrixShape[] _shapes;
        private readonly MatrixAttributes[] _attributes = new MatrixAttributes[MaxVerify];
        private readonly nint[] _weights;
        private nint _input, _output, _other;
        private readonly ProjectionWorker? _worker;
        private int _current = -1;
        private ulong _context;
        internal readonly Weight Weight;

        /// <summary>按设备布局分配整数权重，跨请求复用。</summary>
        /// <param name="device">设备及调度配置。</param>
        /// <param name="weight">已交错的只读词表。</param>
        internal VocabularyPlan(Rk3568EncoderBackend device, Weight weight)
        {
            Weight = weight;
            _batch = device.IsRk3588 ? 4 : 16;
            _weights = new nint[device.VocabBlocks * Groups / _batch];
            _shapes = Enumerable.Range(1, MaxVerify).Select(i => new MatrixShape { M = i * _batch, K = _batch * 32, N = VocabTile }).ToArray();
            var info = new MatrixInfo { Type = 2, BLayout = 1, ACLayout = 1 };
            try
            {
                fixed (MatrixShape* shapes = _shapes)
                fixed (MatrixAttributes* attrs = _attributes)
                {
                    Success(rknn_matmul_create_dynamic_shape(out _context, ref info, MaxVerify, shapes, attrs), "create Q8 vocabulary");
                }
                if (device.IsRk3588)
                {
                    Success(rknn_matmul_set_core_mask(_context, 1 << (device.Cores - 1)), "pin Q8 vocabulary");
                }
                for (int i = 0; i < MaxVerify; i++)
                {
                    ref var attr = ref _attributes[i];
                    if (attr.A.Size != _shapes[i].M * _shapes[i].K || attr.B.Size != VocabTile * _shapes[i].K
                        || attr.C.Size != _shapes[i].M * VocabTile * sizeof(int))
                    {
                        throw new InvalidDataException("Unsupported INT8 matrix layout.");
                    }
                }
                _input = Allocate(_attributes[^1].A.Size);
                _output = Allocate(_attributes[^1].C.Size);
                if (!device.IsRk3588 && device.VocabBlocks >= 12)
                {
                    _other = Allocate(_attributes[^1].C.Size);
                    _worker = new ProjectionWorker();
                }
                var packed = new sbyte[_attributes[0].B.Size];
                for (int i = 0; i < _weights.Length; i++)
                {
                    nint mem = _weights[i] = Allocate(_attributes[0].B.Size, UncachedWeights);
                    PackVocabulary(weight.Quantized, packed, i * _batch / Groups * VocabTile, i * _batch % Groups,
                        _batch, device.IsRk3588 ? 32 : 16);
                    packed.CopyTo(new Span<sbyte>((void*)((TensorMemory*)mem)->Address, packed.Length));
                    if (!UncachedWeights)
                    {
                        Success(rknn_mem_sync(_context, mem, 1), "upload vocabulary");
                    }
                }
            }
            catch
            {
                Dispose();
                throw;
            }
        }

        /// <summary>检查映射区实际容量后才允许访问。</summary>
        /// <param name="size">所需字节数。</param>
        /// <param name="uncached">是否为仅写一次的权重。</param>
        private nint Allocate(uint size, bool uncached = false)
        {
            nint result = uncached ? rknn_create_mem2(_context, size, 2) : rknn_create_mem(_context, size);
            if (result == 0)
            {
                throw new OutOfMemoryException("RKNN vocabulary allocation failed.");
            }
            if (((TensorMemory*)result)->Address == 0 || ((TensorMemory*)result)->Size < size)
            {
                _ = rknn_destroy_mem(_context, result);
                throw new InvalidDataException("Invalid vocabulary mapping.");
            }
            return result;
        }

        /// <summary>执行所有切片，按原来的组序逐项还原浮点分数。</summary>
        /// <param name="device">当前设备。</param>
        /// <param name="input">本批次参与词表计算的输入行。</param>
        /// <param name="frames">解码行数。</param>
        /// <param name="output">仅写入当前设备负责的通道。</param>
        /// <param name="blocks">本轮核验使用的设备前缀块数。</param>
        internal int Run(Rk3568EncoderBackend device, float[] input, int frames, float[] output, int blocks)
        {
            Span<sbyte> q = stackalloc sbyte[frames * VocabWidth];
            Span<float> scales = stackalloc float[frames * Groups];
            TensorMath.Quantize(input, q, scales);
            int slot = frames - 1;
            ref var attr = ref _attributes[slot];
            if (_current != slot)
            {
                Success(rknn_matmul_set_dynamic_shape(_context, ref _shapes[slot]), "select Q8 batch");
                if (_worker is null)
                {
                    Success(rknn_matmul_set_io_mem(_context, _output, ref attr.C), "bind Q8 output");
                }
                _current = slot;
            }
            var matrix = new Span<sbyte>((void*)((TensorMemory*)_input)->Address, (int)attr.A.Size);
            matrix.Clear();
            // 同一组激活可用于每个输出块，先遍历所有块再换组。单个词元仍按原组序累加。
            int passes = Groups / _batch;
            for (int pass = 0; pass < passes; pass++)
            {
                int group = pass * _batch;
                PackGroups(q, matrix, frames, group, _batch, device.IsRk3588);
                Success(rknn_mem_sync(_context, _input, 1), "upload Q8 activation");
                // 最后一块留在本轮收尾，上一组完全累加后才改写输入。
                for (int block = 0; block < blocks; block++)
                {
                    nint weight = _weights[block * passes + pass];
                    bool alternate = (block & 1) != 0;
                    if (_worker is null)
                    {
                        Execute(weight, false);
                        Accumulate(output, scales, frames, block * VocabTile, group, _output);
                    }
                    else
                    {
                        _worker.Submit(this, weight, alternate);
                        try
                        {
                            if (block != 0)
                            {
                                Accumulate(output, scales, frames, (block - 1) * VocabTile, group, alternate ? _output : _other);
                            }
                        }
                        finally
                        {
                            _worker.Wait();
                        }
                    }
                    Interlocked.Increment(ref device._runs);
                    Interlocked.Increment(ref device._decoderRuns);
                }
                if (_worker is not null)
                {
                    int last = blocks - 1;
                    Accumulate(output, scales, frames, last * VocabTile, group, (last & 1) != 0 ? _other : _output);
                }
            }
            return blocks * passes;
        }

        /// <summary>执行一次设备提交，仅写入分配到的缓冲。</summary>
        /// <param name="matrix">常驻权重。</param>
        /// <param name="alternate">是否使用第二个输出缓冲。</param>
        public void Execute(nint matrix, bool alternate)
        {
            ref var attr = ref _attributes[_current];
            nint output = alternate ? _other : _output;
            if (_worker is not null)
            {
                Success(rknn_matmul_set_io_mem(_context, output, ref attr.C), "bind Q8 output");
            }
            Success(rknn_matmul_set_io_mem(_context, matrix, ref attr.B), "bind Q8 weights");
            Success(rknn_matmul_set_io_mem(_context, _input, ref attr.A), "bind Q8 activation");
            Success(rknn_matmul_run(_context), "run Q8 vocabulary");
            Success(rknn_mem_sync(_context, output, 2), "download Q8 dots");
        }

        /// <summary>顺序读取原生四通道整数结果，保留 ARM SDOT 的 FP32 缩放与融合乘加顺序。</summary>
        /// <param name="output">完整词表结果缓冲。</param>
        /// <param name="scales">逐行激活缩放。</param>
        /// <param name="frames">解码行数。</param>
        /// <param name="start">首个输出通道。</param>
        /// <param name="group">起始分组。</param>
        /// <param name="buffer">已完成同步的整数点积缓冲。</param>
        private void Accumulate(float[] output, ReadOnlySpan<float> scales, int frames, int start, int group, nint buffer)
        {
            int* ptr = (int*)((TensorMemory*)buffer)->Address;
            fixed (float* sw = Weight.Scales, y = output, sx = scales)
            {
                for (int r = start; r < start + VocabTile; r += 4)
                {
                    float* wg = sw + r * Groups + group * 4;
                    for (int j = 0; j < frames; j++)
                    {
                        float* outp = y + j * Weight.Rows + r;
                        var sum = group == 0 ? Vector128<float>.Zero : Vector128.Load(outp);
                        float* ac = sx + j * Groups + group;
                        for (int g = 0; g < _batch; g++)
                        {
                            sum = AdvSimd.FusedMultiplyAdd(sum, Vector128.ConvertToSingle(Vector128.Load(ptr)), Vector128.Load(wg + 4 * g) * ac[g]);
                            ptr += 4;
                        }
                        if (group + _batch == Groups)
                        {
                            sum += Vector128<float>.Zero;
                        }
                        sum.Store(outp);
                    }
                }
            }
        }

        /// <summary>运行时创建或分配中途失败也释放已完成的资源。</summary>
        public void Dispose()
        {
            if (_context == 0)
            {
                return;
            }
            _worker?.Dispose();
            if (_other != 0)
            {
                _ = rknn_destroy_mem(_context, _other);
            }
            foreach (nint p in _weights)
            {
                if (p != 0)
                {
                    _ = rknn_destroy_mem(_context, p);
                }
            }
            if (_input != 0)
            {
                _ = rknn_destroy_mem(_context, _input);
            }
            if (_output != 0)
            {
                _ = rknn_destroy_mem(_context, _output);
            }
            _ = rknn_matmul_destroy(_context);
            _context = 0;
        }
    }
}
