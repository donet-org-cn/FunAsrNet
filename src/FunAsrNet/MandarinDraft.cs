using System.Runtime.InteropServices;
using System.Text;

namespace FunAsrNet;

/// <summary>从当前请求的两级声学特征预测汉字，仅为原始贪心解码器提供待核验的输入。</summary>
internal sealed class MandarinDraft
{
    private const int Width = 512;
    private const int Tile = 2048;
    private readonly char[] _alphabet;
    private readonly (Weight Matrix, Weight Bias)[] _tiles;

    /// <summary>加载单独导出的 SenseVoiceSmall 汉字输出层，保留原版模型独立的权重和词表。</summary>
    /// <param name="path">由 export_draft.py 生成的小端 FAD1 文件。</param>
    internal MandarinDraft(string path)
    {
        using var file = File.OpenRead(path);
        using var reader = new BinaryReader(file);
        if (!BitConverter.IsLittleEndian || !reader.ReadBytes(4).AsSpan().SequenceEqual("FAD1"u8))
        {
            throw new InvalidDataException("Invalid Mandarin draft format");
        }
        int count = reader.ReadInt32();
        if (count is < 1 or > 16384 || file.Length != 8L + count * (6 + Width * 2))
        {
            throw new InvalidDataException("Invalid Mandarin draft dimensions");
        }
        _alphabet = new char[count];
        file.ReadExactly(MemoryMarshal.AsBytes(_alphabet.AsSpan()));
        var bias = new float[count];
        file.ReadExactly(MemoryMarshal.AsBytes(bias.AsSpan()));
        if (_alphabet.Any(c => c is < '\u4e00' or > '\u9fff') || !bias.All(float.IsFinite))
        {
            throw new InvalidDataException("Invalid Mandarin draft metadata");
        }
        _tiles = new (Weight, Weight)[(count + Tile - 1) / Tile];
        var raw = new Half[Tile * Width];
        for (int i = 0; i < _tiles.Length; i++)
        {
            int valid = Math.Min(Tile, count - i * Tile);
            file.ReadExactly(MemoryMarshal.AsBytes(raw.AsSpan(0, valid * Width)));
            var values = new float[Tile * Width];
            var offsets = new float[Tile];
            for (int j = 0; j < valid * Width; ++j)
            {
                values[j] = (float)raw[j];
                if (!float.IsFinite(values[j]))
                {
                    throw new InvalidDataException("Non-finite Mandarin draft weight");
                }
            }
            for (int j = 0; j < valid; j++)
            {
                offsets[j] = bias[i * Tile + j] * 3;
            }
            _tiles[i] = (new Weight($"audio_draft.{i}", [Width, Tile]) { Values = values },
                         new Weight($"bias.{i}", [Tile]) { Values = offsets });
        }
    }

    /// <summary>融合两级特征，按帧取最佳候选，再合并连续相同的汉字。</summary>
    /// <param name="backend">已加载原始编码器的设备后端。</param>
    /// <param name="early">编码器主体归一化结果。</param>
    /// <param name="late">时间建模层归一化结果。</param>
    /// <param name="frames">有效时间帧数。</param>
    internal string Propose(Rk3568EncoderBackend backend, float[] early, float[] late, int frames)
    {
        if (early.Length != frames * Width || late.Length != early.Length)
        {
            return string.Empty;
        }
        var input = TensorWorkspace.Allocate(early.Length);
        var output = TensorWorkspace.Allocate(frames * Tile);
        try
        {
            for (int j = 0; j < early.Length; j++)
            {
                input[j] = early[j] + 2 * late[j];
            }
            var ids = new int[frames];
            var scores = new float[frames];
            for (int i = 0; i < _tiles.Length; i++)
            {
                var (matrix, bias) = _tiles[i];
                if (!backend.TryLinear(input, frames, matrix, bias, output))
                {
                    return string.Empty;
                }
                int valid = Math.Min(Tile, _alphabet.Length - i * Tile);
                for (int t = 0; t < frames; t++)
                {
                    int at = t * Tile;
                    for (int j = 0; j < valid; ++j)
                    {
                        if (output[at + j] > scores[t])
                        {
                            scores[t] = output[at + j];
                            ids[t] = i * Tile + j;
                        }
                    }
                }
            }
            // 次级特征只复查每帧的获胜通道，过滤静音中的伪峰，保留短促的高分汉字。
            var support = new float[frames];
            for (int t = 0; t < frames; t++)
            {
                var (matrix, bias) = _tiles[ids[t] / Tile];
                int row = ids[t] % Tile;
                support[t] = AudioKernels.Dot(late.AsSpan(t * Width, Width), matrix.Values!.AsSpan(row * Width, Width))
                    + bias.Values![row] / 3;
            }
            return Collapse(_alphabet, ids, scores, support);
        }
        finally
        {
            TensorWorkspace.Release(input);
            TensorWorkspace.Release(output);
        }
    }

    /// <summary>滤掉孤立或较弱的声学峰值。这些启发式条件仅控制推测内容。</summary>
    /// <param name="alphabet">汉字表。</param>
    /// <param name="ids">逐帧候选编号。</param>
    /// <param name="scores">逐帧候选分数。</param>
    /// <param name="support">时间建模层对同一候选的独立分数。</param>
    internal static string Collapse(char[] alphabet, int[] ids, float[] scores, float[] support)
    {
        var text = new StringBuilder();
        int transitions = 0;
        for (int t = 1; t < ids.Length; t++)
        {
            if (ids[t] != ids[t - 1] && scores[t] >= 22)
            {
                ++transitions;
            }
        }
        float isolatedThreshold = transitions * 4 >= ids.Length ? 26 : 29;
        for (int t = 0; t < ids.Length;)
        {
            int start = t++;
            float peak = scores[start];
            float strength = support[start];
            while (t < ids.Length && ids[t] == ids[start])
            {
                strength = Math.Max(strength, support[t]);
                peak = Math.Max(peak, scores[t++]);
            }
            if (strength > 0.8f && (peak >= 22 || peak >= 18 && strength > 4.7f) && (t - start >= 2 || peak >= isolatedThreshold))
            {
                text.Append(alphabet[ids[start]]);
            }
        }
        return text.ToString();
    }
}
