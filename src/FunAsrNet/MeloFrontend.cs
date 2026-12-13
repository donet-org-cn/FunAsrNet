using System.Globalization;
using System.Text;

namespace FunAsrNet;

/// <summary>负责 MeloTTS 中英模型的最长匹配、声调与空白插入，模型上下文共享只读词典。</summary>
internal sealed class MeloFrontend
{
    private readonly Dictionary<string, byte[]> _entries = new(StringComparer.Ordinal);
    private readonly int _longest;

    /// <summary>把音素和对应声调交错存储，避免为每个词条保留两份整数数组。</summary>
    /// <param name="directory">包含 lexicon.txt 和 tokens.txt 的模型目录。</param>
    internal MeloFrontend(string directory)
    {
        var tokens = new Dictionary<string, byte>(StringComparer.Ordinal);
        foreach (string line in File.ReadLines(Path.Combine(directory, "tokens.txt")))
        {
            string[] fields = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (fields.Length != 2 || !byte.TryParse(fields[1], CultureInfo.InvariantCulture, out byte id) || !tokens.TryAdd(fields[0], id))
            {
                throw new InvalidDataException("MeloTTS 音素表格式有误。");
            }
        }
        if (!tokens.TryGetValue("_", out byte blank) || blank != 0)
        {
            throw new InvalidDataException("MeloTTS 需要编号为零的空白音素。");
        }

        foreach (string line in File.ReadLines(Path.Combine(directory, "lexicon.txt")))
        {
            string[] fields = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            int n = fields.Length / 2;
            if (n == 0 || fields.Length != n * 2 + 1)
            {
                throw new InvalidDataException("MeloTTS 词典的音素和声调数量不符。");
            }
            var pairs = new byte[n * 2];
            for (int i = 0; i < n; ++i)
            {
                if (!tokens.TryGetValue(fields[i + 1], out pairs[2 * i])
                    || !byte.TryParse(fields[i + n + 1], CultureInfo.InvariantCulture, out pairs[2 * i + 1])
                    || pairs[2 * i + 1] > 10)
                {
                    throw new InvalidDataException($"MeloTTS 词条 {fields[0]} 的音素或声调有误。");
                }
            }
            _entries.Add(fields[0], pairs);
            _longest = Math.Max(_longest, fields[0].Length);
        }
        foreach (char c in ",.?!…-")
        {
            _entries[c.ToString()] = [tokens[c.ToString()], 0];
        }
    }

    /// <summary>为每个音素提供同位置的声调，首尾及相邻音素之间均插入零。</summary>
    /// <param name="text">中英文、数字及常用标点。</param>
    /// <returns>长度相同的音素和声调序列。</returns>
    internal (int[] Phones, int[] Tones) Encode(string text)
    {
        var normalized = new StringBuilder(text.Length);
        foreach (char value in text.Normalize(NormalizationForm.FormKC))
        {
            char c = value is >= '！' and <= '～' ? (char)(value - 0xfee0) : value;
            normalized.Append(c switch
            {
                '。' => '.',
                '、' or ':' or ';' => ',',
                '—' => '-',
                '嗯' when !_entries.ContainsKey("嗯") => '恩',
                >= '0' and <= '9' => "零一二三四五六七八九"[c - '0'],
                _ => char.ToLowerInvariant(c)
            });
        }

        string words = normalized.ToString();
        var lexicon = _entries.GetAlternateLookup<ReadOnlySpan<char>>();
        List<int> phones = [0], tones = [0];
        bool speech = false;
        for (int i = 0; i < words.Length;)
        {
            char c = words[i];
            if (char.IsWhiteSpace(c) || c is '“' or '”' or '‘' or '’' or '「' or '」' or '(' or ')' or '"' or '\'')
            {
                ++i;
                continue;
            }
            int length = Math.Min(_longest, words.Length - i);
            byte[]? pairs = null;
            while (length > 0 && !lexicon.TryGetValue(words.AsSpan(i, length), out pairs))
            {
                --length;
            }
            if (pairs is null)
            {
                throw new ArgumentException($"MeloTTS 词典不支持 U+{(int)c:X4} ({c})。");
            }
            speech |= char.IsLetterOrDigit(c);
            for (int j = 0; j < pairs.Length; j += 2)
            {
                phones.Add(pairs[j]);
                tones.Add(pairs[j + 1]);
                phones.Add(0);
                tones.Add(0);
            }
            i += length;
        }
        if (!speech)
        {
            throw new ArgumentException("MeloTTS 需要可朗读的文本。");
        }
        return (phones.ToArray(), tones.ToArray());
    }
}
