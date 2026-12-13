namespace FunAsrNet;

/// <summary>每次请求独享的候选窗口。任何修正后的草稿都必须重新经过因果核验。</summary>
internal sealed class DraftWindow
{
    private readonly ByteBpe _tokenizer;
    private readonly List<int> _remaining;
    private readonly HashSet<int> _punctuation;
    private int _misses;
    private int _window;

    /// <summary>首批随预填充一起计算，之后按已接受的长度调整窗口。</summary>
    /// <param name="tokenizer">与原始解码器共享的分词器。</param>
    /// <param name="text">根据当前录音生成的草稿。</param>
    internal DraftWindow(ByteBpe tokenizer, string text)
    {
        _tokenizer = tokenizer;
        _remaining = [.. tokenizer.Encode(text + "。")];
        _punctuation = [.. new[] { "，", "。", "？", "！", "、", "：", "；" }.SelectMany(tokenizer.Encode)];
        // 短句首轮可以直接核验到句尾。长草稿先核验七个候选和一个额外预测，恰好使用一个八帧词表批次。
        _window = Arm64Kernels.UseEight && _remaining.Count > 12 ? 7 : 12;
    }

    /// <summary>返回本次尝试的候选，给已确认的输入和末尾的额外预测各预留空间。</summary>
    /// <param name="limit">还能输出的最大 token 数。</param>
    internal int[] Next(int limit)
    {
        if (_remaining.Count == 0 || _misses >= 6 || limit <= 0)
        {
            return [];
        }
        int count = Math.Min(_remaining.Count, Math.Min(_window, limit));
        var result = new int[count];
        _remaining.CopyTo(0, result, 0, count);
        return result;
    }

    /// <summary>删除已确认的前缀，再按标点插入、词元合并或替换调整草稿。</summary>
    /// <param name="predictions">上次核验计算的贪心预测，包含首个不匹配位置。</param>
    /// <param name="produced">本轮输出的词元数，其中最后一项是纠正词或额外预测。</param>
    internal void Advance(ReadOnlySpan<int> predictions, int produced)
    {
        if (_remaining.Count == 0 || predictions.Length <= 1)
        {
            return;
        }
        int verified = produced - 1;
        int token = predictions[verified];
        _remaining.RemoveRange(0, verified);
        if (_remaining.Count == 0)
        {
            return;
        }

        _misses = verified > 0 ? 0 : _misses + 1;
        _window = _misses >= 2 ? 3 : 7;
        int before = _remaining.Count;
        int consume = Align(token, verified, predictions);
        bool split = _remaining.Count != before;
        _remaining.RemoveRange(0, consume);
        if (!split)
        {
            Revise(predictions, verified, consume);
        }
    }

    /// <summary>估算纠正词覆盖的草稿长度，处理汉字合并、重复和插入标点。</summary>
    /// <param name="token">首个纠正词或批次末尾的额外预测。</param>
    /// <param name="verified">本轮完全匹配的词元数。</param>
    /// <param name="predictions">完整批次的贪心预测。</param>
    private int Align(int token, int verified, ReadOnlySpan<int> predictions)
    {
        int found = _remaining.IndexOf(token, 0, Math.Min(5, _remaining.Count));
        if (_punctuation.Contains(token))
        {
            // 新插入的标点不消耗声学文字。
            bool repeated = verified + 1 < predictions.Length && predictions[verified + 1] == token
                && _remaining.Count > 1 && !_punctuation.Contains(_remaining[1]);
            return repeated || _punctuation.Contains(_remaining[0]) ? 1 : 0;
        }
        if (found >= 0)
        {
            // 重复短语中的同字不一定是跳读。检查原位置的后文是否还与批量预测对齐。
            if (found >= 2 && verified + 2 < predictions.Length && _remaining.Count >= 3
                && predictions[verified + 1] == _remaining[1] && (found + 1 >= _remaining.Count || _remaining[found + 1] != _remaining[1])
                && !_punctuation.Contains(_remaining[1]))
            {
                return 1;
            }
            return found + 1;
        }
        var actual = _tokenizer.Decode([token]);
        var first = _tokenizer.Decode([_remaining[0]]);
        if (actual.Length > first.Length && first.Length > 0 && actual.StartsWith(first, StringComparison.Ordinal)
            && actual.All(IsChinese))
        {
            // 声学候选可能漏掉多字词最后一个字。消费已经覆盖的完整词元，保留下一词的开头。
            int length = first.Length, used = 1;
            while (used < _remaining.Count && length < actual.Length)
            {
                string piece = _tokenizer.Decode([_remaining[used]]);
                if (piece.Length == 0 || !actual.AsSpan(length).StartsWith(piece, StringComparison.Ordinal))
                {
                    break;
                }
                length += piece.Length;
                ++used;
            }
            if (used > 1)
            {
                _misses = 0;
                _window = 7;
                return used;
            }
        }
        if (_punctuation.Contains(_remaining[0]) || first.StartsWith(actual, StringComparison.Ordinal) && first.Length > actual.Length)
        {
            return 0;
        }
        if (actual.Length > 1 && first.Length > 1 && actual[0] == first[0] && actual[^1] != first[^1]
            && !actual.StartsWith(first, StringComparison.Ordinal) && first.All(IsChinese))
        {
            // 仅首字重合，将尚未读到的部分重新分词。
            _remaining.InsertRange(1, _tokenizer.Encode(first[1..]));
            return 1;
        }
        for (int j = 1; j < Math.Min(actual.Length, _remaining.Count); ++j)
        {
            string piece = _tokenizer.Decode([_remaining[j]]);
            if (actual.EndsWith(piece, StringComparison.Ordinal)
                && (!actual.StartsWith(first, StringComparison.Ordinal) || actual.Length >= first.Length + piece.Length))
            {
                return j + 1;
            }
        }
        return verified == 0 && (actual.Length > first.Length || _misses == 2)
            && !actual.Contains(first, StringComparison.Ordinal) ? 0 : 1;
    }

    /// <summary>识别单个可参与汉字对齐的字符，排除不完整的 UTF-8 片段。</summary>
    /// <param name="c">分词器解出的字符。</param>
    private static bool IsChinese(char c) => c is >= '\u4e00' and <= '\u9fff';

    /// <summary>从后向前修整草稿，避免插入和删除改变前面尚未处理的位置。</summary>
    /// <param name="predictions">本轮核验时顺带计算的词表最大值编号。</param>
    /// <param name="verified">本轮匹配的词元数。</param>
    /// <param name="consume">纠正词额外覆盖的草稿长度。</param>
    private void Revise(ReadOnlySpan<int> predictions, int verified, int consume)
    {
        int token = predictions[verified];
        // 错误后缀的 logits 只为下一次推测提供线索，绝不沿用它们的 KV 或直接输出。
        for (int p = predictions.Length - 1; p > verified; --p)
        {
            int index = p - verified - consume;
            if (index < 0 || index >= _remaining.Count || _remaining[index] == predictions[p])
            {
                continue;
            }
            int candidate = predictions[p];
            if (_tokenizer.IsEnd(candidate) || _punctuation.Contains(_remaining[index]))
            {
                continue;
            }
            if (_punctuation.Contains(candidate))
            {
                bool afterWord = index > 0 ? !_punctuation.Contains(_remaining[index - 1]) : consume == 0 && !_punctuation.Contains(token);
                if (afterWord && !_punctuation.Contains(predictions[p - 1]))
                {
                    _remaining.Insert(index, candidate);
                }
            }
            else if (index + 1 < _remaining.Count && candidate == _remaining[index + 1]
                && p + 1 < predictions.Length && candidate == predictions[p + 1])
            {
                _remaining.RemoveAt(index);
            }
            else if (p < predictions.Length - 1 && index + 1 < _remaining.Count
                && candidate != _remaining[index + 1] && candidate != token
                && (index != 0 || consume == 0 && predictions[p + 1] == _remaining[index + 1])
                && (index == 0 || candidate != _remaining[index - 1]))
            {
                var piece = _tokenizer.Decode([candidate]);
                if (piece.Length > 0 && piece.All(IsChinese) && (index == 0 || candidate != predictions[p - 1]))
                {
                    if (piece.Length == 1 && predictions[p + 1] == _remaining[index + 1]
                        && _tokenizer.Decode([_remaining[index]]).Length > 1)
                    {
                        _remaining.Insert(index, candidate);
                    }
                    else
                    {
                        _remaining[index] = candidate;
                    }
                }
            }
        }
    }
}
