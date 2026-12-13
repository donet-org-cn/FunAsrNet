namespace FunAsrNet;

/// <summary>限制每次识别的热词长度与字符范围，防止特殊标记进入模型模板。</summary>
internal static class AsrVocabulary
{
    /// <summary>统一文件与实时输入的分隔符，按首次出现的顺序去重。</summary>
    /// <param name="text">用户本次提供的专有名词。</param>
    /// <returns>可传入语音识别器的热词列表，空值沿用固定提示词。</returns>
    internal static string? Parse(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return null;
        }
        if (text.Length > 96)
        {
            throw new ArgumentException("热词输入最多 96 个字符。");
        }
        var words = text.Split([',', '，', '、'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Distinct(StringComparer.Ordinal).ToArray();
        if (words.Length > 8 || words.Any(w => w.Length > 16 || !w.Any(char.IsLetterOrDigit)
            || w.Any(c => !char.IsLetterOrDigit(c) && c is not (' ' or '-' or '.' or '+'))))
        {
            throw new ArgumentException("最多 8 个热词，逗号分隔。每个最多 16 字，支持文字、数字、空格、加号、连字符和点。");
        }
        return words.Length == 0 ? null : string.Join(", ", words);
    }
}
