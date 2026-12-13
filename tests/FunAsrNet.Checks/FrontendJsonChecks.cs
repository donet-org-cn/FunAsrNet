namespace FunAsrNet.Checks;

/// <summary>在真实 JIT 与 AOT 进程中验证中文词典的源生成反序列化与音素数组。</summary>
internal static class FrontendJsonChecks
{
    /// <summary>从带中文及转义键的 JSON 文件构造前端，并校验变调与完整编码。</summary>
    /// <param name="check">接收检查结果和错误说明的断言回调。</param>
    internal static void Run(Action<bool, string> check)
    {
        CheckMelo(check);
        string lexicon = Path.GetTempFileName();
        string config = Path.GetTempFileName();
        try
        {
            File.WriteAllText(lexicon, """{"\u4f60":"ni3","好":"hao3","你好":"ni2 hao3"}""");
            File.WriteAllText(config, """{"phoneme_id_map":{"^":[1],"_":[0],"$":[2],"n":[4,40],"i":[5],"2":[6]," ":[7],"h":[8],"a":[9],"o":[10],"3":[11]}}""");
            var frontend = new MandarinFrontend(lexicon, config);
            check(frontend.Phonemize("你好") == "ni2 hao3", "Source-generated Chinese lexicon phrase");
            check(frontend.Phonemize("你 好") == "ni2 hao3", "Source-generated escaped lexicon key and sandhi");
            check(frontend.Encode("你好").SequenceEqual(new[] { 1, 0, 4, 40, 0, 5, 0, 6, 0, 7, 0, 8, 0, 9, 0, 10, 0, 11, 0, 2 }), "Source-generated phoneme map with multi-ID symbols");
            check(frontend.Phonemize("你好", true) == "ni2 hao3", "Numeric tone lexicons keep their own convention");
            File.WriteAllText(lexicon, """{"你":"nˈi2","好":"χˈɑu2","五":"wˈu2","水":"s.wˈei2","果":"kˈuo2","一会儿":"invalid"}""");
            File.WriteAllText(config, """{"phoneme_id_map":{"ɜ":[1]}}""");
            var huayan = new MandarinFrontend(lexicon, config);
            check(huayan.Phonemize("你好。") == "nˈi2 χˈɑu2 .", "Legacy Huayan uses the original lexicon and stress");
            check(huayan.Phonemize("你好，水果！", true) == "niɜχˈɑu2,  s.weiɜkˈuo2!", "Huayan contextual tones, stress and punctuation");
            check(huayan.Phonemize("你，好", true) == "nˈi2,  χˈɑu2", "Punctuation stops tone sandhi");
            check(huayan.Phonemize("５５", true) == "wˈu2 wˈu2", "Phone digits keep their separate tones");
            check(huayan.Phonemize("一会儿", true) == "jiɜχˈuei5ər", "Huayan erhua stays within the word");
        }
        finally
        {
            File.Delete(lexicon);
            File.Delete(config);
        }
    }
    /// <summary>验证多音字短语、英文和标点的音素声调对齐，未收录文字不允许静默跳过。</summary>
    /// <param name="check">记录断言的回调。</param>
    private static void CheckMelo(Action<bool, string> check)
    {
        var directory = Directory.CreateTempSubdirectory("melo-test-");
        try
        {
            File.WriteAllText(Path.Combine(directory.FullName, "tokens.txt"),
                "_ 0\nh 1\nang 2\ny 3\nin 4\nx 5\na 6\n, 7\n. 8\n? 9\n! 10\n… 11\n- 12\n");
            File.WriteAllText(Path.Combine(directory.FullName, "lexicon.txt"),
                "银 y in 2 2\n行 x in 2 2\n银行 y in h ang 2 2 2 2\na a 8\n一 y 1\n");
            var frontend = new MeloFrontend(directory.FullName);
            var result = frontend.Encode("银行，A１。");
            check(result.Phones.SequenceEqual(new[] { 0, 3, 0, 4, 0, 1, 0, 2, 0, 7, 0, 6, 0, 3, 0, 8, 0 }), "Melo phrase precedence and blank insertion");
            check(result.Tones.SequenceEqual(new[] { 0, 2, 0, 2, 0, 2, 0, 2, 0, 0, 0, 8, 0, 1, 0, 0, 0 }), "Melo tones align with full-width digits and punctuation");
            foreach (string invalid in new[] { "银行甲", "，！" })
            {
                bool rejected = false;
                try
                {
                    frontend.Encode(invalid);
                }
                catch (ArgumentException)
                {
                    rejected = true;
                }
                check(rejected, "Melo rejects unknown or punctuation-only input");
            }
        }
        finally
        {
            directory.Delete(true);
        }
    }
}
