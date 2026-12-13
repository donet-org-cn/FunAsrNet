# 固定模型文件

模型文件单独存放在仓库根目录 `models/`。从发布方下载下表中的 F16 编码器、Q8_0 解码器和 FSMN VAD，并核对 SHA-256。本次 RK3568 部署使用了表中全部三份 GGUF。[Fun-ASR-Nano-GGUF](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-GGUF) · [FSMN-VAD-GGUF](https://huggingface.co/FunAudioLLM/fsmn-vad-GGUF)

| 文件 | 字节数 | 用途 |
|---|---:|---|
| `funasr-encoder-f16.gguf` | 469331008 | Fun-ASR 编码器，F16 源权重 |
| `qwen3-0.6b-q8_0.gguf` | 804753280 | Qwen3 解码器，Q8_0 |
| `fsmn-vad.gguf` | 1720512 | FSMN 语音活动检测 |
| `zh_CN-huayan-medium.onnx` | 63201423 | 单发音人中文 VITS 合成 |
| `zh_CN-huayan-medium.onnx.json` | 4822 | 音素 ID 表及模型配置 |
| `MODEL_CARD` | 276 | 合成模型的来源说明 |

SHA-256：

```text
f92f91d01a24fbed6c863495b2ee8c6a6788144a02858b75743f0946668de8a2  funasr-encoder-f16.gguf
819f385dc0e035dccc3d9e7edaf6b7b044b8ba7ace63cbcbf84c7e397eecbf27  qwen3-0.6b-q8_0.gguf
1270f2559c495f4e7b6e739541151027d360761a3fda43fc147034f5719f5479  fsmn-vad.gguf
04234ec24907e9efa7e153669e07d4e0cf6d260adc005323aa929386dae53f86  zh_CN-huayan-medium.onnx
d521dc45504a8ccc99e325822b35946dd701840bfb07e3dbb31a40929ed6a82b  zh_CN-huayan-medium.onnx.json
25d7d8f7a03e9382e629c5c4f074176e7ca84e08be12a873022e91fcac98c2c7  MODEL_CARD
```

仓库内发音词典 `assets/mandarin-lexicon.json` 为 459108 字节，SHA-256 为 `646fbddd901e016d27a500b9cd1c11a9466a03a0d1871fd541d4ed9b0397002d`。它是发音数据，不是执行依赖；来源与局限见同目录的 `lexicon-provenance.json`。

Huayan 的 JSON 配置和模型卡取自 piper-voices。与上表散列匹配的 ONNX 可从 sherpa-onnx 维护者的 Huayan 镜像获取。RK3568 部署时已逐个校验这三个文件。[Piper 配置与模型卡](https://huggingface.co/rhasspy/piper-voices/tree/main/zh/zh_CN/huayan/medium) · [固定 Huayan ONNX](https://huggingface.co/csukuangfj/vits-piper-zh_CN-huayan-medium/blob/main/zh_CN-huayan-medium.onnx)

核心架构来自 QwenAudio/Fun-ASR；GGUF/Qwen3 布局、ONNX 算子子集和发音资产来源见 [第三方说明](../THIRD_PARTY_NOTICES.md)。Huayan 原模型卡的训练数据许可字段为 Unknown；本仓库没有修改该声明或将模型许可重新解释为代码许可。

## 可选 RK3568 普通话候选层

板上使用的 `mandarin.fad` 由 [导出脚本](../deploy/rk3568/export_draft.py) 从本地 [SenseVoiceSmall](https://modelscope.cn/models/iic/SenseVoiceSmall) 提取，大小为 10,421,548 字节。候选只影响解码时的推测输入，最终词元仍由上面的原始模型决定。文件独立部署，详见[解码复测步骤](rk3568-decoder.md)。

```text
833ca2dcfdf8ec91bd4f31cfac36d6124e0c459074d5e909aec9cabe6204a3ea  model.pt
a2594fc1474e78973149cba8cd1f603ebed8c39c7decb470631f66e70ce58e97  tokens.json
ac582b1bbdcf235b52f9e0a0ff825d1fe310a7322494f94538a554d6148c42b3  mandarin.fad
```

## 可选 MeloTTS 中英女声

服务支持 [sherpa-onnx 的 MeloTTS 中英模型](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html) 的固定导出。用[模型归档](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-melo-tts-zh_en.tar.bz2) 中的 `model.onnx`、`tokens.txt`、`lexicon.txt` 和 `LICENSE` 创建 `models/melo/`，重启服务后查看 `GET /tts/voices` 中的 `melo-zh`。不要覆盖华严模型。无需安装 Python、ONNX Runtime 或 sherpa-onnx。模型、词典及上游许可证不随 NuGet 分发。

```text
bf30582eb1b012250a35b1a4a80e7dfbcf8485e7bb9de0d95efbbeef0e4ad86d  melo/model.onnx
7236884b02435ac5d10cf69b4be40a61b45aa676b5300f0e412f185748fee528  melo/lexicon.txt
d18664a7e12bd7ea1022ddaf951e534e136815016c5a809d6b64156bffb4369d  melo/tokens.txt
```

## 可选 AISHELL3 多发音人模型

以下四个文件放在 `models/aishell3/`。缺少可选模型时不会列出对应音色。模型存在但配套文件缺失时会报告启动错误。

来源：[k2-fsa 官方模型说明](https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/vits.html#vits-icefall-zh-aishell3-chinese-174-speakers)。[下载固定名称归档](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-icefall-zh-aishell3.tar.bz2)。归档解压时仅取 `model.onnx`、`lexicon.txt`、`tokens.txt`、`speakers.txt`，放在模型根目录的 `aishell3` 子目录；不需要 `.fst/.far` 或任何上游运行库。模型约 29 MiB，174 位发音人共享同一份权重。

SHA-256（本次实测版本）：

```text
5511d651b7840c0a93a6bbfd4afd070a2c7f39ca1ec3ff2ecd73191519bbb852  aishell3/model.onnx
ab2e61d357551e7b24ddd965d924aca784c20165ff58c150794e539c6b5e9e35  aishell3/lexicon.txt
50b45a7b7de1752fd3c7b4755661c285f1547f59186eca2281089a81307ad953  aishell3/tokens.txt
50a825fc9a89172eee04a4d68869d933d0eca0d847f3b6fcffff9514cc72442d  aishell3/speakers.txt
```

模型声明 `n_speakers=174`、`sample_rate=8000`、`language=Chinese`。输入为 `tokens`、`tokens_lens`、`noise_scale`、`alpha`、`noise_scale_dur`、`speaker`；其中 `alpha=1/speed`，`speaker` 为 0–173。不将 Huayan 的 IPA 词典用于此模型。部署时应同时核对四个文件，保证编号对应正确的音素和匿名发音人。

离线检查和生成示例：

```text
dotnet run --project src/FunAsrNet.Cli -c Release -- inspect-onnx models/aishell3/model.onnx
dotnet run --project src/FunAsrNet.Cli -c Release -- tts --model models/aishell3/model.onnx --lexicon models/aishell3/lexicon.txt --tokens models/aishell3/tokens.txt --speaker 50 --text 您好，欢迎致电。 --rate 8000 --out speech.wav
```
