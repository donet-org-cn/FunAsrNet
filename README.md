# FunAsrNet

简体中文 · [English](README.en.md) · .NET 10+ · [发布说明](doc/releases/1.2.0.md) · [Apache-2.0](LICENSE)

**在 .NET 应用中使用普通话识别、中文语音合成和电话音频处理，默认推理由纯 C# 完成。**

FunAsrNet 是基于固定 [QwenAudio/Fun-ASR](https://github.com/QwenAudio/Fun-ASR) 架构的独立社区实现，提供 CPU SIMD、可选 Vulkan GPU 后端、C# API、CLI 和 ASP.NET Core 示例。适合希望将已验证语音模型直接集成到 .NET 服务，并能查看、调试和调整推理代码的开发者。

当前范围是指定的 Fun-ASR、FSMN VAD 和中文 VITS 模型；项目不是官方 FunASR SDK，也不覆盖整个 FunASR 工具箱或任意 ONNX 模型。

## 功能

| 功能 | 当前支持 |
|---|---|
| 语音识别 | WAV/PCM 普通话转写；固定 F16/FP32 编码器与 Qwen3 Q8_0/FP32 解码器 |
| 实时展示 | WebSocket、VAD 切句、滑动窗口预览、结果修订和过期预览取消 |
| 中文语音合成 | 华严、可选 44.1 kHz MeloTTS 中英女声、AISHELL3 174 位发音人。支持语速、音量、采样率和格式 |
| 电话音频 | PCM16、G.711 PCMA/PCMU、重采样，可接入自有 SIP/PJSIP 媒体层 |
| CPU 加速 | x64 AVX2/FMA/AVX-VNNI、ARM64 NEON/SDOT，以及不支持对应指令时的回退 |
| 可选 GPU | Vulkan FP32 矩阵、卷积和长序列注意力，保留原 Q8_0 投影；按形状和设备特性选择内核 |
| RK3568 / RK3588（可选） | 使用 RKNN 2.3.2 运行编码器投影和可选的普通话候选层。Q8_0 解码词表可在 NPU 和 ARM64 SDOT 间按块分工，保留完整词表。RK3588 支持多核调度。[两款板卡的配置与实测](doc/rockchip-asr-npu.md) · [RK3568 网页转写负载和停录延迟](doc/rk3568-stream-scheduling.md) · [解码与快语](doc/rk3568-decoder.md) · [识别与合成](doc/rk3568-speech.md) · [精度](doc/rk3568-npu.md) |
| 服务与示例 | HTTP/WebSocket 接口、麦克风连续转写、长 WAV 分段回传、TTS 播放与下载 |
| 会话管理 | 只读权重共享、独立会话工作区、有界队列、配额、取消和池缓冲 |

## 优势与限制

| 维度 | 优势 | 当前限制 |
|---|---|---|
| .NET 集成 | CPU 模型读取、特征、算子和解码均为 C#，核心包没有原生推理引擎依赖 | 模型与发音资产单独准备；Vulkan 需要系统 GPU 驱动 |
| 可维护性 | 推理路径、内存布局、SIMD 和着色器源码可直接检查和修改 | 支持固定模型及必要算子子集，模型覆盖面有限 |
| 性能 | 已优化矩阵、特征、解码、权重加载、分组投影与缓冲复用 | 最近同批 GPU/TTS 原版对照仍有差距；首次请求、长语料与多路负载需单独测量 |
| 精度 | 支持 BF16/FP32 原始权重无损展开为 FP32 GGUF；性能对照保持权重量化级别 | 沿用 F16 KV 缓存；GPU 浮点归约不保证与 CPU 逐位相同；FP32 权重占用更多内存 |
| 实时与电话集成 | 提供 VAD、预览、队列及音频编解码接口 | 实时识别基于切句与重新编码；未实现逐帧增量编码、SIP 信令、RTP 抖动缓冲或 AEC |
| 平台与语言 | Windows x64、Linux ARM64、RK3568 和 RK3588 NPU 有实机记录 | 普通话是当前验证范围，其他语言、macOS 和其他加速设备需独立验收 |

TTS 暂无独立音高、情绪或声音克隆接口。多音字、人名、真实通话准确率和持续并发容量需要用业务语料验收。一个模型实例须串行调用；增加会话数量不代表吞吐线性增加。

## 快速开始

### 安装与模型

安装核心包 [FunAsrNet](https://www.nuget.org/packages/FunAsrNet/1.2.0)，使用 GPU 时再安装 [FunAsrNet.Vulkan](https://www.nuget.org/packages/FunAsrNet.Vulkan/1.2.0)。

```shell
dotnet add package FunAsrNet --version 1.2.0
```

最低运行时为 .NET 10，已做 .NET 11 正确性回归。**模型不包含在 NuGet 包内。** 按[模型清单与 SHA-256](doc/models.md)准备权重和资产；原始权重导出见[精度与转换说明](doc/cpu-gpu-original-20261111.md)。

### 语音识别

```csharp
using FunAsrNet;

var asr = new FunAsr(
    "models/funasr-encoder-f16.gguf",
    "models/qwen3-0.6b-q8_0.gguf",
    threads: 4);
var (samples, rate) = AudioFile.ReadWave("input.wav");
var result = asr.Transcribe(
    AudioFile.Resample(samples, rate, 16000),
    maxTokens: 128);
Console.WriteLine(result.Text);
```

### 启用 GPU

安装扩展包，并在首次推理前为上面的实例设置后端：

```shell
dotnet add package FunAsrNet.Vulkan --version 1.2.0
```

```csharp
using FunAsrNet.Vulkan;

using var gpu = new VulkanFloatBackend();
asr.FloatBackend = gpu;
```

所有使用该后端的推理须在它释放前完成。GPU 只承接部分算子，剩余计算仍在 CPU；当前 Web 服务默认使用 CPU，尚无服务端 GPU 配置开关。

### 中文语音合成

```csharp
var tts = new MandarinTts(
    "models/zh_CN-huayan-medium.onnx",
    "assets/mandarin-lexicon.json",
    threads: 4);
var speech = tts.Synthesize("您好，欢迎致电。", speed: 1, seed: 1);
AudioFile.WriteWave("speech.wav", speech, tts.NativeSampleRate);
```

三套模型装齐后，示例页可以直接试听六个声音，也可以搜索 174 位 AISHELL3 普通话发音人。[TTS 文档](doc/tts.md) 介绍了模型配置、输出格式和参数。

纯 CPU 运行无需 RKNN。RK3568 上可设置 `Speech__AsrBackend=rk3568-fp16` 和 `Speech__MeloNpu=true`，在网页切换 MeloTTS 的 NPU 波形加速与 CPU 原精度。加速使用原始 ONNX 和板端 `librknnrt.so`，无需转换为 `.rknn`。接口客户端通过 `"useNpu":true` 启用加速。[长录音停录等待与字错率](doc/rk3568-live.md) · [多音色实测与 CPU、NPU 负载](doc/rk3568-voices.md)

## 1.2.0 板端实测

在 RK3588 上转写 6 秒样例，4 线程纯 CPU 耗时中位数为 0.904 秒。使用 2 个 CPU 线程和 3 核 NPU 时，两批中位数为 1.249 秒和 1.391 秒，进程占整机 CPU 约 18%。[速度与负载](doc/benchmarks/20261213-rk3588/README.md)

在 RK3568 上实时回放 70.47 秒讲课录音，三轮停录等待中位数为 2.170 秒。[网页转写与精度](doc/rk3568-stream-scheduling.md) · [多音色与合成耗时](doc/rk3568-voices.md)

## 1.1.0 性能实测

在 RK3568 上使用可选普通话候选层，6 秒录音的完整 HTTP 中位数从上次部署的 4.195 秒降至 2.039 秒。短句组 25/25 次低于 3 秒，连续语音扩展组为 6/26 次。输入时长相近，生成的词元数量和候选命中率仍会影响延迟。[板端条件与精度](doc/rk3568-decoder.md)

同一段录音在 i7-12700 上的 HTTP 中位数为 0.542 秒，RTX 3060 上直接调用 Vulkan 转写为 0.211 秒。[与 1.0.2 的本机对照、语音合成和逐位检查](doc/local-1.1.0.md)

## 与原版的性能对比

以下为同机、同批、预热后测量，单位秒、中位数，**越小越快**。完整条件和所有慢样本均保留在报告中，不能跨日期拼接速度比。

### C++ CPU 同批复核（2026-12-10）

i7-12700，四线程，官方 F16 编码器和 Q8_0 解码器，关闭提示词缓存。每格为 6 次完整转写的中位数。

| 输入 | FunAsrNet CPU | 原版 C++ CPU |
|---|---:|---:|
| 4.52 秒普通话 | 0.558 | 0.709 |
| 7.92 秒普通话 | 0.847 | 1.038 |
| 20 秒普通话 | 3.606 | 3.912 |

三段音频的转写文本逐字一致。12 月 10 日的源码构建比固定 C++ CPU 参考耗时少 7.8%–21.3%，适用范围为这台机器和这三段输入。[同批 C++ 测量](doc/benchmarks/20261210-precision/cpp-cpu.json) · [此前 6 秒及 24 秒对照](doc/cpu-gpu-original-20261111.md)

### 最近完整 CPU/GPU 原版对照快照：2026-10-12

i7-12700、RTX 3060、四线程，每格 10 次正式调用。ASR 为完整转写；TTS 为相同音素输入的模型执行，排除文本前端、播放与重采样：

| 项目 | FunAsrNet CPU | 原版 CPU | FunAsrNet Vulkan | 原版 GPU |
|---|---:|---:|---:|---:|
| ASR 6 秒原始 PCM | 0.670 | 0.730 | 0.346 | 0.098 |
| ASR 28 秒重复样本 | 2.881 | 3.039 | 1.344 | 0.263 |
| TTS Huayan 0 号 | 0.141 | 0.108 | 0.154 | 0.028 |
| TTS AISHELL3 50 号 | 0.067 | 0.046 | 0.087 | 0.026 |

ASR 原版为固定 C++ CPU / 原计算图 CUDA 适配，TTS 原版为同模型 ONNX Runtime CPU / CUDA。GPU 时间包含传输与同步；ASR CUDA 的内部计算精度可能与 Vulkan FP32 不同。**该快照中 Vulkan 与 TTS 尚未追平原生后端，TTS 的 Vulkan 也慢于自身 CPU。** 初始化、首次请求、精度范围和完整数据见[同轮报告](doc/gpu-round7-20261012.md)。

### 1.0.2 的原始权重性能（2026-12-10）

在 4.52、7.92、20 秒三段普通话上，原始权重的 CPU 转写耗时比此前实现少 **33.2%–44.6%**，RTX 3060 Vulkan 少 **10.5%–18.4%**。20 秒输入分别从 10.365 降至 5.745 秒、从 1.474 降至 1.203 秒，Vulkan 权重缓存从 3.09 降至 1.98 GiB。官方 F16/Q8 配置的 Vulkan 耗时减少 4.3%–9.4%，CPU 增加 0.9%–2.3%。

在相同权重与后端下，20 组精度对照的转写、token 序列和 544 个张量快照逐位一致，包含每个解码步骤的完整词表分数。[完整报告与测量条件](doc/cpu-gpu-precision-20261210.md)

### 1.0.1 的性能记录

2026-11-11 的 24 秒样本中，CPU F16/Q8 和原始权重路径分别为 **2.406 / 6.460 秒**，GPU 扩大样本复核分别为 **0.865 / 0.980 秒**。相对该轮各自对照，CPU 耗时观察值减少约 4.0% / 8.4%，GPU 减少约 7.3% / 10.8%。

CPU 每格 6 次，GPU 每格 16 次交替复核，4 GiB 权重缓存，GPU 基准进程使用 AboveNormal 优先级。普通桌面批次有反向波动，Q8 短句基本持平。320 次正式模型调用中，同一输入文本和 token 数一致。原生 CUDA 与 TTS 完整模型的对照见 10 月记录。[11 月优化报告](doc/cpu-gpu-round2-20261111.md)

全部历史记录、加载与首次请求、ARM64、Native AOT 和原始证据统一见[性能索引](doc/performance.md)。

## 从源码运行

源码构建遵循 global.json，需要 .NET 10 SDK 10.0.300 或同主版本内符合回退规则的更新 SDK：

```shell
dotnet build FunAsrNet.sln -c Release
dotnet run --project tests/FunAsrNet.Checks -c Release --no-build
dotnet run --project tools/FunAsrNet.CodeStyle -c Release --no-build -- .
```

准备模型后启动浏览器 Demo：

```shell
dotnet run --project src/FunAsrNet.Server -c Release -- --urls http://localhost:18080 --models models --lexicon assets/mandarin-lexicon.json --threads 4
```

打开 http://localhost:18080。远程麦克风访问需 HTTPS；部署与证书配置见[部署文档](doc/deployment.md)。也可使用 [CLI](src/FunAsrNet.Cli) 进行离线转写与合成。

## 文档与许可

| 主题 | 文档 |
|---|---|
| 模型与精度 | [模型清单](doc/models.md) · [原始权重](doc/cpu-gpu-original-20261111.md) |
| 使用与部署 | [HTTP/WebSocket 与 PJSIP](doc/api.md) · [TTS](doc/tts.md) · [部署与 HTTPS](doc/deployment.md) |
| 实现与容量 | [架构](doc/architecture.md) · [并发与内存](doc/concurrency-and-memory.md) |
| 性能与开发 | [测量与证据](doc/performance.md) · [代码规范](doc/development.md) · [NuGet/Release 流程](doc/releases.md) |

代码采用 [Apache-2.0](LICENSE)。模型与发音资产按各自上游许可使用；Huayan 训练数据许可为 Unknown，AISHELL3 归档没有独立模型 LICENSE，本项目不对这些资产重新授权。来源和 Vulkan 绑定许可见[第三方说明](THIRD_PARTY_NOTICES.md)。
