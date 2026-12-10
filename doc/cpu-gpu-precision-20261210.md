# 无损权重存储与 ASR 推理性能（2026-12-10）

## 完整转写实测

表中为秒数中位数。百分比按完整调用耗时计算，负值表示该样本新版耗时增加。

| 后端与权重 | 输入时长 | 优化前 | 优化后 | 耗时减少 |
|---|---:|---:|---:|---:|
| CPU 原始权重 | 4.52 秒 | 1.5014 | 1.0032 | 33.2% |
| CPU 原始权重 | 7.92 秒 | 2.2339 | 1.4074 | 37.0% |
| CPU 原始权重 | 20.00 秒 | 10.3646 | 5.7450 | 44.6% |
| Vulkan 原始权重 | 4.52 秒 | 0.3240 | 0.2899 | 10.5% |
| Vulkan 原始权重 | 7.92 秒 | 0.4196 | 0.3713 | 11.5% |
| Vulkan 原始权重 | 20.00 秒 | 1.4736 | 1.2028 | 18.4% |
| CPU F16/Q8 | 4.52 秒 | 0.5607 | 0.5705 | -1.7% |
| CPU F16/Q8 | 7.92 秒 | 0.8243 | 0.8435 | -2.3% |
| CPU F16/Q8 | 20.00 秒 | 3.4986 | 3.5310 | -0.9% |
| Vulkan F16/Q8 | 4.52 秒 | 0.2780 | 0.2628 | 5.5% |
| Vulkan F16/Q8 | 7.92 秒 | 0.3511 | 0.3362 | 4.3% |
| Vulkan F16/Q8 | 20.00 秒 | 1.1794 | 1.0685 | 9.4% |

原始权重的主要收益来自逐 token 解码。20 秒音频的 CPU 生成阶段从 9.459 降到 4.825 秒，Vulkan 从 0.999 降到 0.715 秒。CPU 预填充阶段因逐层展开权重，从 0.236 增至 0.333 秒。F16/Q8 的 CPU 完整转写在三段音频上分别慢 1.7%、2.3% 和 0.9%。

每格的 8 次耗时、分阶段中位数、模型、输入和程序集的 SHA-256 均可查阅。加载阶段受操作系统文件缓存影响，两个进程的首句分别是 4.52 秒和 20 秒输入。[统计与散列](benchmarks/20261210-precision/summary.json) · [逐次记录](benchmarks/20261210-precision/runs.jsonl)

## 原始权重内存与冷启动

下表的托管堆由独立进程在完整垃圾收集后读取，峰值工作集在刷新系统进程统计后读取。字节数按 GiB 换算。GPU 缓存列只计后端的驻留权重缓冲。

| 测量项 | 优化前 | 优化后 |
|---|---:|---:|
| CPU 加载后的托管堆 | 3.76 GiB | 2.65 GiB |
| CPU 首句后的托管堆 | 3.77 GiB | 2.69 GiB |
| CPU 截至首句的进程峰值工作集 | 3.77 GiB | 2.68 GiB |
| Vulkan 加载后的托管堆 | 3.76 GiB | 2.65 GiB |
| Vulkan 首句后的托管堆 | 3.82 GiB | 2.69 GiB |
| Vulkan 截至首句的进程峰值工作集 | 4.54 GiB | 3.10 GiB |
| Vulkan 权重缓存 | 3.09 GiB | 1.98 GiB |

CPU 原始模型加载的两次中位数为 1.629 → 1.547 秒。加载后第一次处理 4.52 秒输入为 1.777 → 1.105 秒，另一个进程第一次处理 20 秒输入为 10.280 → 6.224 秒。

Vulkan 原始模型加载的两次中位数为 1.843 → 1.614 秒。加载后第一次处理 4.52 秒输入为 3.273 → 2.541 秒，另一个进程第一次处理 20 秒输入为 4.398 → 3.203 秒。

## 固定 C++ CPU 对照

Fun-ASR `0339018ba74a7defa3b6b6a96718d17b816be77b` 和 llama.cpp `8086439a4cea94c71a5dfb8fe4ad1546aebd640f`，MSVC 19.44.35230，AVX2、FMA、F16C、AVX-VNNI、OpenMP。通过仓库的 `NativeAsrCpuFixture` 构建。双方使用相同 F16/Q8、亲和性、线程数、128 token 上限及音频，关闭提示词缓存。每段按 C++、C#、C#、C++ 的进程顺序测量，每进程一次预热、三次正式调用。

| 输入 | FunAsrNet CPU | C++ CPU | C# 耗时减少 | 文本逐字相同 |
|---|---:|---:|---:|---|
| 4.52 秒 | 0.5579 | 0.7091 | 21.3% | 是 |
| 7.92 秒 | 0.8469 | 1.0380 | 18.4% | 是 |
| 20.00 秒 | 3.6056 | 3.9120 | 7.8% | 是 |

两端程序有各自的推理实现，相同输入的实际转写和全部 36 次正式计时均已保存。[C++ 与 C# 实测](benchmarks/20261210-precision/cpp-cpu.json)

## .NET 运行时对照

同一套新版 Release 程序集在 .NET 10.0.15 和 11.0.0 上转写 7.92 秒输入。按 10、11、11、10 的进程顺序，每格 6 次正式调用。四个组合下两个运行时的转写文本和 token 数均一致。

| 配置 | .NET 10 | .NET 11 | .NET 11 耗时减少 |
|---|---:|---:|---:|
| CPU 原始权重 | 1.4099 | 1.3892 | 1.5% |
| Vulkan 原始权重 | 0.3888 | 0.3927 | -1.0% |
| CPU F16/Q8 | 0.8375 | 0.8467 | -1.1% |
| Vulkan F16/Q8 | 0.3433 | 0.3656 | -6.5% |

这组运行时测试固定一段音频，适用范围为本机和所测模型。[运行时逐次结果](benchmarks/20261210-precision/runtimes.json)

## 权重与计算精度

原始权重配置使用官方 `model.pt` 导出的 FP32 GGUF。部分解码矩阵来自 BF16，展开后每个 FP32 值的低 16 位都是零。加载器按位检查整个矩阵，只有全部满足条件才存储高 16 位。遇到任意一个低位非零的值，就按原样保留整个 FP32 矩阵。检查覆盖符号位、次正规数和 NaN 位模式。公开的 `Weight.Values` 仍返回共享、可修改的 FP32 数组，读取单行只需展开该行。

AVX2 解码内核在寄存器中还原原值，沿用四行 FP32 点积的乘法、加法及归约顺序。预填充按层借用临时缓冲，复用已有批量 FP32 内核。Vulkan 可将两个高半字存入一个 32 位字，单帧、批量和通用着色器都在乘加前还原 FP32 位模式。混合分组使用完整 FP32，GPU 的融合乘加次序及原有 F16 KV 缓存规则保持一致。

官方 F16 编码器搭配 Q8_0 解码器的配置保留原始量化字节和每 32 项的缩放因子。CPU 单帧 AVX-VNNI 在输入块上共享无符号点积的偏移修正，有符号块和及修正量都在 FP32 可精确表示的整数范围内。Vulkan 用对齐向量读取每个 Q8 块，保持原有整数点积与逐块浮点累加顺序。AVX2、无 VNNI、无硬件 intrinsic 和 Vulkan 无整数点积各自有回退路径。

## 逐位精度对照

固定基线为 `eba6b3b82fa63a15d7e3b5cd54e9a3e982a41996`。在相同后端、权重、运行时和提示词配置下，比较旧版与新版的特征、编码器与适配器输出、解码器首层快照及每一步完整词表分数。比较覆盖每个 FP32 值的原始字节、选出的 token（含 EOS）和最终文本。

| 运行时 | 提示词缓存 | 音频 | 权重与后端组合 | 新旧对照数 |
|---|---|---:|---:|---:|
| .NET 10.0.15 | 关闭 | 3 | 4 | 12 |
| .NET 11.0.0 | 开启，同一模型连续转写两段 | 2 | 4 | 8 |

20 组对照的 544 个张量快照逐位一致，共 74,990,144 个浮点值，含 428 份完整词表分数。各组的 token 序列与文本也一致。以上结论针对这组输入和各自后端。大规模语料 CER/WER 需要带标注的独立评测集。[逐组文本与 token](benchmarks/20261210-precision/accuracy.json) · [逐张量名称、长度和字节散列](benchmarks/20261210-precision/trace-hashes.jsonl)

独立算子测试遍历可无损存储的全部 65,536 种高半字位模式，并验证矩阵开头、中间、末尾出现非零低位时的 FP32 回退。其他用例覆盖并发读取公开数组、单行读取、单帧与预填充的尾部、GPU 缓存重新上传、专用与通用着色器、偏置和混合权重分组。CPU 默认、.NET 11 和无 AVX-VNNI 各通过 9,554,678 项，禁用硬件 intrinsic 通过 9,179,916 项。RTX 3060 默认、.NET 11、禁用整数点积各通过 1,492,288 项。13 种 SPIR-V 用 glslang 16.6.0 重新编译，均与内嵌字节一致。

## 输入与复现

测试机为 Windows x64、i7-12700、RTX 3060 12 GiB，驱动 610.88。新旧实现对照使用相同的 .NET 10.0.15 运行时和 Release 配置，4 个线程、亲和性 `0x55`、最多 128 token、关闭固定提示词缓存。GPU 权重缓存上限为 4 GiB。加载时间另记，热态计完整 `Transcribe`，包括特征、编码、解码、主机与设备之间的传输及同步。

每个权重、后端组合按旧、新、新、旧启动四个独立进程。每个进程对三段音频各预热一次、各正式测四次，轮换音频顺序并在第二对进程镜像起始顺序。每版每格 8 次，合计 192 次正式调用和 48 次预热。所有正式样本参与中位数。精度跟踪、内存测量及 C++ 复核单独运行。

- `asr_example`（4.5226875 秒）和 `asr_example_hotword`（7.9249375 秒）取自模型仓库 `example/` 下的同名 WAV。[公开音频来源](https://modelscope.cn/models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch)
- `speech-20s` 为 `example/vad_example.wav` 起始 320,000 个采样点。三份输入均为 16 kHz 单声道，将原始有符号 PCM16 除以 32768，写成小端 FP32。[长音频来源](https://modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch)
- 官方 F16/Q8 GGUF 使用修订 `51dcf4922439c10e0c2e59bc99be8a343d2fe71f`。原始 checkpoint 使用修订 `db823224e5c2510001b4a3d3ed97f430bd52ac88`，由仓库内 `tools/ExportOriginalAsr.py` 配合上述 GGUF 模板无损导出。[GGUF 权重](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-GGUF) · [原始权重](https://modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512)

复现目录位于仓库 `artifacts/` 下。将两个版本的 Release 核心与 Vulkan 程序集分别放在 `before/` 和 `after/`，同一份测试入口与其运行时配置复制到两边。`weights/` 放官方 GGUF，`original/` 放原始权重导出结果，`samples/` 放上述三个 `.f32` 文件。使用归档的测试入口作为 `runner/Program.cs`，对应工程模板作为 `runner/Runner.csproj`，在仓库内构建以继承相同运行时选项。[测试入口](benchmarks/20261210-precision/Runner.cs.txt) · [工程模板](benchmarks/20261210-precision/Runner.csproj.txt) · [内存探针](benchmarks/20261210-precision/Memory.cs.txt)

工作区的构建使用已安装的 10.0.204 SDK 和 .NET 10.0.15 运行时。本机的 .NET 10 SDK 早于 `global.json` 指定的 10.0.300，因此直接调用 SDK 的构建入口，并对 `src`、`tools`、`tests` 目录验证空白格式。Release 解决方案构建为零警告、零错误。

```powershell
$root = 'artifacts/precision-20261210'
dotnet "$root/after/Runner.dll" $root original gpu bench 4 asr_example asr_example_hotword speech-20s
dotnet "$root/after/Runner.dll" $root original gpu trace 0 asr_example asr_example_hotword speech-20s
dotnet --fx-version 11.0.0 "$root/after/Runner.dll" $root original gpu trace-cache 0 asr_example asr_example_hotword
```
