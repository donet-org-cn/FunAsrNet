# 版本记录

## 1.2.0

- 新增 RK3588 多核转写，支持配置 CPU 线程、NPU 核数、矩阵分片门槛和解码词表块数。保留默认 CPU 路径。
- 优化 RK3568 实时转写分段、ARM64 八帧计算及 MeloTTS 波形合成。网页示例增加多音色选择和 CPU、NPU、内存实时监控。
- [发布说明](doc/releases/1.2.0.md) · [RK3588 速度与负载](doc/benchmarks/20261213-rk3588/README.md) · [RK3568 实时转写](doc/rk3568-stream-scheduling.md)

## 1.1.0

- 新增可选的 RK3568 编码器后端、普通话候选层和原 Q8_0 解码器批量核验。CPU 仍是默认后端，模型、RKNN 和可选 ARM64 动态库独立部署。
- 优化 ARM64 SDOT 投影、注意力和华严合成卷积。x86 AVX-VNNI 加速单帧词表投影，布局转换后切换到 Vulkan 仍保留分组缩放的乘法顺序。
- 板上 6 秒示例的 HTTP 中位数从 4.195 秒降至 2.039 秒，快语组有 20/26 次超过 3 秒。[板端实测](doc/rk3568-decoder.md) · [本机 1.0.2 与 1.1.0 对照](doc/local-1.1.0.md) · [发布说明](doc/releases/1.1.0.md)

## 1.0.2

- 对可逐位还原的 FP32 解码权重采用无损紧凑存储，CPU AVX2 和 Vulkan 在计算前恢复完整 FP32 位模式。
- 优化 CPU 单帧 Q8_0 和 Vulkan Q8_0 投影，验证整数点积与各后端回退路径。
- 增补中英文 README、固定 C++ CPU 对照和 .NET 10/11 实测。原始权重 CPU/Vulkan 耗时下降，F16/Q8 CPU 的三段样本耗时增加 0.9%–2.3%。[发布说明](doc/releases/1.0.2.md)

## 1.0.1

首个公开 NuGet 正式版，发布 `FunAsrNet` 和 `FunAsrNet.Vulkan` 及调试符号。[发布说明](doc/releases/1.0.1.md)

## 2026-10-12 开发记录

- 补充 RTX 3060 上的原生 ORT CUDA 与 C++ 原计算图 CUDA 对照，明确公开当前 C# Vulkan 更慢的结果；历史表格不再使用“当前”标题。原始数据和适配/精度边界见 [GPU 对比](doc/gpu-native-comparison-20261012.md)。
- 新增 x64 AVX2/FMA 直接卷积和矩阵内核，优化广播、切片、填充、转置及归约。
- TTS 复用有界临时工作区，保留视图、返回结果和观察回调的数组生命期；AVX2 CPU 默认复用同步算子线程组。
- 修复 ARM64 线程组休眠边界的通知竞态，固定核心时也为 TTS 调用线程设置并恢复亲和性。
- Windows x64 和 RK3588 各正式测量 60 次。Windows 两种模型均提速约 3.07 倍；RK3588 相对旧托管部署，Huayan 提速 1.74 倍、AISHELL3 提速 1.55 倍。仍未追平原生 ORT；波形校验和两端 685,701 项数值回归通过，证据见 [TTS CPU 优化](doc/tts-cpu-optimization.md) 与 [ARM64 更新与实测](doc/rk3588-update-20261012.md)。

## 1.0.0 — 2026-10-11

独立公开版首次整理。展示名称 FunASR.NET，项目、命名空间及程序集 FunAsrNet，全套中文说明。

- 保留 .NET 10 纯 C# F16/Q8_0 ASR、FSMN VAD、中文 VITS、电话音频与队列实现。
- 保留可选 Vulkan FP32/Q8_0 后端，默认服务使用托管 CPU。
- 包含实时录音、上传 WAV、TTS 三个 Demo 与可搜索发音人列表。
- 公开历史原版对照的原始数值、散列、计时边界及限制，保留不利结果。
- 新的 Windows/Linux 无模型 CI 配置，运行方法与本次本地验证见 doc/。

本次未改推理算法，未重新完成历史全部性能实验，也未宣称 TTS 已追平原生实现。
