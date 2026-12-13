# RK3568、RK3588 转写分配与实测

2026-12-12 · Linux ARM64 · .NET 10 · [逐次数据和完整词表校验值](benchmarks/20261212-rk3568/dual-npu-results.json) · [测试音频](../src/FunAsrNet.Server/wwwroot/sample.wav)

## 如何选配置

- **RK3568** 只有一个 NPU 核心。[网页实时配置](../deploy/rk3568/asr-npu.env) 使用最多 3 个转写算子线程，普通话候选核验期间按积压在 21 块和 10 块词表之间切换。合成线程独立，测试服务保留 4 个。[实时回放和精度核对](rk3568-stream-scheduling.md) 包含停录耗时、服务 CPU 与驱动 NPU 读数。设备可用内存较少时，可将词表块数改回 2。
- **RK3588** [示例配置](../deploy/rk3588/asr-npu.env) 用 3 核 NPU、2 个转写 CPU 线程和 6 块词表。6 秒样例相对 4 线程纯 CPU 节约约 49% 的 CPU 时间，耗时增加 0.366 秒。希望降低词表传输开销时可改成 2 块。追求本样例最低延迟时，纯 CPU 的中位耗时最短。
- 以上两个配置都保留原模型。开启 `-fp16` 会把编码器激活舍入到 FP16，CPU 参考路径保留 FP32 激活。对数值一致性要求严格时，先在目标语料上验证。两款板卡均未改变系统驱动、时钟策略和持久化调度配置。

### 参数

这些是进程启动参数。重启语音服务后查看 `/health`。服务默认使用 CPU，启用设备后词表卸载默认为 0。

| 服务环境变量 | CLI 参数 | 含义 |
| --- | --- | --- |
| `Speech__AsrBackend` | `--rk3568-fp16` 或 `--rk3588-fp16` | 选择板型。服务取值去掉开头两个短横线。省略 `-fp16` 启用双分量补偿。CLI 不选择设备时走 CPU |
| `Speech__AsrThreads` | `--threads` | 1–64，服务省略时沿用 `Speech__Threads`。控制转写 CPU 算子，进程还会有设备工作线程 |
| `Speech__NpuCores` | `--npu-cores` | RK3568 仅 1，RK3588 可选 1、2、3，省略时取芯片上限 |
| `Speech__NpuSplitMinChannels` | `--npu-split-min` | RK3588 输出宽度达到此值才拆成多核任务，0–4096，默认 1536。小矩阵由单核执行 |
| `Speech__NpuVocabBlocks` | `--npu-vocab-blocks` | 0–37，每块 4096 个输出词元，常驻权重每块额外约 4 MiB。实时调度将此值作为上限。增大时也会增加分组回读和同步 |
| `FUNASRNET_Q8_EIGHT` | 环境变量 | 设为 1 并使用含 `fun_q8_eight` 的 ARM64 内核启用八帧计算。检查 `/health` 中的 `q8Eight`，旧动态库保留四帧路径 |

编码器与适配器的大矩阵使用 NPU。RK3588 采用独立的单核矩阵上下文，并行计算不重叠的输出通道，每个点积保留全部输入项。满足形状约束时直接将前馈层的分片输出加偏置、做 ReLU、写入下一层的半精度缓冲。小于 8 帧或硬件不支持的投影回到 CPU。

解码对固定的 1024 输入、151936 输出 Q8_0 词表，在 1–13 个位置的核验批次中，把前若干块整数点积交给 NPU。其余通道同时使用 ARM64 SDOT。NPU 按原始 32 个元素的分组计算 INT32 部分和，CPU 按原顺序应用缩放并做 FP32 融合乘加。全部词元仍参与贪心选择。2 块为 8192 个词元，6 块为 24576 个，分别约占词表的 5.39% 和 16.18%。这个比例只描述词表的输出宽度。声学特征、注意力、归一化、解码器其他层和核验调度仍需 CPU。

## RK3588 进程内对照

另见 [2026-12-13 的三核负载与解码测试](benchmarks/20261213-rk3588/README.md)。这次保留其他业务，分别比较 0、6、21、37 块词表，以及对小矩阵启用三核分片的效果。下表为 12 月 12 日暂停主要业务时的结果。

RK3588 EVB1，8 核，Linux 5.10.110，RKNPU 0.8.2。隔离测试容器限制在 CPU 4–7 号大核，未固定单个线程。暂停主要业务后，语音推理前的 4 秒整机 CPU 约为 5%。保留操作系统、数据库、消息队列和管理服务。各配置顺序执行，单独预热一次，分别检查 6、4、2 秒的词表分数，再用 6 秒样例连续测 5 次。各列独立取中位数。计时仅覆盖 `Transcribe`，不计首次权重打包、加载、网络或跟踪。纯 CPU 使用相同 GGUF、ARM64 内核和贪心选择，只有设备路径使用了普通话候选层。

| CPU 线程 | NPU 核数 | 分片门槛 | 词表块 | 耗时（秒） | CPU 核秒 | 进程占整机 | NPU 调用（含解码） | 各核均值 % |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2 | 1 | 1536 | 0 | 1.479 | 1.903 | 16.09% | 299（0） | 20.29 / 0 / 0 |
| 2 | 3 | 2048 | 2 | 1.449 | 2.036 | 17.56% | 467（16） | 17.96 / 2.72 / 2.60 |
| 2 | 3 | 1536 | 6 | **1.328** | **1.886** | **17.86%** | 639（48） | 15.63 / 6.44 / 5.88 |
| 4 | 3 | 1536 | 6 | 1.179 | 2.469 | 26.18% | 639（48） | 19.00 / 7.48 / 7.09 |
| 2 | 3 | 1536 | 0 | 1.458 | 2.135 | 18.30% | 591（0） | 16.04 / 6.15 / 5.51 |
| 2 | 3 | 1536 | 2 | 1.304 | 1.860 | 17.83% | 607（16） | 17.29 / 7.05 / 5.88 |
| 2 | 1 | 1536 | 0 | 1.345 | 1.684 | 15.78% | 299（0） | 21.33 / 0 / 0 |
| 4 | 0 | — | 0 | 0.962 | 3.717 | 48.29% | 0（0） | 0 / 0 / 0 |

CPU 核秒是进程用户态与内核态 CPU 时间之和，进程占整机以每次 CPU 核秒除以墙钟时间和 8 个在线核心。每 100 毫秒采样一次驱动，统计每组第 4 条结果完成后至第 9 条完成前的窗口，含约 120 毫秒的轮间间隔。三核确实都有负载，均未饱和。首尾相同的单核配置耗时相差 0.133 秒，超过某些配置间的差异。2 块与 6 块之间的差距不足以判断稳定的速度排名。设备调用次数随着分片增加，不能直接换算成计算占比。

7 组 NPU 参数对 3 个输入的全部词表分数按时间顺序计算 SHA-256，各组分别一致。每组 17 步共 2,582,912 个 FP32 分数。CPU 原精度参考的分数哈希有差异，三段转写文字相同。样本由一条录音裁剪而来，不能据此保证新语料的识别率。

## RK3568 早期 HTTP 与浏览器对照（0 块与 2 块）

四核 Cortex-A55，Linux 4.19.232，RKNPU 0.7.2。两版都用同一 FP16 编码器、普通话候选层与 Q8_0 解码器。旧版 4 个转写线程，词表由 CPU 核验。新版 3 个转写线程、2 块词表。两项同时改变，无法拆分各自贡献。使用 [asr_load.py](benchmarks/20261212-rk3568/asr_load.py) 在板端正反顺序交替上传 5 轮。服务 CPU 分母按四核计算。此表包含 HTTP 开销，不能与上表直接比较。

| 音频 | HTTP 中位秒，旧 → 新 | CPU 核秒，旧 → 新 | 服务占整机，旧 → 新 | NPU 平均负载，旧 → 新 |
| ---: | ---: | ---: | ---: | ---: |
| 2 秒 | 0.966 → 1.051 | 2.21 → 2.01 | 57.17% → 47.74% | 11.70% → 6.86% |
| 4 秒 | 1.564 → 1.606 | 3.42 → 2.99 | 54.10% → 46.89% | 15.23% → 13.06% |
| 6 秒 | 2.036 → 2.278 | 4.72 → 4.53 | 58.57% → 49.63% | 16.37% → 17.53% |

15 对 WAV 请求均得到相同的文字。6 秒样例新版最慢 2.301 秒。Edge 实时回放 6 秒音频，停录至完成为 1.36 秒。浏览器上传同一 WAV 显示 303 次 NPU 调用，含 4 次解码。另用 [live.mjs](benchmarks/20261212-rk3568/live.mjs) 以真实速率发送 [70.47 秒讲课音频](rk3568-live.md)，启用低占用模式。旧版停录等待 2.042 秒，新版 2.221 秒，19 段文字逐段一致，确认段共 288 次解码 NPU 调用。长录音每版一次，未覆盖并发、长时间连续快语或任意网络条件。

## 部署和复现

服务的 [模型文件](models.md) 和词典按原部署准备。两个环境文件供容器的 `--env-file` 使用。把 ARM64 版 `librknnrt.so` 和 [汇编内核](../deploy/rk3568/kernels.s) 构建的 `libfunasrnet_arm64.so` 放在应用目录，设置 `LD_LIBRARY_PATH=/app`。按[候选层导出步骤](rk3568-decoder.md)准备 `/draft/mandarin.fad`。未提供此文件时从配置删除 `FUNASRNET_RKNN_DRAFT`。没有 ARM64 点积内核时同时关闭 `FUNASRNET_ARM64_KERNELS` 和词表卸载。开启词表卸载后服务在启动预热时检查解码设备计数。RK3568 的 MeloTTS 仍需单独设置 `Speech__MeloNpu=true`，RK3588 本次仅验证转写。

两板都使用相同的应用私有 RKNN 2.3.2 运行库，无需把 GGUF 转成 `.rknn`。推理依赖可用的内核驱动和兼容的 [Rockchip MatMul 接口](https://github.com/airockchip/rknn-toolkit2/blob/v2.3.2/rknpu2/runtime/Linux/librknn_api/include/rknn_matmul_api.h)。`npu-info` 直接查询内核版本和频率，不加载 RKNN。容器应按实际设备映射 RKNPU 节点、授予相应设备组权限，并把主机的 `/proc/device-tree/compatible` 只读挂载到 `/run/funasrnet-soc-compatible`。本次两板使用 `/dev/dri/card1`、`/dev/dri/renderD129`。驱动负载与接口字段见 [API](api.md)。

在仓库下构建，部署时将两个发布目录复制到板端，分别放好动态库，并按上述文件设置环境变量。CLI 和基准工具用命令行参数指定板型、核数和线程数。

```bash
dotnet publish src/FunAsrNet.Cli -c Release -p:UseAppHost=false -o out/cli
dotnet publish tools/FunAsrNet.Benchmarks -c Release -p:UseAppHost=false -o out/bench
# Linux ARM64，使用 GNU binutils
as -o kernels.o deploy/rk3568/kernels.s
ld -shared -z noexecstack -o libfunasrnet_arm64.so kernels.o
```

```bash
# 在板端执行，假定当前目录含应用、库和 sample.wav
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export FUNASRNET_ARM64_KERNELS=1 FUNASRNET_RKNN_UNCACHED_WEIGHTS=1
export FUNASRNET_DYNAMIC_WORKERS=1 FUNASRNET_Q8_LDP=1 FUNASRNET_PIN_THREADS=0
export FUNASRNET_RKNN_DRAFT=/draft/mandarin.fad
dotnet FunAsrNet.Cli.dll npu-info
dotnet FunAsrNet.Cli.dll asr --enc /models/funasr-encoder-f16.gguf \
  --llm /models/qwen3-0.6b-q8_0.gguf --wav sample.wav --rk3588-fp16 \
  --threads 2 --npu-cores 3 --npu-split-min 1536 --npu-vocab-blocks 6 --repeat 6
# 参数顺序为 CPU 线程数、NPU 核心数、分片门槛、词表块数
dotnet FunAsrNet.Benchmarks.dll rockchip-asr /models sample.wav rk3588 5 \
  2,1,1536,0 2,3,2048,2 2,3,1536,6 4,3,1536,6 2,3,1536,0 2,3,1536,2 2,1,1536,0
dotnet FunAsrNet.Benchmarks.dll rockchip-asr /models sample.wav cpu 5 4,0,0,0
```

[基准程序](../tools/FunAsrNet.Benchmarks/RockchipAsr.cs) 将预热、校验与计时分别标为 `warmup`、`verify`、`measure`。CLI 添加 `--logits-sha256` 可输出每次完整词表的校验值，开启跟踪会增加开销。CLI 顶层设备计数为进程累计值，单次请求看 `result.NpuRuns` 和 `result.DecoderNpuRuns`。
