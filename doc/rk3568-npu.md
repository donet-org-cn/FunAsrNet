# RK3568 上的 FunAsrNet 语音识别

本文记录首版实现。后续增加的解码词表分配、RK3588 多核调度以及两款板卡的测试结果见 [Rockchip 转写参数与实测](rockchip-asr-npu.md)。

同机后续测试覆盖语音识别和华严文字转语音，分别记录了服务请求耗时、完整词表分数对照、FP32 波形误差及 PCM16 采样差异。[ASR 与 TTS 优化对照](rk3568-speech.md)

关于网页 NPU 读数、服务 CPU 占用、低占用模式和 .NET 直接读取内核驱动的验证，见 [RK3568 转写负载实测](rk3568-asr-load.md)。

本次使用基于 1.0.2 的源码构建。RK3568 的 NPU 计算 Fun-ASR 编码器与适配器的稠密矩阵投影，CPU 运行音频特征、注意力、归一化和 Qwen3 解码。硬件为四个同构 Cortex-A55，CPU 号为 0–3，最高 1.992 GHz。板载 RKNPU 驱动为 0.7.2，测试期间 NPU 为 600 MHz。服务运行在 ARM64 ASP.NET Core 10.0.15 容器中。

## HTTP 实测

三个常驻服务配置在同一块板上依次测试，原有业务服务照常运行。每种配置、每段音频先预热一次，再执行三次正式请求，轮换输入顺序，合计 27 次正式请求和 9 次预热。下表为 `POST /asr/wav` 的 `requestSeconds` 中位数，包含任务调度和完整转写，上传、WAV 解码与重采样在该计时区间外。原始记录还保留了 HTTP 往返耗时、温度、驱动负载和设备调用数。[逐次测量](benchmarks/20261211-rk3568/measurements.json)

| 普通话输入 | CPU，固定线程 | NPU 快速模式，固定线程 | NPU 快速模式，系统调度 | 最终配置相对 CPU 耗时下降 | 最终推理 RTF |
|---|---:|---:|---:|---:|---:|
| 4.52 秒，魔搭社区示例 | 5.655 秒 | 4.929 秒 | 4.185 秒 | 26.0% | 0.925 |
| 6.00 秒，滨海新区示例 | 6.581 秒 | 5.335 秒 | 5.100 秒 | 22.5% | 0.850 |
| 7.92 秒，国务院发展研究中心示例 | 8.835 秒 | 7.331 秒 | 6.669 秒 | 24.5% | 0.841 |

三组均使用四个线程和 CPU 集合 0–3。NPU 在相同的逐线程绑核条件下也缩短了三段录音的转写时间。由系统调度时三段录音进一步缩短，最终服务据此配置。RTF 是推理耗时除以原始音频时长。每个请求执行了 294 次 NPU 投影，CPU 对照的设备调用数为零。数据反映单路、已预热的短句识别。首次启动还需要加载与打包权重。

## 模型与计算精度

使用项目固定的 F16 编码器与 Q8_0 解码器，文件 SHA-256 均经过校验。上传 NPU 前逐元素验证编码器矩阵可以无损表示为 F16。CPU 解码保留原 Q8_0 分组缩放、激活量化、提示词缓存与逐 token 贪心选择。文中所有性能数字均对应这组权重。[模型文件及校验值](models.md)

| `Speech__AsrBackend` | 编码器的计算方式 |
|---|---|
| `cpu` | CPU SIMD 保留原实现的 FP32 激活 |
| `rk3568` | NPU 同批计算激活的高位与缩放残差两次投影，CPU 以 FP32 合并并加上偏置 |
| `rk3568-fp16` | 激活按最近偶数舍入为 FP16，NPU 按 FP16 × FP16 → FP32 计算，偏置使用 FP32 |

独立的逐步精度对照覆盖三段音频、30 个贪心选择（含三个结束标记），每步比较全部 151,936 个词表分数。两种 NPU 模式各自与 CPU 比较了 4,558,080 个分数，30 个所选 token 和三段转写均一致。逐步分数和编码器输出存在浮点差异。这批样本没有测量业务语料的字错率或词错率。

| 精度测量 | 标准 FP16 激活 | 双分量残差补偿 |
|---|---:|---:|
| 三段音频的适配器输出 RMSE 范围 | 0.01377–0.01479 | 0.0000430–0.0000607 |
| 全部词表分数相对 CPU 的最大绝对误差 | 0.46673 | 0.42296 |
| 与 CPU 一致的贪心选择 | 30/30 | 30/30 |

FP16 列使用部署的最终程序集。补偿列使用调优过程中带补偿的原生 I/O 布局构建，其端到端耗时单独保留在原始记录中。板端最终程序集另通过 9,442,067 项无模型数值检查，NEON 和 SDOT 均启用。

权重按 RK3568 的硬件布局一次打包并跨请求复用，三个音频样本都使用同一份约 444 MiB 的权重缓存。可变行数矩阵覆盖多个音频长度，按实际行数分配和同步输入输出缓冲。一次 6 秒转写的设备提交由最初的 882 次降到 294 次。动态分块的主机缓冲布局和权重布局分别选择，实测时保留了较慢方案用于对比。[Rockchip 矩阵 API](https://github.com/airockchip/rknn-toolkit2/blob/v2.3.2/rknpu2/runtime/Linux/librknn_api/include/rknn_matmul_api.h)

## 运行与设备确认

从源码执行 `dotnet publish src/FunAsrNet.Server -c Release -p:UseAppHost=false`。服务使用项目的 VAD、Huayan ONNX 模型和中文发音词典。Linux ARM64 的 RKNN 2.3.2 运行库由部署方安装，库文件 SHA-256 为 `d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8`。[Rockchip ARM64 运行库](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2/rknpu2/runtime/Linux/librknn_api/aarch64)

容器需要可读的 RK3568 设备树标识、可访问的 NPU DRM 节点及运行库搜索路径。本板验证的设备节点为 `/dev/dri/card1` 和 `/dev/dri/renderD129`，设备组编号为 44。主机的 `/proc/device-tree/compatible` 以只读方式挂入容器 `/run/funasrnet-soc-compatible`。服务使用非 root 用户、只读模型目录和一个 ASR 工作上下文。启用 NPU 后，服务须在预热中实际完成设备投影才报告就绪。

```sh
curl -fsS "$ASR_URL/health"
curl -fsS -H 'Content-Type: audio/wav' --data-binary @sample.wav "$ASR_URL/asr/wav"
```

`/health` 提供 `engine`、`npuRuns`、`npuWeightBytes`、`threads`、`neon` 和 `sdot`。每个完整转写的设备调用增量可用来确认 NPU 参与。测试还在主机侧每 100 毫秒读取内核的 `/sys/kernel/debug/rknpu/load`、NPU 频率和温度。

最终配置启用 `rk3568-fp16`，设置 `FUNASRNET_PIN_THREADS=0`，进程 CPU 集合为 0–3。容器重启策略为 `unless-stopped`。在已缓存模型文件的板上，最后一次启动加载与预热共 42.97 秒。工作站通过局域网运行项目的 DemoChecks，32 项检查通过，涵盖首页、WAV 上传、48 kHz WebSocket 实时转写、并发会话及华严语音合成。可选 AISHELL3 多发音人模型未安装。验收后会话数和队列归零，服务报告累计完成 2,940 次 NPU 矩阵调用。
