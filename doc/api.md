# HTTP、WebSocket 与 PJSIP 接入

服务地址默认 `http://localhost:18080`。网页与接口共用宿主。此示例服务未提供账号鉴权，面向受控局域网；通过网关对外提供时由业务系统负责访问控制。

## 路由

| 路由 | 请求 | 响应 |
|---|---|---|
| `GET /health` | 无 | 产品、版本、SIMD、计算忙闲、队列与会话计数 |
| `GET /device/stream` | 浏览器 EventSource | 每秒推送整机 CPU、NPU、内存、会话与排队统计 |
| `GET /demo/config` | 无 | HTTPS 端口、上传长度与会话限制 |
| `POST /asr/wav` | 请求体直接为 WAV 文件，不是 multipart | 文本、音频长度与计算计时 |
| `WS /asr/stream` | 音频二进制帧和结束控制消息 | ready、partial、final、done JSON 事件 |
| `GET /tts/voices` | 无 | 实际音色、发音人和参数默认值 |
| `POST /tts` | [合成 JSON 参数](tts.md) | 完整 WAV 或裸音频 |
| `POST /tts/stream` | 8000 Hz 的合成请求 | 按句段生成的裸 PCM16/PCMA/PCMU |

## 识别热词

录音和 WAV 页面均可填写本次请求的人名、地名和产品名。留空时沿用原模型提示。最多 8 个词，每词 16 字符，总输入不超过 96 字符，用英文逗号、中文逗号或顿号分隔。内容按 [Fun-ASR 的热词提示方式](https://github.com/modelscope/FunASR/blob/main/funasr/models/fun_asr_nano/model.py) 交给解码器。热词不做字符串替换，错误的提示会干扰识别。工作线程只在提示词序列完全相同时复用前缀。

- WebSocket 收到 `ready` 后、发送第一帧音频前可发一次文本消息 `{"event":"config","hotwords":"魔搭社区,滨海新区"}`，随后直接发送音频。热词随本次会话结束而失效。
- WAV 请求通过 `X-ASR-Hotwords` 头提交 `encodeURIComponent("魔搭社区,滨海新区")` 的返回值。网页不把热词放进网址或浏览器持久存储。

## WAV 上传

网页使用 `POST /asr/wav?adaptive=true`。超过 12 秒时，服务先定位停顿，再逐段调用同一识别器。每段最长 11.8 秒，分界两侧不重复也不丢弃采样。找不到合适的停顿时会按时长切分。各段之间释放推理工作线程，允许其他会话交错运行。未指定 `adaptive` 的请求继续使用整段识别。

同时发送 `Accept: application/x-ndjson` 可以逐行读取 UTF-8 JSON。每条 `segment` 带有累计文本 `text`、已处理音频秒数 `endSeconds` 和总时长 `audioSeconds`。显示时直接替换上一条文字。最后的 `done` 含完整文本、总时长及计时信息。短文件只有一条 `done`。流中断而未收到 `done` 时请保留已收文字并标记结果不完整。普通 JSON 响应格式不变。

支持 PCM16、Float32、G.711 A-law/μ-law 的 WAV，8000–96000 Hz、1–8 声道；至少 0.1 秒、最多 60 秒、32 MiB。多声道混合为单声道后转换到 16 kHz。上传内容不落盘。

```csharp
using var http = new HttpClient { BaseAddress = new Uri("http://localhost:18080") };
await using var file = File.OpenRead("input.wav");
using var body = new StreamContent(file);
body.Headers.ContentType = new("audio/wav");
using var response = await http.PostAsync("/asr/wav", body);
response.EnsureSuccessStatusCode();
Console.WriteLine(await response.Content.ReadAsStringAsync());
```

响应字段：`text`、`audioSeconds`、`encoderSeconds`、`decoderSeconds`、`inferenceSeconds`、`realTimeFactor`、`requestSeconds`。`inferenceSeconds` 是编码与解码计算之和；`requestSeconds` 包含排队及调用耗时，从重采样完成后开始计时，不包含上传、WAV 解码和重采样。完整端到端延迟应由客户端自行计时。

## 设备负载

网页通过 `EventSource("/device/stream")` 订阅 SSE，断线自动重连。多个页面共享采样，最后一个页面断开后停止读取内核节点。消息只包含设备统计。Linux 下 `device.cpu` 为整机 CPU 非空闲时间占比，`usedKiB` 为 MemTotal 减 MemAvailable。首个 CPU 样本及无法读取的指标为空值。

RK3568 和 RK3588 的 Docker 部署可加 `-v /sys/kernel/debug/rknpu/load:/run/funasrnet-npu-load:ro`。只需挂载单个可读节点。每 200 毫秒采集一次驱动负载，`device.npuPerCore` 返回最近一个采样窗口各核均值，`device.npu` 取全部核心的平均值，`device.npuPeak` 取其中最高的单次读数。缺少可用读数时这三项为 `null`。驱动有独立的更新周期，短时推理可能落在相邻窗口。频率字段 `cpuMHz` 和 `npuMHz` 使用 MHz。

`device.serviceCpu` 用服务进程消耗的 CPU 时间除以采样时间和整机在线核心数。SSE 顶层 `npuRuns` 和 `meloNpuRuns` 为服务启动以来转写和合成分别完成的设备调用数，包含预热。网页显示相邻两次更新的增量。并发时要看单次识别的 `npuRuns`，WAV 结果和分段上传的 `done` 返回全文次数，WebSocket 的 `final.timing.npuRuns` 只统计当前确认句段，沿用预计算结果时保留原计数。

同级的 `decoderNpuRuns` 表示其中属于解码词表的调用次数，已计入 `npuRuns`。多核分片会增加调用次数。查看实际工作量请结合耗时、服务 CPU 和各核负载。通过 `GET /health` 核对 `asrThreads`、`npuCores`、`npuSplitMinChannels`、`npuVocabBlocks` 及累计计数。[配置说明与双板实测](rockchip-asr-npu.md)

## 实时电话音频

网页麦克风优先用 48 kHz 单声道采集，设备不支持时沿用浏览器默认采样率。连接时按实际采样率声明 `rate`。默认关闭浏览器语音增强，适合安静环境下近距离说话。有背景噪声或扬声器外放时，可在开始录音前勾选降噪、回声消除和自动增益。此开关不影响样例、WAV 上传或电话流。[停录时间和字错率实测](rk3568-live.md)

```text
ws://localhost:18080/asr/stream?codec=pcma&rate=8000&partials=true&silenceMs=900
ws://localhost:18080/asr/stream?codec=pcm16&rate=48000&partials=true&silenceMs=900
```

- `codec`：`pcma`、`pcmu`、`pcm16`；默认 pcma。
- `rate`：G.711 必须为 8000；PCM16 支持 8000、16000、22050、24000、32000、44100、48000、96000 Hz。
- `partials`：默认 false，开启后返回可修订预览。
- `silenceMs`：300–2500，默认 1200，表示结束一句所需静音长度。

收到 `{"event":"ready",...}` 后开始发送单声道音频。推荐每 20 ms 一帧：8 kHz PCMA/PCMU 为 160 字节，8 kHz PCM16 为 320 字节，16 kHz PCM16 为 640 字节。PCM16 使用小端格式。

发送的音频必须是媒体载荷，不包含 RTP 头、WAV 头或 SIP 信令。结束时发送一条完整文本消息 `{"event":"end"}`，继续读取直到 `done`，再关闭连接。文本控制消息不可跨多个 WebSocket 消息片段；音频可以分片，跨帧的单个 PCM 字节会保留到下一次输入。

事件字段包含 `event`、`text`、`elapsedSeconds`，有文本的句段还包含 `audioStartSeconds`、`audioEndSeconds`、`inferenceSeconds`。`partial` 可被后续预览修订；`final` 是闭合句段，应追加保存。错误关闭且没有 `done` 表示录音未完整处理。

这是 VAD 切句与滑动预览窗口上的推理，不是模型编码器逐帧增量计算。静音阈值、排队、预览频率、设备温度均会影响用户看到结果的时间。

开启预览时，普通模式默认每 1.5 秒调度一次识别。`live=true` 模式在启用普通话候选层的 RK3568 上可直接发送轻量声学预览。网页默认启用低占用模式，使用 `partials=true&live=true&adaptive=true&pauseOnly=true`。持续说话时跳过试探性解码，停顿时提前识别，最终解码仍可发出已核验的前缀。取消勾选会恢复每段最多两次完整解码预览。接口省略 `pauseOnly` 时仍为 `false`，该选项只对开启预览的自适应模式生效。

自适应模式根据句长、上一段边界和换气次数调整静音等待。连续朗读超过 5 秒才出现的首次换气会保留较长的上下文。到 8 秒时优先回到已观察的短停顿切分，正在确认的静音最多额外等待 0.8 秒。无法找到停顿时按时长切分并保持后续采样连续。

静音持续时服务可以提前启动完整识别。自适应模式停录时若连续静音已达 300 ms，最近 20 帧最多只有 2 帧判为语音，服务会沿用已有的预测端点。只有句段代数、起始和结束采样点全部匹配才复用。只有 `final` 可以作为最终结果保存。改变切分会改变上下文、标点和部分同音字，最终词元均由原解码器核验。

实时模式下，`timing.draft` 标识临时声学预览。完整解码期间还可能收到 `inferenceSeconds` 为 null 的已核验前缀，仍须等待最终句。最终事件的 `timing` 给出端点之后已接收的音频长度 `endpointSeconds`、推理之外的调度时间 `waitSeconds`、编码和解码耗时 `encoderSeconds`、`decoderSeconds` 及是否复用提前计算 `precomputed`。几项耗时可能重叠。

浏览器确认尾帧发送后立即发送 `end`，设备清理随后进行；页面停止计时从点击开始。离线 `inferenceSeconds` 不包含排队及客户端设备清理，不能替代“停止按钮到最终结果”的计时。

自研 PJSIP 层应为每通电话建立独立连接，将媒体端口输出的 PCM16 或解包后的 G.711 帧送入服务；上、下行若要分别识别，应分别建立会话。RTP 重排、丢包补偿、抖动缓冲、AEC 和 SIP 注册由现有电话系统负责。服务本身不是 SIP UA，也没有实现呼叫控制。

## TTS 输出与计时

安装可选的 [MeloTTS](models.md#可选-melotts-中英女声) 后，网页优先使用它，初始语速 0.92 倍，原生 44100 Hz。接口未传音色时继续使用华严。示例请求为 `{"text":"你好，今天天气很好。","voiceId":"melo-zh","speakerId":0,"speed":0.92,"sampleRate":44100}`。

华严中文支持请求字段 `"natural": true`，按模型词典的实际声调编码处理三声连读，合并部分常用词重音，调整标点间隔和儿化读音。接口缺省为 false，网页可切换自然朗读和原版对照。该选项不更换模型或发音人。网页播放建议使用华严原生 22050 Hz。

当 `GET /tts/voices` 的 `meloNpu` 为真时，`/tts` 和 `/tts/stream` 的 MeloTTS 请求可加上 `"useNpu":true`。默认及 `false` 走 CPU。未启用加速或选择其他音色时显式请求加速会返回 HTTP 400。`X-TTS-Backend` 标明请求使用的路径，取值为 `cpu` 或 `rk3568-fp16`。后者为混合计算，未命中支持形状的卷积仍在 CPU 上执行。可通过 `/health` 的 `meloNpuRuns` 计数增量核实设备提交，`meloNpuWeightBytes` 表示合成权重的设备缓存字节数。两个计数均包含启动预热。

`/tts` 返回 `X-Inference-Seconds` 和 `X-Audio-Seconds`。前者包含推理排队、合成和输出重采样，不包括网络发送。后者是输出采样数除以输出采样率。

`/tts/stream` 返回 `X-Audio-Sample-Rate: 8000`，正文没有 WAV 头，按生成进度写出。HTTP 分块边界不是 20 ms 媒体边界：SIP 层必须先缓存，再按时钟取出 160 个 8 kHz 采样送入电话媒体口。禁止把一次 HTTP 读取当成一个 RTP 包。

## 错误与限流

| 状态 | 原因 |
|---|---|
| 400 | WAV/音频格式、文本或参数无效；不支持的音色/发音人 |
| 408 | WAV 上传读取超过两分钟 |
| 413 | 上传请求体超过 32 MiB |
| 429 | HTTP 配额、实时会话数或推理队列已满 |

已开始发送的合成流若发生失败会中断连接；客户端应将截断流视为失败。连接终止和取消的资源生命期见 [并发与内存](concurrency-and-memory.md)。
