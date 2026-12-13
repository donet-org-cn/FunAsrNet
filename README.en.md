# FunAsrNet

[简体中文](README.md) · English · .NET 10+ · [Release notes](doc/releases/1.2.0.md) · [Apache-2.0](LICENSE)

**Mandarin speech recognition, Chinese speech synthesis, and telephony audio for .NET applications, with inference implemented in C# by default.**

FunAsrNet is an independent community implementation of the fixed [QwenAudio/Fun-ASR](https://github.com/QwenAudio/Fun-ASR) architecture. It provides CPU SIMD kernels, an optional Vulkan GPU backend, a C# API, a CLI, and ASP.NET Core examples. It is intended for developers who want to integrate validated speech models into .NET services and inspect, debug, or adapt the inference code.

The current scope covers specific Fun-ASR, FSMN VAD, and Chinese VITS models. It is not the official FunASR SDK, the entire FunASR toolkit, or a general ONNX runtime.

## Features

| Feature | Current support |
|---|---|
| Speech recognition | Mandarin WAV/PCM transcription; fixed F16/FP32 encoder and Qwen3 Q8_0/FP32 decoder |
| Live transcription UI | WebSocket, VAD segmentation, sliding-window previews, revisions, and cancellation of stale previews |
| Chinese speech synthesis | Huayan, optional 44.1 kHz Chinese and English MeloTTS voice, and 174 AISHELL3 speakers. Adjustable speed, volume, sample rate, and format |
| Telephony audio | PCM16, G.711 PCMA/PCMU, and resampling for integration with an existing SIP/PJSIP media layer |
| CPU acceleration | x64 AVX2/FMA/AVX-VNNI, ARM64 NEON/SDOT, and fallback paths when the relevant instructions are unavailable |
| Optional GPU | Vulkan FP32 matrices, convolutions, and long-sequence attention; original Q8_0 projections; kernels selected by shape and device capabilities |
| RK3568 / RK3588 (optional) | RKNN 2.3.2 runs encoder projections and an optional Mandarin draft head. The NPU and ARM64 SDOT can split the Q8_0 output projection in blocks while retaining the full vocabulary. The RK3588 supports up to three NPU cores. [Settings and measurements](doc/rockchip-asr-npu.md) · [RK3568 streaming load and latency](doc/rk3568-stream-scheduling.md) · [Decoder latency and fast speech](doc/rk3568-decoder.md) · [ASR and TTS measurements](doc/rk3568-speech.md) · [Precision](doc/rk3568-npu.md) |
| Services and examples | HTTP/WebSocket APIs, continuous microphone transcription, incremental WAV results, TTS playback, and downloads |
| Session management | Shared read-only weights, independent session workspaces, bounded queues, quotas, cancellation, and pooled buffers |

## Strengths and limitations

| Area | Strength | Current limitation |
|---|---|---|
| .NET integration | CPU model loading, features, operators, and decoding are implemented in C#; the core package has no native inference-engine dependency | Models and pronunciation assets must be prepared separately; Vulkan requires a system GPU driver |
| Maintainability | Inference paths, memory layouts, SIMD kernels, and shader sources are available for inspection and modification | Coverage is limited to fixed models and the required operator subset |
| Performance | Optimized matrices, features, decoding, weight loading, grouped projections, and buffer reuse | The latest matched GPU/TTS native comparisons still show a gap; first requests, long recordings, and concurrent workloads need separate measurements |
| Precision | Original BF16/FP32 weights can be expanded losslessly to FP32 GGUF; comparisons keep the same weight quantization | The existing F16 KV cache remains; GPU reductions are not guaranteed to match CPU results bit for bit; FP32 weights require more memory |
| Live and telephony integration | VAD, previews, queues, and audio codec APIs are provided | Live recognition uses segmentation and re-encoding; incremental frame encoding, SIP signaling, RTP jitter buffering, and AEC are not implemented |
| Platforms and languages | Hardware measurements cover Windows x64, Linux ARM64, and both RK3568 and RK3588 NPUs | Language validation covers Mandarin. Other languages, macOS, and other accelerators require separate testing |

TTS currently has no separate pitch, emotion, or voice-cloning API. Polyphonic characters, personal names, real-call accuracy, and sustained concurrency require validation on application-specific data. Call each model instance serially; adding sessions does not imply linear throughput scaling.

## Quick start

### Packages and models

Install the core package [FunAsrNet](https://www.nuget.org/packages/FunAsrNet/1.2.0) and add [FunAsrNet.Vulkan](https://www.nuget.org/packages/FunAsrNet.Vulkan/1.2.0) for GPU inference.

```shell
dotnet add package FunAsrNet --version 1.2.0
```

Requires .NET 10 or later; correctness regressions have also been run on .NET 11. **Model weights are not included in the NuGet packages.** Prepare weights and assets using the [model manifest and SHA-256 hashes](doc/models.md). See the [precision and export notes](doc/cpu-gpu-original-20261111.md) for original weights.

### Speech recognition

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

### Enable the GPU backend

Install the extension package and attach the backend to the instance above before its first inference:

```shell
dotnet add package FunAsrNet.Vulkan --version 1.2.0
```

```csharp
using FunAsrNet.Vulkan;

using var gpu = new VulkanFloatBackend();
asr.FloatBackend = gpu;
```

Complete all inference using this backend before disposing it. The GPU handles selected operators; the remaining computation runs on the CPU. The current Web service defaults to CPU execution and does not expose a server GPU configuration switch.

### Chinese speech synthesis

```csharp
var tts = new MandarinTts(
    "models/zh_CN-huayan-medium.onnx",
    "assets/mandarin-lexicon.json",
    threads: 4);
var speech = tts.Synthesize("您好，欢迎致电。", speed: 1, seed: 1);
AudioFile.WriteWave("speech.wav", speech, tts.NativeSampleRate);
```

With all three models installed, the web demo offers six voice previews and a searchable list of 174 AISHELL3 Mandarin speakers. See the [TTS documentation](doc/tts.md) for model setup, output formats, and parameters.

CPU inference runs at the original precision without RKNN. On RK3568, set `Speech__AsrBackend=rk3568-fp16` and `Speech__MeloNpu=true` to switch between CPU and NPU waveform generation for MeloTTS in the demo. The NPU backend uses the original ONNX model and the board's `librknnrt.so` runtime. No conversion to `.rknn` is required. API clients opt in with `"useNpu":true`. [Streaming latency and character error rate](doc/rk3568-live.md) · [Voice previews and CPU/NPU utilization](doc/rk3568-voices.md)

## Board measurements in 1.2.0

On RK3588, four CPU threads transcribed a six-second clip in a median 0.904 s. Two CPU threads with three NPU cores used about 18% of total CPU capacity, with median times of 1.249 s and 1.391 s in two runs. [Latency and utilization](doc/benchmarks/20261213-rk3588/README.md)

On RK3568, three real-time replays of a 70.47-second lecture had a median wait of 2.170 s from recording stop to final text. [Streaming and accuracy](doc/rk3568-stream-scheduling.md) · [Voices and synthesis times](doc/rk3568-voices.md)

## Performance in 1.1.0

On RK3568 with the optional Mandarin draft head, median HTTP latency for a six-second clip fell from 4.195 seconds on the previous deployment to 2.039 seconds. All 25 short-phrase requests finished in under three seconds. Only 6 of 26 requests in the continuous-speech set met that target. Token count and draft acceptance both affect latency. [Board results and precision checks](doc/rk3568-decoder.md)

For the same clip, median HTTP latency on an i7-12700 was 0.542 seconds. A direct Vulkan transcription on an RTX 3060 took 0.211 seconds. [Local 1.0.2 comparison, speech synthesis and bitwise checks](doc/local-1.1.0.md)

## Performance against native implementations

The tables below use matched runs on the same machine and report warmed-up median times in seconds. **Lower is faster.** Reports retain full conditions and slow samples. Do not combine timings from different dates into a speed ratio.

### Matched C++ CPU comparison (2026-12-10)

Both implementations ran on an i7-12700 with four threads, the official F16 encoder and Q8_0 decoder, and prompt caching disabled. Each value is the median of six complete transcriptions.

| Input | FunAsrNet CPU | Original C++ CPU |
|---|---:|---:|
| 4.52 seconds of Mandarin | 0.558 | 0.709 |
| 7.92 seconds of Mandarin | 0.847 | 1.038 |
| 20 seconds of Mandarin | 3.606 | 3.912 |

Both implementations returned identical text for all three clips. The December 10 build took 7.8%–21.3% less time than the pinned C++ CPU reference on these inputs and this machine. [Matched C++ measurements](doc/benchmarks/20261210-precision/cpp-cpu.json) · [Earlier 6- and 24-second comparison](doc/cpu-gpu-original-20261111.md)

### Latest full matched CPU/GPU native comparison: 2026-10-12 snapshot

i7-12700, RTX 3060, four threads, and 10 measured calls per cell. ASR covers full transcription. TTS covers model execution with identical phoneme input, excluding the text frontend, playback, and resampling:

| Workload | FunAsrNet CPU | Native CPU | FunAsrNet Vulkan | Native GPU |
|---|---:|---:|---:|---:|
| ASR, 6-second original PCM | 0.670 | 0.730 | 0.346 | 0.098 |
| ASR, 28-second repeated sample | 2.881 | 3.039 | 1.344 | 0.263 |
| TTS, Huayan speaker 0 | 0.141 | 0.108 | 0.154 | 0.028 |
| TTS, AISHELL3 speaker 50 | 0.067 | 0.046 | 0.087 | 0.026 |

The ASR references are fixed C++ CPU and original-graph CUDA adaptations. TTS uses the same models with ONNX Runtime CPU/CUDA. GPU timings include transfers and synchronization; internal ASR CUDA precision can differ from Vulkan FP32. **In this snapshot, Vulkan and TTS had not reached native-backend performance, and Vulkan TTS was also slower than its own CPU path.** See the [matched-run report](doc/gpu-round7-20261012.md) for initialization, first requests, precision boundaries, and complete data.

### Original-weight performance in 1.0.2 (2026-12-10)

On three Mandarin clips lasting 4.52, 7.92 and 20 seconds, original-weight transcription took **33.2%–44.6% less time on CPU** and **10.5%–18.4% less on RTX 3060 Vulkan** than the previous implementation. On the 20-second clip, CPU time fell from 10.365 to 5.745 seconds and Vulkan time from 1.474 to 1.203 seconds. The Vulkan weight cache fell from 3.09 to 1.98 GiB. With the official F16/Q8 weights, Vulkan time decreased by 4.3%–9.4% and CPU time increased by 0.9%–2.3%.

All 20 matched accuracy checks returned identical text and token sequences. All 544 captured tensors, including the full vocabulary scores at every decoding step, matched bit for bit on the same backend and weights. [Measurement conditions and results](doc/cpu-gpu-precision-20261210.md)

### Performance recorded for 1.0.1

In the 24-second sample measurements on 2026-11-11, CPU F16/Q8 and original-weight paths took **2.406 / 6.460 seconds**. The expanded GPU recheck measured **0.865 / 0.980 seconds**, respectively. Against their own controls in that round, observed CPU time decreased by about 4.0% / 8.4% and GPU time by about 7.3% / 10.8%.

CPU cells contain six calls. GPU cells contain 16 interleaved calls with a 4 GiB weight cache and AboveNormal process priority. Ordinary desktop batches also showed regressions, and short Q8 inputs were essentially unchanged. Text and token counts agreed for the same input across 320 measured calls. The October snapshot covers native CUDA and complete TTS models. [November optimization report](doc/cpu-gpu-round2-20261111.md)

Historical measurements, loading and first requests, ARM64, Native AOT, and raw evidence are collected in the [performance index](doc/performance.md).

## Build and run from source

Source builds follow global.json and require .NET 10 SDK 10.0.300 or a newer SDK within the same major version accepted by its roll-forward policy:

```shell
dotnet build FunAsrNet.sln -c Release
dotnet run --project tests/FunAsrNet.Checks -c Release --no-build
dotnet run --project tools/FunAsrNet.CodeStyle -c Release --no-build -- .
```

After preparing the models, start the browser demo:

```shell
dotnet run --project src/FunAsrNet.Server -c Release -- --urls http://localhost:18080 --models models --lexicon assets/mandarin-lexicon.json --threads 4
```

Open http://localhost:18080. Remote microphone access requires HTTPS; see the [deployment guide](doc/deployment.md). The [CLI](src/FunAsrNet.Cli) also supports offline transcription and synthesis.

## Documentation and licensing

The detailed documents linked below are currently primarily in Chinese.

| Topic | Documentation |
|---|---|
| Models and precision | [Model manifest](doc/models.md) · [Original weights](doc/cpu-gpu-original-20261111.md) |
| Usage and deployment | [HTTP/WebSocket and PJSIP](doc/api.md) · [TTS](doc/tts.md) · [Deployment and HTTPS](doc/deployment.md) |
| Implementation and capacity | [Architecture](doc/architecture.md) · [Concurrency and memory](doc/concurrency-and-memory.md) |
| Performance and development | [Measurements and evidence](doc/performance.md) · [Development checks](doc/development.md) · [NuGet/Release workflow](doc/releases.md) |

Code is licensed under [Apache-2.0](LICENSE). Models and pronunciation assets retain their upstream terms: Huayan training-data licensing is listed as Unknown, and the AISHELL3 archive has no standalone model LICENSE. This project does not relicense those assets. See the [third-party notices](THIRD_PARTY_NOTICES.md) for provenance and the Vulkan binding license.
