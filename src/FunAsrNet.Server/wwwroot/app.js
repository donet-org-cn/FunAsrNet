const $ = (id) => document.getElementById(id);
const seconds = (n) => `${Number(n).toFixed(2)} 秒`;
const tunnel = document.getElementById("tunnel-command");
if (tunnel)
  tunnel.textContent = `ssh -N -L 18080:127.0.0.1:18080 <用户名>@${location.hostname}`;
let current = null,
  wavBusy = false,
  ttsBusy = false,
  ttsUrl = null;
/**
 * 更新状态文本及错误样式。
 * @param id 目标元素编号
 * @param message 要展示的消息
 * @param error 是否显示错误样式
 */
function status(id, message, error = false) {
  $(id).textContent = message;
  $(id).classList.toggle("error", error);
}
/**
 * 切换当前示例面板。
 * @param id 面板编号：live、upload 或 tts
 */
function choosePanel(id) {
  if (!["live", "upload", "tts"].includes(id)) id = "live";
  for (const panel of document.querySelectorAll(".panel"))
    panel.hidden = panel.id !== id;
  for (const tab of document.querySelectorAll(".tab")) {
    const selected = tab.dataset.panel === id;
    tab.classList.toggle("selected", selected);
    if (selected) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
}
for (const tab of document.querySelectorAll(".tab"))
  tab.onclick = () => {
    location.hash = tab.dataset.panel;
  };
window.addEventListener("hashchange", () =>
  choosePanel(location.hash.slice(1)),
);
choosePanel(location.hash.slice(1));
/**
 * 刷新设备在线状态和推理忙闲信息。
 */
async function health() {
  try {
    const r = await fetch("/health", { cache: "no-store" });
    if (!r.ok) throw Error();
    const h = await r.json();
    status("health", `● 设备在线 · ${h.asrBusy ? "识别中" : "已就绪"}`);
    $("health").classList.add("ok");
  } catch {
    status("health", "设备暂未连接", true);
    $("health").classList.remove("ok");
  }
}
// 深链接和较长的合成面板会把设备卡片滚出视口，在顶端保留三项实时读数。
const compact = document.querySelector(".device-strip");
const summary = document.querySelector(".device");
const refreshStrip = () => {
  compact.classList.toggle("visible", summary.getBoundingClientRect().bottom <= 0);
};
window.addEventListener("scroll", refreshStrip, { passive: true });
window.addEventListener("resize", refreshStrip);
refreshStrip();
let lastSnapshot = 0;
let telemetry;
let previousRuns = null;
const mhz = (value) => value == null ? "" : `${value} MHz`;
const percent = (value) => `${Number(value).toFixed(1)}%`;
/**
 * 更新单项负载，区分缺少数据与实际空闲。
 * @param id 设备指标名称
 * @param value 使用百分比
 * @param detail 频率或使用容量
 */
function meter(id, value, detail = "") {
  const label = value == null ? "—" : percent(value);
  $(id + "-value").textContent = label;
  $(id + "-mini").textContent = label;
  $(id + "-detail").textContent = detail || (value == null ? "暂无读数" : "");
  $(id + "-bar").style.width = (value ?? 0) + "%";
}
/** 订阅设备状态，连接断开时清空过期计数。 */
function subscribe() {
  if (document.hidden || telemetry || !window.EventSource) return;
  telemetry = new EventSource("/device/stream");
  telemetry.onmessage = (event) => {
    const { device, sessions, queued, asrBusy, ttsBusy, npuRuns, decoderNpuRuns, meloNpuRuns } = JSON.parse(event.data);
    lastSnapshot = performance.now();
    const { cpu, serviceCpu, cpuMHz, npu, npuPeak, npuMHz, usedKiB, totalKiB } = device;
    meter("cpu", cpu, [
      "整机", serviceCpu == null ? "" : `本服务 ${percent(serviceCpu)}`, mhz(cpuMHz),
    ].filter(Boolean).join(" · "));
    meter("npu", npu, [
      mhz(npuMHz),
      device.npuPerCore?.length > 1 ? `各核 ${device.npuPerCore.map(percent).join(" / ")}` : npuPeak == null ? "" : `峰值 ${npuPeak}%`,
    ].filter(Boolean).join(" · "));
    // 设备负载有独立的统计窗口。用计数差值展示两次推送间实际完成的矩阵调用。
    const activity = $("npu-activity");
    activity.hidden = npuRuns == null;
    if (npuRuns != null) {
      const next = [npuRuns, meloNpuRuns ?? 0, decoderNpuRuns ?? 0];
      const delta = next.map((x, i) => previousRuns && x >= previousRuns[i] ? x - previousRuns[i] : null);
      activity.textContent = delta.includes(null)
        ? "NPU 已连接 · 正在统计调用"
        : `本次更新 · NPU 转写 ${delta[0]} 次${delta[2] ? `（含解码 ${delta[2]} 次）` : ""} · 合成 ${delta[1]} 次`;
      previousRuns = next;
    } else previousRuns = null;
    const gib = (kib) => (kib / 1048576).toFixed(2);
    meter("ram", totalKiB ? 100 * usedKiB / totalKiB : null,
      totalKiB ? `${gib(usedKiB)} / ${gib(totalKiB)} GiB` : "");
    status("device-state", "● 每秒更新");
    $("device-state").classList.add("online");
    status("device-time", new Date(device.timestamp).toLocaleTimeString("zh-CN", {hour12: false}));
    status("device-work", `会话 ${sessions} · 排队 ${queued}`);
    const work = [asrBusy && "识别中", ttsBusy && "合成中"].filter(Boolean);
    status("health", `● 设备在线 · ${work.join(" / ") || "已就绪"}`);
    $("health").classList.add("ok");
  };
  telemetry.onerror = resetMeters;
}
/** 断网时避免继续展示过期的负载数据。 */
function resetMeters() {
  lastSnapshot = 0;
  previousRuns = null;
  $("npu-activity").hidden = true;
  for (const id of ["cpu", "npu", "ram"]) meter(id, null);
  $("device-state").classList.remove("online");
  status("device-state", window.EventSource ? "等待重新连接" : "浏览器不支持实时推送");
  status("device-work", "暂无实时数据");
  status("device-time", "");
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) {
    telemetry?.close();
    telemetry = null;
    resetMeters();
  } else subscribe();
});
health();
if (!window.EventSource) resetMeters();
subscribe();
setInterval(() => {
  if (document.hidden || (lastSnapshot && performance.now() - lastSnapshot < 4500)) return;
  if (lastSnapshot || telemetry?.readyState === 2) {
    telemetry?.close();
    telemetry = null;
    resetMeters();
    subscribe();
  }
  health();
}, 5000);
const secure = window.isSecureContext && !!navigator.mediaDevices?.getUserMedia;
if (!secure) {
  $("secure-note").hidden = false;
  fetch("/demo/config")
    .then((r) => r.json())
    .then((c) => {
      if (c.httpsPort) {
        const link = new URL(location.href);
        link.protocol = "https:";
        link.port = c.httpsPort;
        link.hash = "live";
        $("https-link").href = link.href;
        $("https-link").hidden = false;
      }
    })
    .catch(() => {});
}
/**
 * 按本页面当前操作更新按钮状态，避免重复提交。
 */
function buttons() {
  $("live-words").disabled = !!current;
  $("pause-only").disabled = !!current;
  $("mic-enhance").disabled = !!current;
  $("wav-words").disabled = wavBusy;
  $("mic-start").disabled = !secure || !!current || wavBusy;
  $("sample-start").disabled = !!current || wavBusy;
  $("live-stop").disabled = !current || current.stopping;
  $("wav-submit").disabled =
    wavBusy || !!current || !$("wav-file").files.length;
}
buttons();
/**
 * 校验本次请求的专名提示，避免在 URL 或浏览器存储中留下热词。
 * @param id 热词输入框
 */
function hotwords(id) {
  const words = [...new Set($(id).value.split(/[,，、]/).map((w) => w.trim()).filter(Boolean))];
  if (words.length > 8 || words.some((w) => w.length > 16 ||
      !/^[\p{L}\p{Nd} .+-]+$/u.test(w) || !/[\p{L}\p{Nd}]/u.test(w)))
    throw Error("最多 8 个热词，每个最多 16 字。支持文字、数字、空格、加号、连字符和点。");
  return words.join(",");
}
/**
 * 提取服务错误说明。
 * @param r HTTP 响应对象
 */
async function responseError(r) {
  if (r.status === 429) return "会话或推理队列已满，请稍后再试。";
  if (r.status === 413) return "文件超过 32 MB，请使用较短的录音。";
  const text = await r.text();
  try {
    const data = JSON.parse(text);
    return typeof data === "string" ? data : data.detail || data.title || text;
  } catch {
    return text.slice(0, 300) || `请求失败（${r.status}）`;
  }
}
/**
 * 发送 PCM16 帧，发送积压时结束当前会话。
 * @param s 当前会话状态
 * @param bytes 可发送的音频字节视图
 */
function sendAudio(s, bytes) {
  if (s !== current || s.ws?.readyState !== WebSocket.OPEN) return;
  if (s.ws.bufferedAmount > 128 * 1024) {
    fail(s, "网络发送积压，已停止录音，请检查连接后重试。");
    return;
  }
  s.ws.send(bytes);
  s.sentSamples += bytes.byteLength / 2;
  const sent = s.sentSamples / s.rate;
  $("live-clock").textContent =
    `${String(Math.floor(sent / 60)).padStart(2, "0")}:${String(Math.floor(sent % 60)).padStart(2, "0")}`;
}
/**
 * 停止采集并释放音频节点和媒体设备。
 * @param s 需要释放的会话
 */
async function releaseAudio(s) {
  clearTimeout(s.sampleTimer);
  s.stream?.getTracks().forEach((t) => t.stop());
  s.source?.disconnect();
  s.node?.disconnect();
  s.gain?.disconnect();
  if (s.ctx && s.ctx.state !== "closed") await s.ctx.close().catch(() => {});
}
/**
 * 完成会话并恢复页面交互。
 * @param s 需要结束的会话
 */
async function finish(s) {
  clearTimeout(s.endTimer);
  await releaseAudio(s);
  if (current !== s) return;
  current = null;
  $("live-dot").classList.remove("active");
  $("level").value = 0;
  buttons();
  health();
}
/**
 * 记录会话错误并释放资源。
 * @param s 失败的会话
 * @param message 用户可读的错误说明
 */
function fail(s, message) {
  if (s !== current || s.failed) return;
  s.failed = true;
  status("live-status", message, true);
  s.ws?.close();
  finish(s);
}
/**
 * 连接实时转写接口，收到 ready 后才允许音频输入。
 * @param s 维护套接字、采样率及结果的会话状态
 */
async function connect(s) {
  const endpoint = new URL("/asr/stream", location.href);
  endpoint.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  endpoint.search = new URLSearchParams({
    codec: "pcm16",
    rate: s.rate,
    partials: "true",
    live: "true",
    adaptive: "true",
    pauseOnly: String($("pause-only").checked),
    silenceMs: "900",
  });
  s.ws = new WebSocket(endpoint);
  s.ws.binaryType = "arraybuffer";
  await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => {
      reject(Error("连接超时"));
      s.ws.close();
    }, 15000);
    s.ws.onerror = () => {
      clearTimeout(timeout);
      reject(Error("连接失败，设备可能正忙或暂时离线。"));
      fail(s, "连接失败，设备可能正忙或暂时离线。");
    };
    s.ws.onclose = () => {
      clearTimeout(timeout);
      reject(Error("连接已关闭"));
      if (current === s && !s.done && !s.failed)
        fail(s, "连接中断，请重新开始。");
    };
    s.ws.onmessage = (event) => {
      if (current !== s) return;
      const data = JSON.parse(event.data);
      if (data.event === "ready") {
        clearTimeout(timeout);
        if (s.words) s.ws.send(JSON.stringify({ event: "config", hotwords: s.words }));
        resolve();
        return;
      }
      if (data.event === "partial" || data.event === "final") {
        const scroll = $("live-scroll");
        const follow = scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop < 48;
        if (data.text) $("live-placeholder").hidden = true;
        if (data.event === "partial") {
          const verified = data.inferenceSeconds == null;
          if (!verified || !s.preview?.startsWith(data.text)) {
            s.preview = verified ? "" : data.text;
            $("live-partial").textContent = verified ? data.text : "预览 · " + data.text;
          }
        } else {
          s.preview = "";
          if (data.text) {
            const last = s.lastText;
            const separator = last && data.audioStartSeconds - s.lastEnd > 0.8
              ? "\n"
              : /[a-z0-9]$/i.test(last ?? "") && /^[a-z0-9]/i.test(data.text) ? " " : "";
            s.hasText = true;
            s.lastText = data.text;
            $("live-final").append(document.createTextNode(separator + data.text));
          }
          s.lastEnd = data.audioEndSeconds;
          $("live-partial").textContent = "";
        }
        if (follow) scroll.scrollTop = scroll.scrollHeight;
        const t = data.timing;
        const metrics = $("live-metrics");
        if (data.event === "partial") {
          metrics.textContent = data.inferenceSeconds == null
            ? "正在确认整句…"
            : "正在聆听 · 预览会随下文更新";
        } else if (t) {
          metrics.textContent = `已确认至 ${seconds(data.audioEndSeconds)} · 等待 ${seconds(t.endpointSeconds + t.waitSeconds)} · 编码 ${seconds(t.encoderSeconds)} · 解码 ${seconds(t.decoderSeconds)}${t.precomputed ? "（提前计算）" : ""}`
            + (t.npuRuns == null ? "" : ` · 本段 NPU ${t.npuRuns} 次`)
            + (t.decoderNpuRuns ? `（含解码 ${t.decoderNpuRuns} 次）` : "");
        } else {
          metrics.textContent = `最近${data.event === "partial" ? "预览" : "完整句"}识别耗时 ${seconds(data.inferenceSeconds)} · 音频 ${Number(data.audioStartSeconds).toFixed(1)}–${Number(data.audioEndSeconds).toFixed(1)} 秒`;
        }
      }
      if (data.event === "done") {
        s.done = true;
        $("live-partial").textContent = "";
        status(
          "live-status",
          s.hasText ? "转写完成" : "已结束，未检测到可识别语音",
        );
        if (s.stopTime)
          $("live-metrics").textContent +=
            ` · 停止后完成 ${seconds((performance.now() - s.stopTime) / 1000)}`;
        s.ws.close(1000, "finished");
        finish(s);
      }
    };
  });
}
/**
 * 启动录音或按真实时间发送标准样例。
 * @param sample 为 true 时使用样例，为 false 时使用麦克风
 */
async function begin(sample) {
  if (current || wavBusy) return;
  const s = { sentSamples: 0, hasText: false, stopping: true, rate: 16000 };
  current = s;
  $("live-final").textContent = "";
  $("live-partial").textContent = "";
  $("live-placeholder").hidden = false;
  $("live-clock").textContent = "00:00";
  $("live-metrics").textContent = $("pause-only").checked
    ? "低占用模式 · 停顿或结束录音后确认句子。"
    : "预览文字可能修订，复制时仅保留完整句。";
  status("live-status", sample ? "正在加载样例…" : "正在申请麦克风权限…");
  buttons();
  try {
    s.words = hotwords("live-words");
    let bytes;
    if (sample) {
      const r = await fetch("/sample.wav");
      if (!r.ok) throw Error("无法加载样例");
      const wav = await r.arrayBuffer();
      bytes = new Uint8Array(wav, 44);
    } else {
      // 安静近讲优先保留自然停顿，避免自动增益放大句间底噪。
      const enhance = $("mic-enhance").checked;
      s.stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          sampleRate: { ideal: 48000 },
          echoCancellation: enhance,
          noiseSuppression: enhance,
          autoGainControl: enhance,
        },
        video: false,
      });
      if (current !== s) {
        await releaseAudio(s);
        return;
      }
      // 固定采集图的目标采样率，避免由扬声器的默认频率决定上行音频格式。
      try {
        s.ctx = new AudioContext({ sampleRate: 48000 });
      } catch (error) {
        if (error.name !== "NotSupportedError") throw error;
        s.ctx = new AudioContext();
      }
      s.rate = s.ctx.sampleRate;
      await s.ctx.resume();
      await s.ctx.audioWorklet.addModule("/capture.js");
      s.source = s.ctx.createMediaStreamSource(s.stream);
      s.node = new AudioWorkletNode(s.ctx, "pcm-capture");
      s.gain = s.ctx.createGain();
      s.gain.gain.value = 0;
      s.node.port.onmessage = (e) => {
        if (e.data.stopped) {
          s.flushed?.();
          return;
        }
        if (e.data.bytes) sendAudio(s, e.data.bytes);
        if (current === s) $("level").value = e.data.peak || 0;
      };
      s.stream.getAudioTracks()[0].addEventListener("ended", () => {
        if (current === s && !s.stopping) stop();
      });
    }
    await connect(s);
    if (current !== s) return;
    s.stopping = false;
    buttons();
    $("live-dot").classList.add("active");
    status(
      "live-status",
      sample ? "样例按实时速度发送中…" : "正在聆听，请说普通话…",
    );
    if (sample) {
      let offset = 0;
      const start = performance.now();
      const tick = () => {
        if (current !== s || s.stopping) return;
        if (offset >= bytes.length) {
          stop();
          return;
        }
        const n = Math.min(640, bytes.length - offset);
        sendAudio(s, bytes.slice(offset, offset + n));
        offset += n;
        s.sampleTimer = setTimeout(
          tick,
          Math.max(0, offset / 32 - (performance.now() - start)),
        );
      };
      tick();
    } else s.source.connect(s.node).connect(s.gain).connect(s.ctx.destination);
  } catch (e) {
    fail(
      s,
      e.name === "NotAllowedError"
        ? "麦克风权限被拒绝，请在浏览器地址栏允许录音后重试。"
        : e.name === "NotFoundError"
          ? "未找到麦克风，请连接麦克风后重试。"
          : e.message,
    );
  }
}
/**
 * 刷新末尾音频后发送结束消息，等待最终识别结果。
 */
async function stop() {
  const s = current;
  if (!s || s.stopping) return;
  s.stopping = true;
  s.stopTime = performance.now();
  buttons();
  status("live-status", "正在完成最后一句…");
  clearTimeout(s.sampleTimer);
  try {
    if (s.node)
      await new Promise((resolve, reject) => {
        const timer = setTimeout(
          () => reject(Error("录音设备未能完成最后一帧，请重试。")),
          3000,
        );
        s.flushed = () => {
          clearTimeout(timer);
          resolve();
        };
        s.node.port.postMessage("stop");
      });
    if (current === s && s.ws.readyState === WebSocket.OPEN) {
      s.ws.send(JSON.stringify({ event: "end" }));
      s.endTimer = setTimeout(
        () => fail(s, "等待识别结果超时，请重试。"),
        120000,
      );
    }
    await releaseAudio(s);
  } catch (e) {
    fail(s, e.message);
  }
}
$("mic-start").onclick = () => begin(false);
$("sample-start").onclick = () => begin(true);
$("live-stop").onclick = stop;
window.addEventListener("pagehide", () => {
  if (current) {
    current.ws?.close();
    releaseAudio(current);
  }
});
$("wav-file").onchange = () => {
  const file = $("wav-file").files[0];
  $("file-name").textContent = file
    ? `${file.name} · ${(file.size / 1024).toFixed(0)} KB`
    : "最长 60 秒 · 最大 32 MB";
  status("wav-status", "选择文件后开始");
  buttons();
};
/**
 * 增量解码 UTF-8 并按行显示已完成的文件转写片段，连接中断时保留已经返回的文字。
 * @param response 长录音的分段响应
 */
async function readTranscription(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = "", result;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const data = JSON.parse(line);
        if (data.event === "done") result = data;
        if (data.event !== "segment") continue;
        $("wav-text").textContent = data.text;
        $("wav-text").classList.remove("placeholder");
        status("wav-status", `已识别 ${data.endSeconds.toFixed(1)} / ${data.audioSeconds.toFixed(1)} 秒`);
      }
    }
  } finally {
    reader.releaseLock();
  }
  if (!result) throw Error("识别中断，当前仅显示已完成的部分。");
  return result;
}
$("wav-submit").onclick = async () => {
  const file = $("wav-file").files[0];
  if (!file || current || wavBusy) return;
  if (file.size > 32 * 1024 * 1024) {
    status("wav-status", "文件超过 32 MB，请使用较短的录音。", true);
    return;
  }
  wavBusy = true;
  buttons();
  status("wav-status", "上传并识别中…");
  $("wav-metrics").textContent = "长录音将逐段返回。";
  $("wav-text").textContent = "";
  const started = performance.now();
  try {
    const words = hotwords("wav-words");
    const headers = { "Content-Type": "audio/wav", Accept: "application/x-ndjson" };
    if (words) headers["X-ASR-Hotwords"] = encodeURIComponent(words);
    const r = await fetch("/asr/wav?adaptive=true", {
      method: "POST",
      headers,
      body: file,
    });
    if (!r.ok) throw Error(await responseError(r));
    const data = r.headers.get("content-type")?.includes("application/x-ndjson")
      ? await readTranscription(r)
      : await r.json();
    $("wav-text").textContent = data.text || "未识别到文本";
    $("wav-text").classList.remove("placeholder");
    status("wav-status", "转写完成");
    $("wav-metrics").textContent =
      `音频 ${seconds(data.audioSeconds)} · 识别 ${seconds(data.inferenceSeconds)} · RTF ${Number(data.realTimeFactor).toFixed(3)} · 含上传总耗时 ${seconds((performance.now() - started) / 1000)}`
      + (data.npuRuns == null ? "" : ` · 编码 ${seconds(data.encoderSeconds)} · 解码 ${seconds(data.decoderSeconds)} · 全文 NPU ${data.npuRuns} 次`)
      + (data.decoderNpuRuns ? `（含解码 ${data.decoderNpuRuns} 次）` : "");
  } catch (e) {
    status("wav-status", e.message, true);
  } finally {
    wavBusy = false;
    buttons();
    health();
  }
};
/**
 * 更新合成文本的字符数量提示。
 */
function count() {
  $("char-count").textContent = `${$("tts-text").value.length} / 200`;
}
count();
$("tts-text").oninput = count;

let ttsSpeakerId = null;
let previewBusy = false;
const previewText = "你好，今天过得怎么样？";
const previewClips = new Map();
const previewPlayer = $("tts-preview-player");
let previewVersion = 0;

/** 切换声音时停止旧试听，过期响应不得替换当前声源。 */
function stopPreview() {
  previewVersion++;
  previewPlayer.pause();
  previewPlayer.removeAttribute("src");
  previewPlayer.hidden = true;
  $("tts-preview-status").textContent = previewText;
}

previewPlayer.onplay = () => $("tts-player").pause();
$("tts-player").onplay = () => previewPlayer.pause();

/** 从服务读取实际安装的音色，避免示例展示不存在的发音人。 */
async function loadVoices() {
  $("tts-submit").disabled = true;
  try {
    const response = await fetch("/tts/voices");
    if (!response.ok) throw Error(await responseError(response));
    const metadata = await response.json();
    const select = $("tts-voice");
    select.replaceChildren();
    for (const voice of metadata.voices) {
      const option = document.createElement("option");
      option.value = voice.id;
      option.textContent = voice.name;
      select.append(option);
    }
    select.value = ["melo-zh", "aishell3"].find((id) =>
      metadata.voices.some((voice) => voice.id === id),
    ) ?? metadata.defaults.voiceId;
    const speeds = new Map([["melo-zh", "0.92"]]);
    if (!select.value) throw Error("服务没有可用的发音人。");
    const rememberedSpeakers = new Map();
    let currentVoice;
    const library = new Map(metadata.voices.map((voice) => [voice.id, voice]));
    const presets = [
      ["melo-zh", 0, "MeloTTS 女声"],
      ["huayan-medium", 0, "华严"],
      ["aishell3", 25, "普通话 025"],
      ["aishell3", 31, "普通话 031"],
      ["aishell3", 75, "普通话 075"],
      ["aishell3", 173, "普通话 173"],
    ];
    for (const [id, number, name] of presets) {
      const voice = library.get(id);
      const speaker = voice?.speakers.find((item) => item.id === number);
      if (!speaker) continue;
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.voice = id;
      button.dataset.speaker = String(number);
      button.textContent = name;
      const info = document.createElement("small");
      info.textContent = `${voice.sampleRate / 1000} kHz · ${id === "melo-zh" ? "中英" : id === "aishell3" ? "电话" : "中文"}`;
      button.append(info);
      button.onclick = () => {
        rememberedSpeakers.set(id, number);
        select.value = id;
        updateSpeakers();
      };
      $("tts-presets").append(button);
    }
    $("tts-choices").hidden = $("tts-presets").childElementCount < 2;
    const multi = library.get("aishell3");
    if (multi?.speakers.length > 1) {
      const link = $("tts-all-voices");
      link.hidden = false;
      link.textContent = `查看全部 ${multi.speakers.length} 位普通话发音人 ↓`;
      link.onclick = () => {
        select.value = multi.id;
        updateSpeakers();
        $("tts-speaker-search").focus({ preventScroll: true });
        $("tts-picker").scrollIntoView({ block: "start" });
      };
    }
    // 只缓存当前页面内的固定公开试听句，用户输入始终按生成按钮发出。
    $("tts-preview").onclick = async () => {
      if (ttsBusy || previewBusy || ttsSpeakerId === null) return;
      const voice = currentVoice;
      const speakerId = ttsSpeakerId;
      const useNpu = voice.id === "melo-zh" && metadata.meloNpu && $("tts-backend").value === "npu";
      const key = [voice.id, speakerId, useNpu].join("/");
      const version = ++previewVersion;
      const request = {
        voiceId: voice.id, speakerId, text: previewText, sampleRate: voice.sampleRate,
        speed: voice.id === "melo-zh" ? 0.92 : 1, format: "wav", useNpu,
        natural: voice.id === "huayan-medium",
      };
      previewBusy = true;
      $("tts-preview").disabled = $("tts-submit").disabled = true;
      $("tts-player").pause();
      $("tts-preview-status").textContent = "正在准备试听…";
      try {
        if (!previewClips.has(key)) {
          const response = await fetch("/tts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(request),
          });
          if (!response.ok) throw Error(await responseError(response));
          const blob = await response.blob();
          if (version !== previewVersion) return;
          if (previewClips.size >= 8) {
            const firstKey = previewClips.keys().next().value;
            URL.revokeObjectURL(previewClips.get(firstKey));
            previewClips.delete(firstKey);
          }
          previewClips.set(key, URL.createObjectURL(blob));
        }
        previewPlayer.src = previewClips.get(key);
        previewPlayer.hidden = false;
        $("tts-preview-status").textContent = previewText;
        try {
          await previewPlayer.play();
        } catch {
          if (version === previewVersion)
            $("tts-preview-status").textContent = "请点击播放器试听";
        }
      } catch (error) {
        if (version === previewVersion) $("tts-preview-status").textContent = error.message;
      } finally {
        previewBusy = false;
        $("tts-preview").disabled = $("tts-submit").disabled = ttsBusy || ttsSpeakerId === null;
      }
    };
    $("tts-backend").onchange = stopPreview;
    /** 更新列表选中样式和合成发音人提示，不触发合成请求。 */
    function updateSpeakerSelection() {
      const speaker = currentVoice.speakers.find(
        (item) => item.id === ttsSpeakerId,
      );
      rememberedSpeakers.set(currentVoice.id, ttsSpeakerId);
      for (const input of $("tts-speaker").querySelectorAll("input")) {
        input.checked = Number(input.value) === ttsSpeakerId;
        input.parentElement.classList.toggle("selected", input.checked);
      }
      for (const item of $("tts-presets").children) {
        const selected = item.dataset.voice === currentVoice.id && Number(item.dataset.speaker) === ttsSpeakerId;
        item.setAttribute("aria-pressed", String(selected));
      }
      $("tts-speaker-selected").textContent = speaker
        ? `当前选择：${speaker.name}（编号 ${speaker.id}）`
        : "当前音色库没有可用的发音人。";
      $("tts-preview").disabled = $("tts-submit").disabled = ttsBusy || previewBusy || !speaker;
    }
    /** 按真实名称和编号筛选可见列表，保留当前合成发音人。 */
    function renderSpeakers() {
      const query = $("tts-speaker-search").value.trim().toLocaleLowerCase();
      const matches = currentVoice.speakers.filter((speaker) =>
        `${speaker.id} ${speaker.name} ${speaker.sourceId ?? ""}`
          .toLocaleLowerCase()
          .includes(query),
      );
      const fragment = document.createDocumentFragment();
      for (const speaker of matches) {
        const label = document.createElement("label");
        label.className = "speaker-option";
        const input = document.createElement("input");
        input.type = "radio";
        input.name = "tts-speaker";
        input.value = speaker.id;
        input.onchange = () => {
          stopPreview();
          ttsSpeakerId = speaker.id;
          updateSpeakerSelection();
        };
        const name = document.createElement("span");
        name.textContent = speaker.name;
        label.append(input, name);
        fragment.append(label);
      }
      $("tts-speaker").replaceChildren(fragment);
      $("tts-speaker-count").textContent = query
        ? `${matches.length} / ${currentVoice.speakers.length} 位匹配`
        : `共 ${currentVoice.speakers.length} 位 · 点击选择`;
      $("tts-speaker-empty").hidden = matches.length > 0;
      updateSpeakerSelection();
    }
    /** 根据音色库刷新真实发音人，恢复该库上一次选择。 */
    function updateSpeakers() {
      stopPreview();
      const voice = metadata.voices.find((item) => item.id === select.value);
      if (currentVoice) speeds.set(currentVoice.id, $("tts-speed").value);
      currentVoice = voice;
      $("tts-speed").value = speeds.get(voice.id) ?? "1";
      $("tts-style").hidden = voice.id !== "huayan-medium";
      $("tts-acceleration").hidden = voice.id !== "melo-zh" || !metadata.meloNpu;
      const preferred =
        rememberedSpeakers.get(voice.id) ?? voice.defaultSpeakerId;
      ttsSpeakerId =
        voice.speakers.find((speaker) => speaker.id === preferred)?.id ??
        voice.speakers[0]?.id ??
        null;
      $("tts-speaker-search").value = "";
      $("tts-speaker-search").disabled = voice.speakers.length < 2;
      $("tts-picker").hidden = voice.speakers.length < 2;
      $("tts-rate").value = String(voice.sampleRate);
      $("tts-voice-info").textContent =
        `${voice.name} · 原生 ${voice.sampleRate.toLocaleString()} Hz` +
        (voice.id === "melo-zh" ? " · 中英混读，适合试听。生成较慢，追求速度可切换到华严。" : "") +
        (voice.sampleRate === 8000
          ? " · 适合电话，调高输出采样率不会增加原有音质。"
          : "");
      $("tts-speaker-prev").disabled = voice.speakers.length < 2;
      $("tts-speaker-next").disabled = voice.speakers.length < 2;
      renderSpeakers();
      const checked = $("tts-speaker").querySelector("input:checked");
      if (checked) {
        const list = $("tts-speaker");
        list.scrollTop += checked.getBoundingClientRect().top - list.getBoundingClientRect().top - 24;
      }
    }
    /**
     * 按完整列表切换发音人，清除搜索以展示选中项。
     * @param offset 切换方向，上一位为 -1，下一位为 1。
     */
    function changeSpeaker(offset) {
      stopPreview();
      const speakers = currentVoice.speakers;
      if (!speakers.length) return;
      const index = speakers.findIndex(
        (speaker) => speaker.id === ttsSpeakerId,
      );
      ttsSpeakerId =
        speakers[(index + offset + speakers.length) % speakers.length].id;
      $("tts-speaker-search").value = "";
      renderSpeakers();
      $("tts-speaker")
        .querySelector("input:checked")
        ?.scrollIntoView({ block: "nearest" });
    }
    $("tts-speaker-search").oninput = renderSpeakers;
    $("tts-speaker-prev").onclick = () => changeSpeaker(-1);
    $("tts-speaker-next").onclick = () => changeSpeaker(1);
    select.onchange = updateSpeakers;
    updateSpeakers();
  } catch (error) {
    $("tts-speaker-count").textContent = "发音人加载失败";
    status("tts-status", error.message, true);
  }
}
loadVoices();
$("tts-submit").onclick = async () => {
  if (ttsBusy || previewBusy) return;
  const text = $("tts-text").value.trim();
  if (!text) {
    status("tts-status", "请先输入朗读文本。", true);
    return;
  }
  stopPreview();
  $("tts-preview").disabled = true;
  ttsBusy = true;
  $("tts-submit").disabled = true;
  status("tts-status", $("tts-voice").value === "melo-zh"
    ? "正在合成 MeloTTS 女声，长句需要更多时间…"
    : "正在生成语音…");
  $("tts-player").pause();
  $("tts-player").removeAttribute("src");
  $("tts-player").load();
  $("tts-download").hidden = true;
  if (ttsUrl) {
    URL.revokeObjectURL(ttsUrl);
    ttsUrl = null;
  }
  try {
    const request = {
      text,
      speed: Number($("tts-speed").value),
      sampleRate: Number($("tts-rate").value),
      format: "wav",
      voiceId: $("tts-voice").value,
      speakerId: ttsSpeakerId,
      natural: !$("tts-style").hidden && $("tts-prosody").value === "natural",
      useNpu: !$("tts-acceleration").hidden && $("tts-backend").value === "npu",
      volume: Number($("tts-volume").value),
      seed: Number($("tts-seed").value),
      noiseScale: Number($("tts-noise").value),
      durationNoise: Number($("tts-duration-noise").value),
    };
    const invalid = document.querySelector("#tts input:invalid");
    if (invalid) {
      invalid.reportValidity();
      throw Error("请检查高级参数的取值范围。");
    }
    const r = await fetch("/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(request),
    });
    if (!r.ok) throw Error(await responseError(r));
    const blob = await r.blob();
    ttsUrl = URL.createObjectURL(blob);
    $("tts-player").src = ttsUrl;
    $("tts-download").href = ttsUrl;
    $("tts-download").hidden = false;
    status(
      "tts-status",
      `生成完成 · ${request.natural ? "自然朗读 · " : ""}${request.voiceId} / ${request.speakerId} 号，点击播放试听`,
    );
    $("tts-metrics").textContent =
      `${request.useNpu ? "NPU + CPU" : "CPU"} · 生成耗时 ${seconds(r.headers.get("X-Inference-Seconds"))} · 音频时长 ${seconds(r.headers.get("X-Audio-Seconds"))} · ${(blob.size / 1024).toFixed(1)} KB`;
  } catch (e) {
    status("tts-status", e.message, true);
  } finally {
    ttsBusy = false;
    $("tts-preview").disabled = $("tts-submit").disabled = ttsSpeakerId === null;
  }
};
/**
 * 复制指定结果并显示操作状态。
 * @param id 结果元素编号
 * @param button 显示操作反馈的按钮
 */
async function copy(id, button) {
  const text = $(id).textContent;
  if (!text) return;
  try {
    if (navigator.clipboard && window.isSecureContext)
      await navigator.clipboard.writeText(text);
    else {
      const input = document.createElement("textarea");
      input.value = text;
      input.style.position = "fixed";
      input.style.opacity = 0;
      document.body.append(input);
      input.select();
      const ok = document.execCommand("copy");
      input.remove();
      if (!ok) throw Error();
    }
    button.textContent = "已复制";
  } catch {
    button.textContent = "请选中文字复制";
  }
  setTimeout(() => (button.textContent = "复制结果"), 1800);
}
$("live-copy").onclick = (e) => copy("live-final", e.target);
$("wav-copy").onclick = (e) => copy("wav-text", e.target);
