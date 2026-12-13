// Run with Node.js 22+ and a trusted HTTPS service. Uses only a local PCM16 WAV.
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";

const [origin, path, repeats = "1", cutSeconds] = process.argv.slice(2);
if (!origin || !path || !/^[1-9]\d*$/.test(repeats))
  throw Error("Usage: node live.mjs HTTPS_ORIGIN MONO_WAV [REPEATS] [STOP_SECONDS]");
const url = new URL("/asr/stream", origin);
if (!["https:", "http:"].includes(url.protocol)) throw Error("Invalid origin");
const file = readFileSync(path);
if (file.toString("ascii", 0, 4) !== "RIFF" || file.toString("ascii", 8, 12) !== "WAVE")
  throw Error("Expected RIFF/WAVE");
let rate, audio;
for (let pos = 12; pos + 8 <= file.length; ) {
  const name = file.toString("ascii", pos, pos + 4);
  const size = file.readUInt32LE(pos + 4);
  pos += 8;
  if (pos + size > file.length) throw Error("Truncated WAV");
  if (name === "fmt ") {
    if (size < 16 || file.readUInt16LE(pos) !== 1 ||
        file.readUInt16LE(pos + 2) !== 1 || file.readUInt16LE(pos + 14) !== 16)
      throw Error("Expected mono 16-bit PCM");
    rate = file.readUInt32LE(pos + 4);
  }
  if (name === "data") audio = file.subarray(pos, pos + size);
  pos += size + (size & 1);
}
if (![16000, 48000].includes(rate) || !audio?.length || audio.length % 2)
  throw Error("Expected 16 or 48 kHz PCM16 samples");
if (cutSeconds !== undefined) {
  const bytes = 2 * Math.round(Number(cutSeconds) * rate);
  if (!Number.isSafeInteger(bytes) || bytes <= 0 || bytes > audio.length)
    throw Error("Stop point outside the recording");
  audio = audio.subarray(0, bytes);
}
const hash = createHash("sha256").update(audio).digest("hex");
const pauseOnly = process.env.ASR_PAUSE_ONLY === "1";
url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
url.search = new URLSearchParams({
  codec: "pcm16", rate, partials: true, live: true, adaptive: true, pauseOnly, silenceMs: 900,
});

// Read the same one-second service/board CPU and driver NPU samples as the web UI.
// Select only complete intervals between the first audio packet and "done".
async function monitor() {
  const abort = new AbortController();
  const samples = [];
  const feed = await fetch(new URL("/device/stream", origin), {signal: abort.signal});
  if (!feed.ok) throw Error("Device feed unavailable");
  const reader = feed.body.pipeThrough(new TextDecoderStream()).getReader();
  const reading = (async () => {
    let pending = "";
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const {device, sessions, ttsBusy} = JSON.parse(line.slice(6));
        samples.push({time: performance.now(), sessions, ttsBusy,
          cpu: device.cpu, serviceCpu: device.serviceCpu, npu: device.npu, npuPeak: device.npuPeak});
      }
    }
  })().catch(err => { if (!abort.signal.aborted) return err; });
  await delay(2500);
  return {
    report(start, end) {
      const rows = samples.filter((r, i) => i && samples[i-1].time >= start && r.time <= end);
      const values = key => rows.map(r => r[key]).filter(Number.isFinite);
      function mean(key) {
        const v = values(key);
        return v.length ? v.reduce((a,b) => a+b, 0) / v.length : null;
      }
      function max(key) {
        const v = values(key);
        return v.length ? Math.max(...v) : null;
      }
      return {intervals: rows.length, npuSamples: values("npu").length,
        cpu: mean("cpu"), serviceCpu: mean("serviceCpu"), servicePeak: max("serviceCpu"),
        npu: mean("npu"), npuPeak: max("npuPeak"),
        concurrent: rows.some(r => r.ttsBusy || r.sessions > 1)};
    },
    async close() {
      abort.abort();
      const error = await reading;
      if (error) throw error;
    },
  };
}

async function run(meter) {
  const health = await fetch(new URL("/health", origin), { signal: AbortSignal.timeout(5000) });
  if (!health.ok) throw Error("Service unavailable");
  const h = await health.json();
  if (h.asrBusy || h.ttsBusy || h.activeSessions) throw Error("Service busy");
  const duration = audio.length / (rate * 2);
  const events = [];
  let start, stop, firstPreview;
  const socket = new WebSocket(url);
  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error("Stream timeout")), 1000 * (duration + 120));
      socket.onclose = () => {
        clearTimeout(timer);
        reject(Error("Stream closed before done"));
      };
      socket.onerror = () => reject(Error("WebSocket failure"));
      socket.onmessage = async ({data}) => {
        try {
          const msg = JSON.parse(data);
          if (msg.event === "error") throw Error(msg.message || "ASR failure");
          if (msg.event === "ready") {
            if (process.env.ASR_HOTWORDS)
              socket.send(JSON.stringify({event: "config", hotwords: process.env.ASR_HOTWORDS}));
            start = performance.now();
            const bytes = rate / 25;
            for (let offset = 0; offset < audio.length; offset += bytes) {
              const wait = start + offset * 500 / rate - performance.now();
              if (wait > 0) await delay(wait);
              if (socket.readyState !== WebSocket.OPEN || socket.bufferedAmount > 128 * 1024)
                throw Error("WebSocket disconnected or congested");
              socket.send(audio.subarray(offset, offset + bytes));
            }
            await delay(Math.max(0, start + duration * 1000 - performance.now()));
            stop = performance.now();
            socket.send(JSON.stringify({event: "end"}));
            return;
          }
          const now = performance.now();
          if (msg.event === "partial" && msg.text && !firstPreview)
            firstPreview = {seconds: (now - start) / 1000, text: msg.text};
          if (msg.event === "final") events.push({...msg, clientAt: (now - start) / 1000});
          if (msg.event === "done") {
            if (stop == null) throw Error("Premature done");
            clearTimeout(timer);
            socket.onclose = null;
            const after = await fetch(new URL("/health", origin), {signal: AbortSignal.timeout(5000)});
            if (!after.ok) throw Error("Missing final counters");
            const end = await after.json();
            const runs = end.npuRuns == null || h.npuRuns == null ? null : end.npuRuns - h.npuRuns;
            console.log(JSON.stringify({
              runs, pauseOnly, firstPreview,
              decoderRuns: end.decoderNpuRuns == null || h.decoderNpuRuns == null ? null : end.decoderNpuRuns - h.decoderNpuRuns,
              asrThreads: h.asrThreads, vocabBlocks: h.npuVocabBlocks, q8Eight: h.q8Eight,
              load: meter?.report(start, now),
              rate, pcmSha256: hash, duration, engine: h.engine, hotwords: !!process.env.ASR_HOTWORDS,
              stopWait: (now - stop) / 1000, events, final: events.map(e => e.text).join(""),
            }));
            resolve();
          }
        } catch (err) { reject(err); }
      };
    });
  } finally {
    socket.close();
  }
}
const meter = process.env.ASR_TELEMETRY === "1" ? await monitor() : null;
try {
  for (let round = 0; round < Number(repeats); ++round) {
    if (round) await delay(300);
    await run(meter);
  }
} finally {
  await meter?.close();
}
