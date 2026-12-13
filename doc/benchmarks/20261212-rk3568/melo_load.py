"""Measure warm MeloTTS throughput and CPU/NPU utilization on a single-core NPU RK3568."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import threading
import time
import urllib.request


TEXTS = ["你好，今天过得怎么样？", "您好，您的快递已经送到了。", "请稍等一下。"]
LOAD = Path("/sys/kernel/debug/rknpu/load")
TICKS = os.sysconf("SC_CLK_TCK")
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def health(url):
    with CLIENT.open(url + "/health", timeout=6) as response:
        return json.load(response)


def counters(pid):
    rows = []
    for line in Path("/proc/stat").read_text().splitlines():
        if not line.startswith("cpu"):
            break
        values = list(map(int, line.split()[1:9]))
        rows.append((sum(values), values[3] + values[4]))
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
    return time.monotonic(), rows, int(fields[11]) + int(fields[12])


def read_npu():
    return int(re.search(r"(\d+)\s*%", LOAD.read_text()).group(1))


def sample_load(stop, samples):
    while not stop.is_set():
        samples.append(read_npu())
        stop.wait(0.05)


def measure(url, pid, tag):
    before = health(url)
    if before["status"] != "ready" or any(before[key] for key in
            ("activeSessions", "asrBusy", "ttsBusy", "asrQueued", "ttsQueued")):
        raise RuntimeError("Service is busy or not ready")
    payload = dict(text=TEXTS[int(tag[0])], voiceId="melo-zh", format="wav",
                   speed=0.92, sampleRate=44100, seed=1, noiseScale=0.667,
                   durationNoise=0.8, useNpu=tag[1] == "n")
    request = urllib.request.Request(url + "/tts", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    samples = []
    stop = threading.Event()
    worker = threading.Thread(target=sample_load, args=(stop, samples))
    worker.start()
    try:
        start, initial, ticks0 = counters(pid)
        with CLIENT.open(request, timeout=95) as response:
            audio = response.read()
            elapsed = float(response.headers["X-Inference-Seconds"])
            duration = float(response.headers["X-Audio-Seconds"])
            backend = response.headers["X-TTS-Backend"]
        end, final, ticks1 = counters(pid)
    finally:
        stop.set()
        worker.join()
    runs = health(url)["meloNpuRuns"] - before["meloNpuRuns"]
    if (runs > 0) != payload["useNpu"] or len(initial) != len(final):
        raise RuntimeError("Unexpected device activity or CPU topology change")
    cpu = [round(100 * (1 - (y - x) / max(1, b - a)), 2)
           for (a, x), (b, y) in zip(initial, final)]
    seconds = (ticks1 - ticks0) / TICKS
    return audio, dict(tag=tag, backend=backend, audio=duration, seconds=elapsed,
                       total=round(end - start, 4), cpu=cpu[0], cores=cpu[1:],
                       cpuSeconds=seconds, serviceCpu=round(100 * seconds / (end - start) / (len(cpu) - 1), 2),
                       npu=round(statistics.mean(samples), 2), peak=max(samples), samples=len(samples),
                       runs=runs, temperature=int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000,
                       hash=hashlib.sha256(audio).hexdigest(), load=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin", help="Local address of the speech server on this board")
    parser.add_argument("pid", type=int, help="Host PID of the dotnet process")
    parser.add_argument("output", type=Path, help="New directory for timings and WAV files")
    parser.add_argument("--cpu", action="store_true", help="Also synthesize FP32 controls")
    args = parser.parse_args()
    read_npu()
    counters(args.pid)
    args.output.mkdir(mode=0o700)
    tags = ["0n", "0n1", "1n", "2n", "0n2"]
    if args.cpu:
        tags.extend(["0c", "1c", "2c"])
    with (args.output / "measurements.jsonl").open("x", encoding="utf-8") as log:
        for tag in tags:
            wav, row = measure(args.origin.rstrip("/"), args.pid, tag)
            (args.output / (tag + ".wav")).write_bytes(wav)
            print(json.dumps(row), file=log, flush=True)
            print(tag, row["seconds"], row["serviceCpu"], row["npu"], row["runs"], flush=True)
            time.sleep(0.35)
