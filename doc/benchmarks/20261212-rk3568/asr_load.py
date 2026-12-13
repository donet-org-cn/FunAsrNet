"""Measure warm ASR latency and CPU/NPU utilization on a single-core NPU RK3568."""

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


LOAD = Path("/sys/kernel/debug/rknpu/load")
TICKS = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else None
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def health(url):
    with CLIENT.open(url + "/health", timeout=6) as response:
        return json.load(response)


def counters(pid):
    if not TICKS or not Path("/proc/stat").is_file():
        raise RuntimeError("Run the sampler on the Linux board with /proc mounted")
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


def measure(url, pid, path):
    audio = path.read_bytes()
    before = health(url)
    if before["status"] != "ready" or any(before[key] for key in
            ("activeSessions", "asrBusy", "ttsBusy", "asrQueued", "ttsQueued")):
        raise RuntimeError("Service is busy or not ready")
    request = urllib.request.Request(url + "/asr/wav", data=audio, headers={"Content-Type": "audio/wav"})
    samples = []
    stop = threading.Event()

    def observe():
        while not stop.is_set():
            samples.append(read_npu())
            stop.wait(0.05)

    worker = threading.Thread(target=observe)
    worker.start()
    try:
        start, initial, ticks0 = counters(pid)
        with CLIENT.open(request, timeout=95) as response:
            result = json.load(response)
        end, final, ticks1 = counters(pid)
    finally:
        stop.set()
        worker.join()
    after = health(url)
    runs = after["npuRuns"] - before["npuRuns"]
    if after["meloNpuRuns"] != before["meloNpuRuns"] or len(initial) != len(final):
        raise RuntimeError("Unexpected device activity or CPU topology change")
    cpu = [round(100 * (1 - (y - x) / max(1, b - a)), 2)
           for (a, x), (b, y) in zip(initial, final)]
    seconds = (ticks1 - ticks0) / TICKS
    return dict(sha256=hashlib.sha256(audio).hexdigest(), text=result["text"],
                audio=result["audioSeconds"], encoder=result["encoderSeconds"],
                decoder=result["decoderSeconds"], inference=result["inferenceSeconds"],
                total=round(end - start, 5), cpu=cpu[0], cpuSeconds=seconds,
                serviceCpu=round(100 * seconds / (end - start) / (len(cpu) - 1), 2),
                npu=round(statistics.mean(samples), 2), peak=max(samples), runs=runs,
                temperature=int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000,
                samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin")
    parser.add_argument("pid", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("waves", type=Path, nargs="+")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    counters(args.pid)
    read_npu()
    with args.output.open("x", encoding="utf-8") as log:
        for index in range(args.repeats):
            for wave in args.waves[::1 if index % 2 == 0 else -1]:
                row = measure(args.origin, args.pid, wave)
                print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
                fields = ("audio", "encoder", "decoder", "total", "cpuSeconds", "serviceCpu", "cpu", "npu", "peak", "runs")
                print(index, *(round(row[k], 3) for k in fields), flush=True)
                time.sleep(0.35)
