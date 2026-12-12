"""Run the same WAV/HTTP and Vulkan test sets against two release builds."""
from pathlib import Path
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
import wave
from array import array


def run_checked(cmd, out):
    with out.open("w", encoding="utf-8") as f:
        subprocess.run(cmd, stdout=f, check=True)


def rows(path):
    return list(map(json.loads, path.read_text(encoding="utf-8-sig").splitlines()))


def measure_service(label, version, args, scripts, out):
    dest = out / label
    dest.mkdir(parents=True, exist_ok=True)
    url = "http://127.0.0.1:18237"
    server = args.bin / version / "FunAsrNet.Server.dll"
    env = dict(os.environ, Speech__Threads="4", Speech__AsrWorkers="1", Speech__TtsWorkers="1",
               Speech__AsrBackend="cpu", DOTNET_NOLOGO="1")
    with (dest / "server.log").open("wb") as log:
        cmd = ["dotnet", str(server), "--models", str(args.models), "--lexicon",
               str(args.models / "mandarin-lexicon.json"), "--urls", url]
        p = subprocess.Popen(cmd, stdout=log, stderr=log, env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            for _ in range(120):
                if p.poll() is not None:
                    raise RuntimeError((dest / "server.log").read_text(encoding="utf8", errors="replace")[-1500:])
                try:
                    with urllib.request.urlopen(url + "/health", timeout=3) as f:
                        health = json.load(f)
                    if health["status"] == "ready":
                        break
                except OSError:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError(label)
            assert health["threads"] == 4 and health["engine"] == "pure-csharp"
            assert p.poll() is None
            asr_cases = [] if args.only == "tts" else [("primary", args.wav, 3), ("extra", args.extra, 1)]
            for group, folder, count in asr_cases:
                target = dest / (group + ".jsonl")
                cmd = [sys.executable, str(scripts / "short_asr.py"), url, str(folder), str(target), "--rounds", str(count)]
                if group == "extra":
                    cmd.append("--all-wav")
                if label != "A1":
                    cmd += ["--reference", str(out / "A1" / target.name)]
                run_checked(cmd, dest / (group + ".log"))
                measured = [r for r in rows(target) if r.get("iteration")]
                print(label, group, len(measured), round(statistics.median(r['wall'] for r in measured), 4), flush=True)
            cmd = [sys.executable, str(scripts / "speech_http.py"), url, str(args.wav), str(dest), "--task", "tts", "--rounds", str(args.tts_rounds)]
            run_checked(cmd, dest / "tts.log")
            print(label, "tts complete", flush=True)
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=20)


def measure_vulkan(label, version, args, out):
    dest = out / label
    dest.mkdir(parents=True, exist_ok=True)
    bench = args.bin / (version + "bench") / "FunAsrNet.Benchmarks.dll"
    for name in ("asr_example", "sample", "hotword"):
        with wave.open(str(args.wav / (name + ".wav")), "rb") as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
            pcm = array("h", wav.readframes(wav.getnframes()))
        f32 = out / (name + ".f32")
        f32.write_bytes(array("f", (v / 32768 for v in pcm)).tobytes())
        target = dest / ("gpu-" + name + ".jsonl")
        cmd = ["dotnet", str(bench), "asr", str(args.models), str(f32), "4", "--vulkan"]
        run_checked(cmd, target)
        a = [r for r in rows(target) if r["kind"] == "asr" and not r["warmup"]]
        assert len(a) == 4 and all("vulkan" in r["engine"] for r in a)
        print(label, "Vulkan", name, round(statistics.median(r["seconds"] for r in a), 4), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bin", "models", "wav", "extra", "output", "scripts"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--only", choices=["cpu", "vulkan", "tts"])
    parser.add_argument("--tts-rounds", type=int, default=3)
    parser.add_argument("--labels", nargs="+", default=["A1","B1","B2","A2"])
    args = parser.parse_args()
    if sys.byteorder != "little" or array("f").itemsize != 4:
        raise RuntimeError("This benchmark requires little-endian float32")
    if not all(label.startswith(("A", "B")) and label[1:].isdigit() for label in args.labels):
        parser.error("Each label must start with A or B and end with a number")
    for mode in ("cpu", "vulkan"):
        if args.only and args.only != mode and not (mode == "cpu" and args.only == "tts"):
            continue
        for label in args.labels:
            version = "old" if label.startswith("A") else "new"
            if mode == "cpu":
                measure_service(label, version, args, args.scripts, args.output)
            else:
                measure_vulkan(label, version, args, args.output)
