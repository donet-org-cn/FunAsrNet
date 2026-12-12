"""Time a running ASR/TTS service and retain the exact WAV responses for comparison."""
import argparse
import hashlib
import io
import json
import pathlib
import time
import urllib.request
import wave

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("url")
parser.add_argument("tests", type=pathlib.Path)
parser.add_argument("output", type=pathlib.Path)
parser.add_argument("--rounds", type=int, default=3)
parser.add_argument("--task", choices=("asr", "tts", "both"), default="both")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

recognition = {
    "asr_example": "欢迎大家来到魔搭社区进行体验。",
    "sample": "我想问我在滨海新区有房",
    "hotword": "国务院发展研究中心市场经济研究所副所长邓郁松认为",
}
synthesis = {
    "hello": ("你好。", 1, 0.0, 0.0),
    "welcome": ("您好，欢迎致电。", 1, 0.667, 0.8),
    "help": ("您好，欢迎致电，请问有什么可以帮您？", 1234, 0.667, 0.8),
}


def get_health():
    with urllib.request.urlopen(args.url + "/health", timeout=10) as response:
        return json.loads(response.read().decode())


def run_case(name, iteration):
    if name in recognition:
        payload = (args.tests / (name + ".wav")).read_bytes()
        route, content_type = "/asr/wav", "audio/wav"
    else:
        text, seed, noise, duration = synthesis[name]
        payload = json.dumps(dict(text=text, seed=seed, noiseScale=noise, durationNoise=duration,
                                  sampleRate=22050, format="wav")).encode()
        route, content_type = "/tts", "application/json"
    request = urllib.request.Request(args.url + route, data=payload, headers={"Content-Type": content_type})
    before = get_health()
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=240) as response:
        body, headers = response.read(), response.headers
    wall = time.perf_counter() - start
    after = get_health()
    row = dict(case=name, iteration=iteration, wall=wall, npuRuns=after.get("npuRuns", 0) - before.get("npuRuns", 0))
    if name in recognition:
        data = json.loads(body.decode())
        row.update(seconds=data["requestSeconds"], audio=data["audioSeconds"], text=data["text"],
                   encoder=data["encoderSeconds"], decoder=data["decoderSeconds"])
        if row["text"] != recognition[name] or ("npu" in before["engine"] and row["npuRuns"] <= 0):
            raise ValueError(row)
    else:
        with wave.open(io.BytesIO(body), "rb") as audio:
            if audio.getnchannels() != 1 or audio.getframerate() != 22050 or audio.getsampwidth() != 2:
                raise ValueError("Unexpected output format")
            length = audio.getnframes() / audio.getframerate()
        digest = hashlib.sha256(body).hexdigest()
        target = args.output / (name + ".wav")
        if iteration == 0:
            target.write_bytes(body)
        elif body != target.read_bytes():
            raise ValueError("Seeded synthesis was not repeatable for " + name)
        row.update(seconds=float(headers["X-Inference-Seconds"]), audio=length, wavSha256=digest)
    return row


cases = ([] if args.task == "tts" else list(recognition)) + ([] if args.task == "asr" else list(synthesis))
with (args.output / (args.task + ".jsonl")).open("w", encoding="utf-8") as log:
    print(json.dumps(dict(health=get_health()), ensure_ascii=False), file=log, flush=True)
    for iteration in range(args.rounds + 1):
        for name in (cases if iteration % 2 == 0 else reversed(cases)):
            row = run_case(name, iteration)
            print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
            print(iteration, name, row["seconds"], flush=True)
