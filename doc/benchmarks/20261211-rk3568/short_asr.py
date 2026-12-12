"""Measure complete WAV requests. Run an unchanged service first to get the reference JSONL."""
import argparse
import hashlib
import io
import json
import pathlib
import time
import urllib.request
import wave

CASES = [
    ("welcome-2s", "asr_example", 0, 2),
    ("market-3s", "hotword", 1.1, 3),
    ("asr_example", "asr_example", 0, None),
    ("market-5.9s", "hotword", 0.35, 5.9),
    ("sample", "sample", 0, None),
    ("hotword", "hotword", 0, None),
]


def clip(folder, source, offset, duration):
    data = (folder / (source + ".wav")).read_bytes()
    if duration is None:
        return data
    with wave.open(io.BytesIO(data), "rb") as wav:
        params = wav.getparams()
        wav.setpos(round(offset * params.framerate))
        samples = wav.readframes(round(duration * params.framerate))
    dest = io.BytesIO()
    with wave.open(dest, "wb") as wav:
        wav.setparams(params)
        wav.writeframes(samples)
    return dest.getvalue()


def health(url):
    with urllib.request.urlopen(url + "/health", timeout=10) as response:
        return json.load(response)


def measure(args):
    inputs = [(key, clip(args.wav, source, start, length)) for key, source, start, length in CASES]
    expected = {}
    if args.reference:
        for line in args.reference.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if "case" in row:
                expected[row["case"]] = (row["wavSha256"], row["text"])
        if set(expected) != {key for key, _ in inputs}:
            raise ValueError("Reference does not cover every WAV")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", encoding="utf-8") as log:
        first = health(args.url)
        print(json.dumps(dict(health=first), ensure_ascii=False), file=log, flush=True)
        for iteration in range(args.rounds + 1):
            sequence = inputs if iteration % 2 == 0 else reversed(inputs)
            for key, payload in sequence:
                before = health(args.url)
                request = urllib.request.Request(args.url + "/asr/wav", data=payload, headers={"Content-Type": "audio/wav"})
                start = time.perf_counter()
                with urllib.request.urlopen(request, timeout=180) as response:
                    body = response.read()
                elapsed = time.perf_counter() - start
                result = json.loads(body.decode("utf-8"))
                runs = health(args.url).get("npuRuns", 0) - before.get("npuRuns", 0)
                row = dict(case=key, iteration=iteration, wall=elapsed, audio=result["audioSeconds"], text=result["text"],
                           encoder=result["encoderSeconds"], decoder=result["decoderSeconds"], request=result["requestSeconds"],
                           npuRuns=runs, wavSha256=hashlib.sha256(payload).hexdigest())
                print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
                current = (row["wavSha256"], row["text"])
                if current != expected.setdefault(key, current) or ("npu" in first["engine"] and runs <= 0):
                    raise ValueError(row)
                print(iteration, key, round(elapsed, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("wav", type=pathlib.Path)
    parser.add_argument("output", type=pathlib.Path)
    parser.add_argument("--reference", type=pathlib.Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--all-wav", action="store_true", help="Use every WAV in the directory without clipping")
    options = parser.parse_args()
    if options.all_wav:
        CASES = [(f.stem, f.stem, 0, None) for f in sorted(options.wav.glob("*.wav"))]
        if not CASES:
            parser.error("No WAV files found")
    measure(options)
