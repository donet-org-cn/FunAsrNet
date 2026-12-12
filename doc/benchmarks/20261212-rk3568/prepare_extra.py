"""Build the extra Mandarin latency set from two local audio files."""
import argparse
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly


def prepare(vad, mandarin, output):
    speech, rate = sf.read(vad, dtype="int16")
    if rate != 16000 or speech.ndim != 1:
        raise ValueError("Expected mono PCM at 16 kHz")
    output.mkdir(exist_ok=True, parents=True)
    block = 6 * rate
    for i, offset in enumerate(range(0, len(speech), block)):
        sf.write(output / f"vad-{i:02d}.wav", speech[offset:offset + block], rate, subtype="PCM_16")
    samples, rate = sf.read(mandarin)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    sf.write(output / "sv-zh.wav", resample_poly(samples, 16000, rate), 16000, subtype="PCM_16")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vad_example", type=Path)
    parser.add_argument("zh_mp3", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.vad_example, args.zh_mp3, args.output)
