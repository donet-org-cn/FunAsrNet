"""Export a local SenseVoiceSmall CTC head for optional Mandarin speculation.

The full Fun-ASR model verifies every proposal. No audio or transcripts are used.
"""

import argparse
import json
import struct
from pathlib import Path

import torch


def export(source, destination):
    model = torch.load(source / "model.pt", weights_only=True, map_location="cpu", mmap=True)
    tokens = json.loads((source / "tokens.json").read_text(encoding="utf-8"))
    weight, bias = model["ctc.ctc_lo.weight"], model["ctc.ctc_lo.bias"]
    if weight.shape != (len(tokens), 512) or bias.shape != (len(tokens),):
        raise ValueError("Expected the 512-channel SenseVoiceSmall CTC head")
    ids = [i for i, token in enumerate(tokens) if len(token) == 1 and "\u4e00" <= token <= "\u9fff"]
    if not 1 <= len(ids) <= 16384:
        raise ValueError("Unexpected number of Chinese characters")
    w = weight[ids].half()
    b = bias[ids].float()
    if not torch.isfinite(w).all() or not torch.isfinite(b).all():
        raise ValueError("Non-finite CTC head")
    with destination.open("wb") as stream:
        stream.write(struct.pack("<4sI", b"FAD1", len(ids)))
        stream.write("".join(tokens[i] for i in ids).encode("utf-16-le"))
        stream.write(b.numpy().astype("<f4").tobytes())
        stream.write(w.numpy().astype("<f2").tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.source, args.destination)
