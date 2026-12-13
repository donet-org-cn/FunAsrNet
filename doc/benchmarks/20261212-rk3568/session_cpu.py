"""Measure CPU time over each WebSocket ASR session on an otherwise idle board."""

import argparse
import json
from pathlib import Path
import time

from asr_load import TICKS, counters, health


def monitor(origin, pid, count):
    deadline = time.monotonic() + 180
    start = last = None
    while count and time.monotonic() < deadline:
        status = health(origin)
        stamp, rows, ticks = counters(pid)
        if status["activeSessions"] > 1 or status["ttsBusy"]:
            raise RuntimeError("Other sessions active")
        if status["activeSessions"]:
            if last is None:
                raise RuntimeError("Start sampling before the test client")
            if start is None:
                start = last
        elif start is not None and not status["asrBusy"]:
            clock0, ticks0, runs0 = start
            elapsed = stamp - clock0
            seconds = (ticks - ticks0) / TICKS
            yield dict(wallSeconds=round(elapsed, 4), cpuSeconds=seconds,
                       serviceCpu=round(seconds * 100 / ((len(rows) - 1) * elapsed), 2),
                       runs=status["npuRuns"] - runs0)
            start = None
            count -= 1
        last = stamp, ticks, status["npuRuns"]
        time.sleep(0.1)
    if count:
        raise TimeoutError("Missing sessions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin")
    parser.add_argument("pid", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as log:
        for row in monitor(args.origin, args.pid, args.count):
            print(json.dumps(row), file=log, flush=True)
            print(row, flush=True)
