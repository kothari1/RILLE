"""Record a bounded wait for the existing shared GPU admission criteria."""

import argparse
import json
import time
from pathlib import Path

from .rss_rollout_guard import ADMISSION_MODES, GpuProbe, refusal, sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--admission-mode", choices=ADMISSION_MODES, default="timed")
    args = parser.parse_args()
    started = time.monotonic()
    with args.output.open("x", encoding="utf-8") as stream:
        probe = None
        try:
            while True:
                try:
                    probe = probe or GpuProbe()
                    row = sample(args.output.parent, probe)
                    row["background_gpu_percent"] = row["gpu_percent"]
                    row["refusal"] = refusal(
                        row,
                        gpu=True,
                        initial=True,
                        disk_percent=None,
                        admission_mode=args.admission_mode,
                    )
                    row["activity_above_10_pct"] = (
                        row["gpu_percent"] is not None and row["gpu_percent"] > 10
                    )
                    row["memory_above_1700_mib"] = row["vram_mib"] > 1700
                except OSError as exc:
                    row = {"refusal": "GPU telemetry unavailable", "error": str(exc)}
                row["admission_mode"] = args.admission_mode
                row["wall_s"] = time.monotonic() - started
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                if row["refusal"] is None:
                    print(json.dumps(row), flush=True)
                    return 0
                if row["wall_s"] >= args.seconds:
                    print(json.dumps(row), flush=True)
                    return 125
                time.sleep(0.8)
        finally:
            if probe is not None:
                probe.call("nvmlShutdown")


if __name__ == "__main__":
    raise SystemExit(main())
