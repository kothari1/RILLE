"""Measure RoverVecEnv step throughput (env transitions per second) on either backend.

    python scripts/env_throughput.py --backend mujoco --counts 16 64 --output out/env-tput-cpu.json
    python scripts/env_throughput.py --backend mjwarp --counts 1024 4096 8192 --output out/env-tput-gpu.json

Each transition is one 50 ms action window (20 physics steps) including the host
round trip: action upload, physics, state download, observation, reward and
auto-reset. Actions are fixed per world (forward drive with a random turn), so
some worlds finish and auto-reset during timing, as they would in training.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from rille.env import RoverVecEnv


def measure(scene, backend, count, windows, warmup, workers):
    env = RoverVecEnv(scene, count, backend=backend, workers=workers, seed=0)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    action = np.stack([rng.uniform(0.3, 1.0, count), rng.uniform(-0.3, 0.3, count)], axis=1)
    for _ in range(warmup):
        env.step(action)
    resets, overflow_worlds, samples = 0, 0, []
    for _ in range(windows):
        t = time.perf_counter()
        _, _, term, trunc, info = env.step(action)
        samples.append(time.perf_counter() - t)
        resets += int((term | trunc).sum())
        overflow_worlds = max(overflow_worlds, int(np.count_nonzero(info.get("overflow_bits", 0))))
    wall = sum(samples)
    row = {
        "backend": backend,
        "worlds": count,
        "windows": windows,
        "transitions_s": count * windows / wall,
        "physics_steps_s": count * windows * env.substeps / wall,
        "p50_window_ms": 1000 * float(np.median(samples)),
        "p95_window_ms": 1000 * float(np.quantile(samples, 0.95)),
        "auto_resets": resets,
        "max_overflow_worlds": overflow_worlds,
        "backend_version": env.backend.version,
    }
    if backend == "mjwarp":
        row["device"] = str(env.backend.device)
        row["solver_path"] = env.backend.solver_path
    env.close()
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, default=Path("benchmarks/fixture"))
    ap.add_argument("--backend", default="mujoco", choices=("mujoco", "mjwarp"))
    ap.add_argument("--counts", type=int, nargs="+", default=[16, 64])
    ap.add_argument("--windows", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    rows = []
    for count in args.counts:
        row = measure(args.scene, args.backend, count, args.windows, args.warmup, args.workers)
        rows.append(row)
        print(
            f"{row['backend']} N={count}: {row['transitions_s']:.0f} transitions/s "
            f"({row['physics_steps_s']:.0f} physics steps/s), p50 {row['p50_window_ms']:.1f} ms, "
            f"resets {row['auto_resets']}, overflow worlds {row['max_overflow_worlds']}",
            flush=True,
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(
            {"schema": "rille.env-throughput/1.0", "host": platform.platform(),
             "processor": platform.processor(), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
