"""Parity and thread scaling of the native soil backend against the scalar reference.

1. Parity: a 200-window fixture rollout through ``Batch`` (standard ``command_targets``
   schedule, a few worlds, one with a scaled command) with ``SoilModel(backend="scalar")``
   and ``backend="native"``; reports the max abs observation/state difference.
2. Throughput, one harness for every row: rigid, scalar soil and native soil, worlds x
   windows / wall (windows/s) for a threaded ``Batch`` at each thread count, best of
   ``--repeats`` runs of ``--windows`` windows from a staged checkpoint; plus
   ``--processes`` processes each stepping a 1-thread ``Batch`` of worlds/processes
   worlds (aggregate = all worlds x windows / slowest process wall).

    python scripts/soil_native_scaling.py --output benchmarks/soil/native-scaling.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco as mj  # noqa: E402

from rille.portable_mujoco import _parameters  # noqa: E402
from rille.scaling.rss_cpu_scaling import Batch, command_targets, load_model  # noqa: E402
from rille.soil import SoilModel, SoilSpec  # noqa: E402

FIXTURE = ROOT / "benchmarks" / "fixture"
STAGE = 175
MODES = ("rigid", "scalar", "native")


def build(mode, rover):
    spec = None if mode == "rigid" else SoilSpec.lunar_regolith_firm()
    model, bundle, target, _, _ = load_model(FIXTURE, rover, soil=spec)
    if spec is None:
        return model, target, None
    p = _parameters(bundle, rover)
    soil = SoilModel(
        model, spec, radius=p["wheel_radius_m"], width=p["wheel_width_m"], backend=mode
    )
    return model, target, soil


def checkpoint(model, target, soil):
    batch = Batch(model, 1, 1, soil=soil)
    for action in command_targets(target)[:STAGE]:
        batch.actions.fill(action)
        batch.step()
    return batch.state(0)


def timed(batch, state, target, windows):
    batch.reset(state)
    batch.actions.fill(target)
    start = perf_counter()
    for _ in range(windows):
        batch.step()
    return perf_counter() - start


def parity(rover, worlds, windows):
    rows = {}
    for mode in ("scalar", "native"):
        model, target, soil = build(mode, rover)
        batch = Batch(model, worlds, 2 if mode == "native" else 1, soil=soil)
        trace = []
        for action in command_targets(target)[:windows]:
            batch.actions.fill(action)
            batch.actions[0] *= 0.9
            batch.step()
            trace.append(batch.obs.copy())
        rows[mode] = (np.array(trace), np.stack([batch.state(i) for i in range(worlds)]))
        batch.close()
    obs = float(np.max(np.abs(rows["scalar"][0] - rows["native"][0])))
    state = float(np.max(np.abs(rows["scalar"][1] - rows["native"][1])))
    return {
        "rover": rover,
        "soil": "lunar_regolith_firm",
        "worlds": worlds,
        "windows": windows,
        "native_threads": 2,
        "max_abs_observation_delta": obs,
        "max_abs_terminal_state_delta": state,
        "bit_identical": bool(
            np.array_equal(rows["scalar"][0], rows["native"][0])
            and np.array_equal(rows["scalar"][1], rows["native"][1])
        ),
        "final_east_m": rows["native"][0][-1, :, 0].tolist(),
    }


def _process(mode, rover, worlds, windows, repeats, state, barrier, queue):
    model, target, soil = build(mode, rover)
    batch = Batch(model, worlds, 1, soil=soil)
    timed(batch, state, target, 5)
    walls = []
    for _ in range(repeats):
        barrier.wait()
        walls.append(timed(batch, state, target, windows))
    queue.put(walls)


def processes(mode, rover, worlds, count, windows, repeats, state):
    ctx = mp.get_context("spawn")
    barrier, queue = ctx.Barrier(count), ctx.Queue()
    per = worlds // count
    jobs = [
        ctx.Process(
            target=_process, args=(mode, rover, per, windows, repeats, state, barrier, queue)
        )
        for _ in range(count)
    ]
    for job in jobs:
        job.start()
    walls = [queue.get() for _ in jobs]
    for job in jobs:
        job.join()
    slowest = np.max(np.array(walls), axis=0)  # per repeat
    return per * count * windows / float(slowest.min())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rover", default="compact-four")
    parser.add_argument("--worlds", type=int, default=64)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--windows", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--parity-worlds", type=int, default=4)
    args = parser.parse_args()
    receipt = {
        "schema": "rille.soil-native-scaling/1.0",
        "mujoco": mj.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "rover": args.rover,
        "soil_spec": SoilSpec.lunar_regolith_firm().as_dict(),
        "method": (
            f"windows/s = worlds x windows / wall; {args.worlds} worlds, best of {args.repeats} x "
            f"{args.windows} windows (20 x 2.5 ms steps each) at the drive target from a "
            f"{STAGE}-window staged checkpoint; threads = Batch(model, worlds, threads); "
            f"processes = {args.processes} spawned processes, each a 1-thread Batch of "
            f"{args.worlds // args.processes} worlds started together at a barrier, aggregate over "
            "the slowest process."
        ),
    }
    receipt["parity"] = parity(args.rover, args.parity_worlds, 200)
    print("parity", receipt["parity"]["bit_identical"], receipt["parity"]["max_abs_observation_delta"])
    table = {}
    for mode in MODES:
        model, target, soil = build(mode, args.rover)
        state = checkpoint(model, target, soil)
        row = {}
        for threads in args.threads:
            batch = Batch(model, args.worlds, threads, soil=soil)
            timed(batch, state, target, 5)
            best = min(timed(batch, state, target, args.windows) for _ in range(args.repeats))
            batch.close()
            row[f"threads_{threads}"] = args.worlds * args.windows / best
            print(mode, threads, f"{row[f'threads_{threads}']:.0f}", flush=True)
        row[f"processes_{args.processes}"] = processes(
            mode, args.rover, args.worlds, args.processes, args.windows, args.repeats, state
        )
        print(mode, "processes", f"{row[f'processes_{args.processes}']:.0f}", flush=True)
        table[mode] = row
    receipt["windows_per_s"] = table
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
