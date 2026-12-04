"""Measure independent portable rover worlds at a 20 Hz action/observation boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from ..portable_mujoco import (
    TIMESTEP_S,
    _mount_readback,
    _parameters,
    _profile_options,
    _xml,
)
from ..portable_scene import load_bundle

PHASES = (30, 240, 40)
SUBSTEPS = 20
STATE = mj.mjtState.mjSTATE_INTEGRATION


def load_model(path, rover, sensor_rig=None, *, arena_kib=None, soil=None):
    bundle = load_bundle(path)
    p = _parameters(bundle, rover)
    _, mounts = _profile_options(p)
    if sensor_rig is not None:
        mounts = sensor_rig(mounts)
    xml, elevations = _xml(bundle, p, mounts, soil)
    if arena_kib is not None:
        document = ET.fromstring(xml)
        ET.SubElement(document, "size", memory=f"{arena_kib}K")
        xml = ET.tostring(document, encoding="unicode")
    model = mj.MjModel.from_xml_string(xml)
    model.hfield_data[:] = elevations
    east, north = bundle.manifest["route"]["start_en_m"]
    model.qpos0[:3] = (
        east,
        north,
        bundle.height(east, north) + p["wheel_radius_m"] + 0.09,
    )
    pins = {
        "mjcf_sha256": hashlib.sha256(xml.encode()).hexdigest(),
        "heightfield_sha256": hashlib.sha256(elevations.astype("<f8").tobytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256((path / "manifest.json").read_bytes()).hexdigest(),
    }
    return model, bundle, p["drive_target_m_s"] / p["wheel_radius_m"], mounts, pins


class Batch:
    """Share one immutable model with independently persistent mutable MuJoCo data."""

    def __init__(
        self, model, count, workers, substeps=SUBSTEPS, *, align_sensors=False, soil=None
    ):
        """``soil`` is an optional ``rille.soil.SoilModel`` (CPU, one per batch)."""
        self.model = model
        self.soil = soil
        self.data = [mj.MjData(model) for _ in range(count)]
        self.substeps = substeps
        self.align_sensors = align_sensors
        self.obs = np.empty((count, model.nq + model.nv + model.nsensordata))
        self.actions = np.zeros((count, model.nu))
        self.bounds = [(i * count // workers, (i + 1) * count // workers) for i in range(workers)]
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def close(self):
        if self.pool:
            self.pool.shutdown()

    def reset(self, state=None, row=None):
        rows = self.data if row is None else (self.data[row],)
        for data in rows:
            mj.mj_resetData(self.model, data)
            if state is not None:
                mj.mj_setState(self.model, data, state, STATE)

    def advance_range(self, lo, hi):
        nq = self.model.nq
        end_vel = nq + self.model.nv
        for index in range(lo, hi):
            data = self.data[index]
            data.ctrl[:] = self.actions[index]
            if self.soil is None:
                mj.mj_step(self.model, data, nstep=self.substeps)
            else:
                self.soil.step(self.model, data, nstep=self.substeps)
            if self.align_sensors:
                mj.mj_forward(self.model, data)
            self.obs[index, :nq] = data.qpos
            self.obs[index, nq:end_vel] = data.qvel
            self.obs[index, end_vel:] = data.sensordata

    def step(self, *, parallel=True):
        if self.pool and parallel:
            work = [self.pool.submit(self.advance_range, *bounds) for bounds in self.bounds]
            for result in work:
                result.result()
        else:
            self.advance_range(0, len(self.data))

    def state(self, row):
        values = np.empty(mj.mj_stateSize(self.model, STATE))
        mj.mj_getState(self.model, self.data[row], values, STATE)
        return values


def command_targets(target):
    return np.repeat((0.0, target, 0.0), PHASES)


def reference(model, bundle, target, substeps=SUBSTEPS, *, align_sensors=False):
    with_batch = Batch(model, 1, 1, substeps, align_sensors=align_sensors)
    poses, velocity, states, contacts = [], [], [], []
    terrain = model.geom("terrain").id
    chassis = model.geom("chassis").id
    for action in command_targets(target):
        with_batch.actions.fill(action)
        with_batch.step()
        data = with_batch.data[0]
        poses.append(data.qpos[:3].copy())
        velocity.append(data.qvel[:3].copy())
        states.append(with_batch.obs[0].copy())
        contacts.append(
            any(chassis in pair and terrain in pair for pair in data.contact.geom[: data.ncon])
        )
    return np.array(poses), np.array(velocity), np.array(states), contacts


def validate(model, bundle, batch, target, expected):
    nq = model.nq
    finite = True
    maximum_delta = 0.0
    on_terrain = True
    batch.reset()
    for i, action in enumerate(command_targets(target)):
        batch.actions.fill(action)
        batch.step()
        pose = batch.obs[:, :3]
        finite = finite and bool(np.isfinite(batch.obs).all())
        if not finite:
            break
        maximum_delta = max(maximum_delta, float(np.max(np.abs(batch.obs - expected[i]))))
        on_terrain = on_terrain and bool(
            np.all(
                (bundle.east_m[0] <= pose[:, 0])
                & (pose[:, 0] <= bundle.east_m[-1])
                & (bundle.north_m[0] <= pose[:, 1])
                & (pose[:, 1] <= bundle.north_m[-1])
            )
        )
    final = batch.obs.copy()
    peak_arena_bytes = max(data.maxuse_arena for data in batch.data)
    peak_stack_bytes = max(data.maxuse_stack for data in batch.data)
    peer = (
        np.stack([batch.state(i) for i in range(1, len(batch.data))])
        if len(batch.data) > 1
        else None
    )
    batch.reset(row=0)
    same_peers = peer is None or all(
        np.array_equal(x, batch.state(i)) for i, x in enumerate(peer, 1)
    )
    solo = Batch(model, 1, 1, align_sensors=batch.align_sensors)
    reset_ok = np.array_equal(batch.state(0), solo.state(0))
    batch.reset()
    batch.actions.fill(0)
    batch.actions[0].fill(target)
    batch.step()
    if len(batch.data) > 1:
        solo.step()
        selective = bool(
            np.array_equal(batch.obs[1:], np.broadcast_to(solo.obs[0], batch.obs[1:].shape))
            and not np.array_equal(batch.obs[0], solo.obs[0])
        )
    else:
        selective = True
    speed = np.linalg.norm(final[:, nq : nq + 3], axis=1) if finite else None
    checks = {
        "finite_all_samples": finite,
        "exact_observation_match_at_20_hz": finite and maximum_delta == 0.0,
        "stayed_in_horizontal_terrain_bounds": on_terrain and finite,
        "crossed_seam": finite and bool(np.all(final[:, 0] > bundle.seam_east_m)),
        "terminal_speed_below_30_mm_s": finite and bool(np.all(speed < 0.03)),
        "selected_reset": reset_ok,
        "peer_integration_state_unchanged": same_peers,
        "actions_isolated": selective,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "max_sample_abs_delta": maximum_delta,
        "max_terminal_speed_m_s": float(speed.max()) if finite else None,
        "peak_arena_bytes_per_world": peak_arena_bytes,
        "peak_stack_bytes_per_world": peak_stack_bytes,
    }


def timings(batch, state, requested, windows, *, parallel):
    start = perf_counter()
    batch.reset(state)
    reset_s = perf_counter() - start
    batch.actions.fill(requested)
    records = []
    for _ in range(windows):
        start = perf_counter()
        batch.step(parallel=parallel)
        records.append(perf_counter() - start)
    count = len(batch.data)
    wall = sum(records)
    return {
        "transitions_s": count * len(records) / wall,
        "physics_steps_s": count * len(records) * SUBSTEPS / wall,
        "window_wall_s": records,
        "full_batch_reset_s": reset_s,
        "terminal_sha256": hashlib.sha256(batch.obs.tobytes()).hexdigest(),
    }


def summarize(rows):
    return {
        "transition_rate_median": float(np.median([row["transitions_s"] for row in rows])),
        "physics_rate_median": float(np.median([row["physics_steps_s"] for row in rows])),
        "p50_policy_batch_ms": float(
            np.quantile([t for row in rows for t in row["window_wall_s"]], 0.50) * 1000
        ),
        "p95_policy_batch_ms": float(
            np.quantile([t for row in rows for t in row["window_wall_s"]], 0.95) * 1000
        ),
        "median_reset_ms": float(np.median([row["full_batch_reset_s"] for row in rows]) * 1000),
        "raw": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rover", default="compact-four")
    parser.add_argument("--counts", nargs="+", type=int, default=[1, 4, 8, 10, 20, 60, 128, 256])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threaded-only", action="store_true")
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--arena-kib", type=int, help="Cap per-world solver arena; audit against default"
    )
    parser.add_argument(
        "--screen-only", action="store_true", help="Shortlist timing points before full route audit"
    )
    args = parser.parse_args()
    if (
        min(*args.counts, args.workers, args.windows, args.repeats) < 1
        or len(set(args.counts)) != len(args.counts)
        or (args.arena_kib is not None and args.arena_kib < 1)
    ):
        parser.error(
            "Use positive, distinct counts and positive workers, windows, repeats and arena"
        )
    args.output.mkdir(parents=True)
    model, bundle, target, mounts, pins = load_model(
        args.scene, args.rover, arena_kib=args.arena_kib
    )
    ready = Batch(model, 1, 1)
    for action in command_targets(target)[:175]:
        ready.actions.fill(action)
        ready.step()
    checkpoint = ready.state(0)
    mount_check = _mount_readback(mj, model, ready.data[0], mounts)
    reference_model = load_model(args.scene, args.rover)[0] if args.arena_kib else model
    poses, velocities, expected, contacts = reference(reference_model, bundle, target)
    fine_model, _, _, _, _ = load_model(args.scene, args.rover)
    fine_model.opt.timestep = TIMESTEP_S / 2
    fine, _, _, _ = reference(fine_model, bundle, target, SUBSTEPS * 2)
    sensitivity = np.linalg.norm(fine - poses, axis=1)
    receipt = dict(
        pins,
        rover=args.rover,
        python=platform.python_version(),
        mujoco=mj.__version__,
        physics_dt_s=TIMESTEP_S,
        substeps=SUBSTEPS,
        policy_hz=1 / (TIMESTEP_S * SUBSTEPS),
        phase_windows=PHASES,
        timed_windows=args.windows,
        serial_timed=not args.threaded_only,
        repeats=args.repeats,
        screen_only=args.screen_only,
        allocated_solver_arena_bytes_per_world=model.narena,
        reference_solver_arena_bytes_per_world=reference_model.narena,
        observation_width=ready.obs.shape[1],
        sensor_channel_count=model.nsensordata,
        mount_readback=mount_check,
        camera_pixels=False,
        sampled_chassis_contact_windows=sum(contacts),
        reference_endpoint_enu_m=poses[-1].tolist(),
        reference_brake_speed_m_s=float(np.linalg.norm(velocities[-1])),
        half_timestep_sensitivity_m={
            "p95": float(np.quantile(sensitivity, 0.95)),
            "end": float(sensitivity[-1]),
            "max": float(sensitivity.max()),
        },
        staged_checkpoint_s=175 * SUBSTEPS * TIMESTEP_S,
        counts={},
    )
    path = args.output / "receipt.json"
    for count in args.counts:
        workers = min(count, args.workers)
        print(f"Allocating {count} worlds for {workers} workers", flush=True)
        start = perf_counter()
        batch = Batch(model, count, workers)
        modes = {"threaded": True} if args.threaded_only else {"serial": False, "threaded": True}
        results = {key: [] for key in modes}
        try:
            for parallel in modes.values():
                batch.reset(checkpoint)
                batch.actions.fill(target)
                batch.step(parallel=parallel)
            cold_residency_s = perf_counter() - start
            for rep in range(args.repeats):
                for key in modes if rep % 2 == 0 else reversed(modes):
                    results[key].append(
                        timings(batch, checkpoint, target, args.windows, parallel=modes[key])
                    )
            matched = (
                len({row["terminal_sha256"] for series in results.values() for row in series}) == 1
            )
            quality = (
                validate(model, bundle, batch, target, expected) if not args.screen_only else None
            )
            receipt["counts"][count] = {
                "workers": workers,
                "cold_residency_s": cold_residency_s,
                "timed_terminal_hashes_match": matched,
                "quality": quality,
                **{key: summarize(run) for key, run in results.items()},
            }
            temporary = path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            temporary.replace(path)
            rate = receipt["counts"][count]["threaded"]["transition_rate_median"]
            print(
                f"{count:4}: threaded {rate:.0f} transitions/s "
                f"replay={matched} quality={None if quality is None else quality['pass']}",
                flush=True,
            )
        finally:
            batch.close()
        del batch
        if not matched or (quality is not None and not quality["pass"]):
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
