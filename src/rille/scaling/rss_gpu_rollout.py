"""Compare synchronous MuJoCo and MJWarp rollouts at a common observation boundary."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import warp as wp
from mujoco_warp._src.types import DeterminismType

from ..soil_warp import require_rigid
from .rss_cpu_scaling import PHASES, SUBSTEPS, TIMESTEP_S, Batch, load_model
from .rss_policy_pilot import actions as cpu_actions
from .rss_policy_pilot import observe as policy_observe
from .rss_sensor_rollout import rig

CHECKPOINT = 175
ROUTE_WINDOWS = sum(PHASES)
CPU_P95_TOLERANCE_M = 0.030
CPU_ENDPOINT_TOLERANCE_M = 0.035
SNAPSHOT_FIELDS = ("qpos", "qvel", "qacc_warmstart", "act", "ctrl", "time")


@wp.kernel
def command(
    clock: wp.array(dtype=int),
    override: wp.array(dtype=bool),
    control: wp.array2d(dtype=float),
    velocity: wp.array2d(dtype=float),
    sensors: wp.array2d(dtype=float),
    wheels: wp.array(dtype=int),
    motor_count: int,
    settle: int,
    brake_at: int,
    nominal: float,
    actor: int,
    gain: wp.vec3,
):
    world = wp.tid()
    active = clock[world] >= settle and clock[world] < brake_at and not override[world]
    drive = float(0.0)
    turn = float(0.0)
    if active:
        drive = nominal
        if actor != 0:
            mean = float(0.0)
            for motor in range(motor_count):
                mean += velocity[world, wheels[motor]]
            steer = gain[1] * sensors[world, 5]
            drive = nominal * gain[0] + gain[2] * (nominal * gain[0] - mean / float(motor_count))
            turn = steer
    for motor in range(motor_count):
        signed_turn = turn if motor % 2 == 0 else -turn
        control[world, motor] = wp.clamp(drive + signed_turn, 0.0, 1.35 * nominal)


@wp.kernel
def stage_observation(
    clock: wp.array(dtype=int),
    position: wp.array2d(dtype=float),
    velocity: wp.array2d(dtype=float),
    sensors: wp.array2d(dtype=float),
    wheels: wp.array(dtype=int),
    output: wp.array2d(dtype=float),
    first: int,
    nq: int,
    nv: int,
    motors: int,
    actor: int,
):
    world = wp.tid()
    if actor == 0:
        for i in range(nq):
            output[first + world, i] = position[world, i]
        for i in range(nv):
            output[first + world, nq + i] = velocity[world, i]
    else:
        for i in range(motors):
            output[first + world, i] = velocity[world, wheels[i]]
        for i in range(6):
            output[first + world, motors + i] = sensors[world, i]
    clock[world] += 1


@wp.kernel
def reset_episode_control(
    reset: wp.array(dtype=bool),
    clock: wp.array(dtype=int),
    override: wp.array(dtype=bool),
):
    world = wp.tid()
    if reset[world]:
        clock[world] = 0
        override[world] = False


@wp.kernel
def audit_contact(
    overflow: wp.array(dtype=int),
    contacts: wp.array(dtype=int),
    constraints: wp.array(dtype=int),
    latched: wp.array(dtype=int),
    high_contacts: wp.array(dtype=int),
    high_constraints: wp.array(dtype=int),
):
    world = wp.tid()
    latched[world] = latched[world] | overflow[world]
    high_constraints[world] = wp.max(high_constraints[world], constraints[world])
    if world == 0:
        high_contacts[0] = wp.max(high_contacts[0], contacts[0])


def actuator_dofs(model):
    return model.jnt_dofadr[model.actuator_trnid[:, 0]].astype(np.int32)


def set_cpu_action(batch, policy, dofs, nominal, step):
    drive = PHASES[0] <= step < sum(PHASES[:2])
    if policy is None:
        batch.actions.fill(nominal if drive else 0.0)
    else:
        wheel, imu = policy_observe(batch, dofs)
        parameters = np.broadcast_to(policy, (len(batch.data), 3))
        batch.actions[:] = cpu_actions(parameters, wheel, imu, nominal, drive)


def cpu_reference(model, target, policy, *, checkpoint_window=CHECKPOINT):
    if checkpoint_window not in range(ROUTE_WINDOWS):
        raise ValueError("The checkpoint must be inside the benchmark route")
    batch = Batch(model, 1, 1, align_sensors=policy is not None)
    dofs = actuator_dofs(model)
    path, checkpoint, fields = [], None, None
    for step in range(ROUTE_WINDOWS):
        if step == checkpoint_window:
            checkpoint = batch.state(0)
            fields = {key: np.array(getattr(batch.data[0], key)) for key in SNAPSHOT_FIELDS}
        set_cpu_action(batch, policy, dofs, target, step)
        batch.step()
        path.append(batch.obs[0, :3].copy())
    return np.array(path), checkpoint, fields


def read_frozen_policy(path):
    frozen = json.loads(path.read_bytes())
    gains = np.asarray(frozen["frozen_parameters"])
    if gains.shape != (3,) or not np.isfinite(gains).all() or not frozen["exact_frozen_replay"]:
        raise ValueError(
            "The policy receipt must contain three finite frozen gains and exact replay"
        )
    return gains


class GpuGroup:
    def __init__(
        self, cpu_model, gpu_model, count, first, output, wheels, target, policy, limits, nccdmax
    ):
        self.model, self.count = gpu_model, count
        buffers = {"nconmax": limits[0], "njmax": limits[1]}
        if nccdmax is not None:
            buffers["nccdmax"] = nccdmax
        self.data = mjw.put_data(cpu_model, mj.MjData(cpu_model), nworld=count, **buffers)
        self.clock = wp.zeros(count, dtype=int)
        self.mask = wp.array([True] + [False] * (count - 1), dtype=bool)
        self.override = wp.zeros(count, dtype=bool)
        self.latched = wp.zeros(count, dtype=int)
        self.high_contacts = wp.zeros(1, dtype=int)
        self.high_constraints = wp.zeros(count, dtype=int)
        is_actor = int(policy is not None)
        gain = wp.vec3(*(policy if policy is not None else np.zeros(3)))
        self.actor = bool(is_actor)
        d = self.data
        self.action_args = [
            self.clock,
            self.override,
            d.ctrl,
            d.qvel,
            d.sensordata,
            wheels,
            cpu_model.nu,
            PHASES[0],
            sum(PHASES[:2]),
            target,
            is_actor,
            gain,
        ]
        self.stage_args = [
            self.clock,
            d.qpos,
            d.qvel,
            d.sensordata,
            wheels,
            output,
            first,
            cpu_model.nq,
            cpu_model.nv,
            cpu_model.nu,
            is_actor,
        ]
        self.audit_args = [
            d.overflow,
            d.nacon,
            d.nefc,
            self.latched,
            self.high_contacts,
            self.high_constraints,
        ]
        self.graph = self.audit_graph = None

    def prepare(self, fields, audit):
        self.checkpoint = self.upload_checkpoint(fields)
        self.reset()
        self.window(False, steps=1)
        if audit:
            wp.launch(audit_contact, self.count, self.audit_args)
        wp.synchronize()
        self.graph = self.capture(False)
        if audit:
            self.audit_graph = self.capture(True)

    def upload_checkpoint(self, fields):
        checkpoint = {}
        for name, value in fields.items():
            destination = getattr(self.data, name)
            if destination.size:
                array = np.ascontiguousarray(np.broadcast_to(value, destination.shape), dtype="f4")
                checkpoint[name] = wp.array(array, dtype=destination.dtype)
        return checkpoint

    def capture(self, audit):
        with wp.ScopedCapture() as capture:
            self.window(audit)
        return capture.graph

    def window(self, audit, steps=SUBSTEPS):
        wp.launch(command, self.count, self.action_args)
        for _ in range(steps):
            mjw.step(self.model, self.data)
            if audit:
                wp.launch(audit_contact, self.count, self.audit_args)
        if self.actor:
            mjw.forward(self.model, self.data)
            if audit:
                wp.launch(audit_contact, self.count, self.audit_args)
        wp.launch(stage_observation, self.count, self.stage_args)

    def reset(self, warm=False, *, checkpoint_window=CHECKPOINT, checkpoint=None):
        mjw.reset_data(self.model, self.data)
        self.clock.fill_(checkpoint_window if warm else 0)
        self.override.zero_()
        self.latched.zero_()
        self.high_contacts.zero_()
        self.high_constraints.zero_()
        if warm:
            restored = self.checkpoint if checkpoint is None else checkpoint
            for name, values in restored.items():
                wp.copy(getattr(self.data, name), values)
        if self.actor:
            mjw.forward(self.model, self.data)

    def reset_selected(self, mask):
        """Reset the selected simulation and control state using one device mask."""
        mjw.reset_data(self.model, self.data, mask)
        wp.launch(reset_episode_control, self.count, [mask, self.clock, self.override])
        if self.actor:
            mjw.forward(self.model, self.data)


class GpuFleet:
    def __init__(
        self, model, worlds, cohort, mode, target, policy, limits, fields, audit, *, nccdmax=None
    ):
        require_rigid(model)  # soil-authored wheels are frictionless without SoilWarp
        self.count = worlds
        self.device = wp.get_device("cuda:0")
        start = perf_counter()
        self.free_before = self.device.free_memory
        self.model = mjw.put_model(model)
        self.model.opt.deterministic = int(getattr(DeterminismType, mode))
        width = model.nu + 6 if policy is not None else model.nq + model.nv
        self.device_obs = wp.empty((worlds, width), dtype=float)
        self.host_obs = wp.empty((worlds, width), dtype=float, device="cpu", pinned=True)
        self.first_event = wp.Event(enable_timing=True)
        self.ready_event = wp.Event(enable_timing=True)
        self.delivered_event = wp.Event(enable_timing=True)
        wheels = wp.array(actuator_dofs(model), dtype=int)
        size = cohort or worlds
        self.groups = [
            GpuGroup(
                model,
                self.model,
                min(size, worlds - first),
                first,
                self.device_obs,
                wheels,
                target,
                policy,
                limits,
                nccdmax,
            )
            for first in range(0, worlds, size)
        ]
        for group in self.groups:
            group.prepare(fields, audit)
        self.prepare_s = perf_counter() - start
        self.free_resident = self.device.free_memory

    def reset(self, warm=False):
        for group in self.groups:
            group.reset(warm)
        wp.synchronize()

    def launch(self, audit=False):
        for group in self.groups:
            wp.capture_launch(group.audit_graph if audit else group.graph)

    def snapshot(self):
        parts = [(group.data.qpos.numpy(), group.data.qvel.numpy()) for group in self.groups]
        return tuple(np.concatenate(column) for column in zip(*parts, strict=True))

    def timed_window(self, to_host):
        t = perf_counter()
        wp.record_event(self.first_event)
        self.launch()
        wp.record_event(self.ready_event)
        if to_host:
            wp.copy(self.host_obs, self.device_obs)
            wp.record_event(self.delivered_event)
        wp.synchronize_event(self.delivered_event if to_host else self.ready_event)
        wall = perf_counter() - t
        device_s = (
            wp.get_event_elapsed_time(self.first_event, self.ready_event, synchronize=False) / 1000
        )
        transfer_s = (
            wp.get_event_elapsed_time(self.ready_event, self.delivered_event, synchronize=False)
            / 1000
            if to_host
            else 0.0
        )
        return wall, device_s, transfer_s

    def profile(self, *, checkpoint_window=CHECKPOINT, checkpoint_fields=None):
        group = self.groups[0]
        if checkpoint_fields is None:
            self.reset(warm=True)
        else:
            group.reset(
                warm=True,
                checkpoint_window=checkpoint_window,
                checkpoint=group.upload_checkpoint(checkpoint_fields),
            )
            wp.synchronize()
        try:
            wp.timing_begin(cuda_filter=wp.TIMING_KERNEL | wp.TIMING_MEMCPY)
            try:
                group.window(False, steps=1)
                wp.copy(self.host_obs, self.device_obs)
            finally:
                events = wp.timing_end()
        except RuntimeError as exc:
            return {"error": str(exc)}
        return {
            "scope": "one eager step, action and pack kernels, and host copy outside timing",
            "checkpoint_window": checkpoint_window,
            "profiled_worlds": group.count,
            "active_gpu_contacts": int(group.data.nacon.numpy()[0]),
            "peak_world_constraint_rows": int(group.data.nefc.numpy().max()),
            "overflow_worlds": int(np.count_nonzero(group.data.overflow.numpy())),
            "host_observation_copy_bytes": self.host_obs.capacity,
            "events": [
                {"name": e.name, "device": str(e.device), "kind": int(e.filter), "ms": e.elapsed}
                for e in events
            ],
        }

    def isolation(self, initial):
        before = self.snapshot()
        part = self.groups[0]
        part.reset_selected(part.mask)
        after = self.snapshot()
        reset = bool(
            np.allclose(after[0][0], initial, rtol=0, atol=1e-6)
            and not after[1][0].any()
            and all(np.array_equal(x[1:], y[1:]) for x, y in zip(before, after, strict=True))
        )
        results = []
        for disable in (False, True):
            self.reset(warm=True)
            if disable:
                wp.copy(part.override, part.mask)
            self.launch()
            results.append(self.snapshot())
        actions = any(
            not np.array_equal(x[0], y[0]) for x, y in zip(*results, strict=True)
        ) and all(np.array_equal(x[1:], y[1:]) for x, y in zip(*results, strict=True))
        return reset, actions


def trace(fleet, terrain, cpu_path, use_audit):
    fleet.reset()
    states, hashes = [], []
    finite = True
    for _ in range(ROUTE_WINDOWS):
        fleet.launch(use_audit)
        qpos, qvel = fleet.snapshot()
        states.append(qpos[:, :3].copy())
        values = [qpos, qvel, fleet.device_obs.numpy()]
        finite = finite and all(np.isfinite(a).all() for a in values)
        hashes.append(hashlib.sha256(b"".join(a.tobytes() for a in values)).hexdigest())
    positions = np.array(states)
    finite = bool(finite)
    distances = np.linalg.norm(positions - cpu_path[:, None, :], axis=-1)
    within = (
        (terrain.east_m[0] <= positions[..., 0])
        & (positions[..., 0] <= terrain.east_m[-1])
        & (terrain.north_m[0] <= positions[..., 1])
        & (positions[..., 1] <= terrain.north_m[-1])
    )
    p95 = float(np.quantile(distances, 0.95)) if finite else None
    endpoint = float(distances[-1].max()) if finite else None
    maximum_speed = float(np.linalg.norm(qvel[:, :3], axis=1).max()) if finite else None
    return (
        hashes,
        positions,
        {
            "finite": finite,
            "within_terrain": bool(within.all()),
            "seam": bool(np.all(positions[-1, :, 0] > terrain.seam_east_m)),
            "brake": finite and maximum_speed < 0.030,
            "stop_speed_m_s": maximum_speed,
            "cpu_position_p95_m": p95,
            "cpu_endpoint_max_m": endpoint,
            "trajectory_tolerance_pass": finite
            and p95 <= CPU_P95_TOLERANCE_M
            and endpoint <= CPU_ENDPOINT_TOLERANCE_M,
        },
    )


def qualify(fleet, model, terrain, cpu_path):
    audited, poses, metrics = trace(fleet, terrain, cpu_path, True)
    contacts = [int(g.high_contacts.numpy()[0]) for g in fleet.groups]
    constraints = [int(g.high_constraints.numpy().max()) for g in fleet.groups]
    overflow = [g.latched.numpy().tolist() for g in fleet.groups]
    timed, _, replay_metrics = trace(fleet, terrain, cpu_path, False)
    reset_isolated, actions_isolated = fleet.isolation(model.qpos0)
    divergence = next(
        (i + 1 for i, (a, b) in enumerate(zip(audited, timed, strict=True)) if a != b), None
    )
    cpu_dist = np.linalg.norm(poses - cpu_path[:, None, :], axis=-1)
    first_out = next(
        (i + 1 for i, row in enumerate(cpu_dist) if np.any(row > CPU_P95_TOLERANCE_M)), None
    )
    gates = ("finite", "within_terrain", "seam", "brake", "trajectory_tolerance_pass")
    passed = (
        divergence is None
        and reset_isolated
        and actions_isolated
        and not any(any(x) for x in overflow)
        and all(metrics[k] and replay_metrics[k] for k in gates)
    )
    return {
        "pass": passed,
        "audited": metrics,
        "replayed": replay_metrics,
        "first_replay_divergence_at_window": divergence,
        "first_world_over_30_mm_from_cpu_at_window": first_out,
        "audited_trace_sha256": hashlib.sha256("".join(audited).encode()).hexdigest(),
        "timed_trace_sha256": hashlib.sha256("".join(timed).encode()).hexdigest(),
        "per_window_audited_hashes": audited,
        "per_window_timed_hashes": timed,
        "selected_reset_isolated": reset_isolated,
        "selected_actions_isolated": actions_isolated,
        "maximum_contacts_by_cohort": contacts,
        "maximum_constraints_by_cohort": constraints,
        "overflow_bits_by_cohort": overflow,
    }


def summarize(windows, per_run, resets, count, digest, repeat_intervals):
    values = np.array(windows)
    return {
        "transitions_s": float(np.median([count * len(x) / sum(t[0] for t in x) for x in per_run])),
        "p50_ms": 1000 * float(np.quantile(values[:, 0], 0.50)),
        "p95_ms": 1000 * float(np.quantile(values[:, 0], 0.95)),
        "device_p50_ms": 1000 * float(np.median(values[:, 1])),
        "transfer_p50_ms": 1000 * float(np.median(values[:, 2])),
        "reset_median_ms": 1000 * float(np.median(resets)),
        "reset_per_repeat_ms": [1000 * elapsed for elapsed in resets],
        "timed_wall_s": float(values[:, 0].sum()),
        "timed_repeat_intervals_monotonic_s": repeat_intervals,
        "terminal_hashes": digest,
        "warm_replay_exact": len(set(digest)) == 1,
        "raw_window_wall_device_transfer_s": per_run,
    }


def run_cpu(model, count, target, policy, state, repeats, windows, workers, minimum_timed_s=0.0):
    batch = Batch(model, count, min(count, workers), align_sensors=policy is not None)
    dofs = actuator_dofs(model)
    width = model.nu + 6 if policy is not None else model.nq + model.nv
    host = np.empty((count, width), dtype="f4")
    per_run, resets, hashes, repeat_intervals = [], [], [], []
    timed_total = 0.0
    try:
        while len(per_run) < repeats or timed_total < minimum_timed_s:
            t = perf_counter()
            batch.reset(state)
            if policy is not None:
                for row in batch.data:
                    mj.mj_forward(model, row)
            resets.append(perf_counter() - t)
            trace_rows = []
            started = perf_counter()
            for step in range(CHECKPOINT, CHECKPOINT + windows):
                t = perf_counter()
                set_cpu_action(batch, policy, dofs, target, step)
                batch.step()
                if policy is None:
                    np.copyto(host, batch.obs, casting="unsafe")
                else:
                    wheel, imu = policy_observe(batch, dofs)
                    host[:, : model.nu], host[:, model.nu :] = wheel, imu
                trace_rows.append((perf_counter() - t, 0.0, 0.0))
            repeat_intervals.append((started, perf_counter()))
            per_run.append(trace_rows)
            timed_total += sum(row[0] for row in trace_rows)
            hashes.append(hashlib.sha256(host.tobytes()).hexdigest())
    finally:
        batch.close()
    return summarize(
        [x for series in per_run for x in series], per_run, resets, count, hashes, repeat_intervals
    )


def run_gpu(fleet, repeats, windows, to_host, minimum_timed_s=0.0):
    resets, timings, hashes, repeat_intervals = [], [], [], []
    timed_total = 0.0
    while len(timings) < repeats or timed_total < minimum_timed_s:
        t = perf_counter()
        fleet.reset(warm=True)
        resets.append(perf_counter() - t)
        started = perf_counter()
        block = [fleet.timed_window(to_host) for _ in range(windows)]
        repeat_intervals.append((started, perf_counter()))
        timings.append(block)
        timed_total += sum(row[0] for row in block)
        observation = fleet.host_obs.numpy() if to_host else fleet.device_obs.numpy()
        hashes.append(hashlib.sha256(observation.tobytes()).hexdigest())
    return summarize(
        [x for series in timings for x in series],
        timings,
        resets,
        fleet.count,
        hashes,
        repeat_intervals,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    p.add_argument("--scene", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--kernel-cache", type=Path)
    p.add_argument("--counts", type=int, nargs="+", required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--windows", type=int, default=12)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--minimum-timed-seconds", type=float, default=0.0)
    p.add_argument("--cohort", type=int)
    p.add_argument("--nconmax", type=int, default=128)
    p.add_argument("--njmax", type=int, default=512)
    p.add_argument("--nccdmax", type=int)
    p.add_argument("--determinism", choices=("NONE", "CONTACTS", "ALL"), default="NONE")
    p.add_argument("--qualify", action="store_true")
    p.add_argument("--stop-on-invalid", action="store_true")
    p.add_argument("--policy", type=Path)
    args = p.parse_args()
    if (
        min(
            *args.counts,
            args.workers,
            args.windows,
            args.repeats,
            args.nconmax,
            args.njmax,
            args.cohort or 1,
        )
        < 1
        or args.windows > sum(PHASES[:2]) - CHECKPOINT
        or args.nccdmax is not None
        and not 1 <= args.nccdmax <= args.nconmax
        or not (math.isfinite(args.minimum_timed_seconds) and args.minimum_timed_seconds >= 0)
    ):
        p.error(
            "Use positive counts and settings, with timing windows inside the fixed drive phase"
        )
    policy = read_frozen_policy(args.policy) if args.policy else None
    model, terrain, target, _, pins = load_model(
        args.scene, "compact-four", rig if policy is not None else None, arena_kib=512
    )
    cpu_path, state, fields = cpu_reference(model, target, policy)
    args.output.mkdir(parents=True)
    receipt = {
        "scene": pins,
        "backend": args.backend,
        "mujoco": mj.__version__,
        "mjwarp": mjw.__version__,
        "warp": wp.__version__,
        "step_s": TIMESTEP_S,
        "substeps": SUBSTEPS,
        "phases": PHASES,
        "checkpoint": CHECKPOINT,
        "windows": args.windows,
        "repeats": args.repeats,
        "minimum_timed_s": args.minimum_timed_seconds,
        "cpu_workers_requested": args.workers if args.backend == "cpu" else None,
        "cohort": args.cohort,
        "determinism": args.determinism,
        "nconmax": args.nconmax,
        "njmax": args.njmax,
        "nccdmax": args.nccdmax,
        "cpu_p95_tolerance_m": CPU_P95_TOLERANCE_M,
        "cpu_max_endpoint_tolerance_m": CPU_ENDPOINT_TOLERANCE_M,
        "observation": "wheel rates and 6 IMU channels"
        if policy is not None
        else "qpos and qvel, transport control",
        "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest()
        if args.policy
        else None,
        "rows": [],
    }
    if args.backend == "cuda":
        wp.config.kernel_cache_dir = str(args.kernel_cache or args.output / "warp-cache")
        wp.init()
        wp.set_device("cuda:0")
        if not wp.get_device().is_cuda:
            raise RuntimeError("The requested CUDA device was not selected")
        receipt["device"] = wp.get_device().name
    path = args.output / "receipt.json"
    for count in args.counts:
        print(f"Preparing {count} {args.backend} worlds", flush=True)
        if args.backend == "cpu":
            timed = run_cpu(
                model,
                count,
                target,
                policy,
                state,
                args.repeats,
                args.windows,
                args.workers,
                args.minimum_timed_seconds,
            )
            row = {
                "count": count,
                "host": timed,
                "pass": timed["warm_replay_exact"],
                "effective_cpu_workers": min(count, args.workers),
            }
        else:
            fleet = GpuFleet(
                model,
                count,
                args.cohort,
                args.determinism,
                target,
                policy,
                (args.nconmax, args.njmax),
                fields,
                args.qualify,
                nccdmax=args.nccdmax,
            )
            # Release the prior row before allocating the next resident batch.
            resident = run_gpu(fleet, args.repeats, args.windows, False, args.minimum_timed_seconds)
            host = run_gpu(fleet, args.repeats, args.windows, True, args.minimum_timed_seconds)
            quality = qualify(fleet, model, terrain, cpu_path) if args.qualify else None
            timing_match = (
                resident["warm_replay_exact"]
                and host["warm_replay_exact"]
                and resident["terminal_hashes"][0] == host["terminal_hashes"][0]
            )
            row = {
                "count": count,
                "device": resident,
                "host": host,
                "setup_s": fleet.prepare_s,
                "device_free_before_bytes": fleet.free_before,
                "device_free_after_residency_bytes": fleet.free_resident,
                "device_total_bytes": fleet.device.total_memory,
                "profile": fleet.profile() if args.qualify and count == args.counts[0] else None,
                "resident_host_terminal_match": timing_match,
                "qualification": quality,
                "pass": bool(
                    quality and quality["pass"] and timing_match and resident["warm_replay_exact"]
                ),
            }
            del fleet
        for boundary in ("host", "device"):
            if boundary in row:
                row[boundary]["physics_steps_s"] = row[boundary]["transitions_s"] * SUBSTEPS
        receipt["rows"].append(row)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
        print(
            f"{count}: {row['host']['transitions_s']:.1f} host transitions/s, pass={row['pass']}",
            flush=True,
        )
        if args.stop_on_invalid and (args.backend == "cpu" or args.qualify) and not row["pass"]:
            break
    return (
        int(
            (args.backend == "cpu" or args.qualify)
            and not all(row["pass"] for row in receipt["rows"])
        )
        * 2
    )


if __name__ == "__main__":
    raise SystemExit(main())
