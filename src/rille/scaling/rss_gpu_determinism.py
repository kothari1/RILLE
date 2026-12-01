"""Verify monolithic MJWarp replay, composition and matched observation timing."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import warp as wp

from .rss_cpu_scaling import PHASES, SUBSTEPS, TIMESTEP_S, load_model
from .rss_gpu_rollout import (
    CHECKPOINT,
    CPU_ENDPOINT_TOLERANCE_M,
    CPU_P95_TOLERANCE_M,
    ROUTE_WINDOWS,
    GpuFleet,
    cpu_reference,
    run_gpu,
)

FIXTURE = {
    "mjcf_sha256": "e91df8b64d336a20c710d0bcf52632b621740cac87fcf13a87b46b10f19f0c9b",
    "heightfield_sha256": "47048a897884a60aeda8db394f9c5ad2bdbbdabf2a3c6ee1f9ca82a15c63e3b3",
    "manifest_sha256": "1463139a158dfd7cb340e388cc49a26e61930f4ddb942ea04b6b05ddb77981b9",
}
BRAKE_PROFILE_WINDOW = sum(PHASES[:2]) + 1


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def first_difference(a, b):
    return next((i for i, (p, q) in enumerate(zip(a, b, strict=True), 1) if p != q), None)


def prepared(model, worlds, target, fields, nconmax, njmax, *, policy=None, nccdmax=None):
    # GpuFleet enables ALL immediately after uploading host model constants,
    # before allocating simulation data, stepping, profiling or capturing graphs.
    # The pinned MJWarp put_model paths do not recompute the constants on the GPU.
    return GpuFleet(
        model, worlds, None, "ALL", target, policy, (nconmax, njmax), fields, True, nccdmax=nccdmax
    )


def reset_for_composition(fleet, model):
    group = fleet.groups[0]
    positions = np.broadcast_to(model.qpos0, (fleet.count, model.nq)).astype(np.float32).copy()
    signs = np.where(np.arange(1, fleet.count) % 2 == 1, 1, -1)
    positions[1:, 1] += signs * 0.015
    upload = wp.array(positions, dtype=float, device=fleet.device)
    wp.copy(group.data.qpos, upload)
    wp.synchronize()


def contact_pressure(group):
    return {
        "overflow_worlds": int(np.count_nonzero(group.latched.numpy())),
        "contacts_peak": int(group.high_contacts.numpy()[0]),
        "constraints_peak_per_world": int(group.high_constraints.numpy().max()),
    }


def replay(fleet, model, terrain, reference, windows, execution):
    fleet.reset()
    if execution == "mixed_graph":
        reset_for_composition(fleet, model)
    group = fleet.groups[0]
    trace, selected = [], []
    finite, within = True, True
    first_duplicate_difference = None
    errors = []
    plain = execution == "plain_graph"
    for i in range(windows):
        if execution == "eager":
            group.window(True)
        else:
            fleet.launch(audit=not plain)
        obs = fleet.device_obs.numpy()
        trace.append(digest(obs))
        selected.append(digest(obs[0]))
        array_bits = obs.view(np.uint32)
        if first_duplicate_difference is None and not np.all(array_bits == array_bits[0]):
            first_duplicate_difference = i + 1
        finite = finite and bool(np.isfinite(obs).all())
        position = obs[:, :3]
        within = within and bool(
            ((terrain.east_m[0] <= position[:, 0]) & (position[:, 0] <= terrain.east_m[-1])).all()
            and (
                (terrain.north_m[0] <= position[:, 1]) & (position[:, 1] <= terrain.north_m[-1])
            ).all()
        )
        errors.append(np.linalg.norm(position - reference[i], axis=1))
    compared = np.asarray(errors)
    endpoint = float(compared[-1].max()) if finite else None
    p95 = float(np.quantile(compared, 0.95)) if finite else None
    worst_lane_p95 = float(np.quantile(compared, 0.95, axis=0).max()) if finite else None
    brake = float(np.linalg.norm(obs[:, model.nq : model.nq + 3], axis=1).max()) if finite else None
    pressure = None if plain else contact_pressure(group)
    return {
        "first_duplicate_difference_window": first_duplicate_difference,
        "exact_duplicate_worlds": first_duplicate_difference is None
        if execution != "mixed_graph"
        else None,
        "finite": finite,
        "within": within,
        "crossed_seam": bool((obs[:, 0] > terrain.seam_east_m).all()),
        "terminal_speed_m_s": brake,
        "cpu_p95_m": p95,
        "cpu_max_lane_p95_m": worst_lane_p95,
        "cpu_endpoint_max_m": endpoint,
        "within_cpu_tolerance": finite
        and p95 <= CPU_P95_TOLERANCE_M
        and worst_lane_p95 <= CPU_P95_TOLERANCE_M
        and endpoint <= CPU_ENDPOINT_TOLERANCE_M,
        "integrated_state_trace_sha256": hashlib.sha256("".join(trace).encode()).hexdigest(),
        "batch_trace": trace,
        "world_zero_trace": selected,
        "pressure": pressure,
    }


def grade(row, full):
    return bool(
        row["finite"]
        and row["within"]
        and row["within_cpu_tolerance"]
        and row["exact_duplicate_worlds"]
        and (row["pressure"] is None or not row["pressure"]["overflow_worlds"])
        and (not full or row["crossed_seam"] and row["terminal_speed_m_s"] < 0.03)
    )


def audit(model, terrain, reference, target, fields, count, args, anchor, brake_fields=None):
    series = {}
    executions = ["plain_graph", "audited_graph"]
    if args.eager:
        executions.append("eager")
    if args.composition:
        executions.append("mixed_graph")
    prepared_times = []
    isolation = (False, False)
    timing = None
    for execution in executions:
        print(f"{count}: auditing {execution}", flush=True)
        fleet = prepared(
            model, count, target, fields, args.nconmax, args.njmax, nccdmax=args.nccdmax
        )
        prepared_times.append(fleet.prepare_s)
        series[execution] = replay(fleet, model, terrain, reference, args.audit_windows, execution)
        if execution == "audited_graph":
            isolation = fleet.isolation(model.qpos0)
            if args.timing and args.audit_windows == ROUTE_WINDOWS:
                timing = measure(fleet, args, brake_fields)
        del fleet
        gc.collect()
    plain = series["plain_graph"]
    identical = {
        name: first_difference(plain["batch_trace"], row["batch_trace"])
        for name, row in series.items()
        if name not in ("plain_graph", "mixed_graph")
    }
    differences = {
        "cross_count_first_difference": first_difference(anchor, plain["world_zero_trace"])
        if anchor
        else None,
        "peer_composition_first_difference": first_difference(
            plain["world_zero_trace"], series["mixed_graph"]["world_zero_trace"]
        )
        if "mixed_graph" in series
        else None,
    }
    full = args.audit_windows == ROUTE_WINDOWS
    passed = (
        all(grade(row, full) for name, row in series.items() if name != "mixed_graph")
        and all(tick is None for tick in identical.values())
        and all(isolation)
    )
    return {
        "count": count,
        "passed_scope": passed
        and all(tick is None for tick in differences.values())
        and (timing is None or timing["exact_host_resident_timing_replay"]),
        "full_route": full,
        "within_batch_gate": passed,
        "selected_reset_isolated": isolation[0],
        "selected_action_isolated": isolation[1],
        "first_independent_replay_difference": identical,
        **differences,
        "graph_setup_s": prepared_times,
        "series": series,
        "timing": timing,
    }


def measure(fleet, args, brake_fields=None):
    result = {
        "host": run_gpu(fleet, args.repeats, args.timing_windows, True, args.minimum_timed_seconds),
        "resident": run_gpu(
            fleet, args.repeats, args.timing_windows, False, args.minimum_timed_seconds
        ),
    }
    return {
        **result,
        "exact_host_resident_timing_replay": result["host"]["warm_replay_exact"]
        and result["resident"]["warm_replay_exact"]
        and result["host"]["terminal_hashes"][0] == result["resident"]["terminal_hashes"][0],
        "device_total_bytes": fleet.device.total_memory,
        "device_free_before_setup_bytes": fleet.free_before,
        "device_free_after_setup_bytes": fleet.free_resident,
        "allocated_ccd_slots": fleet.groups[0].data.naccdmax,
        "cuda_profile_outside_timing": fleet.profile() if args.profile else None,
        "cuda_brake_profile_outside_timing": fleet.profile(
            checkpoint_window=BRAKE_PROFILE_WINDOW, checkpoint_fields=brake_fields
        )
        if brake_fields is not None
        else None,
    }


def warm_screen(fleet, timing, windows):
    # Inspect a separate audited replay so the extra launches and readbacks
    # stay outside both timed delivery boundaries.
    fleet.reset(warm=True)
    for _ in range(windows):
        fleet.launch(audit=True)
    state = fleet.device_obs.numpy()
    pressure = contact_pressure(fleet.groups[0])
    terminal_finite = bool(np.isfinite(state).all())
    terminal_hash = digest(state)
    terminal_matches = all(value == terminal_hash for value in timing["host"]["terminal_hashes"])
    return {
        "pressure": pressure,
        "terminal_finite": terminal_finite,
        "audited_terminal_sha256": terminal_hash,
        "audited_terminal_matches_timing": terminal_matches,
        "eligible_for_full_audit": terminal_finite
        and terminal_matches
        and not pressure["overflow_worlds"]
        and timing["exact_host_resident_timing_replay"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "output", "kernel-cache"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--counts", type=int, nargs="+", required=True)
    p.add_argument("--audit-windows", type=int, default=ROUTE_WINDOWS)
    p.add_argument("--timing-windows", type=int, default=24)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--minimum-timed-seconds", type=float, default=0.0)
    p.add_argument("--nconmax", type=int, default=128)
    p.add_argument("--njmax", type=int, default=512)
    p.add_argument("--nccdmax", type=int)
    p.add_argument("--anchor-receipt", type=Path)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--composition", action="store_true")
    p.add_argument("--timing", action="store_true")
    p.add_argument("--screen", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--stop-on-invalid", action="store_true")
    args = p.parse_args()
    if (
        not all(n > 0 for n in args.counts)
        or args.audit_windows not in range(1, ROUTE_WINDOWS + 1)
        or args.timing_windows not in range(1, 96)
        or args.repeats < 2
        or not (math.isfinite(args.minimum_timed_seconds) and args.minimum_timed_seconds >= 0)
        or min(args.nconmax, args.njmax) < 1
        or args.nccdmax is not None
        and not 1 <= args.nccdmax <= args.nconmax
    ):
        p.error(
            "Require positive batches and buffer capacities, valid route/timing windows and at least two repeats"
        )
    model, terrain, target, _, pins = load_model(args.scene, "compact-four", arena_kib=512)
    if pins != FIXTURE:
        raise ValueError(f"Pinned comparison fixture changed: {pins}")
    reference, _, fields = cpu_reference(model, target, None)
    brake_fields = (
        cpu_reference(model, target, None, checkpoint_window=BRAKE_PROFILE_WINDOW)[2]
        if args.profile
        else None
    )
    anchor = None
    if args.anchor_receipt:
        original = json.loads(args.anchor_receipt.read_bytes())
        if (
            original["fixture"] != FIXTURE
            or original["revision"] != args.revision
            or original["audit_windows"] != args.audit_windows
        ):
            raise ValueError("The anchor uses another fixture, pin or audit length")
        anchor = next(
            (
                row["series"]["plain_graph"]["world_zero_trace"]
                for row in original["rows"]
                if row["passed_scope"]
            ),
            None,
        )
        if anchor is None:
            raise ValueError("No qualified world-zero anchor was supplied")
    args.output.mkdir(parents=True)
    wp.config.kernel_cache_dir = str(args.kernel_cache)
    wp.init()
    wp.set_device("cuda:0")
    device = wp.get_device()
    if not device.is_cuda:
        raise RuntimeError("CUDA was not selected")
    output = {
        "fixture": FIXTURE,
        "revision": args.revision,
        "engine_module": mjw.__file__,
        "device": device.name,
        "mujoco": mj.__version__,
        "warp": wp.__version__,
        "determinism": "ALL before data allocation or capture",
        "physics_dt_s": TIMESTEP_S,
        "substeps": SUBSTEPS,
        "route": PHASES,
        "audit_windows": args.audit_windows,
        "timing_windows": args.timing_windows,
        "timing_checkpoint": CHECKPOINT,
        "brake_profile_checkpoint": BRAKE_PROFILE_WINDOW if args.profile else None,
        "repeats": args.repeats,
        "minimum_timed_s": args.minimum_timed_seconds,
        "nconmax": args.nconmax,
        "njmax": args.njmax,
        "nccdmax": args.nccdmax,
        "screen_only": args.screen,
        "rows": [],
    }
    path = args.output / "receipt.json"
    for count in args.counts:
        print(f"Preparing {count} monolithic worlds", flush=True)
        if args.screen:
            fleet = prepared(
                model, count, target, fields, args.nconmax, args.njmax, nccdmax=args.nccdmax
            )
            timing = measure(fleet, args, brake_fields)
            row = {
                "count": count,
                "timing": timing,
                "warm_screen": warm_screen(fleet, timing, args.timing_windows),
                "graph_setup_s": fleet.prepare_s,
                "full_route": False,
            }
            del fleet
            gc.collect()
        else:
            row = audit(
                model, terrain, reference, target, fields, count, args, anchor, brake_fields
            )
            if anchor is None:
                anchor = row["series"]["plain_graph"]["world_zero_trace"]
        output["rows"].append(row)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
        timings = row.get("timing") or {}
        ok = row["warm_screen"]["eligible_for_full_audit"] if args.screen else row["passed_scope"]
        check = "warm-screen" if args.screen else "full-route"
        print(
            f"{count}: {check}={ok} host transitions/s={timings.get('host', {}).get('transitions_s')}",
            flush=True,
        )
        if args.stop_on_invalid and not ok:
            break
    if args.screen:
        return (
            0 if all(row["warm_screen"]["eligible_for_full_audit"] for row in output["rows"]) else 2
        )
    return 0 if all(row["passed_scope"] for row in output["rows"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
