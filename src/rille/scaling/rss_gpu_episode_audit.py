"""Compare staggered CUDA episodes with individually prepared solo worlds."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import mujoco_warp as mjw
import numpy as np
import warp as wp

from .rss_cpu_scaling import SUBSTEPS, TIMESTEP_S, load_model
from .rss_gpu_determinism import FIXTURE, digest, prepared
from .rss_gpu_rollout import ROUTE_WINDOWS, cpu_reference, read_frozen_policy
from .rss_sensor_rollout import rig

SCHEDULE = {
    # Events occur before the specified 20-tick window.
    "nominal": {},
    "staggered": {7: "reset", 74: "reset", 177: "reset"},
    "override": {43: "hold", 53: "drive", 157: "hold", 164: "drive"},
    "mixed": {11: "reset", 103: "hold", 107: "drive", 211: "reset"},
}
HELD_OUT_NORTH_OFFSETS_M = {
    "nominal": -0.012,
    "staggered": 0.017,
    "override": -0.023,
    "mixed": 0.027,
}
POLICY_SHA256 = "07286760a9cbe6c756d4e4ab8df1ee80a90bb1cf09bb047c1b1337daad6040d7"
POLICY_FIXTURE = {
    **FIXTURE,
    "mjcf_sha256": "177dadb159c308e5f774036f6437513ff49ce04a7ed4ae7f91315017411d234a",
}


def prepare_events(roles):
    reset = {}
    override = {}
    enabled = np.zeros(len(roles), dtype=bool)
    for window in range(ROUTE_WINDOWS):
        event = [SCHEDULE[role].get(window) for role in roles]
        reset_mask = np.array([command == "reset" for command in event])
        hold = np.array([command == "hold" for command in event])
        drive = np.array([command == "drive" for command in event])
        if reset_mask.any():
            reset[window] = wp.array(reset_mask, dtype=bool)
            enabled[reset_mask] = False
        if (hold | drive).any():
            enabled[hold] = True
            enabled[drive] = False
            override[window] = wp.array(enabled, dtype=bool)
    return reset, override


def run(fleet, roles, execution, references=None, *, windows=ROUTE_WINDOWS, spawn=None):
    part = fleet.groups[0]
    resets, overrides = prepare_events(roles)
    fleet.reset()
    if spawn is not None:
        pose = np.broadcast_to(spawn, part.data.qpos.shape).astype(np.float32).copy()
        pose[:, 1] += [HELD_OUT_NORTH_OFFSETS_M[role] for role in roles]
        wp.copy(part.data.qpos, wp.array(pose, dtype=float))
        if part.actor:
            mjw.forward(part.model, part.data)
    trace = []
    first_difference = {}
    lanes = roles_by_lane(roles)
    finite = True
    max_clock_error_s = 0.0
    max_observation_change = 0.0
    first_observation = None
    for window in range(windows):
        if window in resets:
            part.reset_selected(resets[window])
        if window in overrides:
            wp.copy(part.override, overrides[window])
        if execution == "eager":
            part.window(True)
        else:
            fleet.launch(audit=True)
        packed = fleet.device_obs.numpy()
        if part.actor:
            if first_observation is None:
                first_observation = packed.copy()
            max_observation_change = max(
                max_observation_change, float(abs(packed - first_observation).max())
            )
        clock = part.clock.numpy()
        actuator_hold = part.override.numpy()
        sim_time = part.data.time.numpy()
        controls = part.data.ctrl.numpy()
        finite = finite and all(
            np.isfinite(values).all() for values in (packed, sim_time, controls)
        )
        max_clock_error_s = max(
            max_clock_error_s, float(abs(sim_time - clock * (SUBSTEPS * TIMESTEP_S)).max())
        )
        if references is None:
            trace.append(
                (
                    packed[0].copy(),
                    int(clock[0]),
                    bool(actuator_hold[0]),
                    sim_time.view(np.uint32)[0],
                    controls[0].view(np.uint32).copy(),
                )
            )
        else:
            for role, indices in lanes.items():
                if role in first_difference:
                    continue
                values, policy_clock, is_held, time_bits, expected_controls = references[role][
                    window
                ]
                time_matches = sim_time.view(np.uint32)[indices] == time_bits
                controls_match = (controls[indices].view(np.uint32) == expected_controls).all(
                    axis=1
                )
                equal = (
                    np.all(packed[indices].view(np.uint32) == values.view(np.uint32), axis=1)
                    & (clock[indices] == policy_clock)
                    & (actuator_hold[indices] == is_held)
                    & time_matches
                    & controls_match
                )
                if not equal.all():
                    delta = abs(packed[indices] - values)
                    first_difference[role] = {
                        "policy_window_zero_based": window,
                        "first_mismatched_lane": int(indices[~equal][0]),
                        "clock_matches": bool((clock[indices] == policy_clock).all()),
                        "override_matches": bool((actuator_hold[indices] == is_held).all()),
                        "sim_time_exact": bool(time_matches.all()),
                        "controls_exact": bool(controls_match.all()),
                        "max_packed_abs_delta": float(delta.max())
                        if np.isfinite(delta).all()
                        else None,
                    }
    return trace, {
        "first_mismatch_from_solo": first_difference,
        "finite": finite,
        "max_sim_to_policy_clock_error_s": max_clock_error_s if finite else None,
        "clock_aligned": finite and max_clock_error_s < TIMESTEP_S,
        "overflow_worlds": int(np.count_nonzero(part.latched.numpy())),
        "terminal_state_sha256": digest(fleet.device_obs.numpy()),
        "terminal_clocks_sha256": digest(part.clock.numpy()),
        "terminal_sim_time_sha256": digest(sim_time),
        "terminal_controls_sha256": digest(controls),
        "max_observation_change_from_first": max_observation_change
        if part.actor and finite
        else None,
    }


def roles_by_lane(roles):
    return {role: np.flatnonzero(roles == role) for role in sorted(set(roles))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kernel-cache", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--counts", nargs="+", type=int, default=(1, 4, 8))
    parser.add_argument("--nconmax", type=int, default=128)
    parser.add_argument("--njmax", type=int, default=512)
    parser.add_argument("--nccdmax", type=int)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--windows", type=int, default=ROUTE_WINDOWS)
    parser.add_argument("--balanced-roles", action="store_true")
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    policy = read_frozen_policy(args.policy) if args.policy else None
    policy_hash = hashlib.sha256(args.policy.read_bytes()).hexdigest() if args.policy else None
    model, _, target, _, fixture = load_model(
        args.scene, "compact-four", rig if policy is not None else None, arena_kib=512
    )
    if (
        fixture != (POLICY_FIXTURE if args.policy else FIXTURE)
        or min(*args.counts, args.nconmax, args.njmax) < 1
        or args.nccdmax is not None
        and not 1 <= args.nccdmax <= args.nconmax
        or args.windows not in range(1, ROUTE_WINDOWS + 1)
        or args.policy
        and policy_hash != POLICY_SHA256
    ):
        raise ValueError("Use the sealed rover fixture and positive counts and buffer capacities")
    _, _, fields = cpu_reference(model, target, policy)
    wp.config.kernel_cache_dir = str(args.kernel_cache)
    wp.init()
    wp.set_device("cuda:0")

    limits = (args.nconmax, args.njmax)
    solo = prepared(model, 1, target, fields, *limits, policy=policy, nccdmax=args.nccdmax)
    spawn = model.qpos0 if args.policy else None
    references, reference_receipts = {}, {}
    for role in SCHEDULE:
        references[role], reference_receipts[role] = run(
            solo, np.array([role]), "graph", windows=args.windows, spawn=spawn
        )
    del solo
    gc.collect()
    result = {
        "fixture": fixture,
        "revision": args.revision,
        "device": wp.get_device().name,
        "nconmax": args.nconmax,
        "njmax": args.njmax,
        "nccdmax": args.nccdmax,
        "windows": args.windows,
        "policy_sha256": policy_hash,
        "observation": "wheel rates and 6 IMU channels" if args.policy else "qpos and qvel",
        "held_out_initial_north_offsets_m": HELD_OUT_NORTH_OFFSETS_M if args.policy else None,
        "schedule": SCHEDULE,
        "solo": reference_receipts,
        "rows": [],
    }
    args.output.mkdir(parents=True)
    for count in args.counts:
        if args.balanced_roles:
            roles = np.resize(list(SCHEDULE), count)
        else:
            roles = np.full(count, "nominal", dtype="<U12")
            roles[-min(count, 4) :] = list(SCHEDULE)[-min(count, 4) :]
        reads = {}
        for rep in ("graph", "fresh_graph", "eager") if args.eager else ("graph", "fresh_graph"):
            fleet = prepared(
                model, count, target, fields, *limits, policy=policy, nccdmax=args.nccdmax
            )
            _, reads[rep] = run(
                fleet,
                roles,
                "eager" if rep == "eager" else "graph",
                references,
                windows=args.windows,
                spawn=spawn,
            )
            del fleet
            gc.collect()
        passed = all(
            item["clock_aligned"]
            and not item["first_mismatch_from_solo"]
            and not item["overflow_worlds"]
            and (policy is None or item["max_observation_change_from_first"] > 0)
            for item in [*reads.values(), *reference_receipts.values()]
        )
        result["rows"].append(
            {
                "worlds": count,
                "role_sizes": {k: len(v) for k, v in roles_by_lane(roles).items()},
                "reads": reads,
                "passed": passed,
            }
        )
        (args.output / "receipt.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"{count} independent episodes passed={passed}", flush=True)
    return 0 if all(row["passed"] for row in result["rows"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
