"""Bounded sensor-feedback policy search on the authored portable seam route."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .rss_cpu_scaling import PHASES, SUBSTEPS, Batch, load_model
from .rss_sensor_rollout import rig

BOUNDS = np.array([[0.5, 1.3], [0.0, 0.7], [0.0, 0.4]])
INITIAL = np.array([0.72, 0.12, 0.10])
EVAL_WORLDS = 8
REQUIRED_SUCCESSES = 7


def observe(batch, dofs):
    wheel = np.stack([row.qvel[dofs] for row in batch.data])
    imu = np.stack([row.sensordata for row in batch.data])
    if imu.shape != (len(batch.data), 6) or not (
        np.isfinite(wheel).all() and np.isfinite(imu).all()
    ):
        raise RuntimeError("Policy sensor observation was incomplete")
    return wheel, imu


def actions(params, wheel, imu, nominal, drive):
    if not drive:
        return np.zeros(wheel.shape)
    target = nominal * params[:, 0]
    forward = target + params[:, 2] * (target - wheel.mean(axis=1))
    correction = params[:, 1] * imu[:, -1]
    cmd = np.broadcast_to(forward[:, None], wheel.shape).copy()
    cmd[:, ::2] += correction[:, None]
    cmd[:, 1::2] -= correction[:, None]
    return np.clip(cmd, 0.0, 1.35 * nominal)


def rollout(batch, params, nominal, *, start_offsets=None, evaluate=None):
    wall = {"reset_s": 0.0, "collection_s": 0.0, "inference_s": 0.0, "reward_s": 0.0}
    started = perf_counter()
    batch.reset()
    if start_offsets is not None:
        for data, offset in zip(batch.data, start_offsets, strict=True):
            data.qpos[1] += offset
    wall["reset_s"] = perf_counter() - started
    dofs = batch.model.jnt_dofadr[batch.model.actuator_trnid[:, 0]]
    reward = np.zeros(len(params))
    track = []
    wheel, imu = observe(batch, dofs)
    settle, drive, _ = PHASES
    for index in range(sum(PHASES)):
        active = settle <= index < settle + drive
        started = perf_counter()
        batch.actions[:] = actions(params, wheel, imu, nominal, active)
        wall["inference_s"] += perf_counter() - started
        started = perf_counter()
        batch.step()
        wheel, imu = observe(batch, dofs)
        wall["collection_s"] += perf_counter() - started
        started = perf_counter()
        if index >= settle:
            normalized_speed = wheel.mean(axis=1) / nominal
            if active:
                reward += 1.0 - abs(normalized_speed - 1.12) - 0.25 * abs(imu[:, -1])
            else:
                reward -= abs(normalized_speed)
        wall["reward_s"] += perf_counter() - started
        if evaluate is not None:
            track.append(evaluate(batch))
    return reward, wall, track


def score(batch, terrain, params, nominal, offsets):
    # Evaluator positions and velocities are sampled after control delivery.
    # Actor inputs above contain only wheel sensors, body IMU and phase.
    def capture(state):
        return np.stack([np.r_[row.qpos[:3], row.qvel[:3]] for row in state.data])

    _, timing, track = rollout(
        batch,
        np.broadcast_to(params, (len(batch.data), len(params))),
        nominal,
        start_offsets=offsets,
        evaluate=capture,
    )
    track = np.stack(track)
    e, n = track[:, :, 0], track[:, :, 1]
    within = (
        (e >= terrain.east_m[0])
        & (e <= terrain.east_m[-1])
        & (n >= terrain.north_m[0])
        & (n <= terrain.north_m[-1])
    ).all(axis=0)
    progress_gate = e[-1] >= terrain.seam_east_m + 0.55
    stop_speed = np.linalg.norm(track[-1, :, 3:], axis=1)
    success = within & progress_gate & (stop_speed < 0.03)
    return {
        "score": int(np.count_nonzero(success)),
        "terrain_pass_count": int(np.count_nonzero(within)),
        "progress_pass_count": int(np.count_nonzero(progress_gate)),
        "brake_pass_count": int(np.count_nonzero(stop_speed < 0.03)),
        "endpoint_east_range_m": [float(e[-1].min()), float(e[-1].max())],
        "maximum_stop_speed_m_s": float(stop_speed.max()),
        "trajectory_sha256": hashlib.sha256(track.tobytes()).hexdigest(),
        "timing": timing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--population", type=int, default=60)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args()
    if not (1 <= args.workers <= args.population and 8 <= args.population and args.iterations > 0):
        parser.error("Use at least eight candidates with a bounded positive number of iterations")
    start = perf_counter()
    args.output.mkdir(parents=True)
    model, terrain, nominal, _, pins = load_model(args.scene, "compact-four", sensor_rig=rig)
    train = Batch(model, args.population, args.workers, align_sensors=True)
    validation = Batch(model, EVAL_WORLDS, min(EVAL_WORLDS, args.workers), align_sensors=True)
    generator = np.random.default_rng(args.seed)
    offsets = np.random.default_rng(args.seed + 1).uniform(-0.045, 0.045, size=EVAL_WORLDS)
    mean = INITIAL.copy()
    std = np.array([0.19, 0.20, 0.12])
    ledger = {
        **pins,
        "seed": args.seed,
        "workload": "portable sensor-feedback control, cross-entropy policy search",
        "initial_parameters": mean.tolist(),
        "policy_inputs": ["wheel angular rates", "six-channel body IMU", "control phase"],
        "training_reward": "wheel speed tracking, yaw rate penalty and wheels stopped after brake",
        "evaluation": (
            "At least seven of eight fixed held-out starts stay on terrain and finish "
            "0.55 m beyond the seam with speed below 0.03 m/s"
        ),
        "evaluation_seed": args.seed + 1,
        "evaluation_north_offsets_m": offsets.tolist(),
        "population": args.population,
        "workers": args.workers,
        "max_iterations": args.iterations,
        "rollout_policy_hz": 20,
        "initial_score": score(validation, terrain, mean, nominal, offsets),
        "first_score_wall_s": None,
        "rounds": [],
    }
    if ledger["initial_score"]["score"] >= REQUIRED_SUCCESSES:
        ledger["first_score_wall_s"] = perf_counter() - start
    try:
        for index in range(args.iterations):
            if ledger["first_score_wall_s"] is not None:
                break
            turns = np.clip(
                generator.normal(mean, std, size=(args.population, len(mean))),
                BOUNDS[:, 0],
                BOUNDS[:, 1],
            )
            training_start = perf_counter()
            reward, elapsed, _ = rollout(train, turns, nominal)
            training_wall = perf_counter() - training_start
            update = perf_counter()
            elites = turns[np.argsort(reward)[-args.population // 4 :]]
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), 0.035)
            optimizer_s = perf_counter() - update
            evaluated = score(validation, terrain, mean, nominal, offsets)
            if evaluated["score"] >= REQUIRED_SUCCESSES:
                ledger["first_score_wall_s"] = perf_counter() - start
            transitions = args.population * sum(PHASES)
            ledger["rounds"].append(
                {
                    "iteration": index + 1,
                    "parameters": mean.tolist(),
                    "median_training_reward": float(np.median(reward)),
                    "training_wall_s": training_wall,
                    "training_timing": elapsed,
                    "optimizer_s": optimizer_s,
                    "training_transitions": transitions,
                    "training_physics_steps": transitions * SUBSTEPS,
                    "evaluation": evaluated,
                }
            )
            print(
                f"Iteration {index + 1}, evaluation {evaluated['score']}/{EVAL_WORLDS}", flush=True
            )
        ledger["frozen_parameters"] = mean.tolist()
        previous = (
            ledger["rounds"][-1]["evaluation"] if ledger["rounds"] else ledger["initial_score"]
        )
        replay = score(validation, terrain, mean, nominal, offsets)
        ledger["frozen_replay"] = replay
        ledger["exact_frozen_replay"] = replay["trajectory_sha256"] == previous["trajectory_sha256"]
        ledger["total_wall_s"] = perf_counter() - start
    finally:
        train.close()
        validation.close()
    (args.output / "receipt.json").write_text(
        json.dumps(ledger, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return 0 if ledger["exact_frozen_replay"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
