"""Validate the MJWarp soil kernel (``rille.soil_warp``) against the CPU model.

Three checks, written to one JSON receipt:

(a) Single-step force parity. CPU-driven soil states (planar slope, cross-slope
    and the heightfield fixture) are uploaded to MJWarp and ``mjw.forward`` is run.
    The kernel's ``xfrc_applied`` is compared with ``SoilModel.apply`` evaluated on
    the *same* MJWarp contact set and state (``soil_warp.host_view``, float64).
    The CPU-MuJoCo end-to-end difference (its own contacts and solver) is
    reported alongside for context.
(b) The planar slope sweep of ``scripts/soil_slope_sweep.py`` on MJWarp, against
    the committed CPU receipt (MuJoCo 3.3.7) and a CPU rerun in this environment.
(c) A many-world fixture batch on the GPU at the 20 Hz x 20-substep route
    schedule: finiteness, identical lanes, overflow, and physics steps/s with soil
    against rigid contact.

    python scripts/soil_warp_check.py --output benchmarks/soil/warp-check.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mujoco as mj  # noqa: E402
import mujoco_warp as mjw  # noqa: E402
import warp as wp  # noqa: E402
from mujoco_warp._src.types import DeterminismType  # noqa: E402

import soil_slope_sweep as sweep  # noqa: E402
from rille.portable_mujoco import CONTROLLER_DEFAULT, GRAVITY_M_S2, TIMESTEP_S  # noqa: E402
from rille.soil import SoilModel, SoilSpec  # noqa: E402
from rille.soil_warp import SoilWarp, host_view  # noqa: E402

FIXTURE = ROOT / "benchmarks" / "fixture"
CPU_RECEIPT = ROOT / "benchmarks" / "soil" / "slope-sweep.json"
CHUNK = 100


# ---------------------------------------------------------------- kernels


@wp.func
def _yaw(q0: float, q1: float, q2: float, q3: float) -> float:
    return wp.atan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2 * q2 + q3 * q3))


@wp.kernel
def heading_hold(
    qpos: wp.array2d(dtype=float),
    ctrl: wp.array2d(dtype=float),
    nu: int,
    target: float,
    gain: float,
    cap: float,
    driving: int,
):
    """``soil_slope_sweep.drive``'s heading hold (yaw -> 0) on device."""
    w = wp.tid()
    delta = float(0.0)
    base = float(0.0)
    if driving != 0:
        base = target
        yaw = _yaw(qpos[w, 3], qpos[w, 4], qpos[w, 5], qpos[w, 6])
        delta = wp.clamp(gain * (-yaw), -cap, cap)
    for i in range(nu):
        if driving == 0:
            ctrl[w, i] = 0.0
        elif i % 2 == 0:
            ctrl[w, i] = base - delta
        else:
            ctrl[w, i] = base + delta


@wp.kernel
def sample(
    qpos: wp.array2d(dtype=float),
    qvel: wp.array2d(dtype=float),
    hinges: wp.array(dtype=int),
    details: wp.array3d(dtype=float),
    radius: float,
    with_soil: int,
    acc: wp.array2d(dtype=wp.float64),
):
    """Accumulate the steady-state means that ``soil_slope_sweep.drive`` reports."""
    w = wp.tid()
    q0, q1, q2, q3 = qpos[w, 3], qpos[w, 4], qpos[w, 5], qpos[w, 6]
    # R^T v with R from the MuJoCo (w, x, y, z) quaternion.
    r00 = q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3
    r01 = 2.0 * (q1 * q2 - q0 * q3)
    r10 = 2.0 * (q1 * q2 + q0 * q3)
    r11 = q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3
    r20 = 2.0 * (q1 * q3 - q0 * q2)
    r21 = 2.0 * (q2 * q3 + q0 * q1)
    vx, vy, vz = qvel[w, 0], qvel[w, 1], qvel[w, 2]
    rate = float(0.0)
    n = hinges.shape[0]
    for i in range(n):
        rate += qvel[w, hinges[i]] + qvel[w, 4]
    acc[w, 0] += wp.float64(r00 * vx + r10 * vy + r20 * vz)
    acc[w, 1] += wp.float64(r01 * vx + r11 * vy + r21 * vz)
    acc[w, 2] += wp.float64(rate / float(n) * radius)
    if with_soil != 0:
        slip = float(0.0)
        traction = float(0.0)
        resistance = float(0.0)
        sink = float(0.0)
        angle = float(0.0)
        m = details.shape[1]
        for k in range(m):
            slip += details[w, k, 6]
            traction += details[w, k, 11]
            resistance += details[w, k, 12]
            sink += details[w, k, 8]
            angle += wp.atan(details[w, k, 7]) * (180.0 / wp.pi)
        acc[w, 3] += wp.float64(slip / float(m))
        acc[w, 4] += wp.float64(traction)
        acc[w, 5] += wp.float64(resistance)
        acc[w, 6] += wp.float64(sink / float(m))
        acc[w, 7] += wp.float64(angle / float(m))
    acc[w, 8] += wp.float64(1.0)


@wp.kernel
def track_peak(qvel: wp.array2d(dtype=float), peak: wp.array(dtype=float)):
    w = wp.tid()
    v = wp.sqrt(qvel[w, 0] * qvel[w, 0] + qvel[w, 1] * qvel[w, 1] + qvel[w, 2] * qvel[w, 2])
    peak[w] = wp.max(peak[w], v)


@wp.kernel
def fill_ctrl(ctrl: wp.array2d(dtype=float), value: float):
    w, i = wp.tid()
    ctrl[w, i] = value


# ---------------------------------------------------------------- helpers


def _graphable():
    return wp.get_device().is_cuda


class Runner:
    """Run a Python block of launches eagerly, or as a captured CUDA graph."""

    def __init__(self, fn):
        self.fn, self.graph = fn, None

    def __call__(self):
        if not _graphable():
            self.fn()
            return
        if self.graph is None:
            self.fn()  # compile and warm up outside capture
            wp.synchronize()
            with wp.ScopedCapture() as capture:
                self.fn()
            self.graph = capture.graph
            return  # the warm-up call already did this block's work
        wp.capture_launch(self.graph)


def errors(gpu, ref, bodies):
    diff = np.abs(gpu[bodies] - ref[bodies])
    scale = float(np.abs(ref[bodies, :3]).max()) or 1.0
    return {
        "max_abs_force_error_n": float(diff[:, :3].max()),
        "max_abs_torque_error_nm": float(diff[:, 3:].max()),
        "max_force_n": scale,
        "max_relative_force_error": float(diff[:, :3].max() / scale),
    }


# ---------------------------------------------------------------- (a) parity


def parity(bundle, p, spec):
    radius, width = p["wheel_radius_m"], p["wheel_width_m"]
    target = p["drive_target_m_s"] / radius
    cases = []

    def snapshot(label, model, data, soil_cpu, step):
        m = mjw.put_model(model)
        d = mjw.put_data(model, data, nworld=1, nconmax=128, njmax=512)
        mjw.forward(m, d)
        soil = SoilWarp(model, m, d, spec, radius=radius, width=width)
        soil.apply()
        gpu = d.xfrc_applied.numpy()[0].astype(np.float64)
        same = host_view(d, 0)
        soil_cpu.apply(model, same)
        ref = same.xfrc_applied
        cpu = mj.MjData(model)
        mj.mj_setState(model, cpu, _state(model, data), mj.mjtState.mjSTATE_INTEGRATION)
        mj.mj_forward(model, cpu)
        soil_cpu.apply(model, cpu)
        cpu_last = soil_cpu.last
        gpu_last = soil.last()
        bodies = soil_cpu.wheel_bodies
        wheel_contacts = sum(
            1
            for g, a in zip(same.contact.geom, same.contact.efc_address)
            if a >= 0 and soil_cpu.terrain in g
        )
        cases.append(
            {
                "case": label,
                "step": step,
                "mjwarp_wheel_contacts": int(wheel_contacts),
                "cpu_mujoco_wheel_contacts": int(
                    sum(
                        1
                        for i in range(cpu.ncon)
                        if cpu.contact.efc_address[i] >= 0
                        and soil_cpu.terrain in cpu.contact.geom[i]
                        and any(g in soil_cpu.row_of_geom for g in cpu.contact.geom[i])
                    )
                ),
                "same_contact_set": errors(gpu, ref, bodies),
                "overflow": int(soil.overflow.numpy()[0]),
                "end_to_end_vs_cpu_mujoco": errors(gpu, cpu.xfrc_applied, bodies)
                | {
                    "max_abs_normal_load_diff_n": float(
                        np.abs(gpu_last["normal_n"][0] - cpu_last["normal_n"]).max()
                    )
                    if cpu_last is not None
                    else None,
                },
            }
        )

    for label, slope, cross in (("planar +10 deg", 10, False), ("cross-slope 15 deg", 15, True)):
        model, data = sweep.planar_model(bundle, p, spec, slope, cross=cross)
        soil_cpu = SoilModel(model, spec, radius=radius, width=width)
        for step in range(1, 1601):
            data.ctrl[:] = target if step > 400 else 0.0
            soil_cpu.step(model, data)
            if step in (400, 800, 1600):
                snapshot(label, model, data, soil_cpu, step)

    from rille.scaling.rss_cpu_scaling import load_model

    model, _, _, _, _ = load_model(FIXTURE, "compact-four", soil=spec)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    soil_cpu = SoilModel(model, spec, radius=radius, width=width)
    for step in range(1, 3001):
        data.ctrl[:] = target if step > 600 else 0.0
        soil_cpu.step(model, data)
        if step % 300 == 0:
            snapshot("fixture heightfield", model, data, soil_cpu, step)
    worst = {
        key: max(c["same_contact_set"][key] for c in cases)
        for key in ("max_abs_force_error_n", "max_abs_torque_error_nm", "max_relative_force_error")
    }
    return {"cases": cases, "worst_same_contact_set": worst}


def _state(model, data):
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(model, spec))
    mj.mj_getState(model, data, state, spec)
    return state


# ---------------------------------------------------------------- (b) sweep


def gpu_drive(bundle, p, spec, slope_deg, *, cross=False, drive_s=20.0):
    model, data = sweep.planar_model(bundle, p, spec, slope_deg, cross=cross)
    m = mjw.put_model(model)
    d = mjw.put_data(model, data, nworld=1, nconmax=32, njmax=64)
    mjw.forward(m, d)
    r = p["wheel_radius_m"]
    soil = SoilWarp(model, m, d, spec, radius=r, width=p["wheel_width_m"]) if spec else None
    target = p["drive_target_m_s"] / r
    control = CONTROLLER_DEFAULT | p.get("controller", {})
    gain = control["heading_gain_s_inv"] * p["track_half_m"] / r
    cap = control["max_turn_fraction"] * target
    hinges = wp.array(
        [model.jnt_dofadr[model.actuator_trnid[i, 0]] for i in range(model.nu)], dtype=int
    )
    acc = wp.zeros((1, 9), dtype=wp.float64)
    details = soil.details if soil else wp.zeros((1, 1, 13), dtype=float)

    def block(driving, sampling):
        def fn():
            for _ in range(CHUNK):
                wp.launch(heading_hold, 1, [d.qpos, d.ctrl, model.nu, target, gain, cap, driving])
                if soil:
                    soil.apply()
                mjw.step(m, d)
                if sampling:
                    wp.launch(sample, 1, [d.qpos, d.qvel, hinges, details, r, int(bool(soil)), acc])

        return Runner(fn)

    settle, drive, measure = block(0, False), block(1, False), block(1, True)
    steps_settle = round(sweep.SETTLE_S / TIMESTEP_S)
    steps_drive = round(drive_s / TIMESTEP_S)
    assert steps_settle % CHUNK == 0 and steps_drive % (2 * CHUNK) == 0
    start = perf_counter()
    for _ in range(steps_settle // CHUNK):
        settle()
    for _ in range(steps_drive // 2 // CHUNK):
        drive()
    for _ in range(steps_drive // 2 // CHUNK):
        measure()
    a = acc.numpy()[0]
    wall = perf_counter() - start
    count = a[8]
    v_x, v_y, omega_r = a[0] / count, a[1] / count, a[2] / count
    out = {
        "slope_deg": slope_deg,
        "cross_slope": cross,
        "contact": "soil" if spec else "rigid",
        "steady_v_x_m_s": float(v_x),
        "steady_v_y_m_s": float(v_y),
        "steady_wheel_omega_r_m_s": float(omega_r),
        "steady_slip_ratio": float((omega_r - v_x) / max(abs(omega_r), abs(v_x), 1e-9)),
        "finite": bool(np.isfinite(d.qpos.numpy()).all()),
        "wall_s": wall,
    }
    if soil:
        weight = float(np.sum(model.body_mass) * GRAVITY_M_S2)
        out |= {
            "model_mean_wheel_slip": float(a[3] / count),
            "drawbar_pull_over_weight": float((a[4] + a[5]) / count / weight),
            "mean_sinkage_m": float(a[6] / count),
            "mean_slip_angle_deg": float(a[7] / count),
            "soil_overflow": int(soil.overflow.numpy()[0]),
        }
    out["mjwarp_overflow"] = int(d.overflow.numpy()[0])
    return out


def slope_table(bundle, p, spec, drive_s):
    receipt = json.loads(CPU_RECEIPT.read_text(encoding="utf-8"))
    committed = {
        (r["slope_deg"], r["cross_slope"], r["contact"]): r
        for r in receipt["slope_sweep"] + receipt["cross_slope"]
    }
    rows = []
    conditions = [(s, False) for s in (-10, 0, 10, 20)] + [(10, True), (15, True)]
    for slope, cross in conditions:
        gpu = gpu_drive(bundle, p, spec, slope, cross=cross, drive_s=drive_s)
        cpu_here = sweep.drive(bundle, p, spec, slope, cross=cross, drive_s=drive_s)
        cpu_337 = committed.get((slope, cross, "soil"))
        row = {"slope_deg": slope, "cross_slope": cross, "mjwarp": gpu}
        row["cpu_this_env"] = {k: cpu_here[k] for k in _KEYS if k in cpu_here}
        if cpu_337 and drive_s == 20.0:
            row["cpu_committed_mujoco_3_3_7"] = {k: cpu_337[k] for k in _KEYS if k in cpu_337}
        for name in ("cpu_this_env", "cpu_committed_mujoco_3_3_7"):
            if name in row:
                row[f"diff_vs_{name}"] = {
                    k: gpu[k] - row[name][k]
                    for k in ("steady_slip_ratio", "steady_v_x_m_s", "steady_v_y_m_s")
                }
        rows.append(row)
        print(
            f"sweep {slope:+3d}{' cross' if cross else ''}: "
            f"gpu slip {gpu['steady_slip_ratio']:+.4f} "
            f"v_y {gpu['steady_v_y_m_s']:+.4f} | cpu slip {cpu_here['steady_slip_ratio']:+.4f} "
            f"v_y {cpu_here['steady_v_y_m_s']:+.4f}",
            flush=True,
        )
    rigid = gpu_drive(bundle, p, None, 10, drive_s=drive_s)
    return {"rows": rows, "rigid_mjwarp_plus10": rigid}


_KEYS = (
    "steady_v_x_m_s",
    "steady_v_y_m_s",
    "steady_wheel_omega_r_m_s",
    "steady_slip_ratio",
    "drawbar_pull_over_weight",
    "mean_slip_angle_deg",
    "mean_sinkage_m",
    "wall_s",
)


# ---------------------------------------------------------------- (c) batch


def batch(spec, worlds, mode, repeats):
    from rille.scaling.rss_cpu_scaling import PHASES, SUBSTEPS, load_model

    model, bundle, target, _, _ = load_model(FIXTURE, "compact-four", soil=spec)
    p = sweep._parameters(bundle, "compact-four")
    m = mjw.put_model(model)
    m.opt.deterministic = int(getattr(DeterminismType, mode))
    d = mjw.put_data(model, mj.MjData(model), nworld=worlds, nconmax=128, njmax=512)
    soil = (
        SoilWarp(model, m, d, spec, radius=p["wheel_radius_m"], width=p["wheel_width_m"])
        if spec
        else None
    )

    peak = wp.zeros(worlds, dtype=float)

    def window(value):
        def fn():
            wp.launch(fill_ctrl, (worlds, model.nu), [d.ctrl, value])
            for _ in range(SUBSTEPS):
                if soil:
                    soil.apply()
                mjw.step(m, d)
            wp.launch(track_peak, worlds, [d.qvel, peak])  # once per 20 Hz window

        return Runner(fn)

    still, go = window(0.0), window(float(target))
    schedule = [still] * PHASES[0] + [go] * PHASES[1] + [still] * PHASES[2]
    # Warm up / capture both graphs on a throwaway pass, then time full routes.
    mjw.reset_data(m, d)
    still()
    go()
    walls = []
    for _ in range(repeats):
        mjw.reset_data(m, d)
        mjw.forward(m, d)
        peak.zero_()
        wp.synchronize()
        t = perf_counter()
        for run in schedule:
            run()
        wp.synchronize()
        walls.append(perf_counter() - t)
    qpos, qvel, peaks = d.qpos.numpy(), d.qvel.numpy(), peak.numpy()
    steps = len(schedule) * SUBSTEPS
    out = {
        "contact": "soil" if spec else "rigid",
        "determinism": mode,
        "worlds": worlds,
        "physics_steps_per_world": steps,
        "wall_s": walls,
        "physics_steps_per_s": worlds * steps / min(walls),
        "finite": bool(np.isfinite(qpos).all() and np.isfinite(qvel).all()),
        "lanes_bit_identical": bool((qpos == qpos[0]).all() and (qvel == qvel[0]).all()),
        "distinct_final_states": int(len(np.unique(np.c_[qpos, qvel], axis=0))),
        "mjwarp_overflow_worlds": int(np.count_nonzero(d.overflow.numpy())),
        "soil_overflow_worlds": int(np.count_nonzero(soil.overflow.numpy())) if soil else None,
        "lane0_final_east_m": float(qpos[0, 0]),
        "crossed_seam": bool(np.all(qpos[:, 0] > bundle.seam_east_m)),
        "max_terminal_speed_m_s": float(np.linalg.norm(qvel[:, :3], axis=1).max()),
        "drive_target_m_s": float(p["drive_target_m_s"]),
        "median_peak_window_speed_m_s": float(np.median(peaks)),
        "worlds_peak_speed_over_0p5_m_s": int(np.count_nonzero(peaks > 0.5)),
        "worlds_peak_speed_over_1_m_s": int(np.count_nonzero(peaks > 1.0)),
        "max_peak_window_speed_m_s": float(peaks.max()),
    }
    return out


def cpu_batch_reference(spec):
    """Same route schedule on MuJoCo CPU with ``SoilModel`` (one world), for context."""
    from rille.scaling.rss_cpu_scaling import Batch, command_targets, load_model

    model, bundle, target, _, _ = load_model(FIXTURE, "compact-four", soil=spec)
    p = sweep._parameters(bundle, "compact-four")
    soil = SoilModel(model, spec, radius=p["wheel_radius_m"], width=p["wheel_width_m"])
    b = Batch(model, 1, 1, soil=soil)
    for action in command_targets(target):
        b.actions.fill(action)
        b.step()
    return {"final_east_m": float(b.obs[0, 0]), "final_north_m": float(b.obs[0, 1])}


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=1024)
    parser.add_argument("--drive-s", type=float, default=20.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip", nargs="*", default=(), choices=("parity", "sweep", "batch"))
    args = parser.parse_args()
    bundle = sweep.load_bundle(FIXTURE)
    p = sweep._parameters(bundle, "compact-four")
    spec = SoilSpec()
    device = wp.get_device()
    receipt = {
        "schema": "rille.soil-warp-check/1.0",
        "rover": "compact-four",
        "mujoco": mj.__version__,
        "mujoco_warp": getattr(mjw, "__version__", None),
        # Last path components only, e.g. mjwarp-fix/recenter/mujoco_warp.
        "mujoco_warp_module": "/".join(Path(mjw.__file__).parts[-4:-1]),
        "warp": wp.__version__,
        "device": str(device),
        "device_name": device.name,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timestep_s": TIMESTEP_S,
        "soil_spec": spec.as_dict(),
    }
    if "parity" not in args.skip:
        receipt["parity"] = parity(bundle, p, spec)
        print("parity", receipt["parity"]["worst_same_contact_set"], flush=True)
    if "sweep" not in args.skip:
        receipt["slope_sweep"] = slope_table(bundle, p, spec, args.drive_s)
    if "batch" not in args.skip:
        if not device.is_cuda:
            raise SystemExit("The batch check needs a CUDA device")
        runs = []
        for mode in ("NONE", "ALL"):
            for s in (None, spec):
                runs.append(batch(s, args.worlds, mode, args.repeats))
                r = runs[-1]
                print(
                    f"batch {r['contact']:5s} {mode:4s} {r['physics_steps_per_s']:.3e} steps/s "
                    f"identical={r['lanes_bit_identical']} finite={r['finite']} "
                    f"overflow={r['mjwarp_overflow_worlds']}/{r['soil_overflow_worlds']} "
                    f">1m/s={r['worlds_peak_speed_over_1_m_s']}",
                    flush=True,
                )
        speed = {(r["contact"], r["determinism"]): r["physics_steps_per_s"] for r in runs}
        receipt["batch"] = {
            "runs": runs,
            "soil_over_rigid_throughput": {
                mode: speed[("soil", mode)] / speed[("rigid", mode)] for mode in ("NONE", "ALL")
            },
            "cpu_soil_reference_one_world": cpu_batch_reference(spec),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
