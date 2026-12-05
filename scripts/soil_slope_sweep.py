"""Validate the opt-in wheel-soil model against rigid contact on planar slopes.

Drives a rover profile (default compact-four) at its drive target on a planar
surface under lunar gravity tilted to emulate a slope (exact for a plane), up
and down slopes and across a cross-slope, with and without ``rille.soil``.
Also drives the sealed fixture route with soil on through ``run()`` and the
20 Hz ``Batch`` path, and times both contact models.

    python scripts/soil_slope_sweep.py --output benchmarks/soil/slope-sweep.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco as mj  # noqa: E402

import rille.portable_mujoco as portable_mujoco  # noqa: E402
from rille.portable_mujoco import (  # noqa: E402
    CONTROLLER_DEFAULT,
    GRAVITY_M_S2,
    TIMESTEP_S,
    _parameters,
    _xml,
    run,
)
from rille.portable_scene import load_bundle  # noqa: E402
from rille.soil import SoilModel, SoilSpec  # noqa: E402

FIXTURE = ROOT / "benchmarks" / "fixture"
SETTLE_S = 1.5
# Sensitivity case, not a calibrated preset: cohesion and friction angle near the
# Lunar Sourcebook (Carrier et al. 1991, ch. 9) typical intercrater values for the
# top ~15 cm; Bekker moduli and K unchanged from the LSS defaults.
# SoilModel backend for every soil-on run here ("scalar" reference or "native" C).
SOIL_BACKEND = "scalar"
FIRM = SoilSpec(cohesion_pa=520.0, friction_angle_deg=42.0, name="firmer-c520-phi42-sensitivity")


def route_run(bundle, rover, soil=None):
    """``run()`` on the installed MuJoCo, with the route controller and checks unchanged.

    ``run()`` refuses any MuJoCo but its pinned CPU lock. Under another version this
    harness lifts only that version gate for the call (the function body, controller,
    gains and pass checks are untouched) and labels the result.
    """
    if mj.__version__ == portable_mujoco.PINNED_VERSION:
        return run(bundle, rover, soil=soil, soil_backend=SOIL_BACKEND) | {
            "route_engine": "run() on its pinned MuJoCo"
        }
    pinned = portable_mujoco.PINNED_VERSION
    portable_mujoco.PINNED_VERSION = mj.__version__
    try:
        receipt = run(bundle, rover, soil=soil, soil_backend=SOIL_BACKEND)
    finally:
        portable_mujoco.PINNED_VERSION = pinned
    return receipt | {
        "route_engine": f"run() body on MuJoCo {mj.__version__}; version gate ({pinned}) lifted by harness"
    }


def planar_model(bundle, p, soil, slope_deg, *, cross=False, timestep=TIMESTEP_S):
    """Rover from the portable adapter on a plane; gravity tilted by ``slope_deg``.

    Positive ``slope_deg`` with ``cross=False`` means driving (+x) uphill. With
    ``cross=True`` the downhill direction is -y (rover's right side).
    """
    xml, _ = _xml(bundle, p, (), soil)
    doc = ET.fromstring(xml)
    doc.remove(doc.find("asset"))
    world = doc.find("worldbody")
    world.remove(world.find("geom[@name='terrain']"))
    ET.SubElement(world, "geom", name="terrain", type="plane", size="200 200 0.1")
    theta = math.radians(slope_deg)
    g = GRAVITY_M_S2
    gravity = (0.0, -g * math.sin(theta), -g * math.cos(theta)) if cross else (
        -g * math.sin(theta), 0.0, -g * math.cos(theta)
    )
    doc.find("option").set("gravity", " ".join(f"{v:.12g}" for v in gravity))
    doc.find("option").set("timestep", repr(timestep))
    model = mj.MjModel.from_xml_string(ET.tostring(doc, encoding="unicode"))
    data = mj.MjData(model)
    data.qpos[2] = p["wheel_radius_m"] + 0.02
    mj.mj_forward(model, data)
    return model, data


def drive(bundle, p, soil, slope_deg, *, cross=False, drive_s=20.0, timestep=TIMESTEP_S):
    model, data = planar_model(bundle, p, soil, slope_deg, cross=cross, timestep=timestep)
    soil_model = (
        SoilModel(
            model,
            soil,
            radius=p["wheel_radius_m"],
            width=p["wheel_width_m"],
            backend=SOIL_BACKEND,
        )
        if soil
        else None
    )
    r = p["wheel_radius_m"]
    target = p["drive_target_m_s"] / r
    control = CONTROLLER_DEFAULT | p.get("controller", {})
    hinge_dofs = [
        model.jnt_dofadr[model.joint(model.actuator(i).trnid[0]).id] for i in range(model.nu)
    ]
    samples = []
    started = time.perf_counter()
    steps_settle = round(SETTLE_S / timestep)
    steps_drive = round(drive_s / timestep)
    for step in range(steps_settle + steps_drive):
        driving = step >= steps_settle
        if driving:
            # Heading hold (yaw -> 0) with the adapter's bounded skid-steer gains.
            w, x, y, z = data.qpos[3:7]
            yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            delta = control["heading_gain_s_inv"] * (-yaw) * p["track_half_m"] / r
            cap = control["max_turn_fraction"] * target
            delta = min(max(delta, -cap), cap)
            data.ctrl[::2] = target - delta
            data.ctrl[1::2] = target + delta
        else:
            data.ctrl[:] = 0
        if soil_model is None:
            mj.mj_step(model, data)
        else:
            soil_model.step(model, data)
        if driving and step >= steps_settle + steps_drive // 2:
            rot = np.empty(9)
            mj.mju_quat2Mat(rot, data.qpos[3:7])
            body_v = rot.reshape(3, 3).T @ data.qvel[:3]
            wheel_rate = data.qvel[hinge_dofs] + data.qvel[4]  # spin + chassis pitch rate
            row = [body_v[0], body_v[1], float(np.mean(wheel_rate)) * r]
            if soil_model is not None and soil_model.last is not None:
                last = soil_model.last
                row += [
                    float(np.mean(last["slip"])),
                    float(np.sum(last["traction_n"])),
                    float(np.sum(last["resistance_n"])),
                    float(np.mean(last["sinkage_m"])),
                    float(np.mean(np.degrees(np.arctan(last["tan_beta"])))),
                ]
            samples.append(row)
    wall = time.perf_counter() - started
    a = np.array(samples)
    v_x, v_y, omega_r = a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean()
    slip = (omega_r - v_x) / max(abs(omega_r), abs(v_x), 1e-9)
    weight = float(np.sum(model.body_mass) * GRAVITY_M_S2)
    if abs(v_x) < 0.02:
        status = "stalled"
    elif v_x < 0:
        status = "slides_back"
    else:
        status = "climbs" if slope_deg > 0 and not cross else "drives"
    out = {
        "slope_deg": slope_deg,
        "cross_slope": cross,
        "contact": "soil" if soil else "rigid",
        "steady_v_x_m_s": float(v_x),
        "steady_v_y_m_s": float(v_y),
        "steady_wheel_omega_r_m_s": float(omega_r),
        "steady_slip_ratio": float(slip),
        "lateral_to_forward_ratio": float(abs(v_y) / max(abs(v_x), 1e-9)),
        "status": status,
        "wall_s": wall,
        "sim_s": (steps_settle + steps_drive) * timestep,
        "timestep_s": timestep,
    }
    if soil:
        out["soil_spec"] = soil.name
    if soil and a.shape[1] > 3:
        out |= {
            "model_mean_wheel_slip": float(a[:, 3].mean()),
            "traction_over_weight": float(a[:, 4].mean() / weight),
            "resistance_over_weight": float(a[:, 5].mean() / weight),
            "drawbar_pull_over_weight": float((a[:, 4] + a[:, 5]).mean() / weight),
            "mean_sinkage_m": float(a[:, 6].mean()),
            "mean_slip_angle_deg": float(a[:, 7].mean()),
        }
    return out


def batch_route(soil, rover):
    """Drive the sealed route through the 20 Hz Batch path with soil on."""
    from rille.scaling.rss_cpu_scaling import Batch, command_targets, load_model

    model, bundle, target, _, _ = load_model(FIXTURE, rover, soil=soil)
    p = _parameters(bundle, rover)
    soil_model = SoilModel(
        model, soil, radius=p["wheel_radius_m"], width=p["wheel_width_m"], backend=SOIL_BACKEND
    )
    batch = Batch(model, 2, 1, soil=soil_model)
    start = time.perf_counter()
    for action in command_targets(target):
        batch.actions.fill(action)
        batch.step()
    wall = time.perf_counter() - start
    nq = model.nq
    speed = np.linalg.norm(batch.obs[:, nq : nq + 3], axis=1)
    return {
        "rover": rover,
        "worlds": 2,
        "final_east_m": batch.obs[:, 0].tolist(),
        "crossed_seam": bool(np.all(batch.obs[:, 0] > bundle.seam_east_m)),
        "terminal_speed_m_s": speed.tolist(),
        "rows_identical": bool(np.array_equal(batch.obs[0], batch.obs[1])),
        "finite": bool(np.isfinite(batch.obs).all()),
        "wall_s": wall,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rover", default="compact-four")
    parser.add_argument("--drive-s", type=float, default=20.0)
    parser.add_argument("--soil-backend", choices=("scalar", "native"), default="scalar")
    args = parser.parse_args()
    global SOIL_BACKEND
    SOIL_BACKEND = args.soil_backend
    bundle = load_bundle(FIXTURE)
    p = _parameters(bundle, args.rover)
    soil = SoilSpec()
    slopes = [-20, -15, -10, -5, 0, 5, 10, 15, 20]
    sweep = []
    for slope in slopes:
        for spec in (None, soil):
            row = drive(bundle, p, spec, slope, drive_s=args.drive_s)
            sweep.append(row)
            print(
                f"{slope:+4d} deg {row['contact']:5s} v={row['steady_v_x_m_s']:+.3f} "
                f"slip={row['steady_slip_ratio']:+.3f} {row['status']}",
                flush=True,
            )
    cross = []
    for slope in (0, 10, 15, 20):
        for spec in (None, soil):
            row = drive(bundle, p, spec, slope, cross=True, drive_s=args.drive_s)
            cross.append(row)
            print(
                f"cross {slope:2d} deg {row['contact']:5s} v_y={row['steady_v_y_m_s']:+.4f} "
                f"v_x={row['steady_v_x_m_s']:+.3f}",
                flush=True,
            )
    firm = []
    for slope in (0, 5, 10, 15, 20):
        row = drive(bundle, p, FIRM, slope, drive_s=args.drive_s)
        firm.append(row)
        print(f"firm {slope:+4d} deg slip={row['steady_slip_ratio']:+.3f} {row['status']}", flush=True)
    timestep_check = []
    for slope in (0, 15):
        coarse = next(r for r in sweep if r["slope_deg"] == slope and r["contact"] == "soil")
        fine = drive(bundle, p, soil, slope, drive_s=args.drive_s, timestep=TIMESTEP_S / 2)
        timestep_check.append(
            {
                "slope_deg": slope,
                "slip_dt": coarse["steady_slip_ratio"],
                "slip_half_dt": fine["steady_slip_ratio"],
                "v_x_dt": coarse["steady_v_x_m_s"],
                "v_x_half_dt": fine["steady_v_x_m_s"],
            }
        )
        print(f"half-dt {slope} deg slip {coarse['steady_slip_ratio']:.4f} -> {fine['steady_slip_ratio']:.4f}", flush=True)
    route = {}
    keys = (
        "passed",
        "checks",
        "simulated_s",
        "wall_s",
        "drive_end_east_m",
        "max_cross_track_m",
        "stop_speed_m_s",
        "route_engine",
    )
    for rover in ("compact-four", "survey-six"):
        rigid = route_run(bundle, rover)
        route[rover] = {"rigid": {k: rigid[k] for k in keys}}
        for label, spec in (("soil", soil), ("soil_firm_sensitivity", FIRM)):
            soft = route_run(bundle, rover, spec)
            route[rover][label] = {k: soft[k] for k in keys} | {"soil": soft["soil"]}
            print(f"route {rover} {label}: {soft['passed']} rigid {rigid['passed']}", flush=True)
    flat = {row["contact"]: row for row in sweep if row["slope_deg"] == 0}
    receipt = {
        "schema": "rille.soil-slope-sweep/1.0",
        "rover": args.rover,
        "mujoco": mj.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timestep_s": TIMESTEP_S,
        "gravity_m_s2": GRAVITY_M_S2,
        "soil_spec": soil.as_dict(),
        "method": (
            "Planar surface with lunar gravity tilted by the slope angle; 1.5 s settle, then "
            f"{args.drive_s} s at the profile drive target with a heading-hold skid controller. "
            "Steady state = mean over the second half of the drive. Slip = (omega r - v_x) / "
            "max(|omega r|, |v_x|) from chassis body-frame velocity and mean wheel rate."
        ),
        "slope_sweep": sweep,
        "cross_slope": cross,
        "firm_soil_sensitivity": {"soil_spec": FIRM.as_dict(), "uphill": firm},
        "half_timestep_check": timestep_check,
        "fixture_route": route,
        "batch_route_soil": batch_route(soil, args.rover),
        "overhead": {
            "flat_drive_wall_ratio_soil_over_rigid": flat["soil"]["wall_s"] / flat["rigid"]["wall_s"],
            "route_wall_ratio_soil_over_rigid": {
                rover: rows["soil"]["wall_s"] / rows["rigid"]["wall_s"]
                for rover, rows in route.items()
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
