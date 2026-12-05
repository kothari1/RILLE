"""Soil slip on synthetic heightfields: per-wheel load vs load sharing.

    python scripts/soil_hfield_check.py --output benchmarks/soil/hfield-load-sharing.json

Drives compact-four (MuJoCo CPU, firm lunar preset) straight at 0.1 m/s over
0.10 m-post heightfields: a plane, +/-2 deg tilts, warped sinusoids and a smooth
random field with 1-3 deg local slopes, in both directions. Reports slip
(1 - chassis displacement / wheel odometry), the p95 local slope along the
path, per-wheel load statistics, and rigid contact for reference, for
``load_sharing="none"`` and ``"mean"``. The acceptance rule compares slip with
the planar slip-slope curve (``benchmarks/soil/lunar-firm-curves.json``) at the
p95 local slope.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import mujoco as mj
import numpy as np

from rille.portable_mujoco import _parameters
from rille.portable_scene import load_bundle
from rille.scaling.rss_cpu_scaling import load_model
from rille.soil import SoilModel, SoilSpec

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "benchmarks" / "fixture"
POST_M = 0.10
SPEED = 0.1


def terrain_grid(kind, nr, nc, sx, sy, seed=0):
    x = np.linspace(-sx, sx, nc)[None, :]
    y = np.linspace(-sy, sy, nr)[:, None]  # hfield local y is the long (drive) axis
    if kind == "plane":
        z = np.zeros((nr, nc))
    elif kind.startswith("tilt"):
        z = np.tan(np.radians(2.0)) * (y + sy) * np.ones_like(x)
    elif kind == "sine-long":  # varies only along the drive axis: no chassis warp
        z = 0.05 * np.sin(2 * np.pi * y / 5.0) * np.ones_like(x)
    elif kind == "warped-5m":
        z = 0.05 * np.sin(2 * np.pi * y / 5.0) + 0.02 * np.sin(2 * np.pi * x / 4.0)
    elif kind == "warped-2m":
        z = 0.02 * np.sin(2 * np.pi * y / 2.0) + 0.008 * np.sin(2 * np.pi * x / 1.6)
    elif kind == "random":
        rng = np.random.default_rng(seed)
        noise = rng.standard_normal((nr, nc))
        ky = np.fft.fftfreq(nr, POST_M)[:, None]
        kx = np.fft.fftfreq(nc, POST_M)[None, :]
        smooth = np.real(np.fft.ifft2(np.fft.fft2(noise) * np.exp(-((kx**2 + ky**2) * 1.2**2))))
        gy, gx = np.gradient(smooth, POST_M)
        z = smooth * np.tan(np.radians(1.5)) / np.sqrt(np.mean(gx**2 + gy**2))  # RMS slope 1.5 deg
    else:
        raise ValueError(kind)
    return z - z.min()


def drive(kind, direction, soil, load_sharing, profile, seconds=40.0):
    spec = SoilSpec.lunar_regolith_firm() if soil else None
    model, *_ = load_model(SCENE, "compact-four", soil=spec)
    hid = model.hfield("shared_surface").id
    nr, nc = int(model.hfield_nrow[hid]), int(model.hfield_ncol[hid])
    sx, sy = POST_M * (nc - 1) / 2, POST_M * (nr - 1) / 2
    z = terrain_grid(kind, nr, nc, sx, sy)
    if kind == "tilt-down":
        direction = -direction
    relief = max(float(z.max()), 1e-3)
    model.hfield_size[hid, :3] = (sx, sy, relief)
    model.hfield_data[: nr * nc] = (z / relief).ravel()
    # The compiled broadphase bounds still describe the fixture's smaller field.
    base = float(model.hfield_size[hid, 3])
    tg = model.geom("terrain").id
    model.geom_aabb[tg] = (0.0, 0.0, (relief - base) / 2, sx, sy, (relief + base) / 2)
    model.geom_rbound[tg] = float(np.sqrt(sx**2 + sy**2 + ((relief + base) / 2) ** 2))
    data = mj.MjData(model)
    radius = profile["wheel_radius_m"]
    soil_model = (
        SoilModel(model, spec, radius=radius, width=profile["wheel_width_m"], load_sharing=load_sharing)
        if soil
        else None
    )
    mj.mj_forward(model, data)
    tg = model.geom("terrain").id
    origin = data.geom_xpos[tg].copy()
    frame = data.geom_xmat[tg].reshape(3, 3).copy()
    heading = frame @ np.array([0.0, direction, 0.0])
    start = origin - heading * 0.35 * 2 * sy
    data.qpos[:2] = start[:2]
    data.qpos[2] = origin[2] + relief + radius + 0.15
    yaw = np.arctan2(heading[1], heading[0])
    data.qpos[3:7] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))

    def step():
        if soil_model is not None:
            soil_model.apply(model, data)
        mj.mj_step(model, data)

    for _ in range(800):
        step()
    dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
    data.ctrl[:] = SPEED / radius
    gy, gx = np.gradient(z, POST_M)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    start_pos = data.qpos[:3].copy()
    odometry, slopes, loads = 0.0, [], []
    for k in range(int(seconds / model.opt.timestep)):
        step()
        odometry += float(np.mean(data.qvel[dofs])) * radius * model.opt.timestep
        if k % 20 == 0:
            local = frame.T @ (data.qpos[:3] - origin)
            col = int(round((local[0] + sx) / (2 * sx) * (nc - 1)))
            row = int(round((local[1] + sy) / (2 * sy) * (nr - 1)))
            slopes.append(float(slope_deg[np.clip(row, 0, nr - 1), np.clip(col, 0, nc - 1)]))
            if soil_model is not None and soil_model.last is not None:
                loads.append(soil_model.last["normal_n"].copy())
        if np.linalg.norm(data.qpos[:3] - start_pos) > 0.6 * 2 * sy:
            break
    distance = float(np.linalg.norm(data.qpos[:3] - start_pos))
    row = {
        "terrain": kind,
        "direction": int(direction),
        "contact": "soil" if soil else "rigid",
        "load_sharing": load_sharing if soil else None,
        "slip": 1 - distance / odometry,
        "distance_m": distance,
        "p95_local_slope_deg": float(np.percentile(slopes, 95)),
        "mean_local_slope_deg": float(np.mean(slopes)),
    }
    if loads:
        load = np.array(loads)
        mean = max(float(load.mean()), 1e-9)
        row["per_wheel_load_cv"] = float(load.std(axis=0).mean() / mean)
        row["min_wheel_load_fraction_median"] = float(np.median(load.min(axis=1) / load.mean(axis=1)))
    return row


def planar_curve():
    data = json.loads((ROOT / "benchmarks" / "soil" / "lunar-firm-curves.json").read_text())
    rows = data["curves"]["compact-four"]["lunar_regolith_firm"]["slope"]
    return np.array([r["slope_deg"] for r in rows]), np.array([r["steady_slip_ratio"] for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, default=ROOT / "benchmarks" / "soil" / "hfield-load-sharing.json")
    args = ap.parse_args()
    profile = _parameters(load_bundle(SCENE), "compact-four")
    slope_x, slope_slip = planar_curve()
    terrains = ["plane", "tilt-up", "tilt-down", "sine-long", "warped-5m", "warped-2m", "random"]
    rows = []
    for kind in terrains:
        directions = (1,) if kind.startswith(("plane", "tilt")) else (1, -1)
        for direction in directions:
            for soil, sharing in ((False, None), (True, "none"), (True, "mean")):
                row = drive(kind, direction, soil, sharing, profile)
                if soil and not kind.startswith(("plane", "tilt")):
                    reference = float(np.interp(row["p95_local_slope_deg"], slope_x, slope_slip))
                    row["planar_slip_at_p95_slope"] = reference
                    row["passes_plus_2_points"] = bool(row["slip"] <= reference + 0.02)
                rows.append(row)
                print(
                    f"{kind:10s} dir {direction:+d} {row['contact']:5s} {str(row['load_sharing']):5s} "
                    f"slip {100 * row['slip']:6.2f}%  p95 slope {row['p95_local_slope_deg']:.1f} deg"
                    + (f"  planar@p95 {100 * row['planar_slip_at_p95_slope']:.1f}%" if "planar_slip_at_p95_slope" in row else "")
                    + (f"  load CV {row['per_wheel_load_cv']:.2f}" if "per_wheel_load_cv" in row else ""),
                    flush=True,
                )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        {"schema": "rille.soil-hfield-check/1.0", "mujoco": mj.__version__, "platform": platform.platform(),
         "rover": "compact-four", "soil": "lunar_regolith_firm", "speed_m_s": SPEED, "post_m": POST_M,
         "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
