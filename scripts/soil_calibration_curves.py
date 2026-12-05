"""Slip-slope and cross-slope curves for rigid contact, the default soil and the firm preset.

Uses the planar harness of ``soil_slope_sweep.py`` (lunar gravity tilted on a plane),
attributes flat-ground slip to individual parameters, and drives the sealed fixture
route with the firm preset through ``run()`` (route controller unchanged) and the
20 Hz ``Batch`` path.

    python scripts/soil_calibration_curves.py --output benchmarks/soil/lunar-firm-curves.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import mujoco as mj  # noqa: E402
import soil_slope_sweep as sweep  # noqa: E402

from rille.soil import LUNAR_REGOLITH_FIRM_SOURCES, SoilSpec  # noqa: E402

SLOPES = [-15, -10, -5, 0, 5, 10, 15, 20]
CROSS = [5, 10, 15]
ROUTE_KEYS = (
    "passed",
    "checks",
    "drive_end_east_m",
    "max_cross_track_m",
    "stop_speed_m_s",
    "simulated_s",
    "route_engine",
)


def soils():
    default, firm = SoilSpec(), SoilSpec.lunar_regolith_firm()
    return {"rigid": None, "default": default, "lunar_regolith_firm": firm}


def attribution():
    """Flat-ground slip of the default with one group of parameters moved to the firm preset."""
    firm = SoilSpec.lunar_regolith_firm()
    return {
        "default": SoilSpec(),
        "default+c_phi_table9.12": SoilSpec(cohesion_pa=520.0, friction_angle_deg=42.0, name="a"),
        "default+K_1.02cm": SoilSpec(shear_modulus_m=0.0102, name="b"),
        "default+k_c_2.8kN": SoilSpec(k_c_n_per_m_n1=2800.0, name="c"),
        "lunar_regolith_firm": firm,
        "lrv_type_c1_costes1972": SoilSpec(
            cohesion_pa=350.0,
            friction_angle_deg=39.0,
            shear_modulus_m=0.0102,
            k_c_n_per_m_n1=2800.0,
            name="lrv-type-c1",
        ),
        "firm_with_K_1.78cm": SoilSpec.lunar_regolith_firm(shear_modulus_m=0.0178, name="firm-K1.78"),
    }


def trim(row):
    keep = (
        "slope_deg",
        "steady_v_x_m_s",
        "steady_v_y_m_s",
        "steady_slip_ratio",
        "lateral_to_forward_ratio",
        "status",
        "drawbar_pull_over_weight",
        "resistance_over_weight",
        "mean_sinkage_m",
        "mean_slip_angle_deg",
    )
    return {k: row[k] for k in keep if k in row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drive-s", type=float, default=20.0)
    parser.add_argument("--soil-backend", choices=("scalar", "native"), default="scalar")
    args = parser.parse_args()
    sweep.SOIL_BACKEND = args.soil_backend
    bundle = sweep.load_bundle(sweep.FIXTURE)
    receipt = {
        "schema": "rille.soil-calibration-curves/1.0",
        "mujoco": mj.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timestep_s": sweep.TIMESTEP_S,
        "gravity_m_s2": sweep.GRAVITY_M_S2,
        "method": (
            "Planar surface with lunar gravity tilted by the slope angle (exact for a plane); "
            f"1.5 s settle, {args.drive_s} s at the profile drive target with heading hold; "
            "steady state = mean over the second half of the drive. Cross-slope falls to the "
            "rover's right (v_y < 0 is downhill)."
        ),
        "specs": {k: (v.as_dict() if v else None) for k, v in soils().items()},
        "firm_sources": LUNAR_REGOLITH_FIRM_SOURCES,
        "curves": {},
    }
    for rover in ("compact-four", "survey-six"):
        p = sweep._parameters(bundle, rover)
        per = {"wheel_radius_m": p["wheel_radius_m"], "wheel_width_m": p["wheel_width_m"]}
        for label, spec in soils().items():
            up = [trim(sweep.drive(bundle, p, spec, s, drive_s=args.drive_s)) for s in SLOPES]
            cross = [
                trim(sweep.drive(bundle, p, spec, s, cross=True, drive_s=args.drive_s))
                for s in CROSS
            ]
            per[label] = {"slope": up, "cross_slope": cross}
            print(
                rover,
                label,
                " ".join(f"{r['slope_deg']:+d}:{r['steady_slip_ratio']:+.3f}" for r in up),
                "| v_y",
                " ".join(f"{r['slope_deg']}:{r['steady_v_y_m_s']:+.4f}" for r in cross),
                flush=True,
            )
        receipt["curves"][rover] = per
    p = sweep._parameters(bundle, "compact-four")
    receipt["flat_slip_attribution_compact_four"] = {}
    for label, spec in attribution().items():
        row = trim(sweep.drive(bundle, p, spec, 0, drive_s=args.drive_s))
        row["spec"] = spec.as_dict()
        receipt["flat_slip_attribution_compact_four"][label] = row
        print("flat", label, f"{row['steady_slip_ratio']:.4f}", flush=True)
    route = {}
    firm = SoilSpec.lunar_regolith_firm()
    for rover in ("compact-four", "survey-six"):
        route[rover] = {}
        for label, spec in (("rigid", None), ("default", SoilSpec()), ("lunar_regolith_firm", firm)):
            out = sweep.route_run(bundle, rover, spec)
            row = {k: out[k] for k in ROUTE_KEYS}
            if spec is not None:
                row["drive_mean_slip"] = out["soil"]["drive_mean_slip"]
                # Where it left the corridor: last logged pose (40-step samples).
                row["last_logged_t_enu"] = out["trajectory_t_enu"][-1]
            route[rover][label] = row
            print("route", rover, label, row["passed"], row["drive_end_east_m"], flush=True)
        route[rover]["batch_20hz_lunar_regolith_firm"] = sweep.batch_route(firm, rover)
    receipt["fixture_route"] = route
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
