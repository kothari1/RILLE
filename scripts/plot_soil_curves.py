"""Plot the soil calibration receipt (needs matplotlib, which RILLE does not depend on).

    python scripts/plot_soil_curves.py benchmarks/soil/lunar-firm-curves.json \
        docs/media/soil-slip-curves.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STYLE = {
    "rigid": ("rigid contact", "#6b6b6b", "s"),
    "default": ("default soil (Sourcebook Tab. 9.14)", "#c0612b", "o"),
    "lunar_regolith_firm": ("lunar_regolith_firm()", "#2b6cb0", "^"),
}


def main(source, target):
    receipt = json.loads(Path(source).read_text(encoding="utf-8"))
    rovers = list(receipt["curves"])
    fig, axes = plt.subplots(len(rovers), 2, figsize=(10, 3.6 * len(rovers)), squeeze=False)
    for row, rover in enumerate(rovers):
        curves = receipt["curves"][rover]
        slip_ax, cross_ax = axes[row]
        for key, (label, color, marker) in STYLE.items():
            up = curves[key]["slope"]
            slip_ax.plot(
                [r["slope_deg"] for r in up],
                [100 * r["steady_slip_ratio"] for r in up],
                color=color,
                marker=marker,
                label=label,
            )
            cross = curves[key]["cross_slope"]
            cross_ax.plot(
                [r["slope_deg"] for r in cross],
                [-r["steady_v_y_m_s"] for r in cross],
                color=color,
                marker=marker,
                label=label,
            )
        slip_ax.axhline(0, color="#bbbbbb", linewidth=0.8)
        slip_ax.axvspan(-11, 11, color="#2b6cb0", alpha=0.06, linewidth=0)
        slip_ax.set(
            xlabel="slope along track (deg, + = uphill)",
            ylabel="steady slip (%)",
            title=f"{rover}: slip vs slope",
        )
        cross_ax.set(
            xlabel="cross-slope (deg)",
            ylabel="downhill lateral speed -v_y (m/s)",
            title=f"{rover}: cross-slope drift",
        )
        for ax in (slip_ax, cross_ax):
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        slip_ax.legend(frameon=False, fontsize=8)
    fig.text(
        0.01,
        0.005,
        f"MuJoCo {receipt['mujoco']} CPU, planar tilted-gravity harness; shaded band = Paper 3 "
        "certified routes (<= ~11 deg). Literature parameters, not field-calibrated.",
        fontsize=7,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=130)
    print(f"wrote {target}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
