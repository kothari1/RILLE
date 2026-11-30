"""Reproduce the published reference plot and conditional policy projections."""

import argparse
import csv
import math
from pathlib import Path

DATA = Path(__file__).with_name("portable-state.csv")
COLORS = {"CPU": "#af4a1e", "CUDA": "#124a86"}


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            {
                "backend": row["backend"],
                "worlds": int(row["worlds"]),
                "rate": int(row["host_transitions_per_s"] or 0),
                "latency": float(row["host_p95_ms"] or 0),
                "status": row["status"],
                "notes": row["notes"],
            }
            for row in csv.DictReader(stream)
        ]


def projections(rows, samples, share):
    matched = {
        row["backend"]: row["rate"]
        for row in rows
        if row["worlds"] == 4096 and row["status"] == "pass"
    }
    peak = max(row["rate"] for row in rows if row["backend"] == "CUDA")
    speedup = matched["CUDA"] / matched["CPU"]
    return (
        samples / matched["CPU"],
        samples / matched["CUDA"],
        samples / peak,
        speedup,
        1 / ((1 - share) + share / speedup),
    )


def render(rows):
    def line(x1, y1, x2, y2, color="#dbe2eb", width=1, dash=None):
        style = f' stroke-dasharray="{dash}"' if dash else ""
        return (
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" '
            f'y2="{y2:.2f}" stroke="{color}" stroke-width="{width}"{style}/>'
        )

    def label(x, y, value, size=13, color="#25364b", anchor="start"):
        return (
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" '
            f'font-size="{size}" text-anchor="{anchor}">{value}</text>'
        )

    figure = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1050 400" role="img">',
        "<title>Portable rover throughput and P95 latency</title>",
        "<desc>Matched CPU and CUDA state-only benchmark. A CPU wins at 256 worlds. "
        "CUDA peaks at 117,627 host transitions per second at 12,288 worlds. "
        "4,096 meets the 50 ms CUDA deadline and 18,432 hits the host commit guard.</desc>",
        '<rect width="1050" height="400" fill="#fff"/>',
        '<g font-family="system-ui, sans-serif">',
        label(27, 37, "Portable rover simulation on one workstation", 23),
        label(27, 62, "State-only host delivery · independent two-tile worlds · RTX 5090 Laptop GPU", 14),
    ]
    for i, backend in enumerate(COLORS):
        x_legend = 805 + i * 100
        figure.extend(
            [line(x_legend, 37, x_legend + 21, 37, COLORS[backend], 3),
             label(x_legend + 28, 41, backend)]
        )
    ticks = [256, 1024, 4096, 12288, 17920]
    for left, key, top, unit, y_ticks in [
        (72, "rate", 130000, "Host transitions/s", [0, 25000, 50000, 75000, 100000, 125000]),
        (596, "latency", 210, "Host batch P95 (ms)", [0, 50, 100, 150, 200]),
    ]:
        width = 408

        def x(worlds):
            return left + width * math.log(worlds / 256) / math.log(19000 / 256)

        def y(value):
            return 320 - 216 * value / top

        figure.append(label(left, 90, unit, 15))
        for tick in y_ticks:
            figure.extend([line(left, y(tick), left + width, y(tick)),
                           label(left - 10, y(tick) + 4, f"{tick:,}", 11, anchor="end")])
        for tick in ticks:
            figure.append(line(x(tick), 320, x(tick), 326, "#526279"))
            figure.append(label(x(tick), 344, f"{tick:,}", 11, anchor="middle"))
        figure.append(label(left + width / 2, 376, "Simultaneous worlds (log scale)", 13, anchor="middle"))
        figure.append(line(x(18432), 106, x(18432), 320, "#646e79", dash="3 4"))
        if key == "latency":
            figure.append(line(left, y(50), left + width, y(50), "#648565", dash="6 4"))
            figure.append(label(left + 5, y(50) - 6, "50 ms deadline", 12, "#32633a"))
        else:
            figure.append(label(left + width - 5, 315, "Host commit guard", 11, anchor="end"))
        for backend, color in COLORS.items():
            selected = sorted(
                (row for row in rows if row["backend"] == backend and row["status"] == "pass"),
                key=lambda row: row["worlds"],
            )
            points = [(x(row["worlds"]), y(row[key])) for row in selected]
            coordinates = " ".join(f"{px:.2f},{py:.2f}" for px, py in points)
            figure.append(f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="2.5"/>')
            for px, py in points:
                figure.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.6" fill="{color}"/>')
        if key == "rate":
            figure.append(label(x(12288) - 8, y(117627) - 10, "117,627 peak", 13, COLORS["CUDA"], "end"))
        else:
            figure.append(label(x(4096) - 6, y(49.14) + 21, "49.14 ms at 4,096", 12, COLORS["CUDA"], "end"))
    return "\n".join([*figure, "</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100_000_000)
    parser.add_argument("--collection-share", type=float, default=0.75)
    parser.add_argument("--figure", type=Path, help="write the SVG reference plot")
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")
    if not 0 <= args.collection_share <= 1:
        parser.error("--collection-share must be from 0 through 1")

    rows = read_rows(DATA)
    cpu, cuda, peak, scale, end_to_end = projections(rows, args.samples, args.collection_share)
    print(f"Fixed budget: {args.samples:,} transitions")
    print(f"Collection only: CPU {cpu:.2f} s | CUDA {cuda:.2f} s | CUDA peak {peak:.2f} s")
    print(f"Matched collection speedup: {scale:.2f}x")
    print(f"Projected sequential wall-time speedup at {args.collection_share:.0%} collection: {end_to_end:.2f}x")
    if args.figure:
        args.figure.parent.mkdir(parents=True, exist_ok=True)
        args.figure.write_text(render(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
