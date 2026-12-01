"""Render the authored rover drives as a public poster and H.264 replay."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from PIL import Image


def load_drive(path: Path) -> np.ndarray:
    result = json.loads(path.read_bytes())
    if not result["passed"] or result["chassis_contact_steps"]:
        raise ValueError(f"The authored drive failed its qualification gates: {path.name}")
    samples = np.asarray(result["trajectory_t_enu"])
    if (
        samples.ndim != 2
        or samples.shape[1] != 4
        or len(samples) < 2
        or not np.isfinite(samples).all()
        or np.any(np.diff(samples[:, 0]) <= 0)
    ):
        raise ValueError(f"Invalid simulation samples: {path.name}")
    return samples


def render_gallery(drive_directory: Path, output_directory: Path) -> None:
    profiles = [
        ("compact", "Compact four-wheel", "#31d0b5"),
        ("six", "Survey six-wheel", "#ffbb71"),
        ("guest", "Guest rover", "#8cb4ff"),
    ]
    plt.style.use("dark_background")
    figure, (route, progress) = plt.subplots(1, 2, figsize=(9.6, 4.65), layout="constrained")
    figure.patch.set_facecolor("#111923")
    figure.suptitle("RILLE portable rover replay", fontsize=19, fontweight="bold", x=0.03, ha="left")
    for axis in (route, progress):
        axis.set_facecolor("#1a2837")
        axis.grid(alpha=0.18)
        for spine in axis.spines.values():
            spine.set_color("#405466")

    route.set(
        title="Authored terrain and shared tile edge",
        xlabel="East (m)",
        ylabel="North (m)",
        xlim=(0.38, 4.26),
        ylim=(0.26, 0.77),
    )
    with Image.open(drive_directory / "scene" / "fixed-sun.ppm") as preview:
        ground = np.asarray(preview.convert("L"))
    route.imshow(
        ground,
        extent=(-0.025, 4.825, -0.025, 2.425),
        origin="upper",
        cmap="gray",
        vmin=0,
        vmax=255,
        alpha=0.38,
        aspect="auto",
    )
    route.axvline(2.4, color="#e0e7ee", linestyle="--", linewidth=1)
    route.text(2.46, 0.725, "Tile edge", color="#e0e7ee", fontsize=9)
    progress.set(
        title="Forward travel on the simulation clock",
        xlabel="Simulated time (s)",
        ylabel="Forward progress (m)",
        ylim=(-0.05, 3.35),
    )

    tracks = []
    for filename, label, color in profiles:
        times, east, north, _up = load_drive(drive_directory / f"{filename}.json").T
        forward = east - east[0]
        route.plot(east, north, color=color, linewidth=2, label=label)
        progress.plot(times, forward, color=color, linewidth=2)
        dot = route.scatter([east[0]], [north[0]], color=color, s=34, zorder=5, edgecolor="white")
        point = progress.scatter(
            [times[0]], [forward[0]], color=color, s=34, zorder=5, edgecolor="white"
        )
        tracks.append((times, east, north, forward, dot, point))
    route.legend(loc="upper left", framealpha=0.9, facecolor="#1a2837", fontsize=8)
    clock = progress.text(0.04, 0.05, "", transform=progress.transAxes, color="#e0e7ee", fontsize=9)

    def draw(time: float) -> None:
        for times, east, north, forward, dot, point in tracks:
            dot.set_offsets([[np.interp(time, times, east), np.interp(time, times, north)]])
            point.set_offsets([[np.clip(time, times[0], times[-1]), np.interp(time, times, forward)]])
        clock.set_text(f"Recorded simulation clock {time:05.2f} s")

    first = min(times[0] for times, *_ in tracks)
    last = max(times[-1] for times, *_ in tracks)
    output_directory.mkdir(parents=True, exist_ok=True)
    draw(last)
    figure.savefig(output_directory / "authored-rover-replay.png", dpi=130)
    animation = FuncAnimation(figure, draw, frames=np.linspace(first, last, 108), interval=100)
    with matplotlib.rc_context({"animation.ffmpeg_path": imageio_ffmpeg.get_ffmpeg_exe()}):
        writer = FFMpegWriter(
            fps=10,
            codec="h264",
            extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        animation.save(output_directory / "authored-rover-replay.mp4", writer=writer, dpi=88)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drive_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    matplotlib.use("Agg")
    render_gallery(args.drive_directory, args.output_directory)


if __name__ == "__main__":
    main()
