"""Public Python entry points for the authored RILLE workflows."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from importlib.resources import files
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

PathInput = str | PathLike[str]


def generate_example(
    output: PathInput, *, scale: int = 1, cases: Iterable[str] = (), repeat: int = 1
) -> dict[str, Any]:
    """Generate the authored camera and Sun fixture and return its artifact manifest."""
    from .companion import generate_example as build_fixture

    return build_fixture(Path(output), scale=scale, repeat=repeat, requested=tuple(cases))


def replay_example(manifest: PathInput, output: PathInput, *, repeat: int = 1) -> dict[str, Any]:
    """Verify a sealed fixture, regenerate it, and return the exact replay receipt."""
    from .companion import replay_example as verify_fixture

    output = Path(output)
    verify_fixture(Path(manifest), output, repeat=repeat)
    return json.loads((output / "replay.json").read_bytes())


def rover_profiles(*, custom: bool = False) -> dict[str, Any]:
    """Return a fresh editable copy of the stock or guest rover profile templates."""
    name = "portable-rovers-byor-example-v1.json" if custom else "portable-rovers-v1.json"
    return json.loads(files("rille").joinpath("data", name).read_bytes())


def export_scene(
    output: PathInput, *, profiles: Mapping[str, Any] | PathInput | None = None
) -> dict[str, Any]:
    """Export the authored terrain, optional rover profiles, and its checked manifest."""
    from .scene_cli import export_companion

    output = Path(output)
    if profiles is None:
        return export_companion(output)
    if isinstance(profiles, Mapping):
        content = json.dumps(dict(profiles), indent=2, sort_keys=True, allow_nan=False) + "\n"
        with TemporaryDirectory() as directory:
            config = Path(directory) / "rovers.json"
            config.write_bytes(content.encode("utf-8"))
            return export_companion(output, config)
    return export_companion(output, Path(profiles))


def drive_rover(
    bundle: PathInput, rover_id: str, *, sensors: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Run the authored settle–drive–brake route with the pinned MuJoCo CPU backend.

    Pass ``sensors`` to stream a windowed IMU and a star tracker during the drive. It is a dict with
    ``imu`` (``rille.sensors.imu.ImuSpec``), ``star_tracker`` (``StarTrackerSpec``), ``site``
    (``{"lat_deg", "lon_deg"}``), ``epoch_utc``, ``sun`` (``{"azimuth_deg", "elevation_deg"}``),
    ``output`` (``.npz`` path) and optionally ``imu_mount``. The receipt then gains ``sensor_streams``.
    """
    from .portable_mujoco import run

    return run(Path(bundle), rover_id, None if sensors is None else dict(sensors))
