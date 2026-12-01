"""Export the authored scene, copy rover profiles, or run a MuJoCo CPU drive."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from . import companion

DATA = Path(__file__).resolve().with_name("data")
PROFILE_SOURCE = DATA / "portable-rovers-v1.json"


def _encode(doc):
    return (json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def export_companion(output: Path, profiles: Path = PROFILE_SOURCE) -> dict:
    """Package the deterministic companion's portable assets and provenance."""
    from .portable_scene import SCHEMA, load_bundle

    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        stage = Path(work) / "bundle"
        companion.generate(stage)
        (stage / "LICENSE.txt").write_bytes((DATA / "LICENSE.txt").read_bytes())
        (stage / "rover-profiles.json").write_bytes(profiles.read_bytes())
        tiles = []
        for name, start in (("west", 0), ("east", companion.STEPS)):
            tiles.append(
                {
                    "id": name,
                    "visual_mesh": f"{name}.obj",
                    "triangle_collision_mesh": f"{name}.obj",
                    "grid": {
                        "lower_left_en_m": [start * companion.SPACING, 0.0],
                        "spacing_m": companion.SPACING,
                        "post_rows": companion.STEPS + 1,
                        "post_cols": companion.STEPS + 1,
                    },
                }
            )
        assets = {}
        for path in sorted(stage.iterdir()):
            raw = path.read_bytes()
            assets[path.name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        source = Path(companion.__file__).resolve()
        manifest = {
            "schema": SCHEMA,
            "scene_id": "atlas039-authored-companion-two-tiles",
            "frame": {"id": "AUTHORED_DEMO_ENU", "axes": ["east", "north", "up"], "units": "m"},
            "source": {
                "provenance": "project_authored_synthetic",
                "generator": "rille/companion.py",
                "generator_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "seed": companion.SEED,
                "license_spdx": "MIT",
                "license_asset": "LICENSE.txt",
                "third_party_source_assets": [],
            },
            "geometry_scope": "Synthetic depression, regolith relief and 24 embedded relief clasts",
            "tiles": tiles,
            "assets": assets,
            "visual_illustration": {
                "path": "fixed-sun.ppm",
                "model": "authored orthographic height-field illustration",
                "solar_azimuth_deg_from_north": 90.0,
                "solar_center_elevation_deg": 20.0,
                "solar_ray_elevation_offsets_deg": [-0.264, 0.0, 0.264],
            },
            "rover_profiles": "rover-profiles.json",
            "route": {"start_en_m": [0.75, 0.50], "end_east_m": 3.9, "max_cross_track_m": 0.25},
        }
        (stage / "manifest.json").write_bytes(_encode(manifest))
        load_bundle(stage)
        stage.rename(output)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    profiles = commands.add_parser("profiles", help="Copy an editable rover profile")
    profiles.add_argument("--custom", action="store_true", help="Use the guest rover example")
    profiles.add_argument("--output", type=Path, required=True)
    export = commands.add_parser("export")
    export.add_argument("output", type=Path)
    export.add_argument("--profiles", type=Path, default=PROFILE_SOURCE)
    run = commands.add_parser("run")
    run.add_argument("bundle", type=Path)
    run.add_argument("--rover", required=True)
    run.add_argument("--output", type=Path, required=True)
    usd = commands.add_parser("usd")
    usd.add_argument("bundle", type=Path)
    usd.add_argument("--output", type=Path, required=True)
    usd.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "profiles":
        source = DATA / "portable-rovers-byor-example-v1.json" if args.custom else PROFILE_SOURCE
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            stream.write(source.read_bytes())
        print(f"Copied rover profile to {args.output}")
        return 0

    if args.action == "export":
        manifest = export_companion(args.output, args.profiles)
        print(f"Exported {manifest['scene_id']} to {args.output}")
        return 0

    if args.action == "usd":
        from .portable_usd import export as export_usd

        if args.receipt.exists():
            parser.error(f"Receipt already exists: {args.receipt}")
        result = export_usd(args.bundle, args.output)
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("xb") as stream:
            stream.write(_encode(result))
        print(f"OpenUSD: PASS ({args.output})")
        return 0

    from .portable_mujoco import run as run_mujoco

    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    result = run_mujoco(args.bundle, args.rover)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(_encode(result))
    print(f"{args.rover}: {'PASS' if result['passed'] else 'FAIL'} ({args.output})")
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
