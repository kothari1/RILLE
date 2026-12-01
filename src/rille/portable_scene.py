"""Read and verify engine-independent two-tile terrain bundles."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = "lodestar.portable-terrain/1.0"


@dataclass(frozen=True)
class TerrainBundle:
    """The checked seam, regular post surface, and all public configuration."""

    root: Path
    manifest_sha256: str
    manifest: dict
    east_m: np.ndarray
    north_m: np.ndarray
    up_m: np.ndarray
    seam_east_m: float
    rovers: dict

    def height(self, east_m: float, north_m: float) -> float:
        """Sample the source OBJ's surface on its northwest-to-southeast triangle split."""
        if not (
            self.east_m[0] <= east_m <= self.east_m[-1]
            and self.north_m[0] <= north_m <= self.north_m[-1]
        ):
            raise ValueError("Position is outside the checked terrain")
        i = int(np.clip(np.searchsorted(self.east_m, east_m) - 1, 0, self.east_m.size - 2))
        j = int(np.clip(np.searchsorted(self.north_m, north_m) - 1, 0, self.north_m.size - 2))
        e = (east_m - self.east_m[i]) / (self.east_m[i + 1] - self.east_m[i])
        n = (north_m - self.north_m[j]) / (self.north_m[j + 1] - self.north_m[j])
        z0, z1 = self.up_m[j : j + 2, i : i + 2]
        if e + n <= 1:
            return float(z0[0] * (1 - e - n) + z0[1] * e + z1[0] * n)
        return float(z1[1] * (e + n - 1) + z0[1] * (1 - n) + z1[0] * (1 - e))


def _safe_member(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("Bundle assets must be flat relative member names")
    candidate = root / name
    if candidate.is_symlink() or candidate.resolve().parent != root:
        raise ValueError("Bundle assets must stay beneath their bundle directory")
    return candidate


def _mesh(payload: bytes, record: dict):
    lines = payload.decode("ascii").splitlines()
    if any(line[:2] not in ("v ", "f ") or len(line.split()) != 4 for line in lines):
        raise ValueError("A terrain OBJ needs explicit three-component posts and triangle faces")
    vertices = np.array([line.split()[1:] for line in lines if line.startswith("v ")], dtype=float)
    faces = np.array([line.split()[1:] for line in lines if line.startswith("f ")], dtype=int)
    rows, cols = record["post_rows"], record["post_cols"]
    if type(rows) is not int or type(cols) is not int or min(rows, cols) < 2:
        raise ValueError("A terrain tile needs a regular grid with at least two posts per axis")
    if vertices.shape != (rows * cols, 3) or not np.isfinite(vertices).all():
        raise ValueError("Terrain OBJ post array disagrees with the bundle grid")
    spacing = float(record["spacing_m"])
    east_start, north_start = record["lower_left_en_m"]
    if not np.isfinite((spacing, east_start, north_start)).all() or spacing <= 0:
        raise ValueError("Terrain grid origin and positive spacing must be finite")
    east = east_start + spacing * np.arange(cols)
    north = north_start + spacing * np.arange(rows)
    xyz = vertices.reshape((rows, cols, 3))
    if not (
        np.allclose(xyz[..., 0], east[None, :], rtol=0, atol=1e-9)
        and np.allclose(xyz[..., 1], north[:, None], rtol=0, atol=1e-9)
    ):
        raise ValueError("Terrain OBJ posts do not match the declared ENU grid")
    a = (1 + np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
    expected = np.stack((a, a + 1, a + cols, a + 1, a + cols + 1, a + cols), axis=1)
    if not np.array_equal(faces, expected.reshape((-1, 3))):
        raise ValueError("Terrain OBJ topology disagrees with the declared triangle surface")
    return east, north, xyz[..., 2]


def load_bundle(root: Path) -> TerrainBundle:
    """Verify file bytes, coordinate units, triangle geometry, and the common seam."""
    root = Path(root).resolve()
    manifest_raw = _safe_member(root, "manifest.json").read_bytes()
    manifest = json.loads(manifest_raw)
    if manifest.get("schema") != SCHEMA or manifest.get("frame") != {
        "id": "AUTHORED_DEMO_ENU",
        "axes": ["east", "north", "up"],
        "units": "m",
    }:
        raise ValueError("Unsupported portable terrain version or metric ENU frame")
    files = {}
    for name, identity in manifest["assets"].items():
        raw = _safe_member(root, name).read_bytes()
        if len(raw) != identity["bytes"] or hashlib.sha256(raw).hexdigest() != identity["sha256"]:
            raise ValueError(f"Bundle asset identity does not match: {name}")
        files[name] = raw
    source = manifest["source"]
    if (
        source["provenance"] != "project_authored_synthetic"
        or source["license_spdx"] != "MIT"
        or not files[source["license_asset"]].startswith(b"MIT License")
    ):
        raise ValueError("The demo requires authored data and its included MIT notice")
    meshes = []
    tiles = manifest["tiles"]
    if len(tiles) != 2 or len({tile["id"] for tile in tiles}) != 2:
        raise ValueError("Portable terrain requires two uniquely named tiles")
    for tile in tiles:
        visual, collision = tile["visual_mesh"], tile["triangle_collision_mesh"]
        if visual != collision:
            raise ValueError("Shared visual and collision roles must identify the same OBJ")
        meshes.append(_mesh(files[visual], tile["grid"]))
    (west_e, west_n, west_z), (east_e, east_n, east_z) = meshes
    if not (
        np.isclose(west_e[-1], east_e[0], atol=1e-9, rtol=0)
        and np.array_equal(west_n, east_n)
        and np.array_equal(west_z[:, -1], east_z[:, 0])
    ):
        raise ValueError("The two terrain tiles disagree at the shared seam")
    east = np.concatenate((west_e, east_e[1:]))
    if not np.allclose(np.diff(east), np.diff(west_n)[0], atol=1e-9, rtol=0):
        raise ValueError("Both terrain tiles must preserve their shared uniform spacing")
    up = np.concatenate((west_z, east_z[:, 1:]), axis=1)
    for array in (east, west_n, up):
        array.setflags(write=False)
    return TerrainBundle(
        root,
        hashlib.sha256(manifest_raw).hexdigest(),
        manifest,
        east,
        west_n,
        up,
        float(west_e[-1]),
        json.loads(files[manifest["rover_profiles"]]),
    )
