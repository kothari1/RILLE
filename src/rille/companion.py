"""Generate a data-free two-tile terrain and fixed-Sun illustration."""

import argparse
import hashlib
import json
import math
import random
import statistics
import struct
from pathlib import Path, PurePosixPath
from time import perf_counter

STEPS = 48
SPACING = 0.05
SEED = 2404


def rock_population():
    rng = random.Random(SEED)
    return [(rng.uniform(5, 91), rng.uniform(5, 43), rng.uniform(0.8, 3)) for _ in range(24)]


def height(east, north, rocks):
    radius = math.hypot((east - 46) / 1.35, north - 23)
    ground = (
        0.023 * math.sin(east / 8) * math.cos(north / 5)
        - 0.21 * math.exp(-((radius / 11) ** 2))
        + 0.069 * math.exp(-(((radius - 15) / 2.7) ** 2))
    )
    relief = max(
        (max(0, width - math.hypot(east - x, (north - y) * 1.4)) * 0.05 for x, y, width in rocks),
        default=0,
    )
    return round(ground + relief, 8)


def tile(start, rocks):
    points = [
        [round(e * SPACING, 4), round(n * SPACING, 4), height(e, n, rocks)]
        for n in range(STEPS + 1)
        for e in range(start, start + STEPS + 1)
    ]
    faces = []
    for n in range(STEPS):
        for e in range(STEPS):
            a = n * (STEPS + 1) + e + 1
            faces.extend(((a, a + 1, a + STEPS + 1), (a + 1, a + STEPS + 2, a + STEPS + 1)))
    return points, faces


def preview(target, rocks, *, heights=None):
    """Write an orthographic height-field shadow illustration with nearest-post tracing."""
    width, rows = 2 * STEPS + 1, STEPS + 1
    if heights is None:
        heights = [[height(x, y, rocks) for x in range(width)] for y in range(rows)]
    directions = [math.radians(20 + angle) for angle in (-0.264, 0, 0.264)]
    image = bytearray()
    for y in range(rows - 1, -1, -1):
        for x in range(width):
            z = heights[y][x]
            visible = sum(
                not any(
                    heights[y][k] > z + (k - x) * SPACING * math.tan(elevation)
                    for k in range(x + 1, width)
                )
                for elevation in directions
            )
            slope = 0 if x == width - 1 else (heights[y][x + 1] - z) / SPACING
            gray = min(255, round(24 + visible * 58 * max(0, min(1, 0.6 - slope))))
            image.extend((gray, gray, gray))
    target.write_bytes(f"P6\n{width} {rows}\n255\n".encode() + image)


def generate(output, *, meshes=None, rocks=None, heights=None):
    output.mkdir(parents=True, exist_ok=False)
    if rocks is None:
        rocks = rock_population()
    if meshes is None:
        meshes = tuple(tile(start, rocks) for start in (0, STEPS))
    left, right = meshes
    assert left[0][STEPS :: STEPS + 1] == right[0][:: STEPS + 1]
    digests = {}
    for name, (points, faces) in zip(("west", "east"), (left, right), strict=True):
        mesh = "".join(f"v {x} {y} {z}\n" for x, y, z in points)
        mesh += "".join(f"f {a} {b} {c}\n" for a, b, c in faces)
        data = mesh.encode("ascii")
        (output / f"{name}.obj").write_bytes(data)
        digests[name] = hashlib.sha256(data).hexdigest()
    preview(output / "fixed-sun.ppm", rocks, heights=heights)
    receipt = {
        "scope": "Authored synthetic two-tile scene. OBJ meshes are shared render and contact inputs.",
        "seed": SEED,
        "sample_spacing_m": SPACING,
        "shared_edge_posts": STEPS + 1,
        "max_shared_edge_error_m": 0,
        "triangles_per_tile": len(left[1]),
        "rock_forms": len(rocks),
        "mesh_sha256": digests,
        "illustration_sha256": hashlib.sha256((output / "fixed-sun.ppm").read_bytes()).hexdigest(),
    }
    (output / "receipt.json").write_bytes((json.dumps(receipt, indent=2) + "\n").encode())


SCENE_SCHEMA = "lodestar.atlas039.synthetic-two-tile-scene/1"
CASES_SCHEMA = "lodestar.atlas039.synthetic-camera-sun-cases/1"
FIXTURE_SCHEMA = "lodestar.atlas039.synthetic-cpu-replay/1"
RAY_MAX_M = 16.0
SHADOW_OFFSET_M = 1e-5
ALBEDO = 0.28


def fixture_cases(scale=1):
    if type(scale) is not int or not 1 <= scale <= 4:
        raise ValueError("Scale must be an integer from 1 through 4")
    presets = (
        ("across-seam", (-0.42, 0.52, 0.74), (2.5, 1.30, 0), 67.0, 74.0, 17.0),
        ("crater-rim", (2.08, -0.52, 0.82), (2.47, 1.49, 0.02), 68.0, 114.0, 27.0),
    )
    return [
        {
            "id": name,
            "rank": rank,
            "camera": {
                "eye_enup_m": list(eye),
                "target_enup_m": list(target),
                "horizontal_fov_deg": fov,
                "resolution_px": [96 * scale, 60 * scale],
            },
            "sun": {"azimuth_deg": azimuth, "elevation_deg": elevation, "radius_deg": 0.264},
        }
        for rank, (name, eye, target, fov, azimuth, elevation) in enumerate(presets, 1)
    ]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _unit(vector):
    length = math.sqrt(_dot(vector, vector))
    return tuple(value / length for value in vector)


def _basis(forward):
    up = (0.0, 1.0, 0.0) if abs(forward[2]) > 0.999 else (0.0, 0.0, 1.0)
    right = _unit(_cross(forward, up))
    return right, _cross(right, forward)


def camera_rays(camera):
    """Return the forward unit vector and raster-ordered 3-D pixel-center rays."""
    forward = _unit(
        tuple(
            target - eye
            for eye, target in zip(camera["eye_enup_m"], camera["target_enup_m"], strict=True)
        )
    )
    right, up = _basis(forward)
    width, height_px = camera["resolution_px"]
    focal = width / (2 * math.tan(math.radians(camera["horizontal_fov_deg"]) / 2))
    rays = []
    for row in range(height_px):
        v = (height_px * 0.5 - row - 0.5) / focal
        for col in range(width):
            u = (col + 0.5 - width * 0.5) / focal
            rays.append(_unit(tuple(f + u * r + v * a for f, r, a in zip(forward, right, up))))
    return forward, rays


def solar_rays(sun):
    """Sample the center and six perimeter directions of the same finite Sun."""
    azimuth = math.radians(sun["azimuth_deg"])
    elevation = math.radians(sun["elevation_deg"])
    radius = math.radians(sun["radius_deg"])
    c = math.cos(elevation)
    center = (c * math.sin(azimuth), c * math.cos(azimuth), math.sin(elevation))
    right, up = _basis(center)
    limb = []
    for i in range(6):
        angle = math.tau * i / 6
        q, p = math.cos(angle) * math.sin(radius), math.sin(angle) * math.sin(radius)
        limb.append(
            tuple(f * math.cos(radius) + q * r + p * a for f, r, a in zip(center, right, up))
        )
    return (center, *limb)


def height_grid(meshes):
    """Arrange canonical OBJ vertex heights without duplicating the shared seam."""
    west, east = (mesh[0] for mesh in meshes)
    side = STEPS + 1
    return tuple(
        tuple(point[2] for point in west[row * side : (row + 1) * side])
        + tuple(point[2] for point in east[row * side + 1 : (row + 1) * side])
        for row in range(side)
    )


def trace_heightfield(heights, origin, direction):
    """Intersect the two regular meshes using the same triangular cell split as OBJ."""
    ox, oy, oz = origin
    dx, dy, dz = direction
    nx, ny = len(heights[0]) - 1, len(heights) - 1
    lo, hi = 0.0, RAY_MAX_M
    for coord, step, limit in ((ox, dx, nx * SPACING), (oy, dy, ny * SPACING)):
        if step == 0:
            if not 0 <= coord <= limit:
                return None
        else:
            a, b = -coord / step, (limit - coord) / step
            lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
    if hi <= lo:
        return None

    start = min(lo + 1e-10, (lo + hi) / 2)
    ix = min(nx - 1, max(0, math.floor((ox + start * dx) / SPACING)))
    iy = min(ny - 1, max(0, math.floor((oy + start * dy) / SPACING)))
    sx, sy = 1 if dx > 0 else -1, 1 if dy > 0 else -1
    increment_x = abs(SPACING / dx) if dx else math.inf
    increment_y = abs(SPACING / dy) if dy else math.inf
    edge_x = ((ix + (dx > 0)) * SPACING - ox) / dx if dx else math.inf
    edge_y = ((iy + (dy > 0)) * SPACING - oy) / dy if dy else math.inf
    vx, vy = dx / SPACING, dy / SPACING
    epsilon = 1e-9
    while 0 <= ix < nx and 0 <= iy < ny and lo <= hi:
        t_limit = min(edge_x, edge_y, hi)
        row_a, row_b = heights[iy], heights[iy + 1]
        a, b = row_a[ix], row_a[ix + 1]
        c, d = row_b[ix], row_b[ix + 1]
        u, v = ox / SPACING - ix, oy / SPACING - iy
        nearest = None
        # Lower triangle touches (0,0); upper triangle touches (1,1).
        for z, gx, gy, offset in ((a, b - a, c - a, 0), (d, d - c, d - b, 1)):
            denominator = dz - gx * vx - gy * vy
            if abs(denominator) < epsilon:
                continue
            t = (z + gx * (u - offset) + gy * (v - offset) - oz) / denominator
            if t <= epsilon or t < lo - epsilon or t > t_limit + epsilon:
                continue
            s = u + v + t * (vx + vy)
            if (offset == 0 and s > 1 + epsilon) or (offset == 1 and s < 1 - epsilon):
                continue
            if nearest is None or t < nearest[0]:
                nearest = t, gx, gy
        if nearest is not None:
            distance, gx, gy = nearest
            point = (ox + dx * distance, oy + dy * distance, oz + dz * distance)
            return distance, point, _unit((-gx / SPACING, -gy / SPACING, 1.0))
        if t_limit >= hi:
            return None
        advance_x, advance_y = edge_x <= edge_y, edge_y <= edge_x
        if advance_x:
            ix += sx
            edge_x += increment_x
        if advance_y:
            iy += sy
            edge_y += increment_y
        lo = t_limit
    return None


def _byte(value):
    return min(255, max(0, int(255 * value + 0.5)))


def shade_hit(normal, sun_center, solar_fraction):
    """Display-code direct Lambertian light from the triangle's geometric normal."""
    linear = ALBEDO * solar_fraction * max(0.0, _dot(normal, sun_center))
    code = _byte(12.92 * linear if linear <= 0.0031308 else 1.055 * linear ** (1 / 2.4) - 0.055)
    return code, code, code


def _image(kind, width, height_px, data):
    return f"{kind}\n{width} {height_px}\n255\n".encode("ascii") + bytes(data)


def render_case(heights, case, *, trace=trace_heightfield):
    """Render one fixed camera/Sun case and return its geometry and visibility products."""
    camera = case["camera"]
    width, height_px = camera["resolution_px"]
    forward, rays = camera_rays(camera)
    sun = solar_rays(case["sun"])
    origin = tuple(camera["eye_enup_m"])
    rgb, valid, visibility = bytearray(), bytearray(), bytearray()
    ranges, depths, normals = [], [], []
    shadowed, fully_lit, partially_lit = 0, 0, 0
    for direction in rays:
        hit = trace(heights, origin, direction)
        if hit is None:
            rgb.extend((0, 0, 0))
            valid.append(0)
            visibility.append(0)
            ranges.append(0.0)
            depths.append(0.0)
            normals.extend((0.0, 0.0, 0.0))
            continue
        distance, position, normal = hit
        raised = tuple(
            point + SHADOW_OFFSET_M * n for point, n in zip(position, normal, strict=True)
        )
        count = sum(trace(heights, raised, ray) is None for ray in sun)
        fraction = count / len(sun)
        shadowed += count == 0
        partially_lit += 0 < count < len(sun)
        fully_lit += count == len(sun)
        valid.append(255)
        visibility.append(_byte(fraction))
        rgb.extend(shade_hit(normal, sun[0], fraction))
        ranges.append(distance)
        depths.append(distance * _dot(direction, forward))
        normals.extend(normal)
    products = {
        "rgb.ppm": _image("P6", width, height_px, rgb),
        "valid.pgm": _image("P5", width, height_px, valid),
        "solar-visibility.pgm": _image("P5", width, height_px, visibility),
        "range.f32": struct.pack(f"<{len(ranges)}f", *ranges),
        "camera-z.f32": struct.pack(f"<{len(depths)}f", *depths),
        "normal-enu.f32": struct.pack(f"<{len(normals)}f", *normals),
    }
    return products, {
        "pixels": width * height_px,
        "surface_pixels": shadowed + partially_lit + fully_lit,
        "fully_occluded_solar_pixels": shadowed,
        "partially_visible_solar_pixels": partially_lit,
        "fully_visible_solar_pixels": fully_lit,
    }


def _star_fixture():
    """Generate an authored catalogue and pinhole star pixels in an open sky."""
    rng = random.Random(SEED + 1)
    camera = {
        "eye_enup_m": [0.0, 0.0, 0.0],
        "target_enup_m": [0.17, 0.14, 1.0],
        "horizontal_fov_deg": 76.0,
        "resolution_px": [128, 96],
    }
    width, height_px = camera["resolution_px"]
    forward = _unit(camera["target_enup_m"])
    right, up = _basis(forward)
    focal = width / (2 * math.tan(math.radians(camera["horizontal_fov_deg"]) / 2))
    catalogue = []
    pixels = bytearray(width * height_px)
    visible = 0
    for i in range(80):
        azimuth = rng.uniform(0.0, math.tau)
        z = rng.uniform(0.55, 1.0)
        horizontal = math.sqrt(1 - z * z)
        direction = (math.cos(azimuth) * horizontal, math.sin(azimuth) * horizontal, z)
        peak = rng.randint(72, 246)
        catalogue.append({"id": i, "direction_enu": list(direction), "peak_code": peak})
        depth = _dot(direction, forward)
        if depth <= 0:
            continue
        x = focal * _dot(direction, right) / depth + (width - 1) / 2
        y = -focal * _dot(direction, up) / depth + (height_px - 1) / 2
        if not 0 <= x < width or not 0 <= y < height_px:
            continue
        visible += 1
        for row in range(max(0, math.floor(y) - 2), min(height_px, math.floor(y) + 4)):
            for col in range(max(0, math.floor(x) - 2), min(width, math.floor(x) + 4)):
                index = row * width + col
                radial = (col - x) ** 2 + (row - y) ** 2
                pixels[index] = min(255, pixels[index] + int(peak * math.exp(-radial / 0.9) + 0.5))
    return {
        "scope": "Deterministic authored point sources and synthetic pixel-spread fixture",
        "seed": SEED + 1,
        "camera": camera,
        "visible_centroids": visible,
        "sources": catalogue,
    }, _image("P5", width, height_px, pixels)


def _write_json(path, document):
    path.write_bytes(
        (json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    )


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _selected_cases(scale, requested):
    cases = fixture_cases(scale)
    if requested:
        ids = set(requested)
        if len(ids) != len(requested) or not ids <= {case["id"] for case in cases}:
            raise ValueError("Select unique IDs from across-seam and crater-rim")
        cases = [case for case in cases if case["id"] in ids]
    return cases


def generate_stars(output):
    """Write the authored catalogue and sky image without loading terrain."""
    output.mkdir(parents=True, exist_ok=False)
    catalogue, pixels = _star_fixture()
    _write_json(output / "star-catalog.json", catalogue)
    (output / "stars.pgm").write_bytes(pixels)


def generate_example(output, *, scale=1, repeat=1, requested=()):
    if type(repeat) is not int or not 1 <= repeat <= 10:
        raise ValueError("Repeat must be an integer from 1 through 10")
    cases = _selected_cases(scale, requested)
    rocks = rock_population()
    meshes = tuple(tile(start, rocks) for start in (0, STEPS))
    heights = height_grid(meshes)
    generate(output, meshes=meshes, rocks=rocks, heights=heights)
    terrain_files = {"west.obj", "east.obj", "fixed-sun.ppm", "receipt.json"}
    scene = {
        "schema": SCENE_SCHEMA,
        "scope": "Authored synthetic geometry and source-generated fixtures",
        "asset_rights": "Original companion content under the included repository MIT license",
        "frame_id": "synthetic_companion_enu_m",
        "grid_spacing_m": SPACING,
        "seed": SEED,
        "tile_extent_enu_m": {"west": [0.0, 0.0, 2.4, 2.4], "east": [2.4, 0.0, 4.8, 2.4]},
        "clast_forms": len(rocks),
        "shared_edge_vertices": STEPS + 1,
        "triangles_per_tile": len(meshes[0][1]),
        "geometry": {name: _sha(output / name) for name in ("west.obj", "east.obj")},
    }
    _write_json(output / "scene.json", scene)
    render_spec = {
        "schema": CASES_SCHEMA,
        "scene_sha256": _sha(output / "scene.json"),
        "case_order": [case["id"] for case in cases],
        "cases": cases,
        "ray_max_m": RAY_MAX_M,
        "shadow_offset_along_normal_m": SHADOW_OFFSET_M,
        "albedo": ALBEDO,
        "sun_selection": "Center and six limb rays. Azimuth is clockwise from north.",
        "rgb": "8-bit sRGB display of direct Lambert light, sky is black",
        "sun_visibility": "0–255 encodes fraction of unoccluded solar rays on valid surface pixels",
        "geometry_products": "Little-endian float32, raster order. Camera-axis depth and range in m. World ENU normals. All zero on sky.",
    }
    _write_json(output / "cases.json", render_spec)
    stable = terrain_files | {"scene.json", "cases.json"}
    timing, scores = {}, {}
    for case in cases:
        case_id = case["id"]
        directory = output / case_id
        directory.mkdir()
        values, previous = [], None
        for _ in range(repeat):
            started = perf_counter()
            products, metrics = render_case(heights, case)
            values.append(perf_counter() - started)
            member_pins = {name: hashlib.sha256(raw).hexdigest() for name, raw in products.items()}
            if previous is None:
                for name, raw in products.items():
                    (directory / name).write_bytes(raw)
                stable.update(f"{case_id}/{name}" for name in products)
            elif previous != member_pins:
                raise RuntimeError("Repeated CPU products differ from the same pinned case")
            previous = member_pins
        timing[case_id] = {"samples_s": values, "median_s": statistics.median(values)}
        scores[case_id] = metrics
    star_catalogue, stars = _star_fixture()
    _write_json(output / "star-catalog.json", star_catalogue)
    (output / "stars.pgm").write_bytes(stars)
    _write_json(output / "coverage.json", scores)
    stable.update(("star-catalog.json", "stars.pgm", "coverage.json"))
    fixture = {
        "schema": FIXTURE_SCHEMA,
        "scale": scale,
        "cases": render_spec["case_order"],
        "artifacts": {name: _sha(output / name) for name in sorted(stable)},
    }
    _write_json(output / "fixture.json", fixture)
    _write_json(output / "timing.json", {"scope": "CPU wall time, render only", "cases": timing})
    return fixture


def replay_example(manifest, output, *, repeat=1):
    """Verify the full sealed fixture, replay it in fresh output, and compare exact bytes."""
    manifest = manifest.resolve(strict=True)
    root = manifest.parent
    if output.resolve().is_relative_to(root):
        raise ValueError("Use output outside the sealed fixture")
    document = json.loads(manifest.read_bytes())
    if document.get("schema") != FIXTURE_SCHEMA:
        raise ValueError("Expected a synthetic CPU replay fixture")
    expected = document["artifacts"]
    for name, pin in expected.items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
            raise ValueError("Invalid fixture member")
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or _sha(path) != pin:
            raise ValueError(f"Fixture member digest differs: {name}")
    regenerated = generate_example(
        output, scale=document["scale"], repeat=repeat, requested=document["cases"]
    )
    if regenerated != document:
        raise ValueError("Replayed fixture differs from admitted products or case order")
    _write_json(
        output / "replay.json",
        {
            "scope": "Existing authored synthetic fixture replay, exact media comparison",
            "fixture_sha256": _sha(manifest),
            "matched_artifacts": len(expected),
        },
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--example", action="store_true", help="Run the frozen CPU camera/Sun batch")
    mode.add_argument("--replay", type=Path, help="Verify and reproduce a sealed example fixture")
    mode.add_argument("--stars", action="store_true", help="Generate only the authored sky pixels")
    parser.add_argument("--scale", type=int, default=1, help="Integer camera resolution scale, 1–4")
    parser.add_argument("--repeat", type=int, default=1, help="Render repetitions, 1–10")
    parser.add_argument("--case", action="append", default=[], help="Select a ranked fixture case")
    args = parser.parse_args(argv)
    try:
        if args.replay is not None:
            if args.case or args.scale != 1:
                raise ValueError("Replay uses the resolution and case IDs from its sealed fixture")
            replay_example(args.replay, args.output, repeat=args.repeat)
        elif args.example:
            generate_example(args.output, scale=args.scale, repeat=args.repeat, requested=args.case)
        else:
            if args.case or (args.scale, args.repeat) != (1, 1):
                raise ValueError("Use --example for configurable renders")
            if args.stars:
                generate_stars(args.output)
            else:
                generate(args.output)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
