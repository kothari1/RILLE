"""Batch render the authored two-tile example with standalone Warp."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import warp as wp

from . import companion

WARP_VERSION = "1.8.1"
SCHEMA = "lodestar.ce4.standalone-render/1"
DISK_RAYS = 7


@wp.kernel
def _trace(
    mesh: wp.uint64,
    origins: wp.array(dtype=wp.vec3),
    forwards: wp.array(dtype=wp.vec3),
    directions: wp.array(dtype=wp.vec3),
    solar: wp.array(dtype=wp.vec3),
    pixels_per_case: int,
    far: float,
    offset: float,
    depths: wp.array(dtype=float),
    distances: wp.array(dtype=float),
    normals: wp.array(dtype=wp.vec3),
    visible: wp.array(dtype=int),
    shades: wp.array(dtype=int),
):
    pixel = wp.tid()
    case = pixel // pixels_per_case
    ray = directions[pixel]
    eye = origins[case]
    query = wp.mesh_query_ray(mesh, eye, ray, far)
    if not query.result:
        depths[pixel] = 0.0
        distances[pixel] = 0.0
        normals[pixel] = wp.vec3(0.0)
        visible[pixel] = 0
        shades[pixel] = 0
        return
    normal = wp.normalize(query.normal)
    if normal[2] < 0.0:
        normal = -normal
    origin = eye + query.t * ray + offset * normal
    exposed = int(0)
    for k in range(7):
        sun = solar[case * 7 + k]
        blocked = wp.mesh_query_ray(mesh, origin, sun, far)
        if not blocked.result:
            exposed += 1
    lin = 0.28 * (float(exposed) / 7.0) * wp.max(0.0, wp.dot(normal, solar[case * 7]))
    display = 12.92 * lin
    if lin > 0.0031308:
        display = 1.055 * wp.pow(lin, 1.0 / 2.4) - 0.055
    depths[pixel] = query.t * wp.dot(ray, forwards[case])
    distances[pixel] = query.t
    normals[pixel] = normal
    visible[pixel] = exposed
    shades[pixel] = int(wp.floor(255.0 * wp.clamp(display, 0.0, 1.0) + 0.5))


def authored_geometry():
    rocks = companion.rock_population()
    parts = [companion.tile(start, rocks) for start in (0, companion.STEPS)]
    points = np.asarray(parts[0][0] + parts[1][0], dtype=np.float32)
    faces = np.concatenate(
        (
            np.asarray(parts[0][1], dtype=np.int32) - 1,
            np.asarray(parts[1][1], dtype=np.int32) + len(parts[0][0]) - 1,
        )
    )
    return points, faces.ravel()


def _inputs(cases):
    sizes = {tuple(case["camera"]["resolution_px"]) for case in cases}
    if len(sizes) != 1:
        raise ValueError("A render batch needs one shared positive image size")
    width, height = sizes.pop()
    if (
        type(width) is not int
        or type(height) is not int
        or min(width, height) < 1
        or len(cases) * width * height > 2_000_000
    ):
        raise ValueError("Keep a standalone render batch within 2 million pixels")
    eyes, forwards, directions, suns = [], [], [], []
    for case in cases:
        camera = case["camera"]
        forward, rays = companion.camera_rays(camera)
        sun = companion.solar_rays(case["sun"])
        eyes.append(camera["eye_enup_m"])
        forwards.append(forward)
        directions.extend(rays)
        suns.extend(sun)
        if len(rays) != width * height or len(sun) != DISK_RAYS:
            raise ValueError("Unexpected number of camera or Sun rays")
    arrays = tuple(np.asarray(x, dtype=np.float32) for x in (eyes, forwards, directions, suns))
    if any(not np.isfinite(x).all() for x in arrays):
        raise ValueError("Camera and Sun rays must be finite")
    return width, height, arrays


class Renderer:
    """Keep one geometry BVH and batch allocation resident on the selected device."""

    def __init__(self, backend, points, faces, inputs):
        started = perf_counter()
        if backend == "cuda":
            devices = wp.get_cuda_devices()
            if not devices:
                raise RuntimeError("CUDA requested but standalone Warp reports no CUDA device")
            self.device = devices[0]
        else:
            self.device = wp.get_device("cpu")
        self.mesh = wp.Mesh(
            points=wp.array(points, dtype=wp.vec3, device=self.device),
            indices=wp.array(faces, dtype=int, device=self.device),
            bvh_constructor="lbvh" if backend == "cuda" else "median",
        )
        width, height, (eyes, forwards, directions, suns) = inputs
        self.size = len(directions)
        self.pixels = width * height
        self.inputs = tuple(
            wp.array(x, dtype=wp.vec3, device=self.device)
            for x in (eyes, forwards, directions, suns)
        )
        self.output = tuple(
            wp.empty(self.size, dtype=dtype, device=self.device)
            for dtype in (float, float, wp.vec3, int, int)
        )
        wp.synchronize_device(self.device)
        self.residency_s = perf_counter() - started

    def run(self):
        wp.launch(
            _trace,
            dim=self.size,
            inputs=[
                self.mesh.id,
                *self.inputs,
                self.pixels,
                companion.RAY_MAX_M,
                companion.SHADOW_OFFSET_M,
                *self.output,
            ],
            device=self.device,
        )
        wp.synchronize_device(self.device)
        return tuple(value.numpy() for value in self.output)


def compare(cpu, gpu):
    cpu_depth, _, cpu_normals, cpu_sun, cpu_shade = cpu
    gpu_depth, _, gpu_normals, gpu_sun, gpu_shade = gpu
    left = cpu_depth > 0
    right = gpu_depth > 0
    joint = left & right
    if not joint.any():
        raise RuntimeError("The parity batch lacks shared surface hits")
    difference = np.abs(cpu_depth[joint] - gpu_depth[joint])
    normals = np.linalg.norm(cpu_normals[joint] - gpu_normals[joint], axis=1)
    summary = {
        "pixels": int(len(left)),
        "common_surface_pixels": int(joint.sum()),
        "validity_agreement": float(np.mean(left == right)),
        "camera_depth_p95_m": float(np.quantile(difference, 0.95)),
        "camera_depth_max_m": float(difference.max()),
        "normal_difference_p95": float(np.quantile(normals, 0.95)),
        "solar_disk_agreement_common": float(np.mean(cpu_sun[joint] == gpu_sun[joint])),
        "rgb_mae_dn": float(np.mean(np.abs(cpu_shade - gpu_shade))),
    }
    summary["pass"] = (
        summary["validity_agreement"] >= 0.999
        and summary["camera_depth_p95_m"] <= 0.001
        and summary["normal_difference_p95"] <= 0.001
        and summary["solar_disk_agreement_common"] >= 0.99
        and summary["rgb_mae_dn"] <= 1.0
    )
    return summary


def _publish(output, name, cases, dims, result):
    width, height = dims
    pixels = width * height
    directory = output / name
    directory.mkdir()
    members = {}
    for index, case in enumerate(cases):
        key = case["id"]
        a, b = index * pixels, (index + 1) * pixels
        depth, distance, normal, visible, shade = (channel[a:b] for channel in result)
        rgb = np.repeat(shade.astype(np.uint8)[:, None], 3, axis=1)
        prefix = directory / key
        products = {
            ".rgb.ppm": f"P6\n{width} {height}\n255\n".encode() + rgb.tobytes(),
            ".camera-z.f32": depth.astype("<f4", copy=False).tobytes(),
            ".range.f32": distance.astype("<f4", copy=False).tobytes(),
            ".normal-enu.f32": normal.astype("<f4", copy=False).tobytes(),
            ".solar-visibility.pgm": f"P5\n{width} {height}\n255\n".encode()
            + ((visible * 255 + 3) // 7).astype(np.uint8).tobytes(),
            ".valid.pgm": f"P5\n{width} {height}\n255\n".encode()
            + ((depth > 0).astype(np.uint8) * 255).tobytes(),
        }
        for suffix, data in products.items():
            path = prefix.with_suffix(suffix)
            path.write_bytes(data)
            members[path.relative_to(output).as_posix()] = hashlib.sha256(data).hexdigest()
    return members


def reference_batch(cases):
    rocks = companion.rock_population()
    heights = companion.height_grid([companion.tile(n, rocks) for n in (0, companion.STEPS)])
    channels = [[], [], [], [], []]
    for case in cases:
        items, _ = companion.render_case(heights, case)
        channels[0].append(np.frombuffer(items["camera-z.f32"], dtype="<f4"))
        channels[1].append(np.frombuffer(items["range.f32"], dtype="<f4"))
        channels[2].append(np.frombuffer(items["normal-enu.f32"], dtype="<f4").reshape(-1, 3))
        solar = np.frombuffer(items["solar-visibility.pgm"].split(b"\n", 3)[3], dtype=np.uint8)
        rgb = np.frombuffer(items["rgb.ppm"].split(b"\n", 3)[3], dtype=np.uint8).reshape(-1, 3)
        channels[3].append(np.rint(solar.astype(float) * DISK_RAYS / 255).astype(np.int32))
        channels[4].append(rgb[:, 0].astype(np.int32))
    return tuple(np.concatenate(channel) for channel in channels)


def run(cases, output, *, backend, repeat, verify_reference=False):
    if wp.__version__ != WARP_VERSION:
        raise RuntimeError(f"Use the standalone Warp {WARP_VERSION} lock, found {wp.__version__}")
    if not 1 <= repeat <= 50 or not cases or backend not in {"cpu", "cuda", "compare"}:
        raise ValueError("Use a nonempty batch and 1–50 timed repeats")
    keys = [case["id"] for case in cases]
    if len(set(keys)) != len(keys) or any(
        not key or not all(c.isascii() and (c.isalnum() or c in "_-") for c in key) for key in keys
    ):
        raise ValueError("Each case needs a distinct, path-safe ASCII identifier")
    started = perf_counter()
    points, faces = authored_geometry()
    inputs = _inputs(cases)
    prepare_s = perf_counter() - started
    output.mkdir(parents=True, exist_ok=False)
    case_bytes = (json.dumps(cases, indent=2, allow_nan=False) + "\n").encode()
    (output / "cases.json").write_bytes(case_bytes)
    wp.config.kernel_cache_dir = str((output / "warp-cache").resolve())
    wp.config.quiet = True
    wp.init()
    receipt = {
        "schema": SCHEMA,
        "scope": "MIT-authored two-tile scene. Finite-disk direct-light rendering, no physics.",
        "backend_requested": backend,
        "warp": wp.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "mesh_sha256": hashlib.sha256(
            points.astype("<f4").tobytes() + faces.astype("<i4").tobytes()
        ).hexdigest(),
        "cases_sha256": hashlib.sha256(case_bytes).hexdigest(),
        "cpu_preparation_wall_s": prepare_s,
        "resolution_px": list(inputs[:2]),
        "backends": {},
    }
    results = {}
    choices = ("cpu", "cuda") if backend == "compare" else (backend,)
    for name in choices:
        renderer = Renderer(name, points, faces, inputs)
        tick = perf_counter()
        result = renderer.run()
        first = perf_counter() - tick
        timings = []
        for _ in range(repeat):
            tick = perf_counter()
            result = renderer.run()
            timings.append(perf_counter() - tick)
        tick = perf_counter()
        files = _publish(output, name, cases, inputs[:2], result)
        receipt["backends"][name] = {
            "device": str(renderer.device),
            "device_name": renderer.device.name,
            "backend_actual": name,
            "bvh_and_input_device_load_wall_s": renderer.residency_s,
            "first_batch_including_jit_wall_s": first,
            "warm_batches": repeat,
            "warm_batch_median_wall_s": float(np.median(timings)),
            "warm_batch_p95_wall_s": float(np.quantile(timings, 0.95)),
            "warm_images_per_wall_s": len(cases) / float(np.median(timings)),
            "write_one_batch_wall_s": perf_counter() - tick,
            "output_sha256": files,
        }
        results[name] = tuple(channel.copy() for channel in result)
        del renderer
    if backend == "compare":
        receipt["parity"] = compare(results["cpu"], results["cuda"])
        cpu, cuda = (receipt["backends"][name] for name in ("cpu", "cuda"))
        receipt["measured_warm_speedup_cpu_to_cuda"] = (
            cpu["warm_batch_median_wall_s"] / cuda["warm_batch_median_wall_s"]
        )
    if verify_reference:
        started = perf_counter()
        reference = reference_batch(cases)
        receipt["stdlib_reference_wall_s"] = perf_counter() - started
        receipt["stdlib_parity"] = {
            name: compare(reference, value) for name, value in results.items()
        }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda", "compare"), default="cpu")
    parser.add_argument("--scale", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--verify-reference", action="store_true")
    selectors = parser.add_mutually_exclusive_group()
    selectors.add_argument("--cases", type=Path, help="A JSON list of authored camera/Sun cases")
    selectors.add_argument("--case", action="append", help="Only render a named authored case")
    args = parser.parse_args(argv)
    cases = companion.fixture_cases(args.scale)
    if args.cases:
        document = json.loads(args.cases.read_bytes())
        cases = document["cases"] if isinstance(document, dict) else document
    if args.case:
        allowed = {case["id"] for case in cases}
        if not set(args.case) <= allowed:
            parser.error("Unknown authored camera/Sun case")
        cases = [case for case in cases if case["id"] in args.case]
    receipt = run(
        cases,
        args.output,
        backend=args.backend,
        repeat=args.repeat,
        verify_reference=args.verify_reference,
    )
    gates = [receipt.get("parity", {}).get("pass", True)]
    gates.extend(row["pass"] for row in receipt.get("stdlib_parity", {}).values())
    return 0 if all(gates) else 2


if __name__ == "__main__":
    raise SystemExit(main())
