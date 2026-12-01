"""Time delivered stereo intensity, optical depth and IMU on the authored portable rover."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
import warp as wp

from ..portable_mujoco import _mount_readback
from .rss_cpu_scaling import (
    SUBSTEPS,
    TIMESTEP_S,
    Batch,
    command_targets,
    load_model,
    reference,
    validate,
)

WIDTH, HEIGHT = 96, 60
PIXELS = WIDTH * HEIGHT
VERTICAL_FOV = 52.0
BASELINE_M = 0.12
CONTROL_S = SUBSTEPS * TIMESTEP_S
CAMERA_INTERVAL = 4
SUN = {"azimuth_deg": 215.0, "elevation_deg": 17.0, "radius_deg": 0.528303 / 2}


@wp.kernel
def rotate_stereo_rays(
    rotation: wp.array(dtype=wp.mat33),
    local_direction: wp.array(dtype=wp.vec3),
    pixels: int,
    eye_forward: wp.array(dtype=wp.vec3),
    world_direction: wp.array(dtype=wp.vec3),
):
    lane = wp.tid()
    eye, pixel = lane // pixels, lane % pixels
    pose = rotation[eye]
    if pixel == 0:
        eye_forward[eye] = wp.vec3(-pose[0, 2], -pose[1, 2], -pose[2, 2])
    world_direction[lane] = pose @ local_direction[pixel]


@wp.kernel
def count_valid_depth(
    depth: wp.array(dtype=float),
    pixels: int,
    count: wp.array(dtype=int),
):
    lane = wp.tid()
    z = depth[lane]
    if wp.isfinite(z) and z > 0.0:
        wp.atomic_add(count, lane // pixels, 1)


def rig(mounts):
    camera = next((mount for mount in mounts if mount["kind"] == "camera"), None)
    center = np.asarray(camera["translation_body_m"] if camera else [0.30, 0, 0.35])
    pitch = np.deg2rad(15.0)
    right = np.array([0.0, -1.0, 0.0])
    forward = np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
    optical = np.column_stack((right, np.cross(right, forward), -forward))
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, optical.ravel())
    stereo = [
        {
            "name": name,
            "kind": "camera",
            "translation_body_m": (center + sign * BASELINE_M / 2 * right).tolist(),
            "quaternion_body_from_mount_wxyz": quat.tolist(),
            "vertical_fov_deg": VERTICAL_FOV,
        }
        for name, sign in (("stereo_left", -1), ("stereo_right", 1))
    ]
    imu = next(
        (mount for mount in mounts if mount["kind"] == "imu"),
        {
            "name": "body_imu",
            "kind": "imu",
            "translation_body_m": [0, 0, 0.21],
            "quaternion_body_from_mount_wxyz": [1, 0, 0, 0],
        },
    )
    return [*stereo, imu]


def render_source():
    from .. import companion, render

    return companion, render


class Stereo:
    def __init__(
        self, rows, chunk, backend, model, *, shared=None, ray_staging="host", delivery="host"
    ):
        self.ids = [model.camera(name).id for name in ("stereo_left", "stereo_right")]
        self.capacity = 2 * min(rows, chunk)
        self.device = wp.get_device("cuda:0" if backend == "cuda" else "cpu")
        self.delivery = delivery
        self.ray_staging = ray_staging
        companion, render = render_source()
        if shared is None:
            vertices, faces = render.authored_geometry()
            self.mesh_hash = hashlib.sha256(vertices.tobytes() + faces.tobytes()).hexdigest()
            self.mesh = wp.Mesh(
                points=wp.array(vertices, dtype=wp.vec3, device=self.device),
                indices=wp.array(faces, dtype=int, device=self.device),
                bvh_constructor="lbvh" if self.device.is_cuda else "median",
            )
        else:
            self.mesh = shared.mesh
            self.mesh_hash = shared.mesh_hash
        self.trace = render._trace
        self.far = companion.RAY_MAX_M
        self.offset = companion.SHADOW_OFFSET_M
        # The authored Sun helper consumes degrees in azimuth/elevation and apparent angle.
        sun = np.tile(
            np.asarray(companion.solar_rays(SUN), dtype="f4"),
            (self.capacity, 1),
        )
        self.sun = wp.array(sun, dtype=wp.vec3, device=self.device)
        self.pose_buffers = [
            wp.empty(size, dtype=wp.vec3, device=self.device)
            for size in (self.capacity, self.capacity, self.capacity * PIXELS)
        ]
        self.outputs = [
            wp.empty(self.capacity * PIXELS, dtype=dtype, device=self.device)
            for dtype in (float, float, wp.vec3, int, int)
        ]
        self.requested = (self.outputs[0], self.outputs[3], self.outputs[4])
        self.host = (
            (
                [
                    wp.empty(self.capacity * PIXELS, dtype=out.dtype, device="cpu", pinned=True)
                    for out in self.requested
                ]
                if self.device.is_cuda
                else self.requested
            )
            if delivery == "host"
            else None
        )
        h = np.tan(np.deg2rad(VERTICAL_FOV) / 2)
        x = (2 * (np.arange(WIDTH) + 0.5) / WIDTH - 1) * h * WIDTH / HEIGHT
        y = (1 - 2 * (np.arange(HEIGHT) + 0.5) / HEIGHT) * h
        xx, yy = np.meshgrid(x, y)
        local = np.stack((xx, yy, -np.ones_like(xx)), axis=-1).reshape(PIXELS, 3)
        self.local_rays = (local / np.linalg.norm(local, axis=1)[:, None]).astype("f4")
        if ray_staging == "cuda":
            self.ray_rotation = wp.empty(self.capacity, dtype=wp.mat33, device=self.device)
            self.device_local_rays = wp.array(self.local_rays, dtype=wp.vec3, device=self.device)
        if delivery == "resident":
            self.resident_images = [
                wp.empty(2 * rows * PIXELS, dtype=out.dtype, device=self.device)
                for out in self.requested
            ]
            self.resident_valid_depth = wp.zeros(2 * rows, dtype=int, device=self.device)
        self.rasters = [np.empty((2 * rows, PIXELS), dtype=dtype) for dtype in ("f4", "u1", "u1")]

    def pose_sources(self, positions, rotation):
        position = wp.array(positions.astype("f4"), dtype=wp.vec3, device="cpu", copy=False)
        if self.ray_staging == "cuda":
            matrix = wp.array(rotation, dtype=wp.mat33, device="cpu", copy=False)
            return (self.pose_buffers[0], self.ray_rotation), (position, matrix)
        forward = np.ascontiguousarray(-rotation[:, :, 2])
        direction = (self.local_rays @ rotation.transpose(0, 2, 1)).reshape(-1, 3)
        return self.pose_buffers, (
            position,
            wp.array(forward, dtype=wp.vec3, device="cpu", copy=False),
            wp.array(direction, dtype=wp.vec3, device="cpu", copy=False),
        )

    def capture(self, rows):
        positions = np.asarray([row.cam_xpos[self.ids] for row in rows]).reshape(-1, 3)
        rotations = np.asarray([row.cam_xmat[self.ids] for row in rows]).reshape(-1, 3, 3)
        baseline = positions[1::2] - positions[::2]
        calibrated = np.allclose(
            baseline, BASELINE_M * rotations[::2, :, 0], atol=1e-6, rtol=0
        ) and np.allclose(rotations[::2], rotations[1::2], atol=1e-7, rtol=0)
        if not calibrated:
            raise RuntimeError("Native MuJoCo stereo extrinsics changed at acquisition")
        prep_s = compute_readback_s = 0.0
        for first in range(0, len(positions), self.capacity):
            stop = min(first + self.capacity, len(positions))
            started = perf_counter()
            rotation = rotations[first:stop].astype("f4")
            buffers, sources = self.pose_sources(positions[first:stop], rotation)
            prep_s += perf_counter() - started
            started = perf_counter()
            for buffer, source in zip(buffers, sources, strict=True):
                wp.copy(buffer, source, count=source.size)
            pixel_count = (stop - first) * PIXELS
            if self.ray_staging == "cuda":
                wp.launch(
                    rotate_stereo_rays,
                    pixel_count,
                    [self.ray_rotation, self.device_local_rays, PIXELS, *self.pose_buffers[1:]],
                    device=self.device,
                )
            wp.launch(
                self.trace,
                dim=pixel_count,
                inputs=[
                    self.mesh.id,
                    *self.pose_buffers,
                    self.sun,
                    PIXELS,
                    self.far,
                    self.offset,
                    *self.outputs,
                ],
                device=self.device,
            )
            if self.delivery == "resident":
                for output, chunk in zip(self.resident_images, self.requested, strict=True):
                    wp.copy(output, chunk, dest_offset=first * PIXELS, count=pixel_count)
            elif self.device.is_cuda:
                stream = wp.get_stream(self.device)
                for host, resident in zip(self.host, self.requested, strict=True):
                    wp.copy(host, resident, count=pixel_count, stream=stream)
                wp.synchronize_stream(stream)
            if self.delivery == "host":
                for raster, host in zip(self.rasters, self.host, strict=True):
                    raster[first:stop] = host.numpy()[:pixel_count].reshape(stop - first, PIXELS)
            compute_readback_s += perf_counter() - started
        if self.delivery == "resident":
            started = perf_counter()
            self.resident_valid_depth.zero_()
            wp.launch(
                count_valid_depth,
                len(positions) * PIXELS,
                [self.resident_images[0], PIXELS, self.resident_valid_depth],
                device=self.device,
            )
            wp.synchronize_stream(wp.get_stream(self.device))
            compute_readback_s += perf_counter() - started
        return prep_s, compute_readback_s

    def read_resident_after_timing(self):
        for raster, channel in zip(self.rasters, self.resident_images, strict=True):
            raster[:] = channel.numpy().reshape(raster.shape)
        depth = self.rasters[0]
        sampled = (np.isfinite(depth) & (depth > 0)).sum(axis=1)
        if not np.array_equal(sampled, self.resident_valid_depth.numpy()):
            raise RuntimeError("CUDA depth consumer and audited stereo payload disagree")

    def valid_frames(self):
        depth, _, _ = self.rasters
        supported = np.isfinite(depth) & (depth > 0)
        return int(np.count_nonzero(supported.mean(axis=1) >= 0.05))

    def profile(self, rows):
        if not self.device.is_cuda:
            return None
        wp.timing_begin(cuda_filter=wp.TIMING_KERNEL | wp.TIMING_MEMCPY)
        try:
            self.capture(rows)
        finally:
            events = wp.timing_end()
        return [
            {"name": event.name, "kind": event.filter, "duration_ms": event.elapsed}
            for event in events
        ]

    def close(self):
        pass


class ThreadedStereo:
    """Share only the immutable mesh across separately staged CPU render groups."""

    def __init__(self, rows, chunk, workers, model, template):
        self.delivery = "host"
        workers = min(rows, workers)
        self.bounds = [(i * rows // workers, (i + 1) * rows // workers) for i in range(workers)]
        self.renderers = [
            Stereo(hi - lo, chunk, "cpu", model, shared=template) for lo, hi in self.bounds
        ]
        self.rasters = [np.empty((2 * rows, PIXELS), dtype=dtype) for dtype in ("f4", "u1", "u1")]
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def capture(self, rows):
        tasks = [
            self.pool.submit(renderer.capture, rows[lo:hi])
            for renderer, (lo, hi) in zip(self.renderers, self.bounds, strict=True)
        ]
        prep = launch = 0.0
        for task, renderer, (lo, hi) in zip(tasks, self.renderers, self.bounds, strict=True):
            a, b = task.result()
            prep += a
            launch += b
            for output, pixels in zip(self.rasters, renderer.rasters, strict=True):
                output[2 * lo : 2 * hi] = pixels
        return prep, launch

    def valid_frames(self):
        return sum(renderer.valid_frames() for renderer in self.renderers)

    def close(self):
        self.pool.shutdown()


def time_windows(batch, cameras, checkpoint, target, windows):
    batch.reset(checkpoint)
    batch.actions.fill(target)
    digest = hashlib.sha256()
    records = []
    valid = frames = 0
    imu_min, imu_max = np.full(6, np.inf), np.full(6, -np.inf)
    lit_hits = shadow_hits = 0
    for index in range(1, windows + 1):
        started = perf_counter()
        batch.step()
        physics_s = perf_counter() - started
        prep_s = transfer_launch_s = 0.0
        capture = index % CAMERA_INTERVAL == 0
        if capture:
            prep_s, transfer_launch_s = cameras.capture(batch.data)
            frames += 2 * len(batch.data)
            if cameras.delivery == "host":
                valid += cameras.valid_frames()
        wall_s = perf_counter() - started
        if capture and cameras.delivery == "resident":
            cameras.read_resident_after_timing()
            valid += cameras.valid_frames()
        clock = batch.data[0].time
        if not all(abs(row.time - clock) < 1e-8 for row in batch.data):
            raise RuntimeError("Stereo and IMU integration clocks diverged")
        imu = batch.obs[:, -6:]
        if not np.isfinite(imu).all():
            raise RuntimeError("IMU delivered a nonfinite observation")
        imu_min = np.minimum(imu_min, imu.min(axis=0))
        imu_max = np.maximum(imu_max, imu.max(axis=0))
        digest.update(imu.tobytes())
        if capture:
            for channel in cameras.rasters:
                digest.update(channel.tobytes())
            depth, sun, _ = cameras.rasters
            surface = depth > 0
            lit_hits += int(np.count_nonzero(surface & (sun == 7)))
            shadow_hits += int(np.count_nonzero(surface & (sun == 0)))
        records.append(
            {
                "wall_s": wall_s,
                "physics_and_imu_s": physics_s,
                "ray_preparation_s": prep_s,
                "upload_trace_readback_s": transfer_launch_s,
                "acquired_sim_s": clock,
                "delivered_sim_s": clock,
                "stereo": capture,
            }
        )
    total = sum(row["wall_s"] for row in records)
    return {
        "windows": records,
        "transitions_s": len(batch.data) * windows / total,
        "valid_frames_s": valid / total,
        "expected_frames": frames,
        "valid_frames": valid,
        "drops": frames - valid,
        "observations_sha256": digest.hexdigest(),
        "imu_sample_ranges": {"min": imu_min.tolist(), "max": imu_max.tolist()},
        "lit_pixels": lit_hits,
        "fully_shadowed_pixels": shadow_hits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--rover", default="compact-four")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--counts", nargs="+", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--render-workers", type=int, default=1)
    parser.add_argument(
        "--arena-kib", type=int, help="Cap each MuJoCo arena; audit against default"
    )
    parser.add_argument("--chunk", type=int, default=60, help="Rover camera pairs per kernel batch")
    parser.add_argument("--windows", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--kernel-cache", type=Path)
    parser.add_argument("--ray-staging", choices=("host", "cuda"), default="host")
    parser.add_argument("--delivery", choices=("host", "resident"), default="host")
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    if (
        min(*args.counts, args.chunk, args.workers, args.repeats, args.render_workers) < 1
        or len(set(args.counts)) != len(args.counts)
        or (args.arena_kib is not None and args.arena_kib < 1)
        or args.windows < CAMERA_INTERVAL
        or args.windows % CAMERA_INTERVAL
        or (args.backend == "cuda" and args.render_workers != 1)
        or (args.backend == "cpu" and (args.ray_staging != "host" or args.delivery != "host"))
    ):
        parser.error("Use positive counts and windows divisible by the camera interval")
    startup = perf_counter()
    args.output.mkdir(parents=True)
    wp.config.kernel_cache_dir = str(args.kernel_cache or args.output / "warp-cache")
    wp.init()
    model, terrain, target, mounts, pins = load_model(
        args.scene, args.rover, sensor_rig=rig, arena_kib=args.arena_kib
    )
    base_model = load_model(args.scene, args.rover, sensor_rig=rig)[0] if args.arena_kib else model
    _, _, expected, _ = reference(base_model, terrain, target, align_sensors=True)
    solo = Batch(model, 1, 1, align_sensors=True)
    options = {"ray_staging": args.ray_staging, "delivery": args.delivery}
    first = Stereo(1, 1, args.backend, model, **options)
    for _ in range(CAMERA_INTERVAL):
        solo.step()
    first.capture(solo.data)
    if args.delivery == "resident":
        first.read_resident_after_timing()
    if first.valid_frames() != 2:
        raise RuntimeError("The first observation did not deliver two valid eyes")
    first_depth, _, _ = first.rasters
    first_hit = np.isfinite(first_depth) & (first_depth > 0)
    np.savez_compressed(
        args.output / "first-observation.npz",
        depth_m=first.rasters[0].reshape(2, HEIGHT, WIDTH),
        gray_dn=first.rasters[2].reshape(2, HEIGHT, WIDTH),
        sun_visible_rays=first.rasters[1].reshape(2, HEIGHT, WIDTH),
        imu=solo.obs[0, -6:],
        acquisition_s=solo.data[0].time,
    )
    first_s = perf_counter() - startup
    mount_proof = _mount_readback(mj, model, solo.data[0], mounts)
    targets = command_targets(target)
    for action in targets[CAMERA_INTERVAL:175]:
        solo.actions.fill(action)
        solo.step()
    checkpoint = solo.state(0)
    receipt = {
        **pins,
        "mesh_sha256": first.mesh_hash,
        "rover": args.rover,
        "physical_engine": mj.__version__,
        "render_engine": wp.__version__,
        "render_device": first.device.alias,
        "render_device_name": first.device.name,
        "portable_fixture": "authored two-tile terrain, mounted intensity and camera-axis depth",
        "model_clock": "acquire at integrated state, deliver synchronously at same simulation time",
        "resolution_px": [WIDTH, HEIGHT],
        "camera_hz": 1 / (CONTROL_S * CAMERA_INTERVAL),
        "imu_hz": 1 / CONTROL_S,
        "manual_light": SUN,
        "camera_baseline_m": BASELINE_M,
        "camera_fov_deg": VERTICAL_FOV,
        "mount_readback": mount_proof,
        "first_observation_wall_s": first_s,
        "first_positive_depth_px_per_eye": first_hit.sum(axis=1).tolist(),
        "first_positive_depth_range_m": [
            float(first_depth[first_hit].min()),
            float(first_depth[first_hit].max()),
        ],
        "first_observation_sha256": hashlib.sha256(
            (args.output / "first-observation.npz").read_bytes()
        ).hexdigest(),
        "chunk": args.chunk,
        "render_workers": args.render_workers,
        "ray_staging": args.ray_staging,
        "delivery": args.delivery,
        "allocated_solver_arena_bytes_per_world": model.narena,
        "reference_solver_arena_bytes_per_world": base_model.narena,
        "phase_timing": "render preparation and launch fields sum worker activity",
        "screen_only": args.screen_only,
        "counts": {},
    }
    out = args.output / "receipt.json"
    for count in args.counts:
        started = perf_counter()
        batch = Batch(model, count, min(count, args.workers), align_sensors=True)
        cameras = (
            ThreadedStereo(count, args.chunk, args.render_workers, model, first)
            if args.render_workers > 1
            else Stereo(count, args.chunk, args.backend, model, shared=first, **options)
        )
        try:
            time_windows(batch, cameras, checkpoint, target, CAMERA_INTERVAL)
            cold_s = perf_counter() - started
            runs = [
                time_windows(batch, cameras, checkpoint, target, args.windows)
                for _ in range(args.repeats)
            ]
            latencies = [row["wall_s"] * 1000 for run in runs for row in run["windows"]]
            reset_started = perf_counter()
            batch.reset(checkpoint)
            reset_s = perf_counter() - reset_started
            audit = None if args.screen_only else validate(model, terrain, batch, target, expected)
            replay = len({row["observations_sha256"] for row in runs}) == 1
            dropped = sum(row["drops"] for row in runs)
            profile = cameras.profile(batch.data) if isinstance(cameras, Stereo) else None
            row = {
                "cold_residency_s": cold_s,
                "reset_s": reset_s,
                "p50_batch_ms": float(np.median(latencies)),
                "p95_batch_ms": float(np.quantile(latencies, 0.95)),
                "transitions_s": float(np.median([r["transitions_s"] for r in runs])),
                "physics_steps_s": float(np.median([r["transitions_s"] * SUBSTEPS for r in runs])),
                "valid_frames_s": float(np.median([r["valid_frames_s"] for r in runs])),
                "drops": dropped,
                "same_input_sensor_replay": replay,
                "quality": audit,
                "cuda_activity_outside_timing": profile,
                "runs": runs,
            }
            receipt["counts"][count] = row
            out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(
                f"{count}: {row['transitions_s']:.1f} transitions/s, "
                f"{row['p95_batch_ms']:.2f} ms p95, drops={dropped}, replay={replay}",
                flush=True,
            )
            if dropped or not replay or (audit and not audit["pass"]):
                return 2
        finally:
            batch.close()
            cameras.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
