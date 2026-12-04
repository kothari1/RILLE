"""Windowed IMU and star tracker: unit behaviour, ported camera/solver checks, and a MuJoCo drive."""

import importlib.metadata
import math
import struct
import tempfile
import unittest
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

try:
    import numpy as np
except ImportError:  # the base install has no dependencies; these tests need numpy
    raise unittest.SkipTest("numpy is required for the sensor models") from None

import rille
from rille.sensors.imu import ImuSpec, WindowedImu
from rille.sensors.star_tracker import (
    ARCSEC,
    AttitudeMeasurement,
    Refusal,
    StarTracker,
    StarTrackerSpec,
    TerrainHorizon,
    apply_covariance_floor,
    enu_to_fixed,
    icrf_from_enu,
    moon_fixed_to_icrf,
    quaternion_to_matrix,
    quaternion_wxyz,
)
from rille.sensors.stars.camera import ST16RT2_LIKE, mount_from_boresight, project, render
from rille.sensors.stars.catalog import load_bsc5
from rille.sensors.stars.solver import StarSolver, attitude_error_arcsec, attitude_error_vector

G = 1.62
SITE = {"lat_deg": -85.0, "lon_deg": 31.0}
EPOCH = "2026-09-01T00:00:00Z"


def has_demo_drive() -> bool:
    try:
        return (
            importlib.metadata.version("mujoco") == "3.3.7"
            and importlib.metadata.version("numpy") == "2.2.6"
        )
    except importlib.metadata.PackageNotFoundError:
        return False


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def run_imu(spec, f_of_t, w_of_t, steps, dt=0.0025):
    """Drive a WindowedImu with midpoint-sampled signals; return it."""
    imu = WindowedImu(spec)
    for k in range(steps):
        t = (k + 0.5) * dt
        imu.add(f_of_t(t), w_of_t(t), dt)
    return imu


class ImuTests(unittest.TestCase):
    def test_rest_with_specific_force_along_z(self):
        imu = run_imu(ImuSpec(window_hz=10), lambda t: [0, 0, G], lambda t: [0, 0, 0], 400)
        self.assertEqual(len(imu.windows), 10)
        for w in imu.windows:
            np.testing.assert_allclose(w.delta_v_B, [0, 0, G * 0.1], atol=1e-12)
            np.testing.assert_allclose(w.delta_theta_B, 0.0, atol=1e-15)

    def test_constant_rate_about_z(self):
        rate = 0.37
        imu = run_imu(ImuSpec(window_hz=20), lambda t: [0, 0, 0], lambda t: [0, 0, rate], 400)
        for w in imu.windows:
            np.testing.assert_allclose(w.delta_theta_B, [0, 0, rate * 0.05], atol=1e-9, rtol=0)

    def test_coning_correction_beats_plain_sum(self):
        """Body z axis precessing: C(t) = Rz(Wt) Ry(b) Rz(-Wt), so C(T) = C(0) after one period.

        The exact rotation over a period is zero, while the plain sum of the gyro rates is
        -2 pi (1 - cos b) about z (the classic coning drift).
        """
        beta, omega_c = 0.05, 4 * math.pi

        def rate(t):
            return omega_c * np.array(
                [-math.sin(beta) * math.cos(omega_c * t), -math.sin(beta) * math.sin(omega_c * t), math.cos(beta) - 1]
            )

        imu = run_imu(ImuSpec(window_hz=2), lambda t: [0, 0, 0], rate, 200)
        (window,) = imu.windows
        plain = sum(rate((k + 0.5) * 0.0025) * 0.0025 for k in range(200))
        np.testing.assert_allclose(plain[2], -2 * math.pi * (1 - math.cos(beta)), rtol=1e-4)
        corrected = np.linalg.norm(window.delta_theta_B)  # truth is zero
        self.assertLess(corrected, np.linalg.norm(plain) / 10)
        self.assertLess(corrected, 5e-4)  # residual is O(beta^3), here ~3.9e-4 rad

    def test_sculling_and_rotation_terms_beat_plain_sum(self):
        """A constant inertial specific force seen from the precessing body frame.

        Truth in the start frame is C(0)^T f_I T. The plain sum of body-frame samples is wrong at
        first order in the rotation.
        """
        beta, omega_c, f_inertial = 0.05, 4 * math.pi, np.array([0.3, -0.2, G])

        def attitude(t):
            return rz(omega_c * t) @ ry(beta) @ rz(-omega_c * t)

        def rate(t):
            return omega_c * np.array(
                [-math.sin(beta) * math.cos(omega_c * t), -math.sin(beta) * math.sin(omega_c * t), math.cos(beta) - 1]
            )

        def force(t):
            return attitude(t).T @ f_inertial

        imu = run_imu(ImuSpec(window_hz=2), force, rate, 200)
        truth = attitude(0).T @ f_inertial * 0.5
        plain = sum(force((k + 0.5) * 0.0025) * 0.0025 for k in range(200))
        corrected_error = np.linalg.norm(imu.windows[0].delta_v_B - truth)
        self.assertLess(corrected_error, np.linalg.norm(plain - truth) / 10)
        self.assertLess(corrected_error, 3e-3)  # measured 2.1e-3 m/s against |truth| = 0.83 m/s

    def test_integer_nanosecond_timestamps_over_10000_steps(self):
        imu = WindowedImu(ImuSpec(window_hz=100), t0_ns=7)
        for _ in range(10_000):
            imu.add([0, 0, G], [0, 0, 0], 0.0025)
        self.assertEqual(imu.t_ns, 7 + 10_000 * 2_500_000)
        self.assertEqual(len(imu.windows), 2500)
        self.assertTrue(all(type(w.t_start_ns) is int and type(w.t_end_ns) is int for w in imu.windows))
        for a, b in zip(imu.windows, imu.windows[1:]):
            self.assertEqual(a.t_end_ns, b.t_start_ns)
            self.assertEqual(a.t_end_ns - a.t_start_ns, 10_000_000)
        arrays = imu.to_arrays()
        self.assertEqual(arrays["t_end_ns"].dtype, np.int64)
        self.assertEqual(arrays["t_end_ns"][-1], imu.t_ns)

    def test_seeded_noise_is_reproducible_with_the_specified_std(self):
        spec = ImuSpec(window_hz=100, accel_vrw=0.02, gyro_arw=1e-3, seed=11)

        def stream(s):
            return run_imu(s, lambda t: [0, 0, 0], lambda t: [0, 0, 0], 24_000).to_arrays()

        first, second = stream(spec), stream(spec)
        np.testing.assert_array_equal(first["delta_v_B"], second["delta_v_B"])
        other = stream(replace(spec, seed=12))
        self.assertFalse(np.array_equal(first["delta_v_B"], other["delta_v_B"]))
        window_s = 0.01
        for key, sigma in (("delta_v_B", spec.accel_vrw), ("delta_theta_B", spec.gyro_arw)):
            measured = first[key].std()
            self.assertAlmostEqual(measured / (sigma * math.sqrt(window_s)), 1.0, delta=0.1)

    def test_bias_random_walk_grows_and_is_reproducible(self):
        spec = ImuSpec(window_hz=100, gyro_bias_rw=1e-4, accel_bias_rw=1e-3, seed=5)
        a = run_imu(spec, lambda t: [0, 0, 0], lambda t: [0, 0, 0], 8000).to_arrays()
        b = run_imu(spec, lambda t: [0, 0, 0], lambda t: [0, 0, 0], 8000).to_arrays()
        np.testing.assert_array_equal(a["delta_theta_B"], b["delta_theta_B"])
        self.assertGreater(abs(a["delta_theta_B"][-100:]).mean(), 0.0)

    def test_full_rate_samples_are_kept_on_request(self):
        imu = run_imu(ImuSpec(window_hz=100, keep_full_rate=True), lambda t: [1, 2, 3], lambda t: [0, 0, 1], 12)
        arrays = imu.to_arrays()
        self.assertEqual(arrays["full_f_B"].shape, (12, 3))
        self.assertEqual(arrays["full_t_ns"][-1], 12 * 2_500_000)

    def test_bad_inputs_raise(self):
        for bad in (
            {"window_hz": 0},
            {"window_hz": float("nan")},
            {"accel_vrw": -1.0},
            {"gyro_arw": float("inf")},
            {"seed": -1},
            {"seed": 1.5},
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                ImuSpec(**bad)
        imu = WindowedImu(ImuSpec(window_hz=100))
        with self.assertRaises(ValueError):
            imu.add([0, 0], [0, 0, 0], 0.0025)
        with self.assertRaises(ValueError):
            imu.add([0, 0, float("nan")], [0, 0, 0], 0.0025)
        with self.assertRaises(ValueError):
            WindowedImu(ImuSpec(window_hz=100)).add([0, 0, 0], [0, 0, 0], 0.003)  # 3 ms does not divide 10 ms
        imu.add([0, 0, 0], [0, 0, 0], 0.0025)
        with self.assertRaises(ValueError):
            imu.add([0, 0, 0], [0, 0, 0], 0.005)  # step changed


# --------------------------------------------------------------------------------- star tracker
def random_attitude(rng, max_tilt_deg=10.0):
    """Body-to-ENU attitude: random yaw with a small random tilt (a zenith boresight stays in the sky)."""
    azimuth, tilt = rng.uniform(0, 2 * math.pi), math.radians(rng.uniform(0, max_tilt_deg))
    k = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return (np.eye(3) + math.sin(tilt) * K + (1 - math.cos(tilt)) * K @ K) @ rz(rng.uniform(0, 2 * math.pi))


@lru_cache(maxsize=1)
def default_tracker():
    return StarTracker(StarTrackerSpec(), SITE, EPOCH)


SUN_FAR = np.array([1.0, 0.0, 0.0])  # horizon Sun, 90 degrees from a zenith boresight
NO_ROTATION = np.zeros(3)


class LunarFrameTests(unittest.TestCase):
    def test_pole_prime_meridian_and_rate(self):
        R = moon_fixed_to_icrf(EPOCH)
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-14)
        ra, dec = math.radians(269.9949), math.radians(66.5392)
        pole = [math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)]
        np.testing.assert_allclose(R @ [0, 0, 1], pole, atol=1e-14)
        day_ns = 86_400 * 10**9
        step = moon_fixed_to_icrf(EPOCH).T @ moon_fixed_to_icrf(EPOCH, day_ns)
        angle = math.degrees(math.atan2(step[1, 0], step[0, 0]))
        self.assertAlmostEqual(angle, 13.17635815, places=7)

    def test_site_up_is_the_pole_at_the_north_pole(self):
        up = icrf_from_enu({"lat_deg": 90.0, "lon_deg": 0.0}, EPOCH)[:, 2]
        np.testing.assert_allclose(up, moon_fixed_to_icrf(EPOCH) @ [0, 0, 1], atol=1e-14)
        E = enu_to_fixed(-85.0, 31.0)
        np.testing.assert_allclose(E.T @ E, np.eye(3), atol=1e-14)
        np.testing.assert_allclose(np.cross(E[:, 0], E[:, 1]), E[:, 2], atol=1e-14)

    def test_bad_epoch_and_site_raise(self):
        for epoch in ("not a date", "2010-01-01T00:00:00Z", "2026-01-01T00:00:00+02:00"):
            with self.assertRaises(ValueError, msg=epoch):
                moon_fixed_to_icrf(epoch)
        for site in ({"lat_deg": 91.0, "lon_deg": 0.0}, {"lat_deg": 0.0}, {"lat_deg": 0, "lon_deg": float("nan")}):
            with self.assertRaises(ValueError, msg=str(site)):
                StarTracker(StarTrackerSpec(), site, EPOCH)


class QuaternionTests(unittest.TestCase):
    def test_round_trip_including_large_rotations(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            q = rng.normal(size=4)
            R = quaternion_to_matrix(q)
            back = quaternion_to_matrix(quaternion_wxyz(R))
            np.testing.assert_allclose(back, R, atol=1e-12)
        R = rz(math.pi)  # trace = -1 branch
        np.testing.assert_allclose(quaternion_to_matrix(quaternion_wxyz(R)), R, atol=1e-12)


class StarTrackerTests(unittest.TestCase):
    def test_known_attitudes_solve_to_spec_scale_on_the_synthetic_catalogue(self):
        tracker, rng = default_tracker(), np.random.default_rng(1)
        cross, total = [], []
        for k, R in enumerate([np.eye(3)] + [random_attitude(rng) for _ in range(5)]):
            t_ns = k * 10**9
            measured = tracker.observe(t_ns, R, NO_ROTATION, SUN_FAR)
            self.assertIsInstance(measured, AttitudeMeasurement, measured)
            R_est = quaternion_to_matrix(measured.quaternion_icrf_from_body_wxyz)
            R_true = tracker.true_icrf_from_body(t_ns, R)
            total.append(attitude_error_arcsec(R_est, R_true))
            error_body = R_true.T @ attitude_error_vector(R_est, R_true) / ARCSEC
            cross.append(np.hypot(*(tracker.R_C_B @ error_body)[:2]))
        # Measured with these seeds: cross-boresight <= 6.4 arcsec; total median 4.5 and max 25.2
        # arcsec, the maximum being roll about the boresight (spec 55 arcsec) near the catalogue edge.
        self.assertLessEqual(max(cross), 10.0, cross)
        self.assertLessEqual(total[0], 12.0, total)  # identity attitude: 10.3 arcsec, roll-dominated
        self.assertLessEqual(float(np.median(total)), 10.0, total)
        self.assertLessEqual(max(total), 40.0, total)

    def test_measurement_times_and_covariance_frame(self):
        measured = default_tracker().observe(5 * 10**9, np.eye(3), NO_ROTATION, SUN_FAR)
        self.assertEqual(measured.t_acq_ns, 5 * 10**9)
        self.assertEqual(measured.t_delivery_ns, 5 * 10**9 + 100_000_000 + 50_000_000)
        self.assertAlmostEqual(np.linalg.norm(measured.quaternion_icrf_from_body_wxyz), 1.0, places=12)
        cov = measured.covariance_body_rad2
        np.testing.assert_allclose(cov, cov.T, atol=1e-20)
        self.assertGreaterEqual(np.linalg.eigvalsh(cov).min(), 0.0)
        # Default boresight is body +z, so body z carries the roll (weak) variance.
        self.assertGreater(cov[2, 2], 5 * max(cov[0, 0], cov[1, 1]))

    def test_sun_inside_exclusion_is_refused(self):
        tracker = default_tracker()
        boresight_enu = np.array([0.0, 0.0, 1.0])
        inside = (math.sin(math.radians(20)), 0.0, math.cos(math.radians(20)))  # 20 deg < 34
        result = tracker.observe(0, np.eye(3), NO_ROTATION, inside)
        self.assertEqual(result, Refusal(0, "sun_exclusion", result.detail))
        outside = (math.sin(math.radians(40)), 0.0, math.cos(math.radians(40)))
        self.assertIsInstance(tracker.observe(0, np.eye(3), NO_ROTATION, outside), AttitudeMeasurement)
        self.assertAlmostEqual(math.degrees(math.acos(inside @ boresight_enu)), 20.0)

    def test_rate_gate_refuses_motion_and_passes_rest(self):
        tracker = default_tracker()
        moving = tracker.observe(0, np.eye(3), [0.0, 0.0, 0.05], SUN_FAR)
        self.assertEqual(moving.reason, "rate_gate")
        slow = tracker.observe(0, np.eye(3), [0.0, 0.0, 1e-3], SUN_FAR)  # inside the 2e-3 default gate
        self.assertIsInstance(slow, AttitudeMeasurement)
        self.assertEqual(tracker.observe(0, np.eye(3), [0.0, 0.0, 2.5e-3], SUN_FAR).reason, "rate_gate")

    def test_horizon_occlusion_and_geometric_default(self):
        tracker = default_tracker()
        result = tracker.observe(0, np.eye(3), NO_ROTATION, SUN_FAR, horizon_fn=lambda d: True)
        self.assertEqual(result.reason, "horizon_occlusion")
        calls = []
        tracker.observe(0, np.eye(3), NO_ROTATION, SUN_FAR, horizon_fn=lambda d: calls.append(d) or False)
        self.assertEqual(len(calls), 5)  # boresight plus four corners
        pointed_down = rz(0.0) @ ry(math.pi)  # boresight (body +z) toward the ground
        self.assertEqual(tracker.observe(0, pointed_down, NO_ROTATION, SUN_FAR).reason, "horizon_occlusion")

    def test_empty_sky_gives_too_few_stars(self):
        tilted = ry(math.radians(85))  # boresight 5 deg above the horizon; the catalogue starts at 33 deg
        result = default_tracker().observe(0, tilted, NO_ROTATION, (-1.0, 0.0, 0.0), horizon_fn=lambda d: False)
        self.assertEqual(result.reason, "too_few_stars", result)

    def test_spec_floor_is_default_and_bounds_the_covariance(self):
        spec = StarTrackerSpec()
        self.assertEqual(spec.covariance_floor, "spec")
        floored = default_tracker().observe(0, np.eye(3), NO_ROTATION, SUN_FAR)
        raw = StarTracker(replace(spec, covariance_floor="solver"), SITE, EPOCH).observe(
            0, np.eye(3), NO_ROTATION, SUN_FAR
        )
        R_C_B = default_tracker().R_C_B
        floor_C = np.diag([(5 * ARCSEC) ** 2, (5 * ARCSEC) ** 2, (55 * ARCSEC) ** 2])
        cov_C = R_C_B @ floored.covariance_body_rad2 @ R_C_B.T
        self.assertGreaterEqual(np.linalg.eigvalsh(cov_C - floor_C).min(), -1e-20)
        raw_C = R_C_B @ raw.covariance_body_rad2 @ R_C_B.T
        self.assertLess(raw_C[0, 0], floor_C[0, 0])  # the solver is the optimistic one
        self.assertGreater(np.trace(cov_C), np.trace(raw_C))

    def test_apply_covariance_floor_properties(self):
        rng = np.random.default_rng(3)
        floor = np.diag([4.0, 4.0, 9.0])
        for _ in range(20):
            A = rng.normal(size=(3, 3))
            solver = A @ A.T * rng.uniform(0.01, 20)
            out = apply_covariance_floor(solver, floor)
            self.assertGreaterEqual(np.linalg.eigvalsh(out - floor).min(), -1e-9)
            self.assertGreaterEqual(np.linalg.eigvalsh(out - solver).min(), -1e-9)
        big = floor * 3
        np.testing.assert_allclose(apply_covariance_floor(big, floor), big, atol=1e-12)

    def test_deterministic_with_a_seed(self):
        spec = StarTrackerSpec(seed=4)
        a = StarTracker(spec, SITE, EPOCH).observe(10**9, np.eye(3), NO_ROTATION, SUN_FAR)
        b = StarTracker(spec, SITE, EPOCH).observe(10**9, np.eye(3), NO_ROTATION, SUN_FAR)
        np.testing.assert_array_equal(a.quaternion_icrf_from_body_wxyz, b.quaternion_icrf_from_body_wxyz)
        np.testing.assert_array_equal(a.covariance_body_rad2, b.covariance_body_rad2)
        c = StarTracker(replace(spec, seed=5), SITE, EPOCH).observe(10**9, np.eye(3), NO_ROTATION, SUN_FAR)
        self.assertFalse(np.array_equal(a.quaternion_icrf_from_body_wxyz, c.quaternion_icrf_from_body_wxyz))

    def test_bad_specs_raise(self):
        for bad in (
            {"fov_deg": 0},
            {"fov_deg": 200},
            {"exposure_s": 2.0},  # longer than the 1 s frame period
            {"covariance_floor": "none"},
            {"resolution_px": (1024,)},
            {"boresight_B": (0, 0, 0)},
            {"boresight_B": (0, 1, 0), "right_hint_B": (0, 1, 0)},
            {"max_rate_rad_s": -1.0},
            {"seed": -3},
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                StarTrackerSpec(**bad)
        with self.assertRaises(ValueError):
            StarTracker(StarTrackerSpec(catalog_sha256="0" * 64), SITE, EPOCH)
        with self.assertRaises(ValueError):
            default_tracker().observe(0, np.eye(3) * 2, NO_ROTATION, SUN_FAR)
        with self.assertRaises(ValueError):
            default_tracker().observe(0.5, np.eye(3), NO_ROTATION, SUN_FAR)

    def test_terrain_horizon_uses_the_height_grid(self):
        with tempfile.TemporaryDirectory() as work:
            rille.export_scene(Path(work) / "terrain")
            from rille.portable_scene import load_bundle

            bundle = load_bundle(Path(work) / "terrain")
            terrain = TerrainHorizon(bundle)
            e, n = 2.0, 1.2
            ground = bundle.height(e, n)
            self.assertFalse(terrain.at([e, n, ground + 0.4])([0, 0, 1]))
            self.assertTrue(terrain.at([e, n, ground - 0.05])([0, 0, 1]))
            self.assertTrue(terrain.at([e, n, ground + 0.4])([0, 0, -1]))
            self.assertFalse(terrain.at([e, n, ground + 0.4])([1, 0, 0.5]))


class BsC5LoaderTests(unittest.TestCase):
    def test_load_with_hash_check(self):
        header = struct.pack("<7i", 0, 1, -3, 1, 1, 1, 32)
        rows = b"".join(
            struct.pack("<fdd2shff", i + 1, ra, dec, b"K0", mag, 0.0, 0.0)
            for i, (ra, dec, mag) in enumerate([(1.0, 0.5, 100), (2.0, -0.2, 250), (3.0, 0.1, 450)])
        )
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "bsc5.bin"
            path.write_bytes(header + rows)
            import hashlib

            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            catalog = load_bsc5(path, digest)
            np.testing.assert_allclose(catalog.vmag, [1.0, 2.5, 4.5])
            np.testing.assert_allclose(np.linalg.norm(catalog.directions_at(20.0), axis=1), 1.0)
            with self.assertRaises(ValueError):
                load_bsc5(path, "0" * 64)
            path.write_bytes(b"too short")
            with self.assertRaises(ValueError):
                load_bsc5(path)


# ---------------------------------------------------------------- ported camera and solver checks
class PortedCameraSolverTests(unittest.TestCase):
    CAM = ST16RT2_LIKE

    @staticmethod
    def sky(n=5000, seed=0):
        rng = np.random.default_rng(seed)
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        vmag = 6.5 + 2.0 * np.log10(rng.uniform(1e-3, 1.0, n))
        return d, vmag, np.arange(1, n + 1)

    def test_projection_principal_point_edge_and_behind(self):
        uv, ok = project(self.CAM, [[0, 0, 1], [math.tan(math.radians(8.0)), 0, 1], [0, 0, -1]])
        np.testing.assert_allclose(uv[0], [self.CAM.cx, self.CAM.cy], atol=1e-12)
        self.assertAlmostEqual(uv[1, 0], self.CAM.width_px - 0.5, places=9)
        np.testing.assert_array_equal(ok, [True, True, False])

    def test_mount_from_boresight_is_a_rotation(self):
        R = mount_from_boresight([-0.70710678, 0.0, 0.70710678])
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(R @ [-0.70710678, 0.0, 0.70710678], [0, 0, 1], atol=1e-8)
        with self.assertRaises(ValueError):
            mount_from_boresight([0, 1, 0], right_hint_B=[0, -1, 0])

    def test_noise_free_centroids_meet_quarter_pixel(self):
        rng = np.random.default_rng(1)
        grid = np.array([(u, v) for u in range(60, 1000, 150) for v in range(60, 1000, 150)], float)
        uv_true = grid + rng.uniform(-0.5, 0.5, grid.shape)
        d = np.column_stack(
            ((uv_true[:, 0] - self.CAM.cx) / self.CAM.fx, (uv_true[:, 1] - self.CAM.cy) / self.CAM.fy, np.ones(len(grid)))
        )
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        n = len(d)
        frame = render(self.CAM, d, np.full(n, 4.0), np.arange(n), np.eye(3), rng, noise=False)
        errors = []
        for u, v in frame.truth["uv"]:
            iu, iv = int(round(u)), int(round(v))
            patch = np.clip(frame.image_dn[iv - 4 : iv + 5, iu - 4 : iu + 5].astype(float) - np.median(frame.image_dn), 0, None)
            rows, cols = np.mgrid[iv - 4 : iv + 5, iu - 4 : iu + 5]
            centroid = np.array([(patch * cols).sum(), (patch * rows).sum()]) / patch.sum()
            errors.append(np.linalg.norm(centroid - [u, v]))
        self.assertEqual(len(errors), n)
        self.assertLess(np.percentile(errors, 95), 0.25)

    def test_solver_solves_and_fails_closed(self):
        d, vmag, number = self.sky()
        solver = StarSolver(self.CAM, d, vmag)
        rng = np.random.default_rng(42)
        errors, reasons = [], []
        for _ in range(6):  # LODESTAR's seed-42 sequence: its availability there is 11 of 12
            while True:
                q = rng.normal(size=4)
                R = quaternion_to_matrix(q[[3, 0, 1, 2]] / np.linalg.norm(q))  # xyzw -> wxyz
                if math.degrees(math.acos(np.clip(R[2, 0], -1, 1))) > 45.0:  # away from a +x Sun
                    break
            solution = solver.solve(render(self.CAM, d, vmag, number, R, rng, sun_I=SUN_FAR).image_dn)
            reasons.append(solution.reason)
            if solution.valid:
                errors.append(attitude_error_arcsec(solution.R_C_I, R))
        self.assertGreaterEqual(len(errors), 5, reasons)  # one sparse view may fail
        self.assertLess(max(errors), 60.0, errors)  # but nothing is falsely accepted
        blank = np.full((self.CAM.height_px, self.CAM.width_px), 20, dtype=np.uint16)
        self.assertEqual(solver.solve(blank).reason, "blank")
        other = StarSolver(self.CAM, *self.sky(seed=1)[:2])  # unrelated catalogue
        R = quaternion_to_matrix(rng.normal(size=4))
        frame = render(self.CAM, d, vmag, number, R, rng, sun_I=SUN_FAR)
        self.assertFalse(other.solve(frame.image_dn).valid)


# ----------------------------------------------------------------------------------- MuJoCo drive
@unittest.skipUnless(has_demo_drive(), "Requires the exact demo drive environment")
class DriveSensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._work = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        work = Path(cls._work.name)
        profiles = rille.rover_profiles(custom=True)
        profiles["profiles"]["field-rover"] = profiles["profiles"].pop("byor-survey-proxy")
        cls.bundle = work / "terrain"
        rille.export_scene(cls.bundle, profiles=profiles)
        cls.plain = rille.drive_rover(cls.bundle, "field-rover")
        cls.output = work / "streams.npz"
        cls.receipt = rille.drive_rover(
            cls.bundle,
            "field-rover",
            sensors={
                "imu": ImuSpec(window_hz=100, keep_full_rate=True),
                "star_tracker": StarTrackerSpec(rate_hz=4.0, max_rate_rad_s=1e-2),
                "site": SITE,
                "epoch_utc": EPOCH,
                "sun": {"azimuth_deg": 30.0, "elevation_deg": 1.5},
                "output": cls.output,
            },
        )
        with np.load(cls.output) as streams:
            cls.streams = {k: streams[k] for k in streams.files}

    @classmethod
    def tearDownClass(cls):
        cls._work.cleanup()

    def test_receipt_is_unchanged_apart_from_the_sensor_summary(self):
        self.assertIn("sensor_streams", self.receipt)
        self.assertNotIn("sensor_streams", self.plain)
        for key, value in self.plain.items():
            if key != "wall_s":
                self.assertEqual(self.receipt[key], value, key)
        self.assertTrue(self.receipt["passed"], self.receipt["checks"])

    def test_imu_windows_are_contiguous_integer_time(self):
        s, summary = self.streams, self.receipt["sensor_streams"]["imu"]
        self.assertEqual(summary["windows"], len(s["imu_t_start_ns"]))
        np.testing.assert_array_equal(s["imu_t_start_ns"][1:], s["imu_t_end_ns"][:-1])
        self.assertEqual(s["imu_t_end_ns"][-1], summary["windows"] * 10_000_000)
        self.assertEqual(len(s["imu_full_t_ns"]), summary["windows"] * 4 + summary["partial_window_steps_discarded"])

    def test_integrated_imu_matches_mujoco_site_velocity(self):
        """v_W(k+1) - v_W(k) = R_W<-S(k) dv_B(k) + g T, summed over the whole drive.

        Measured: per-window error <= 2.3e-4 m/s, accumulated error <= 8.5e-4 m/s at a peak
        speed of 0.45 m/s. The tolerances below are 2 mm/s accumulated, 1 mm/s per window.
        """
        s = self.streams
        R, v = s["truth_imu_start_R_W_S"], s["truth_imu_start_v_W"]
        duration_s = (s["imu_t_end_ns"] - s["imu_t_start_ns"]) * 1e-9
        predicted = np.einsum("nij,nj->ni", R, s["imu_delta_v_B"]) + np.array([0, 0, -G]) * duration_s[:, None]
        error = predicted[:-1] - np.diff(v, axis=0)  # the last window has no recorded end state
        self.assertLess(np.abs(error).max(), 1e-3)
        self.assertLess(np.linalg.norm(np.cumsum(error, axis=0), axis=1).max(), 2e-3)
        self.assertGreater(np.linalg.norm(v, axis=1).max(), 0.3)  # the rover really drove

    def test_star_tracker_refuses_motion_and_solves_when_quiet(self):
        summary = self.receipt["sensor_streams"]["star_tracker"]
        self.assertEqual(summary["attempts"], summary["measurements"] + sum(summary["refusals_by_reason"].values()))
        self.assertGreater(summary["refusals_by_reason"]["rate_gate"], 10)  # the rover is moving
        self.assertGreaterEqual(summary["measurements"], 1)
        s = self.streams
        tracker = StarTracker(StarTrackerSpec(), SITE, EPOCH)
        for k in range(summary["measurements"]):
            R_E_B = s["truth_star_R_enu_body"][k]
            est = quaternion_to_matrix(s["star_q_icrf_from_body_wxyz"][k])
            truth = tracker.true_icrf_from_body(int(s["star_t_acq_ns"][k]), R_E_B)
            self.assertLess(attitude_error_arcsec(est, truth), 30.0)
            self.assertEqual(s["star_t_delivery_ns"][k] - s["star_t_acq_ns"][k], 150_000_000)

    def test_bad_requests_raise_before_driving(self):
        base = {"output": Path(self._work.name) / "x.npz"}
        stock = Path(self._work.name) / "stock"
        rille.export_scene(stock)
        with self.assertRaises(ValueError):  # stock rovers have no imu mount
            rille.drive_rover(stock, "compact-four", sensors={**base, "imu": ImuSpec()})
        with self.assertRaises(ValueError):
            rille.drive_rover(self.bundle, "field-rover", sensors={**base})
        with self.assertRaises(ValueError):
            rille.drive_rover(self.bundle, "field-rover", sensors={**base, "star_tracker": StarTrackerSpec()})
        with self.assertRaises(ValueError):
            rille.drive_rover(self.bundle, "field-rover", sensors={"imu": ImuSpec()})
        with self.assertRaises(ValueError):
            rille.drive_rover(self.bundle, "field-rover", sensors={**base, "imu": ImuSpec(), "bogus": 1})


if __name__ == "__main__":
    unittest.main()
