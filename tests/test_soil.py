"""Unit and integration checks for the opt-in wheel-soil slip model."""

import hashlib
import importlib.util
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "benchmarks" / "fixture"
HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_MUJOCO = HAS_NUMPY and importlib.util.find_spec("mujoco") is not None


def pinned_mujoco() -> bool:
    if not HAS_MUJOCO:
        return False
    import mujoco

    return mujoco.__version__ == "3.3.7"


if HAS_NUMPY:
    import numpy as np

    from rille.soil import (
        LUNAR_REGOLITH_FIRM_SOURCES,
        SoilSpec,
        _ScalarSoil,
        shear_fraction,
        sinkage,
        slip_ratio,
        wheel_forces,
    )

R, B, N = 0.17, 0.105, 14.6  # compact-four wheel radius, width and static load on the Moon


@unittest.skipUnless(HAS_NUMPY, "Requires numpy")
class TestSoilForceModel(unittest.TestCase):
    def setUp(self):
        self.spec = SoilSpec()

    def forces(self, omega_r, v_x, v_y=0.0, normal=N, spec=None):
        return wheel_forces(normal, omega_r, v_x, v_y, R, B, spec or self.spec)

    def test_spec_validation(self):
        for bad in (
            {"cohesion_pa": -1.0},
            {"friction_angle_deg": 0.0},
            {"friction_angle_deg": 80.0},
            {"shear_modulus_m": 0.0},
            {"shear_modulus_m": float("nan")},
            {"sinkage_exponent": 3.0},
            {"k_phi_n_per_m_n2": float("inf")},
            {"slip_velocity_floor_m_s": 0.0},
            {"max_sinkage_fraction": 1.5},
            {"contact_length_m": -0.1},
            {"max_load_factor": True},
            {"name": ""},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SoilSpec(**bad)
        with self.assertRaises(Exception):
            SoilSpec().cohesion_pa = 1.0  # frozen
        self.assertEqual(SoilSpec().lateral_modulus_m, SoilSpec().shear_modulus_m)

    def test_firm_preset_is_sourced_and_inside_published_ranges(self):
        firm = SoilSpec.lunar_regolith_firm()
        self.assertEqual(firm.name, "lunar-regolith-firm-lit")
        self.assertIn("not field-calibrated", LUNAR_REGOLITH_FIRM_SOURCES["status"])
        physical = (
            "cohesion_pa",
            "friction_angle_deg",
            "shear_modulus_m",
            "sinkage_exponent",
            "k_c_n_per_m_n1",
            "k_phi_n_per_m_n2",
        )
        for key in physical:
            self.assertIn(key, LUNAR_REGOLITH_FIRM_SOURCES)
        # Lunar Sourcebook Table 9.12 (0-15 cm) and the Costes et al. (1972) LRV ranges.
        self.assertTrue(440 <= firm.cohesion_pa <= 620)
        self.assertTrue(41 <= firm.friction_angle_deg <= 43)
        self.assertTrue(0.0102 <= firm.shear_modulus_m <= 0.0254)
        self.assertTrue(0 <= firm.k_c_n_per_m_n1 <= 2800)
        self.assertEqual((firm.sinkage_exponent, firm.k_phi_n_per_m_n2), (1.0, 820000.0))
        self.assertEqual(SoilSpec.lunar_regolith_firm(cohesion_pa=440.0).cohesion_pa, 440.0)
        self.assertEqual(SoilSpec().name, "lunar-soil-simulant-wong2008")  # default unchanged
        # Firmer soil mobilises the same traction at lower slip.
        f_default = self.forces(0.24, 0.24 * 0.95)[2]["traction_n"]
        f_firm = self.forces(0.24, 0.24 * 0.95, spec=firm)[2]["traction_n"]
        self.assertGreater(float(f_firm), float(f_default))

    def test_zero_slip_gives_zero_traction(self):
        _, f_lat, details = self.forces(0.24, 0.24)
        self.assertEqual(float(details["slip"]), 0.0)
        self.assertEqual(float(details["traction_n"]), 0.0)
        self.assertEqual(float(f_lat), 0.0)
        self.assertLess(float(details["resistance_n"]), 0.0)  # rolling still resists motion

    def test_driving_and_braking_are_antisymmetric(self):
        self.assertAlmostEqual(float(slip_ratio(0.3, 0.2, 0.05)), 1 / 3)
        self.assertAlmostEqual(float(slip_ratio(0.2, 0.3, 0.05)), -1 / 3)
        drive = self.forces(0.3, 0.2)[2]["traction_n"]
        brake = self.forces(0.2, 0.3)[2]["traction_n"]
        self.assertGreater(float(drive), 0)
        self.assertAlmostEqual(float(drive), -float(brake))
        self.assertAlmostEqual(float(self.forces(-0.3, -0.2)[2]["traction_n"]), -float(drive))
        lat_pos = self.forces(0.24, 0.24, 0.05)[1]
        lat_neg = self.forces(0.24, 0.24, -0.05)[1]
        self.assertLess(float(lat_pos), 0)  # lateral force opposes lateral sliding
        self.assertAlmostEqual(float(lat_pos), -float(lat_neg))

    def test_traction_saturates_monotonically(self):
        slips = np.linspace(0, 1, 101)
        _, _, details = self.forces(np.full_like(slips, 0.24), 0.24 * (1 - slips))
        traction = details["traction_n"]
        self.assertTrue(np.all(np.diff(traction) > 0))
        self.assertTrue(np.all(traction <= float(details["capacity_n"])))
        self.assertGreater(traction[-1], 0.5 * float(details["capacity_n"]))
        x = np.array([1e-3, 1.0, 50.0])
        np.testing.assert_allclose(shear_fraction(x, 1.0, 1.0)[0], 5e-4, rtol=1e-3)
        self.assertGreater(float(shear_fraction(50.0, 1.0, 1.0)), 0.97)

    def test_friction_ellipse_caps_combined_force(self):
        _, f_lat, details = self.forces(0.3, 0.0, 0.3)
        self.assertLessEqual(
            math.hypot(float(details["traction_n"]), float(f_lat)),
            float(details["capacity_n"]) * (1 + 1e-12),
        )

    def test_sinkage_monotonic_and_clipped(self):
        loads = np.linspace(0, 200, 50)
        z = sinkage(loads, R, B, self.spec)
        self.assertEqual(z[0], 0.0)
        self.assertTrue(np.all(np.diff(z) > 0))
        self.assertLessEqual(float(sinkage(1e9, R, B, self.spec)), 0.5 * R)
        f_long, f_lat, _ = self.forces(0.3, 0.1, 0.1, normal=0.0)
        self.assertEqual((float(f_long), float(f_lat)), (0.0, 0.0))

    def test_scalar_hot_path_matches_numpy_reference(self):
        rng = np.random.default_rng(7)
        for spec in (self.spec, SoilSpec(contact_length_m=0.08, lateral_shear_modulus_m=0.03)):
            law = _ScalarSoil(spec, R, B)
            for _ in range(300):
                normal = float(rng.uniform(0.1, 80))
                omega_r, v_x, v_y = rng.normal(0, 0.3, 3)
                f_long, f_lat, d = wheel_forces(normal, omega_r, v_x, v_y, R, B, spec)
                out = law(normal, omega_r, v_x, v_y)
                np.testing.assert_allclose(out[:2], [f_long, f_lat], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(out[2], d["slip"], rtol=1e-12, atol=1e-15)


@unittest.skipUnless(HAS_NUMPY, "Requires numpy")
class TestDefaultOffAuthoring(unittest.TestCase):
    def test_rigid_mjcf_bytes_unchanged(self):
        from rille.portable_mujoco import _parameters, _profile_options, _xml
        from rille.portable_scene import load_bundle

        bundle = load_bundle(FIXTURE)
        expected = {
            "compact-four": "f375dd7e37df71cb22ba8fee2cf13a8982618a6643d1511f458490edd04c5246",
            "survey-six": "421659e9a1b3446dd4a6bfb38c62efd165af7be19a04207fbf4b70bf773751ad",
        }
        for rover, digest in expected.items():
            p = _parameters(bundle, rover)
            mounts = _profile_options(p)[1]
            for xml in (_xml(bundle, p, mounts)[0], _xml(bundle, p, mounts, None)[0]):
                self.assertEqual(hashlib.sha256(xml.encode()).hexdigest(), digest)
            soil_xml = _xml(bundle, p, mounts, SoilSpec())[0]
            self.assertEqual(soil_xml.count('condim="1"'), len(p["axles_body_x_m"]) * 2)


@unittest.skipUnless(HAS_MUJOCO, "Requires MuJoCo")
class TestSoilIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        import soil_slope_sweep

        cls.sweep = soil_slope_sweep
        cls.bundle = soil_slope_sweep.load_bundle(FIXTURE)
        cls.p = soil_slope_sweep._parameters(cls.bundle, "compact-four")

    def test_soil_model_refuses_rigid_authoring(self):
        from rille.soil import SoilModel

        model, _ = self.sweep.planar_model(self.bundle, self.p, None, 0)
        with self.assertRaises(ValueError):
            SoilModel(model, SoilSpec(), radius=R, width=B)

    def test_slope_slip_and_cross_slope_drift(self):
        drive = self.sweep.drive
        rigid = drive(self.bundle, self.p, None, 10, drive_s=5.0)
        flat = drive(self.bundle, self.p, SoilSpec(), 0, drive_s=5.0)
        slope = drive(self.bundle, self.p, SoilSpec(), 10, drive_s=5.0)
        self.assertLess(abs(rigid["steady_slip_ratio"]), 0.02)
        self.assertGreater(flat["steady_slip_ratio"], 0.02)
        self.assertGreater(slope["steady_slip_ratio"], flat["steady_slip_ratio"] + 0.1)
        self.assertGreater(slope["steady_v_x_m_s"], 0.05)  # still climbs at 10 degrees
        # Steady climb: drawbar pull balances the slope's gravity component.
        self.assertAlmostEqual(slope["drawbar_pull_over_weight"], math.sin(math.radians(10)), 2)
        cross = drive(self.bundle, self.p, SoilSpec(), 15, cross=True, drive_s=5.0)
        self.assertLess(cross["steady_v_y_m_s"], -0.02)  # slides downhill: NHC violated

    def test_firm_preset_slips_less_and_monotonically(self):
        drive, firm = self.sweep.drive, SoilSpec.lunar_regolith_firm()
        slips = [drive(self.bundle, self.p, firm, s, drive_s=5.0)["steady_slip_ratio"] for s in (0, 5, 10)]
        default_flat = drive(self.bundle, self.p, SoilSpec(), 0, drive_s=5.0)["steady_slip_ratio"]
        self.assertTrue(0.02 < slips[0] < default_flat)
        self.assertTrue(slips[0] < slips[1] < slips[2])

    def test_batch_with_soil_on_installed_mujoco(self):
        # Batch/load_model carry no version pin, so this exercises soil on MuJoCo 4.x too.
        from rille.scaling.rss_cpu_scaling import Batch, load_model
        from rille.soil import SoilModel

        spec = SoilSpec.lunar_regolith_firm()
        model, _, target, _, _ = load_model(FIXTURE, "compact-four", soil=spec)
        soil = SoilModel(model, spec, radius=R, width=B)
        batch = Batch(model, 2, 1, soil=soil)
        start = batch.obs.copy()
        for action in [0.0] * 10 + [target] * 40:
            batch.actions.fill(action)
            batch.step()
        self.assertTrue(np.isfinite(batch.obs).all())
        self.assertTrue(np.array_equal(batch.obs[0], batch.obs[1]))
        self.assertGreater(batch.obs[0, 0] - model.qpos0[0], 0.05)  # drove east
        self.assertIsNotNone(soil.last)
        self.assertFalse(np.array_equal(start, batch.obs))

    @unittest.skipUnless(pinned_mujoco(), "Requires the exact demo drive environment")
    def test_run_without_soil_is_bit_identical(self):
        from rille.portable_mujoco import run

        default = run(self.bundle, "compact-four")
        explicit = run(self.bundle, "compact-four", soil=None)
        for receipt in (default, explicit):
            receipt.pop("wall_s")
        self.assertEqual(default, explicit)
        self.assertNotIn("soil", default)

    def test_batch_without_soil_is_bit_identical(self):
        # No version pin: Batch/load_model compare soil=None with the default on any MuJoCo.
        from rille.scaling.rss_cpu_scaling import Batch, load_model

        model, _, target, _, pins = load_model(FIXTURE, "compact-four")
        self.assertEqual(
            pins["mjcf_sha256"], load_model(FIXTURE, "compact-four", soil=None)[4]["mjcf_sha256"]
        )
        plain, explicit = Batch(model, 1, 1), Batch(model, 1, 1, soil=None)
        for batch in (plain, explicit):
            batch.actions.fill(target)
            for _ in range(10):
                batch.step()
        self.assertTrue(np.array_equal(plain.obs, explicit.obs))


if __name__ == "__main__":
    unittest.main()
