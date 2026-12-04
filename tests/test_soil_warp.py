"""MJWarp soil kernel checks (opt-in: needs mujoco_warp and RILLE_TEST_MJWARP=1).

They run on Warp's CPU device so they need no GPU. ``scripts/soil_warp_check.py``
holds the full GPU validation.
"""

import importlib.util
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "benchmarks" / "fixture"
ENABLED = os.environ.get("RILLE_TEST_MJWARP") == "1"
HAS_MJWARP = all(
    importlib.util.find_spec(name) is not None
    for name in ("numpy", "mujoco", "warp", "mujoco_warp")
)
REASON = "Requires mujoco_warp and RILLE_TEST_MJWARP=1"
R, B = 0.17, 0.105


@unittest.skipUnless(ENABLED and HAS_MJWARP, REASON)
class TestSoilWarp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        import warp as wp

        sys.path.insert(0, str(ROOT / "scripts"))
        import soil_slope_sweep

        cls.np, cls.wp = np, wp
        cls.device = "cpu"
        cls.sweep = soil_slope_sweep
        cls.bundle = soil_slope_sweep.load_bundle(FIXTURE)
        cls.p = soil_slope_sweep._parameters(cls.bundle, "compact-four")

    def test_force_law_matches_numpy_reference(self):
        from rille.soil import SoilSpec, wheel_forces
        from rille.soil_warp import law_kernel, law_parameters

        np, wp = self.np, self.wp
        rng = np.random.default_rng(3)
        for spec in (SoilSpec(), SoilSpec(contact_length_m=0.08, lateral_shear_modulus_m=0.03)):
            rows = np.c_[rng.uniform(0.1, 60, 1000), rng.normal(0, 0.3, (1000, 3))]
            rows[:5, 1:] = 0.0  # rest
            rows[5:10, 2] = rows[5:10, 1]  # zero slip
            rows[10:15, 1:3] = 1e-4  # inside the slip-velocity floor
            rows = rows.astype(np.float32)
            out = wp.zeros((len(rows), 9), dtype=float, device=self.device)
            params = law_parameters(spec, R, B, 1e9).astype(np.float32)
            wp.launch(
                law_kernel,
                len(rows),
                [
                    wp.array(rows, dtype=float, device=self.device),
                    wp.array(params, dtype=float, device=self.device),
                    out,
                ],
                device=self.device,
            )
            got = out.numpy()
            x = rows.astype(float)
            f_long, f_lat, d = wheel_forces(x[:, 0], x[:, 1], x[:, 2], x[:, 3], R, B, spec)
            scale = d["capacity_n"]
            pairs = ((0, f_long), (1, f_lat), (7, d["traction_n"]), (8, d["resistance_n"]))
            for column, expected in pairs:
                self.assertLess(np.max(np.abs(got[:, column] - expected) / scale), 2e-6)
            np.testing.assert_allclose(got[:, 2], d["slip"], atol=2e-6)
            np.testing.assert_allclose(got[:, 4], d["sinkage_m"], rtol=2e-6)
            self.assertTrue(np.all(np.hypot(got[:, 7], got[:, 1]) <= got[:, 6] * (1 + 1e-6)))

    def _planar(self, slope, cross=False):
        import mujoco_warp as mjw

        from rille.soil import SoilSpec
        from rille.soil_warp import SoilWarp

        spec = SoilSpec()
        with self.wp.ScopedDevice(self.device):
            model, data = self.sweep.planar_model(self.bundle, self.p, spec, slope, cross=cross)
            m = mjw.put_model(model)
            d = mjw.put_data(model, data, nworld=2, nconmax=32, njmax=64)
            mjw.forward(m, d)
            soil = SoilWarp(model, m, d, spec, radius=R, width=B)
        return model, data, m, d, soil, spec

    def test_kernel_matches_cpu_apply_on_the_same_contacts(self):
        from rille.soil import SoilModel
        from rille.soil_warp import host_view

        np = self.np
        model, data, m, d, soil, spec = self._planar(10)
        import mujoco_warp as mjw

        target = self.p["drive_target_m_s"] / R
        with self.wp.ScopedDevice(self.device):
            d.ctrl.fill_(target)
            soil.step(300)
            mjw.forward(m, d)
            soil.apply()
            gpu = d.xfrc_applied.numpy()
        cpu = SoilModel(model, spec, radius=R, width=B)
        view = host_view(d, 0)
        cpu.apply(model, view)
        bodies = cpu.wheel_bodies
        self.assertGreater(np.abs(view.xfrc_applied[bodies, 0]).min(), 0.1)  # wheels are pulling
        np.testing.assert_allclose(gpu[0][bodies], view.xfrc_applied[bodies], atol=5e-5)
        self.assertTrue(np.array_equal(gpu[0], gpu[1]))  # identical worlds, identical forces
        self.assertEqual(soil.overflow.numpy().tolist(), [0, 0])

    def test_short_slope_run_slips_and_drifts(self):
        np = self.np
        target = self.p["drive_target_m_s"] / R
        out = {}
        for slope, cross in ((10, False), (15, True)):
            model, data, m, d, soil, _ = self._planar(slope, cross)
            with self.wp.ScopedDevice(self.device):
                d.ctrl.fill_(target)
                soil.step(1600)  # 4 s
                last = soil.last()
                qvel = d.qvel.numpy()
            self.assertTrue(np.isfinite(qvel).all())
            out[(slope, cross)] = (float(np.mean(last["slip"][0])), qvel[0])
        slip, qvel = out[(10, False)]
        self.assertGreater(slip, 0.25)  # CPU steady value at +10 deg is 0.40
        self.assertGreater(qvel[0], 0.05)  # still climbs
        _, qvel = out[(15, True)]
        self.assertLess(qvel[1], -0.02)  # slides downhill across the slope

    def test_rigid_guard(self):
        from rille.soil import SoilSpec, soil_authored
        from rille.soil_warp import require_rigid

        soil_model, _ = self.sweep.planar_model(self.bundle, self.p, SoilSpec(), 0)
        rigid_model, _ = self.sweep.planar_model(self.bundle, self.p, None, 0)
        self.assertTrue(soil_authored(soil_model))
        self.assertFalse(soil_authored(rigid_model))
        require_rigid(rigid_model)
        require_rigid(soil_model, soil=object())
        with self.assertRaises(ValueError):
            require_rigid(soil_model)


if __name__ == "__main__":
    unittest.main()
