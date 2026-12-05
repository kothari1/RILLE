"""Parity of the opt-in native (C) soil backend with the scalar Python reference."""

import importlib.util
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "benchmarks" / "fixture"
HAS_MUJOCO = (
    importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("mujoco") is not None
)


def native_available():
    if not HAS_MUJOCO:
        return False
    from rille.soil_native import NativeSoilUnavailable, load

    try:
        load()
    except NativeSoilUnavailable as error:
        print(f"native soil backend unavailable: {error}", file=sys.stderr)
        return False
    return True


NATIVE = native_available()


@unittest.skipUnless(NATIVE, "Requires MuJoCo and a C compiler for the native soil backend")
class TestNativeSoilParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rille.portable_mujoco import _parameters
        from rille.scaling.rss_cpu_scaling import load_model
        from rille.soil import SoilModel, SoilSpec

        cls.spec = SoilSpec.lunar_regolith_firm()
        cls.model, bundle, cls.target, _, _ = load_model(FIXTURE, "compact-four", soil=cls.spec)
        p = _parameters(bundle, "compact-four")
        kw = {"radius": p["wheel_radius_m"], "width": p["wheel_width_m"]}
        cls.scalar = SoilModel(cls.model, cls.spec, **kw)
        cls.native = SoilModel(cls.model, cls.spec, backend="native", **kw)
        cls.kw = kw

    def test_rejects_unknown_backend(self):
        from rille.soil import SoilModel

        with self.assertRaises(ValueError):
            SoilModel(self.model, self.spec, backend="gpu", **self.kw)

    def test_hypot_matches_cpython(self):
        from rille.soil_native import load

        lib = load()[0]
        rng = random.Random(7)
        for _ in range(20000):
            a = rng.uniform(-1, 1) * 10 ** rng.uniform(-300, 300)
            b = rng.uniform(-1, 1) * 10 ** rng.uniform(-12, 4) if rng.random() < 0.9 else 0.0
            self.assertEqual(lib.rille_soil_hypot(a, b), math.hypot(a, b), (a, b))
            self.assertEqual(lib.rille_soil_hypot(b, a), math.hypot(b, a), (b, a))

    def test_force_law_bit_identical(self):
        from rille.soil import SoilModel, SoilSpec

        rng = random.Random(3)
        specs = (self.spec, SoilSpec(), SoilSpec(contact_length_m=0.05, sinkage_exponent=0.8))
        for spec in specs:
            scalar = SoilModel(self.model, spec, **self.kw)
            native = SoilModel(self.model, spec, backend="native", **self.kw)
            for _ in range(5000):
                args = (
                    rng.uniform(0, 3000) if rng.random() < 0.95 else 1e-9,
                    rng.uniform(-1, 1) * 10 ** rng.uniform(-7, 1) if rng.random() < 0.9 else 0.0,
                    rng.uniform(-1, 1) * 10 ** rng.uniform(-7, 1),
                    rng.uniform(-1, 1) * 10 ** rng.uniform(-7, 0) if rng.random() < 0.9 else 0.0,
                )
                self.assertEqual(
                    tuple(scalar.force_law(*args)), native._native.force_law(*args), args
                )

    def test_single_world_steps_and_diagnostics_bit_identical(self):
        import mujoco as mj
        import numpy as np

        a, b = mj.MjData(self.model), mj.MjData(self.model)
        for step in range(1200):
            target = 0.0 if step < 300 else self.target * (1.0 if step < 900 else -0.5)
            a.ctrl[:] = b.ctrl[:] = target
            self.scalar.step(self.model, a)
            self.native.step(self.model, b)
            la, lb = self.scalar.last, self.native.last
            self.assertEqual(la is None, lb is None)
            if la is not None:
                for key in la:
                    np.testing.assert_array_equal(la[key], lb[key], err_msg=key)
        np.testing.assert_array_equal(a.qpos, b.qpos)
        np.testing.assert_array_equal(a.qvel, b.qvel)
        np.testing.assert_array_equal(a.xfrc_applied, b.xfrc_applied)
        # apply() alone is the same too.
        self.scalar.apply(self.model, a)
        self.native.apply(self.model, b)
        np.testing.assert_array_equal(a.xfrc_applied, b.xfrc_applied)

    def test_threaded_batch_bit_identical(self):
        import numpy as np

        from rille.scaling.rss_cpu_scaling import Batch, command_targets

        scalar = Batch(self.model, 3, 1, soil=self.scalar)
        native = Batch(self.model, 3, 3, soil=self.native)
        try:
            for action in command_targets(self.target)[:60]:
                for batch in (scalar, native):
                    batch.actions.fill(action)
                    batch.actions[1] *= 0.8
                    batch.step()
                np.testing.assert_array_equal(scalar.obs, native.obs)
            for row in range(3):
                np.testing.assert_array_equal(scalar.state(row), native.state(row))
        finally:
            native.close()


if __name__ == "__main__":
    unittest.main()
