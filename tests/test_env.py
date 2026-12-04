"""RoverVecEnv: interface, determinism, auto-reset and backend agreement."""

import importlib.util
import os
import unittest
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).resolve().parents[1] / "benchmarks" / "fixture"
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
HAS_WARP = HAS_MUJOCO and importlib.util.find_spec("mujoco_warp") is not None


def heading_actions(env, obs):
    """A route-following controller written only against the observation."""
    yaw = np.arctan2(obs[:, 2], obs[:, 3])
    target = np.arctan2(-obs[:, 1] * env.max_cross_track, 0.65)
    gain = 2.0 * env.profile["track_half_m"] / env.profile["wheel_radius_m"]
    turn = np.clip(gain * (target - yaw) * env.nominal_rate / env.turn_rate, -1, 1)
    return np.stack([np.full(len(obs), 1 / 1.35), turn], axis=1)


@unittest.skipUnless(HAS_MUJOCO, "needs mujoco")
class TestRoverVecEnvCpu(unittest.TestCase):
    def make(self, n=4, **kw):
        from rille.env import RoverVecEnv

        env = RoverVecEnv(FIXTURE, n, backend="mujoco", workers=2, seed=3, **kw)
        self.addCleanup(env.close)
        return env

    def test_shapes_and_spaces(self):
        env = self.make()
        obs, info = env.reset()
        self.assertEqual(obs.shape, (4, env.observation_dim))
        self.assertEqual(obs.dtype, np.float32)
        self.assertEqual(env.action_dim, 2)
        obs, reward, term, trunc, info = env.step(np.zeros((4, 2)))
        self.assertEqual(reward.shape, (4,))
        self.assertEqual(term.dtype, bool)
        self.assertTrue(np.isfinite(obs).all())
        with self.assertRaises(ValueError):
            env.step(np.zeros((3, 2)))

    def test_step_before_reset_and_bad_arguments(self):
        from rille.env import RoverVecEnv, SeamTask

        env = self.make(1)
        with self.assertRaises(RuntimeError):
            env.step(np.zeros((1, 2)))
        for bad in ({"backend": "x"}, {"action_mode": "x"}, {"substeps": 0}):
            with self.assertRaises(ValueError):
                RoverVecEnv(FIXTURE, 1, **bad)
        with self.assertRaises(ValueError):
            SeamTask(max_tilt_deg=95)

    def test_seeded_reset_is_reproducible(self):
        a, b = self.make(), self.make()
        oa, _ = a.reset(seed=11)
        ob, _ = b.reset(seed=11)
        np.testing.assert_array_equal(oa, ob)
        act = np.random.default_rng(0).uniform(-1, 1, (4, 2))
        for _ in range(5):
            ra = a.step(act)
            rb = b.step(act)
        np.testing.assert_array_equal(ra[0], rb[0])
        np.testing.assert_array_equal(ra[1], rb[1])

    def test_worlds_are_independent(self):
        env = self.make(3)
        env.reset(seed=0)
        q0, _ = env.state()
        act = np.zeros((3, 2))
        act[0] = (1.0, 0.0)
        for _ in range(10):
            env.step(act)
        q1, _ = env.state()
        self.assertGreater(q1[0, 0] - q0[0, 0], 0.05)
        np.testing.assert_allclose(q1[1:, 0], q0[1:, 0], atol=0.01)

    def test_action_mapping(self):
        env = self.make(2)
        ctrl = env._controls(np.array([[1.0, 0.0], [0.5, 1.0]]))
        np.testing.assert_allclose(ctrl[0], env.max_rate)
        np.testing.assert_allclose(ctrl[1, ::2], 0.5 * env.max_rate - env.turn_rate)
        np.testing.assert_allclose(ctrl[1, 1::2], 0.5 * env.max_rate + env.turn_rate)
        wheels = self.make(2, action_mode="wheels")
        self.assertEqual(wheels.action_dim, wheels.nu)
        np.testing.assert_allclose(wheels._controls(np.full((2, wheels.nu), 2.0)), wheels.max_rate)

    def test_route_following_succeeds_and_auto_resets(self):
        from rille.env import SeamTask

        env = self.make(4, task=SeamTask(max_windows=500))
        obs, _ = env.reset(seed=1)
        finished = None
        for _ in range(500):
            obs, reward, term, trunc, info = env.step(heading_actions(env, obs))
            if term.any() or trunc.any():
                finished = (term, trunc, info, obs)
                break
        self.assertIsNotNone(finished)
        term, trunc, info, obs = finished
        done = term | trunc
        self.assertTrue(info["success"][done].all())
        final = info["final_observation"]
        self.assertTrue(np.isnan(final[~done]).all())
        self.assertLessEqual(final[done, 0].max(), 0.0)  # remaining distance <= 0 at arrival
        self.assertGreater(obs[done, 0].min(), 0.9)  # new episode starts at the route start
        self.assertGreater(info["episode_return"][done].min(), 30.0)

    def test_corridor_exit_fails(self):
        env = self.make(1)
        obs, _ = env.reset(seed=0)
        for _ in range(400):
            obs, reward, term, trunc, info = env.step(np.array([[0.8, 1.0]]))
            if term[0]:
                break
        self.assertTrue(term[0] and info["failure"][0] and not info["success"][0])
        self.assertLess(reward[0], -5.0)


@unittest.skipUnless(
    HAS_WARP and os.environ.get("RILLE_TEST_MJWARP") == "1",
    "set RILLE_TEST_MJWARP=1 with mujoco_warp installed (slow on Warp CPU)",
)
class TestRoverVecEnvWarp(unittest.TestCase):
    def test_matches_cpu_backend_early_and_lanes_identical(self):
        from rille.env import RoverVecEnv, SeamTask

        task = SeamTask(start_cross_track_m=0.0, start_yaw_rad=0.0)
        paths = {}
        for backend in ("mujoco", "mjwarp"):
            env = RoverVecEnv(FIXTURE, 2, backend=backend, task=task, workers=1, seed=0)
            env.reset()
            path = []
            for _ in range(60):
                env.step(np.tile([1 / 1.35, 0.0], (2, 1)))
                path.append(env.state()[0][:, :3])
            paths[backend] = np.array(path)
            env.close()
        error = np.linalg.norm(paths["mujoco"][:, 0] - paths["mjwarp"][:, 0], axis=1)
        self.assertLess(error.max(), 0.005)
        np.testing.assert_array_equal(paths["mjwarp"][:, 0], paths["mjwarp"][:, 1])


if __name__ == "__main__":
    unittest.main()
