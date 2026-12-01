# MuJoCo Warp heightfield patch

`recenter.patch` applies to [MuJoCo Warp commit f3a01d2](https://github.com/google-deepmind/mujoco_warp/commit/f3a01d2849fe54e2e38e610a1e2dad1b73dff548), tree `b6e1597ff46c84be0b94c4ee488592bcffcdd51a`. It modifies the upstream Apache-2.0 collision code, copyright 2025 The Newton Developers. See the [upstream license](LICENSE).

The patch retains per-prism contact witnesses and recenters the collision query around the moving geometry before translating witnesses back. Apply it in a separate upstream checkout. Use different Warp caches for unmodified and patched runs. The benchmark result is qualified on the supplied fixture and pin.

With LF checkout, the patched collision module has SHA-256 eafcff4f38478791ecb7a6555fbab18cbf01537449f754833d262bd36c8f932b.
