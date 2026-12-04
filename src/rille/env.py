"""Batched step/reset environment for the portable rover, on MuJoCo CPU or MuJoCo Warp.

``RoverVecEnv`` exposes N independent worlds behind one array interface in the
gymnasium vector-env style (``reset`` / ``step`` returning
``obs, reward, terminated, truncated, info``). The caller supplies every action;
no controller runs inside the physics step. Both backends share the same model,
action mapping, observation, task, reset distribution and auto-reset, so one
policy and one training script work on either:

* ``backend="mujoco"``: one ``MjModel`` and N ``MjData``, stepped in a thread pool
  (MuJoCo releases the GIL inside ``mj_step``).
* ``backend="mjwarp"``: one ``mujoco_warp`` model with ``nworld = N``. On CUDA the
  substep loop is captured once as a graph. Observations are copied to the host
  each window. Contact fidelity on height fields needs the patched solver
  described in ``docs/rl-env.md``; a stock install runs but is not qualified.

The default task (:class:`SeamTask`) is the benchmark route: drive east across the
two-tile seam to ``route.end_east_m`` inside the ``route.max_cross_track_m``
corridor. Observations are built from simulator state (pose, velocity, wheel
rates). This is a privileged-state environment for control learning and
throughput work; it is not an estimator benchmark.

Everything here needs only ``numpy`` and ``mujoco`` (plus ``mujoco_warp`` and
``warp`` for that backend). There is no gymnasium dependency.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .portable_mujoco import TIMESTEP_S, _parameters, _profile_options, _xml
from .portable_scene import TerrainBundle, load_bundle

SUBSTEPS = 20  # 20 x 2.5 ms = 50 ms, the paper's 20 Hz action/observation boundary
MAX_RATE_FRACTION = 1.35  # same wheel-rate ceiling as the benchmark controllers


@dataclass(frozen=True)
class SeamTask:
    """Reach the route's end line inside the corridor.

    Reward per window: ``progress_scale * (east displacement in m)``
    ``- corridor_cost * (cross_track / max_cross_track)^2``
    ``- action_cost * |action|^2``, plus ``success_bonus`` on arrival and
    ``- failure_cost`` when the rover leaves the corridor, tips past
    ``max_tilt_deg`` or leaves the terrain. Episodes truncate after
    ``max_windows`` windows.
    """

    progress_scale: float = 10.0
    corridor_cost: float = 0.05
    action_cost: float = 0.005
    success_bonus: float = 10.0
    failure_cost: float = 10.0
    max_tilt_deg: float = 45.0
    max_windows: int = 400
    start_cross_track_m: float = 0.10  # reset: uniform lateral offset in [-x, x]
    start_yaw_rad: float = 0.15  # reset: uniform heading offset in [-x, x]

    def __post_init__(self):
        for name in ("progress_scale", "corridor_cost", "action_cost", "success_bonus",
                     "failure_cost", "start_cross_track_m", "start_yaw_rad"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0):
                raise ValueError(f"SeamTask.{name} must be finite and non-negative")
        if not 0 < self.max_tilt_deg < 90:
            raise ValueError("SeamTask.max_tilt_deg must be in (0, 90)")
        if type(self.max_windows) is not int or self.max_windows < 1:
            raise ValueError("SeamTask.max_windows must be a positive integer")


def _quat_to_mat(q):
    """(N, 4) wxyz unit quaternions -> (N, 3, 3) world-from-body rotations."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    ).reshape(-1, 3, 3)


def _quat_mul(a, b):
    """Hamilton product of (N, 4) wxyz quaternions."""
    aw, ax, ay, az = a.T
    bw, bx, by, bz = b.T
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


class _MujocoBackend:
    name = "mujoco"

    def __init__(self, model, count, workers, substeps):
        import mujoco as mj

        self._mj = mj
        self.model = model
        self.data = [mj.MjData(model) for _ in range(count)]
        self.substeps = substeps
        workers = max(1, min(workers, count))
        self._bounds = [(i * count // workers, (i + 1) * count // workers) for i in range(workers)]
        self._pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        self.version = mj.__version__

    def _advance(self, lo, hi, ctrl):
        for i in range(lo, hi):
            d = self.data[i]
            d.ctrl[:] = ctrl[i]
            self._mj.mj_step(self.model, d, nstep=self.substeps)

    def step(self, ctrl):
        if self._pool:
            for job in [self._pool.submit(self._advance, lo, hi, ctrl) for lo, hi in self._bounds]:
                job.result()
        else:
            self._advance(0, len(self.data), ctrl)

    def state(self):
        qpos = np.stack([d.qpos for d in self.data])
        qvel = np.stack([d.qvel for d in self.data])
        return qpos, qvel

    def set_state(self, rows, qpos, qvel):
        for i, q, v in zip(rows, qpos, qvel):
            d = self.data[i]
            self._mj.mj_resetData(self.model, d)
            d.qpos[:] = q
            d.qvel[:] = v
            self._mj.mj_forward(self.model, d)

    def close(self):
        if self._pool:
            self._pool.shutdown()


class _WarpBackend:
    name = "mjwarp"

    def __init__(self, model, count, substeps, device, nconmax, njmax):
        import mujoco as mj
        import mujoco_warp as mjw
        import warp as wp

        self._wp, self._mjw = wp, mjw
        self.device = wp.get_device(device)
        self.substeps = substeps
        self.version = getattr(mjw, "__version__", "unknown")
        self.solver_path = str(Path(mjw.__file__).parent)
        with wp.ScopedDevice(self.device):
            self.model = mjw.put_model(model)
            self.data = mjw.put_data(model, mj.MjData(model), nworld=count,
                                     nconmax=nconmax, njmax=njmax)
            self._ctrl = wp.zeros((count, model.nu), dtype=float)
            self._mask = wp.zeros(count, dtype=bool)
        self._count = count
        self._graph = None
        self._first = True

    def _substeps(self):
        self._wp.copy(self.data.ctrl, self._ctrl)
        for _ in range(self.substeps):
            self._mjw.step(self.model, self.data)

    def step(self, ctrl):
        wp = self._wp
        with wp.ScopedDevice(self.device):
            self._ctrl.assign(np.ascontiguousarray(ctrl, dtype=np.float32))
            if not self.device.is_cuda:
                self._substeps()
            elif self._first:
                self._substeps()  # first call compiles and loads kernels outside capture
                self._first = False
            else:
                if self._graph is None:
                    with wp.ScopedCapture() as capture:
                        self._substeps()
                    self._graph = capture.graph
                wp.capture_launch(self._graph)

    def state(self):
        return self.data.qpos.numpy().astype(np.float64), self.data.qvel.numpy().astype(np.float64)

    def overflow(self):
        flags = getattr(self.data, "overflow", None)
        return None if flags is None else flags.numpy().astype(np.int64).reshape(-1)[: self._count]

    def set_state(self, rows, qpos, qvel):
        wp = self._wp
        mask = np.zeros(self._count, dtype=bool)
        mask[rows] = True
        with wp.ScopedDevice(self.device):
            self._mask.assign(mask)
            self._mjw.reset_data(self.model, self.data, self._mask)
            all_q = self.data.qpos.numpy()
            all_v = self.data.qvel.numpy()
            all_q[rows] = qpos
            all_v[rows] = qvel
            self.data.qpos.assign(all_q.astype(np.float32))
            self.data.qvel.assign(all_v.astype(np.float32))

    def close(self):
        self._graph = None


class RoverVecEnv:
    """N independent portable-rover worlds behind a vector step/reset interface.

    Parameters
    ----------
    scene: terrain bundle directory (for example ``benchmarks/fixture``) or a loaded bundle.
    num_envs: number of worlds.
    backend: ``"mujoco"`` (CPU) or ``"mjwarp"``.
    rover: rover profile id from the bundle.
    action_mode: ``"drive_turn"`` (2 values in [-1, 1]: forward rate, turn) or
        ``"wheels"`` (one value in [-1, 1] per wheel). Both scale to
        +/- 1.35 x the profile's nominal wheel rate.
    task: a :class:`SeamTask`.
    substeps: physics steps per action window (default 20 = 50 ms).
    workers: CPU threads for the ``mujoco`` backend.
    device, nconmax, njmax: ``mjwarp`` options (Warp device; per-world contact and
        constraint buffers, default 128 / 512 as in the paper's benchmarks). Each
        ``step`` returns the solver's per-world ``OverflowType`` bitmask in
        ``info["overflow_bits"]``; nonzero rows are not qualified physics.
    seed: seed of the reset distribution.

    ``step`` auto-resets finished worlds in the same call: the returned
    observation is the first observation of the new episode and
    ``info["final_observation"]`` holds the last one of the old episode (rows of
    worlds that did not finish are NaN).
    """

    def __init__(
        self,
        scene: Path | str | TerrainBundle,
        num_envs: int = 16,
        *,
        backend: str = "mujoco",
        rover: str = "compact-four",
        action_mode: str = "drive_turn",
        task: SeamTask | None = None,
        substeps: int = SUBSTEPS,
        workers: int = 4,
        device: str | None = None,
        nconmax: int | None = None,
        njmax: int | None = None,
        seed: int | None = None,
    ):
        import mujoco as mj

        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        if type(substeps) is not int or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        if action_mode not in ("drive_turn", "wheels"):
            raise ValueError('action_mode must be "drive_turn" or "wheels"')
        self.bundle = scene if isinstance(scene, TerrainBundle) else load_bundle(Path(scene))
        self.profile = _parameters(self.bundle, rover)
        control, _ = _profile_options(self.profile)
        xml, elevations = _xml(self.bundle, self.profile)
        model = mj.MjModel.from_xml_string(xml)
        model.hfield_data[:] = elevations
        self.model = model
        self.task = task or SeamTask()
        self.num_envs = num_envs
        self.substeps = substeps
        self.action_mode = action_mode
        self.window_s = substeps * TIMESTEP_S
        route = self.bundle.manifest["route"]
        self.start_east, self.route_north = map(float, route["start_en_m"])
        self.end_east = float(route["end_east_m"])
        self.max_cross_track = float(route["max_cross_track_m"])
        self.nominal_rate = self.profile["drive_target_m_s"] / self.profile["wheel_radius_m"]
        self.max_rate = MAX_RATE_FRACTION * self.nominal_rate
        self.turn_rate = control["max_turn_fraction"] * self.max_rate
        self._wheel_dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        self.nu = model.nu
        self.action_dim = 2 if action_mode == "drive_turn" else model.nu
        self.observation_dim = 15 + model.nu
        self.action_low = -np.ones(self.action_dim, dtype=np.float32)
        self.action_high = np.ones(self.action_dim, dtype=np.float32)
        self._settled_q, self._settled_v = self._settle(mj)

        if backend == "mujoco":
            self.backend = _MujocoBackend(model, num_envs, workers, substeps)
        elif backend == "mjwarp":
            self.backend = _WarpBackend(
                model, num_envs, substeps, device,
                128 if nconmax is None else nconmax,
                512 if njmax is None else njmax,
            )
        else:
            raise ValueError('backend must be "mujoco" or "mjwarp"')
        self._rng = np.random.default_rng(seed)
        self._elapsed = np.zeros(num_envs, dtype=np.int64)
        self._prev_east = np.zeros(num_envs)
        self._prev_action = np.zeros((num_envs, 2), dtype=np.float32)
        self._episode_return = np.zeros(num_envs)
        self._needs_reset = True

    # ----------------------------------------------------------------- setup
    def _settle(self, mj, seconds=1.5):
        """Rest the rover once at the route start; resets reuse this state."""
        data = mj.MjData(self.model)
        p = self.profile
        e, n = self.start_east, self.route_north
        data.qpos[:3] = (e, n, self.bundle.height(e, n) + p["wheel_radius_m"] + 0.09)
        mj.mj_forward(self.model, data)
        mj.mj_step(self.model, data, nstep=round(seconds / TIMESTEP_S))
        data.qvel[:] = 0
        return data.qpos.copy(), data.qvel.copy()

    def _sample_starts(self, count):
        t = self.task
        dy = self._rng.uniform(-t.start_cross_track_m, t.start_cross_track_m, count)
        dyaw = self._rng.uniform(-t.start_yaw_rad, t.start_yaw_rad, count)
        q = np.repeat(self._settled_q[None], count, axis=0)
        e, n = self._settled_q[0], self._settled_q[1]
        base = self.bundle.height(e, n)
        q[:, 1] += dy
        q[:, 2] += np.array([self.bundle.height(e, n + d) - base for d in dy])
        turn = np.stack([np.cos(dyaw / 2), 0 * dyaw, 0 * dyaw, np.sin(dyaw / 2)], axis=1)
        q[:, 3:7] = _quat_mul(turn, q[:, 3:7])
        v = np.zeros((count, self.model.nv))
        return q, v

    # --------------------------------------------------------------- mapping
    def _controls(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if a.shape != (self.num_envs, self.action_dim):
            raise ValueError(f"actions must have shape ({self.num_envs}, {self.action_dim})")
        if self.action_mode == "wheels":
            return a * self.max_rate
        drive = a[:, :1] * self.max_rate
        turn = a[:, 1:2] * self.turn_rate
        ctrl = np.empty((self.num_envs, self.nu))
        ctrl[:, ::2] = drive - turn  # left wheels (benchmark ordering: left, right per axle)
        ctrl[:, 1::2] = drive + turn  # right wheels; positive turn = counter-clockwise
        return np.clip(ctrl, -self.max_rate, self.max_rate)

    def _observe(self, qpos, qvel):
        rot = _quat_to_mat(qpos[:, 3:7])
        rot_t = np.transpose(rot, (0, 2, 1))
        yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0])
        v_body = np.einsum("nij,nj->ni", rot_t, qvel[:, :3])
        gravity_body = -rot[:, 2, :]  # body-frame direction of world -z
        wheel = qvel[:, self._wheel_dofs] / self.nominal_rate
        obs = np.concatenate(
            [
                ((self.end_east - qpos[:, 0]) / (self.end_east - self.start_east))[:, None],
                ((qpos[:, 1] - self.route_north) / self.max_cross_track)[:, None],
                np.sin(yaw)[:, None],
                np.cos(yaw)[:, None],
                gravity_body,
                v_body / max(self.profile["drive_target_m_s"], 1e-9),
                qvel[:, 3:6],  # free-joint angular velocity is body-frame in MuJoCo
                wheel,
                self._prev_action,
            ],
            axis=1,
        )
        return obs.astype(np.float32), rot

    # ------------------------------------------------------------------- API
    def reset(self, *, seed: int | None = None):
        """Reset every world. Returns ``(obs, info)``."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        rows = np.arange(self.num_envs)
        q, v = self._sample_starts(self.num_envs)
        self.backend.set_state(rows, q, v)
        self._elapsed[:] = 0
        self._prev_east[:] = q[:, 0]
        self._prev_action[:] = 0
        self._episode_return[:] = 0
        self._needs_reset = False
        qpos, qvel = self.backend.state()
        obs, _ = self._observe(qpos, qvel)
        return obs, {}

    def step(self, action):
        """Advance every world one window. Returns ``obs, reward, terminated, truncated, info``."""
        if self._needs_reset:
            raise RuntimeError("Call reset() before step()")
        action = np.asarray(action, dtype=np.float32)
        self.backend.step(self._controls(action))
        clipped = np.clip(action, -1, 1)
        if self.action_mode == "drive_turn":
            self._prev_action[:] = clipped
        else:
            left, right = clipped[:, ::2].mean(1), clipped[:, 1::2].mean(1)
            self._prev_action[:] = np.stack([(left + right) / 2, (right - left) / 2], axis=1)
        qpos, qvel = self.backend.state()
        obs, rot = self._observe(qpos, qvel)
        self._elapsed += 1

        t = self.task
        east, north = qpos[:, 0], qpos[:, 1]
        cross = np.abs(north - self.route_north)
        tilt_cos = rot[:, 2, 2]
        finite = np.isfinite(qpos).all(axis=1) & np.isfinite(qvel).all(axis=1)
        b = self.bundle
        in_bounds = (
            (b.east_m[0] <= east) & (east <= b.east_m[-1])
            & (b.north_m[0] <= north) & (north <= b.north_m[-1])
        )
        success = finite & (east >= self.end_east) & (cross <= self.max_cross_track)
        failure = ~success & (
            ~finite
            | (cross > self.max_cross_track)
            | (tilt_cos < math.cos(math.radians(t.max_tilt_deg)))
            | ~in_bounds
        )
        progress = np.where(finite, east - self._prev_east, 0.0)
        reward = (
            t.progress_scale * progress
            - t.corridor_cost * np.minimum(cross / self.max_cross_track, 4.0) ** 2
            - t.action_cost * np.square(clipped).sum(axis=1)
            + t.success_bonus * success
            - t.failure_cost * failure
        )
        terminated = success | failure
        truncated = ~terminated & (self._elapsed >= t.max_windows)
        self._prev_east[:] = east
        self._episode_return += reward

        info = {"success": success.copy(), "failure": failure.copy()}
        overflow = getattr(self.backend, "overflow", lambda: None)()
        if overflow is not None and overflow.size == self.num_envs:
            info["overflow_bits"] = overflow  # mujoco_warp OverflowType bitmask per world
        done = terminated | truncated
        if done.any():
            rows = np.flatnonzero(done)
            final = np.full_like(obs, np.nan)
            final[rows] = obs[rows]
            info["final_observation"] = final
            info["episode_return"] = np.where(done, self._episode_return, np.nan)
            info["episode_length"] = np.where(done, self._elapsed, 0)
            q, v = self._sample_starts(len(rows))
            self.backend.set_state(rows, q, v)
            self._elapsed[rows] = 0
            self._prev_east[rows] = q[:, 0]
            self._prev_action[rows] = 0
            self._episode_return[rows] = 0
            qpos, qvel = self.backend.state()
            obs, _ = self._observe(qpos, qvel)
        return obs, reward.astype(np.float32), terminated, truncated, info

    def state(self):
        """Host copies of ``(qpos, qvel)``, shape ``(num_envs, nq)`` and ``(num_envs, nv)``."""
        return self.backend.state()

    def close(self):
        self.backend.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
