"""Window-integrated IMU (delta-velocity / delta-angle) for an error-state filter.

The simulator calls :meth:`WindowedImu.add` once per *physics* step with the accelerometer
(specific force, m/s^2) and gyro (angular rate, rad/s) values at the IMU mount site, both
expressed in that site's frame. The class integrates them over fixed windows and emits one
record per window, so an estimator can propagate from increments instead of a single
instantaneous sample per control window.

Integration form (Savage 1998, "Strapdown Inertial Navigation Integration Algorithm Design",
first order, discrete). With ``alpha_k = w_k dt`` and ``v_k = f_k dt`` the per-step increments,
``A_k`` and ``V_k`` the plain running sums of ``alpha`` and ``v`` *before* step k, and all
quantities in the mount frame at the **start of the window**:

    delta_theta = sum(alpha_k) + 1/2 sum(A_k x alpha_k)                      (coning)
    delta_v     = sum(v_k) + 1/2 (A_N x V_N) + 1/2 sum(A_k x v_k + V_k x alpha_k)
                           (velocity rotation)           (sculling)

``delta_theta`` is the rotation vector (start frame to end frame, small-angle) and ``delta_v``
is the specific-force integral resolved in the start-of-window frame, so a filter updates
``v_W += R_W<-start (delta_v) + g_W T``. Terms beyond first order in the in-window rotation
are dropped. Noise (when enabled) is injected per step before integration, as a real sensor
would deliver it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

NS = 1_000_000_000


@dataclass(frozen=True)
class ImuSpec:
    """IMU window rate and noise. Every noise term defaults to 0 (ideal sensor).

    window_hz:      output record rate in Hz.
    accel_vrw:      accelerometer velocity random walk, m/s/sqrt(s). Per-step noise has
                    standard deviation ``accel_vrw / sqrt(dt)`` m/s^2.
    gyro_arw:       gyro angle random walk, rad/sqrt(s). Per-step noise std ``gyro_arw / sqrt(dt)`` rad/s.
    accel_bias_rw:  accelerometer bias random-walk sigma, m/s^2/sqrt(s). Bias starts at 0.
    gyro_bias_rw:   gyro bias random-walk sigma, rad/s/sqrt(s). Bias starts at 0.
    seed:           integer seed of the noise generator.
    keep_full_rate: also retain every per-step sample (t_ns of step end, f, w).
    """

    window_hz: float = 100.0
    accel_vrw: float = 0.0
    gyro_arw: float = 0.0
    accel_bias_rw: float = 0.0
    gyro_bias_rw: float = 0.0
    seed: int = 0
    keep_full_rate: bool = False

    def __post_init__(self):
        rate = self.window_hz
        if not (isinstance(rate, (int, float)) and math.isfinite(rate) and 0 < rate <= 1e6):
            raise ValueError("ImuSpec.window_hz must be a positive finite rate in Hz")
        for name in ("accel_vrw", "gyro_arw", "accel_bias_rw", "gyro_bias_rw"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value >= 0):
                raise ValueError(f"ImuSpec.{name} must be finite and non-negative")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("ImuSpec.seed must be a non-negative integer")


@dataclass(frozen=True)
class ImuWindow:
    """One integrated window. Times are integer simulation nanoseconds."""

    t_start_ns: int
    t_end_ns: int
    delta_v_B: np.ndarray  # m/s, mount frame at t_start
    delta_theta_B: np.ndarray  # rad, rotation vector t_start -> t_end, mount frame at t_start


class WindowedImu:
    """Accumulate physics-step IMU samples into coning/sculling-corrected windows."""

    def __init__(self, spec: ImuSpec, *, t0_ns: int = 0):
        if type(t0_ns) is not int:
            raise ValueError("t0_ns must be an integer number of nanoseconds")
        self.spec = spec
        self.window_ns = round(NS / spec.window_hz)
        self.windows: list[ImuWindow] = []
        self.full_rate: list[tuple[int, np.ndarray, np.ndarray]] = []
        self._rng = np.random.default_rng(spec.seed)
        self._bias_a = np.zeros(3)
        self._bias_g = np.zeros(3)
        self._t_ns = t0_ns
        self._dt_ns: int | None = None
        self._steps_per_window = 0
        self._reset(t0_ns)

    def _reset(self, t_ns):
        self._w_start = t_ns
        self._n = 0
        self._alpha = np.zeros(3)  # plain sum of w dt
        self._vel = np.zeros(3)  # plain sum of f dt
        self._coning = np.zeros(3)
        self._sculling = np.zeros(3)

    @property
    def steps_into_window(self) -> int:
        """Physics steps accumulated in the currently open window (0 right after a window closes)."""
        return self._n

    @property
    def t_ns(self) -> int:
        """Current simulation time in integer nanoseconds (end of the last step)."""
        return self._t_ns

    def add(self, f_B, w_B, dt: float) -> ImuWindow | None:
        """Add one physics step. Returns the finished window or None.

        f_B: specific force (m/s^2) and w_B: angular rate (rad/s), mount frame, over the step.
        dt: step length in seconds; it must be constant and divide the window exactly.
        """
        f = np.asarray(f_B, dtype=float)
        w = np.asarray(w_B, dtype=float)
        if f.shape != (3,) or w.shape != (3,) or not (np.isfinite(f).all() and np.isfinite(w).all()):
            raise ValueError("f_B and w_B must be finite 3-vectors")
        if not (isinstance(dt, (int, float)) and math.isfinite(dt) and dt > 0):
            raise ValueError("dt must be a positive finite number of seconds")
        dt_ns = round(dt * NS)
        if dt_ns <= 0 or abs(dt * NS - dt_ns) > 1.0:
            raise ValueError("dt must be a whole number of nanoseconds (to 1 ns)")
        if self._dt_ns is None:
            if self.window_ns % dt_ns:
                raise ValueError(
                    f"window ({self.window_ns} ns) must be a whole number of "
                    f"physics steps ({dt_ns} ns)"
                )
            self._dt_ns = dt_ns
            self._steps_per_window = self.window_ns // dt_ns
        elif dt_ns != self._dt_ns:
            raise ValueError("The IMU requires a constant physics step")
        dt = dt_ns / NS
        s = self.spec
        if s.accel_bias_rw or s.gyro_bias_rw:
            self._bias_a += s.accel_bias_rw * math.sqrt(dt) * self._rng.standard_normal(3)
            self._bias_g += s.gyro_bias_rw * math.sqrt(dt) * self._rng.standard_normal(3)
        if s.accel_vrw:
            f = f + s.accel_vrw / math.sqrt(dt) * self._rng.standard_normal(3)
        if s.gyro_arw:
            w = w + s.gyro_arw / math.sqrt(dt) * self._rng.standard_normal(3)
        f = f + self._bias_a
        w = w + self._bias_g

        alpha, vel = w * dt, f * dt
        self._coning += 0.5 * np.cross(self._alpha, alpha)
        self._sculling += 0.5 * (np.cross(self._alpha, vel) + np.cross(self._vel, alpha))
        self._alpha += alpha
        self._vel += vel
        self._n += 1
        self._t_ns += dt_ns
        if s.keep_full_rate:
            self.full_rate.append((self._t_ns, f.copy(), w.copy()))
        if self._n < self._steps_per_window:
            return None
        window = ImuWindow(
            self._w_start,
            self._t_ns,
            self._vel + 0.5 * np.cross(self._alpha, self._vel) + self._sculling,
            self._alpha + self._coning,
        )
        self.windows.append(window)
        self._reset(self._t_ns)
        return window

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Windows (and optional full-rate samples) as arrays for ``numpy.savez``."""
        out = {
            "t_start_ns": np.array([w.t_start_ns for w in self.windows], dtype=np.int64),
            "t_end_ns": np.array([w.t_end_ns for w in self.windows], dtype=np.int64),
            "delta_v_B": np.array([w.delta_v_B for w in self.windows]).reshape(-1, 3),
            "delta_theta_B": np.array([w.delta_theta_B for w in self.windows]).reshape(-1, 3),
        }
        if self.spec.keep_full_rate:
            out["full_t_ns"] = np.array([t for t, _, _ in self.full_rate], dtype=np.int64)
            out["full_f_B"] = np.array([f for _, f, _ in self.full_rate]).reshape(-1, 3)
            out["full_w_B"] = np.array([w for _, _, w in self.full_rate]).reshape(-1, 3)
        return out
