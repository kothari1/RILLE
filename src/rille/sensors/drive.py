"""Feed the IMU and star tracker from a MuJoCo drive (used by ``portable_mujoco.run``).

Sampling semantics. ``mujoco.mj_step`` evaluates kinematics, sensors and forces at the *start* of the
step, then integrates. So after each ``mj_step`` call:

- ``sensordata`` (accelerometer, gyro) and ``site_xmat``/``cvel`` describe time ``t - dt``; the IMU
  holds them over the step ``[t - dt, t]`` and time-stamps the window ends at ``t``;
- ``qpos`` and ``qvel`` describe time ``t``; the star tracker reads the body attitude and angular
  rate from them (``qvel[3:6]`` of a free joint is the angular velocity in the body frame).

The clock is an integer nanosecond counter advanced by the physics step, so stamps never drift.
Streams are written to one ``.npz``; keys are prefixed ``imu_``, ``star_`` and ``truth_``. Truth
arrays are simulator ground truth for evaluation and must not be fed to an estimator.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np

from .imu import ImuSpec, WindowedImu
from .star_tracker import (
    REFUSAL_REASONS,
    AttitudeMeasurement,
    StarTracker,
    StarTrackerSpec,
    TerrainHorizon,
    quaternion_to_matrix,
)

KEYS = {"imu", "star_tracker", "site", "epoch_utc", "output", "imu_mount", "sun"}


def sun_direction_enu(sun: dict) -> np.ndarray:
    """Unit ENU vector from ``{'azimuth_deg' (from north toward east), 'elevation_deg'}``."""
    if not isinstance(sun, dict) or set(sun) != {"azimuth_deg", "elevation_deg"}:
        raise ValueError("sensors['sun'] must be {'azimuth_deg': ..., 'elevation_deg': ...}")
    az, el = sun["azimuth_deg"], sun["elevation_deg"]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (az, el)) or abs(el) > 90:
        raise ValueError("Sun azimuth must be finite and elevation within [-90, 90] degrees")
    az, el = math.radians(az), math.radians(el)
    return np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])


class SensorRig:
    """Validate the ``sensors`` request, step the sensors with the physics, and save the streams."""

    def __init__(self, sensors, mounts, bundle):
        if not isinstance(sensors, dict) or not sensors.keys() <= KEYS:
            raise ValueError(f"sensors must be a dict with keys from {sorted(KEYS)}")
        if "imu" not in sensors and "star_tracker" not in sensors:
            raise ValueError("sensors must request at least one of 'imu' or 'star_tracker'")
        if not isinstance(sensors.get("output"), (str, Path)):
            raise ValueError("sensors['output'] must be the path of the .npz file to write")
        self.output = Path(sensors["output"])
        self.imu_spec = sensors.get("imu")
        self.tracker_spec = sensors.get("star_tracker")
        if self.imu_spec is not None and not isinstance(self.imu_spec, ImuSpec):
            raise ValueError("sensors['imu'] must be an ImuSpec")
        if self.tracker_spec is not None and not isinstance(self.tracker_spec, StarTrackerSpec):
            raise ValueError("sensors['star_tracker'] must be a StarTrackerSpec")
        self.imu_mount = None
        if self.imu_spec is not None:
            names = [m["name"] for m in mounts if m["kind"] == "imu"]
            wanted = sensors.get("imu_mount")
            if wanted is None and len(names) == 1:
                wanted = names[0]
            if wanted not in names:
                raise ValueError(
                    "The IMU stream needs an 'imu' sensor mount in the rover profile "
                    f"(found {names or 'none'}); name it with sensors['imu_mount'] if there are several"
                )
            self.imu_mount = wanted
        self.tracker = self.horizon = self.sun_enu = None
        if self.tracker_spec is not None:
            for key in ("site", "epoch_utc", "sun"):
                if key not in sensors:
                    raise ValueError(f"A star tracker needs sensors['{key}']")
            self.tracker = StarTracker(self.tracker_spec, sensors["site"], sensors["epoch_utc"])
            self.sun_enu = sun_direction_enu(sensors["sun"])
            self.horizon = TerrainHorizon(bundle)
            self.period_ns = round(1e9 / self.tracker_spec.rate_hz)
        self.sensors = sensors

    # ----------------------------------------------------------------------------- run-time
    def bind(self, mj, model, data, dt_s, tracker_height_m):
        self.mj, self.model, self.data = mj, model, data
        self.dt_ns = round(dt_s * 1e9)
        self.t_ns = 0
        self.tracker_height_m = tracker_height_m
        self.imu = None
        if self.imu_spec is not None:
            self.imu = WindowedImu(self.imu_spec)
            self.site_id = model.site(self.imu_mount).id
            self.accel = model.sensor(f"{self.imu_mount}_accel").adr[0]
            self.gyro = model.sensor(f"{self.imu_mount}_gyro").adr[0]
            self._pending = None
            self.truth_R, self.truth_v, self.truth_t = [], [], []
        self.measurements: list[tuple[AttitudeMeasurement, np.ndarray]] = []
        self.refusals: list = []

    def _site_truth(self):
        d, mj = self.data, self.mj
        velocity = np.zeros(6)  # [angular, linear] in the world frame at the site
        mj.mj_objectVelocity(self.model, d, mj.mjtObj.mjOBJ_SITE, self.site_id, velocity, 0)
        return d.site_xmat[self.site_id].reshape(3, 3).copy(), velocity[3:].copy()

    def step(self):
        """Call once immediately after every ``mj_step``."""
        d = self.data
        if self.imu is not None:
            if self.imu.steps_into_window == 0:
                self._pending = self._site_truth()  # pre-step state = window start
            f = d.sensordata[self.accel : self.accel + 3]
            w = d.sensordata[self.gyro : self.gyro + 3]
            if self.imu.add(f, w, self.dt_ns / 1e9) is not None:
                self.truth_R.append(self._pending[0])
                self.truth_v.append(self._pending[1])
                self.truth_t.append(self.imu.windows[-1].t_start_ns)
        self.t_ns += self.dt_ns
        if self.tracker is not None and self.t_ns % self.period_ns == 0:
            R_E_B = quaternion_to_matrix(d.qpos[3:7])
            position = d.qpos[:3] + R_E_B @ np.array([0.0, 0.0, self.tracker_height_m])
            result = self.tracker.observe(
                self.t_ns,
                R_E_B,
                d.qvel[3:6].copy(),
                self.sun_enu,
                self.horizon.at(position),
            )
            if isinstance(result, AttitudeMeasurement):
                self.measurements.append((result, R_E_B))
            else:
                self.refusals.append(result)

    # ----------------------------------------------------------------------------- output
    def finish(self) -> dict:
        arrays = {}
        summary = {"output": str(self.output)}
        if self.imu is not None:
            arrays |= {f"imu_{k}": v for k, v in self.imu.to_arrays().items()}
            arrays["truth_imu_start_R_W_S"] = np.array(self.truth_R).reshape(-1, 3, 3)
            arrays["truth_imu_start_v_W"] = np.array(self.truth_v).reshape(-1, 3)
            arrays["truth_imu_start_t_ns"] = np.array(self.truth_t, dtype=np.int64)
            n = len(self.imu.windows)
            summary["imu"] = {
                "mount": self.imu_mount,
                "frame": f"mount site frame of '{self.imu_mount}' at the window start",
                "window_hz": self.imu_spec.window_hz,
                "window_ns": self.imu.window_ns,
                "windows": n,
                "partial_window_steps_discarded": self.imu.steps_into_window,
                "first_t_start_ns": self.imu.windows[0].t_start_ns if n else None,
                "last_t_end_ns": self.imu.windows[-1].t_end_ns if n else None,
            }
        if self.tracker is not None:
            m = self.measurements
            arrays["star_t_acq_ns"] = np.array([a.t_acq_ns for a, _ in m], dtype=np.int64)
            arrays["star_t_delivery_ns"] = np.array([a.t_delivery_ns for a, _ in m], dtype=np.int64)
            arrays["star_q_icrf_from_body_wxyz"] = np.array(
                [a.quaternion_icrf_from_body_wxyz for a, _ in m]
            ).reshape(-1, 4)
            arrays["star_cov_body_rad2"] = np.array([a.covariance_body_rad2 for a, _ in m]).reshape(
                -1, 3, 3
            )
            arrays["star_n_matched"] = np.array([a.n_matched for a, _ in m], dtype=np.int64)
            arrays["truth_star_R_enu_body"] = np.array([R for _, R in m]).reshape(-1, 3, 3)
            arrays["star_refusal_t_ns"] = np.array([r.t_acq_ns for r in self.refusals], dtype=np.int64)
            arrays["star_refusal_reason"] = np.array([r.reason for r in self.refusals], dtype="U24")
            counts = Counter(r.reason for r in self.refusals)
            summary["star_tracker"] = {
                "attempts": len(m) + len(self.refusals),
                "measurements": len(m),
                "refusals_by_reason": {k: counts.get(k, 0) for k in REFUSAL_REASONS},
                "covariance_floor": self.tracker_spec.covariance_floor,
                "covariance_frame": "body right tangent, rad^2",
            }
        self.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(self.output, **arrays)
        return summary
