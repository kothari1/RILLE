# Sensor models: window-integrated IMU and star tracker

`rille.sensors` adds two simulated sensors that need only NumPy. They are optional: nothing here changes a drive unless you pass `sensors=` to `drive_rover`.

| Module | What it provides |
| --- | --- |
| `rille.sensors.imu` | `ImuSpec`, `WindowedImu`: delta-velocity and delta-angle windows with coning and sculling corrections |
| `rille.sensors.star_tracker` | `StarTrackerSpec`, `StarTracker`, `AttitudeMeasurement`, `Refusal`, `TerrainHorizon`, the lunar inertial frame |
| `rille.sensors.stars` | Ported star-camera renderer, catalogues and lost-in-space solver (from the LODESTAR project, same author, MIT) |

## Frames, units and clocks

- **ENU** is the terrain and MuJoCo world frame (east, north, up, metres). **Body** is the rover root body. **Mount** is the site frame of a profile's `imu` mount. **Camera** is x right, y down, z along the boresight. **ICRF** is the J2000 inertial frame of the catalogue.
- Rotations are active: `v_dst = R_dst_src v_src`. Quaternions are `wxyz`, Hamilton, unit, like the rover mount fields.
- Time is **integer nanoseconds** on the simulation clock, accumulated from the physics step, so stamps never drift. IMU windows carry `t_start_ns` and `t_end_ns`. Star measurements carry `t_acq_ns` (exposure start) and `t_delivery_ns = t_acq_ns + exposure + processing`. Use the delivery time when you feed an estimator causally.

## Windowed IMU

`WindowedImu.add(f_B, w_B, dt)` takes MuJoCo's accelerometer (specific force, m/s²) and gyro (rad/s) once per physics step, both in the mount frame. It emits one `ImuWindow` per window with `delta_v_B` (m/s) and `delta_theta_B` (rad), both in the mount frame **at the window start**.

The integration is the first-order discrete form of Savage (1998). With `alpha = w dt`, `v = f dt`, and `A`, `V` their plain running sums:

```
delta_theta = sum(alpha) + 1/2 sum(A x alpha)                          coning
delta_v     = sum(v) + 1/2 (A_N x V_N) + 1/2 sum(A x v + V x alpha)    rotation + sculling
```

A filter propagates with `v_W += R_W<-start @ delta_v + g_W * T`. The window must be a whole number of physics steps (the drive step is 2.5 ms, so 400, 200, 100, 50 or 10 Hz all work). Noise is injected per step before integration: `accel_vrw` (m/s/√s), `gyro_arw` (rad/√s), and bias random walks `accel_bias_rw` (m/s²/√s) and `gyro_bias_rw` (rad/s/√s) with zero initial bias. Every term defaults to 0. `keep_full_rate=True` also keeps each step sample.

Limits: first order in the in-window rotation (the residual on a 0.05 rad coning motion is about 4e-4 rad, 20 times below the plain sum); no scale-factor, misalignment, saturation or quantisation; the physics step holds each sample constant. MuJoCo evaluates sensors at the start of a step, so a sample is held over `[t - dt, t]`.

## Star tracker

`StarTracker(spec, site, epoch_utc).observe(t_ns, R_enu_body, omega_B, sun_dir_enu, horizon_fn=None)` renders a star frame (PSF, shot and read noise, dark current, Sun stray light, quantisation), solves it image-only, and returns an `AttitudeMeasurement` or a `Refusal`. Refusals are checked in this order: `rate_gate` (|ω| above `max_rate_rad_s`, default 2e-3 rad/s), `sun_exclusion` (boresight within `sun_exclusion_deg`, default 34°, of the Sun), `horizon_occlusion` (boresight or any image corner blocked), then rendering gives `too_few_stars` or `no_solution` (the solver's own reason is in `detail`).

- **Measurement**: `quaternion_icrf_from_body_wxyz` and `covariance_body_rad2`, a body-frame right tangent: `R_I_B_meas = R_I_B_true exp([theta]x)`, `theta ~ N(0, covariance)`. The covariance floor defaults to `"spec"`: the solver's covariance is raised, in the Loewner order, to at least `diag(5", 5", 55")` about the camera x, y and boresight axes (5″ cross-boresight, 55″ roll), because the solver's own covariance is optimistic by 2 to 3.5 times on real skies. Use `covariance_floor="solver"` for the raw value.
- **Time**: the attitude is for the pose you supply at `t_acq_ns`. The rate gate bounds motion during the exposure to `max_rate_rad_s * exposure_s`, 200 µrad (41″) at the defaults, larger than the 5″ cross-boresight spec. Lower `max_rate_rad_s` to 2.4e-4 rad/s for 5″. The renderer does not smear stars.
- **Horizon**: `horizon_fn(direction_enu) -> bool` (True means occluded) is called on the boresight and the four image corners. `TerrainHorizon(bundle).at(position_enu_m)` builds one from a terrain bundle with `companion.trace_heightfield`. Without a function, only the flat geometric horizon is checked.
- **Lunar inertial frame**: `icrf_from_enu(site, epoch_utc, t_ns)` uses the **simplified IAU 2009 Moon orientation**: pole α0 = 269.9949°, δ0 = 66.5392°, prime meridian W = 38.3213° + 13.17635815°/day · d, with d the days from J2000 TDB (TDB taken as TT; UTC to TT uses a fixed 37 s TAI−UTC, so epochs before 2017 are refused). There are no libration terms and no pole precession, so the real orientation differs by arcminutes. Stellar aberration and the Moon's velocity are not modelled; the render and the solver share one catalogue, so the solver's accuracy is unaffected, but the absolute inertial attitude carries these biases.
- **Catalogue**: `catalog="synthetic"` (default) is the authored 80-star fixture of `companion._star_fixture()`, anchored over the zenith of the site at the epoch and inertial afterwards. It is sparse, so the default field is wide (40°, 1024 × 1024 px). For a real sky pass `catalog=<path to BSC5 binary>` (WCSTools format) and `catalog_sha256=` to verify it, and use `fov_deg=16` for an ST-16RT2-like field. RILLE never ships or downloads a catalogue.
- **Optics are assumptions**: only the Sun exclusion angle and the 16° field of the ST-16RT2 preset come from a datasheet; aperture, throughput, noise and detector are placeholders. Earth glare is not modelled. Always pass the Sun: with no stray light the dark frame defeats the solver's noise estimate.

Measured on the synthetic catalogue (default spec, six attitudes with tilts under 10°): cross-boresight error at most 6.4″, total error median 4.6″ and at most 25″, the maximum being roll about the boresight. The identity attitude gives 10.3″ total with a 5.0″ cross-boresight error.

## Streaming during a drive

`drive_rover(bundle, rover_id, sensors={...})` steps the sensors with the physics. The keys are:

| Key | Meaning |
| --- | --- |
| `imu` | `ImuSpec`. The profile needs an `imu` sensor mount (the guest template has one; stock rovers do not, so you get a `ValueError`). Name it with `imu_mount` if there are several. |
| `star_tracker` | `StarTrackerSpec`. Needs `site`, `epoch_utc` and `sun`. The boresight is in the rover body frame (default body +z); the tracker sits at the chassis top. |
| `site` | `{"lat_deg", "lon_deg"}`, selenographic degrees. |
| `epoch_utc` | UTC at simulation time zero, for example `"2026-09-01T00:00:00Z"`. |
| `sun` | `{"azimuth_deg", "elevation_deg"}`, azimuth from north toward east, in ENU. Fixed during the drive. |
| `output` | Path of the `.npz` to write (required). |

```python
from pathlib import Path

from rille import drive_rover, export_scene, rover_profiles
from rille.sensors.imu import ImuSpec
from rille.sensors.star_tracker import StarTrackerSpec

profiles = rover_profiles(custom=True)  # the guest template carries an IMU mount
scene = Path("out/sensors/terrain")
export_scene(scene, profiles=profiles)
receipt = drive_rover(
    scene,
    "byor-survey-proxy",
    sensors={
        "imu": ImuSpec(window_hz=100, accel_vrw=2e-3, gyro_arw=1e-4, seed=1),
        "star_tracker": StarTrackerSpec(rate_hz=4.0, seed=1),
        "site": {"lat_deg": -85.0, "lon_deg": 31.0},
        "epoch_utc": "2026-09-01T00:00:00Z",
        "sun": {"azimuth_deg": 30.0, "elevation_deg": 1.5},
        "output": "out/sensors/streams.npz",
    },
)
print(receipt["sensor_streams"])
```

With `sensors=None` the receipt and behaviour are unchanged. Otherwise the receipt adds `sensor_streams`: the output path, IMU window counts and discarded partial-window steps, and star attempts, measurements and refusals by reason.

The `.npz` holds `imu_t_start_ns`, `imu_t_end_ns`, `imu_delta_v_B`, `imu_delta_theta_B` (plus `imu_full_*` if requested); `star_t_acq_ns`, `star_t_delivery_ns`, `star_q_icrf_from_body_wxyz`, `star_cov_body_rad2`, `star_n_matched`, `star_refusal_t_ns`, `star_refusal_reason`; and simulator ground truth for evaluation, `truth_imu_start_*` (mount rotation and world velocity at each window start) and `truth_star_R_enu_body`. Never feed `truth_*` to an estimator.

A moving rover is refused by the default rate gate: during the authored route the body turns at 0.02 to 0.5 rad/s, and it is quiet (about 1.6e-3 rad/s) only once settled. Against MuJoCo's own site velocity, integrating the IMU windows over the whole drive agrees to better than 1 mm/s accumulated at a peak speed of 0.45 m/s.

Run `python -m unittest tests.test_sensors` for the checks.
