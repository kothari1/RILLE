# Terrain, camera, and rover profiles

RILLE’s starter terrain uses a right-handed east, north, up frame in metres. Its two 2.4 m tiles have 5 cm vertex spacing, an authored depression, and seeded relief. The shared edge has duplicate posts that must agree. The export records file hashes, units, geometry provenance, seed, and license. The OpenUSD adapter retains the authored mesh as static collision geometry. The MuJoCo CPU adapter reconstructs a rigid heightfield from the same posts.

## Camera and Sun

Run the [CPU example](../README.md#quickstart) to create `out/demo/cases.json`. Make a copy, edit the camera pose, resolution, or Sun angles, and render it in the [Warp environment](setup.md).

```bash
rille-render --cases out/custom-cases.json --backend cpu --output out/custom-view
```

Angles are in degrees. Solar azimuth is measured clockwise from north. Keep `cases.json` with the resulting images so another user can reconstruct the camera and illumination.

| Channel | Interpretation |
| --- | --- |
| RGB PPM | Relative direct-light appearance |
| Validity PGM | Terrain-hit mask |
| Solar-visibility PGM | Visible fraction of the sampled finite solar disk |
| Optical depth | Camera-axis distance in metres, little-endian float32 |
| Ray range | Distance along the primary camera ray in metres, little-endian float32 |
| Terrain normals | ENU components, little-endian float32 |

Numerical geometry products use a validity mask and zero-valued sky samples. Optical depth is geometric ground truth within the renderer. Stereo disparity needs an additional estimator. The sky fixture is separately generated from an authored star reference.

## Bring your rover

Activate the [MuJoCo CPU environment](setup.md) and copy the guest configuration.

```bash
rille-scene profiles --custom --output out/guest.json
rille-scene export out/guest-scene --profiles out/guest.json
rille-scene run out/guest-scene --rover byor-survey-proxy --output out/guest-drive.json
```

The [guest profile source](../src/rille/data/portable-rovers-byor-example-v1.json) is a complete example. Start by running it unchanged to verify your installation. Then copy it under a new filename, rename the key inside `profiles`, map your parameters, and export to a new output directory. For a URDF, CAD model, or native simulator stage, use the source model to obtain these values and enter them in the JSON profile.

| Move from your model | RILLE field and convention |
| --- | --- |
| Chassis dimensions and mass | `chassis_half_size_m` contains half-extents in body X, Y, Z. Use `body_mass_kg` and `chassis_center_up_m` to set mass and height from the wheel-centre reference. |
| Wheel geometry and distribution | Use `wheel_radius_m`, `wheel_width_m`, `wheel_mass_kg` per wheel, and `track_half_m` from vehicle centre to wheel centre. Provide two or three ascending axle X offsets in `axles_body_x_m`. Neighbouring axles need to be more than one wheel diameter apart. |
| Drive command | Use `drive_torque_nm` and `drive_target_m_s` for the built-in skid-steer route. Tune the optional `controller` gains after validating clearance and direction. |
| Sensor location and orientation | Give each camera or IMU a unique name, a body-frame translation in metres, and a unit `quaternion_body_from_mount_wxyz`. Cameras also take `vertical_fov_deg`. The adapter has two mount slots. |

For a small verified change, copy `out/guest.json` to `out/my-rover.json`, rename `byor-survey-proxy` to `my-survey-rover`, set `body_mass_kg` to `20`, and set the forward camera’s `vertical_fov_deg` to `50`. Export and drive the new profile.

```bash
rille-scene export out/my-scene --profiles out/my-rover.json
rille-scene run out/my-scene --rover my-survey-rover --output out/my-drive.json
```

The edited example passed all gates and stopped at 17.2 mm/s. Look for `checks.seam_crossed`, `checks.braked`, and `checks.bound_sensor_mounts` in the receipt. `sensor_mount_readback.stopped` includes the measured camera FOV.

The adapter builds a box chassis with rigid wheel pairs and a fixed scripted route. This is a practical first test for four- or six-wheel skid-steer profiles. Full source-model articulation, soil deformation and mission control need an adapter suited to those experiments. [The experiment guide](experiments.md) separates those workloads from the portable drive.

Inspect the resulting JSON. A qualified drive reports `passed`, a seam crossing, chassis-contact accounting, terminal speed, and timestamped ENU trajectory samples. The guest receipt also checks the camera pose and vertical field of view and reads accelerometer and gyroscope samples at settle and stop. For continuous stereo experiments, use the [sensor benchmark](../benchmarks/REPRODUCE.md). The sealed output binds the rover profile bytes and terrain assets, so copy and re-export when tuning a profile.

Use the [Python API guide](python-api.md) to include the same workflow in an automated harness. Use the [gallery](gallery.md) for example output and a rebuildable drive visualization.
