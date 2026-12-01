# Terrain and rover profiles

The example uses a right-handed east, north, up frame in metres. Its two 2.4 m tiles have 5 cm vertex spacing, an authored depression, and seeded relief. They share edge posts. The export embeds the file hashes, seed, units, geometry provenance and license. Meshes use OBJ. The OpenUSD adapter retains the authored mesh as static collision geometry. The MuJoCo adapter reconstructs a common rigid heightfield from the shared posts.

## Camera and Sun

The fixture contains camera and light cases in `cases.json`. Copy that file and edit the camera pose, resolution or Sun angles, then use `rille-render --cases copied-cases.json --backend cpu --output out/custom-view`. Angles are in degrees. The Sun azimuth is measured from north toward east.

| Channel | Interpretation |
| --- | --- |
| RGB PPM | Relative direct-light appearance |
| Validity PGM | Indicates a terrain hit |
| Solar-visibility PGM | Visible fraction of the sampled finite solar disk |
| Optical depth | Camera-axis distance in metres, little-endian float32 |
| Ray range | Distance along the primary camera ray in metres, little-endian float32 |
| Terrain normals | ENU components as little-endian float32 values |

The render reports zero depth and a clear validity bit for sky. The separately generated star product uses an authored star reference. The camera depth is exact within the ray model and does not estimate disparity from a stereo pair.

## Bring a rover

```bash
rille-scene profiles --custom --output out/guest.json
rille-scene export out/guest-scene --profiles out/guest.json
rille-scene run out/guest-scene --rover byor-survey-proxy --output out/guest-drive.json
```

Start with the exported profile and edit its chassis, wheel radii, spacing, mass, controller settings or sensor mounts. Use a new rover ID and pass it to `--rover`. The scene pins the profile bytes. The drive receipt contains time-stamped ENU trajectory samples, seam and braking gates, terminal speed, camera transform and field of view, and the bound accelerometer and gyro values at settle and stop. Review the rig readback before changing a profile or interpreting a sensor stream.
