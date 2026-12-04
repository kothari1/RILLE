# Python API

Import RILLE from a script, notebook, or test runner. The five entry points below return JSON-compatible dictionaries. Pass strings or path objects for file and directory arguments. Importing the package and using the sealed camera fixture require only Python 3.11–3.13. Get the appropriate [environment and dependency lock](setup.md) for scene export and driving.

## Generate and verify observations

```python
from pathlib import Path

from rille import generate_example, replay_example

root = Path("out/python-observation")
fixture = generate_example(root / "original", cases=("across-seam",))
replay = replay_example(root / "original" / "fixture.json", root / "replay")
assert replay["matched_artifacts"] == len(fixture["artifacts"])
print(replay["fixture_sha256"])
```

Choose from `across-seam` and `crater-rim`, or omit `cases` to render both. Use `scale` to increase the integer resolution from 1 to 4 and `repeat` to record up to 10 repetitions. Replay takes the camera cases and resolution from the original fixture, verifies its source files, and compares exact output bytes. The run retains RGB, optical depth, validity, solar visibility, normals, and a synthetic sky fixture.

## Bring a rover and examine the drive

Use the locked `drive` environment. Start from the guest profile, keep the original ID or assign your own, and edit its parameters before exporting a fresh bundle.

```python
from pathlib import Path

from rille import drive_rover, export_scene, rover_profiles

profiles = rover_profiles(custom=True)
rover_id = "field-rover"
profiles["profiles"][rover_id] = profiles["profiles"].pop("byor-survey-proxy")
profiles["profiles"][rover_id]["body_mass_kg"] = 19.5

scene = Path("out/python-drive/terrain")
manifest = export_scene(scene, profiles=profiles)
receipt = drive_rover(scene, rover_id)
assert receipt["passed"], receipt["checks"]
assert (
    receipt["rover_profile_asset_sha256"]
    == manifest["assets"]["rover-profiles.json"]["sha256"]
)
print(receipt["trajectory_t_enu"][-1])
print(receipt["sensor_mount_readback"]["stopped"])
```

The terrain frame is east, north, up in metres. Trajectory rows are `[time_s, east_m, north_m, up_m]`. At settle and stop, the guest template reports camera pose and field of view, plus IMU acceleration in m/s² and angular rate in rad/s. A completed drive returns its failed gates in `checks` when `passed` is false. The authored route uses rigid contact and simulated local pose for control. See [rover geometry and mount fields](terrain-and-rovers.md).

| Entry point | Input and output |
| --- | --- |
| `generate_example(output, *, scale=1, cases=(), repeat=1)` | Creates the observation directory and returns the sealed `fixture.json` manifest. |
| `replay_example(manifest, output, *, repeat=1)` | Replays from an existing `fixture.json` into a separate directory and returns the `replay.json` receipt. |
| `rover_profiles(*, custom=False)` | Returns an independent, editable profile dictionary. Use `custom=True` for the guest example. |
| `export_scene(output, *, profiles=None)` | Returns the authored bundle manifest. Pass an editable dictionary, a rover profile JSON path, or omit `profiles` for stock rovers. Requires NumPy. |
| `drive_rover(bundle, rover_id, *, sensors=None)` | Runs the bundle directory and returns the drive receipt in memory. Requires the pinned MuJoCo CPU environment. Pass `sensors` to stream a window-integrated IMU and a star tracker; the receipt then gains `sensor_streams` (see [sensor models](sensors.md)). |

Use fresh output directories for repeat runs. These functions cover the authored workflows and are the supported integration surface for this release candidate. Keep the RILLE version and the schema names from your manifests with experiment results. The [benchmark runner](../benchmarks/REPRODUCE.md) uses a separate environment and timing protocol.
