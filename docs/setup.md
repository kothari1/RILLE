# Setup and backend verification

Start with [the public project](https://github.com/leoask2002/RILLE). RILLE runs from a clone or an installed wheel. The base package needs Python 3.11–3.13 and uses the standard library. The locked simulation extras target Windows and Linux on x86-64 with CPython 3.12. Create a separate environment per workload.

## Install from a clean clone

Ubuntu 24.04 and other Linux distributions with Python 3.12:

```bash
git clone https://github.com/leoask2002/RILLE.git
cd RILLE
python3.12 scripts/bootstrap.py core
.venv-core/bin/python -m rille --example --output out/demo
.venv-core/bin/python -m rille --replay out/demo/fixture.json --output out/replay
```

Windows PowerShell with Python 3.12:

```powershell
git clone https://github.com/leoask2002/RILLE.git
Set-Location RILLE
py -3.12 scripts/bootstrap.py core
.\.venv-core\Scripts\python.exe -m rille --example --output out/demo
.\.venv-core\Scripts\python.exe -m rille --replay out/demo/fixture.json --output out/replay
```

The bootstrap uses [uv](https://docs.astral.sh/uv/getting-started/installation/) when available and pip otherwise. Choose `--installer pip` or `--installer uv` to select it explicitly. If you already use uv, `uv run --no-project --python 3.12 python scripts/bootstrap.py drive --installer uv` selects Python and installs the drive workload. The script creates `.venv-<profile>`, verifies the selected dependency lock and runs `pip check`. Pass `--venv path` to choose a new location. Output commands throughout the repository use fresh output directories.

For a direct standard-library run from a clone, `python -I -S src/rille/companion.py --example --output out/standalone` writes the same authored products without package installation. A pip install from a reviewed GitHub revision also works for the base package. See the [repository releases](https://github.com/leoask2002/RILLE/releases) or pin a full commit when using the package in a paper.

## Choose a workload

| Profile | Pinned runtime | Use it for |
| --- | --- | --- |
| `core` | Standard library | Sealed terrain, first observations, direct-light reference, sky and replay |
| `drive` | MuJoCo 3.3.7 and NumPy 2.2.6 | CPU dynamics and a first pass with a custom rover |
| `render` | Warp 1.8.1 and NumPy 2.2.6 | CPU/CUDA direct-light rendering and parity probes |
| `usd` | OpenUSD 24.11 and NumPy 2.2.6 | Visual and static collision inspection in USD |
| `scaling` | MuJoCo Core 4.0.1, MJWarp 4.0.1, Warp 1.15.0 and NumPy 2.2.6 | Portable CPU route and CPU stereo smoke on Windows/Linux. Guarded CUDA study commands reproduce the Windows configuration. |

Drive and scaling use different MuJoCo packages. Keep them in separate environments. The [lock directory](../locks/) records the exact supported wheels. The [benchmark setup](../benchmarks/REPRODUCE.md) includes the solver patch, guard configuration, version checks and exact study commands. The [Python API guide](python-api.md) is the starting point for integration into your own scripts.

After installing `drive`, activate its environment using `source .venv-drive/bin/activate` on Linux or `.\.venv-drive\Scripts\Activate.ps1` in PowerShell, or invoke its executable by full path.

```bash
rille-scene export out/scene
rille-scene run out/scene --rover compact-four --output out/drive.json
```

For a new rover and camera/IMU rig, see the [profile and migration guide](terrain-and-rovers.md). For OpenUSD, use `rille-scene usd out/scene --output out/usd/scene.usda --receipt out/usd/readback.json` in the USD environment. The inspection camera is `/World/InspectionCamera`.

## Confirm CPU or CUDA execution

Activate the `render` environment to check the direct-light backend.

```bash
rille-render --backend cpu --repeat 3 --verify-reference --output out/warp-cpu
rille-render --backend compare --scale 2 --repeat 7 --verify-reference --output out/warp-match
```

`compare` uses the same camera settings and output channels on both backends. Read the receipt for the selected device, validity, RGB, depth and solar visibility. `--backend cuda` requires an NVIDIA CUDA device with a supported driver and fails if CUDA is unavailable. `nvidia-smi` reports device-level activity. The renderer receipt identifies the backend actually selected. The MuJoCo drive CLI uses CPU physics.

The bootstrap manages Python packages inside its new environment. Install NVIDIA drivers and any OpenGL system libraries through your platform's normal setup. Managed Windows installations may need approval for the pinned Warp DLLs. CPU scene generation, replay and the basic drive remain useful on machines without CUDA.
