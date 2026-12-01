# Setup and backend verification

The core renderer and fixture replay require only Python 3.11–3.13. The optional lockfiles use platform-specific binary wheels. GPU drivers and Isaac Sim are managed separately.

## Local environment

Choose Python 3.12 for the optional lockfiles, then create and activate a virtual environment. On Linux and macOS use `source .venv/bin/activate`. In PowerShell use `.\.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
```

After activation, execute the commands for the workload you need.

```bash
python -m pip install .
rille --example --output out/demo
rille --replay out/demo/fixture.json --output out/replay
```

Use fresh output paths. For a standalone offline core from the source checkout and a stock interpreter, use `python -I -S src/rille/companion.py` with the same options.

## Optional workloads

The lock headers list each supported platform. Use separate environments for drivers with conflicting dependencies. From the checkout, install the lock and RILLE into the same environment.

```bash
python -m pip install --only-binary=:all: --require-hashes -r locks/drive-py312.txt
python -m pip install --no-deps .
python -m pip check
rille-scene export out/scene
rille-scene run out/scene --rover compact-four --output out/drive.json
```

For the Warp renderer:

```bash
python -m pip install --only-binary=:all: --require-hashes -r locks/warp.txt
python -m pip install --no-deps .
python -m pip check
rille-render --backend cpu --repeat 3 --verify-reference --output out/warp-cpu
rille-render --backend compare --scale 2 --repeat 7 --verify-reference --output out/warp-match
```

`--backend cuda` requires a CUDA device. `compare` times Warp CPU and CUDA with the same camera cases and channels. Check the receipt for each actual device name and the parity gates. NVIDIA's `nvidia-smi` confirms device-wide activity and memory. It does not identify which part of a mixed workload used the GPU. `rille-scene run` uses MuJoCo CPU and does not use Warp.

For OpenUSD, install `locks/usd-py312.txt` with the same hash-pinned command and use `rille-scene usd out/scene --output out/usd/scene.usda --receipt out/usd/readback.json`. Open the USD with a compatible viewer and select `/World/InspectionCamera`. The exported static collision schema can be inspected separately from its preview material.
