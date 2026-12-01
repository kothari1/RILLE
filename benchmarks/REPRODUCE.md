# Run the portable physics benchmark

The [sealed fixture](fixture/manifest.json) contains the authored two-tile terrain and compact four-wheel rover. Each independent world advances 20 physics ticks at 400 Hz per 20 Hz control interval. Compare the same packed float32 position and velocity delivery boundary. The CPU engine integrates its state in float64 and CUDA integrates in float32. Each published qualified point also passed the full settle–seam–brake route, replay and independent reset checks.

## Linux CPU smoke

On x86-64 Linux with CPython 3.12, use the same authored fixture and solver package versions with the Linux wheel hashes. These small CPU runs establish that the code and sensor path work on your host.

```bash
python3.12 scripts/bootstrap.py scaling
.venv-scaling/bin/python -m rille.scaling.rss_cpu_scaling \
  --scene benchmarks/fixture --output out/linux-cpu-smoke \
  --counts 1 4 8 --threaded-only --workers 4 --windows 12 --repeats 2
.venv-scaling/bin/python -m rille.scaling.rss_sensor_rollout \
  --backend cpu --scene benchmarks/fixture --output out/linux-stereo-smoke \
  --counts 1 --workers 1 --render-workers 1 --windows 4 --repeats 1 \
  --kernel-cache out/linux-warp-cache --screen-only
```

The sustained CUDA study below uses the Windows process and resource monitor. Replicate the published timings under that measured configuration. The Linux [render profile](../docs/setup.md#confirm-cpu-or-cuda-execution) provides an independent CUDA lighting workflow.

## Windows x86-64 setup

Use PowerShell in a fresh repository clone with Python 3.12. Use a separate scaling environment from the MuJoCo 3.3.7 demo and Warp 1.8.1 renderer. Managed Windows installations must permit the hash-pinned Warp DLLs through their approved application-control policy. The CPU-only route can also run without initializing Warp.

```powershell
py -3.12 -m venv .venv-scaling
$py = (Resolve-Path .venv-scaling/Scripts/python.exe).Path
& $py -m pip install --only-binary=:all: --require-hashes -r locks/scaling-win-py312.txt
& $py -m pip install --no-deps .
& $py -m pip check
$scene = (Resolve-Path benchmarks/fixture).Path
$out = 'out/portable'
New-Item -ItemType Directory -Force $out | Out-Null
```

Start with the short CPU route and replay check. Its receipt includes the loaded model, heightfield and manifest digests.

```powershell
& $py -m rille.scaling.rss_cpu_scaling --scene $scene --output "$out/cpu-smoke" --counts 1 4 8 --threaded-only --workers 4 --windows 12 --repeats 2
```

The sustained CPU control uses the same state payload and warm checkpoint as CUDA. Choose one count at a time, check resource headroom first, and retain the receipt. A 4,096-world point needs substantially more memory than the smoke.

```powershell
& $py -m rille.scaling.rss_rollout_guard --output "$out/cpu-4096-owner" --timeout 900 --max-disk-percent 80 -- $py -m rille.scaling.rss_gpu_rollout --backend cpu --scene $scene --output "$out/cpu-4096" --counts 4096 --workers 24 --windows 64 --repeats 6 --minimum-timed-seconds 60
```

## Qualify CUDA

The guard samples Windows system memory, commit reserve, disk, GPU memory, utilization and temperature. The measured setup was a single NVIDIA device. Use an exclusive GPU window on the device monitored as NVML index 0 and mapped to CUDA `cuda:0`. The guard logs refusals and their exit codes. Use an output volume below the 80% occupancy guard. Each run and owner output path must be fresh.

```powershell
$solver = 'out/mjwarp-recenter'
$pin = 'f3a01d2849fe54e2e38e610a1e2dad1b73dff548'
git -c core.autocrlf=false clone https://github.com/google-deepmind/mujoco_warp.git $solver
git -C $solver checkout --detach $pin
git -C $solver apply --check (Resolve-Path benchmarks/patches/recenter.patch).Path
git -C $solver apply (Resolve-Path benchmarks/patches/recenter.patch).Path
$env:PYTHONPATH = (Resolve-Path $solver).Path
$env:CUDA_VISIBLE_DEVICES = '0'
$revision = "$pin+recenter"
$cache = "$out/recenter-cache"
New-Item -ItemType Directory -Force $out | Out-Null

& $py -m rille.scaling.rss_gpu_preflight "$out/preflight-correctness.jsonl" --seconds 30 --admission-mode correctness
if ($LASTEXITCODE) { throw 'CUDA preflight refused' }

$route = @('-m', 'rille.scaling.rss_gpu_determinism', '--scene', $scene, '--kernel-cache', $cache, '--revision', $revision, '--composition')
& $py -m rille.scaling.rss_rollout_guard --gpu --output "$out/anchor-owner" --timeout 900 --max-disk-percent 80 --admission-mode correctness -- $py @route --counts 1 4 8 --output "$out/route-anchor"
if ($LASTEXITCODE) { throw 'CUDA route anchor failed' }

$episodes = @('-m', 'rille.scaling.rss_gpu_episode_audit', '--scene', $scene, '--kernel-cache', $cache, '--revision', $revision)
& $py -m rille.scaling.rss_rollout_guard --gpu --output "$out/episodes-anchor-owner" --timeout 900 --max-disk-percent 80 --admission-mode correctness -- $py @episodes --counts 1 4 8 --output "$out/episodes-anchor"
if ($LASTEXITCODE) { throw 'CUDA episode audit failed' }
```

The `correctness` mode permits ordinary desktop use for numerical qualification while keeping the thermal, memory, commit, disk and wall limits. Use the default `timed` mode for comparative timings, including the idle-device limits. Confirm the recorded device, model pin, per-lane errors, terminal speed, overflow, repeatability and peer isolation before choosing a scaling point. Build the anchor from your own hardware and repeated runs.

## Time a qualified batch

Screen powers of two at short intervals first. Add near-neighbor counts at the deadline and at the first reproducible guard. Separate short results from sustained performance. These commands use the historical 4,096-world configuration. Use smaller counts when appropriate and retain the first failed configuration.

```powershell
$count = 4096
$compact = @('--nconmax', '24', '--njmax', '96')
& $py -m rille.scaling.rss_gpu_preflight "$out/preflight-timed-$count.jsonl" --seconds 120
if ($LASTEXITCODE) { throw 'Quiet timing preflight refused' }

& $py -m rille.scaling.rss_rollout_guard --gpu --output "$out/route-owner-$count" --timeout 900 --max-disk-percent 80 -- $py @route @compact --counts $count --output "$out/route-$count" --anchor-receipt "$out/route-anchor/receipt.json" --timing --profile --timing-windows 64 --repeats 6 --minimum-timed-seconds 60
if ($LASTEXITCODE) { throw 'Timed route failed' }

& $py -m rille.scaling.rss_rollout_guard --gpu --output "$out/episodes-owner-$count" --timeout 900 --max-disk-percent 80 --admission-mode correctness -- $py @episodes @compact --counts $count --output "$out/episodes-$count"
```

A passing route and human-reviewed guard receipt are required for interpreting throughput. Report host delivery and resident results separately. Keep the sensor rate, cadence, channels and clocks explicit when using `rille.scaling.rss_sensor_rollout`, which exercises CPU physics with optional CUDA stereo raster ray processing. See the [results guide](README.md) for the retained measurements and their scope.
