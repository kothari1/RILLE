# RILLE

**Run, change, and reproduce lunar rover experiments on Ubuntu and Windows.**

RILLE (Reproducible Illumination and Locomotion in Lunar Environments) brings a runnable two-tile terrain, configurable wheeled rovers, direct solar views, and sealed replay into one Python package. The accompanying GPU benchmark asks which batches still pass contact, braking, reference trajectory, and independent reset checks at speed.

[Quickstart](#quickstart) · [Rover gallery](docs/gallery.md) · [Bring your rover](docs/terrain-and-rovers.md#bring-your-rover) · [Python API](docs/python-api.md) · [Benchmark](benchmarks/README.md) · [Atlas-039 reproduction](docs/atlas039-reproduction.md) · [Cite](CITATION.cff)

[![Replay of the four-wheel, six-wheel, and guest rovers crossing the authored tile seam](media/authored-rover-replay-preview.gif)](docs/gallery.md)

*Three separate MuJoCo CPU drives replayed from recorded pose traces. [Full-resolution poster, video, and rebuild instructions](docs/gallery.md).*

## Quickstart

Start on CPU with Python 3.12. The bootstrap creates a dedicated environment and uses uv if available, or pip. Use fresh output directories for each run.

<details open>
<summary><strong>Ubuntu and other POSIX shells</strong></summary>

```bash
git clone https://github.com/leoask2002/RILLE.git
cd RILLE
python3.12 scripts/bootstrap.py core
.venv-core/bin/python -m rille --example --output out/demo
.venv-core/bin/python -m rille --replay out/demo/fixture.json --output out/replay
```

</details>

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
git clone https://github.com/leoask2002/RILLE.git
Set-Location RILLE
py -3.12 scripts/bootstrap.py core
.\.venv-core\Scripts\python.exe -m rille --example --output out/demo
.\.venv-core\Scripts\python.exe -m rille --replay out/demo/fixture.json --output out/replay
```

</details>

Open `out/demo` for RGB, optical depth, solar visibility, sky/terrain validity, surface normals, terrain meshes and a synthetic sky fixture. `out/replay/replay.json` reports the matched artifacts. For the uv fast path and optional backends, see the [setup guide](docs/setup.md). For a source-tree run with Python 3.11–3.13, use `python -I -S src/rille/companion.py --example --output out/standalone`.

## Choose an experiment

| I want to… | Start here | Runtime |
| --- | --- | --- |
| Generate and replay the same camera case | [Quickstart](#quickstart) | Python, CPU |
| Change the camera and Sun, then compare depth and visibility | [Terrain and camera guide](docs/terrain-and-rovers.md#camera-and-sun) | Python or optional Warp CPU/CUDA |
| Drive a stock rover or port a custom wheeled rover | [Rover migration guide](docs/terrain-and-rovers.md#bring-your-rover) | MuJoCo CPU |
| Make wheels slip on regolith (opt-in soil model) | [Wheel–soil slip model](docs/soil.md) | MuJoCo CPU |
| Export an inspectable scene for another simulator | [OpenUSD setup](docs/setup.md) | OpenUSD |
| Call RILLE from my own harness | [Python API](docs/python-api.md) | Python, with the selected backend installed |
| Compare physics throughput under matched outputs | [Pinned scaling guide](benchmarks/REPRODUCE.md) | MuJoCo CPU or the qualified MJWarp CUDA configuration |
| Train a policy with my own actions (step/reset, PPO example) | [RL environment](docs/rl-env.md) | MuJoCo CPU or MJWarp CUDA |

The [setup and dependency map](docs/setup.md) covers backend locks, platform support, and how to verify the device. The [research workload guide](docs/experiments.md) gives inputs and metrics for perception, rover contact, sensor delivery, parallel rollouts, and policy tests.

![Three renders of the authored scene showing direct light, solar visibility, and valid terrain hits](docs/media/authored-scene.png)

## How fast is qualified rover physics?

At **4,096 independent rover worlds**, RILLE measured **94,538 vs 30,045 control transitions/s**, a **3.15× CUDA advantage** over stock MuJoCo CPU with equivalent host-delivered state. CUDA met the 20 Hz control deadline at **49.14 ms P95**. The same comparison favors CPU at 256 worlds.

| Measured CUDA operating point | Independent worlds | Result |
| --- | ---: | --- |
| Largest tested 50 ms P95 pass | 4,096 | 49.14 ms P95 |
| Peak sustained delivery | 12,288 | 117,627 transitions/s, about 2.35 million world physics ticks/s |
| Largest qualified batch | 17,920 | 107,468 transitions/s with 194.59 ms P95 |
| First retained capacity stop above it | 18,432 | Windows host commit guard |

<details>
<summary><strong>Throughput, latency, and crossover plot</strong></summary>

[![Stock CPU and qualified CUDA throughput and P95 latency by independent rover count](media/portable-envelope.svg)](benchmarks/README.md)

</details>

These results use one RTX 5090 Laptop with a 150 W GPU ceiling, one authored rigid-contact rover per world, 400 Hz solver ticks, and 20 Hz control output. Each transition advances 20 solver ticks. Scene construction, standalone rendering, onboard sensing, optimizer time, and native Atlas runs have separate measurement boundaries. [Reference CSV, qualification details, and sample-budget calculator](benchmarks/README.md).

## Use or extend the software

- **Fork and run.** [Setup](docs/setup.md) shows the CPU-first path and optional environments. [Repository map and contributor checks](CONTRIBUTING.md) show where to add a scene, adapter, or experiment.
- **Move a rover over.** Copy the guest profile, map chassis and wheel parameters, bind the camera or IMU, reseal the bundle, and check the drive receipt. [Runnable recipe](docs/terrain-and-rovers.md#bring-your-rover).
- **Cite and redistribute.** Use [CITATION.cff](CITATION.cff) and record the commit, lock, fixture manifest, and receipt. RILLE code, authored examples, and generated gallery assets use the [MIT license](LICENSE). The bundled upstream solver patch has its own [Apache-2.0 notice and license](benchmarks/patches/README.md).

The distributed terrain is a project-authored synthetic scene. The [terrain evidence guide](docs/terrain.md) describes the separate Chang’e-4 work and the limits of each observation.
