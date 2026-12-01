# RILLE

**Reproducible Illumination and Locomotion in Lunar Environments**

RILLE is a lunar rover simulation toolkit for generating terrain and camera data, reproducing sealed scenes, and testing rover profiles under rigid contact. Start with two authored terrain tiles, a depression, relief clasts, and a shared seam. The same scene runs from stock Python and can be exported to MuJoCo or OpenUSD. An optional NVIDIA Warp backend runs the direct-light renderer on CPU or CUDA.

![Three outputs from the authored seam view showing direct light, solar visibility, and valid terrain hits.](docs/media/authored-scene.png)

[Rover replay gallery](docs/gallery.md) shows the stock four- and six-wheel rovers and an editable guest rover crossing the same authored tile edge.

## Get the first observation

Use Python 3.11–3.13. Run from a clone, preferably in a virtual environment.

```bash
git clone https://github.com/leoask2002/RILLE.git
cd RILLE

python -m pip install .
rille --example --output out/demo
rille --replay out/demo/fixture.json --output out/replay
```

For a checkout with stock Python and no installation, run `python -I -S src/rille/companion.py --example --output out/demo`. Use a fresh directory for each run. The example writes RGB, optical depth, validity and solar-visibility masks, surface normals, terrain meshes, and a content-hashed fixture. The replay validates the original artifacts and reproduces them using the sealed inputs.

## Choose a workflow

| Task | Entry point | Runtime |
| --- | --- | --- |
| Generate and replay the example | `rille --example`, `rille --replay` | Stock Python |
| Test camera and Sun settings or compare renderers | `rille-render --backend compare` | Warp CPU and CUDA |
| Drive a four- or six-wheel rover across the seam | `rille-scene export`, `rille-scene run` | MuJoCo CPU |
| Try a custom rover with camera and IMU mounts | `rille-scene profiles --custom` | Python and MuJoCo CPU for the drive |
| Export inspectable visual and collision geometry | `rille-scene usd` | OpenUSD |

See [setup and backend verification](docs/setup.md), [terrain and rover profiles](docs/terrain-and-rovers.md), and [benchmarking](docs/benchmarks.md). The examples use an original synthetic scene. Its rigid-contact drive exercises the simulator and uses simulated local pose for control. The portable renderer models direct solar light. Its depth is a geometric render channel.

## Explore the benchmark evidence

The [portable scaling reference](benchmarks/README.md) includes matched host-delivered CPU/CUDA results, a throughput and latency figure, and a stock-Python calculator for collection-time estimates. The [terrain evidence](docs/terrain.md) and [research workloads](docs/experiments.md) describe the atlas and validation scope. Run the [pinned CPU/CUDA physics benchmark](benchmarks/REPRODUCE.md) or the smaller [standalone scene and lighting checks](docs/benchmarks.md).

## Use RILLE in research

Cite the software using [CITATION.cff](CITATION.cff) and include the RILLE commit, dependency lock, fixture manifest, and backend receipt in your results. The included code and generated example use the [MIT license](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) for reproducible issue reports and changes.
