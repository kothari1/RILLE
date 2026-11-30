# RILLE

**Reproducible Illumination and Locomotion in Lunar Environments**

RILLE is a research simulator for rover dynamics, illumination and sensor experiments. Its research atlas models the Chang’e-4 exploration area using orbital context, Yutu-2 rover stereo and flight-derived rock shapes. A portable two-tile workload measures how efficiently CPU and CUDA can advance independent rover worlds. The [terrain evidence](docs/terrain.md) and [benchmark protocol](benchmarks/README.md) describe the scope of each result.

![Portable state-only host throughput and latency against independent rover worlds](media/portable-envelope.svg)

On a 150 W RTX 5090 Laptop GPU, the matched state-only run delivered **94,538 policy transitions/s at 4,096 independent worlds**, versus **30,045/s on the workstation CPU**. Peak throughput was **117,627/s at 12,288 worlds**. The largest qualified batch was **17,920 worlds**. Native Atlas drives, offline renders and stereo workloads have their own measurements.

## Reproduce the reference calculations

Use Python 3.11 or later, with its standard library, from the repository root.

```console
python benchmarks/project.py --samples 100000000 --collection-share 0.75
python benchmarks/project.py --figure media/portable-envelope.svg
```

The calculator reads the [reference measurements](benchmarks/portable-state.csv) and estimates collection time and training wall-time sensitivity. The simulator source and example scene are pending the reviewed release extraction. See the [installation and compatibility guide](docs/setup.md) for the paths being qualified and [research examples](docs/experiments.md) for suggested workloads.

The [MIT license](LICENSE) covers the repository code. Individual scene packs and other assets carry their own provenance and terms.
