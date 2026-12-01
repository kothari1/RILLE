# Benchmark reference and interpretation

The portable reference uses one compact four-wheel rover per independent authored two-tile environment, rigid wheel contact, a scripted settle–drive–brake route, 400 Hz physics and 20 Hz policy actions. A transition is one rover advancing one policy interval and delivering its packed float32 position and velocity to the host. One transition advances 20 physics substeps. The timed region repeats a warm mid-drive checkpoint. Qualification covers the full 310-window fixed route, contact/trajectory tolerances, replay and independent reset.

The workstation used an Intel Core Ultra 9 285HX with 24 logical CPUs, 63.42 GiB RAM and RTX 5090 Laptop GPU (24,463 MiB reported), Windows Balanced at 150 W GPU ceiling, NVIDIA driver 610.74, CUDA toolkit 12.9, MuJoCo 4.0.1 and Warp 1.15.0. CPU engine arithmetic was float64 and CUDA arithmetic was float32. The corrected CUDA route measured 9.30 mm worst per-lane P95 trajectory difference against CPU for this fixture.

[Reference rows](portable-state.csv) include both CPU/CUDA crossover brackets, the 50 ms latency boundary, the highest throughput, the largest qualified batch and a host-commit guard failure. Their timing boundary is host delivery. Stereo output, native Isaac and offline render timings describe other workloads.

The released [authored companion](../docs/benchmarks.md) supports the CPU rover and Warp lighting quickstarts. The benchmark projection below consumes archived scaling measurements. For a new performance claim, compare against the same state delivery and qualification boundary.

[Run the pinned CPU and GPU physics benchmark](REPRODUCE.md) with the same sealed fixture, route and control boundary.

## Projections

`python benchmarks/project.py --samples 100000000 --collection-share 0.75`

For a fixed sample count N and collection rate R, collection time is N/R. At 100M transitions the matched projection is 55.47 min on CPU and 17.63 min on CUDA. The separately measured CUDA peak projects 14.17 min. The peak was sustained in a 60.18 s measurement. These projections keep scene, actions and payload fixed and exclude reset mixes, optimizer work, evaluation, logging and extended-run effects.

Let f be the fraction of baseline wall time spent collecting and S the measured 3.14655× paired ratio. Holding the number of samples and other time costs fixed gives a sequential wall-time sensitivity of 1 / ((1 − f) + f / S). At f = 0.75 the model gives 2.05×. If a different simulator needs a different number of samples, give each arm its own N. A pipelined collector and learner can instead be constrained by the slower stage or policy lag. A convergence or accuracy comparison needs observed learning curves on a matched task.
