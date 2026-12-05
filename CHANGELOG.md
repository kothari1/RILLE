# Changelog

## Unreleased

- Added the opt-in `rille.soil` wheel-soil slip model (Janosi-Hanamoto traction, Bekker sinkage and compaction, slip-angle lateral force) for MuJoCo CPU `run()` and `Batch`. It is off by default and rigid receipts are unchanged. See [docs/soil.md](docs/soil.md) and the slope-sweep receipt in `benchmarks/soil/`.
- Added `rille.soil_warp.SoilWarp`, the MJWarp (GPU) port of the soil model. It is a graph-capturable Warp kernel that writes `xfrc_applied` for every world. `GpuFleet` now refuses a soil-authored model, whose wheels would otherwise be frictionless. Agreement with the CPU model and 1024-world throughput are recorded in `benchmarks/soil/warp-check.json`.

- Added `SoilSpec.lunar_regolith_firm()`, a firmer lunar-regolith preset. Its values come from the literature and are not field-calibrated: cohesion and friction angle from Lunar Sourcebook Table 9.12, Bekker/Janosi moduli from the firm end of the Costes et al. (1972) LRV ranges. `rille.soil.LUNAR_REGOLITH_FIRM_SOURCES` gives a source for every parameter. Compact-four slips 4.6 % on flat ground with it, against 11.6 % on the default. The default `SoilSpec()` values are unchanged; its cited source is corrected to Lunar Sourcebook Table 9.14.
- The soil sweep now runs on MuJoCo 4.0.1 CPU. On 4.0.1 its route runs call the unchanged `run()` body, with the 3.3.7 version gate lifted by the harness. New receipts: `benchmarks/soil/slope-sweep-mujoco401.json` and `benchmarks/soil/lunar-firm-curves.json`. New scripts: `scripts/soil_calibration_curves.py` and `scripts/plot_soil_curves.py`. New plot: `docs/media/soil-slip-curves.png`. The soil `Batch` tests no longer require MuJoCo 3.3.7.

- Added an opt-in native soil backend, `SoilModel(..., backend="native")`: a C transcription of the soil step, compiled on first use and called through ctypes with the GIL released. It is bit-identical to the scalar path on MuJoCo 4.0.1. A threaded soil `Batch` now scales: 692 / 2359 / 4563 windows/s at 1 / 4 / 8 threads, against 368 / 371 / 359 for the scalar path. The scalar path stays the default. See `docs/soil.md` and `benchmarks/soil/native-scaling.json`.

## 0.1.0rc1

- Added an installable CLI for the authored two-tile scene, direct-light camera outputs, and content-hashed replay.
- Added optional Warp CPU and CUDA rendering with output parity checks.
- Added MuJoCo CPU seam drives for four-wheel, six-wheel and user-defined rover profiles.
- Added OpenUSD terrain and static collision export, citation metadata, and continuous integration.
- Added the sealed portable CPU/CUDA benchmark, pinned contact patch, route qualification and independent episode audit.
- Added the cross-platform pip or uv bootstrap and a separate Linux scaling lock.
- Added five importable Python entry points for observation generation, replay, rover profiles, scene export and a first drive.
- Added Windows and Linux CI for stock and edited guest rover workflows and portable CPU physics and stereo smoke.
- Added an authored replay gallery and migration walkthrough.
