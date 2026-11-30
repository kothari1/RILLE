# Setup and compatibility

This guide distinguishes retained research runs and the standalone release qualification still to be completed. The [reference calculator and figure](../benchmarks/README.md) run from this repository using Python 3.11+ without GPU dependencies.

| Execution path | Windows research evidence | Linux research evidence | Standalone release check |
| --- | --- | --- | --- |
| Portable CPU | MuJoCo 4.0.1 state case, 24 logical CPU workers in the matched run. | Qualify the current pinned CPU scene on clean Linux. | First drive, seam, stop and selective reset. |
| Portable CUDA | MuJoCo Warp candidate, MuJoCo 4.0.1, Warp 1.15.0, toolkit 12.9, driver 610.74, laptop RTX 5090. | Qualify the same collision candidate on clean Linux. | GPU device proof, full-route parity, minimum and scaled rollout. |
| Hybrid stereo | CPU physics and CUDA rays, 96 × 60 per eye at 5 Hz, IMU 20 Hz. | Qualify the same stereo workload on clean Linux. | Separate timestamps and validity for both eyes, zero lost captures and exact replay where supported. |
| Native Atlas | Isaac Sim 5.1 with RTX, GPU PhysX and CUDA tensors on the measured setup. | Historical native research run and authored renderer receipts exist. A clean standalone Linux setup is pending. | Document standalone Isaac requirements, require an authorized Atlas pack for the real-scene lane and record a same-run sensor receipt. |
| Offline renderer | Warp CUDA and OpenUSD on Windows; the full atlas sweep used Warp 1.8.1, NumPy 2.2.6 and OpenUSD 24.11. | Authored CPU/CUDA render benchmark also ran on Linux with RTX 6000 Ada. | Reproduce both camera/Sun cases and compare validity, depth and per-eye timing. |

Use the pinned Python for each backend. The measured portable physics used Python 3.12 and the native Isaac Sim 5.1 runtime used its Python 3.11. Keep their environments distinct. Verify OS, driver, GPU and system requirements against the chosen NVIDIA release. [NVIDIA Isaac Sim 5.1 installation](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

## First drive acceptance test

1. Start the stock rover on the authored two-tile fixture and record the chosen backend and device.
2. Run fixed settle, drive and brake controls. Record a seam transition, contact outcome and final stop velocity with units.
3. Run at least two independent worlds. Reset one lane and compare the untouched lane with its solo reference.
4. Enable the sensors, record acquisition and delivery timestamps and check valid stereo, depth and IMU alignment.
5. Change one rover parameter or sensor mount. Repeat the same route and record the config, backend and expected output.

GPU tooling should report PhysX, CUDA tensor delivery, Warp/CUDA kernels and RTX rendering individually where those components exist. System GPU utilization alone cannot identify which path ran.
