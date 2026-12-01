# Benchmarking RILLE

## Direct-light rendering

```bash
rille-render --backend compare --scale 2 --repeat 7 --verify-reference --output out/warp-match
```

See [the pinned environment instructions](setup.md). The timed unit is a resident batch of two 192 × 120 images. Synchronization and transfer to the host are included. Geometry loading and acceleration structure construction, compilation, and file output are outside the warm timing. Preserve the receipt with the sample resolution, channels, backend and parity results. Report any failed gate and keep the original receipt.

For a CPU-only comparison, use `--backend cpu`. The flag `--verify-reference` checks the requested Warp backend against the standard-library reference. Lower the scale or number of repetitions for a smoke test. Use the fixed scale and repeat count when comparing runs.

## Rigid-contact control

```bash
rille-scene export out/scene
rille-scene run out/scene --rover compact-four --output out/four.json
rille-scene run out/scene --rover survey-six --output out/six.json
```

Run both profiles on one sealed scene. Retain seam, brake, finite-state and chassis-contact checks as well as the receipt's wall time and simulation time. A drive runs a single MuJoCo CPU world. It measures scripted motion, rather than learner optimization or an autonomous navigation score.

When benchmarking additional backends, keep the route, initial state, time step, host-visible outputs and timing boundary equal. Report observed capacity, throughput peak and latency deadline as distinct results.
