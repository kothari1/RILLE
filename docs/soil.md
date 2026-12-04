# Wheel–soil slip model (opt-in, v1)

By default RILLE rovers roll on rigid MuJoCo contact with friction 0.85, which gives well under 1 % slip on any slope the rover can climb. That is fine for contact and throughput benchmarks, but it makes every no-slip assumption (for example a non-holonomic constraint in an estimator) true by construction. `rille.soil` is an opt-in terramechanics contact model so slip-aware navigation and estimation claims can be tested against a rover that actually slips.

It is **off by default**. Without a `SoilSpec`, the authored MJCF, every receipt, and every benchmark are byte-identical to the rigid model (`tests/test_soil.py` pins the MJCF digests and compares receipts).

## Use it

```python
from rille import drive_rover
from rille.soil import SoilSpec

receipt = drive_rover("benchmarks/fixture", "compact-four", soil=SoilSpec())
print(receipt["soil"]["drive_mean_slip"], receipt["checks"])
```

For batched 20 Hz stepping, author the model with soil and give `Batch` a `SoilModel`:

```python
from rille.scaling.rss_cpu_scaling import Batch, load_model
from rille.soil import SoilModel, SoilSpec

spec = SoilSpec()
model, bundle, target, _, _ = load_model(path, "compact-four", soil=spec)
soil = SoilModel(model, spec, radius=0.17, width=0.105)  # the profile's wheel radius and width
batch = Batch(model, 64, 4, soil=soil)
```

A model authored with soil has frictionless (`condim="1"`) wheels. Step it only through `SoilModel.step`, `run(..., soil=...)`, `Batch(..., soil=...)` or, on MJWarp, `SoilWarp` (below). Stepped any other way, its wheels have no traction. The repository's MJWarp rollout (`GpuFleet`) refuses such a model (`rille.soil_warp.require_rigid`).

## What it computes

MuJoCo still resolves wheel–terrain contact, but only the **normal** force: wheel geoms get `condim="1"` and `priority="1"` so they take over the contact parameters. The chassis is unchanged. Before every 2.5 ms physics step, `SoilModel.apply` does the following for each wheel:

1. Reads the wheel–terrain contacts of the previous step. It sums their normal forces (`efc_force`) and forms the force-weighted contact point and terrain normal.
2. Builds the contact frame. Rolling direction = wheel axis × normal. Lateral = normal × rolling.
3. Takes the hub velocity and wheel spin `ω` from `cvel` and evaluates the force law below.
4. Writes the force, and its moment about the wheel centre, into `data.xfrc_applied` at the contact point.

| Term | Model |
| --- | --- |
| Slip ratio | `s = (ωr − v_x) / max(|ωr|, |v_x|, v_floor)` in [−1, 1]: positive driving, negative braking |
| Sinkage | Bekker rigid wheel `z = [3W / ((3−n)(k_c + b k_φ)√(2r))]^(2/(2n+1))`, clipped at `0.5 r` |
| Contact length | Chord `L = √(2 r z)` (or `contact_length_m`) |
| Shear capacity | Mohr–Coulomb `F_max = b L c + W tan φ` |
| Traction | Janosi–Hanamoto averaged over the patch: `F_x = F_max [1 − K/(sL) (1 − e^(−sL/K))]` |
| Lateral | Same law with `tan β = v_y / max(|v_x|, v_floor)` and `K_y` |
| Combination | Friction-ellipse (circle) cap `|F| ≤ F_max` |
| Rolling resistance | Bekker compaction `R_c = (k_c + b k_φ) z^(n+1)/(n+1)`, opposing `v_x` (scaled by `v_x / v_floor` near rest) |

Slope dependence is not added by hand. The MuJoCo normal load already carries `cos θ` and load transfer. The downslope gravity component can only be resisted by the soil force. In the steady uphill sweep, drawbar pull over weight reproduces `sin θ` to three decimals.

### Default parameters and where they come from

| Field | Default | Source / status |
| --- | --- | --- |
| `cohesion_pa` | 170 Pa | Lunar soil simulant (LSS), Wong, *Theory of Ground Vehicles* (2008) terrain table, after Bekker / Costes et al. (NASA TR R-401, 1972) |
| `friction_angle_deg` | 35° | Same LSS row. The Lunar Sourcebook (Carrier et al. 1991, ch. 9) gives in-situ ranges of roughly c 0.1–1 kPa and φ 30–50° |
| `shear_modulus_m` (K) | 1.8 cm | LRV / lunar-simulant value commonly quoted with the above. **Assumption** for this rover |
| `lateral_shear_modulus_m` | = K | **Assumption** |
| `sinkage_exponent` (n) | 1 | LSS row |
| `k_c_n_per_m_n1` | 1.4 kN/m² | LSS row |
| `k_phi_n_per_m_n2` | 820 kN/m³ | LSS row |
| `slip_velocity_floor_m_s` | 0.05 m/s | Numerical regularisation, not physics |
| `max_load_factor` | 4 | Numerical guard: the load the soil sees is capped at 4× the static per-wheel load |

Treat every value as uncertain by about a factor of two for real regolith at a real site. None was fitted to a RILLE rover. The script also runs a firmer **sensitivity** case, `c = 520 Pa, φ = 42°`, close to the Sourcebook's typical intercrater top-layer values. Check that table before citing these numbers.

## Validation (`scripts/soil_slope_sweep.py`)

```bash
python scripts/soil_slope_sweep.py --output benchmarks/soil/slope-sweep.json
```

The planar runs use a flat plane under lunar gravity tilted by the slope angle, which is exact for a plane. Each run is a 1.5 s settle, then 20 s at the profile drive target with a heading-hold skid controller. Steady values are means over the second half of the drive. The committed receipt is [`benchmarks/soil/slope-sweep.json`](../benchmarks/soil/slope-sweep.json): compact-four, MuJoCo 3.3.7, Windows CPU.

| Slope (+ = uphill) | Rigid slip | Soil slip | Soil v_x (m/s) | Firm-soil slip |
| ---: | ---: | ---: | ---: | ---: |
| −20° | −0.2 % | −37.9 % | 0.431 | |
| −15° | −0.1 % | −21.3 % | 0.331 | |
| −10° | −0.1 % | −8.7 % | 0.278 | |
| −5° | 0.0 % | +1.4 % | 0.243 | |
| 0° | 0.0 % | +11.6 % | 0.211 | +8.1 % |
| +5° | 0.0 % | +24.0 % | 0.176 | +16.1 % |
| +10° | 0.1 % | +39.8 % | 0.135 | +25.6 % |
| +15° | 0.1 % | +61.4 % | 0.084 | +37.2 % |
| +20° | 0.2 % | +83.1 % | 0.036 | +52.1 % |

Slip rises monotonically with slope and the rover still makes net progress at 20°. Flat-ground slip is about 12 %, higher than the "few percent" often quoted for large rovers. On flat ground, Bekker compaction resistance for this small, light, narrow wheel is about 10 % of weight (sinkage about 6 mm), and the short contact patch (`L/K ≈ 2.4`) needs a large slip to mobilise that much traction. A wider or larger wheel, or firmer soil, lowers it. Downhill, the velocity actuator brakes, and slip becomes negative and grows with slope.

**Cross-slope.** Heading hold along +x on a cross-slope that falls toward the rover's right:

| Cross-slope | Rigid v_y (m/s) | Soil v_y (m/s) | Soil v_y / v_x | Mean slip angle |
| ---: | ---: | ---: | ---: | ---: |
| 10° | −0.0002 | −0.047 | 0.22 | −12.5° |
| 15° | −0.0003 | −0.080 | 0.38 | −20.8° |
| 20° | −0.0004 | −0.127 | 0.60 | −30.9° |

With soil, the lateral velocity is far from zero, and a non-holonomic constraint is violated by tens of percent of forward speed. These angles are probably on the high side, because v1 has no sidewall or bulldozing resistance (see limitations).

**Timestep.** Halving the physics step reaches the same steady slip (difference about 1e-14) at 0° and 15°. A steady state is an equilibrium, so this mainly shows that the explicit coupling settles stably at both steps. It does not show that transients converge.

**Sealed fixture route (`run()`, unchanged controller and checks).** This is new physics, so the rigid reference metrics are not expected to match.

| Rover | Contact | Passed | End east (m) | Max cross-track (m) | Stop speed (m/s) | Mean drive slip |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| compact-four | rigid | yes | 3.90 | 0.090 | 0.0011 | |
| compact-four | soil (LSS) | **no**: left the corridor | 3.05 | 0.250 | 0.023 | 0.23 |
| compact-four | firm sensitivity | yes (23.7 of 24 s) | 3.90 | 0.074 | 0.014 | 0.21 |
| survey-six | rigid | yes | 3.90 | 0.050 | 0.0014 | |
| survey-six | soil (LSS) | **no**: left the corridor | 3.02 | 0.250 | 0.014 | 0.19 |
| survey-six | firm sensitivity | **no**: left the corridor | 3.07 | 0.250 | 0.018 | 0.14 |

On the default loose soil, both rovers slide sideways off the corridor on the authored depression's flank. Local cross-slopes there reach roughly 25–30°, close to φ = 35°. The yaw-only route controller has no slip compensation. This is the behaviour the model exists to expose, not a numerical failure. The `Batch` path with soil, at 20 Hz × 20 substeps on the same fixture, stays finite, crosses the seam, brakes below 0.03 m/s, and replays identically across worlds.

**Cost.** The per-step Python hot path costs about 75 µs against about 17 µs for `mj_step`. A planar soil drive takes about 4× the wall time of a rigid one. The fixture `run()` takes about 1.8–1.9×, because ray checks and per-step contact bookkeeping dominate there.

## MJWarp (GPU): `rille.soil_warp`

`SoilWarp` runs the same force law on device for every world of an MJWarp batch. Launch `apply()` before each `mujoco_warp.step`:

```python
import mujoco as mj
import mujoco_warp as mjw
from rille.scaling.rss_cpu_scaling import load_model
from rille.soil import SoilSpec
from rille.soil_warp import SoilWarp

spec = SoilSpec()
model, _, target, _, _ = load_model(path, "compact-four", soil=spec)
m = mjw.put_model(model)
d = mjw.put_data(model, mj.MjData(model), nworld=1024, nconmax=128, njmax=512)
soil = SoilWarp(model, m, d, spec, radius=0.17, width=0.105)
soil.step(20)  # or: soil.apply(); mjw.step(m, d), e.g. inside wp.ScopedCapture
```

Each call launches two kernels and does no host synchronisation, so `apply()` can sit inside a captured CUDA graph next to `mjw.step`. The first kernel visits the contact buffer and keeps the wheel–terrain contacts that have a constraint row and positive `efc.force`. It gives each one a slot in a (world, wheel) list. The second kernel runs per (world, wheel). It sums the force-weighted point and terrain-oriented normal, exactly as `SoilModel.apply` does, and applies the 4× load cap, the tread-share weighting and the force law. It then writes the force and moment into `xfrc_applied`. The normal force is `d.efc.force[world, contact.efc_address[c, 0]]`, the single constraint row of a `condim=1` contact, which is the same quantity the CPU code reads. The spin axis comes from `xquat`, because this MJWarp has no `xmat`. The slots are summed in a canonical order (contact position, then force), so the atomic slot assignment cannot change the float32 result, and identical worlds get bit-identical forces. `soil.details` holds the per-wheel diagnostics on device, and `soil.last()` copies them to the host. `soil.overflow` latches when a wheel has more than 16 loaded contacts; none of the runs below set it. `GpuFleet` refuses a soil-authored model (`require_rigid`), so the RSS rollout scripts cannot silently run frictionless wheels.

**Measured agreement** (`scripts/soil_warp_check.py`, receipt [`benchmarks/soil/warp-check.json`](../benchmarks/soil/warp-check.json): MuJoCo 4.0.1, mujoco-warp 4.0.1 with the recentering heightfield patch, Warp 1.15, RTX 5070 Ti laptop GPU):

- *Single step, same contacts.* The test uses 16 CPU-driven states: planar +10°, cross-slope 15° (two contacts per wheel), and the fixture heightfield (one or two contacts per wheel). The kernel output is compared with `SoilModel.apply` evaluated in float64 on the identical MJWarp contact set and state. The worst force error is 1.3e-5 N, or 5.7e-6 of the largest wheel force; the worst torque error is 2.1e-6 N·m. Against CPU MuJoCo's own contacts and solver, the force differs by about 1e-4 N on planes. On the heightfield it differs by up to 0.16 N, because the normal loads differ by up to 0.9 N there.
- *Planar sweep* (20 s drive, means over the second half). MJWarp and CPU agree to float32 level. The committed MuJoCo 3.3.7 receipt and a MuJoCo 4.0.1 CPU rerun agree with each other to 3e-13.

| Slope | MJWarp slip | CPU slip | MJWarp v_x (m/s) | MJWarp v_y (m/s) | CPU v_y (m/s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| −10° | −0.08740 | −0.08740 | 0.27790 | 0.0000 | 0.0000 |
| 0° | +0.11647 | +0.11647 | 0.21129 | 0.0000 | 0.0000 |
| +10° | +0.39791 | +0.39791 | 0.13528 | 0.0000 | 0.0000 |
| +20° | +0.83061 | +0.83061 | 0.03568 | 0.0000 | 0.0000 |
| cross 10° | +0.11601 | +0.11601 | 0.21141 | −0.04695 | −0.04695 |
| cross 15° | +0.11539 | +0.11539 | 0.21157 | −0.08023 | −0.08023 |

  The largest slip difference is 2.4e-6, the largest v_x difference 9e-7 m/s, and the largest v_y difference 6e-8 m/s. Drawbar pull over weight is again `sin θ` (0.1736 at 10°, 0.3420 at 20°).
- *1024 worlds on the fixture route* (20 Hz × 20 substeps, 310 windows, graph-captured, `nconmax=128`, `njmax=512`):

| Contact | Determinism | Physics steps/s | Lanes bit-identical | MJWarp overflow worlds | Worlds > 1 m/s | Lane-0 end east (m) |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| rigid | ALL | 4.04e5 | yes | 0 | 0 | 3.372 |
| soil | ALL | 4.60e5 | yes | 0 | 0 | 2.823 |
| rigid | NONE | 8.45e5 | no (expected) | 2 | 2 | 3.368 |
| soil | NONE | 9.40e5 | no (expected) | 2 | 0 | 2.824 |

  All runs stayed finite, and the soil overflow flag stayed 0. **Soil is not slower than rigid on the GPU; it is about 1.1× faster.** The two kernels cost little, and `condim=1` wheel contacts give the solver one row instead of three or four. The CPU `SoilModel` drives the same schedule to 2.821 m east, against 2.823 m for MJWarp lane 0.

**Limits of the GPU port.**

- Arithmetic is float32. Agreement is at float32 level, not bit-identical to the CPU.
- Use a determinism mode (`ALL`) when lanes must replay. In `NONE` mode, worlds diverge from atomic ordering, and a few of 1024 worlds tumble on the heightfield (rigid and soil alike). Across three soil `NONE` runs, 0, 1 and 3 worlds exceeded 1 m/s; across three rigid runs, 0, 0 and 2 did. One soil outlier was replayed and logged per step. MJWarp reported a single wheel normal force of 1–23 kN, while the soil force stayed within its cap (≤ 52 N). The outliers come from the heightfield contact, not the soil kernel, but soil does not prevent them.
- The kernel needs the previous step's contacts in `Data`. After `put_data` or a reset with the rover in contact, run `mjw.forward` once before the first `apply()`, as the CPU path does with `mj_forward`.
- More than 16 loaded contacts on one wheel drop the extras and set `soil.overflow`.
- Every number above was measured with the recentering-patched MJWarp first on the path (the receipt records the module path). Heightfield runs on stock MJWarp were not measured.

## Limitations and scope

- **GPU port is float32 and has its own limits.** See the MJWarp section above.
- **Explicit coupling with a one-step lag.** Forces use the previous step's contacts and state. The slip-velocity floor keeps this stable, but braking on a slope **creeps** slowly instead of holding statically. The fixture stop speeds of 0.014–0.023 m/s versus about 0.001 m/s rigid come from this. Near rest, rolling resistance fades as `v_x / v_floor`.
- **No terrain deformation.** Sinkage is a force-model quantity only. The wheel is still collided against the undeformed heightfield. There is no rut memory, multi-pass effect, slip-sinkage, or bulldozing, and no grousers.
- **Lateral model is simple.** Shear displacement is `x tan β` with the longitudinal c and φ and no sidewall force, so lateral slip on cross-slopes is probably overestimated.
- **Guards.** A per-wheel load cap (`max_load_factor`) and a tread-share weighting (no traction from a pure sidewall contact) prevent single-step contact spikes from becoming explicit launch impulses. These are numerical safeguards.
- **Not validated against rover data.** The sweep checks monotonic slip, sign symmetry, timestep convergence, and steady-state force balance. It is not compared with measured LRV, MER, or test-bed slip curves for this rover. Quote the numbers as model outputs with the listed parameters.

## Sources

- M. G. Bekker, *Introduction to Terrain-Vehicle Systems*, University of Michigan Press, 1969.
- Z. Janosi and B. Hanamoto, "The analytical determination of drawbar pull as a function of slip for tracked vehicles in deformable soils," Proc. 1st ISTVS, 1961.
- J. Y. Wong and A. R. Reece, "Prediction of rigid wheel performance based on the analysis of soil–wheel stresses," *J. Terramechanics* 4(1), 1967.
- J. Y. Wong, *Theory of Ground Vehicles*, 4th ed., Wiley, 2008.
- N. C. Costes, J. E. Farmer, E. B. George, *Mobility Performance of the Lunar Roving Vehicle: Terrestrial Studies – Apollo 15 Results*, NASA TR R-401, 1972.
- W. D. Carrier III, G. R. Olhoeft, W. Mendell, "Physical properties of the lunar surface," ch. 9 in *Lunar Sourcebook*, Cambridge University Press, 1991.
- G. Ishigami, A. Miwa, K. Nagatani, K. Yoshida, "Terramechanics-based model for steering maneuver of planetary exploration rovers on loose soil," *J. Field Robotics* 24(3), 2007.
