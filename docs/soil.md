# Wheel–soil slip model (opt-in, v1)

By default RILLE rovers roll on rigid MuJoCo contact with friction 0.85, which gives well under 1 % slip on any slope the rover can climb. That is fine for contact and throughput benchmarks, but it makes every no-slip assumption (for example a non-holonomic constraint in an estimator) true by construction. `rille.soil` is an opt-in terramechanics contact model so slip-aware navigation and estimation claims can be tested against a rover that actually slips.

It is **off by default**. Without a `SoilSpec`, the authored MJCF, every receipt, and every benchmark are byte-identical to the rigid model (`tests/test_soil.py` pins the MJCF digests and compares receipts).

## Use it

```python
from rille import drive_rover
from rille.soil import SoilSpec

receipt = drive_rover("benchmarks/fixture", "compact-four", soil=SoilSpec())
print(receipt["soil"]["drive_mean_slip"], receipt["checks"])

firm = SoilSpec.lunar_regolith_firm()  # firmer literature preset, see below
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

### Parameter sets and where they come from

There are two named sets. `SoilSpec()` (the default) is unchanged. `SoilSpec.lunar_regolith_firm()` is a firmer preset. Both are **literature values, not field-calibrated**. Neither was fitted to a RILLE rover or a site. `rille.soil.LUNAR_REGOLITH_FIRM_SOURCES` carries the per-parameter citations in code.

| Field | Default `SoilSpec()` | Source | `lunar_regolith_firm()` | Source |
| --- | ---: | --- | ---: | --- |
| `cohesion_pa` | 170 Pa | Lunar Sourcebook ch. 9 (Carrier, Olhoeft & Mendell 1991), Table 9.14, p. 529: c_b = 0.017 N/cm² (after Costes et al. 1972) | 520 Pa | Lunar Sourcebook Table 9.12, p. 510: recommended typical in-situ value, 0–15 cm, intercrater (range 0.44–0.62 kPa) |
| `friction_angle_deg` | 35° | Table 9.14, p. 529: φ_b | 42° | Table 9.12, p. 510, 0–15 cm (range 41–43°) |
| `shear_modulus_m` (K) | 1.8 cm | Table 9.14, p. 529. Costes et al. give 1.78 cm; the Sourcebook footnotes a unit-conversion error in Mitchell et al. (1973a, 1974) | 1.02 cm | Lower bound of the LRV design range K = 1.78 ± 0.76 cm (Costes, Farmer & George 1972, NASA TR R-401, as tabulated in Carrier 2006 §2; Boeing soil type C1) |
| `sinkage_exponent` (n) | 1 | Table 9.14 | 1 | Same; fixed at 1 for every LRV soil type (Carrier 2006 §2) |
| `k_c_n_per_m_n1` | 1.4 kN/m² | Table 9.14: 0.14 N/cm² | 2.8 kN/m² | Upper bound of the Costes et al. range 0–0.28 N/cm² (Carrier 2006 §2, soil types C and C1) |
| `k_phi_n_per_m_n2` | 820 kN/m³ | Table 9.14: 0.82 N/cm³ | 820 kN/m³ | Same for every LRV soil type |
| `lateral_shear_modulus_m` | = K | **Assumption** | = K | **Assumption** |
| `slip_velocity_floor_m_s` | 0.05 m/s | Numerical regularisation, not physics | 0.05 m/s | Same |
| `max_load_factor` | 4 | Numerical guard: the soil sees at most 4× the static per-wheel load | 4 | Same |

The default is the LRV design median, Boeing "soil type B". Costes et al. and Mitchell et al. judged it the best match to Apollo 15 LRV performance (Carrier 2006 §4). The same section notes that all 38 analysed soil sets predicted LRV performance reasonably, because the LRV's low ground pressure made it nearly independent of soil type. That match is therefore a weak constraint. Earlier versions of this page credited the default to Wong's *Theory of Ground Vehicles* terrain table. The values are the Lunar Sourcebook Table 9.14 set. The Wong row was not re-checked against the book.

**Caveats of the firm preset.**

- It mixes two kinds of data. Cohesion and friction angle are in-situ Mohr–Coulomb strength from Apollo and Lunokhod penetrometer and soil-mechanics data (Table 9.12). The Bekker and Janosi moduli are LRV-era design values based mostly on Surveyor (Costes et al. 1972). Table 9.14's own wheel–soil c_b and φ_b (0.17 kPa, 35°) are lower than the in-situ values.
- K drives flat-ground slip (see the next section), and it sits at its published **lower bound**. The preset is the firm end of the literature, not a best estimate.
- Costes et al. (1972, TR R-401) and Wong's book were not read directly. The Costes ranges and the Boeing soil types come from Carrier (2006), which tabulates them. Tables 9.12–9.14 were read from the Lunar Sourcebook PDF.

**Default choice.** `SoilSpec()` stays the Table 9.14 set, for two reasons. It is the one published set that was compared with Apollo 15 rover performance. Changing it would also silently change every soil-on receipt here and the MJWarp agreement check. Paper 3 wants a few percent slip on flat ground. It should pass `SoilSpec.lunar_regolith_firm()` explicitly and report it as the firm end of the literature range.

### What sets flat-ground slip

On flat ground, the drive must mobilise traction equal to Bekker compaction resistance. Compact-four has r = 0.17 m, b = 0.105 m and about 14.6 N per wheel. Sinkage is about 6 mm, and compaction resistance is about 10 % of weight for **both** sets, because k_c is a small part of k_c + b·k_φ. The contact chord is only `L = √(2rz) ≈ 4.5 cm`.

In the small-slip limit, the Janosi law mobilises a fraction of about `sL / 2K`. That gives `s ≈ 2K (R/W) / (L tan φ)`. Flat slip therefore scales with K and with compaction resistance, and only weakly with c and φ. Measured on compact-four at 0° (MuJoCo 4.0.1, [`lunar-firm-curves.json`](../benchmarks/soil/lunar-firm-curves.json)):

| Variant | Flat slip |
| --- | ---: |
| Default (Table 9.14) | 11.6 % |
| Default with k_c = 2.8 kN/m² | 11.6 % |
| Default with Table 9.12 c, φ (the old "firm sensitivity" case) | 8.1 % |
| Default with K = 1.02 cm | 6.6 % |
| Boeing soil type C1 as published (c 0.35 kPa, φ 39°, K 1.02 cm, k_c 2.8 kN/m²) | 5.3 % |
| `lunar_regolith_firm()` with K = 1.78 cm | 8.0 % |
| **`lunar_regolith_firm()`** | **4.6 %** |

Within published ranges, flat slip goes no lower than about 4.6 % (compact-four) and 6.9 % (survey-six, r = 0.11 m). The Lunar Sourcebook reports measured LRV wheel slip of 2–3 % (p. 526). That was for an 82 cm × 23 cm wire-mesh wheel carrying a much larger load.

To reach 2–3 % with this small, narrow rigid wheel, K would have to fall below about 0.65 cm, under the published 1.02 cm lower bound. The alternative is lower compaction resistance: a wider or larger wheel, or a contact model with less sinkage. Neither change was made here, and no value was pushed outside the literature.

## Validation (`scripts/soil_slope_sweep.py`)

```bash
python scripts/soil_slope_sweep.py --output benchmarks/soil/slope-sweep.json
```

The planar runs use a flat plane under lunar gravity tilted by the slope angle, which is exact for a plane. Each run is a 1.5 s settle, then 20 s at the profile drive target with a heading-hold skid controller. Steady values are means over the second half of the drive. The committed receipt is [`benchmarks/soil/slope-sweep.json`](../benchmarks/soil/slope-sweep.json): compact-four, MuJoCo 3.3.7, Windows CPU. The same script on MuJoCo 4.0.1 CPU wrote [`slope-sweep-mujoco401.json`](../benchmarks/soil/slope-sweep-mujoco401.json). Every planar slip, v_x and v_y agrees with 3.3.7 to 3e-9, so the table below holds for both versions. Route results on 4.0.1 are below.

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

Slip rises monotonically with slope, and the rover still makes net progress at 20°. Flat-ground slip is about 12 %, higher than the "few percent" often quoted for large rovers. "What sets flat-ground slip" above explains why. Downhill, the velocity actuator brakes, and slip becomes negative and grows with slope.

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

**MuJoCo 4.0.1 route.** `run()` refuses any MuJoCo except its 3.3.7 lock. On 4.0.1 the harness (`route_run`) calls the unchanged `run()` body and lifts only that version gate. Each receipt row records this in `route_engine`. The controller, gains and checks are untouched. Results match 3.3.7 except for **survey-six rigid**, which fails `chassis_clear` on 4.0.1 and passes on 3.3.7. That is a rigid-contact difference between MuJoCo versions, not a soil effect.

**Cost.** The per-step Python hot path costs about 75 µs against about 17 µs for `mj_step`. A planar soil drive takes about 4× the wall time of a rigid one. The fixture `run()` takes about 1.8–1.9×, because ray checks and per-step contact bookkeeping dominate there.

## Firm preset: curves and fixture (`scripts/soil_calibration_curves.py`)

```bash
python scripts/soil_calibration_curves.py --output benchmarks/soil/lunar-firm-curves.json
python scripts/plot_soil_curves.py benchmarks/soil/lunar-firm-curves.json docs/media/soil-slip-curves.png
```

The receipt is [`benchmarks/soil/lunar-firm-curves.json`](../benchmarks/soil/lunar-firm-curves.json): MuJoCo 4.0.1 CPU (the Paper 3 pin), Windows, with the same planar harness and 20 s drives as above. The plot needs matplotlib, which no RILLE venv has. The PNG was rendered from the JSON alone with a system Python 3.14 and matplotlib 3.11.

![Slip vs slope and cross-slope drift for rigid, default and firm soil](media/soil-slip-curves.png)

Steady slip, with v_x in m/s in brackets (+ = uphill):

| Slope | compact-four rigid | compact-four default | compact-four **firm** | survey-six default | survey-six **firm** |
| ---: | ---: | ---: | ---: | ---: | ---: |
| −15° | −0.1 % | −21.3 % (0.331) | −8.5 % (0.285) | −25.0 % | −9.8 % |
| −10° | −0.1 % | −8.7 % (0.278) | −3.6 % (0.263) | −9.1 % | −3.7 % |
| −5° | 0.0 % | +1.4 % (0.243) | +0.5 % (0.245) | +4.0 % | +1.5 % |
| 0° | 0.0 % | +11.6 % (0.211) | **+4.6 %** (0.228) | +18.1 % | **+6.9 %** |
| +5° | 0.0 % | +24.0 % (0.176) | **+9.1 %** (0.211) | +35.0 % | +13.1 % |
| +10° | +0.1 % | +39.8 % (0.135) | **+14.6 %** (0.192) | +56.7 % | +20.3 % |
| +15° | +0.1 % | +61.4 % (0.084) | **+21.3 %** (0.171) | +79.2 % | +29.0 % |
| +20° | +0.2 % | +83.1 % (0.036) | +30.2 % (0.147) | +92.4 % | +40.2 % |

Firm-soil slip rises monotonically with slope over −15…+20° for both rovers. On every uphill run, drawbar pull over weight equals `sin θ` to four decimals.

Cross-slope, falling to the rover's right, with heading hold along +x. Steady v_y in m/s, with |v_y|/v_x and the mean slip angle in brackets:

| Cross-slope | Rigid | compact-four default | compact-four **firm** | survey-six default | survey-six **firm** |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5° | −0.0001 | −0.021 (0.10, −5.7°) | −0.009 (0.04, −2.3°) | −0.023 (0.13) | −0.010 (0.05) |
| 10° | −0.0002 | −0.047 (0.22, −12.5°) | −0.019 (0.09, −4.9°) | −0.050 (0.29) | −0.022 (0.11) |
| 15° | −0.0003 | −0.080 (0.38, −20.8°) | −0.032 (0.14, −7.9°) | −0.086 (0.50) | −0.035 (0.18) |

Even on firm soil, a 10° cross-slope violates a non-holonomic constraint by about 9–11 % of forward speed. 10° is the upper end of Paper 3's certified routes.

**Sealed fixture route, firm preset** (route controller and checks unchanged):

| Rover | MuJoCo | Path | Passed | Failed checks | End east (m) | Max cross-track (m) | Stop speed (m/s) | Mean drive slip |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| compact-four | 4.0.1 | `run()` body, gate lifted | **yes** | none | 3.900 | 0.036 | 0.014 | 0.17 |
| compact-four | 3.3.7 | `run()` | **yes** | none | 3.900 | 0.036 | 0.016 | 0.17 |
| survey-six | 4.0.1 | `run()` body, gate lifted | **no** | `arrived_in_corridor`, `chassis_clear` | 3.639 (stuck) | 0.153 | 0.0001 | 0.14 |
| survey-six | 3.3.7 | `run()` | **no** | `arrived_in_corridor`, `chassis_clear` | 3.898 (timed out) | 0.151 | 0.004 | 0.12 |

On the default soil, both rovers still fail on 4.0.1, as they did on 3.3.7. They leave the corridor near east 3.0 m on the 25–30° flank.

With the firm preset, compact-four stays within 3.6 cm of the centreline and passes. Survey-six (r = 0.11 m) gets past the flank, drifting about 0.15 m north but staying inside the 0.25 m corridor. Its chassis then grounds on terrain at about (3.90 E, 0.55 N). The first contact is at t ≈ 19.5 s, with the rover at east 3.62 m. On 4.0.1 it high-centres and stops at 3.64 m. On 3.3.7 it scrapes free but is still 2 mm short of the 3.90 m finish when the 24 s drive ends.

This is a ground-clearance failure on the heading-only controller's line, not the cross-slope slide. Rigid survey-six on 4.0.1 also fails `chassis_clear` on this route.

The 20 Hz `Batch` path runs an open-loop wheel-rate schedule with no heading controller, on 2 worlds. With the firm preset on 4.0.1, it stays finite, crosses the seam, and keeps the worlds bit-identical. It ends at east 3.29 m for compact-four (terminal speed 0.006 m/s) and 2.85 m for survey-six (0.016 m/s).

## Threaded CPU batches: the native backend (opt-in)

The default `SoilModel` is pure Python and holds the GIL for about 55 µs per 2.5 ms step (mostly contact gathering, not the force law), so a threaded `Batch` with soil does not scale. `backend="native"` runs the same arithmetic in C (`src/rille/_soil_native.c`), together with `mj_step`, in one ctypes call per window. ctypes releases the GIL for that call.

```python
soil = SoilModel(model, spec, radius=0.17, width=0.105, backend="native")
batch = Batch(model, 64, 8, soil=soil)  # unchanged Batch API
```

The scripts take `--soil-backend native` (`soil_slope_sweep.py`, `soil_calibration_curves.py`), and `run(..., soil_backend="native")` uses it as well. The C file is compiled on first use against the installed MuJoCo headers and cached under `RILLE_CACHE_DIR`, by default `%LOCALAPPDATA%\rille\cache` or `~/.cache/rille`. This takes about 5 s. It needs MSVC Build Tools on Windows, found the way setuptools finds them, or a C compiler elsewhere. If none is found, it raises `rille.soil_native.NativeSoilUnavailable`. `"scalar"` stays the default and the reference. `apply()` on a duck-typed data view (the MJWarp check) still uses the Python path.

**Parity: bit-identical, not just close.** The C code transcribes `SoilModel.apply` and `_ScalarSoil` term by term, in Python's evaluation order. It uses Python's `min`/`max` tie rules and `math.hypot`'s algorithm (CPython `vector_norm`, transcribed). It calls the same C runtime `exp`/`pow`/`sqrt` as CPython's `math`, and it is compiled with no FMA contraction (`/fp:precise` on x64 MSVC, `-ffp-contract=off` elsewhere). On MuJoCo 4.0.1 (Windows, MSVC 14.52) the following all match the scalar path exactly (max abs difference 0):

- the force law on 15 000 random inputs,
- `hypot` on 40 000,
- `last` diagnostics and states over 1200 single-world steps,
- a 200-window fixture `Batch` rollout (compact-four, firm, 4 worlds, `command_targets`, 2 threads; [`native-scaling.json`](../benchmarks/soil/native-scaling.json)),
- every non-timing number in `slope-sweep-mujoco401.json` and `lunar-firm-curves.json` when rerun with `--soil-backend native`.

`tests/test_soil_native.py` checks the force law, the single-world steps and a threaded `Batch` (about 2 s). Other compilers and platforms were not tested. Treat bit parity there as something to re-check, not a guarantee.

**Throughput** ([`benchmarks/soil/native-scaling.json`](../benchmarks/soil/native-scaling.json), `scripts/soil_native_scaling.py`). Setup: MuJoCo 4.0.1 CPU, compact-four on the fixture, firm preset, 64 worlds, best of 3 × 200 windows from a staged checkpoint, on a 24-logical-CPU AMD laptop. Each figure is worlds × windows / wall. "8 processes" means 8 spawned processes, each running a 1-thread `Batch` of 8 worlds, with the aggregate taken over the slowest process.

| Contact | 1 thread | 4 threads | 8 threads | 8 processes |
| --- | ---: | ---: | ---: | ---: |
| rigid | 610 | 2422 | 4383 | 5094 |
| soil, scalar (default) | 368 | 371 | 359 | 2684 |
| soil, native | 692 | 2359 | 4563 | 5062 |

Native soil scales with threads like rigid contact does, and is about as fast. It is slightly faster on one thread because `condim=1` wheel contacts give the solver one constraint row instead of three. Scalar soil gains nothing from threads.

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

- **Literature parameters only.** Neither set is calibrated against measured slip for a RILLE rover, a test-bed wheel or a site. The firm preset sits at the published firm end of K.
- **Tests and MuJoCo versions.** `tests/test_soil.py` runs on MuJoCo 3.3.7 and 4.0.1 CPU. Only `test_run_without_soil_is_bit_identical` skips on 4.0.1, because `run()` is pinned to 3.3.7. The `Batch`/`load_model` path has no pin, so both versions test soil-off identity and a soil-on firm-preset `Batch` run.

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
- W. D. Carrier III, G. R. Olhoeft, W. Mendell, "Physical properties of the lunar surface," ch. 9 in *Lunar Sourcebook*, Cambridge University Press, 1991. Tables 9.12 (p. 510), 9.13 (p. 526) and 9.14 (p. 529). https://www.lpi.usra.edu/publications/books/lunar_sourcebook/pdf/Chapter09.pdf
- W. D. Carrier III, *Lunar Soil Simulation and Trafficability Parameters*, Lunar Geotechnical Institute, 2006. https://www.lpi.usra.edu/lunar/surface/carrier_lunar_trafficability_param.pdf
- G. Ishigami, A. Miwa, K. Nagatani, K. Yoshida, "Terramechanics-based model for steering maneuver of planetary exploration rovers on loose soil," *J. Field Robotics* 24(3), 2007.
