# RL environment: `RoverVecEnv`

`rille.env.RoverVecEnv` runs N independent portable-rover worlds behind one batched
`reset()` / `step(actions)` interface. You supply every action, and no controller
runs inside the physics step. The same environment, task and observation run on
two backends, so a policy trained on one can be evaluated on the other:

| Backend | What runs | Use it for |
| --- | --- | --- |
| `"mujoco"` | One `MjModel`, N `MjData` stepped in a thread pool | Debugging, small batches, any OS without a GPU |
| `"mjwarp"` | One MuJoCo Warp model with `nworld = N`; on CUDA the 20 substeps per window are one captured graph | Large-batch training |

```python
import numpy as np
from rille.env import RoverVecEnv

env = RoverVecEnv("benchmarks/fixture", num_envs=64, backend="mujoco", seed=0)
obs, info = env.reset(seed=0)                     # obs: (64, 19) float32
for _ in range(400):
    action = np.random.uniform(-1, 1, (64, env.action_dim))
    obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

## Interface

- **Window.** Each `step` is one 50 ms action window: 20 physics steps of 2.5 ms at lunar gravity. That is the same 20 Hz boundary as the paper's scaling benchmark.
- **Actions** are `(num_envs, action_dim)` and clipped to [-1, 1].
  - `action_mode="drive_turn"` (default): 2 values. The first is the forward wheel rate. The second is a turn, positive counter-clockwise: left wheels get `drive - turn` and right wheels `drive + turn`.
  - `action_mode="wheels"`: one rate per wheel.
  - Rates scale to ±1.35 × the profile's nominal wheel rate, the same ceiling as the benchmark controllers. The turn scales to the profile's `max_turn_fraction` of that.
- **Observation** is `15 + n_wheels` float32 values, built from simulator state:

  | Index | Value |
  | --- | --- |
  | 0 | Remaining east distance to the end line, as a fraction of route length |
  | 1 | Cross-track offset, as a fraction of the corridor half-width |
  | 2–3 | sin and cos of yaw |
  | 4–6 | World "down" in the body frame (tilt) |
  | 7–9 | Body-frame linear velocity divided by the profile's drive speed |
  | 10–12 | Body-frame angular velocity, rad/s |
  | 13…12+n | Wheel rates divided by the nominal rate |
  | last 2 | Previous `drive_turn` action |

  This is a privileged-state environment for control and throughput work, not an estimator benchmark. The sensor work in `rille.sensors` is the place for measured observations.
- **Auto-reset is same-step.** When a world terminates or truncates, `step` resets it at once and returns the *new* episode's first observation. The old episode's last observation goes in `info["final_observation"]` (rows for worlds that didn't finish are NaN), along with `info["episode_return"]` and `info["episode_length"]`. Bootstrap truncated episodes from `final_observation`, as `examples/ppo_seam.py` does.
- **`info` on every step** also holds `success` and `failure`. On `mjwarp` it holds `overflow_bits` too: MuJoCo Warp's per-world `OverflowType` bitmask. Treat nonzero rows as unqualified physics; drop them or flag them.
- **Reset distribution.** The rover is settled once at the route start on MuJoCo CPU. Each reset then reuses that resting state, adding a uniform cross-track offset (±0.10 m) and heading offset (±0.15 rad), and is seeded through `seed`.

## Task (`SeamTask`)

The goal is to drive east across the two-tile seam to `route.end_east_m` while staying inside the `route.max_cross_track_m` corridor.

**Reward per window:**
- `progress_scale × east displacement`
- minus `corridor_cost × (cross-track / half-width)²`
- minus `action_cost × |a|²`
- plus `success_bonus` on arrival
- minus `failure_cost` when the rover leaves the corridor, tips past `max_tilt_deg`, leaves the terrain or goes non-finite.

Episodes truncate after `max_windows` (default 400 windows, 20 s; the nominal drive takes about 15 s). Every coefficient is a `SeamTask` field.

## Backend agreement and the solver

`tests/test_env.py` checks the MuJoCo Warp backend against MuJoCo CPU from the same start. Positions agree within 5 mm over the first 3 s, and identical worlds are bit-identical. Run it with `RILLE_TEST_MJWARP=1`.

Over a full open-loop episode, agreement stays within about 2 mm for the first 10 s. After that the trajectories diverge by tens of mm near the seam, the same chaotic-contact band the scaling benchmark's route gates measure.

**Use the patched solver.** Height-field contact on the `mjwarp` backend is only qualified with the contact patch in [benchmarks/REPRODUCE.md](../benchmarks/REPRODUCE.md) (retain all prism contacts and evaluate the convex query in a wheel-centred frame). A stock `mujoco_warp` install runs, but it has the upstream height-field witness bug (mujoco_warp #1824, fix in PR #2043). The backend records the imported solver in `env.backend.solver_path`; check it.

## Throughput

`scripts/env_throughput.py` times full environment windows. Each window includes:
- action upload;
- 20 physics steps;
- state download;
- observation, reward and auto-reset.

Measured on a laptop (Windows 11; RTX 5070 Ti Laptop GPU, 12 GB; MuJoCo Warp 4.0.1 with the contact patch; Warp 1.15.0; MuJoCo 4.0.1 CPU with 8 threads), fixed forward-drive actions with random turns:

| Backend | Worlds | Env transitions/s | Physics steps/s |
| --- | ---: | ---: | ---: |
| mujoco (CPU) | 64 | ~4,800 | ~96,000 |
| mjwarp (CUDA) | 1,024 | ~28,000 | ~570,000 |
| mjwarp (CUDA) | 4,096 | ~59,000 | ~1,180,000 |
| mjwarp (CUDA) | 8,192 | ~69,000 | ~1,380,000 |

- **Host round trip.** The observation is built on the host from `qpos`/`qvel`, so these rates include a device-to-host copy every window.
- **Not comparable to the paper.** The paper's scaling numbers are a different workload: device-resident observation staging on a different GPU.
- **Follow-up:** keep observations and rewards on the device, with zero-copy hand-off to PyTorch.

## Training example

`examples/ppo_seam.py` is a single-file PPO (PyTorch; clipped surrogate, GAE, Gaussian policy) that trains on either backend:

```bash
python examples/ppo_seam.py --backend mujoco --envs 64 --updates 80
python examples/ppo_seam.py --backend mjwarp --envs 2048 --updates 60
```

It writes per-update metrics to `out/ppo_seam/ppo_seam.json` and saves the policy weights.

**Status: a working baseline, not a tuned agent.** Measured with the defaults shown:

| Run | Env steps | Wall time | Success while training (stochastic policy) | Deterministic eval |
| --- | ---: | ---: | --- | --- |
| `mujoco`, 64 worlds, 80 updates | 0.66 M | 3.1 min | 0 → 0.62 by 140k steps, then 0.45–0.70 | not run (this was before eval was added) |
| `mjwarp` CUDA, 2,048 worlds, 30 updates | 7.9 M | 5.3 min | 0 → about 0.6 | 0.51 over 2,066 episodes |

For reference, the observation-only heading controller in `tests/test_env.py` succeeds in 0.97 of episodes at nominal speed and 0.78 at full speed.

The learned policy drives at full speed. It then slides out of the corridor about a third to half of the way along the route, so the shaping still favours speed over staying in the corridor. Two things I tried did not fix it:
- a 10× corridor cost with lower exploration noise (deterministic eval 0.53);
- a longer discount (γ = 0.998), which also learned more slowly.

Better reward shaping, a speed term or curriculum are open work. One of three runs on the laptop GPU stopped with CUDA error 719 (an unspecified launch failure) at about 3 M steps. The cause is not diagnosed yet.

## Limits

- **One task:** the seam route on the authored fixture. Bring-your-own terrain and other tasks plug in through the same class.
- **Rigid contact.** The opt-in wheel–soil slip model is CPU-only and not wired into this environment yet.
- **No camera observations** yet.
- **`mjwarp` resets** round-trip the state through the host. That is fine at reset rates, but it isn't free.
