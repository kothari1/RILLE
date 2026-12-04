"""Train a PPO policy on the seam route with ``RoverVecEnv`` (single file, PyTorch).

    python examples/ppo_seam.py --backend mujoco --envs 64 --updates 60
    python examples/ppo_seam.py --backend mjwarp --envs 2048 --updates 60

The policy sees only the environment observation (route-relative pose, tilt, body
velocity, wheel rates, previous action) and outputs ``drive_turn`` actions. It is a
compact clean-room PPO (clipped surrogate, GAE, value clipping off, Gaussian policy
with state-independent log-std). Requires ``torch``; nothing else beyond RILLE's own
dependencies. Writes ``<output>/ppo_seam.json`` (per-update metrics) and
``<output>/policy.pt``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rille.env import RoverVecEnv, SeamTask


def mlp(sizes, out_scale):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), nn.Tanh()]
    last = nn.Linear(sizes[-2], sizes[-1])
    nn.init.orthogonal_(last.weight, out_scale)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=64, init_log_std=-0.5):
        super().__init__()
        self.pi = mlp([obs_dim, hidden, hidden, act_dim], 0.01)
        self.v = mlp([obs_dim, hidden, hidden, 1], 1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def dist(self, obs):
        return torch.distributions.Normal(self.pi(obs), self.log_std.exp())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", type=Path, default=Path("benchmarks/fixture"))
    ap.add_argument("--backend", default="mujoco", choices=("mujoco", "mjwarp"))
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=128, help="windows per env per update")
    ap.add_argument("--updates", type=int, default=60)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--entropy", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-episodes", type=int, default=128)
    ap.add_argument("--corridor-cost", type=float, default=SeamTask().corridor_cost)
    ap.add_argument("--init-log-std", type=float, default=-0.5)
    ap.add_argument("--output", type=Path, default=Path("out/ppo_seam"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    task = SeamTask(corridor_cost=args.corridor_cost)
    env = RoverVecEnv(args.scene, args.envs, backend=args.backend, workers=args.workers, seed=args.seed, task=task)
    n, T = args.envs, args.horizon
    agent = Agent(env.observation_dim, env.action_dim, init_log_std=args.init_log_std)
    opt = torch.optim.Adam(agent.parameters(), lr=args.lr, eps=1e-5)

    obs_buf = torch.zeros(T, n, env.observation_dim)
    act_buf = torch.zeros(T, n, env.action_dim)
    logp_buf = torch.zeros(T, n)
    rew_buf = torch.zeros(T, n)
    done_buf = torch.zeros(T, n)
    val_buf = torch.zeros(T, n)
    boot_buf = torch.zeros(T, n)  # value of the true final obs on truncation

    obs_np, _ = env.reset(seed=args.seed)
    obs = torch.as_tensor(obs_np)
    history, started = [], time.perf_counter()
    for update in range(args.updates):
        finished_returns, finished_success, finished_len = [], [], []
        sim_s = 0.0
        for t in range(T):
            with torch.no_grad():
                d = agent.dist(obs)
                action = d.sample()
                logp_buf[t] = d.log_prob(action).sum(-1)
                val_buf[t] = agent.v(obs).squeeze(-1)
            obs_buf[t], act_buf[t] = obs, action
            tick = time.perf_counter()
            next_np, reward, term, trunc, info = env.step(action.numpy())
            sim_s += time.perf_counter() - tick
            rew_buf[t] = torch.as_tensor(reward)
            done_buf[t] = torch.as_tensor(term | trunc, dtype=torch.float32)
            boot_buf[t] = 0.0
            if trunc.any():
                final = torch.as_tensor(info["final_observation"][trunc])
                with torch.no_grad():
                    boot_buf[t, torch.as_tensor(trunc)] = agent.v(final).squeeze(-1)
            if "episode_return" in info:
                ended = term | trunc
                finished_returns += info["episode_return"][ended].tolist()
                finished_success += info["success"][ended].tolist()
                finished_len += info["episode_length"][ended].tolist()
            obs = torch.as_tensor(next_np)

        with torch.no_grad():
            next_v = agent.v(obs).squeeze(-1)
            adv = torch.zeros(T, n)
            gae = torch.zeros(n)
            for t in reversed(range(T)):
                nv = next_v if t == T - 1 else val_buf[t + 1]
                nonterminal = 1.0 - done_buf[t]
                target = rew_buf[t] + args.gamma * (nonterminal * nv + boot_buf[t])
                delta = target - val_buf[t]
                gae = delta + args.gamma * args.lam * nonterminal * gae
                adv[t] = gae
            ret = adv + val_buf

        b_obs = obs_buf.reshape(-1, env.observation_dim)
        b_act = act_buf.reshape(-1, env.action_dim)
        b_logp, b_adv, b_ret = logp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        size = b_obs.shape[0]
        mb = size // args.minibatches
        for _ in range(args.epochs):
            perm = torch.randperm(size)
            for k in range(0, size, mb):
                idx = perm[k : k + mb]
                d = agent.dist(b_obs[idx])
                logp = d.log_prob(b_act[idx]).sum(-1)
                ratio = (logp - b_logp[idx]).exp()
                a = b_adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
                vl = 0.5 * (agent.v(b_obs[idx]).squeeze(-1) - b_ret[idx]).pow(2).mean()
                loss = pg + 0.5 * vl - args.entropy * d.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                opt.step()

        row = {
            "update": update,
            "env_steps": (update + 1) * size,
            "episodes": len(finished_returns),
            "mean_return": float(np.mean(finished_returns)) if finished_returns else None,
            "success_rate": float(np.mean(finished_success)) if finished_success else None,
            "mean_length": float(np.mean(finished_len)) if finished_len else None,
            "sim_transitions_s": size / sim_s,
            "wall_s": time.perf_counter() - started,
        }
        history.append(row)
        print(
            f"update {update:3d} steps {row['env_steps']:8d} episodes {row['episodes']:4d} "
            f"return {row['mean_return'] if row['mean_return'] is not None else float('nan'):7.2f} "
            f"success {row['success_rate'] if row['success_rate'] is not None else float('nan'):.2f} "
            f"sim {row['sim_transitions_s']:8.0f}/s wall {row['wall_s']:6.0f}s",
            flush=True,
        )

    evaluation = evaluate(env, agent, args.eval_episodes, args.seed + 1)
    print(
        f"deterministic eval: {evaluation['episodes']} episodes, success "
        f"{evaluation['success_rate']:.3f}, return {evaluation['mean_return']:.2f}, "
        f"length {evaluation['mean_length']:.0f} windows",
        flush=True,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(agent.state_dict(), args.output / "policy.pt")
    (args.output / "ppo_seam.json").write_text(
        json.dumps({"args": {k: str(v) for k, v in vars(args).items()},
                    "backend_version": env.backend.version, "history": history,
                    "deterministic_eval": evaluation}, indent=2)
    )
    env.close()


def evaluate(env, agent, episodes, seed):
    """Run the policy mean (no sampling) until ``episodes`` episodes finish."""
    obs, _ = env.reset(seed=seed)
    returns, success, lengths = [], [], []
    while len(returns) < episodes:
        with torch.no_grad():
            action = agent.pi(torch.as_tensor(obs)).numpy()
        obs, _, term, trunc, info = env.step(action)
        ended = term | trunc
        if ended.any():
            returns += info["episode_return"][ended].tolist()
            success += info["success"][ended].tolist()
            lengths += info["episode_length"][ended].tolist()
    return {
        "episodes": len(returns),
        "success_rate": float(np.mean(success)),
        "mean_return": float(np.mean(returns)),
        "mean_length": float(np.mean(lengths)),
    }


if __name__ == "__main__":
    main()
