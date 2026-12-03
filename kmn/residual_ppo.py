"""Residual PPO on top of a frozen chunked base policy (plan 2.6: ResiP-style).

The base (BC/DAgger ChunkMLP) proposes an action chunk; a small Gaussian residual policy
re-decides every step from (obs, base action) and adds a correction. The residual's last
layer starts near zero, so training starts from the base policy's behaviour. The critic
reads the full state observation. Success ends the episode and is treated as an absorbing
state that keeps earning the maximum normalized reward of 1 per step, so finishing beats
hovering near the hole for dense reward.
"""

import math
import os

import numpy as np
import torch
import torch.nn as nn


def _mlp(d_in, d_out, hidden, depth, last_std):
    layers, d = [], d_in
    for _ in range(depth):
        lin = nn.Linear(d, hidden)
        nn.init.orthogonal_(lin.weight, math.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers += [lin, nn.Tanh()]
        d = hidden
    last = nn.Linear(d, d_out)
    nn.init.orthogonal_(last.weight, last_std)
    nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class ResidualActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, obs_mean, obs_std, hidden=256, init_std=0.1):
        super().__init__()
        self.actor = _mlp(obs_dim + act_dim, act_dim, hidden, 2, last_std=0.01)
        self.critic = _mlp(obs_dim, 1, 512, 3, last_std=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), math.log(init_std)))
        self.register_buffer("obs_mean", obs_mean.clone())
        self.register_buffer("obs_std", obs_std.clone())

    def _norm(self, obs):
        return ((obs - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)

    def value(self, obs):
        return self.critic(self._norm(obs)).squeeze(-1)

    def dist(self, obs, base_a):
        mean = self.actor(torch.cat([self._norm(obs), base_a], dim=-1))
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))


def save_checkpoint(out_dir, it, model, optimizer, extra):
    """Model weights are kept for every checkpoint; the optimizer state only for the newest."""
    torch.save(dict(iteration=it, model=model.state_dict(), **extra), os.path.join(out_dir, f"ckpt_iter{it:05d}.pt"))
    tmp = os.path.join(out_dir, "optimizer_latest.pt.tmp")
    torch.save(dict(iteration=it, optimizer=optimizer.state_dict()), tmp)
    os.replace(tmp, os.path.join(out_dir, "optimizer_latest.pt"))


def gae(rewards, values, next_value, dones, gamma, lam):
    """rewards/values/dones: [T, N]; dones[t] = episode ended after step t (already bootstrapped in rewards)."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(T)):
        nv = next_value if t == T - 1 else values[t + 1]
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * nv * not_done - values[t]
        last = delta + gamma * lam * not_done * last
        adv[t] = last
    return adv, adv + values


def explained_variance(y_pred, y_true):
    var = y_true.var()
    return float("nan") if var == 0 else (1 - (y_true - y_pred).var() / var).item()


def np_float(x):
    return float(np.asarray(x.detach().cpu()).mean()) if torch.is_tensor(x) else float(x)
