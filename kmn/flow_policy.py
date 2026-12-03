"""Flow-matching action-chunk policy (the "flow/diffusion head" option in plan 2.7).

Same interface as ChunkMLP: policy(obs) -> [B, chunk, act_dim]. Training regresses the
velocity of a straight-line path from Gaussian noise to the action chunk (rectified
flow); sampling integrates it with a few Euler steps. Actions are normalized per dim,
since flow matching is sensitive to action scale.
"""

import math

import torch
import torch.nn as nn


class FlowChunkPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, chunk=8, hidden=512, depth=4, n_steps=10):
        super().__init__()
        self.chunk, self.act_dim, self.n_steps = chunk, act_dim, n_steps
        d_act = chunk * act_dim
        self.obs_enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.t_emb = nn.Sequential(nn.Linear(32, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        layers, d = [], hidden + hidden + d_act
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, d_act))
        self.net = nn.Sequential(*layers)
        for name in ("obs_mean", "act_mean"):
            self.register_buffer(name, torch.zeros(obs_dim if name == "obs_mean" else act_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("act_std", torch.ones(act_dim))

    def _time_features(self, t):
        freqs = torch.exp(torch.linspace(0, math.log(1000.0), 16, device=t.device))
        ang = t[:, None] * freqs[None]
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)

    def velocity(self, obs_n, x_t, t):
        h = torch.cat([self.obs_enc(obs_n), self.t_emb(self._time_features(t)), x_t.flatten(1)], dim=-1)
        return self.net(h).view(-1, self.chunk, self.act_dim)

    def norm_obs(self, obs):
        return ((obs - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)

    def loss(self, obs, actions):
        """actions: [B, chunk, act_dim] in env units."""
        a = (actions - self.act_mean) / self.act_std
        noise = torch.randn_like(a)
        t = torch.rand(a.shape[0], device=a.device)
        x_t = (1 - t)[:, None, None] * noise + t[:, None, None] * a
        target_v = a - noise
        return (self.velocity(self.norm_obs(obs), x_t, t) - target_v).pow(2).mean()

    @torch.no_grad()
    def forward(self, obs):
        obs_n = self.norm_obs(obs)
        x = torch.randn(obs.shape[0], self.chunk, self.act_dim, device=obs.device)
        dt = 1.0 / self.n_steps
        for i in range(self.n_steps):
            t = torch.full((obs.shape[0],), i * dt, device=obs.device)
            x = x + dt * self.velocity(obs_n, x, t)
        return x * self.act_std + self.act_mean
