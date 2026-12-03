"""Fast-brain base policy: MLP that predicts an action chunk from state observations."""

import torch
import torch.nn as nn


class ChunkMLP(nn.Module):
    def __init__(self, obs_dim, act_dim, chunk=8, hidden=512, depth=3):
        super().__init__()
        layers, d = [], obs_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, chunk * act_dim))
        self.net = nn.Sequential(*layers)
        self.chunk = chunk
        self.act_dim = act_dim
        # Normalization lives in the model so evaluation can feed raw observations.
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def forward(self, obs):
        x = ((obs - self.obs_mean) / self.obs_std).clamp(-10.0, 10.0)
        return self.net(x).view(-1, self.chunk, self.act_dim)
