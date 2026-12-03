"""A base policy that does nothing: PPO without a scripted-teacher base.

scripts/run_residual_ppo.py executes `base chunk action + res_mult * residual`. With this base and --res-scale 1.0 --residual-gripper the "residual" is the whole action, i.e. plain PPO on the
task's reward; the checkpoint records base = "none" and every loader (scripts/eval_compare.load_residual, scripts/run_vision_dagger.Expert, scripts/ms_features_ppo.Expert) builds this module
from the observation statistics stored in the checkpoint. The interface is ChunkMLP's: obs_mean, obs_std, chunk, act_dim, forward(obs) -> [N, chunk, act_dim]."""

import torch
import torch.nn as nn


class ZeroBase(nn.Module):
    def __init__(self, obs_dim, act_dim, chunk=8, obs_mean=None, obs_std=None):
        super().__init__()
        self.chunk, self.act_dim = chunk, act_dim
        self.register_buffer("obs_mean", torch.zeros(obs_dim) if obs_mean is None else obs_mean.detach().clone().float())
        self.register_buffer("obs_std", torch.ones(obs_dim) if obs_std is None else obs_std.detach().clone().float())

    def forward(self, obs):
        return torch.zeros(obs.shape[0], self.chunk, self.act_dim, device=obs.device)
