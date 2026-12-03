"""Shared base MLP + per-task low-rank deltas over frozen camera-encoder features (the writable format).

A task's policy is theta_base + delta_task: the base is trained once on all tasks, a task adds rank-r factors A_l B_l to each
weight matrix (and a bias delta). The delta is the small object a model is meant to write; because every task shares the
frozen encoder and the base, the deltas live in one coordinate system. Input = [encoder features; joint state and task
input, zero padded to a common length], normalised with statistics shared by all tasks. Pure torch.
"""

import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


def _prefix(task):
    return re.sub(r"\W", "_", task) + "__"


class LowRankMLP(nn.Module):
    """share_b: the down-projections B_l (rank x in) are model parameters shared by all tasks (a task only has A_l and the bias
    deltas), so the deltas of different tasks are coordinates in one common basis and the object to write is smaller. Without
    it every task also owns its B_l (random at the start; factors of different tasks are then not comparable)."""

    def __init__(self, d_in, d_out, hidden=512, rank=4, bias_delta=True, share_b=False):
        super().__init__()
        self.dims = [(d_in, hidden), (hidden, hidden), (hidden, d_out)]
        self.rank, self.bias_delta, self.share_b = rank, bias_delta, share_b
        self.base = nn.ModuleList([nn.Linear(i, o) for i, o in self.dims])
        self.delta = nn.ParameterDict()
        if share_b and rank > 0:
            self.B = nn.ParameterList([nn.Parameter(torch.randn(rank, i) / math.sqrt(i)) for i, _ in self.dims])

    def _b(self, task, l):
        return self.B[l] if self.share_b else self.delta[_prefix(task) + f"B{l}"]

    def add_task(self, task, device=None):
        """New delta for `task`: A = 0 (so the task starts as the base), B random unless shared."""
        for l, (i, o) in enumerate(self.dims):
            if self.rank > 0:
                self.delta[_prefix(task) + f"A{l}"] = nn.Parameter(torch.zeros(o, self.rank, device=device))
                if not self.share_b:
                    self.delta[_prefix(task) + f"B{l}"] = nn.Parameter(torch.randn(self.rank, i, device=device) / math.sqrt(i))
            if self.bias_delta:
                self.delta[_prefix(task) + f"b{l}"] = nn.Parameter(torch.zeros(o, device=device))

    def has_task(self, task):
        return any(k.startswith(_prefix(task)) for k in self.delta.keys())

    def task_parameters(self, task):
        return [p for k, p in self.delta.items() if k.startswith(_prefix(task))]

    def delta_numel(self, task):
        return sum(p.numel() for p in self.task_parameters(task))

    def forward(self, x, task=None):
        h = x
        for l, lin in enumerate(self.base):
            y = lin(h)
            if task is not None:
                if self.rank > 0:
                    y = y + F.linear(F.linear(h, self._b(task, l)), self.delta[_prefix(task) + f"A{l}"])
                if self.bias_delta:
                    y = y + self.delta[_prefix(task) + f"b{l}"]
            h = F.relu(y) if l < len(self.base) - 1 else y
        return h


def make_input(f, p, norm, p_max):
    """Normalised network input [N, F + p_max] from features f [N, F] and joint state / task input p [N, P <= p_max]."""
    if p.shape[1] < p_max:
        p = F.pad(p, (0, p_max - p.shape[1]))
    return (torch.cat([f, p], dim=1) - norm["mean"]) / norm["std"]


@torch.no_grad()
def encode(encs, im, device, chunk=2048):
    """Features [N, sum(out_dim)] (float32) of uint8 images [N, n_cams, H, W, 3] from the camera encoders `encs` (an nn.ModuleList
    as VisionPolicy.enc), computed as VisionPolicy.forward does (bf16 autocast, no augmentation)."""
    outs = []
    for s in range(0, im.shape[0], chunk):
        x = im[s:s + chunk].to(device).permute(0, 1, 4, 2, 3).float().div_(255.0).sub_(0.5).div_(0.25)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            outs.append(torch.cat([enc(x[:, i]) for i, enc in enumerate(encs)], dim=-1).float())
    return torch.cat(outs)
