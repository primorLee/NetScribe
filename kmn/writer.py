"""The writable format: the layout of a task's numbers (the low-rank task delta) in a shared-base LowRankMLP (kmn/lowrank.py, share_b=True),
and a forward pass with a different delta per batch row.

A task's policy is the shared base plus its delta: per layer l the up-projection A_l [out, rank] (the down-projections B_l are shared by all
tasks) and, optionally, a bias delta b_l [out]. DeltaLayout flattens these numbers into one vector (the object a writer model produces) and back.
(The writer model itself is not part of this release.)
"""

import math


import torch
import torch.nn as nn
import torch.nn.functional as F

from kmn.lowrank import _prefix


class DeltaLayout:
    """Order and shapes of a task's numbers in a LowRankMLP(share_b=True): per layer l the up-projection A_l [out, rank], then
    (if bias_delta) the bias delta b_l [out]."""

    def __init__(self, dims, rank, bias_delta=True):
        self.dims, self.rank, self.bias_delta = dims, rank, bias_delta
        self.items = []
        for l, (_, o) in enumerate(dims):
            if rank > 0:
                self.items.append(("A", l, (o, rank)))
            if bias_delta:
                self.items.append(("b", l, (o,)))
        self.numel = sum(math.prod(s) for _, _, s in self.items)

    def unpack(self, flat):
        """flat [B, numel] -> {(kind, layer): [B, *shape]}"""
        out, k = {}, 0
        for kind, l, shape in self.items:
            n = math.prod(shape)
            out[(kind, l)] = flat[:, k:k + n].reshape(flat.shape[0], *shape)
            k += n
        return out

    def pack(self, model, task):
        """The task's numbers of a LowRankMLP as one flat vector [numel]."""
        return torch.cat([model.delta[_prefix(task) + f"{kind}{l}"].detach().flatten() for kind, l, _ in self.items])

    @torch.no_grad()
    def assign(self, model, task, flat):
        """Write a flat vector [numel] into the task's delta of a LowRankMLP (add_task first)."""
        k = 0
        for kind, l, shape in self.items:
            n = math.prod(shape)
            model.delta[_prefix(task) + f"{kind}{l}"].copy_(flat[k:k + n].reshape(shape))
            k += n


def forward_with_delta(model, x, delta):
    """Policy outputs [B, n, d_out] of `model` (a LowRankMLP with share_b) with a different delta per batch row.
    x [B, n, d_in]; delta from DeltaLayout.unpack (tensors with a leading batch dimension)."""
    h = x
    for l, lin in enumerate(model.base):
        y = lin(h)
        if model.rank > 0:
            y = y + torch.einsum("bnr,bor->bno", F.linear(h, model.B[l]), delta[("A", l)])
        if ("b", l) in delta:
            y = y + delta[("b", l)][:, None, :]
        h = F.relu(y) if l < len(model.base) - 1 else y
    return h

