"""Behavior cloning on action chunks.

head="mlp": ChunkMLP with an L1 loss. head="flow": FlowChunkPolicy (flow matching).
"""

import math

import torch

from kmn.flow_policy import FlowChunkPolicy
from kmn.policy import ChunkMLP


def train_bc(
    obs,
    targets,
    *,
    epochs,
    seed,
    batch=1024,
    lr=1e-3,
    weight_decay=1e-4,
    obs_noise=0.005,
    std_floor=1e-2,
    head="mlp",
    device="cuda",
):
    """Train on (obs [N, D], targets [N, chunk, A]).

    One epoch means N samples seen, so the step count is ceil(epochs * N / batch)
    whatever the dataset size. Minibatches are drawn with replacement.
    """
    torch.manual_seed(seed)
    obs_t = torch.as_tensor(obs, device=device)
    tgt_t = torch.as_tensor(targets, device=device)
    n = len(obs_t)

    if head == "flow":
        model = FlowChunkPolicy(obs_t.shape[1], tgt_t.shape[2], chunk=tgt_t.shape[1]).to(device)
        flat = tgt_t.reshape(-1, tgt_t.shape[2])
        model.act_mean.copy_(flat.mean(0))
        model.act_std.copy_(flat.std(0).clamp_min(1e-3))
    else:
        model = ChunkMLP(obs_t.shape[1], tgt_t.shape[2], chunk=tgt_t.shape[1]).to(device)
    model.obs_mean.copy_(obs_t.mean(0))
    model.obs_std.copy_(obs_t.std(0).clamp_min(std_floor))

    steps = max(1, math.ceil(epochs * n / batch))
    warmup = max(1, int(0.02 * steps))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    log_every = max(1, steps // 20)
    curve = []
    model.train()
    for step in range(steps):
        idx = torch.randint(0, n, (batch,), device=device, generator=gen)
        o = obs_t[idx]
        if obs_noise > 0:
            o = o + obs_noise * torch.randn_like(o)
        if head == "flow":
            loss = model.loss(o, tgt_t[idx])
        else:
            loss = (model(o) - tgt_t[idx]).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % log_every == 0 or step == steps - 1:
            curve.append((step, loss.item()))
    model.eval()
    return model, dict(steps=steps, final_loss=curve[-1][1], loss_curve=curve)
