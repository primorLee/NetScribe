"""Meta-training of the shared base for FRESH per-task deltas.

New tasks are post-trained with the base and the shared B frozen and a new delta (A, bias offsets) started at zero (scripts/fit_delta.py --mode
delta, fe_train.py's held-out fits). The joint fit of scripts/fe_train.py never trains for that situation. Here the base is also trained so that
K gradient steps on a zero delta fit a task well, as in CAVIA (Zintgraf et al. 2019: only per-task context parameters adapt in the inner loop,
second-order MAML of Finn et al. 2017), optionally with a learned per-number inner learning rate as in Meta-SGD (Li et al. 2017). The context
parameters being the LoRA-like delta of kmn.writer.DeltaLayout, and the meta term added to the usual joint loss, is our combination.

  inner_adapt      K steps of delta <- delta - alpha * dL_support/d delta from delta = 0 (L_support = sum of the tasks' MSEs, so a task's step
                   does not depend on how many tasks are in the batch); create_graph=True keeps the second-order path to the base and B
  per_task_mse     [G] MSEs of base + delta on frames xs [G, N, d_in]
  fresh_delta_eval the K-step query MSE of fixed support / query frames of tasks (held-out tasks in fe_train.py and scripts/meta_eval_fit.py)
"""

import torch

from kmn.writer import forward_with_delta


def per_task_mse(head, lay, delta, xs, ys):
    """delta [G, numel], xs [G, N, d_in], ys [G, N, d_out] -> [G] mean squared errors."""
    return (forward_with_delta(head, xs, lay.unpack(delta)) - ys).pow(2).mean((1, 2))


def inner_adapt(head, lay, xs, ys, steps, lr, create_graph):
    """The tasks' deltas [G, numel] after `steps` SGD steps from zero on their support frames xs, ys. lr: a number or a [numel] tensor (Meta-SGD)."""
    d = torch.zeros(xs.shape[0], lay.numel, device=xs.device, dtype=xs.dtype, requires_grad=True)
    for _ in range(steps):
        g, = torch.autograd.grad(per_task_mse(head, lay, d, xs, ys).sum(), d, create_graph=create_graph)
        d = d - lr * g
        if not create_graph:
            d = d.detach().requires_grad_(True)
    return d if create_graph else d.detach()


def fresh_delta_eval(head, lay, sets, steps, lr):
    """sets: [(x_support [N, d_in], y_support, x_query [M, d_in], y_query)] per task. Returns (mean query MSE after `steps` steps, mean at
    delta = 0, per-task list after `steps`). The base is not changed."""
    lr = lr.detach() if torch.is_tensor(lr) else lr
    after, before = [], []
    with torch.enable_grad():
        for xs, ys, xq, yq in sets:
            d = inner_adapt(head, lay, xs[None], ys[None], steps, lr, False)
            with torch.no_grad():
                after.append(per_task_mse(head, lay, d, xq[None], yq[None])[0].item())
                before.append(per_task_mse(head, lay, torch.zeros_like(d), xq[None], yq[None])[0].item())
    return sum(after) / len(after), sum(before) / len(before), after


def fixed_rows(tr, va, n_support, seed, n_query=4096):
    """Fixed support rows (random training rows, own CPU generator: no global random state is used) and query rows (the first validation rows,
    as fe_train.py's validate)."""
    g = torch.Generator().manual_seed(seed)
    tr = tr.cpu()
    return tr[torch.randperm(len(tr), generator=g)[:n_support]], va.cpu()[:n_query]
