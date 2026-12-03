"""Fit a shared base MLP + per-task low-rank deltas (kmn/lowrank.py) to the feature files of scripts/collect_features.py, then
adapt held-out tasks with the base frozen. No simulator: any GPU (or CPU) will do.

For every task it reports the validation MSE (against the expert's chunk labels, on held-out episodes) of
  delta      the joint model with that task's rank-r delta,
  base_only  the same model without the delta (how much the delta matters),
  fullrank   a separate MLP of the same shape trained on that task alone (the per-task head the vision students use),
and for each --holdout task the MSE of a fresh rank-r delta trained on the frozen base (and base_only / fullrank).

  python scripts/fit_lowrank.py --data runs/feat/*.pt --holdout PushCube-v1 --rank 4 --out runs/lowrank/r4.pt
"""

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kmn.lowrank import LowRankMLP  # noqa: E402


def load_task(path, val_frac, seed, enc):
    d = torch.load(path, map_location="cpu", weights_only=False)
    ep = d["ep"]
    eps = ep.unique()
    perm = eps[torch.randperm(len(eps), generator=torch.Generator().manual_seed(seed))]
    val = torch.isin(ep, perm[:max(1, int(len(eps) * val_frac))])
    enc = enc or next(iter(d["fs"]))
    return dict(name=d["task"], f=d["fs"][enc].float(), p=d["p"].float(), y=d["y"].float().flatten(1), val=val, src=d["src"],
                enc=enc, encoder_from=d["enc_paths"][enc])


def train(model, params, tasks, steps, batch, lr, label):
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.02)
    t0, run = time.time(), 0.0
    for i in range(steps):
        loss = 0.0
        for t in tasks:
            idx = t["tr"][torch.randint(len(t["tr"]), (batch,), device=t["tr"].device)]
            loss = loss + F.mse_loss(model(t["x"][idx], t["name"] if t["use_delta"] else None), t["y"][idx])
        loss = loss / len(tasks)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item() if i % 100 == 0 else 0.0
        if (i + 1) % 5000 == 0:
            print(f"  {label} step {i + 1} loss~{run / 50:.5f} ({time.time() - t0:.0f} s)", flush=True)
            run = 0.0


@torch.no_grad()
def val_mse(model, t, use_delta):
    return F.mse_loss(model(t["x"][t["va"]], t["name"] if use_delta else None), t["y"][t["va"]]).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--holdout", nargs="*", default=[])
    p.add_argument("--enc", default=None, help="which encoder's features (key in the files, e.g. liftpeg_hold_s0); default: the first")
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--hold-steps", type=int, default=10000)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--no-bias-delta", action="store_true")
    p.add_argument("--share-b", action="store_true", help="the down-projections B are shared by all tasks (a task only has A and "
                   "bias deltas): common coordinates, smaller delta")
    p.add_argument("--no-fullrank", action="store_true", help="skip the per-task full-rank baselines of the jointly fitted tasks "
                   "(they do not depend on the held-out choice); held-out tasks always get theirs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    tasks = [load_task(f, a.val_frac, a.seed, a.enc) for f in a.data]
    assert len({t["enc"] for t in tasks}) == 1, "all tasks must use the same encoder"
    names = [t["name"] for t in tasks]
    assert len(set(names)) == len(names), f"one file per task, got {names}"
    p_max = max(t["p"].shape[1] for t in tasks)
    joint = [t for t in tasks if t["name"] not in a.holdout]
    hold = [t for t in tasks if t["name"] in a.holdout]
    assert joint, "every task is held out"
    for t in tasks:  # unnormalised input [features; zero padded joint state / task input]
        t["x"] = torch.cat([t["f"], F.pad(t["p"], (0, p_max - t["p"].shape[1]))], dim=1)
    allx = torch.cat([t["x"][~t["val"]] for t in joint])
    norm = dict(mean=allx.mean(0), std=allx.std(0).clamp_min(1e-3))
    del allx
    for t in tasks:
        t["x"] = ((t["x"] - norm["mean"]) / norm["std"]).to(dev)
        t["y"] = t["y"].to(dev)
        t["tr"] = (~t["val"]).nonzero().squeeze(1).to(dev)
        t["va"] = t["val"].nonzero().squeeze(1).to(dev)
        t["use_delta"] = True
    d_in, d_out = joint[0]["x"].shape[1], joint[0]["y"].shape[1]
    print(f"tasks {names}; held out {a.holdout}; input {d_in}, output {d_out}; frames {[len(t['tr']) for t in tasks]}", flush=True)

    model = LowRankMLP(d_in, d_out, a.hidden, a.rank, not a.no_bias_delta, a.share_b).to(dev)
    for t in joint:
        model.add_task(t["name"], dev)
    print(f"joint fit: base {sum(q.numel() for q in model.base.parameters())} params, one delta "
          f"{model.delta_numel(joint[0]['name'])} params (rank {a.rank})", flush=True)
    train(model, list(model.parameters()), joint, a.steps, a.batch, a.lr, "joint")

    report = dict(enc=tasks[0]["enc"], held_out=a.holdout, rank=a.rank, hidden=a.hidden, steps=a.steps, delta_params=model.delta_numel(joint[0]["name"]), tasks={}, hold={})
    for t in joint:
        report["tasks"][t["name"]] = dict(delta=val_mse(model, t, True), base_only=val_mse(model, t, False))

    def fullrank(t):  # the per-task head: a separate MLP of the same shape on this task alone
        m = LowRankMLP(d_in, d_out, a.hidden, 0, False).to(dev)
        train(m, list(m.parameters()), [dict(t, use_delta=False)], a.steps, a.batch, a.lr, f"fullrank {t['name']}")
        return val_mse(m, t, False)

    for t in joint:
        if not a.no_fullrank:
            report["tasks"][t["name"]]["fullrank"] = fullrank(t)
    for t in hold:  # new task on the frozen base: a fresh delta only
        for q in model.base.parameters():
            q.requires_grad_(False)
        if model.share_b and model.rank > 0:
            for q in model.B:
                q.requires_grad_(False)
        model.add_task(t["name"], dev)
        train(model, model.task_parameters(t["name"]), [t], a.hold_steps, a.batch, a.lr, f"hold {t['name']}")
        report["hold"][t["name"]] = dict(delta=val_mse(model, t, True), base_only=val_mse(model, t, False), fullrank=fullrank(t))
    print("REPORT", json.dumps(report), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(model=model.state_dict(), norm=norm, p_max=p_max, tasks=[t["name"] for t in tasks if model.has_task(t["name"])],
                    config=dict(d_in=d_in, d_out=d_out, hidden=a.hidden, rank=a.rank, bias_delta=not a.no_bias_delta,
                                share_b=a.share_b),
                    report=report, encoder_from=tasks[0]["encoder_from"], data=a.data), a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
