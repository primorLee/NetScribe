"""Expert networks on frozen pretrained features: multi-task behaviour cloning of a shared base MLP plus
one small low-rank delta per task, on cached features (scripts/lib_collect_ppo.py / scripts/lib_collect_cpu.py with --native; several families can be trained together:
actions and proprio are brought to one space by kmn/unify.py). The tasks in --holdout (and the ones whose name starts with --holdout-prefix) are not used for
the base: after the base is trained, their deltas are fitted alone on the frozen base (the "oracle" the writer is compared with, as scripts/mw_adapt.py).
The checkpoint has the fit_lowrank.py format plus an `encoder` entry, so scripts/mw_eval.py / scripts/libero_eval.py run it closed-loop with the matching
frozen encoder.

  python scripts/fe_train.py --feat-dir runs/mw/dino --hidden 128 --rank 1 --out runs/mw/dino_fit_h128r1.pt
  python scripts/fe_train.py --feat-dir runs/mw/dino runs/libero/dino --holdout-prefix libero_spatial__ --features-on-cpu --out runs/joint/dino_fit.pt

--meta-tasks G > 0 adds a meta term (kmn/meta.py; CAVIA-style, Meta-SGD optional): every --meta-every steps, G training tasks get a
fresh zero delta, K inner SGD steps on --meta-support frames (second order), and the query MSE on --meta-query other frames at the adapted delta is
added with weight --meta-weight to the joint loss; the base and B get its gradient, the tasks' own deltas do not. With --meta-tasks 0 (default) the
run is unchanged. --meta-eval (on with --meta-tasks) prints at every validation the K-step fresh-delta query MSE of the held-out tasks.
"""

import argparse
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kmn import meta as kmeta  # noqa: E402
from kmn import unify  # noqa: E402
from kmn.lowrank import LowRankMLP  # noqa: E402
from kmn.writer import DeltaLayout, forward_with_delta  # noqa: E402

# the Meta-World ML45 test tasks (kmn.mw.ML45_TEST, repeated here so that this script runs without the simulator packages)
ML45_TEST = ("bin-picking-v3", "box-close-v3", "door-lock-v3", "door-unlock-v3", "hand-insert-v3")


def load_task(path, dev, p_max, keep_on, native=False):
    d = torch.load(path, map_location="cpu", weights_only=False)
    val = d["ep"] % 10 == 9  # as scripts/mw_train.py
    if native:  # scripts/lib_collect_ppo.py: per-step actions in the task's own action space; proprio and actions are zero padded to the widest task after loading (main)
        return dict(f=d["f"].to(keep_on), p=d["p"].float(), y=d["y"].float(), tr=(~val).nonzero().squeeze(1).to(keep_on), va=val.nonzero().squeeze(1).to(keep_on),
                    act_in=d["y"].shape[1]), d["encoder"]
    act_in = d["y"].shape[1] // unify.CHUNK
    t = dict(f=d["f"].to(keep_on), p=unify.pad_p(d["p"].float(), p_max).to(dev), y=unify.unify_y(d["y"].float(), act_in).to(dev),
             tr=(~val).nonzero().squeeze(1).to(keep_on), va=val.nonzero().squeeze(1).to(keep_on), act_in=act_in)
    return t, d["encoder"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feat-dir", nargs="+", required=True)
    p.add_argument("--tasks", nargs="*", default=None, help="default: every task of --feat-dir minus the hold-out")
    p.add_argument("--holdout", nargs="*", default=None, help="tasks the base never sees (default: the Meta-World ML45 test tasks present in --feat-dir, else none)")
    p.add_argument("--holdout-prefix", nargs="*", default=[], help="also hold out every task whose name starts with one of these (e.g. libero_spatial__)")
    p.add_argument("--features-on-cpu", action="store_true", help="keep the cached features in host memory (several families do not fit on one card)")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--adapt-steps", type=int, default=4000)
    p.add_argument("--tasks-per-step", type=int, default=16)
    p.add_argument("--frames-per-task", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--feat-dropout", type=float, default=0.0, help="dropout on the standardised features (regularisation; 0 = none)")
    p.add_argument("--code-dim", type=int, default=0, help="latent-code experts: every task has only a code of this many numbers, decoded to the delta by one shared matrix learned jointly with the base (0 = free deltas)")
    p.add_argument("--rank", type=int, default=1)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--no-bias-delta", action="store_true")
    p.add_argument("--native", action="store_true", help="feature files of scripts/lib_collect_ppo.py (pure-PPO experts): per-step actions in each task's own action space, no chunks, "
                   "no mapping to the 7-d end-effector action; proprio and actions are zero padded to the widest task (config act_in = the task's real action size)")
    p.add_argument("--val-every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--meta-tasks", type=int, default=0, help="meta term: tasks per meta step (0 = off; kmn/meta.py)")
    p.add_argument("--meta-inner-steps", type=int, default=5, help="K inner SGD steps on a fresh zero delta")
    p.add_argument("--meta-inner-lr", type=float, default=0.1, help="inner learning rate alpha (the start value with --meta-sgd)")
    p.add_argument("--meta-sgd", action="store_true", help="learn one inner learning rate per delta number (Meta-SGD, Li et al. 2017; log-parametrised)")
    p.add_argument("--meta-support", type=int, default=256, help="support frames per task (training rows)")
    p.add_argument("--meta-query", type=int, default=256, help="query frames per task (other training rows)")
    p.add_argument("--meta-weight", type=float, default=1.0, help="lambda: total loss = joint loss + lambda * query loss")
    p.add_argument("--meta-every", type=int, default=1, help="meta term every this many steps")
    p.add_argument("--meta-eval", action="store_true", help="print the K-step fresh-delta query MSE of the held-out tasks at every validation (on with --meta-tasks)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    use_meta = a.meta_tasks > 0
    meta_eval = (use_meta or a.meta_eval) and a.meta_inner_steps >= 0
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = "cuda"
    keep_on = "cpu" if a.features_on_cpu else dev
    where = {}
    for d in a.feat_dir:
        for f in sorted(os.listdir(d)):
            if f.endswith(".pt"):
                where[f[:-3]] = os.path.join(d, f)
    files = sorted(where)
    if a.holdout is None:
        a.holdout = [n for n in ML45_TEST if n in where]
    a.holdout = list(a.holdout) + [n for n in files if any(n.startswith(q) for q in a.holdout_prefix) and n not in a.holdout]
    names = a.tasks or [n for n in files if n not in a.holdout]
    t0 = time.time()
    fam_first = {}  # the proprio length per family: one file of each family
    for n in files:
        fam_first.setdefault(n.split("__")[0] if "__" in n else "mw", n)
    p_max = 0 if a.native else max(torch.load(where[n], map_location="cpu", weights_only=False)["p"].shape[1] for n in fam_first.values())
    T, spec = {}, None
    for n in names + list(a.holdout):
        T[n], spec = load_task(where[n], dev, p_max, keep_on, a.native)
    if a.native:
        p_max = max(T[n]["p"].shape[1] for n in T)
        y_max = max(T[n]["y"].shape[1] for n in T)
        for n in T:
            T[n]["p"] = unify.pad_p(T[n]["p"], p_max).to(dev)
            T[n]["y"] = unify.pad_p(T[n]["y"], y_max).to(dev)
    d_feat = T[names[0]]["f"].shape[1]
    y_dim = T[names[0]]["y"].shape[1]
    print(f"{len(names)} training + {len(a.holdout)} hold-out tasks, {sum(len(T[n]['f']) for n in T)} frames, {d_feat} features, proprio {p_max}, "
          f"chunk {y_dim}, loaded in {time.time() - t0:.0f} s", flush=True)
    # fixed standardisation from a sample of the training tasks' training frames
    # (accumulated task by task: 75 tasks x 2000 frames x 7680 features at once is 4.6 GB, which did not fit next to other jobs on the card)
    s1 = torch.zeros(d_feat, device=dev, dtype=torch.float64)
    s2 = torch.zeros_like(s1)
    cnt = 0
    for n in names:
        sel = T[n]["tr"][torch.randperm(len(T[n]["tr"]), device=T[n]["tr"].device)[:2000]]
        x = T[n]["f"][sel].to(dev).double()
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        cnt += len(x)
    mean64 = s1 / cnt
    f_mean = mean64.float()
    f_std = (((s2 / cnt - mean64 ** 2).clamp_min(0) * cnt / (cnt - 1)).sqrt()).float().clamp_min(1e-3)
    del s1, s2, mean64
    allp = torch.cat([T[n]["p"][T[n]["tr"].to(dev)] for n in names])
    p_mean, p_std = allp.mean(0), allp.std(0).clamp_min(1e-3)

    def inputs(n, idx, train):
        f = (T[n]["f"][idx.to(keep_on)].to(dev).float() - f_mean) / f_std
        if train and a.feat_dropout > 0:
            f = F.dropout(f, a.feat_dropout)
        return torch.cat([f, (T[n]["p"][idx.to(dev)] - p_mean) / p_std], dim=1)

    head = LowRankMLP(d_feat + p_max, y_dim, a.hidden, a.rank, not a.no_bias_delta, True).to(dev)
    lay = DeltaLayout(head.dims, a.rank, not a.no_bias_delta)
    latent = a.code_dim > 0
    if latent:  # latent-code experts: a task's network is the base plus (its K-number code z) @ U, with ONE decoder U shared by all tasks; the K numbers are what a writer writes
        U = nn.Parameter(torch.randn(a.code_dim, lay.numel, device=dev) * (0.1 / math.sqrt(a.code_dim)))
        Z = nn.Parameter(torch.zeros(len(names), a.code_dim, device=dev))  # zero start (the task is the base; the gradient reaches Z through U). A random N(0,1) start
        # left most of the code as noise (16 numbers moved by Adam at 3e-4 stay near their start), which no text could predict: leave-one-task-out ridge error 1.001
        zi = {n: i for i, n in enumerate(names)}
        extra = [U, Z]
    else:
        for n in names:
            head.add_task(n, dev)
        extra = []
    n_delta = lay.numel if latent else head.delta_numel(names[0])
    print(f"base {sum(q.numel() for q in head.base.parameters()) / 1e6:.2f} M, one delta {n_delta} numbers" + (f", latent code of {a.code_dim} numbers" if latent else ""), flush=True)
    all_params = list(head.parameters()) + extra
    log_alpha = None
    if use_meta or meta_eval:
        assert not latent and a.rank > 0, "the meta term needs free deltas on a shared B"
    if use_meta and a.meta_sgd:  # Meta-SGD: one inner learning rate per delta number, alpha = exp(log_alpha) (positive), trained by the outer optimiser
        log_alpha = nn.Parameter(torch.full((lay.numel,), math.log(a.meta_inner_lr), device=dev))
        all_params = all_params + [log_alpha]
    inner_lr = lambda: log_alpha.exp() if log_alpha is not None else a.meta_inner_lr
    if use_meta:
        print(f"meta term: {a.meta_tasks} tasks every {a.meta_every} steps, K {a.meta_inner_steps}, inner lr {a.meta_inner_lr}{' (Meta-SGD)' if a.meta_sgd else ''}, "
              f"support / query {a.meta_support} / {a.meta_query} frames, weight {a.meta_weight}", flush=True)
    opt = torch.optim.AdamW(all_params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))))
    k = a.frames_per_task

    def rows(n, split, size, random_rows=True):
        r = T[n][split]
        return r[torch.randint(len(r), (size,), device=r.device)] if random_rows else r[:size]

    def policy(group, xs, base_only=False):  # outputs [len(group), N, d_out] for the frames xs [len(group), N, d_in] of the tasks in `group`
        if base_only:
            return torch.stack([head(x) for x in xs])
        if latent:
            return forward_with_delta(head, xs, lay.unpack(Z[[zi[n] for n in group]] @ U))
        return torch.stack([head(x, n) for n, x in zip(group, xs)])

    @torch.no_grad()
    def validate(group, base_only=False):
        tot = 0.0
        for n in group:
            idx = rows(n, "va", 4096, False)
            tot += F.mse_loss(policy([n], inputs(n, idx, False)[None], base_only)[0], T[n]["y"][idx.to(dev)]).item()
        return tot / len(group)

    meta_sets = []
    if meta_eval:  # fixed support (training rows, own generator) / query (validation rows) frames of the held-out tasks
        for n in a.holdout:
            si, qi = kmeta.fixed_rows(T[n]["tr"], T[n]["va"], a.meta_support, a.seed + 12345)
            meta_sets.append((inputs(n, si, False), T[n]["y"][si.to(dev)], inputs(n, qi, False), T[n]["y"][qi.to(dev)]))

    def meta_report(step):
        if not meta_sets:
            return None
        aft, bef, _ = kmeta.fresh_delta_eval(head, lay, meta_sets, a.meta_inner_steps, inner_lr())
        print(f"  meta-eval (held-out, fresh delta, {a.meta_inner_steps} SGD steps at lr {a.meta_inner_lr}{' learned' if log_alpha is not None else ''}) "
              f"query mse {aft:.5f}  (zero delta {bef:.5f}) at step {step}", flush=True)
        return aft

    meta_run, meta_n, meta_hist, meta_skip = 0.0, 0, [], 0

    run, nrun, t0 = 0.0, 0, time.time()
    for step in range(1, a.steps + 1):
        group = random.sample(names, min(a.tasks_per_step, len(names)))  # (a library of fewer tasks than --tasks-per-step failed here)
        idxs = [rows(n, "tr", k) for n in group]
        xs = torch.stack([inputs(n, i, True) for n, i in zip(group, idxs)])
        ys = torch.stack([T[n]["y"][i.to(dev)] for n, i in zip(group, idxs)])
        loss = F.mse_loss(policy(group, xs), ys)  # equal frames per task: the mean of the tasks' mean squared errors
        total = loss
        if use_meta and step % a.meta_every == 0:  # kmn/meta.py: fresh zero deltas, K second-order inner steps on support rows, query on other rows
            mg = random.sample(names, min(a.meta_tasks, len(names)))
            ns = a.meta_support
            sel = []
            for n in mg:
                r = T[n]["tr"]
                sel.append(r[torch.randperm(len(r), device=r.device)[:ns + a.meta_query]])  # disjoint support / query rows
            sx = torch.stack([inputs(n, i[:ns], True) for n, i in zip(mg, sel)])
            sy = torch.stack([T[n]["y"][i[:ns].to(dev)] for n, i in zip(mg, sel)])
            qx = torch.stack([inputs(n, i[ns:], True) for n, i in zip(mg, sel)])
            qy = torch.stack([T[n]["y"][i[ns:].to(dev)] for n, i in zip(mg, sel)])
            dK = kmeta.inner_adapt(head, lay, sx, sy, a.meta_inner_steps, inner_lr(), True)
            lq = kmeta.per_task_mse(head, lay, dK, qx, qy).mean()
            if torch.isfinite(lq):  # an inner loop that diverged (too large an inner lr for a task) is skipped, not let into the base
                total = loss + a.meta_weight * lq
                meta_run, meta_n = meta_run + lq.item(), meta_n + 1
            else:
                meta_skip += 1
        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 5.0)
        opt.step()
        sched.step()
        run, nrun = run + loss.item(), nrun + 1
        if step % 500 == 0:
            extra_txt = ""
            if meta_n or meta_skip:
                extra_txt = f"  meta query mse {meta_run / max(1, meta_n):.5f}" + (f" (inner lr mean {log_alpha.exp().mean().item():.4g})" if log_alpha is not None else "")
                extra_txt += f", {meta_skip} non-finite skipped" if meta_skip else ""
                meta_run, meta_n, meta_skip = 0.0, 0, 0
            print(f"step {step} train mse {run / nrun:.5f}  {time.time() - t0:.0f} s{extra_txt}", flush=True)
            run, nrun = 0.0, 0
        if step % a.val_every == 0 or step == a.steps:
            head.eval()
            print(f"  validation (unseen episodes, training tasks) mse {validate(names):.5f}  (no delta {validate(names, True):.5f}) at step {step}", flush=True)
            if meta_eval:
                meta_hist.append((step, meta_report(step)))
            head.train()
    report = dict(feat_dir=a.feat_dir, rank=a.rank, hidden=a.hidden, bias_delta=not a.no_bias_delta, delta_numbers=n_delta,
                  steps=a.steps, train_val={n: validate([n]) for n in names}, hold={})
    head.requires_grad_(False)
    codes = {}
    if latent:
        U.requires_grad_(False)
        Z.requires_grad_(False)
        codes = {n: Z[zi[n]].detach().clone() for n in names}
    for n in a.holdout:  # delta-only fit of the held-out tasks on the frozen base and shared B (latent mode: only the K-number code on the frozen decoder)
        if latent:
            zh = nn.Parameter(Z.detach().mean(0).clone())
            params, lr0 = [zh], 2e-2
        else:
            head.add_task(n, dev)
            params, lr0 = head.task_parameters(n), 2e-3
            for q in params:
                q.requires_grad_(True)
        o2 = torch.optim.Adam(params, lr=lr0)
        s2 = torch.optim.lr_scheduler.CosineAnnealingLR(o2, a.adapt_steps, eta_min=lr0 / 50)
        for step in range(a.adapt_steps):
            idx = rows(n, "tr", 256)
            x, y = inputs(n, idx, True), T[n]["y"][idx.to(dev)]
            pred = forward_with_delta(head, x[None], lay.unpack((zh @ U)[None]))[0] if latent else head(x, n)
            loss = F.mse_loss(pred, y)
            o2.zero_grad(set_to_none=True)
            loss.backward()
            o2.step()
            s2.step()
        with torch.no_grad():
            idx = rows(n, "va", 4096, False)
            x, y = inputs(n, idx, False), T[n]["y"][idx.to(dev)]
            pred = forward_with_delta(head, x[None], lay.unpack((zh @ U)[None]))[0] if latent else head(x, n)
            report["hold"][n] = dict(delta=F.mse_loss(pred, y).item(), base_only=F.mse_loss(head(x), y).item())
        if latent:
            codes[n] = zh.detach().clone()
        print(f"hold-out {n}: validation mse {report['hold'][n]['delta']:.5f} (no delta {report['hold'][n]['base_only']:.5f})", flush=True)
    latent_info = None
    if latent:  # write every task's code-decoded delta into the usual per-task slots, so the closed-loop evaluation and the writer scripts read this fit like any other
        with torch.no_grad():
            for n in names + list(a.holdout):
                head.add_task(n, dev)
                lay.assign(head, n, codes[n].to(dev) @ U.detach())
        latent_info = dict(U=U.detach().cpu(), codes={n: c.cpu() for n, c in codes.items()}, K=a.code_dim)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ck = dict(model=head.state_dict(), norm=dict(mean=torch.cat([f_mean, p_mean]).cpu(), std=torch.cat([f_std, p_std]).cpu()), p_max=p_max,
              tasks=names + list(a.holdout),
              config=dict(d_in=d_feat + p_max, d_out=y_dim, hidden=a.hidden, rank=a.rank, bias_delta=not a.no_bias_delta, share_b=True, native=a.native,
                          act_in={n: T[n]["act_in"] for n in names + list(a.holdout)}),
              report=report, encoder=spec, steps=a.steps, latent=latent_info)
    if use_meta or meta_eval:  # (only then: the default checkpoint keeps its keys)
        ck["meta"] = dict(tasks=a.meta_tasks, inner_steps=a.meta_inner_steps, inner_lr=a.meta_inner_lr, meta_sgd=a.meta_sgd, support=a.meta_support,
                          query=a.meta_query, weight=a.meta_weight, every=a.meta_every, eval_history=meta_hist,
                          log_alpha=None if log_alpha is None else log_alpha.detach().cpu())
    torch.save(ck, a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
