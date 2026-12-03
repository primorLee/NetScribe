"""One DAgger round (Ross et al. 2011, arXiv 1011.0686) for the Meta-World expert networks on frozen DINOv2 features, the Meta-World counterpart of scripts/ms_dagger.py: the CURRENT expert of
every task (library base + the task's delta, a scripts/fe_train.py checkpoint) drives n parallel environments (kmn.mw.VecMW, rendering included, one action per step as scripts/mw_eval.py),
the scripted expert policy of Meta-World (which reads the full state) labels every state the expert visits (VecMW(expert=True).expert_actions), the label chunk of a state = the scripted
policy's actions at this and the next 3 visited states (kmn.mw.chunk_labels), and the new frames are appended to the task's earlier frames. Output: one merged feature file per task in
--out-dir (the format of scripts/mw_dino_features.py; new episodes get new ids, so the validation split ep % 10 == 9 also gets DAgger episodes).

  python scripts/mw_dagger.py --fit runs/joint/x.pt --src-dir runs/mw/dino --out-dir runs/mw/dino_r1 --round 1 [--tasks reach-v3 ...]
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kmn import mw, unify  # noqa: E402
from kmn.dino import encoder_from_spec  # noqa: E402
from kmn.lowrank import LowRankMLP, make_input  # noqa: E402


@torch.no_grad()
def rollout(task, model, norm, p_max, enc, n_envs, seed, max_steps, max_frames, egl_device, dev="cuda"):
    """n_envs episodes of the expert, labelled by the scripted policy -> (new frames dict, student success_once)."""
    venv = mw.VecMW(task, n_envs, seed=seed, egl_device=egl_device, expert=True)
    im, obs, _, _ = venv.reset([seed + i for i in range(n_envs)])
    done = np.zeros(n_envs, bool)
    succ = np.zeros(n_envs, bool)
    F_, P_, A_, ACT = [[] for _ in range(n_envs)], [[] for _ in range(n_envs)], [[] for _ in range(n_envs)], None
    for t in range(max_steps):
        f = enc(torch.from_numpy(im).to(dev))
        pr = mw.proprio(obs)
        x = make_input(f, torch.from_numpy(pr).to(dev), norm, p_max)
        raw = model(x, task)
        act = unify.native_action(raw, mw.ACT).clamp(-1.0, 1.0).cpu().numpy()
        fh = f.half().cpu()
        lab = venv.expert_actions  # the scripted policy's action at the state just observed
        for i in range(n_envs):
            if not done[i]:
                F_[i].append(fh[i])
                P_[i].append(pr[i])
                A_[i].append(lab[i])
        im, obs, s, d = venv.step(act, ~done)
        new = (s > 0) & ~done
        succ |= new
        done |= new | d
        if done.all():
            break
    venv.close()
    f_all, p_all, y_all = [], [], []
    for i in range(n_envs):
        if not F_[i]:
            continue
        f_all.append(torch.stack(F_[i]))
        p_all.append(torch.from_numpy(np.stack(P_[i])))
        y_all.append(torch.from_numpy(mw.chunk_labels(np.stack(A_[i]))))
    d = dict(f=torch.cat(f_all), p=torch.cat(p_all).float(), y=torch.cat(y_all).float())
    if len(d["f"]) > max_frames:  # a failing expert stands still for most of its episodes: keep a uniform subset of its frames
        keep = torch.randperm(len(d["f"]), generator=torch.Generator().manual_seed(seed))[:max_frames].sort().values
        d = {k: v[keep] for k, v in d.items()}
    return d, float(succ.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fit", required=True)
    p.add_argument("--tasks", nargs="*", default=None, help="Meta-World task names; default: every Meta-World task of the fit that is not held out")
    p.add_argument("--src-dir", required=True, help="the feature files the fit was made on (the earlier rounds' frames are in them)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--round", type=int, required=True, help="the round number (seeds the initial states: 100000 + 1000 * round; the evaluation uses 1,000,000)")
    p.add_argument("--n-envs", type=int, default=32)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--max-frames", type=int, default=9000, help="new frames kept per task")
    p.add_argument("--egl-device", type=int, default=0)
    a = p.parse_args()
    dev = "cuda"
    ck = torch.load(a.fit, map_location=dev, weights_only=False)
    c = ck["config"]
    model = LowRankMLP(c["d_in"], c["d_out"], c["hidden"], c["rank"], c["bias_delta"], c.get("share_b", False)).to(dev)
    for n in ck["tasks"]:
        model.add_task(n, dev)
    model.load_state_dict(ck["model"])
    model.eval()
    norm = {k: v.to(dev) for k, v in ck["norm"].items()}
    enc = encoder_from_spec(ck["encoder"], dev)
    hold = set(ck["report"]["hold"])
    tasks = a.tasks or [n for n in ck["tasks"] if "__" not in n and n not in hold]
    os.makedirs(a.out_dir, exist_ok=True)
    for task in tasks:
        out = os.path.join(a.out_dir, task + ".pt")
        if os.path.exists(out):
            print(task, "exists, skipped", flush=True)
            continue
        t0 = time.time()
        try:
            new, succ = rollout(task, model, norm, ck["p_max"], enc, a.n_envs, 100000 + 1000 * a.round, a.max_steps, a.max_frames, a.egl_device)
        except Exception as e:
            print(f"{task}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        src = torch.load(os.path.join(a.src_dir, task + ".pt"), map_location="cpu", weights_only=False)
        n_new = len(new["f"])
        ep0 = int(src["ep"].max()) + 1
        per = max(1, round(len(src["f"]) / max(1, ep0)))
        merged = dict(src)
        merged["f"] = torch.cat([src["f"], new["f"]])
        merged["p"] = torch.cat([src["p"], new["p"].to(src["p"].dtype)])
        merged["y"] = torch.cat([src["y"], new["y"].to(src["y"].dtype)])
        merged["ep"] = torch.cat([src["ep"], (ep0 + torch.arange(n_new) // per).to(src["ep"].dtype)])
        merged["dagger"] = list(src.get("dagger", [])) + [dict(round=a.round, fit=a.fit, student_success=succ, new_frames=n_new)]
        torch.save(merged, out + ".tmp")
        os.replace(out + ".tmp", out)
        print(f"{task}: round {a.round}, the expert itself succeeds in {succ:.2f} of {a.n_envs} episodes, +{n_new} frames ({len(src['f'])} -> {len(merged['f'])}), {time.time() - t0:.0f} s", flush=True)
    print("MW_DAGGER_DONE", flush=True)


if __name__ == "__main__":
    main()
