"""One DAgger round (Ross et al. 2011, arXiv 1011.0686; the same device as scripts/run_vision_dagger.py of this project) for the ManiSkill3 expert networks on frozen DINOv2 features: the
CURRENT expert of every task (library base + the task's delta, a scripts/fe_train.py checkpoint) drives GPU-parallel camera environments, the scripted teacher (kmn/teachers, reads the
simulator) labels every state the expert visits (the label chunk of a state = the teacher's actions at this and the next 3 visited states, as in scripts/run_vision_dagger.py), and the new
frames are appended to the task's earlier frames. Output: one merged feature file per task in --out-dir, the same format as scripts/ms_features.py (new episodes get new episode ids, so
the validation split ep % 10 == 9 also gets DAgger episodes); the experts are then refitted on the merged files (scripts/fe_train.py) and the next round starts from that fit.
Why: the pilot experts, fitted on teacher demonstrations (with DART noise) only, leave the states the teacher visits and fail on the grasp / stack / insert tasks; the states the experts
themselves reach, labelled by the teacher, are exactly what is missing.

  python scripts/ms_dagger.py --fit runs/ms/pilot_fit.pt --env PickCube-v1 --src-dir runs/ms/dino --out-dir runs/ms/dino_r1 --round 1
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kmn import msdata, msenv, policy_artifact, unify  # noqa: E402
from kmn.dino import encoder_from_spec  # noqa: E402
from kmn.lowrank import LowRankMLP, make_input  # noqa: E402


def offset_episode_ids(existing, new):
    """Move exact rollout episode ids after the ids already present in a cache.

    `new` may contain gaps after frame subsampling; keeping those gaps is harmless,
    while inventing episode boundaries from an average length can put frames from
    one real episode on both sides of the ep % 10 validation split.
    """
    if existing.ndim != 1 or new.ndim != 1:
        raise ValueError("episode ids must be one-dimensional")
    if new.numel() == 0:
        return new.to(dtype=existing.dtype)
    if new.min().item() < 0:
        raise ValueError("episode ids must be non-negative")
    start = int(existing.max()) + 1 if existing.numel() else 0
    return new.to(dtype=existing.dtype) + start


def validate_legacy_dagger_source(source, checkpoint, task):
    """Fail closed before rollout when legacy merging would corrupt provenance."""
    schema = policy_artifact.task_input_schema(checkpoint, task)
    extended = any(key in source for key in ("clean_action", "executed_action", "raw_proprio", "t"))
    if schema is not None or source.get("action_source") is not None or extended:
        raise ValueError(
            "W1/provenance cache requires DAgger support with the same W1 teacher "
            "and complete extended records; this legacy scripted-teacher DAgger entry is not compatible"
        )


def policy_proprio(unwrapped, cfg, checkpoint, task):
    """Return (cache p, model p); explicit adapters never leak into cache p."""
    rel_goal = policy_artifact.maniskill_rel_goal(checkpoint, task)
    raw = msenv.state(unwrapped, cfg, rel_goal)
    return raw, policy_artifact.maniskill_task_proprio(checkpoint, task, raw)


@torch.no_grad()
def rollout(env, cams, cfg, task, model, norm, checkpoint, enc, n_envs, seed, n_exec, model_id, max_frames):
    """One batch of episodes of the expert, labelled by the teacher -> (frames dict or None, student success_once). Episodes end at the first success; the others run to the limit."""
    from kmn.teachers import spec
    from kmn.vision import camera_obs

    u = env.unwrapped
    env_id = u.spec.id
    teacher = cfg["teacher"](env)
    obs = msenv.reset(env, seed, model_id)
    dev = u.device
    T = cfg["max_steps"]
    fs, ps, ys, alive = [], [], [], []
    once = torch.zeros(n_envs, dtype=torch.bool, device=dev)
    first = torch.full((n_envs,), T, dtype=torch.long, device=dev)
    chunk = None
    for t in range(T):
        im = camera_obs(obs, cams)
        f = enc(im)
        raw_st, model_st = policy_proprio(u, cfg, checkpoint, task)
        a_star = teacher.act().float().clamp(-1.0, 1.0)
        if not torch.isfinite(a_star).all():
            raise ValueError("the teacher returned non-finite actions")
        if t % n_exec == 0:  # the expert looks and plans every n_exec steps
            chunk = model(make_input(f, model_st, norm, checkpoint["p_max"]), task)[:, :unify.CHUNK * msdata.ACT].clamp(-1.0, 1.0).reshape(-1, unify.CHUNK, msdata.ACT)
        act = chunk[:, t % n_exec].clone()
        act[:, 6] = torch.where(act[:, 6] > 0, 1.0, -1.0)
        fs.append(f.half())
        ps.append(raw_st)
        ys.append(a_star)
        alive.append(~once)
        obs, _, _, _, info = env.step(act)
        s = info["success"].bool()
        first[s & ~once] = t + 1
        once |= s
        if once.all():
            break
    F_, P_, Y_, A_ = torch.stack(fs, 1), torch.stack(ps, 1), torch.stack(ys, 1), torch.stack(alive, 1)
    out = dict(f=[], p=[], y=[], ep=[])
    for i in range(n_envs):
        L = int(A_[i].sum())  # the steps taken before the first success (all T of them when it never succeeded)
        if L == 0:
            continue
        out["f"].append(F_[i, :L].cpu())
        out["p"].append(P_[i, :L].cpu())
        out["y"].append(torch.from_numpy(msdata.chunk_labels(Y_[i, :L].cpu().numpy())))
        out["ep"].append(torch.full((L,), i, dtype=torch.int64))
    d = {k: torch.cat(v) for k, v in out.items()}
    if len(d["f"]) > max_frames:  # a failing expert stands still for most of its episodes: keep a uniform subset of its frames
        keep = torch.randperm(len(d["f"]), generator=torch.Generator().manual_seed(seed))[:max_frames].sort().values
        d = {k: v[keep] for k, v in d.items()}
    return d, float(once.float().mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fit", required=True)
    p.add_argument("--env", required=True)
    p.add_argument("--tasks", nargs="*", default=None, help="'ms__...' names; default: every task of this environment kind in the fit")
    p.add_argument("--src-dir", required=True, help="the feature files the fit was made on (the earlier rounds' frames are in them)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--round", type=int, required=True, help="the round number (seeds the initial states: 100 + round, the evaluation uses 10000)")
    p.add_argument("--n-envs", type=int, default=192)
    p.add_argument("--exec", type=int, default=4)
    p.add_argument("--max-frames", type=int, default=12000, help="new frames kept per task")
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
    tasks = a.tasks or [n for n in ck["tasks"] if n.startswith("ms__") and msdata.split_id(n)[0] == a.env]
    os.makedirs(a.out_dir, exist_ok=True)
    env, cams, cfg = msenv.make_env(a.env, a.n_envs)
    for task in tasks:
        out = os.path.join(a.out_dir, task + ".pt")
        if os.path.exists(out):
            print(task, "exists, skipped", flush=True)
            continue
        src = torch.load(os.path.join(a.src_dir, task + ".pt"), map_location="cpu", weights_only=False)
        schema = policy_artifact.task_input_schema(ck, task)
        if schema is not None and src.get("carrier", {}).get("input_schema") != schema:
            raise ValueError(f"source cache input schema does not match checkpoint for {task}")
        validate_legacy_dagger_source(src, ck, task)
        _, mid = msdata.split_id(task)
        t0 = time.time()
        try:
            new, succ = rollout(env, cams, cfg, task, model, norm, ck, enc, a.n_envs, 100 + a.round, a.exec, mid, a.max_frames)
        except Exception as e:
            print(f"{task}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        p_dim = src["p"].shape[1]
        new_p = new["p"][:, :p_dim] if new["p"].shape[1] >= p_dim else torch.nn.functional.pad(new["p"], (0, p_dim - new["p"].shape[1]))
        n_new = len(new["f"])
        ep_new = offset_episode_ids(src["ep"], new["ep"])
        merged = dict(src)
        merged["f"] = torch.cat([src["f"], new["f"]])
        merged["p"] = torch.cat([src["p"], new_p])
        merged["y"] = torch.cat([src["y"], new["y"]])
        merged["ep"] = torch.cat([src["ep"], ep_new])
        merged["dagger"] = list(src.get("dagger", [])) + [dict(round=a.round, fit=a.fit, student_success=succ, new_frames=n_new, exec=a.exec)]
        torch.save(merged, out + ".tmp")
        os.replace(out + ".tmp", out)
        print(f"{task}: round {a.round}, the expert itself succeeds in {succ:.2f} of {a.n_envs} episodes, +{n_new} frames ({len(src['f'])} -> {len(merged['f'])}), {time.time() - t0:.0f} s", flush=True)
    print("MS_DAGGER_DONE", a.env, flush=True)


if __name__ == "__main__":
    main()
