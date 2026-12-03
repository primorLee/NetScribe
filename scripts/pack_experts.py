"""Pack the ACTORS of the qualified state-PPO experts in a runs folder into a few files. Every
runs/<tag>/ckpt_final.pt also holds the critic and is about 1.2 MB; the actor alone in fp16 is about 0.3 MB, so 700 experts fit into about 200 MB.

For every runs/<tag>/eval/ent_hold_s0.jsonl of a qualified pure-PPO expert (last "rppo" / "nominal" line: success_once >= 0.5 and not aborted; tags f_, fs_, fd_ ManiSkill, m_ Meta-World,
d_ dm_control, g_ Gymnasium-Robotics, r_ robosuite; tags in runs/COUNT_IGNORE.txt are copies counted on another host and are skipped) it keeps every parameter that does not belong to the
critic (actor_mean.*, actor_logstd, and for the CPU benchmarks the observation normaliser mean / var / count, kept in fp32), the float weights in fp16, and what is needed to rebuild the task
(the arguments the trainer saved: env id / robot / control mode / object / --set overrides, or benchmark / task / controller / horizon) plus the evaluation numbers.
Output: <out>_partNN.pt (a torch dict {tag: {...}}, at most --per-file experts each, so that every file stays far below the 100 MB single-file limit of common hosts) and <out>_manifest.jsonl (no tensors).

  python scripts/pack_experts.py --out runs/joint/state_ppo_experts_<host>_<stamp>
Load an actor: sd = torch.load(file)[tag]["actor"]; the network is mlp(obs_dim, 256, 256, 256, act_dim) with tanh, scripts/train_state_ppo.py (ManiSkill: raw observation) or
scripts/train_state_ppo_cpu.py (benchmarks: (obs - mean) / sqrt(var + 1e-8), clamped to +-10).
"""

import argparse
import glob
import json
import os

import torch


def last_eval(path):
    last = None
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("policy") == "rppo" and r.get("condition") == "nominal" and r.get("success_once") is not None:
            last = r
    return last


def hold_end(runs, tag, line):
    """success_at_end that can be trusted (see scripts/train_state_ppo.py step_success): the line's own when it has end_ok or is not a ManiSkill pure-PPO run, else the re-evaluation's."""
    if not tag.startswith(("f_", "fs_", "fd_", "fh_")) or line.get("end_ok"):
        return line.get("success_at_end")
    try:
        rows = [json.loads(x) for x in open(os.path.join(runs, tag, "eval", "hold_end.jsonl")) if x.strip()]
        return rows[-1]["success_at_end"] if rows else None
    except (OSError, ValueError, KeyError):
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="output prefix, e.g. runs/joint/state_ppo_experts_156_1109")
    p.add_argument("--runs", default="runs")
    p.add_argument("--prefixes", default="f_,fs_,fd_,fh_,m_,d_,g_,r_,i_")
    p.add_argument("--per-file", type=int, default=200)
    p.add_argument("--exclude-manifests", default="", help="glob patterns (comma separated) of the manifests of earlier packs: their tags are not packed again (a top-up pass)")
    a = p.parse_args()
    packed_before = set()
    for pat in [x for x in a.exclude_manifests.split(",") if x]:
        for mf in glob.glob(pat):
            for line in open(mf):
                if line.strip():
                    packed_before.add(json.loads(line)["tag"])
    try:
        ignore = set(line.strip() for line in open(os.path.join(a.runs, "COUNT_IGNORE.txt")) if line.strip())
    except OSError:
        ignore = set()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    chunk, files, manifest, n_actor_bytes = {}, [], [], 0

    def flush():
        nonlocal chunk
        if chunk:
            path = "%s_part%02d.pt" % (a.out, len(files) + 1)
            torch.save(chunk, path)
            files.append(path)
            chunk = {}

    for ev in sorted(glob.glob(os.path.join(a.runs, "*", "eval", "ent_hold_s0.jsonl"))):
        tag = os.path.basename(os.path.dirname(os.path.dirname(ev)))
        if tag in ignore or tag in packed_before or not tag.startswith(tuple(a.prefixes.split(","))) or tag.startswith(("g_pick_cube", "g_ycb_")):
            continue
        r = last_eval(ev)
        ck = os.path.join(a.runs, tag, "ckpt_final.pt")
        if r is None or r.get("aborted") or r["success_once"] < 0.5 or not os.path.isfile(ck):
            continue
        c = torch.load(ck, map_location="cpu", weights_only=False)
        actor = {}
        for k, v in c["model"].items():
            if k.startswith("critic."):
                continue
            actor[k] = v.half() if (v.is_floating_point() and k not in ("mean", "var", "count") and "normalizer" not in k) else v.clone()  # the observation normaliser statistics stay fp32
        cfg = {k: v for k, v in c.get("args", {}).items() if k in ("env_id", "robot", "control_mode", "ycb", "set", "reward_mode", "episode_len", "bm", "task", "controller", "horizon", "seed")}
        meta = dict(tag=tag, obs_dim=c["obs_dim"], act_dim=c["act_dim"], args=cfg, success_once=r["success_once"], success_at_end=hold_end(a.runs, tag, r), steps=c.get("global_step"))
        if "act_low" in c:
            meta["act_low"], meta["act_high"] = [float(x) for x in c["act_low"]], [float(x) for x in c["act_high"]]
        chunk[tag] = dict(actor=actor, **meta)
        manifest.append(meta)
        n_actor_bytes += sum(v.numel() * v.element_size() for v in actor.values())
        if len(chunk) >= a.per_file:
            flush()
    flush()
    with open(a.out + "_manifest.jsonl", "w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    print("packed %d experts into %d files (%.1f MB of actor tensors): %s" % (len(manifest), len(files), n_actor_bytes / 1e6, " ".join(files)))


if __name__ == "__main__":
    main()
