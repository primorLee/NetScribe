"""Pack the VISUAL STUDENTS in a runs folder into a few files. Every runs/vision_ppo/<tag>/ with a policy_final.pt and an evaluation line
(runs/vision_ppo/<tag>/eval/ent_hold_s0.jsonl, policy "student") is one student: kmn.vision.VisionPolicy weights (a small CNN per camera + MLP head, 0.93 M parameters, 3.7 MB in fp32) distilled
from the state expert <tag> of scripts/train_state_ppo*.py / scripts/train_state_ppo_isaac.py. The floating weights are kept in fp16 (1.9 MB per student; the students are trained in bf16),
the proprio normaliser (prop_mean, prop_std) in fp32; what is needed to rebuild the policy (cameras, action / proprio sizes, image size) and the task (benchmark, environment, robot, control
mode, object, --set overrides, episode length) and the evaluation numbers are stored beside them.
Output: <out>_partNN.pt (a torch dict {tag: {...}}, at most --per-file students each, at most --max-files files per call so that one transfer stays below 400 MB) and <out>_manifest.jsonl (no
tensors). Students whose tag is in a manifest named by --exclude-manifests (glob patterns, comma separated: the earlier packs) are skipped, so repeated calls pack only new students.
Smoke tests (tags starting with smoke) are not packed.
  python scripts/pack_students.py --out runs/joint/visual_students_<stamp> --exclude-manifests 'runs/joint/visual_students_*_manifest.jsonl'
Load one: d = torch.load(part)[tag]; m = kmn.vision.VisionPolicy(len(d["cams"]), prop_dim=d["prop_dim"], act_dim=d["act_dim"], img=d["img"]); m.load_state_dict({k: v.float() for k, v in d["model"].items()}).
"""

import argparse
import glob
import json
import os

import torch


def last_student(path):
    last = None
    for line in open(path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("policy") == "student" and r.get("success_once") is not None:
            last = r
    return last


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--root", default="runs/vision_ppo")
    p.add_argument("--per-file", type=int, default=40, help="students per part file: about 1.9 MB each, so 40 stay at about 75 MB (below the 100 MB single-file limit of common hosts)")
    p.add_argument("--max-files", type=int, default=4, help="0: no limit; 4 x 40 students = about 300 MB per transfer")
    p.add_argument("--exclude-manifests", default="")
    a = p.parse_args()
    done = set()
    for pat in [x for x in a.exclude_manifests.split(",") if x]:
        for f in glob.glob(pat):
            for line in open(f):
                if line.strip():
                    done.add(json.loads(line)["tag"])
    todo = []
    for ev in sorted(glob.glob(os.path.join(a.root, "*", "eval", "ent_hold_s0.jsonl"))):
        tag = os.path.basename(os.path.dirname(os.path.dirname(ev)))
        if tag.startswith("smoke") or tag in done or not os.path.isfile(os.path.join(a.root, tag, "policy_final.pt")):
            continue
        r = last_student(ev)
        if r is not None:
            todo.append((tag, r))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    chunk, files, manifest, nbytes = {}, [], [], 0

    def flush():
        nonlocal chunk
        if chunk:
            path = "%s_part%02d.pt" % (a.out, len(files) + 1)
            torch.save(chunk, path)
            files.append(path)
            chunk = {}

    for tag, r in todo:
        if a.max_files and len(files) >= a.max_files:
            break
        c = torch.load(os.path.join(a.root, tag, "policy_final.pt"), map_location="cpu", weights_only=False)
        model = {k: (v.half() if (v.is_floating_point() and k not in ("prop_mean", "prop_std")) else v.clone()) for k, v in c["model"].items()}
        cfg = c.get("args", {})
        meta = dict(tag=tag, kind=r.get("kind"), bm=r.get("bm") or c.get("bm") or "maniskill", env_id=r.get("env_id"), robot=r.get("robot"), control_mode=r.get("control_mode"), object=r.get("object"),
                    overrides=r.get("overrides"), teacher=r.get("teacher"), cams=list(c.get("cams", r.get("cams", []))), act_dim=int(c["act_dim"]), prop_dim=int(model["prop_mean"].numel()),
                    img=int(c.get("img") or cfg.get("img") or 128), episode_len=cfg.get("episode_len") or cfg.get("horizon"), n_eval=r.get("n"), success_once=r.get("success_once"),
                    success_at_end=r.get("success_at_end"), success_once_first10=r.get("success_once_first10"), success_at_end_first10=r.get("success_at_end_first10"), frames=r.get("frames"),
                    rounds=r.get("rounds"), minutes=r.get("minutes"))
        chunk[tag] = dict(model=model, args={k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool, list, type(None)))}, **meta)
        manifest.append(meta)
        nbytes += sum(v.numel() * v.element_size() for v in model.values())
        if len(chunk) >= a.per_file:
            flush()
    flush()
    with open(a.out + "_manifest.jsonl", "w") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    print("packed %d students into %d files (%.1f MB of tensors); %d more students are not packed yet" % (len(manifest), len(files), nbytes / 1e6, len(todo) - len(manifest)))
    print("PACKED_FILES " + " ".join(files + [a.out + "_manifest.jsonl"] if manifest else []))


if __name__ == "__main__":
    main()
