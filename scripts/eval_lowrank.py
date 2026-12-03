"""Closed-loop evaluation of a shared-base + low-rank-delta policy (scripts/fit_lowrank.py) for one task: the frozen camera encoders
of `--encoder-from` give the features, the task's delta turns the base MLP into its policy; the evaluation is the one of
run_vision_dagger.py (full episodes, the state expert's success criterion). Reports success_once / success_at_end.

  python scripts/eval_lowrank.py --lowrank runs/lowrank/r4.pt --env-id PokeCube-v1 --expert runs/poke/rppo_ent_hold_s0/ckpt_iter00300.pt \
    --encoder-from runs/vision/liftpeg_hold_s0/policy_round10.pt
"""

import argparse
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import run_vision_dagger as rvd  # noqa: E402
from kmn.lowrank import LowRankMLP, encode, make_input  # noqa: E402
from kmn.teachers import TASKS, spec  # noqa: E402
from kmn.vision import VisionPolicy, default_cams, make_vision_env, proprio  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lowrank", required=True)
    p.add_argument("--env-id", required=True, choices=list(TASKS))
    p.add_argument("--expert", required=True)
    p.add_argument("--encoder-from", default=None, help="default: the one recorded in the fit")
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--batches", type=int, default=1)
    p.add_argument("--eval-seed", type=int, default=1_000_000)
    p.add_argument("--img", type=int, default=128)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--no-delta", action="store_true", help="the base alone")
    a = p.parse_args()
    cfg = TASKS[a.env_id]
    T = a.max_steps or cfg["max_steps"]
    act = spec(a.env_id)["act_dim"]
    env = make_vision_env(a.env_id, a.num_envs, T, cfg["reward_mode"], img=a.img)
    cams = default_cams(env)
    dev = env.unwrapped.device
    obs, _ = env.reset(seed=a.eval_seed)
    expert = rvd.Expert(a.expert, obs["state"].shape[-1], dev, act)
    ck = torch.load(a.lowrank, map_location=dev, weights_only=False)
    c = ck["config"]
    model = LowRankMLP(c["d_in"], c["d_out"], c["hidden"], c["rank"], c["bias_delta"], c.get("share_b", False)).to(dev)
    for name in ck["tasks"]:
        model.add_task(name, dev)
    model.load_state_dict(ck["model"])
    model.eval()
    assert model.has_task(a.env_id), f"{a.env_id} has no delta in {a.lowrank} (tasks: {ck['tasks']})"
    norm = {k: v.to(dev) for k, v in ck["norm"].items()}
    enc_path = a.encoder_from or ck["encoder_from"]
    assert os.path.exists(enc_path), f"encoder checkpoint {enc_path} not found: pass --encoder-from"
    pol = VisionPolicy(len(cams), prop_dim=proprio(env.unwrapped).shape[-1], act_dim=rvd.CHUNK * act, img=a.img).to(dev)
    sd = torch.load(enc_path, map_location=dev)["model"]
    pol.enc.load_state_dict({k[len("enc."):]: v for k, v in sd.items() if k.startswith("enc.")})
    pol.eval()

    @torch.no_grad()
    def student(im, pr):
        x = make_input(encode(pol.enc, im, dev), pr.float(), norm, ck["p_max"])
        return model(x, None if a.no_delta else a.env_id).view(-1, rvd.CHUNK, act).clamp(-1.0, 1.0)

    rows = []
    for b in range(a.batches):
        _, st = rvd.collect(env, a.eval_seed + b, T, student, expert, cams, record=False)
        rows.append(st)
    mean = {k: sum(r[k] for r in rows if r.get(k) is not None) / len(rows) for k in ("success_once", "success_at_end")}
    print("EVAL", json.dumps(dict(env=a.env_id, lowrank=a.lowrank, encoder_from=enc_path, no_delta=a.no_delta, rows=rows, mean=mean)), flush=True)
    env.close()


if __name__ == "__main__":
    main()
