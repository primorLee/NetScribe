"""Frozen-DINOv2 frames of a pure-PPO state expert's task for the writable-format library (shared base MLP + one small delta per task: the object
the writer writes). Every visited state is labelled with the expert's own per-step action (no action chunks: the later steps of a chunk label come
from states the expert reached later, not from what is executed). Per task (one process per task: ManiSkill allows one GPU simulation per process):
  * the environment is rebuilt from the expert's checkpoint (scripts/distill_vision_ppo.make_env: robot, control mode, --set overrides, episode length);
  * every batch of --n-envs full episodes is driven by one of --drivers: "expert" (the state expert itself), "student" (the task's end-to-end camera student of
    scripts/distill_vision_ppo.py, runs/vision_ppo/<task>/policy_final.pt: it visits the states a camera policy drifts into), or "library" (the task's network of a --fit library, base +
    delta on the DINOv2 features: the DAgger round of the library itself, and its closed-loop evaluation);
  * EVERY visited state is labelled with the expert's own per-step action (the expert reads the privileged state; no chunks);
  * kept per frame: f = DINOv2 features of the two cameras (fp16, kmn.dino.DinoEncoder), p = joint positions and velocities (+ the goal position where the cameras cannot see the goal,
    scripts/distill_vision_ppo.student_proprio), y = the expert's action, ep = episode number (ep % 10 == 9 is the validation split of scripts/fe_train.py), drv = index of the driver.
Output: --out <task>.pt for scripts/fe_train.py --native (with --base-feat the new frames are appended to an earlier file of the task: DAgger aggregation) and one JSON line per batch
in --eval-out (success_once / success_at_end of the driver; first10 = the 10-episode number of the project's protocol).

  python scripts/lib_collect_ppo.py --ckpt runs/<tag>/ckpt_final.pt --out runs/lib_ppo/feat_r0/<tag>.pt --drivers expert,student
  python scripts/lib_collect_ppo.py --ckpt runs/<tag>/ckpt_final.pt --fit runs/lib_ppo/fit_r0.pt --drivers library --seed 1000 --eval-out runs/lib_ppo/eval_r0.jsonl \
      --base-feat runs/lib_ppo/feat_r0/<tag>.pt --out runs/lib_ppo/feat_r1/<tag>.pt
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import distill_vision_ppo as dvp  # noqa: E402  (make_env, pick_cams, student_proprio)
import train_state_ppo as tsp  # noqa: E402  (Agent)
from kmn.dino import DinoEncoder  # noqa: E402
from kmn.lowrank import LowRankMLP, make_input  # noqa: E402
from kmn.vision import VisionPolicy, camera_obs  # noqa: E402


def load_library(path, dev):
    ck = torch.load(path, map_location=dev, weights_only=False)
    c = ck["config"]
    model = LowRankMLP(c["d_in"], c["d_out"], c["hidden"], c["rank"], c["bias_delta"], c.get("share_b", False)).to(dev)
    for n in ck["tasks"]:
        model.add_task(n, dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, {k: v.to(dev) for k, v in ck["norm"].items()}, ck["p_max"], ck["tasks"]


@torch.no_grad()
def run_batch(env, base_id, T, seed, cams, enc, actor, drive, record):
    """One batch of full episodes from reset(seed). drive(im, f, p, expert_action) -> the executed action. Returns (f, p, y) of every step (episode-major order) and the statistics."""
    u = env.unwrapped
    obs, _ = env.reset(seed=seed, options=dict(reconfigure=True))
    n = obs["state"].shape[0]
    once = torch.zeros(n, dtype=torch.bool, device=obs["state"].device)
    s = once
    fs, ps, ys = [], [], []
    for _ in range(T):
        im, p = camera_obs(obs, cams), dvp.student_proprio(u, base_id)
        f = enc(im)
        ta = actor(obs["state"].float()).clamp(-1.0, 1.0)
        a = drive(im, f, p, ta)
        if record:
            fs.append(f.half().cpu())
            ps.append(p.cpu())
            ys.append(ta.cpu())
        obs, _, _, _, info = env.step(a)
        s = info["success"].bool()
        once |= s
    stats = dict(success_once=once.float().mean().item(), success_at_end=s.float().mean().item(), success_once_first10=once[:10].float().mean().item(),
                 success_at_end_first10=s[:10].float().mean().item(), n=int(n))
    if not record:
        return None, stats
    # [T, n, .] -> episode-major [n * T, .]
    return tuple(torch.stack(x, 1).flatten(0, 1) for x in (fs, ps, ys)), stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="the state expert: <dir>/<task>/ckpt_final.pt of scripts/train_state_ppo.py")
    p.add_argument("--task", default=None, help="the task's name in the library (default: the checkpoint's folder name)")
    p.add_argument("--out", default=None, help="feature file to write (omit: evaluation only)")
    p.add_argument("--base-feat", default=None, help="an earlier feature file of this task: the new frames are appended to its frames (DAgger aggregation)")
    p.add_argument("--drivers", default="expert,student", help="comma list of expert / student / library: one batch of episodes each")
    p.add_argument("--student", default=None, help="default runs/vision_ppo/<task>/policy_final.pt")
    p.add_argument("--fit", default=None, help="the library (scripts/fe_train.py --native) for the driver 'library'")
    p.add_argument("--no-delta", action="store_true", help="driver 'library': the base alone")
    p.add_argument("--dino", default=os.environ.get("DINOV2_DIR", "facebook/dinov2-base"), help="DINOv2 weights: a local folder or a Hugging Face model id (env DINOV2_DIR)")
    p.add_argument("--grid", type=int, default=2)
    p.add_argument("--proj", default=None, help="fixed linear compression of the features (scripts/lib_pca.py): applied right after the encoder, the stored / fitted features are the projected ones")
    p.add_argument("--n-envs", type=int, default=64)
    p.add_argument("--img", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-out", default=None)
    p.add_argument("--label", default="", help="free text copied into the --eval-out lines (e.g. the round)")
    a = p.parse_args()
    t0 = time.time()
    task = a.task or os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    drivers = [d for d in a.drivers.split(",") if d]
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    c = ck["args"]
    torch.manual_seed(a.seed)
    env, T = dvp.make_env(c, a.n_envs, a.img)
    u = env.unwrapped
    dev = u.device
    cams = dvp.pick_cams(u)
    # two-arm tasks (TwoRobotPickCube / TwoRobotStackCube): scene + both wrist cameras, 3 x 5 x 768 features like Meta-World's three cameras
    assert len(cams) in (2, 3), f"scene + one wrist camera per arm expected, got {cams}"
    base_id = c["env_id"]
    obs, _ = env.reset(seed=a.seed)
    obs_dim, act_dim = int(obs["state"].shape[-1]), int(env.action_space.shape[-1])
    assert obs_dim == ck["obs_dim"] and act_dim == ck["act_dim"], f"state / action size mismatch: env {obs_dim}/{act_dim}, checkpoint {ck['obs_dim']}/{ck['act_dim']}"
    agent = tsp.agent_for(ck).to(dev)  # the sizes of the teacher checkpoint (big teachers: --hidden / --layers)
    sd = ck["model"]
    if any(k.startswith("actor_mean.base.") for k in sd):
        # residual PPO on a DAgger student (scripts/train_state_rppo.py, rr_*): mean = clamp(base(x), -1, 1) + scale * res(x), scale 0.25 as
        # in scripts/train_state_rppo.py --residual-scale (not stored in the checkpoint; LIB_RESIDUAL_SCALE overrides). The collection's own success check shows a wrong scale.
        import copy

        base_net, res_net = agent.actor_mean, copy.deepcopy(agent.actor_mean)
        base_net.load_state_dict({k[len("actor_mean.base."):]: v for k, v in sd.items() if k.startswith("actor_mean.base.")})
        res_net.load_state_dict({k[len("actor_mean.res."):]: v for k, v in sd.items() if k.startswith("actor_mean.res.")})
        scale = float(os.environ.get("LIB_RESIDUAL_SCALE", "0.25"))

        class _ResidualMean(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base, self.res = base_net, res_net

            def forward(self, x):
                return self.base(x).clamp(-1.0, 1.0) + scale * self.res(x)

        agent.actor_mean = _ResidualMean().to(dev)
        print(f"residual expert: base + {scale} x residual", flush=True)
    else:
        agent.load_state_dict(sd)
    agent.eval()
    actor = agent.actor_mean
    dino = DinoEncoder(a.dino, n_cams=len(cams), grid=a.grid).to(dev).eval()
    enc = dino
    if a.proj:
        pj = torch.load(a.proj, map_location=dev, weights_only=False)
        assert pj["W"].shape[0] >= dino.out_dim, f"{a.proj} is for {pj['W'].shape[0]} features, the encoder gives {dino.out_dim}"

        def enc(im):  # zero-padded to the projection's length (a projection fitted over 2- and 3-camera tasks)
            f = dino(im)
            return (torch.nn.functional.pad(f, (0, pj["W"].shape[0] - f.shape[-1])) - pj["mean"]) @ pj["W"]
    prop_dim = dvp.student_proprio(u, base_id).shape[-1]

    def expert_drive(im, f, p, ta):
        return ta

    drive = {"expert": expert_drive}
    if "student" in drivers:
        sp = a.student or os.path.join("runs", "vision_ppo", task, "policy_final.pt")
        sk = torch.load(sp, map_location=dev, weights_only=False)
        student = VisionPolicy(len(cams), prop_dim=prop_dim, act_dim=act_dim, img=sk["args"].get("img", a.img)).to(dev)
        student.load_state_dict(sk["model"])
        student.eval()
        assert list(sk["cams"]) == list(cams), f"the student's cameras {sk['cams']} are not {cams}"

        def student_drive(im, f, p, ta):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return student(im, p).float().clamp(-1.0, 1.0)

        drive["student"] = student_drive
    if "library" in drivers:
        model, norm, p_max, lib_tasks = load_library(a.fit, dev)
        assert a.no_delta or task in lib_tasks, f"{task} is not in {a.fit}"

        def library_drive(im, f, p, ta):
            x = make_input(f.float(), p, norm, p_max)
            return model(x, None if a.no_delta else task)[:, :act_dim].clamp(-1.0, 1.0)

        drive["library"] = library_drive
    F_, P_, Y_, E_, D_, stats = [], [], [], [], [], []
    ep0 = 0
    if a.base_feat:
        b = torch.load(a.base_feat, map_location="cpu", weights_only=False)
        F_.append(b["f"]); P_.append(b["p"]); Y_.append(b["y"]); E_.append(b["ep"]); D_.append(b["drv"])
        ep0 = int(b["ep"].max()) + 1
        stats = list(b["stats"])
        drv0 = int(b["drv"].max()) + 1
    else:
        drv0 = 0
    for k, d in enumerate(drivers):
        frames, st = run_batch(env, base_id, T, a.seed * 1000 + k, cams, enc, actor, drive[d], a.out is not None)
        st.update(driver=d, task=task, seed=a.seed * 1000 + k, label=a.label, fit=a.fit if d == "library" else None, no_delta=a.no_delta if d == "library" else None, steps=T)
        stats.append(st)
        print("LIB_BATCH", json.dumps(st), flush=True)
        if a.eval_out:
            os.makedirs(os.path.dirname(os.path.abspath(a.eval_out)), exist_ok=True)
            with open(a.eval_out, "a") as fh:
                fh.write(json.dumps(st) + "\n")
        if frames is not None:
            f, pp, y = frames
            n = a.n_envs
            F_.append(f); P_.append(pp); Y_.append(y)
            E_.append(ep0 + torch.arange(n).repeat_interleave(T))
            D_.append(torch.full((n * T,), drv0 + k, dtype=torch.int64))
            ep0 += n
    if a.out:
        d = dict(f=torch.cat(F_), p=torch.cat(P_).float(), y=torch.cat(Y_).float(), ep=torch.cat(E_).long(), drv=torch.cat(D_), encoder=dino.spec(), proj=a.proj, task=task, suite="ppo", env_id=base_id,
                 robot=c.get("robot"), control_mode=c.get("control_mode"), overrides=c.get("set", []), ycb=c.get("ycb"), episode_len=T, cams=cams, act_dim=act_dim, teacher=a.ckpt,
                 stats=stats, lang=(type(u).__doc__ or "").strip())
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        torch.save(d, a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)
        print(f"LIB_SAVED {a.out}: {len(d['f'])} frames, {d['f'].shape[1]} features, proprio {d['p'].shape[1]}, action {act_dim}, {time.time() - t0:.0f} s", flush=True)
    print("LIB_COLLECT_DONE", task, flush=True)
    os._exit(0)  # the simulator's teardown can hang and keep the card's memory


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
