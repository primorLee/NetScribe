"""Visual distillation of a pure-PPO state expert of a CPU benchmark (Meta-World, robosuite): the same DAgger recipe as scripts/distill_vision_ppo.py
(ManiSkill), on the adapters of kmn/cpu_vision_envs.py. The expert is a scripts/train_state_ppo_cpu.py checkpoint (runs/<tag>/ckpt_final.pt: 3 x 256 tanh MLP over the benchmark's privileged
state vector with its observation normaliser, per-step actions in [-1, 1] mapped to the benchmark's action range); the student (kmn.vision.VisionPolicy: one small CNN per camera with spatial
softmax + the proprio vector of kmn/cpu_vision_envs.py) never sees the privileged state. Round 0 is driven by the expert, later rounds by the student; every visited state is labelled with the
expert's action; frames are aggregated in a ring buffer (round 0's expert frames are kept) and the student keeps training on all of them (bf16, MSE, random-shift augmentation).
Evaluation: the student alone for one full episode in every environment, --eval-passes times (success_once, success_at_end over all of them; success_once_first10 = the first 10 episodes of the
first pass = the project's 10-episode protocol). Meta-World: the environments draw their goal / object positions from the benchmark's 50 fixed training positions (kmn.cpu_envs.Metaworld, as the
experts' own evaluation did).
Output (<out> = runs/vision_ppo/<tag>): policy_final.pt (model, args, rounds, cams, act_dim, bm, prop_dim, img), history.json, args.json, eval/ent_hold_s0.jsonl (policy "student", kind
"visual_dagger_ppo", bm "metaworld" / "robosuite"). Run in a Python environment with CUDA torch, mujoco, robosuite and Meta-World, MUJOCO_GL=egl, CUDA_VISIBLE_DEVICES=<gpu> MUJOCO_EGL_DEVICE_ID=<gpu>:
  python scripts/distill_vision_cpu.py --ckpt runs/m_reach_v3/ckpt_final.pt --out runs/vision_ppo/m_reach_v3
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="runs/<tag>/ckpt_final.pt of scripts/train_state_ppo_cpu.py")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-envs", type=int, default=32)
    p.add_argument("--per-worker", type=int, default=2, help="environments per simulator process")
    p.add_argument("--rounds", type=int, default=6, help="DAgger rounds after round 0")
    p.add_argument("--grad-steps0", type=int, default=8000, help="gradient steps after round 0")
    p.add_argument("--grad-steps", type=int, default=3000, help="gradient steps after every later round")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--img", type=int, default=0, help="0: the benchmark's default (Meta-World 96, robosuite 128)")
    p.add_argument("--cams", default="", help="comma separated camera names; default: Meta-World corner2,topview; robosuite agentview,robot0_eye_in_hand (Meta-World also has behindGripper, gripperPOV, corner, corner3)")
    p.add_argument("--eval-passes", type=int, default=2)
    p.add_argument("--gpu-data-gb", type=float, default=6.0, help="keep frames on the GPU up to this size")
    p.add_argument("--max-frames", type=int, default=100_000, help="frame buffer size (host memory)")
    return p.parse_args()


class Frames:
    """Aggregated (images, proprio, expert action) in a preallocated ring buffer (as scripts/distill_vision_ppo.py): when full, the oldest student frames are overwritten, round 0's expert
    frames are kept; images live in host memory, mirrored on the GPU while they fit gpu_gb."""

    def __init__(self, dev, gpu_gb, max_frames):
        self.dev, self.gpu_gb, self.cap = dev, gpu_gb, max_frames
        self.imgs = self.props = self.labels = self.gpu_imgs = None
        self.n, self.keep, self.cursor, self.overwritten = 0, 0, 0, 0

    def add(self, imgs, props, labels, keep=False):
        if self.imgs is None:
            self.imgs = torch.empty((self.cap,) + imgs.shape[1:], dtype=imgs.dtype)
            self.props = torch.empty((self.cap,) + props.shape[1:], dtype=props.dtype, device=self.dev)
            self.labels = torch.empty((self.cap,) + labels.shape[1:], dtype=labels.dtype, device=self.dev)
        s = 0
        while s < imgs.shape[0]:
            m = min(4096, imgs.shape[0] - s)
            if self.n < self.cap:
                m = min(m, self.cap - self.n)
                pos = torch.arange(self.n, self.n + m)
                self.n += m
            else:
                span = self.cap - self.keep
                pos = self.keep + (self.cursor + torch.arange(m)) % span
                self.cursor = (self.cursor + m) % span
                self.overwritten += m
            self.imgs[pos] = imgs[s:s + m]
            self.props[pos.to(self.dev)] = props[s:s + m].to(self.dev)
            self.labels[pos.to(self.dev)] = labels[s:s + m].to(self.dev)
            s += m
        if keep:
            self.keep = self.n
        self.gpu_imgs = None
        torch.cuda.empty_cache()
        if self.n * self.imgs[0].numel() / 1e9 <= self.gpu_gb:
            self.gpu_imgs = self.imgs[:self.n].to(self.dev)

    def __len__(self):
        return self.n

    def batch(self, b):
        idx = torch.randint(0, self.n, (b,), device=self.dev)
        im = self.gpu_imgs[idx] if self.gpu_imgs is not None else self.imgs[idx.cpu()].pin_memory().to(self.dev, non_blocking=True)
        return im, self.props[idx], self.labels[idx]


def train(policy, opt, data, steps, batch, step0, log):
    policy.train()
    t0 = time.time()
    for i in range(steps):
        im, pr, lab = data.batch(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = policy(im, pr, augment=True)
        loss = (pred.float().view_as(lab) - lab).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if i % 1000 == 0 or i == steps - 1:
            log.write(json.dumps(dict(step=step0 + i, loss=round(loss.item(), 6))) + "\n")
            log.flush()
    policy.eval()
    return loss.item(), time.time() - t0


@torch.no_grad()
def collect(vec, T, student, agent, lo, hi, dev, record=True):
    """One batch of full episodes from reset, driven by the expert (student None) or the student; every visited state is labelled with the expert's action (the expert reads the privileged
    state vector). Returns (images [n*T..], proprio, labels) of every step (if record) and the success statistics."""
    state, im, pr = vec.reset()
    n = vec.n
    once = np.zeros(n, bool)
    s = once
    IM, PR, LB = [], [], []
    for _ in range(T):
        st = torch.as_tensor(state, device=dev)
        ta = agent.actor_mean(agent.norm(st)).clamp(-1.0, 1.0)
        if student is None:
            a = ta
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a = student(torch.as_tensor(im, device=dev), torch.as_tensor(pr, device=dev)).float().clamp(-1.0, 1.0)
        if record:
            IM.append(torch.as_tensor(im))
            PR.append(torch.as_tensor(pr))
            LB.append(ta.cpu())
        state, im, pr, _, done, succ = vec.step(lo + (a.cpu().numpy() + 1.0) * 0.5 * (hi - lo))
        once |= succ
        s = succ
    stats = dict(success_once=float(once.mean()), success_at_end=float(s.mean()), success_once_first10=float(once[:10].mean()), success_at_end_first10=float(s[:10].mean()), n=int(n))
    if not record:
        return None, stats, once, s
    return (torch.cat(IM), torch.cat(PR), torch.cat(LB)), stats, once, s


def main():
    args = parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    c = ck["args"]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    spec = (c["bm"], c["task"], c["robot"], c["horizon"], c["controller"])
    from kmn.cpu_vision_envs import VisionVec

    t_start = time.time()
    cams = [x for x in args.cams.split(",") if x] or (["corner2", "topview"] if c["bm"] == "metaworld" else ["agentview", "robot0_eye_in_hand"])
    vec = VisionVec(spec, args.num_envs, img=args.img, cams=tuple(cams), per_worker=args.per_worker)  # forks the simulator processes: before anything touches CUDA
    img = args.img or (96 if c["bm"] == "metaworld" else 128)
    T = int(vec.horizon)
    import train_state_ppo_cpu as tcpu  # noqa: E402  (Agent)
    from kmn.vision import VisionPolicy  # noqa: E402

    dev = torch.device("cuda")
    obs_dim, act_dim = int(ck["obs_dim"]), int(ck["act_dim"])
    assert vec.obs_dim == obs_dim, f"state size mismatch: env {vec.obs_dim}, checkpoint {obs_dim}"
    lo = np.asarray(ck["act_low"], np.float32)
    hi = np.asarray(ck["act_high"], np.float32)
    agent = tcpu.Agent(obs_dim, act_dim).to(dev)
    agent.load_state_dict(ck["model"])
    agent.eval()
    os.makedirs(args.out, exist_ok=True)
    cfg = dict(vars(args), expert_env="%s:%s" % (c["bm"], c["task"]), bm=c["bm"], task=c["task"], robot=c["robot"], controller=c["controller"], horizon=T, cams=cams, img=img, prop_dim=int(vec.prop_dim))
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    log = open(os.path.join(args.out, "train_loss.jsonl"), "a")
    policy = VisionPolicy(len(cams), prop_dim=vec.prop_dim, act_dim=act_dim, img=img).to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    data = Frames(dev, args.gpu_data_gb, args.max_frames)
    history, step = [], 0
    for rnd in range(args.rounds + 1):
        t0 = time.time()
        frames, roll, _, _ = collect(vec, T, None if rnd == 0 else policy, agent, lo, hi, dev)
        im, pr, lab = frames
        if rnd == 0:
            policy.prop_mean.copy_(pr.mean(0).to(dev))
            policy.prop_std.copy_(pr.std(0).clamp_min(1e-3).to(dev))
        data.add(im, pr, lab, keep=rnd == 0)
        del frames, im, pr, lab
        t_collect = time.time() - t0
        n_steps = args.grad_steps0 if rnd == 0 else args.grad_steps
        loss, t_train = train(policy, opt, data, n_steps, args.batch, step, log)
        step += n_steps
        rec = dict(round=rnd, rollout_policy="expert" if rnd == 0 else "student", rollout=roll, n_frames=len(data), final_loss=loss, t_collect=round(t_collect, 1), t_train=round(t_train, 1),
                   minutes=round((time.time() - t_start) / 60, 1))
        history.append(rec)
        print(json.dumps(rec), flush=True)
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
    onces, ends, first10 = [], [], None
    for k in range(args.eval_passes):  # the student alone, fresh episodes (every environment's own random stream continues)
        _, ev, once, end = collect(vec, T, policy, agent, lo, hi, dev, record=False)
        onces.append(once)
        ends.append(end)
        if first10 is None:
            first10 = ev
    once, end = np.concatenate(onces), np.concatenate(ends)
    torch.save(dict(model=policy.state_dict(), args=cfg, rounds=args.rounds, cams=cams, act_dim=act_dim, bm=c["bm"], prop_dim=int(vec.prop_dim), img=img), os.path.join(args.out, "policy_final.pt"))
    r = dict(env_id="%s:%s" % (c["bm"], c["task"]), bm=c["bm"], robot=c["robot"], control_mode=c["controller"], object=None, overrides=[], teacher=args.ckpt, policy="student", condition="nominal",
             seed=args.seed, n=int(once.size), success_once=float(once.mean()), success_at_end=float(end.mean()), success_once_first10=first10["success_once_first10"],
             success_at_end_first10=first10["success_at_end_first10"], frames=len(data), rounds=args.rounds, kind="visual_dagger_ppo", ckpt=os.path.join(args.out, "policy_final.pt"), cams=cams,
             minutes=round((time.time() - t_start) / 60, 1))
    print("VISUAL_EVAL", json.dumps(r), flush=True)
    os.makedirs(os.path.join(args.out, "eval"), exist_ok=True)
    with open(os.path.join(args.out, "eval", "ent_hold_s0.jsonl"), "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print("distillation finished", flush=True)
    vec.close()
    sys.stdout.flush()
    os._exit(0)  # (the EGL contexts' destructors print errors at interpreter exit; everything is written)


if __name__ == "__main__":
    main()
