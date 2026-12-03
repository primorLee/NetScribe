"""Distill a privileged-state expert into a camera + joint-state student with DAgger (GPU
physics, GPU-rendered cameras).

Expert: a residual-PPO checkpoint (frozen BC chunk policy + per-step residual), executed as it
was trained: an 8-step chunk re-planned every 4 steps, plus the residual at every step.
Re-planning every step instead degrades the expert (
timed events such as closing the gripper keep sliding into the future), so the student is a
chunk policy too, executed the same way.

Labels: for every recorded step t, the expert's chunk from the state at t; its first 4 actions
get the expert's residual at the states actually reached at t..t+3 (the steps a chunk is
executed for), the last 4 stay plain chunk actions. Round 0 rolls out the expert, later rounds
the student; frames are aggregated over rounds, and the student keeps training on all of them.
Episodes stop recording at their first success. With --full-episodes (the hold recipe: the expert was trained
with --hold-success) every env is recorded to the time limit, so the student is also labelled on the frames
after a success and learns to keep the task solved.

With --teacher-expert the labels come from the task's scripted teacher (kmn.teachers) instead: for tasks where it
beats the PPO expert (PlugCharger, PickSingleYCB) or where PPO failed (TwoRobotStackCube). The teacher reads the
simulator and acts per step, so it labels live: at every step of every rollout, the student's too, it is asked for the
action of the current state, and a frame's label is its next CHUNK actions along that trajectory, as in BC
(kmn.data.build_chunk_targets). Round 0 executes the teacher's own actions, no chunks or residual.

Student input: the scene camera plus one wrist camera per arm (128 x 128 RGB, kmn.vision.default_cams)
and qpos/qvel; no object state. Actions are the task's own (kmn.teachers.spec act_dim).
Every round saves the student (policy_round{k}.pt, all kept) and the newest optimizer state
(optimizer_latest.pt). TensorBoard in <out>/tb.

Evaluation reports success_once (success at any step) and success_at_end (at the last step):
residual experts can fling an object through the goal, which counts once but not at the end.
Evaluation episodes therefore run to the time limit (so do the rollout stats with --full-episodes).

Run with a GPU Vulkan renderer available.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kmn.gpu_env import ChunkRunner  # noqa: E402
from kmn.teachers import TASKS, spec  # noqa: E402
from kmn.vision import VisionPolicy, camera_obs, default_cams, make_vision_env, proprio  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_compare import load_residual  # noqa: E402

CHUNK, HORIZON = 8, 4


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", required=True, choices=list(TASKS))
    p.add_argument("--expert", default=None, help="residual PPO checkpoint (ckpt_iterXXXXX.pt); or --teacher-expert")
    p.add_argument("--teacher-expert", action="store_true",
                   help="label with the task's scripted teacher instead of a checkpoint: live, at every step, "
                        "also along the student's own trajectories; round 0 is driven by the teacher")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--max-steps", type=int, default=0, help="0: the task's registered episode length")
    p.add_argument("--rounds", type=int, default=5, help="DAgger rounds after round 0")
    p.add_argument("--grad-steps0", type=int, default=20000, help="gradient steps after round 0")
    p.add_argument("--grad-steps", type=int, default=10000, help="gradient steps after every later round")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--img", type=int, default=128)
    p.add_argument("--cams", nargs="+", default=None,
                   help="default: the scene camera plus every arm's wrist camera (kmn.vision.default_cams)")
    p.add_argument("--eval-seed", type=int, default=1_000_000)
    p.add_argument("--full-episodes", action="store_true",
                   help="record every env to the time limit instead of stopping at its first success (use with an "
                        "expert trained with --hold-success): the student also sees the frames after a success. "
                        "Frames per round grow to num-envs x episode length")
    p.add_argument("--gpu-data-gb", type=float, default=24.0, help="keep frames on the GPU up to this size")
    p.add_argument("--max-frames", type=int, default=400_000,
                   help="frame buffer size (128x128: ~49 KB per camera and frame in host memory); when full, the "
                        "oldest student frames are overwritten (history.json: frames_overwritten)")
    args = p.parse_args()
    if bool(args.expert) == args.teacher_expert:
        p.error("give exactly one of --expert (a PPO checkpoint) and --teacher-expert")
    return args


class Expert:
    def __init__(self, ckpt, obs_dim, dev, act_dim=None):
        """act_dim: the task's action size (kmn.teachers.spec); None is eval_compare's default (Panda, 7)."""
        self.base, self.res, self.mult = load_residual(ckpt, obs_dim, dev, act_dim)
        self.act_dim = self.base.act_dim

    def chunk(self, state):
        return self.base(state).clamp(-1.0, 1.0)

    def correct(self, state, b):
        return (b + self.mult * self.res.dist(state, b).mean).clamp(-1.0, 1.0)


class TeacherExpert:
    """The scripted teacher as label source (--teacher-expert). It reads the simulator instead of a state vector, so
    collect() asks it for the action of the current state while the episode runs (live)."""

    live = True

    def __init__(self, teacher, act_dim):
        self.teacher, self.act_dim = teacher, act_dim

    def act(self):
        a = self.teacher.act().float().clamp(-1.0, 1.0)  # clamped like every executed action in this file
        if a.shape[-1] != self.act_dim:
            raise ValueError(f"the teacher's action has {a.shape[-1]} dims, the task's action space {self.act_dim}")
        if not torch.isfinite(a).all():  # it would be executed, and would be a label
            raise ValueError("the teacher returned non-finite actions")
        return a


def chunk_labels(acts, lens):
    """Chunk labels [T, n, CHUNK, act_dim] from the teacher's actions acts [T, n, act_dim] along each env's recorded
    steps (its first lens[i]): the next CHUNK actions, padded past the end as in BC (build_chunk_targets: no motion,
    the last gripper command)."""
    from kmn.data import build_chunk_targets  # here: it imports h5py, which the checkpoint expert's runs do not need

    a = acts.cpu().numpy()
    out = np.zeros(a.shape[:2] + (CHUNK, a.shape[2]), np.float32)
    for i, length in enumerate(lens.tolist()):
        ep = dict(obs=a[:length, i], actions=a[:length, i])  # obs only gives the episode's length
        out[:length, i] = build_chunk_targets([ep], CHUNK)[1]
    return torch.from_numpy(out).to(acts.device)


@torch.no_grad()
def collect(env, seed, max_steps, student, expert, cams, record=True, full=False):
    """One batch of episodes from reset(seed), driven by the expert (student None) or the student,
    both executing chunks re-planned every HORIZON steps. Returns per-frame (images, joint state,
    expert chunk label) of every env until its first success, or with full to the time limit (if record),
    and success statistics; episodes that run to the time limit (evaluation, full) also give success_at_end.
    A live expert (the teacher) drives round 0 per step and labels every step, whoever executes it."""
    u = env.unwrapped
    obs, _ = env.reset(seed=seed, options=dict(reconfigure=True))
    n = obs["state"].shape[0]
    dev = obs["state"].device
    runner = ChunkRunner(n, CHUNK, expert.act_dim, HORIZON, dev)
    live = getattr(expert, "live", False) and record  # evaluation records nothing, so it asks no labels
    imgs, props, states, active, acts = [], [], [], [], []
    once = torch.zeros(n, dtype=torch.bool, device=dev)
    first = torch.full((n,), max_steps, dtype=torch.long, device=dev)
    for t in range(max_steps):
        state = obs["state"].float()
        im, pr = camera_obs(obs, cams), proprio(u)
        if live:  # the teacher's action for this state, before anything is stepped
            ta = expert.act()
            acts.append(ta)
        if student is None:
            a = ta if live else expert.correct(state, runner.action(expert.chunk, state))
        else:
            replan = runner.k % runner.h == 0
            if replan.any():
                runner.buf[replan] = student(im[replan], pr[replan])
            a = runner.buf[torch.arange(n, device=dev), runner.k % runner.h]
            runner.k += 1
        if record:  # frames go to host memory right away: 512 envs x 200 steps is 10 GB of images
            imgs.append(im.cpu())
            props.append(pr)
            states.append(state)
            active.append(torch.ones_like(once) if full else ~once)
        obs, _, _, _, info = env.step(a)
        s = info["success"].bool()
        first[s & ~once] = t + 1
        once |= s
        if record and not full and once.all():  # nothing left to record; rendering is the expensive part
            break
    stats = dict(success_once=once.float().mean().item(),
                 steps_to_success=first[once].float().mean().item() if once.any() else None)
    if full or not record:
        stats["success_at_end"] = s.float().mean().item()
    if not record:
        return None, stats
    T = len(states)
    if live:
        labels = chunk_labels(torch.stack(acts), torch.stack(active).sum(0))
    out_im, out_pr, out_lab = [], [], []
    for t in range(T):
        if live:
            lab = labels[t]  # [n, CHUNK, act_dim]
        else:
            lab = expert.chunk(states[t])  # [n, CHUNK, act_dim]
            for k in range(min(HORIZON, T - t)):
                lab[:, k] = expert.correct(states[t + k], lab[:, k])
        m = active[t]
        out_im.append(imgs[t][m.cpu()])
        imgs[t] = None  # copied once, then freed: whole episodes of 3 cameras are several GB of host memory
        out_pr.append(props[t][m])
        out_lab.append(lab[m])
    return (torch.cat(out_im), torch.cat(out_pr), torch.cat(out_lab)), stats


class Frames:
    """Aggregated (images, joint state, expert chunk) in a preallocated ring buffer of max_frames:
    growing the set by concatenation copied it every round, and on a machine with a 128 GB memory limit the
    copies got the run killed. When full, the oldest student frames are overwritten; round 0's
    expert frames are kept. Images live in host memory, mirrored on the GPU while they fit gpu_gb."""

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
            if self.n < self.cap:  # fill free slots first
                m = min(m, self.cap - self.n)
                pos = torch.arange(self.n, self.n + m)
                self.n += m
            else:  # then overwrite student frames after the protected expert part
                span = self.cap - self.keep
                pos = self.keep + (self.cursor + torch.arange(m)) % span
                self.cursor = (self.cursor + m) % span
                self.overwritten += m
            self.imgs[pos] = imgs[s:s + m]
            self.props[pos.to(self.dev)] = props[s:s + m]
            self.labels[pos.to(self.dev)] = labels[s:s + m]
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
        if self.gpu_imgs is not None:
            im = self.gpu_imgs[idx]
        else:
            im = self.imgs[idx.cpu()].pin_memory().to(self.dev, non_blocking=True)
        return im, self.props[idx], self.labels[idx]


def train(policy, opt, data, steps, batch, tb, step0):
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
        if i % 500 == 0 or i == steps - 1:
            tb.add_scalar("train/loss", loss.item(), step0 + i)
    policy.eval()
    return loss.item(), time.time() - t0


def main():
    args = parse_args()
    cfg = TASKS[args.env_id]
    T = args.max_steps or cfg["max_steps"]
    act = spec(args.env_id)["act_dim"]
    torch.manual_seed(args.seed)
    env = make_vision_env(args.env_id, args.num_envs, T, cfg["reward_mode"], img=args.img)
    args.cams = args.cams or default_cams(env)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    tb = SummaryWriter(os.path.join(args.out, "tb"))
    tb.add_text("args", json.dumps(vars(args), indent=1))

    dev = env.unwrapped.device
    obs, _ = env.reset(seed=args.seed)
    expert = (TeacherExpert(cfg["teacher"](env), act) if args.teacher_expert
              else Expert(args.expert, obs["state"].shape[-1], dev, act))
    policy = VisionPolicy(len(args.cams), prop_dim=proprio(env.unwrapped).shape[-1], act_dim=CHUNK * act,
                          img=args.img).to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    data = Frames(dev, args.gpu_data_gb, args.max_frames)

    @torch.no_grad()
    def student(im, pr):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return policy(im, pr).float().view(-1, CHUNK, act).clamp(-1.0, 1.0)

    history, step = [], 0
    for rnd in range(args.rounds + 1):
        t0 = time.time()
        frames, roll = collect(env, args.seed * 1000 + rnd, T, None if rnd == 0 else student, expert, args.cams,
                               full=args.full_episodes)
        im, pr, lab = frames
        if rnd == 0:  # joint-state normalization from the expert's own episodes
            policy.prop_mean.copy_(pr.mean(0))
            policy.prop_std.copy_(pr.std(0).clamp_min(1e-3))
        data.add(im, pr, lab, keep=rnd == 0)
        del frames, im, pr, lab
        t_collect = time.time() - t0
        n_steps = args.grad_steps0 if rnd == 0 else args.grad_steps
        loss, t_train = train(policy, opt, data, n_steps, args.batch, tb, step)
        step += n_steps
        _, ev = collect(env, args.eval_seed, T, student, expert, args.cams, record=False)
        rec = dict(round=rnd, rollout_policy="expert" if rnd == 0 else "student", rollout=roll,
                   n_frames=len(data), frames_overwritten=data.overwritten, final_loss=loss, eval=ev,
                   t_collect=round(t_collect, 1), t_train=round(t_train, 1))
        history.append(rec)
        print(json.dumps(rec), flush=True)
        tb.add_scalar("eval/success_once", ev["success_once"], rnd)
        tb.add_scalar("eval/success_at_end", ev["success_at_end"], rnd)
        tb.add_scalar("rollout/success_once", roll["success_once"], rnd)
        if "success_at_end" in roll:
            tb.add_scalar("rollout/success_at_end", roll["success_at_end"], rnd)
        tb.add_scalar("data/frames", len(data), rnd)
        tb.add_scalar("data/frames_overwritten", data.overwritten, rnd)
        torch.save(dict(model=policy.state_dict(), args=vars(args), round=rnd), os.path.join(args.out, f"policy_round{rnd}.pt"))
        tmp = os.path.join(args.out, "optimizer_latest.pt.tmp")
        torch.save(opt.state_dict(), tmp)
        os.replace(tmp, os.path.join(args.out, "optimizer_latest.pt"))
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
    tb.close()


if __name__ == "__main__":
    main()
