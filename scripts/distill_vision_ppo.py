"""Visual distillation of a pure-PPO state expert: a camera + joint-state student learns by DAgger from the expert's per-step actions.
The expert is a scripts/train_state_ppo.py checkpoint (runs/<tag>/ckpt_final.pt: a 3 x 256 tanh MLP over the privileged state, per-step actions in the control mode it was trained in:
pd_joint_delta_pos by default, pd_ee_delta_pose for the *_eepose experts); the student (kmn.vision.VisionPolicy: one small CNN per camera with spatial softmax + qpos / qvel
(+ the goal position of tasks whose goal marker the cameras cannot see, as kmn.vision.proprio does for PickCube / PickSingleYCB)) never sees the privileged state.
This is scripts/run_vision_dagger.py rebuilt for these experts: the old script needs the old residual-PPO checkpoint format (chunk base + residual), the registry's fixed control mode
(kmn.teachers.spec) and the default robot, none of which the factory's experts have. Here the environment is rebuilt from the arguments saved in the checkpoint (environment, robot,
control mode, --set overrides, YCB object, episode length), actions are per step (no chunks), round 0 is driven by the expert, later rounds by the student, and every visited state is
labelled with the expert's action (DAgger); frames are aggregated in a ring buffer and the student keeps training on all of them.
Evaluation: the student alone for one episode in --eval-envs environments (success_once, success_at_end; success_once_first10 is the 10-episode number of the project's protocol).
Output (<out> = runs/vision_ppo/<tag>): policy_final.pt, history.json, args.json, tb/, eval/ent_hold_s0.jsonl (policy "student", kind "visual_dagger_ppo").
Run with the ms3 environment (GPU Vulkan rendering, no KMN_HEADLESS):
  python scripts/distill_vision_ppo.py --ckpt runs/fs_pickcube_panda_cube0p02_goalth0p025_maxgoa0p3/ckpt_final.pt --out runs/vision_ppo/fs_pickcube_panda_cube0p02_goalth0p025_maxgoa0p3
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_state_ppo as tsp  # noqa: E402  (Agent, apply_overrides)
from kmn.vision import VisionPolicy, _add_hand_camera, camera_obs, agents  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="runs/<tag>/ckpt_final.pt of scripts/train_state_ppo.py")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--eval-envs", type=int, default=64)
    p.add_argument("--rounds", type=int, default=8, help="DAgger rounds after round 0")
    p.add_argument("--grad-steps0", type=int, default=12000, help="gradient steps after round 0")
    p.add_argument("--grad-steps", type=int, default=4000, help="gradient steps after every later round")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--img", type=int, default=128)
    p.add_argument("--eval-seed", type=int, default=1_000_000)
    p.add_argument("--gpu-data-gb", type=float, default=6.0, help="keep frames on the GPU up to this size")
    p.add_argument("--max-frames", type=int, default=120_000, help="frame buffer size (128x128x3 per camera and frame in host memory)")
    return p.parse_args()


def make_env(c, num_envs, img):
    """The expert's environment (robot, control mode, overrides, YCB object, episode length from the checkpoint's saved arguments) with rgb+state observations."""
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401

    if c["env_id"].startswith("KMN-Dyn-"):  # our dynamic tasks
        import kmn.dynamic_envs  # noqa: F401
    T = c.get("episode_len")
    if T is None:  # DAgger checkpoints (dg_*) store no episode length: the task's registered default, as their training used
        from mani_skill.utils.registration import REGISTERED_ENVS

        T = REGISTERED_ENVS[c["env_id"]].max_episode_steps
    T = int(T)
    overrides = {kv.split("=", 1)[0]: float(kv.split("=", 1)[1]) for kv in c.get("set", [])}
    env_id = tsp.apply_overrides(c["env_id"], c.get("robot"), dict(overrides), T)
    if not c.get("robot") or c.get("robot") == "panda":
        _add_hand_camera(env_id)  # plain Panda has no wrist camera: a sensor-only mounted one (kmn.vision), nothing physical changes
    rm = c.get("reward_mode", "normalized_dense")
    if "reward_mode" not in c:  # DAgger checkpoints store no reward mode; StackPyramid / PlugCharger have no dense reward (dyn_chain.sh trains them sparse)
        from mani_skill.utils.registration import REGISTERED_ENVS

        if rm not in getattr(REGISTERED_ENVS[env_id].cls, "SUPPORTED_REWARD_MODES", (rm,)):
            rm = "sparse"
    kw = dict(num_envs=num_envs, obs_mode="rgb+state", sim_backend="physx_cuda", max_episode_steps=T, reward_mode=rm,
              sensor_configs=dict(width=img, height=img))
    if c.get("robot"):
        kw["robot_uids"] = c["robot"]
    if c.get("control_mode"):
        kw["control_mode"] = c["control_mode"]
    env = gym.make(env_id, **kw)
    if isinstance(env.action_space, gym.spaces.Dict):  # two arms: one flat action vector, as scripts/train_state_ppo.py trains them
        from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper

        env = FlattenActionSpaceWrapper(env)
    if c.get("ycb"):
        env.unwrapped.all_model_ids = np.array([c["ycb"]])
    return env, T


def pick_cams(u):
    """The scene camera plus the arm's wrist camera (the mounted / panda_wristcam one is "hand_camera"; Fetch has its own "fetch_hand")."""
    names = list(u._sensors.keys())
    cams = [n for n in ("base_camera",) if n in names]
    wrist = [n for n in ("hand_camera", "fetch_hand") if n in names]
    if not wrist:  # two arms : ManiSkill names their sensors <robot uid>-<i>-hand_camera; the student gets both wrist cameras
        return cams + sorted(n for n in names if n.endswith("-hand_camera"))
    return cams + wrist[:1]


def student_proprio(u, base_env_id):
    """qpos and qvel of the arm(s) (kmn.vision.proprio) plus the goal position of tasks whose goal marker is hidden from the cameras (kmn.teachers task_input), looked up by the
    task's own id (a --set variant is registered under another id)."""
    from kmn.teachers import TASKS

    robots = [a.robot for a in agents(u)]
    x = [r.get_qpos() for r in robots] + [r.get_qvel() for r in robots]
    ti = TASKS.get(base_env_id, {}).get("task_input")
    if ti is not None:
        x.append(ti(u))
    return torch.cat(x, dim=-1).float()


class Frames:
    """Aggregated (images, proprio, expert action) in a preallocated ring buffer (as scripts/run_vision_dagger.py): when full, the oldest student frames are overwritten, round 0's
    expert frames are kept; images live in host memory, mirrored on the GPU while they fit gpu_gb."""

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
        im = self.gpu_imgs[idx] if self.gpu_imgs is not None else self.imgs[idx.cpu()].pin_memory().to(self.dev, non_blocking=True)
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


@torch.no_grad()
def collect(env, base_env_id, T, seed, student, actor, cams, record=True):
    """One batch of full episodes from reset(seed), driven by the expert (student None) or the student; every visited state is labelled with the expert's action (the expert reads the
    privileged state). Returns (images, proprio, labels) of every step (if record) and the success statistics of the episodes."""
    u = env.unwrapped
    obs, _ = env.reset(seed=seed, options=dict(reconfigure=True))
    n = obs["state"].shape[0]
    dev = obs["state"].device
    imgs, props, labs = [], [], []
    once = torch.zeros(n, dtype=torch.bool, device=dev)
    s = once
    for t in range(T):
        state = obs["state"].float()
        im, pr = camera_obs(obs, cams), student_proprio(u, base_env_id)
        ta = actor(state).clamp(-1.0, 1.0)
        if student is None:
            a = ta
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a = student(im, pr).float().clamp(-1.0, 1.0)
        if record:
            imgs.append(im.cpu())
            props.append(pr)
            labs.append(ta)
        obs, _, _, _, info = env.step(a)
        s = info["success"].bool()
        once |= s
    stats = dict(success_once=once.float().mean().item(), success_at_end=s.float().mean().item(), success_once_first10=once[:10].float().mean().item(),
                 success_at_end_first10=s[:10].float().mean().item(), n=int(n))
    if not record:
        return None, stats
    return (torch.cat(imgs), torch.cat(props), torch.cat(labs)), stats


def main():
    args = parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    c = ck["args"]
    torch.manual_seed(args.seed)
    env, T = make_env(c, args.num_envs, args.img)
    u = env.unwrapped
    dev = u.device
    cams = pick_cams(u)
    base_id = c["env_id"]
    os.makedirs(args.out, exist_ok=True)
    cfg = dict(vars(args), expert_env=base_id, robot=c.get("robot"), control_mode=c.get("control_mode"), overrides=c.get("set", []), ycb=c.get("ycb"), episode_len=T, cams=cams)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    tb = SummaryWriter(os.path.join(args.out, "tb"))
    obs, _ = env.reset(seed=args.seed)
    obs_dim, act_dim = int(obs["state"].shape[-1]), int(env.action_space.shape[-1])
    assert obs_dim == ck["obs_dim"] and act_dim == ck["act_dim"], f"state / action size mismatch: env {obs_dim}/{act_dim}, checkpoint {ck['obs_dim']}/{ck['act_dim']}"
    agent = tsp.agent_for(ck).to(dev)  # the sizes of the teacher checkpoint (big teachers: --hidden / --layers)
    agent.load_state_dict(ck["model"])
    agent.eval()
    actor = agent.actor_mean
    policy = VisionPolicy(len(cams), prop_dim=student_proprio(u, base_id).shape[-1], act_dim=act_dim, img=args.img).to(dev)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    data = Frames(dev, args.gpu_data_gb, args.max_frames)
    history, step, t_start = [], 0, time.time()
    eval_env = None
    for rnd in range(args.rounds + 1):
        t0 = time.time()
        frames, roll = collect(env, base_id, T, args.seed * 1000 + rnd, None if rnd == 0 else policy, actor, cams)
        im, pr, lab = frames
        if rnd == 0:
            policy.prop_mean.copy_(pr.mean(0))
            policy.prop_std.copy_(pr.std(0).clamp_min(1e-3))
        data.add(im, pr, lab, keep=rnd == 0)
        del frames, im, pr, lab
        t_collect = time.time() - t0
        n_steps = args.grad_steps0 if rnd == 0 else args.grad_steps
        loss, t_train = train(policy, opt, data, n_steps, args.batch, tb, step)
        step += n_steps
        rec = dict(round=rnd, rollout_policy="expert" if rnd == 0 else "student", rollout=roll, n_frames=len(data), final_loss=loss, t_collect=round(t_collect, 1), t_train=round(t_train, 1),
                   minutes=round((time.time() - t_start) / 60, 1))
        if rnd == args.rounds or rnd % 3 == 2:  # evaluation of the student alone (on the training env's first eval-envs environments, fresh seeds)
            _, ev = collect(env, base_id, T, args.eval_seed + rnd, policy, actor, cams, record=False)
            rec["eval"] = ev
            tb.add_scalar("eval/success_once", ev["success_once"], rnd)
        history.append(rec)
        print(json.dumps(rec), flush=True)
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
    torch.save(dict(model=policy.state_dict(), args=cfg, rounds=args.rounds, cams=cams, act_dim=act_dim), os.path.join(args.out, "policy_final.pt"))
    final = history[-1]["eval"]
    r = dict(env_id=base_id, robot=c.get("robot"), control_mode=c.get("control_mode"), object=c.get("ycb"), overrides=c.get("set", []), teacher=args.ckpt, policy="student", condition="nominal",
             seed=args.eval_seed, n=final["n"], success_once=final["success_once"], success_at_end=final["success_at_end"], success_once_first10=final["success_once_first10"],
             success_at_end_first10=final["success_at_end_first10"], frames=len(data), rounds=args.rounds, kind="visual_dagger_ppo", ckpt=os.path.join(args.out, "policy_final.pt"), cams=cams,
             minutes=round((time.time() - t_start) / 60, 1))
    print("VISUAL_EVAL", json.dumps(r), flush=True)
    os.makedirs(os.path.join(args.out, "eval"), exist_ok=True)
    with open(os.path.join(args.out, "eval", "ent_hold_s0.jsonl"), "a") as fh:
        fh.write(json.dumps(r) + "\n")
    tb.close()
    print("distillation finished", flush=True)


if __name__ == "__main__":
    main()
