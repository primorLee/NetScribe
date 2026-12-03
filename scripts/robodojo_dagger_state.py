"""DAgger of the plug_in_charger scripted teacher (kmn/robodojo/rl/teacher_plug.py) into the BC state policy
(kmn/policy.py ChunkMLP; scripts/robodojo_bc.py), in the GPU-parallel env.

Why: the clone of the teacher's clean trajectories (behaviour cloning) lifts the charger but rarely inserts it
(unlike the teacher): the teacher is a phase machine whose phase and timers are not in the observation, and the
clone, once it leaves the teacher's trajectories, has never seen the states it is in. DAgger fixes that on-policy: every
round, the envs run the student (a fraction `beta` of the episodes run the teacher itself), the teacher runs in parallel on
every env and labels the state the env is really in (its phase machine advances on the true state, so the labels stay
sensible off its own trajectories), and the student is trained on everything collected so far.

Each round: rollout of full STEP_LIM episodes (terminations off, hold recipe) -> aggregate (obs, teacher joint action) ->
train the ChunkMLP `grad_steps` more steps (chunk targets = the teacher's labels of the next `chunk` steps) -> save
<out>/policy.pt (+ policy_r<k>.pt) and print a JSON line: success of the student-only episodes (once / at the end),
inserted, lifted, and of the teacher episodes. <out>/policy.pt is the base of the residual PPO (plug_in_charger base_policy).

run (Isaac Lab env, one GPU):
  CUDA_VISIBLE_DEVICES=<gpu> PYTHONPATH=<repo root> KMN_ROBODOJO_ASSETS=<RoboDojo>/Assets \
    python scripts/robodojo_dagger_state.py --init runs/bc_plug/policy.pt --data data/teacher_plug/clean_b*.pt \
      --out runs/dagger_state --same_side
"""

import argparse
import json
import os
import shutil
import sys
import time

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--init", required=True, help="policy.pt of scripts/robodojo_bc.py: the student to start from")
p.add_argument("--data", nargs="*", default=[], help="teacher demo files (robodojo_teacher_check.py --save): the "
               "episodes that were successful at the end start the aggregated data set")
p.add_argument("--out", required=True)
p.add_argument("--rounds", type=int, default=12)
p.add_argument("--envs", type=int, default=256)
p.add_argument("--betas", type=float, nargs="+", default=[0.5, 0.3, 0.2, 0.1, 0.1],
               help="share of the episodes run by the teacher in rounds 0, 1, ...; 0 afterwards")
p.add_argument("--grad_steps", type=int, default=15000, help="gradient steps per round")
p.add_argument("--batch", type=int, default=1024)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--dither", type=float, default=0.0, help="N(0, dither) rad added to the executed arm targets")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--same_side", action="store_true")
args = p.parse_args()
app = AppLauncher({"headless": True, "enable_cameras": False}).app

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

from kmn.robodojo.rl import bc  # noqa: E402
from kmn.robodojo.rl import plug_in_charger as pic  # noqa: E402
from kmn.robodojo.rl.teacher_plug import PlugTeacher  # noqa: E402

dev = "cuda:0"
torch.manual_seed(args.seed)
os.makedirs(args.out, exist_ok=True)
policy_path = os.path.abspath(os.path.join(args.out, "policy.pt"))
net, conf = bc.load_policy(args.init, dev)
scale, horizon, chunk = conf["action_scale"], conf["horizon"], conf["chunk"]
bc.save_policy(policy_path, net, conf)

# aggregated data: per-episode observations (E, T, obs_dim) and normalized joint-delta labels (E, T, 14)
obs_parts, lab_parts = [], []
for f in args.data:
    d = torch.load(f, map_location="cpu", weights_only=False)
    ok = d["success_at_end"].bool()
    if ok.any():
        o, a = d["obs"][ok].float().to(dev), d["actions"][ok].float().to(dev)
        obs_parts.append(o)
        lab_parts.append(bc.delta_actions(o, a, scale))
print(f"start data: {sum(len(o) for o in obs_parts)} teacher episodes", flush=True)

cfg = pic.make_cfg(args.envs, same_side=args.same_side, absolute_actions=True)
cfg.seed = args.seed + 777
env = pic.PlugInChargerEnv(cfg)
n = env.num_envs
never = torch.zeros(n, dtype=torch.bool, device=env.device)
env._get_dones = lambda: (never, never)  # full episodes


def student_abs(obs, d):
    """The env's absolute joint action for a normalized joint-delta action d (as the delta-action env would execute it)."""
    out = torch.empty_like(d)
    out[:, bc.ARM] = obs[:, bc.ARM] + scale * d[:, bc.ARM]
    out[:, bc.GRIP] = (d[:, bc.GRIP] + 1) / 2
    return out


def mean(x, m):
    return round(x[m].float().mean().item(), 4) if m.any() else None


for r in range(args.rounds):
    t0 = time.time()
    beta = args.betas[r] if r < len(args.betas) else 0.0
    base_ = bc.ChunkBase(policy_path, n, dev, horizon)
    env.reset()
    teacher = PlugTeacher(env)
    use_t = torch.rand(n, device=dev) < beta
    once = torch.zeros(n, dtype=torch.bool, device=dev)
    ins_once, lift_once = once.clone(), once.clone()
    obs_l, lab_l = [], []
    for step in range(pic.STEP_LIM):
        obs = env._get_observations()["policy"]
        a_t = teacher.act()  # labels (and the teacher's own action in its episodes)
        d = base_.action(obs)
        base_.advance()
        a = torch.where(use_t[:, None], a_t, student_abs(obs, d))
        if args.dither:
            a = a.clone()
            a[:, bc.ARM] += args.dither * torch.randn(n, len(bc.ARM), device=dev)
        obs_l.append(obs)
        lab_l.append(a_t)
        env.step(a)
        t = env.task_state()
        s = t["inserted"] & env.back_to_origin()
        once |= s
        ins_once |= t["inserted"]
        lift_once |= t["lift"] > 0.05
    o = torch.stack(obs_l, 1).float()
    obs_parts.append(o)
    lab_parts.append(bc.delta_actions(o, torch.stack(lab_l, 1).float(), scale))
    stu = ~use_t
    roll = dict(round=r, beta=beta, student_envs=int(stu.sum()), teacher_envs=int(use_t.sum()),
                student=dict(success_once=mean(once, stu), success_at_end=mean(s, stu), inserted_once=mean(ins_once, stu),
                             inserted_at_end=mean(t["inserted"], stu), lifted_once=mean(lift_once, stu)),
                teacher=dict(success_once=mean(once, use_t), success_at_end=mean(s, use_t)),
                rollout_s=round(time.time() - t0))

    # train on everything collected so far
    t1 = time.time()
    x = torch.cat(obs_parts).reshape(-1, conf["obs_dim"])
    y = bc.chunk_targets(torch.cat(lab_parts), chunk).reshape(-1, chunk, 14)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.grad_steps, eta_min=args.lr * 0.1)
    run = torch.zeros((), device=dev)
    for step in range(args.grad_steps):
        idx = torch.randint(0, len(x), (args.batch,), device=dev)
        loss = ((net(x[idx]) - y[idx]) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run += loss.detach()
    net.eval()
    bc.save_policy(policy_path, net, conf, dict(round=r))
    shutil.copyfile(policy_path, os.path.join(args.out, f"policy_r{r:02d}.pt"))
    roll.update(frames=len(x), loss=round((run / args.grad_steps).item(), 6), train_s=round(time.time() - t1))
    print("ROUND", json.dumps(roll), flush=True)
    del x, y, opt, sched, base_, teacher

print("DAGGER_DONE", flush=True)
env.close()
app.close()
