"""Student vs teacher on held-out test seeds, nominal and perturbed (PegInsertionSide, GPU sim).

Policies: the scripted teacher, BC (DAgger round 0), DAgger (final round) and residual PPO
(final checkpoint). Conditions, applied identically to every policy:
  nominal      no perturbation
  act_noise_2  Gaussian noise on the executed arm action, 2 mm / 0.002 rad per step (std)
  act_noise_5  same, 5 mm / 0.005 rad
  box_shift    at step 40 the box with the hole jumps by up to 3 cm in x and y; every
               policy reads the new box pose from the state, so this tests re-planning
Writes one JSON line per (policy, condition, test seed) to --out.
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kmn.gpu_env import ChunkRunner, make_env  # noqa: E402
from kmn.policy import ChunkMLP  # noqa: E402
from kmn.residual_ppo import ResidualActorCritic  # noqa: E402
from kmn.teachers import TASKS, arm_scale, spec  # noqa: E402

CONDITIONS = {"nominal": {}, "act_noise_2": {"noise": 0.02}, "act_noise_5": {"noise": 0.05},
              "box_shift": {"shift": 0.03, "shift_step": 40}}
ACT = 7  # action size of the task being evaluated (set in main from kmn.teachers.spec)
ARM = None  # its arm dims in its action units (kmn.teachers.arm_scale), 0 on gripper dims: noise and dither only move the arm


def load_chunk(path, obs_dim, dev, act_dim=None):
    """act_dim: the task's action size; None is ACT (set in main). Importers pass their task's own."""
    m = ChunkMLP(obs_dim, act_dim or ACT).to(dev)
    m.load_state_dict(torch.load(path, map_location=dev))
    return m.eval()


def load_residual(path, obs_dim, dev, act_dim=None):
    act_dim = act_dim or ACT
    ck = torch.load(path, map_location=dev, weights_only=False)
    a = ck["args"]
    if a["base"] == "none":  # pure PPO (scripts/run_residual_ppo.py --base none): the observation statistics are in the checkpoint
        from kmn.zero_base import ZeroBase

        base = ZeroBase(obs_dim, act_dim, 8, ck["model"]["obs_mean"], ck["model"]["obs_std"]).to(dev).eval()
    else:
        base = load_chunk(a["base"], obs_dim, dev, act_dim)
    m = ResidualActorCritic(obs_dim, act_dim, base.obs_mean, base.obs_std).to(dev)
    m.load_state_dict(ck["model"])
    mult = a["res_mult"].to(dev) if torch.is_tensor(a["res_mult"]) else torch.tensor(a["res_mult"], device=dev)
    return base, m.eval(), mult


@torch.no_grad()
def run(env, kind, pol, seed, cond, max_steps):
    obs, _ = env.reset(seed=seed, options=dict(reconfigure=True))
    u = env.unwrapped
    n, dev = obs.shape[0], obs.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed * 10 + list(CONDITIONS).index(cond))
    dither_gen = torch.Generator(device=dev)  # separate, so condition noise matches other policies
    dither_gen.manual_seed(seed * 10 + 7)
    c = CONDITIONS[cond]
    shift = None
    if "shift" in c:
        shift = (torch.rand(n, 2, device=dev, generator=gen) * 2 - 1) * c["shift"]
    runner = ChunkRunner(n, 8, ACT, 4, dev)
    once = torch.zeros(n, dtype=torch.bool, device=dev)
    first = torch.full((n,), max_steps, dtype=torch.long, device=dev)
    for t in range(max_steps):
        if shift is not None and t == c["shift_step"]:
            p = u.box.pose.raw_pose.clone()
            p[:, :2] += shift
            u.box.set_pose(p)
            u.scene._gpu_apply_all()
            u.scene._gpu_fetch_all()
            obs = u.get_obs()
        if kind == "teacher":
            a = pol.act()
        elif kind == "teacher_dither":  # stronger baseline: dither frees the teacher from stalls
            t_, sig = pol
            a = t_.act()
            a = a + torch.randn(n, ACT, device=dev, generator=dither_gen) * sig * ARM
        elif kind == "chunk":
            a = runner.action(pol, obs.float())
        else:
            base, res, mult = pol
            b = runner.action(base, obs.float())
            a = b + mult * res.dist(obs.float(), b).mean
        if "noise" in c:
            a = a + torch.randn(n, ACT, device=dev, generator=gen) * c["noise"] * ARM
        obs, _, _, _, info = env.step(a.clamp(-1.0, 1.0))
        s = info["success"].bool()
        first[s & ~once] = t + 1
        once |= s
    # success_at_end: still successful at the last step (an object flung through the goal counts once, not at the end)
    return dict(success_once=once.float().mean().item(), success_at_end=info["success"].float().mean().item(), n=n,
                steps_to_success=first[once].float().mean().item() if once.any() else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env-id", default="PegInsertionSide-v1", choices=list(TASKS))
    p.add_argument("--dagger-dir", default=None)
    p.add_argument("--policies", nargs="+", default=["bc", "dagger", "rppo"], choices=["bc", "dagger", "rppo"])
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--rppo-ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--teacher", action="store_true")
    p.add_argument("--teacher-dither", type=float, default=0.0,
                   help="also evaluate the teacher with N(0, sigma) dither on the arm dims (policy 'teacher_dither')")
    p.add_argument("--seeds", type=int, nargs="+", default=[2_000_000, 2_001_000, 2_002_000, 2_003_000])
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--max-steps", type=int, default=0, help="0: the task's registered episode length")
    p.add_argument("--conditions", nargs="+", default=None,
                   help="default: all four for PegInsertionSide (box_shift is peg-specific), else the first three")
    args = p.parse_args()
    cfg = TASKS[args.env_id]
    args.max_steps = args.max_steps or cfg["max_steps"]
    if args.conditions is None:
        args.conditions = list(CONDITIONS) if args.env_id == "PegInsertionSide-v1" else ["nominal", "act_noise_2", "act_noise_5"]

    env = make_env(args.env_id, args.num_envs, args.max_steps, reward_mode=cfg["reward_mode"])
    dev = env.unwrapped.device
    global ACT, ARM
    ACT, ARM = spec(args.env_id)["act_dim"], arm_scale(args.env_id, dev)
    obs_dim = env.observation_space.shape[-1]
    policies = {}
    if args.teacher:
        policies["teacher"] = ("teacher", cfg["teacher"](env))
    if args.teacher_dither > 0:
        policies["teacher_dither"] = ("teacher_dither", (cfg["teacher"](env), args.teacher_dither))
    if "bc" in args.policies:
        policies["bc"] = ("chunk", load_chunk(os.path.join(args.dagger_dir, "policy_round0.pt"), obs_dim, dev))
    if "dagger" in args.policies:
        policies["dagger"] = ("chunk", load_chunk(os.path.join(args.dagger_dir, f"policy_round{args.rounds}.pt"), obs_dim, dev))
    if "rppo" in args.policies:
        policies["rppo"] = ("residual", load_residual(args.rppo_ckpt, obs_dim, dev))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["policy"], r["condition"], r["seed"]))
    for cond in args.conditions:
        for seed in args.seeds:
            for name, (kind, pol) in policies.items():
                if (name, cond, seed) in done:
                    continue
                t0 = time.time()
                res = run(env, kind, pol, seed, cond, args.max_steps)
                rec = dict(env_id=args.env_id, policy=name, condition=cond, seed=seed, t=round(time.time() - t0, 1),
                           dagger_dir=args.dagger_dir, rppo_ckpt=args.rppo_ckpt, **res)
                with open(args.out, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
    print("eval finished", flush=True)


if __name__ == "__main__":
    main()
