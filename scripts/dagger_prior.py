"""DAgger from a scripted prior into a state-PPO teacher network.

Round 0 runs the scripted expert of kmn/dyn_experts.py alone (its own success rate is reported); every later round runs the mixture "expert with probability
beta, else the student" (beta = beta0 * decay^round, per environment and step, as in Ross et al. 2011), labels EVERY visited state with the expert's action,
adds them to the data set, and refits the actor mean of scripts/train_state_ppo.py's Agent by MSE. After each round the student drives alone for one episode
(success_once / success_at_end). The checkpoint has train_state_ppo.py's format, so PPO continues with
  --control-mode pd_ee_delta_pos --init-from <out>/ckpt_dagger.pt --init-logstd -1.5
Environment construction is train_state_ppo.py's (state observations, ManiSkillVectorEnv with auto reset, terminations ignored).
  python scripts/dagger_prior.py --env-id KMN-Dyn-RedirectSlidingPuck-v1 --out runs/dg_redirectpuck [--num-envs 2048 --rounds 8]
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_state_ppo as tsp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--control-mode", default=None, help="default: the expert's own (kmn.dyn_experts.control_mode)")
    ap.add_argument("--robot", default="")
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--beta0", type=float, default=0.8)
    ap.add_argument("--decay", type=float, default=0.6)
    ap.add_argument("--epochs", type=int, default=30, help="passes over the aggregated data per round")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-data", type=int, default=6_000_000, help="keep at most this many (state, label) pairs (oldest dropped)")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=1024, help="student width (default 1024; the ManiSkill3 PPO baseline uses 256); train_state_ppo.py reads it from the checkpoint")
    ap.add_argument("--layers", type=int, default=4, help="student hidden layers (default 4; the ManiSkill3 PPO baseline uses 3)")
    ap.add_argument("--lr-final", type=float, default=1.0, help="each round's fit decays the learning rate (cosine) to lr * this factor (1.0: constant, as before)")
    ap.add_argument("--huber", type=float, default=0.0, help="> 0: smooth-L1 loss with this delta instead of MSE (small action errors count more: millimetre tasks)")
    ap.add_argument("--norm-obs", action="store_true", help="normalize the student's input by the data's mean / std "
                    "(folded into the saved first layer)")
    ap.add_argument("--std-floor", type=float, default=0.05, help="with --norm-obs: lower bound of the std (near-constant dims)")
    a = ap.parse_args()
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

    import kmn.dynamic_envs  # noqa: F401
    from kmn.dyn_experts import EXPERTS, control_mode

    a.control_mode = a.control_mode or control_mode(a.env_id)

    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    spec = gym.spec(a.env_id)
    T = spec.max_episode_steps
    kw = dict(num_envs=a.num_envs, obs_mode="state", sim_backend="physx_cuda", render_backend="none", max_episode_steps=T, reward_mode="dense",
              control_mode=a.control_mode)
    if a.robot:
        kw["robot_uids"] = a.robot
    overrides = {kv.split("=", 1)[0]: float(kv.split("=", 1)[1]) for kv in a.set}
    try:
        env = gym.make(tsp.apply_overrides(a.env_id, a.robot, dict(overrides), T), **kw)
    except NotImplementedError:  # tasks with a sparse reward only (StackPyramid): the expert needs no reward
        kw["reward_mode"] = "sparse"
        env = gym.make(tsp.apply_overrides(a.env_id, a.robot, dict(overrides), T), **kw)
    envs = ManiSkillVectorEnv(env, auto_reset=True, ignore_terminations=True, record_metrics=True)
    u = env.unwrapped
    dev = u.device
    expert = EXPERTS[a.env_id]
    obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
    agent = tsp.Agent(obs_dim, act_dim, hidden=a.hidden, layers=a.layers).to(dev)
    opt = torch.optim.Adam(agent.actor_mean.parameters(), lr=a.lr)
    # --norm-obs: the student sees (obs - mean) / max(std, --std-floor) of the data so far (recomputed each round, as the
    # RoboDojo students' ChunkMLP does); saved checkpoints fold it into the first layer, so they stay train_state_ppo.Agent checkpoints.
    # Without it the tanh MLP sees raw observations, and the students of some experts did not learn or oscillated between rounds.
    mu = torch.zeros(obs_dim, device=dev)
    sd = torch.ones(obs_dim, device=dev)

    def pol(x):
        return agent.actor_mean((x - mu) / sd) if a.norm_obs else agent.actor_mean(x)

    def folded_state():
        st = {k: v.clone() for k, v in agent.state_dict().items()}
        if a.norm_obs:
            w, b = st["actor_mean.0.weight"], st["actor_mean.0.bias"]
            st["actor_mean.0.bias"] = b - (w * (mu / sd)[None, :]).sum(1)
            st["actor_mean.0.weight"] = w / sd[None, :]
        return st
    O = torch.zeros((0, obs_dim), device=dev)
    A = torch.zeros((0, act_dim), device=dev)
    logf = open(os.path.join(a.out, "dagger.jsonl"), "a")
    n = a.num_envs
    t0 = time.time()

    def episode(beta, collect):
        nonlocal O, A
        obs, _ = envs.reset(seed=a.seed + int(time.time()) % 100000)
        once = torch.zeros(n, dtype=torch.bool, device=dev)
        s = once
        oo, aa = [], []
        for _ in range(T):
            obs = tsp.finite(obs)
            ae = expert(u)
            if beta >= 1.0:
                act = ae
            else:
                with torch.no_grad():
                    am = pol(obs).clamp(-1.0, 1.0)
                act = am if beta <= 0.0 else torch.where((torch.rand(n, device=dev) < beta)[:, None], ae, am)
            if collect:
                oo.append(obs.clone())
                aa.append(ae.clone())
            obs, _, _, _, info = envs.step(act)
            s = tsp.step_success(info, n) if "success" in info else torch.zeros(n, dtype=torch.bool, device=dev)  # final_info at the auto reset, as train_state_ppo.py
            once = once | s
        if collect:
            O = torch.cat([O] + oo)[-a.max_data:]
            A = torch.cat([A] + aa)[-a.max_data:]
        return once.float().mean().item(), s.float().mean().item()

    best = -1.0
    for r in range(a.rounds + 1):
        beta = 1.0 if r == 0 else a.beta0 * a.decay ** (r - 1)
        e_once, e_end = episode(beta, collect=True)
        m = O.shape[0]
        if a.norm_obs:
            with torch.no_grad():
                mu = O.mean(0)
                sd = O.std(0).clamp(min=a.std_floor)
        for ep in range(a.epochs):
            if a.lr_final != 1.0:
                for gp in opt.param_groups:
                    gp["lr"] = a.lr * (a.lr_final + (1 - a.lr_final) * 0.5 * (1 + math.cos(math.pi * ep / max(1, a.epochs - 1))))
            perm = torch.randperm(m, device=dev)
            for i in range(0, m, a.batch):
                idx = perm[i:i + a.batch]
                err = pol(O[idx]) - A[idx]
                loss = err.pow(2).mean() if a.huber <= 0 else torch.nn.functional.smooth_l1_loss(err, torch.zeros_like(err), beta=a.huber)
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            k = torch.randint(0, m, (min(m, 200000),), device=dev)
            mse = (pol(O[k]) - A[k]).pow(2).mean().item()
        s_once, s_end = episode(0.0, collect=False)
        rec = dict(round=r, beta=beta, mixture_once=e_once, mixture_end=e_end, data=m, mse=mse, student_once=s_once, student_end=s_end,
                   minutes=(time.time() - t0) / 60)
        print(json.dumps(rec), flush=True)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        ck = dict(model=folded_state(), obs_dim=obs_dim, act_dim=act_dim, args=dict(vars(a), kind="dagger_prior", round=r, student_once=s_once, student_end=s_end))
        tsp.save_atomic(ck, os.path.join(a.out, "ckpt_dagger_last.pt"))
        tsp.save_atomic(ck, os.path.join(a.out, f"ckpt_dagger_r{r}.pt"))  # every round kept; ckpt_dagger.pt = the best one
        if s_end + s_once > best:
            best = s_end + s_once
            tsp.save_atomic(ck, os.path.join(a.out, "ckpt_dagger.pt"))
    print("DAGGER_DONE", flush=True)


if __name__ == "__main__":
    main()
