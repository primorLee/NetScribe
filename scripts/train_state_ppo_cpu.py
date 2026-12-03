"""State PPO from the task's reward alone for CPU simulators (robosuite, Meta-World, Gymnasium-Robotics, dm_control).
A self-contained PPO (no external RL library): worker processes each run one environment, the policy runs in this process (GPU if available); no scripted teacher, no BC base.

robosuite: dense reward (reward_shaping), observation = every <robot>_proprio-state plus object-state, actions in the controller's own range (the policy output in [-1, 1] is mapped linearly),
episodes always run to the horizon (no early termination, the hold recipe: the policy must keep the task solved), success = env._check_success() at every step. A truncated episode bootstraps
from the value of its final observation. Observations are normalised with running statistics (saved in the checkpoint). Every --eval-every iterations one deterministic episode is run in every
environment; success_once_first10 / success_at_end_first10 (the first 10 episodes) are the project's 10-episode protocol numbers, success_once is over all environments. Training stops early when
success_once >= --stop-success and the end success >= --stop-end, or gives up (aborted) when the evaluation after --abort-steps is below --abort-below.

  python scripts/train_state_ppo_cpu.py --bm robosuite --task Lift --robot Panda --out runs/r_lift_panda --eval-out runs/r_lift_panda/eval/ent_hold_s0.jsonl
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kmn.residual_ppo import explained_variance, gae  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------------------------- environments (kmn/cpu_envs.py)
def worker(conn, spec, idxs):  # one process hosts several environments: a message per environment (pickling, pipe) cost 12 ms per vector step with 32 processes
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from kmn.cpu_envs import make_cpu_env

    envs = [make_cpu_env(*spec, seed=i) for i in idxs]
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            conn.send([e.reset() for e in envs])
        elif cmd == "step":
            conn.send([e.step(a) for e, a in zip(envs, data)])
        else:
            break


class CpuVec:
    def __init__(self, spec, n, per_worker=4):
        ctx = mp.get_context("fork")
        self.parents, self.procs, self.groups = [], [], []
        for s in range(0, n, per_worker):
            idxs = list(range(s, min(n, s + per_worker)))
            parent, child = ctx.Pipe()
            p = ctx.Process(target=worker, args=(child, spec, idxs), daemon=True)
            p.start()
            child.close()
            self.parents.append(parent)
            self.procs.append(p)
            self.groups.append(idxs)
        self.n = n

    def reset(self):
        for p in self.parents:
            p.send(("reset", None))
        return np.stack([o for p in self.parents for o in p.recv()])

    def step(self, acts):
        for p, idxs in zip(self.parents, self.groups):
            p.send(("step", acts[idxs[0]:idxs[-1] + 1]))
        res = [r for p in self.parents for r in p.recv()]
        return (np.stack([r[0] for r in res]), np.array([r[1] for r in res], np.float32), np.array([r[2] for r in res]), np.array([r[3] for r in res]), [r[4] for r in res])

    def close(self):
        for p in self.parents:
            try:
                p.send(("close", None))
            except Exception:
                pass


# ----------------------------------------------------------------------------------------------------------------------------------- agent
def layer_init(layer, std=math.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


def mlp(i, o, hidden, last_std):
    return nn.Sequential(layer_init(nn.Linear(i, hidden)), nn.Tanh(), layer_init(nn.Linear(hidden, hidden)), nn.Tanh(), layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
                         layer_init(nn.Linear(hidden, o), std=last_std))


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, init_logstd=-0.5):
        super().__init__()
        self.critic = mlp(obs_dim, 1, hidden, 1.0)
        self.actor_mean = mlp(obs_dim, act_dim, hidden, 0.01 * math.sqrt(2))
        self.actor_logstd = nn.Parameter(torch.ones(1, act_dim) * init_logstd)
        self.register_buffer("mean", torch.zeros(obs_dim))
        self.register_buffer("var", torch.ones(obs_dim))
        self.register_buffer("count", torch.tensor(1e-4))

    def update_norm(self, x):  # x: [N, obs_dim] batch of raw observations
        n = x.shape[0]
        bm, bv = x.mean(0), x.var(0, unbiased=False)
        delta, tot = bm - self.mean, self.count + n
        self.mean += delta * n / tot
        self.var.copy_((self.var * self.count + bv * n + delta.pow(2) * self.count * n / tot) / tot)
        self.count.copy_(tot)

    def norm(self, x):
        return ((x - self.mean) / (self.var + 1e-8).sqrt()).clamp(-10.0, 10.0)

    def value(self, x):
        return self.critic(self.norm(x)).squeeze(-1)

    def dist(self, x):
        mean = self.actor_mean(self.norm(x))
        return torch.distributions.Normal(mean, self.actor_logstd.exp().expand_as(mean))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bm", default="robosuite", choices=["robosuite", "metaworld", "gymrobotics", "dmc"])
    p.add_argument("--task", required=True, help="robosuite: Lift, Stack, Door, NutAssemblySquare, PickPlaceSingle_Milk, Wipe; metaworld: reach-v3 ...; gymrobotics: FetchPushDense-v4 ...; dmc: walker:walk")
    p.add_argument("--robot", default="Panda", help="robosuite robot name; two robots as A+B (ignored by the other benchmarks)")
    p.add_argument("--controller", default="OSC_POSE")
    p.add_argument("--horizon", type=int, default=0, help="0: the adapter's default (robosuite 250, Meta-World 500, Gymnasium-Robotics the registered limit, dm_control 1000)")
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--num-steps", type=int, default=256)
    p.add_argument("--total-steps", type=int, default=10_000_000)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--update-epochs", type=int, default=10)
    p.add_argument("--minibatches", type=int, default=16)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.03)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--stop-success", type=float, default=0.9)
    p.add_argument("--stop-end", type=float, default=0.0)
    p.add_argument("--abort-steps", type=int, default=0)
    p.add_argument("--abort-below", type=float, default=0.02)
    p.add_argument("--init-ckpt", default=None, help="start from this ckpt_final.pt (actor, critic and observation statistics): a PPO fine-tune of an existing expert")
    p.add_argument("--init-logstd", type=float, default=None, help="with --init-ckpt: reset the action log-std to this value (default: keep the checkpoint's)")
    p.add_argument("--critic-warmup", type=int, default=0, help="the first N iterations train only the critic, the actor stays frozen (as --critic_warmup of rppo.sh)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", required=True)
    p.add_argument("--eval-out", default=None)
    return p.parse_args()


@torch.no_grad()
def evaluate(vec, agent, lo, hi, horizon, dev):
    obs = vec.reset()
    once = np.zeros(vec.n, bool)
    s = once
    for _ in range(horizon):
        a = agent.actor_mean(agent.norm(torch.as_tensor(obs, device=dev))).clamp(-1.0, 1.0).cpu().numpy()
        obs, _, done, s, _ = vec.step(lo + (a + 1.0) * 0.5 * (hi - lo))
        once |= s
    return once, s


def main():
    a = parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(2)
    dev = a.device  # the policy is a small MLP and runs once per environment step: on a GPU shared with other jobs every step waits for a time slice (measured: 800 steps/s), so the default is the CPU
    os.makedirs(a.out, exist_ok=True)
    from kmn.cpu_envs import make_cpu_env

    spec = (a.bm, a.task, a.robot, a.horizon, a.controller)
    probe = make_cpu_env(*spec, seed=0)
    obs_dim, lo, hi, H = probe.obs_dim, probe.action_low, probe.action_high, probe.horizon
    act_dim = lo.shape[0]
    del probe
    vec = CpuVec(spec, a.num_envs)
    agent = Agent(obs_dim, act_dim).to(dev)
    if a.init_ckpt:
        ck = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        assert (ck["obs_dim"], ck["act_dim"]) == (obs_dim, act_dim), f"--init-ckpt dims {ck['obs_dim']}/{ck['act_dim']} != env {obs_dim}/{act_dim}"
        agent.load_state_dict(ck["model"])
        if a.init_logstd is not None:
            with torch.no_grad():
                agent.actor_logstd.fill_(a.init_logstd)
        print(f"init from {a.init_ckpt} (global step {ck.get('global_step')}), action std {agent.actor_logstd.exp().mean().item():.3f}", flush=True)
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    n, S = a.num_envs, a.num_steps
    iters = a.total_steps // (n * S)
    mb = n * S // a.minibatches
    cfg = dict(vars(a), obs_dim=obs_dim, act_dim=act_dim)
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")
    buf = {k: torch.zeros((S, n) + s_, device=dev) for k, s_ in dict(obs=(obs_dim,), act=(act_dim,), logp=(), rew=(), done=(), val=()).items()}
    obs = torch.as_tensor(vec.reset(), device=dev)
    global_step, t0, last_eval, aborted, streak = 0, time.time(), None, False, 0
    ep_ret, ep_len, ep_succ = np.zeros(n), np.zeros(n), np.zeros(n, bool)
    for it in range(1, iters + 1):
        done_stats = []
        for t in range(S):
            with torch.no_grad():
                agent.update_norm(obs)
                d = agent.dist(obs)
                u = d.sample()
                buf["logp"][t] = d.log_prob(u).sum(-1)
                buf["val"][t] = agent.value(obs)
            buf["obs"][t], buf["act"][t] = obs, u
            act_np = u.clamp(-1.0, 1.0).cpu().numpy()
            nobs, rew, done, succ, fin = vec.step(lo + (act_np + 1.0) * 0.5 * (hi - lo))
            ep_ret += rew
            ep_len += 1
            ep_succ |= succ
            rew_t = torch.as_tensor(rew, device=dev)
            done_t = torch.as_tensor(done, device=dev)
            if done.any():
                idx = np.nonzero(done)[0]
                finals = torch.as_tensor(np.stack([fin[i] for i in idx]), device=dev)
                with torch.no_grad():
                    fv = agent.value(finals)
                bonus = torch.zeros(n, device=dev)
                bonus[torch.as_tensor(idx, device=dev)] = a.gamma * fv
                rew_t = rew_t + bonus
                for i in idx:
                    done_stats.append((ep_ret[i], float(ep_succ[i])))
                    ep_ret[i], ep_len[i], ep_succ[i] = 0.0, 0, False
            buf["rew"][t], buf["done"][t] = rew_t, done_t.float()
            obs = torch.as_tensor(nobs, device=dev)
            global_step += n
        with torch.no_grad():
            adv, ret = gae(buf["rew"], buf["val"], agent.value(obs), buf["done"], a.gamma, a.lam)
        flat_b = {k: v.reshape((n * S,) + v.shape[2:]) for k, v in buf.items()}
        f_adv, f_ret = adv.reshape(-1), ret.reshape(-1)
        stats = dict(pg=0.0, v=0.0, kl=0.0, n=0)
        warm = it <= a.critic_warmup
        for _ in range(a.update_epochs):
            perm = torch.randperm(n * S, device=dev)
            for s0 in range(0, n * S, mb):
                idx = perm[s0:s0 + mb]
                d = agent.dist(flat_b["obs"][idx])
                logp = d.log_prob(flat_b["act"][idx]).sum(-1)
                ratio = (logp - flat_b["logp"][idx]).exp()
                adv_b = f_adv[idx]
                adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
                pg = torch.max(-adv_b * ratio, -adv_b * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                v_loss = 0.5 * (agent.value(flat_b["obs"][idx]) - f_ret[idx]).pow(2).mean()
                loss = a.vf_coef * v_loss if warm else pg - a.ent_coef * d.entropy().sum(-1).mean() + a.vf_coef * v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), a.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (logp - flat_b["logp"][idx])).mean().item()
                stats["pg"] += pg.item()
                stats["v"] += v_loss.item()
                stats["kl"] += kl
                stats["n"] += 1
            if a.target_kl and stats["kl"] / stats["n"] > a.target_kl:
                break
        k = max(stats.pop("n"), 1)
        log = dict(iteration=it, step=global_step, sps=int(global_step / (time.time() - t0)), std=round(agent.actor_logstd.exp().mean().item(), 3),
                   explained_var=round(explained_variance(buf["val"].reshape(-1), f_ret), 3), **{f"loss_{key}": round(val / k, 5) for key, val in stats.items()})
        if warm:
            log["critic_warmup"] = True
        if done_stats:
            log.update(train_return=round(float(np.mean([x[0] for x in done_stats])), 3), train_success_once=round(float(np.mean([x[1] for x in done_stats])), 4))
        stop = False
        if it % a.eval_every == 0 or it == iters:
            once, end = evaluate(vec, agent, lo, hi, H, dev)
            last_eval = (once, end)
            log.update(eval_success_once=round(float(once.mean()), 4), eval_success_end=round(float(end.mean()), 4))
            streak = streak + 1 if (log["eval_success_once"] >= a.stop_success and log["eval_success_end"] >= a.stop_end) else 0
            stop = streak >= 2
            if a.abort_steps and global_step >= a.abort_steps and log["eval_success_once"] < a.abort_below:
                stop, aborted = True, True
            obs = torch.as_tensor(vec.reset(), device=dev)
            ep_ret[:], ep_len[:], ep_succ[:] = 0.0, 0, False
        print(json.dumps(log), flush=True)
        logf.write(json.dumps(log) + "\n")
        logf.flush()
        if stop or it == iters:
            break
    torch.save(dict(model=agent.state_dict(), obs_dim=obs_dim, act_dim=act_dim, act_low=lo, act_high=hi, args=cfg, global_step=global_step), os.path.join(a.out, "ckpt_final.pt"))
    once, end = last_eval if last_eval is not None else evaluate(vec, agent, lo, hi, H, dev)
    r = dict(env_id=f"{a.bm}:{a.task}", robot=a.robot, controller=a.controller, policy="rppo", condition="nominal", seed=a.seed, n=int(once.size), success_once=float(once.mean()),
             success_at_end=float(end.mean()), success_once_first10=float(once[:10].mean()), success_at_end_first10=float(end[:10].mean()), steps=global_step, kind="pure_ppo_cpu",
             ckpt=os.path.join(a.out, "ckpt_final.pt"), overrides={}, aborted=aborted, init_ckpt=a.init_ckpt)
    print("STATE_EVAL", json.dumps(r), flush=True)
    if a.eval_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.eval_out)), exist_ok=True)
        with open(a.eval_out, "a") as fh:
            fh.write(json.dumps(r) + "\n")
    vec.close()
    print("ppo finished", flush=True)


if __name__ == "__main__":
    main()
