"""State teachers for the Meta-World v3 tasks that PPO did not learn, by DAgger from Meta-World's own scripted policies (recipe: DAgger,
no BC). The scripted policy (metaworld.policies ENV_POLICY_MAP[task]) reads only the
39-d state, so a network on the same state can represent it.

Round 0 runs the scripted policy alone; round k mixes per env and step (its action with probability beta_k = beta0 * decay^(k-1), else the
student's). Every visited state is labelled with the scripted action; the student (kmn/policy.py ChunkMLP, chunk 1, 4 x 1024 by default, input
normalisation from round 0) is trained on all frames after every round and evaluated alone on fresh seeds: success once (the success flag at
any step) and at the end (at the episode's last step). Every round's student is kept (policy_r<k>.pt); policy.pt is the best by success once
(ties: at the end). Once a student reaches --stop (both numbers), it is the teacher: its line goes to <out>/eval/ent_hold_s0.jsonl in the evaluation-line format (env_id metaworld:<task>, success_once, success_at_end, kind dagger_state), and the run stops. State-only: no rendering. One process per env.
Task-specific label rules (TASK_ACTION, our own): stick-pull-v3 (_stick_pull_action); all other tasks use the scripted policy as it is.

  python scripts/mw_state_dagger.py --task assembly-v3 --out runs/mwd_assembly_v3 [--envs 32 --rounds 10]
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kmn.policy import ChunkMLP  # noqa: E402

ACT = 4


def _stick_pull_action(pol, o):
    """(our own rule, not Meta-World's) stick-pull-v3 label: Meta-World's scripted policy with its pull phase changed.

    Measured with the scripted policy alone (40 seeds): success once 0.96, at the end only 0.25 (0.33 with the hold label). In its pull
    phase (stick inside the thermos handle) it drives the hand to goal_pos - [0.05, 0, 0], whose z is the goal's table height (0.02) while
    the handle sits at z 0.132: the hand presses down for the rest of the episode, the stick pivots in the handle, the hand slides off the
    stick, its grab rule (xy offset > 0.02 -> open) releases it, the stick tips back out of the handle (end_of_stick x < handle x) and the
    success is lost; where the pull pulls the stick com > 0.04 behind the handle the policy falls back into its approach phase with the stick
    in the hand ("hover 0.1 above the stick") and climbs away to z 0.5, dragging the thermos off. Change: in the pull phase keep the hand at
    the insertion height (handle z + 0.03, Meta-World's own insertion target) and keep the gripper closed (+0.7, its own grasp command);
    x/y and every other phase are Meta-World's. Scripted alone with the hold label: 1.00 / 0.97 on 100 seeds (without hold 1.00 / 0.92;
    with N(0, 0.3) action noise 0.93 / 0.92, the original policy 0.82 / 0.35)."""
    from metaworld.policies.policy import move
    hand, stick, handle, goal = o[:3], o[4:7], o[11:14], o[36:39]
    stick_t = stick + np.array([-0.015, 0.0, 0.03])
    therm_t = handle + np.array([-0.015, 0.0, 0.03])
    if abs(stick_t[0] - therm_t[0]) > 0.04:  # grasp, carry, insert: Meta-World's own phases
        return pol.get_action(o)
    a = np.empty(4, np.float32)
    a[:3] = move(hand, np.array([goal[0] - 0.05, goal[1], therm_t[2]]), p=25.0)
    a[3] = 0.7
    return a


TASK_ACTION = {"stick-pull-v3": _stick_pull_action}  # task-specific label rules; every other task: Meta-World's scripted policy as it is
# the "hold after success" hand command per task (default: hand still). handle-press-v3: the handle springs back up as soon as the
# hand stops (mwd2_handle_press_v3: success once 1.0, at the end 0.0 with "hand still" and also with the scripted policy as it is), so a state in
# which the success holds is labelled "keep pressing down"; still Markovian (the success is a function of the state)
HOLD_XYZ = {"handle-press-v3": (0.0, 0.0, -1.0)}


def _worker(conn, name, seed, hold=True):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings
    import gymnasium as gym
    import metaworld  # noqa: F401  (registers Meta-World/*)
    from metaworld.policies import ENV_POLICY_MAP
    warnings.filterwarnings("ignore", message="Constant\\(s\\) may be too high")
    env = gym.make("Meta-World/MT1", env_name=name, seed=seed)
    pol = ENV_POLICY_MAP[name]()
    rule = TASK_ACTION.get(name)
    raw = (lambda o: rule(pol, o)) if rule else pol.get_action  # noqa: E731
    label = lambda o: np.clip(raw(o), -1.0, 1.0).astype(np.float32)  # noqa: E731
    obs = None
    # hold after success: the scripted policies keep moving after the goal is reached and push the object off it again
    # (coffee-push 1.0 success once / 0 at the end, plate-slide-side 1.0 / 0, push-back 0.94 / 0.11). With hold, a state in which the task's
    # success holds is labelled "hand still" (xyz 0, the scripted gripper command kept); the success is a function of the state, so the
    # label stays Markovian
    def hold_label(o, ok):
        a = label(o)
        if hold and ok:
            a[:3] = HOLD_XYZ.get(name, (0.0, 0.0, 0.0))
        return a
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            obs, _ = env.reset(seed=int(data))
            conn.send((obs.astype(np.float32), 0.0, False, hold_label(obs, False)))
        elif cmd == "step":
            obs, _, term, trunc, info = env.step(np.asarray(data, np.float32))
            ok = float(info.get("success", 0.0)) > 0
            conn.send((obs.astype(np.float32), float(ok), bool(term or trunc), hold_label(obs, ok)))
        else:
            env.close()
            conn.send(None)
            return


class VecState:
    def __init__(self, name, n, seed, hold=True):
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, name, seed * 1000 + i, hold), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)

    def _gather(self):
        r = [c.recv() for c in self.conns]
        return (np.stack([x[0] for x in r]), np.array([x[1] for x in r]), np.array([x[2] for x in r]), np.stack([x[3] for x in r]))

    def reset(self, seeds):
        for c, s in zip(self.conns, seeds):
            c.send(("reset", s))
        return self._gather()

    def step(self, actions):
        for c, a in zip(self.conns, actions):
            c.send(("step", a))
        return self._gather()

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for c in self.conns:
            c.recv()


def run_episodes(venv, n, seeds, act_fn, beta, max_steps, rng):
    """One episode per env. Returns frames (obs, labels) of every step taken, success once / at the end per env."""
    obs, succ, done, lab = venv.reset(seeds)
    X, Y = [], []
    once = np.zeros(n, bool)
    last = np.zeros(n, bool)
    alive = np.ones(n, bool)
    for _ in range(max_steps):
        a_stu = act_fn(obs) if beta < 1.0 else lab
        use_exp = rng.random(n) < beta
        a = np.where(use_exp[:, None], lab, a_stu)
        X.append(obs[alive])
        Y.append(lab[alive])
        obs, succ, done, lab = venv.step(a)
        once |= (succ > 0) & alive
        last = np.where(alive, succ > 0, last)
        alive &= ~done
        if not alive.any():
            break
    return np.concatenate(X), np.concatenate(Y), once, last


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--envs", type=int, default=32)
    p.add_argument("--episodes", type=int, default=2, help="episodes per env per round")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--beta0", type=float, default=0.5)
    p.add_argument("--decay", type=float, default=0.5)
    p.add_argument("--max_steps", type=int, default=500)
    p.add_argument("--eval_episodes", type=int, default=2, help="per env (eval n = envs x this)")
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--grad_steps", type=int, default=8000)
    p.add_argument("--batch", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--stop", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_hold", action="store_true", help="label with the scripted policy as it is (it keeps moving after the success)")
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, "eval"), exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    venv = VecState(a.task, a.envs, a.seed, hold=not a.no_hold)
    model = ChunkMLP(39, ACT, 1, a.hidden, a.depth).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)

    @torch.no_grad()
    def student(o):
        return model(torch.as_tensor(o, device=dev))[:, 0].clamp(-1, 1).cpu().numpy()

    X = Y = None
    report = dict(args=vars(a), rounds=[])
    best = (-1.0, -1.0, -1)
    seed_ctr = 1
    config = dict(obs_dim=39, act_dim=ACT, chunk=1, hidden=a.hidden, depth=a.depth, horizon=1, task=a.task)
    for rnd in range(a.rounds + 1):
        beta = 1.0 if rnd == 0 else a.beta0 * a.decay ** (rnd - 1)
        model.eval()
        col_once = []
        for _ in range(a.episodes):
            x, y, once, _ = run_episodes(venv, a.envs, list(range(seed_ctr, seed_ctr + a.envs)), student, beta, a.max_steps, rng)
            seed_ctr += a.envs
            X = x if X is None else np.concatenate([X, x])
            Y = y if Y is None else np.concatenate([Y, y])
            col_once.append(once.mean())
        if rnd == 0:
            Xt = torch.as_tensor(X)
            model.obs_mean.copy_(Xt.mean(0).to(dev))
            model.obs_std.copy_(Xt.std(0).clamp(min=1e-3).to(dev))
        Xd, Yd = torch.as_tensor(X, device=dev), torch.as_tensor(Y, device=dev)
        model.train()
        run = 0.0
        for g in range(a.grad_steps):
            idx = torch.randint(0, len(Xd), (a.batch,), device=dev)
            loss = ((model(Xd[idx])[:, 0] - Yd[idx]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (g + 1) % 1000 == 0:
                run += loss.item()
        model.eval()
        ev_once, ev_end = [], []
        for _ in range(a.eval_episodes):  # the student alone on fresh seeds (offset far from the training seeds)
            _, _, once, last = run_episodes(venv, a.envs, list(range(10 ** 6 + seed_ctr, 10 ** 6 + seed_ctr + a.envs)), student, 0.0,
                                            a.max_steps, rng)
            seed_ctr += a.envs
            ev_once.append(once.mean())
            ev_end.append(last.mean())
        so, se = float(np.mean(ev_once)), float(np.mean(ev_end))
        ck = dict(model=model.state_dict(), config=config, round=rnd, success_once=so, success_at_end=se)
        torch.save(ck, os.path.join(a.out, f"policy_r{rnd}.pt"))
        if (min(so, se), so + se) >= (min(best[0], best[1]), best[0] + best[1]):  # the weaker of the two numbers first: tuple order picked push-back round 1 (0.97 / 0.70) over round 2 (0.94 / 0.92, qualified)
            best = (so, se, rnd)
            torch.save(ck, os.path.join(a.out, "policy.pt"))
        row = dict(round=rnd, beta=round(beta, 4), frames=len(X), loss=round(run / max(1, a.grad_steps // 1000), 6),
                   collect_success_once=round(float(np.mean(col_once)), 4), success_once=round(so, 4), success_at_end=round(se, 4),
                   minutes=round((time.time() - t0) / 60, 1))
        report["rounds"].append(row)
        report["best"] = dict(round=best[2], success_once=best[0], success_at_end=best[1])
        json.dump(report, open(os.path.join(a.out, "dagger.json"), "w"), indent=1)
        print("ROUND", json.dumps(row), flush=True)
        if so >= a.stop and se >= a.stop:
            break
    n_eval = a.envs * a.eval_episodes
    line = dict(env_id=f"metaworld:{a.task}", robot="Sawyer", policy="dagger_state", seed=a.seed, n=n_eval, success_once=best[0],
                success_at_end=best[1], kind="dagger_state", ckpt=os.path.join(a.out, "policy.pt"), round=best[2],
                net=f"{a.depth}x{a.hidden}", expert="metaworld.policies")
    if best[0] >= a.stop and best[1] >= a.stop:  # a qualified teacher: its evaluation line
        with open(os.path.join(a.out, "eval", "ent_hold_s0.jsonl"), "a") as fh:
            fh.write(json.dumps(line) + "\n")
    print("DAGGER_DONE", json.dumps(line), flush=True)
    venv.close()


if __name__ == "__main__":
    main()
