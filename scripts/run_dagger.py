"""BC from the scripted teacher, then DAgger rounds, on PegInsertionSide-v1 (GPU sim).

Round 0 is plain BC on U successful teacher demos. Each later round runs the current
student, labels every visited state with the re-entrant teacher, adds those
(state, label-chunk) pairs to the aggregate dataset and retrains from scratch with a
fixed number of gradient steps. Chunk targets along a student trajectory are the
teacher's labels at the states the student actually visited.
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
from kmn.data import build_chunk_targets  # noqa: E402
from kmn.gpu_env import ChunkRunner, make_env, rollout  # noqa: E402
from kmn.teachers import TASKS, arm_scale, spec  # noqa: E402
from kmn.train_bc import train_bc  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--env-id", default="PegInsertionSide-v1", choices=list(TASKS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--max-steps", type=int, default=0, help="0: the task's registered episode length")
    p.add_argument("--U", type=int, default=1000, help="successful teacher demos for round 0")
    p.add_argument("--rounds", type=int, default=5, help="DAgger rounds after round 0")
    p.add_argument("--grad-steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--exec-horizon", type=int, default=4)
    p.add_argument("--eval-seed", type=int, default=1_000_000)
    p.add_argument("--teacher-dither", type=float, default=0.0,
                   help="DART-style demos: the teacher executes its action plus N(0, sigma) on the arm dims, "
                        "the stored label stays the clean action (0.02 = 2 mm per step)")
    p.add_argument("--full-episodes", action="store_true",
                   help="demos and DAgger data run to the time limit instead of stopping at the first success, and a "
                        "demo counts as successful only if it still is at the end: the policy also learns to keep the "
                        "task solved (cut demos leave BC blind after success)")
    p.add_argument("--noisy-labels", action="store_true",
                   help="A3 weak teacher: with --teacher-dither, the stored round-0 label is the EXECUTED action "
                        "(clamped to [-1, 1] before the env, as eval_compare.py's teacher_dither does) instead of the "
                        "clean one, so BC clones the noisy teacher's real behaviour; round 0 only (--rounds 0)")
    p.add_argument("--verifier-fn", type=float, default=0.0,
                   help="A4: probability that the demo filter drops a successful teacher episode")
    p.add_argument("--verifier-fp", type=float, default=0.0,
                   help="A4: probability that the demo filter keeps a failed teacher episode as a demo")
    args = p.parse_args()
    if args.noisy_labels and args.rounds:
        p.error("--noisy-labels labels the round-0 demos only: use --rounds 0")
    return args


def to_bc_episodes(episodes, use_labels):
    return [dict(obs=ep["obs"], actions=ep["labels"] if use_labels else ep["actions"]) for ep in episodes if len(ep["obs"])]


def evaluate(env, policy, args):
    runner = ChunkRunner(args.num_envs, args.chunk, spec(args.env_id)["act_dim"], args.exec_horizon, env.unwrapped.device)
    _, stats = rollout(env, args.eval_seed, args.max_steps, lambda obs: runner.action(policy, obs.float()))
    return stats


def main():
    args = parse_args()
    cfg = TASKS[args.env_id]
    args.max_steps = args.max_steps or cfg["max_steps"]
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(args.out, exist_ok=True)
    tb = SummaryWriter(os.path.join(args.out, "tb"))
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    env = make_env(args.env_id, args.num_envs, args.max_steps, reward_mode=cfg["reward_mode"])
    teacher = cfg["teacher"](env)
    train_seed = 1000 * (args.seed + 1)

    # ---- teacher demos ----
    arm = arm_scale(args.env_id, env.unwrapped.device)
    last = {}

    def teacher_label():
        last["a"] = teacher.act()
        return last["a"]

    def teacher_exec(obs):  # called right after teacher_label() for the same state
        a = last["a"] + args.teacher_dither * arm * torch.randn_like(last["a"])
        # --noisy-labels: clamp as eval_compare.py does (the PD controller clips the translation per component but only
        # normalizes the rotation by its norm), so the stored action is exactly what the env executes
        return a.clamp(-1.0, 1.0) if args.noisy_labels else a

    vg = torch.Generator().manual_seed(args.seed + 12345)  # its own stream: no noise -> the same demos as before

    def verifier(ep):  # A4: the success filter of the demos, with false negatives / false positives
        u = torch.rand(1, generator=vg).item()
        return u >= args.verifier_fn if ep["success_at_end" if args.full_episodes else "success"] else u < args.verifier_fp

    demos, k = [], 0
    while len(demos) < args.U:
        eps, st = rollout(env, train_seed + k, args.max_steps, teacher_exec, label_fn=teacher_label,
                          stop_at_success=not args.full_episodes)
        demos += [e for e in eps if verifier(e)]
        print(json.dumps(dict(stage="teacher", batch=k, **st)), flush=True)
        tb.add_scalar("teacher/success_once", st["success_once"], k)
        k += 1
    demos = demos[: args.U]
    data = to_bc_episodes(demos, use_labels=not args.noisy_labels)  # clean teacher actions, also when dithered (A3: executed)
    seed_cursor = train_seed + k

    history = []
    for rnd in range(args.rounds + 1):
        obs, tgt = build_chunk_targets(data, chunk=args.chunk)
        t0 = time.time()
        epochs = args.grad_steps * args.batch / len(obs)
        policy, info = train_bc(obs, tgt, epochs=epochs, seed=args.seed + rnd, batch=args.batch)
        t_train = time.time() - t0
        ev = evaluate(env, policy, args)
        rec = dict(round=rnd, n_samples=int(len(obs)), n_episodes=len(data), final_loss=info["final_loss"],
                   t_train=round(t_train, 1), **{f"eval_{k}": v for k, v in ev.items()})
        history.append(rec)
        print(json.dumps(rec), flush=True)
        torch.save(policy.state_dict(), os.path.join(args.out, f"policy_round{rnd}.pt"))
        tb.add_scalar("dagger/eval_success_once", ev["success_once"], rnd)
        tb.add_scalar("dagger/eval_success_at_end", ev["success_at_end"], rnd)
        tb.add_scalar("dagger/n_samples", len(obs), rnd)
        tb.add_scalar("dagger/bc_final_loss", info["final_loss"], rnd)
        tb.flush()
        if rnd == args.rounds:
            break

        # ---- DAgger: student acts, teacher labels ----
        runner = ChunkRunner(args.num_envs, args.chunk, spec(args.env_id)["act_dim"], args.exec_horizon,
                             env.unwrapped.device)
        eps, st = rollout(env, seed_cursor, args.max_steps, lambda obs: runner.action(policy, obs.float()),
                          label_fn=teacher.act, stop_at_success=not args.full_episodes)
        seed_cursor += 1
        data += to_bc_episodes(eps, use_labels=True)
        tb.add_scalar("dagger/collect_success_once", st["success_once"], rnd)
        print(json.dumps(dict(stage="collect", round=rnd, **st)), flush=True)

    with open(os.path.join(args.out, "history.json"), "w") as f:
        json.dump(history, f, indent=1)
    np.save(os.path.join(args.out, "final_obs_stats.npy"), np.stack([policy.obs_mean.cpu().numpy(), policy.obs_std.cpu().numpy()]))
    print("dagger finished", flush=True)


if __name__ == "__main__":
    main()
