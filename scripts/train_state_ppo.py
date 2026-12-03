"""State PPO from the task's reward alone, for any ManiSkill3 environment / robot / control mode / YCB object.
No action chunks: one MLP actor + critic over the privileged state, as in the ManiSkill3 PPO baseline; with --init-from the actor starts from
another checkpoint (a solved variant of the same task, or a DAgger student of scripts/dagger_prior.py).

Recipe (close to the ManiSkill3 PPO baseline defaults, not verified line by line against its source): gamma 0.8, lambda 0.9, 1024 envs x 50 steps, 4 epochs, 32 minibatches, clip 0.2,
no entropy bonus, target KL 0.1, 3 x 256 tanh MLPs with orthogonal init, initial log-std -0.5. The hold recipe of this project: success does not end the episode (ignore_terminations),
every step in success earns its reward, so the policy has to keep the object at the goal; a truncated episode bootstraps from the value of its final observation (as scripts/run_residual_ppo.py).
Every --eval-every iterations the policy is evaluated deterministically on all environments for one episode (the eval env pass costs a few seconds); training stops early when
success_once >= --stop-success and success at the end >= --stop-end. Output: <out>/ckpt_final.pt, <out>/log.jsonl, and one line (policy "rppo", condition "nominal", the format of
scripts/eval_compare.py) in --eval-out; its success_once_first10 is the 10-episode number of the project's evaluation protocol, success_once is over all envs.

  python scripts/train_state_ppo.py --env-id PickSingleYCB-v1 --robot fetch --ycb 013_apple --out runs/f_ycb_fetch_013_apple --eval-out runs/f_ycb_fetch_013_apple/eval/ent_hold_s0.jsonl
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kmn.residual_ppo import explained_variance, gae  # noqa: E402


def layer_init(layer, std=math.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


def mlp(i, o, hidden, last_std, layers=3):
    """`layers` hidden tanh layers of width `hidden` (3 x 256 = the ManiSkill3 PPO baseline)."""
    mods, d = [], i
    for _ in range(layers):
        mods += [layer_init(nn.Linear(d, hidden)), nn.Tanh()]
        d = hidden
    return nn.Sequential(*mods, layer_init(nn.Linear(d, o), std=last_std))


class Agent(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, init_logstd=-0.5, layers=3):
        super().__init__()
        self.critic = mlp(obs_dim, 1, hidden, 1.0, layers)
        self.actor_mean = mlp(obs_dim, act_dim, hidden, 0.01 * math.sqrt(2), layers)
        self.actor_logstd = nn.Parameter(torch.ones(1, act_dim) * init_logstd)

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def dist(self, x):
        mean = self.actor_mean(x)
        return torch.distributions.Normal(mean, self.actor_logstd.exp().expand_as(mean))


def net_size(ck):
    """(hidden, layers) of a checkpoint written by this script or by dagger_prior.py; checkpoints without such
    fields in their args are 3 x 256."""
    a = ck.get("args") or {}
    return int(a.get("hidden") or 256), int(a.get("layers") or 3)


def agent_for(ck, **kw):
    """An Agent with the sizes of checkpoint `ck` (not loaded; call load_state_dict yourself)."""
    h, l = net_size(ck)
    return Agent(ck["obs_dim"], ck["act_dim"], hidden=h, layers=l, **kw)


def apply_overrides(env_id, robot, overrides, T):
    """Task variants without new environment code: numeric parameters of a ManiSkill task are overridden for this process only. PickCube takes its sizes from the
    per-robot dict PICK_CUBE_CONFIGS (cube_half_size, goal_thresh, cube_spawn_half_size, max_goal_height ...), which is patched; every other key is a class attribute (goal_radius,
    cube_half_size, peg_half_length ...) of a registered subclass. Returns the environment id to make."""
    if not overrides:
        return env_id
    import mani_skill.envs  # noqa: F401
    from mani_skill.utils.registration import REGISTERED_ENVS, register_env

    if env_id.startswith("PickCube"):
        from mani_skill.envs.tasks.tabletop.pick_cube_cfgs import PICK_CUBE_CONFIGS

        own = "widowxai" if "WidowXAI" in env_id else "so100" if "SO100" in env_id else "panda"  # the per-robot environments fix robot_uids themselves (passing --robot fails)
        cfg = PICK_CUBE_CONFIGS[robot if robot in PICK_CUBE_CONFIGS else own]
        for k in [k for k in overrides if k in cfg]:
            cfg[k] = overrides.pop(k)
    if not overrides:
        return env_id
    base = REGISTERED_ENVS[env_id].cls
    uid = env_id.replace("-v1", "") + "-var-" + "-".join(f"{k}{v:g}" for k, v in sorted(overrides.items())) + "-v1"
    register_env(uid, max_episode_steps=T)(type(base.__name__ + "Var", (base,), dict(overrides)))
    return uid


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--set", nargs="*", default=[], help="task variant: numeric overrides key=value (see apply_overrides), e.g. cube_half_size=0.03 goal_radius=0.08")
    p.add_argument("--init-from", default=None, help="checkpoint (ckpt_final.pt) of a solved variant of the same environment and robot to start from")
    p.add_argument("--init-logstd", type=float, default=None, help="reset the policy's log-std after loading --init-from (e.g. -1.0)")
    # actor / critic size. Not given: the size of the --init-from checkpoint (variants of a base inherit it), else of <out>/ckpt_last.pt with
    # --resume (a run started small continues small), else 4 x 1024 (the ManiSkill3 PPO baseline uses 3 x 256)
    p.add_argument("--hidden", type=int, default=None, help="hidden width of actor and critic (default: --init-from's, the resumed run's, or 1024)")
    p.add_argument("--layers", type=int, default=None, help="number of hidden layers of actor and critic (default: --init-from's, the resumed run's, or 4)")
    p.add_argument("--abort-steps", type=int, default=0, help="give up (the line is written with aborted = true) when the evaluation after this many steps is below --abort-below")
    p.add_argument("--abort-below", type=float, default=0.02)
    p.add_argument("--no-reconfigure", action="store_true", help="reset without reconfigure=True (DrawTriangle-v1 crashes with a segmentation fault when its scene is rebuilt on the GPU at the first evaluation)")
    p.add_argument("--resume", action="store_true", help="continue from <out>/ckpt_last.pt when it exists (written after every evaluation)")
    p.add_argument("--env-id", required=True)
    p.add_argument("--robot", default=None, help="robot_uids, e.g. fetch, xarm6_robotiq, so100 (default: the task's own)")
    p.add_argument("--control-mode", default=None)
    p.add_argument("--ycb", default=None, help="PickSingleYCB: the one object every environment uses")
    p.add_argument("--reward-mode", default="normalized_dense")
    p.add_argument("--render-backend", default="none", help="none (default, state training needs no renderer) or gpu (PushT needs one to build its scene)")
    p.add_argument("--max-steps", type=int, default=0, help="0: the environment's registered episode length")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--num-steps", type=int, default=0, help="rollout length; 0: min(episode length, 100)")
    p.add_argument("--total-steps", type=int, default=10_240_000)
    p.add_argument("--gamma", type=float, default=0.8)
    p.add_argument("--lam", type=float, default=0.9)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--update-epochs", type=int, default=4)
    p.add_argument("--minibatches", type=int, default=32)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.1)
    p.add_argument("--critic-warmup", type=int, default=0, help="the first K iterations update only the critic (for --init-from starts)")
    p.add_argument("--no-hold", action="store_true", help="success ends the episode (default: the hold recipe, success does not end it)")
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--stop-success", type=float, default=0.95)
    p.add_argument("--stop-end", type=float, default=0.0, help="also require this success at the end of the episode to stop early (0: success_once alone; a high value can keep a solved task running to the step budget when its end success stays low)")
    p.add_argument("--eval-seed", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--eval-out", default=None)
    return p.parse_args()


def step_success(info, n):
    """Success of the step just taken. The vector env resets finished environments inside step() (auto_reset), so info["success"] of the LAST step of an episode already belongs to the new
    episode (False); the real one is in info["final_info"] (masked by info["_final_info"]). Reading info["success"] there gives a success_at_end of
    about 0; evaluation lines without end_ok were written that way and must be measured again."""
    s = info["success"].bool()
    fi, m = info.get("final_info"), info.get("_final_info")
    if fi is not None and "success" in fi:
        fs = fi["success"].bool()
        if fs.shape[0] == n:
            s = torch.where(m.bool(), fs, s) if m is not None else fs
        elif m is not None and fs.shape[0] == int(m.sum()):
            s = s.clone()
            s[m.bool()] = fs
    return s


RECONF = True  # False with --no-reconfigure


def finite(x):
    """NaN / inf in observations (an environment whose physics broke, seen at 16,384 environments) become 0, so one bad environment cannot
    turn the policy's output into NaN for all of them."""
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1e4, 1e4)


@torch.no_grad()
def evaluate(envs, agent, T, seed):
    """One deterministic episode in every environment: (success_once, success_at_end) per environment."""
    obs, _ = envs.reset(seed=seed, options=dict(reconfigure=RECONF))
    n = obs.shape[0]
    once = torch.zeros(n, dtype=torch.bool, device=obs.device)
    s = once
    for _ in range(T):
        obs, _, _, _, info = envs.step(agent.actor_mean(finite(obs)).clamp(-1.0, 1.0))
        s = step_success(info, n)
        once = once | s
    return once, s


def save_atomic(obj, path):
    """torch.save through a temporary file, so that a crash during the write leaves the previous checkpoint intact."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    global RECONF
    a = parse_args()
    RECONF = not a.no_reconfigure
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

    if a.env_id.startswith("KMN-Dyn-"):  # our dynamic tasks
        import kmn.dynamic_envs  # noqa: F401

    torch.manual_seed(a.seed)
    # TF32 only for joint control: pd_ee_* controllers solve their IK on the GPU (bmm / linalg.solve), and TF32 makes those joint
    # targets inaccurate (scripted experts and DAgger students in pd_ee_* modes degrade with TF32 on)
    torch.backends.cuda.matmul.allow_tf32 = not (a.control_mode or "").startswith("pd_ee")
    os.makedirs(a.out, exist_ok=True)
    spec = gym.spec(a.env_id)
    T = a.max_steps or spec.max_episode_steps
    S = a.num_steps or min(T, 100)
    # --render-backend gpu: PushT builds its table from render shapes and fails without a renderer ('NoneType' has no attribute 'render_shapes')
    kw = dict(num_envs=a.num_envs, obs_mode="state", sim_backend="physx_cuda", render_backend=a.render_backend, max_episode_steps=T, reward_mode=a.reward_mode)
    if a.num_envs >= 8192:  # the tasks' default GPU contact buffers overflow at 16k environments (StackPyramid: illegal memory access): 8x larger
        kw["sim_config"] = dict(gpu_memory_config=dict(temp_buffer_capacity=2**26, max_rigid_contact_count=2**23, max_rigid_patch_count=2**21, heap_capacity=2**28,
                                                       found_lost_pairs_capacity=2**27, found_lost_aggregate_pairs_capacity=2**27, total_aggregate_pairs_capacity=2**27))
    if a.robot:
        kw["robot_uids"] = a.robot
    if a.control_mode:
        kw["control_mode"] = a.control_mode
    overrides = {kv.split("=", 1)[0]: float(kv.split("=", 1)[1]) for kv in a.set}
    env = gym.make(apply_overrides(a.env_id, a.robot, dict(overrides), T), **kw)
    if a.ycb:
        env.unwrapped.all_model_ids = np.array([a.ycb])
    if isinstance(env.action_space, gym.spaces.Dict):  # two-robot tasks (TwoRobotPickCube): one flat action for both arms, as ManiSkill's own ppo.py does
        from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper
        env = FlattenActionSpaceWrapper(env)
    envs = ManiSkillVectorEnv(env, auto_reset=True, ignore_terminations=not a.no_hold, record_metrics=True)
    dev = env.unwrapped.device
    obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
    ck0 = torch.load(a.init_from, map_location=dev, weights_only=False) if a.init_from else None
    last_path = os.path.join(a.out, "ckpt_last.pt")
    if ck0 is not None:
        h0, l0 = net_size(ck0)
    elif a.resume and os.path.isfile(last_path):
        h0, l0 = net_size(torch.load(last_path, map_location="cpu", weights_only=False))
    else:
        h0, l0 = 1024, 4
    a.hidden = a.hidden or h0
    a.layers = a.layers or l0
    agent = Agent(obs_dim, act_dim, hidden=a.hidden, layers=a.layers).to(dev)
    if ck0 is not None:  # warm start from a solved neighbouring variant : same environment and robot, so the same observation and action sizes
        assert ck0["obs_dim"] == obs_dim and ck0["act_dim"] == act_dim, "init checkpoint has other sizes"
        assert (h0, l0) == (a.hidden, a.layers), f"init checkpoint is {l0} x {h0}, asked for {a.layers} x {a.hidden}"
        agent.load_state_dict(ck0["model"])
        if a.init_logstd is not None:
            agent.actor_logstd.data.fill_(a.init_logstd)
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    n = a.num_envs
    iters = a.total_steps // (n * S)
    mb = n * S // a.minibatches
    cfg = dict(vars(a), obs_dim=obs_dim, act_dim=act_dim, episode_len=T, rollout_len=S)
    with open(os.path.join(a.out, "args.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    logf = open(os.path.join(a.out, "log.jsonl"), "a")
    buf = {k: torch.zeros((S, n) + s_, device=dev) for k, s_ in dict(obs=(obs_dim,), act=(act_dim,), logp=(), rew=(), done=(), val=()).items()}
    obs, _ = envs.reset(seed=a.seed + 1, options=dict(reconfigure=RECONF))
    global_step, t0, last_eval, aborted = 0, time.time(), None, False
    # crash safety (a long run is lost if the process dies with no checkpoint): after every evaluation the newest state
    # (model + optimizer) goes to ckpt_last.pt and the best model by success at the end to ckpt_best.pt; --resume continues from ckpt_last.pt
    start_it, best_end, step0 = 1, -1.0, 0
    last_path = os.path.join(a.out, "ckpt_last.pt")
    if a.resume and os.path.isfile(last_path):
        ck1 = torch.load(last_path, map_location=dev, weights_only=False)
        agent.load_state_dict(ck1["model"])
        opt.load_state_dict(ck1["opt"])
        global_step, start_it, best_end = ck1["global_step"], ck1["iteration"] + 1, ck1.get("best_end", -1.0)
        # resumed with another number of environments (e.g. 4096 -> 16384): count iterations from the steps already done, so the budget
        # (--total-steps) still holds; with the same rollout size this is iteration + 1 as before
        start_it = global_step // (n * S) + 1
        step0 = global_step
        print(json.dumps(dict(resumed_from_iteration=ck1["iteration"], step=global_step)), flush=True)
    # a start from another policy (--init-from, e.g. a DAgger student) is evaluated before any update: when it already meets the stop rule it is the
    # teacher as it is (PPO from a good DAgger student can collapse within a few iterations while the critic starts random),
    # and ckpt_best starts from it
    pre_stop = False
    if ck0 is not None and start_it == 1:
        once, end = evaluate(envs, agent, T, a.eval_seed)
        last_eval = (once, end)
        log0 = dict(iteration=0, step=0, eval_success_once=round(once.float().mean().item(), 4), eval_success_end=round(end.float().mean().item(), 4))
        print(json.dumps(log0), flush=True)
        logf.write(json.dumps(log0) + "\n")
        logf.flush()
        best_end = log0["eval_success_end"]
        save_atomic(dict(model=agent.state_dict(), obs_dim=obs_dim, act_dim=act_dim, args=cfg, global_step=0, iteration=0, eval_success_once=log0["eval_success_once"],
                         eval_success_end=log0["eval_success_end"]), os.path.join(a.out, "ckpt_best.pt"))
        pre_stop = log0["eval_success_once"] >= a.stop_success and log0["eval_success_end"] >= a.stop_end
        obs, _ = envs.reset(seed=a.seed + 1, options=dict(reconfigure=RECONF))
    for it in range(start_it, 0 if pre_stop else iters + 1):
        ep_succ, ep_ret = [], []
        for t in range(S):
            with torch.no_grad():
                d = agent.dist(obs)
                u = d.sample()
                buf["logp"][t] = d.log_prob(u).sum(-1)
                buf["val"][t] = agent.value(obs)
            buf["obs"][t], buf["act"][t] = obs, u
            obs, rew, term, trunc, info = envs.step(u.clamp(-1.0, 1.0))
            obs = finite(obs)
            done = term | trunc
            rew = torch.nan_to_num(rew.float(), nan=0.0, posinf=0.0, neginf=0.0)
            if done.any():
                with torch.no_grad():
                    fv = agent.value(finite(info["final_observation"]))
                rew = rew + a.gamma * torch.where(term, torch.zeros_like(fv), fv) * done.float()
                ep = info["final_info"]["episode"]
                m = info["_final_info"]
                ep_succ.append(ep["success_once"][m].float())
                ep_ret.append(ep["return"][m].float())
            buf["rew"][t], buf["done"][t] = rew, done.float()
            global_step += n
        with torch.no_grad():
            adv, ret = gae(buf["rew"], buf["val"], agent.value(obs), buf["done"], a.gamma, a.lam)
        flat = {k: v.reshape((n * S,) + v.shape[2:]) for k, v in buf.items()}
        f_adv, f_ret = adv.reshape(-1), ret.reshape(-1)
        stats = dict(pg=0.0, v=0.0, kl=0.0, n=0)
        for _ in range(a.update_epochs):
            perm = torch.randperm(n * S, device=dev)
            for s0 in range(0, n * S, mb):
                idx = perm[s0:s0 + mb]
                d = agent.dist(flat["obs"][idx])
                logp = d.log_prob(flat["act"][idx]).sum(-1)
                ratio = (logp - flat["logp"][idx]).exp()
                adv_b = f_adv[idx]
                adv_b = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)
                pg = torch.max(-adv_b * ratio, -adv_b * ratio.clamp(1 - a.clip, 1 + a.clip)).mean()
                v_loss = 0.5 * (agent.value(flat["obs"][idx]) - f_ret[idx]).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                # --critic-warmup: the first iterations train the value function only (the actor of an --init-from start is not pushed around by
                # advantages of a random critic)
                loss = a.vf_coef * v_loss if it <= a.critic_warmup else pg - a.ent_coef * ent + a.vf_coef * v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), a.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (logp - flat["logp"][idx])).mean().item()
                stats["pg"] += pg.item()
                stats["v"] += v_loss.item()
                stats["kl"] += kl
                stats["n"] += 1
            if a.target_kl and stats["kl"] / stats["n"] > a.target_kl:
                break
        k = max(stats.pop("n"), 1)
        log = dict(iteration=it, step=global_step, sps=int((global_step - step0) / (time.time() - t0)), std=round(agent.actor_logstd.exp().mean().item(), 3),
                   explained_var=round(explained_variance(buf["val"].reshape(-1), f_ret), 3), **{f"loss_{key}": round(val / k, 5) for key, val in stats.items()})
        if ep_succ:
            log.update(train_success_once=round(torch.cat(ep_succ).mean().item(), 4), train_return=round(torch.cat(ep_ret).mean().item(), 3))
        stop = False
        if it % a.eval_every == 0 or it == iters:
            once, end = evaluate(envs, agent, T, a.eval_seed)
            last_eval = (once, end)
            log.update(eval_success_once=round(once.float().mean().item(), 4), eval_success_end=round(end.float().mean().item(), 4))
            if log["eval_success_end"] >= best_end:
                best_end = log["eval_success_end"]
                save_atomic(dict(model=agent.state_dict(), obs_dim=obs_dim, act_dim=act_dim, args=cfg, global_step=global_step, iteration=it, eval_success_once=log["eval_success_once"],
                                 eval_success_end=log["eval_success_end"]), os.path.join(a.out, "ckpt_best.pt"))
            save_atomic(dict(model=agent.state_dict(), opt=opt.state_dict(), obs_dim=obs_dim, act_dim=act_dim, args=cfg, global_step=global_step, iteration=it, best_end=best_end,
                             eval_success_once=log["eval_success_once"], eval_success_end=log["eval_success_end"]), last_path)
            stop = log["eval_success_once"] >= a.stop_success and log["eval_success_end"] >= a.stop_end
            if a.abort_steps and global_step >= a.abort_steps and log["eval_success_once"] < a.abort_below:
                stop, aborted = True, True
            obs, _ = envs.reset(seed=a.seed + 1 + it, options=dict(reconfigure=RECONF))
        print(json.dumps(log), flush=True)
        logf.write(json.dumps(log) + "\n")
        logf.flush()
        if stop or it == iters:
            break
    torch.save(dict(model=agent.state_dict(), obs_dim=obs_dim, act_dim=act_dim, args=cfg, global_step=global_step), os.path.join(a.out, "ckpt_final.pt"))
    once, end = last_eval if last_eval is not None else evaluate(envs, agent, T, a.eval_seed)
    r = dict(env_id=a.env_id, robot=a.robot, control_mode=a.control_mode, object=a.ycb, policy="rppo", condition="nominal", seed=a.eval_seed, n=int(once.numel()),
             success_once=once.float().mean().item(), success_at_end=end.float().mean().item(), success_once_first10=once[:10].float().mean().item(),
             success_at_end_first10=end[:10].float().mean().item(), steps=global_step, kind="pure_ppo", ckpt=os.path.join(a.out, "ckpt_final.pt"), overrides=overrides,
             aborted=aborted, end_ok=True)  # end_ok: success_at_end is read with step_success (final_info); lines without it come from an older version that read it wrongly
    print("STATE_EVAL", json.dumps(r), flush=True)
    if a.eval_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.eval_out)), exist_ok=True)
        with open(a.eval_out, "a") as fh:
            fh.write(json.dumps(r) + "\n")
    print("ppo finished", flush=True)


if __name__ == "__main__":
    main()
