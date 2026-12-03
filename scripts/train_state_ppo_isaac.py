"""State PPO from the reward alone for Isaac Lab tasks: Isaac Lab's own rsl-rl PPO (OnPolicyRunner, the task's registered
agent configuration) run headless in an Isaac Lab Python environment (tested with Isaac Lab 2.3.2, Isaac Sim 5.1, rsl-rl-lib 5.0.1), trained in chunks of --chunk iterations; after every chunk the
deterministic policy is evaluated on all environments for one episode and a SUCCESS per environment is computed. Isaac Lab tasks have no success flag, so success is defined here, by
task family (our definitions, written into every evaluation line as "criterion"; thresholds are arguments):

  velocity_tracking  manager-based locomotion with a "base_velocity" command: the episode ends by time-out (no early termination: no fall) and the episode-mean tracking errors
                     error_vel_xy < --vel-xy (0.3 m/s) and error_vel_yaw < --vel-yaw (0.3 rad/s)
  ee_pose_reach      every pose command term (UniformPoseCommand, e.g. "ee_pose"): at the end of the episode position_error < --pos-tol (0.03 m) and orientation_error < --rot-tol (0.3 rad)
  object_goal        Lift tasks (scene entity "object", command "object_pose"): at the end the object is within --obj-tol (0.05 m) of the commanded goal position, as the reward does
  drawer_open        Open-Drawer tasks (scene entity "cabinet"): at the end the top drawer joint is open by more than --drawer-open (0.2 m)
  gear_keypoint      Deploy-GearAssembly tasks (reward term "end_effector_gear_keypoint_tracking"): no early termination (the gear was not dropped or tilted) and at the end the
                     task's own keypoint error between the held gear and its place on the gear base is < --kp-tol (0.005; both error statistics are written to details)
  survival            tasks without a task-specific rule (Cartpole): the episode ends by time-out, no early termination
success_once and success_at_end are the same number here (the fraction of environments that satisfy the rule at the end of the episode), so "qualified = success_once >= 0.5" keeps its
meaning; the evaluation line is written in the format of scripts/train_state_ppo.py (policy "rppo", condition "nominal", kind "pure_ppo_isaac", end_ok true). Training stops early when
the success is >= --stop-success after a chunk, and the run is given up (aborted = true) when after half of the iteration budget the success is below --abort-below.
Output: <out>/ckpt_final.pt (the ACTOR only: model = actor state dict incl. the observation normaliser, obs_dim, act_dim, args), <out>/model_final.pt (the full rsl-rl checkpoint),
<out>/log.jsonl (one line per chunk), --eval-out (the evaluation line).

  CUDA_VISIBLE_DEVICES=0 python scripts/train_state_ppo_isaac.py --task Isaac-Reach-Franka-v0 --out runs/i_reach_franka --eval-out runs/i_reach_franka/eval/ent_hold_s0.jsonl
(run with the Isaac Lab Python environment)
"""

import argparse
import json
import os
import sys
import time

IL = os.environ.get("ISAACLAB_DIR", os.path.join(os.path.expanduser("~"), "IsaacLab"))  # an Isaac Lab source checkout (for its scripts/reinforcement_learning/rsl_rl/cli_args.py)
sys.path.insert(0, os.path.join(IL, "scripts", "reinforcement_learning", "rsl_rl"))
# with a pip-installed Isaac Lab (no scripts/ folder), an unchanged copy of the same Isaac Lab file may be put in scripts/isaaclab_rsl_rl/ next to this script
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "isaaclab_rsl_rl"))
# if the installed isaaclab_rl predates the rsl-rl 4/5 configuration format, an isaaclab_rl package from a matching Isaac Lab checkout may be put
# in scripts/isaaclab_rsl_rl/vendor/; it is put first on the path for this process only
_vendor = os.path.join(os.path.dirname(os.path.abspath(__file__)), "isaaclab_rsl_rl", "vendor")
if not os.path.isdir(IL) and os.path.isdir(os.path.join(_vendor, "isaaclab_rl")):
    sys.path.insert(0, _vendor)

from isaaclab.app import AppLauncher  # noqa: E402

import cli_args  # noqa: E402  (Isaac Lab's scripts/reinforcement_learning/rsl_rl/cli_args.py)

parser = argparse.ArgumentParser(description="State PPO for an Isaac Lab task")
parser.add_argument("--task", required=True)
parser.add_argument("--num-envs", type=int, default=0, help="0: the task's registered number of environments")
parser.add_argument("--max-iterations", type=int, default=0, help="0: the task's registered number of iterations")
parser.add_argument("--iteration-cap", type=int, default=1000, help="upper limit of the iteration budget (the registered budgets of some tasks are 5000)")
parser.add_argument("--chunk", type=int, default=100, help="iterations between two evaluations")
parser.add_argument("--stop-success", type=float, default=0.95)
parser.add_argument("--abort-below", type=float, default=0.02)
parser.add_argument("--vel-xy", type=float, default=0.3)
parser.add_argument("--vel-yaw", type=float, default=0.3)
parser.add_argument("--pos-tol", type=float, default=0.03)
parser.add_argument("--rot-tol", type=float, default=0.3)
parser.add_argument("--obj-tol", type=float, default=0.05)
parser.add_argument("--drawer-open", type=float, default=0.2)
parser.add_argument("--kp-tol", type=float, default=0.005)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume-model", default=None, help="continue a run of this script from its own model_final.pt (rsl-rl format: model, optimizer, "
                    "iteration), e.g. a teacher that ran out of iterations below the target")
parser.add_argument("--init-ckpt", default=None, help="start from a pretrained checkpoint (NVIDIA's rsl-rl < 4 or RL-Games format, see init_from_pretrained); "
                    "the start policy is evaluated first (iteration 0) and training is skipped when it already reaches --stop-success")
parser.add_argument("--out", required=True)
parser.add_argument("--eval-out", default=None)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
sys.argv = [sys.argv[0]] + hydra_args
if os.environ.get("ISAAC_ASSET_ROOT"):  # a local copy of the Isaac assets instead of NVIDIA's asset server (for machines that cannot reach it or reach it slowly)
    _root = os.environ["ISAAC_ASSET_ROOT"]
    args_cli.kit_args = ((getattr(args_cli, "kit_args", "") or "") + f" --/persistent/isaac/asset_root/default={_root} --/persistent/isaac/asset_root/cloud={_root}").strip()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from packaging import version  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402
if _vendor in sys.path:  # the installed isaaclab_rl is an editable install whose import finder maps the package and its submodules: a finder placed first sends them to the copy
    import importlib.abc  # noqa: E402
    import importlib.machinery  # noqa: E402

    class _VendorFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "isaaclab_rl" or name.startswith("isaaclab_rl."):
                return importlib.machinery.PathFinder.find_spec(name, [os.path.join(_vendor, *name.split(".")[:-1])])
            return None

    sys.meta_path.insert(0, _VendorFinder())
    for _m in [m for m in sys.modules if m == "isaaclab_rl" or m.startswith("isaaclab_rl.")]:
        del sys.modules[_m]
    import isaaclab_rl.rsl_rl as _r  # noqa: E402

    print("isaaclab_rl.rsl_rl from", _r.__file__, flush=True)
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
installed_version = metadata.version("rsl-rl-lib")


def command_terms(u):
    """{term name: term} of the manager-based environment's command manager (empty for direct environments)."""
    cm = getattr(u, "command_manager", None)
    if cm is None:
        return {}
    return {name: cm.get_term(name) for name in cm.active_terms}


@torch.inference_mode()
def evaluate(env, runner, a):
    """One deterministic episode in every environment. Returns (success per environment [bool tensor], criterion name, details dict)."""
    u = env.unwrapped
    n = u.num_envs
    T = int(u.max_episode_length)
    policy = runner.get_inference_policy(device=u.device)
    obs, _ = env.reset()
    terms = command_terms(u)
    early = torch.zeros(n, dtype=torch.bool, device=u.device)  # terminated before the time-out
    ret = torch.zeros(n, device=u.device)
    alive = torch.ones(n, dtype=torch.bool, device=u.device)
    snap = {}
    cab_j, dmax = None, None
    try:  # Franka-Cabinet-Direct ends an episode as soon as the drawer is open (> 0.39 m): keep the largest opening seen while alive
        if "cabinet" in u.scene.keys():
            cab_j = u.scene["cabinet"].find_joints("drawer_top_joint")[0][0]
            dmax = torch.full((n,), -1.0, device=u.device)
            dlast = torch.full((n,), -1.0, device=u.device)  # opening at the last step of each environment's episode (the direct task resets one step before T - 2)
    except Exception:  # noqa: BLE001
        cab_j = None
    for t in range(T):
        if cab_j is not None:
            jp = u.scene["cabinet"].data.joint_pos[:, cab_j]
            dmax = torch.where(alive, torch.maximum(dmax, jp), dmax)
            dlast = torch.where(alive, jp, dlast)
        actions = policy(obs)
        obs, rew, dones, _ = env.step(actions)
        if version.parse(installed_version) >= version.parse("4.0.0"):
            policy.reset(dones)
        term = u.reset_terminated.bool()
        ret += torch.where(alive, rew.float(), torch.zeros_like(ret))
        early |= term & alive
        alive &= ~dones.bool()
        if t == T - 2:  # the step before the last one: the last step resets the environments (states and command metrics are re-initialised)
            for name, term_obj in terms.items():
                snap[name] = {k: v.detach().clone() for k, v in term_obj.metrics.items()}
            snap["_object"] = None
            try:
                if "object" in u.scene.keys() and "object_pose" in terms:
                    robot, obj = u.scene["robot"], u.scene["object"]
                    des_pos_b = u.command_manager.get_command("object_pose")[:, :3]
                    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b)
                    snap["_object"] = torch.norm(des_pos_w - obj.data.root_pos_w, dim=1)
            except Exception as e:  # noqa: BLE001
                snap["_object_error"] = str(e)[:100]
            snap["_drawer"] = None
            try:
                if "cabinet" in u.scene.keys():
                    cab = u.scene["cabinet"]
                    jid = cab.find_joints("drawer_top_joint")[0][0]
                    snap["_drawer"] = cab.data.joint_pos[:, jid].clone()
            except Exception as e:  # noqa: BLE001
                snap["_drawer_error"] = str(e)[:100]
            snap["_kp"] = None
            try:
                rm = getattr(u, "reward_manager", None)
                if rm is not None and "end_effector_gear_keypoint_tracking" in rm.active_terms:
                    tc = rm.get_term_cfg("end_effector_gear_keypoint_tracking")
                    snap["_kp"] = tc.func(u, **tc.params).detach().clone().float()
            except Exception as e:  # noqa: BLE001
                print("gear keypoint error not available:", str(e)[:200], flush=True)
    ok_time = ~early
    details = dict(episode_steps=T, mean_return=float(ret.mean()), survived=float(ok_time.float().mean()))
    pose_terms = [nm for nm in terms if "position_error" in snap.get(nm, {})]
    if "base_velocity" in snap and "error_vel_xy" in snap["base_velocity"]:
        e_xy, e_yaw = snap["base_velocity"]["error_vel_xy"], snap["base_velocity"]["error_vel_yaw"]
        details.update(error_vel_xy=float(e_xy.mean()), error_vel_yaw=float(e_yaw.mean()))
        return ok_time & (e_xy < a.vel_xy) & (e_yaw < a.vel_yaw), "velocity_tracking", details
    if snap.get("_object") is not None:
        dist = snap["_object"]
        details.update(object_goal_distance=float(dist.mean()))
        return ok_time & (dist < a.obj_tol), "object_goal", details
    if snap.get("_drawer") is not None:
        pos = snap["_drawer"]
        details.update(drawer_joint_pos=float(pos.mean()))
        good = ok_time & (pos > a.drawer_open)
        if dmax is not None:  # an episode that ended early with the drawer open counts (the direct cabinet task terminates on success)
            good |= early & (dmax > a.drawer_open)
            good |= ok_time & (dlast > a.drawer_open)
            details.update(drawer_max_open=float(dmax.mean()), drawer_last_open=float(dlast.mean()), ended_early=float(early.float().mean()))
        return good, "drawer_open", details
    if snap.get("_kp") is not None:
        kp = snap["_kp"]
        details.update(keypoint_error=float(kp.mean()), keypoint_error_median=float(kp.median()), keypoint_error_survivors=float(kp[ok_time].mean()) if bool(ok_time.any()) else -1.0)
        return ok_time & (kp < a.kp_tol), "gear_keypoint", details
    if pose_terms:
        good = ok_time.clone()
        for nm in pose_terms:
            pe = snap[nm]["position_error"]
            good &= pe < a.pos_tol
            details["position_error_" + nm] = float(pe.mean())
            if "orientation_error" in snap[nm]:
                oe = snap[nm]["orientation_error"]
                good &= oe < a.rot_tol
                details["orientation_error_" + nm] = float(oe.mean())
        return good, "ee_pose_reach", details
    return ok_time, "survival", details


def init_from_pretrained(runner, path):
    """Start actor and critic from one of NVIDIA's pretrained Isaac Lab checkpoints
    (Assets/Isaac/5.1/Isaac/IsaacLab/PretrainedCheckpoints/...): an rsl-rl < 4 checkpoint (model_state_dict: actor.N / critic.N / std) or an RL-Games one (model:
    a2c_network.actor_mlp.N shared trunk, mu, value, sigma = log-std, running_mean_std of the observations, value_mean_std of the value). The Linear layers are copied
    in order (shapes must match), the observation normalisation is put into the model's normaliser or, when it has none, folded into the first layer, the value
    normalisation is folded into the value layer, and the action std is copied. Returns a dict of what was done."""
    import torch.nn as nn

    d = torch.load(path, map_location="cpu", weights_only=False)
    obs_mean = obs_std = v_mean = v_std = None
    if "model_state_dict" in d:  # rsl-rl < 4
        sd = d["model_state_dict"]

        def layers(pre):
            ks = sorted([k for k in sd if k.startswith(pre + ".") and k.endswith(".weight")], key=lambda k: int(k.split(".")[1]))
            return [(sd[k], sd[k[:-6] + "bias"]) for k in ks]

        a_l, c_l = layers("actor"), layers("critic")
        std = sd["std"] if "std" in sd else torch.exp(sd["log_std"])
        kind = "rsl_rl<4"
    else:  # RL-Games
        sd = d["model"]
        ks = sorted([k for k in sd if k.startswith("a2c_network.actor_mlp.") and k.endswith(".weight")], key=lambda k: int(k.split(".")[2]))
        trunk = [(sd[k], sd[k[:-6] + "bias"]) for k in ks]
        a_l = trunk + [(sd["a2c_network.mu.weight"], sd["a2c_network.mu.bias"])]
        c_l = trunk + [(sd["a2c_network.value.weight"], sd["a2c_network.value.bias"])]
        std = torch.exp(sd["a2c_network.sigma"])
        if "running_mean_std.running_mean" in sd:
            obs_mean = sd["running_mean_std.running_mean"].float()
            obs_std = torch.sqrt(sd["running_mean_std.running_var"].float() + 1e-5)
        if "value_mean_std.running_mean" in sd:
            v_mean = sd["value_mean_std.running_mean"].float()
            v_std = torch.sqrt(sd["value_mean_std.running_var"].float() + 1e-5)
        kind = "rl_games"
    done = dict(kind=kind, path=path)
    for name, src in (("actor", a_l), ("critic", c_l)):
        model = getattr(runner.alg, name)
        lin = [m for m in model.mlp.modules() if isinstance(m, nn.Linear)]
        assert len(lin) == len(src) and all(m.weight.shape == w.shape for m, (w, _) in zip(lin, src)), \
            f"{name}: layer shapes differ: {[tuple(m.weight.shape) for m in lin]} vs {[tuple(w.shape) for w, _ in src]}"
        with torch.no_grad():
            for m, (w, b) in zip(lin, src):
                m.weight.copy_(w)
                m.bias.copy_(b)
            if obs_mean is not None:
                nrm = model.obs_normalizer
                if isinstance(nrm, nn.Identity):  # fold (x - mean) / std into the first layer
                    W = lin[0].weight / obs_std.to(lin[0].weight.device)
                    lin[0].bias.copy_(lin[0].bias - W @ obs_mean.to(W.device))
                    lin[0].weight.copy_(W)
                    done[name + "_obs_norm"] = "folded"
                else:
                    for k, v in (("_mean", obs_mean), ("_var", obs_std ** 2), ("_std", obs_std)):
                        if hasattr(nrm, k):
                            getattr(nrm, k).copy_(v.reshape(getattr(nrm, k).shape))
                    if hasattr(nrm, "count"):
                        nrm.count.fill_(1e6)
                    done[name + "_obs_norm"] = "normaliser"
            if name == "critic" and v_mean is not None:  # denormalise the value: v = v_n * std + mean
                lin[-1].weight.mul_(v_std.to(lin[-1].weight.device))
                lin[-1].bias.copy_(lin[-1].bias * v_std.to(lin[-1].bias.device) + v_mean.to(lin[-1].bias.device))
                done["value_norm"] = "folded"
            if name == "actor":
                dist = model.distribution
                if hasattr(dist, "std_param"):
                    dist.std_param.copy_(std.to(dist.std_param.device))
                elif hasattr(dist, "log_std_param"):
                    dist.log_std_param.copy_(torch.log(std).to(dist.log_std_param.device))
                done["std"] = [round(float(x), 3) for x in std]
    return done


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    t_start = time.time()
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.num_envs:
        env_cfg.scene.num_envs = args_cli.num_envs
    budget = args_cli.max_iterations or min(int(agent_cfg.max_iterations), args_cli.iteration_cap)
    agent_cfg.max_iterations = budget
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    env_cfg.seed = args_cli.seed
    agent_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    os.makedirs(args_cli.out, exist_ok=True)
    log_dir = os.path.join(args_cli.out, "rsl")
    env_cfg.log_dir = log_dir
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    u = env.unwrapped
    n_envs = int(u.num_envs)
    steps_per_iter = n_envs * int(agent_cfg.num_steps_per_env)
    logf = open(os.path.join(args_cli.out, "log.jsonl"), "a")
    done_iters, last, aborted, criterion, details = 0, None, False, "?", {}
    first = True
    if args_cli.resume_model:
        runner.load(args_cli.resume_model)
        print(json.dumps(dict(resumed_from=args_cli.resume_model, iteration=int(runner.current_learning_iteration))), flush=True)
    info = dict(resumed=args_cli.resume_model) if args_cli.resume_model else None
    if args_cli.init_ckpt:
        info = init_from_pretrained(runner, args_cli.init_ckpt)
    if args_cli.init_ckpt or args_cli.resume_model:  # a resumed start is evaluated first too (e.g. a teacher under a relaxed success test)
        succ, criterion, details = evaluate(env, runner, args_cli)
        last = succ
        line = dict(iterations=0, steps=0, success=round(float(succ.float().mean()), 4), criterion=criterion, init=info, minutes=round((time.time() - t_start) / 60, 1),
                    **{k: round(v, 4) for k, v in details.items()})
        print(json.dumps(line), flush=True)
        logf.write(json.dumps(line) + "\n")
        logf.flush()
        if float(succ.float().mean()) >= args_cli.stop_success:
            budget = 0  # the pretrained policy already qualifies
    while done_iters < budget:
        n_it = min(args_cli.chunk, budget - done_iters)
        runner.learn(num_learning_iterations=n_it, init_at_random_ep_len=first)
        first = False
        done_iters += n_it
        succ, criterion, details = evaluate(env, runner, args_cli)
        last = succ
        rate = float(succ.float().mean())
        line = dict(iterations=done_iters, steps=done_iters * steps_per_iter, success=round(rate, 4), criterion=criterion, minutes=round((time.time() - t_start) / 60, 1), **{k: round(v, 4) for k, v in details.items()})
        print(json.dumps(line), flush=True)
        logf.write(json.dumps(line) + "\n")
        logf.flush()
        if rate >= args_cli.stop_success:
            break
        if done_iters >= budget // 2 and rate < args_cli.abort_below and done_iters < budget:
            aborted = True
            break
    final_path = os.path.join(args_cli.out, "model_final.pt")
    runner.save(final_path)
    actor = getattr(runner.alg, "actor", None)
    if actor is None:
        actor = runner.alg.policy  # older rsl-rl: the whole actor-critic
    actor_sd = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
    obs_now = env.get_observations()
    obs_dim = int(obs_now["policy"].shape[-1]) if hasattr(obs_now, "keys") else int(obs_now.shape[-1])
    cfg = dict(vars(args_cli), env_id=args_cli.task, bm="isaaclab", episode_len=int(u.max_episode_length), num_envs=n_envs, num_steps_per_env=int(agent_cfg.num_steps_per_env), budget_iterations=budget)
    cfg = {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool, type(None)))}
    torch.save(dict(model=actor_sd, obs_dim=obs_dim, act_dim=int(env.num_actions), args=cfg, global_step=done_iters * steps_per_iter), os.path.join(args_cli.out, "ckpt_final.pt"))
    rate = float(last.float().mean())
    r = dict(env_id=args_cli.task, robot=None, control_mode=None, object=None, policy="rppo", condition="nominal", seed=args_cli.seed, n=int(last.numel()), success_once=rate, success_at_end=rate,
             success_once_first10=float(last[:10].float().mean()), success_at_end_first10=float(last[:10].float().mean()), steps=done_iters * steps_per_iter, iterations=done_iters, kind="pure_ppo_isaac",
             ckpt=os.path.join(args_cli.out, "ckpt_final.pt"), overrides={}, aborted=aborted, end_ok=True, criterion=criterion, details={k: round(v, 4) for k, v in details.items()},
             minutes=round((time.time() - t_start) / 60, 1))
    print("STATE_EVAL", json.dumps(r), flush=True)
    if args_cli.eval_out:
        os.makedirs(os.path.dirname(os.path.abspath(args_cli.eval_out)), exist_ok=True)
        with open(args_cli.eval_out, "a") as fh:
            fh.write(json.dumps(r) + "\n")
    print("ppo finished", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
    os._exit(0)  # Isaac Sim's shutdown can hang; everything is written
