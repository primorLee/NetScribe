"""ManiSkill3-side helpers shared by scripts/ms_features.py and scripts/ms_eval.py: the GPU-parallel camera environment of a task (kmn/vision.py: scene camera + wrist camera, 128 x 128),
resets (one YCB object per task for PickSingleYCB), and the joint-state vector of kmn/msdata.py. Needs mani_skill and a GPU that renders (the .156 server does)."""

import numpy as np
import torch

from kmn import msdata


def make_env(env_id, n_envs):
    """(env, camera names, the task's registry entry of kmn/teachers) for n_envs parallel environments. ManiSkill allows one GPU simulation per process."""
    from kmn.teachers import TASKS
    from kmn.vision import default_cams, make_vision_env

    cfg = TASKS[env_id]
    env = make_vision_env(env_id, n_envs, cfg["max_steps"], cfg["reward_mode"], img=128)
    return env, default_cams(env), cfg


def ycb_ids(env):
    """Every YCB model id of a PickSingleYCB environment (ManiSkill's list for this task, in its order)."""
    return [str(m) for m in env.unwrapped.all_model_ids]


def reset(env, seed, model_id=None):
    """reset(seed) with the scene rebuilt; model_id fixes the YCB object of every parallel environment (PickSingleYCB samples one per environment from `all_model_ids`)."""
    u = env.unwrapped
    if model_id is not None:
        u.all_model_ids = np.array([model_id])
    obs, _ = env.reset(seed=seed, options=dict(reconfigure=True))
    return obs


def state(u, cfg, rel_goal=False):
    """[N, 18] joint-state vector (kmn/msdata.py): end-effector pose in the robot's base frame, fingers, arm joints, and for tasks with a hidden goal marker the goal (base frame);
    rel_goal: [N, 21], with the goal relative to the end effector added."""
    robot = u.agent.robot
    rel = robot.pose.inv() * u.agent.tcp.pose
    goal_fn = cfg.get("task_input")
    goal = goal_fn(u) - robot.pose.p if goal_fn is not None else None
    return msdata.pad_state(msdata.state_vector(rel.p, rel.q, robot.get_qpos(), goal, rel_goal), msdata.P_MS_REL if rel_goal else msdata.P_MS)
