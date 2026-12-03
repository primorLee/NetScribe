"""ManiSkill3 tasks as expert-network data (environment family 3 next to Meta-World and LIBERO). The frames are made like LIBERO's (kmn/libero.py): the
raw DINOv2 features of two cameras (the scene camera and a wrist camera, 128 x 128), a 15-d joint-state vector in LIBERO's layout [end-effector position 3, end-effector orientation
as axis-angle 3, gripper fingers 2, arm joints 7] (position and orientation in the robot's base frame), and the 4-step chunk of 7-d end-effector delta-pose actions ("pd_ee_delta_pose",
[-1, 1]). A task whose goal marker the cameras cannot see (PickCube, PickSingleYCB) gets the goal position (base frame) as three more numbers, the "instruction input" of
kmn/teachers/__init__.py; its joint-state vector is 18-d, the others' 15-d (kmn.unify.pad_p pads them).
The actions come from the scripted teachers (kmn/teachers), which read the simulator's state; an episode's executed actions can carry exploration noise while the labels stay the clean
teacher actions (DART, Laskey et al. 2017, arXiv 1703.09327), the same device the camera students of this project use. Pure torch / numpy: the simulator-side calls are in
scripts/ms_features.py and scripts/ms_eval.py.
"""

import re

import numpy as np
import torch

from kmn.libero import chunk_labels  # noqa: F401  (the same convention: this and the next 3 actions, the last one repeated past the end)

ACT = 7
CHUNK = 4
P_DIM = 15
GOAL_DIM = 3
P_MS = P_DIM + GOAL_DIM  # the same for every ManiSkill task, so a feature directory has one joint-state size
P_MS_REL = P_MS + GOAL_DIM  # with the goal relative to the end effector as three more numbers (state_vector(rel_goal=True)); a diagnostic option
PANDA_TASKS = ("PushCube-v1", "PullCube-v1", "PickCube-v1", "PokeCube-v1", "StackCube-v1", "PlaceSphere-v1", "LiftPegUpright-v1", "PullCubeTool-v1", "PegInsertionSide-v1",
               "PlugCharger-v1", "RollBall-v1", "StackPyramid-v1", "AssemblingKits-v1", "PickSingleYCB-v1")
YCB_ENV = "PickSingleYCB-v1"
FIXED_TEXT = {"PlugCharger-v1": "Pick up the charger and plug it into the receptacle."}  # ManiSkill's docstring of this task is copied from AssemblingKits (shapes into a kit), so the wording here is our own
NOISE_LEVELS = (0.0, 0.02, 0.05, 0.1)  # per environment, cycled: a quarter of the episodes are clean, the others have this much Gaussian noise on the arm dimensions (units of the [-1, 1] action;
# the first pass with (0, 0, 0.1, 0.2) left almost no successful noisy episodes on the precision tasks)


def quat_to_axis_angle(q):
    """Quaternions [N, 4] in SAPIEN's order (w, x, y, z) -> rotation vectors [N, 3] (axis * angle, the shortest rotation, angle in [0, pi])."""
    q = q / q.norm(dim=-1, keepdim=True)
    q = torch.where(q[:, :1] < 0, -q, q)
    v, w = q[:, 1:], q[:, 0].clamp(-1.0, 1.0)
    s = v.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(s[:, 0], w)
    scale = torch.where(s > 1e-8, angle[:, None] / s.clamp(min=1e-8), 2.0 * torch.ones_like(s))  # angle / sin(angle / 2) -> 2 as the angle -> 0
    return v * scale


def state_vector(tcp_p, tcp_q, qpos, goal=None, rel_goal=False):
    """The joint-state vector [N, 15] (or [N, 18] with a goal, [N, 21] with rel_goal): tcp_p [N, 3] and tcp_q [N, 4] are the end effector's pose in the robot's base frame, qpos [N, 9] the
    Panda's joints (7 arm joints, 2 fingers), goal [N, 3] the goal position in the base frame, rel_goal: the goal minus the end effector's position as three more numbers."""
    parts = [tcp_p, quat_to_axis_angle(tcp_q), qpos[:, 7:9], qpos[:, :7]]
    if goal is not None:
        parts.append(goal)
        if rel_goal:
            parts.append(goal - tcp_p)
    return torch.cat(parts, dim=-1).float()


def pad_state(s, size=P_MS):
    """[N, 15 / 18 / 21] -> [N, size]: every ManiSkill task has the same joint-state size (zeros where the task has no goal input)."""
    return s if s.shape[1] == size else torch.nn.functional.pad(s, (0, size - s.shape[1]))


def noise_sigma(n, levels=NOISE_LEVELS):
    """Per-environment noise level [n] (the levels cycled)."""
    return torch.tensor([levels[i % len(levels)] for i in range(n)], dtype=torch.float32)


def noisy_action(a, sigma, gripper_dims=(6,), generator=None):
    """The executed action: the clean teacher action [N, A] plus N(0, sigma_i^2) on the arm dimensions, clipped to [-1, 1]; the gripper dimensions stay clean."""
    n = torch.randn(a.shape, device=a.device, generator=generator) * sigma.to(a.device)[:, None]
    n[:, list(gripper_dims)] = 0.0
    return (a + n).clamp(-1.0, 1.0)


def task_id(env_id, model_id=None):
    """File / task name: 'ms__PushCube-v1', or 'ms__PickSingleYCB-v1__013_apple' for one YCB object."""
    return f"ms__{env_id}" + (f"__{model_id}" if model_id else "")


def split_id(name):
    """task_id -> (env_id, model_id or None)."""
    parts = name.split("__")
    assert parts[0] == "ms" and len(parts) in (2, 3), name
    return parts[1], parts[2] if len(parts) == 3 else None


def ycb_words(model_id):
    """'013_apple' -> 'apple'; '002_master_chef_can' -> 'master chef can'; the lettered variants of the YCB set keep their letter: '065-a_cups' -> 'cups (variant a)'."""
    m = re.match(r"^\d+(?:-([a-z]))?_(.*)$", model_id)
    if not m:
        return model_id.replace("_", " ")
    return m.group(2).replace("_", " ") + (f" (variant {m.group(1)})" if m.group(1) else "")


def first_sentence(text):
    """The first sentence of a description, markdown emphasis removed: 'A simple task ... position. This is also the *baseline* task ...' -> 'A simple task ... position.'"""
    text = re.sub(r"\s+", " ", text.replace("*", "")).strip()
    m = re.search(r"(?<=[a-z0-9\)])\.\s+(?=[A-Z])", text)
    return (text[:m.start()] if m else text.rstrip(".")) + "."


def instruction(doc, env_id, model_id=None):
    """The task's language instruction: the sentence under '**Task Description:**' in the environment class's docstring (ManiSkill's own words), with the markdown links reduced to their
    text; for one YCB object: 'Pick up the <object> and move it to a random goal position' (the environment's description with its random object named)."""
    if model_id:
        return f"Pick up the {ycb_words(model_id)} and move it to a random goal position."
    if env_id in FIXED_TEXT:
        return FIXED_TEXT[env_id]
    m = re.search(r"\*\*Task Description:?\*\*:?\s*(.+?)\s*(?:\*\*|$)", doc or "", re.S)
    text = re.sub(r"\s+", " ", m.group(1)).strip() if m else env_id
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"^[-*]\s+", "", text)
    return text.rstrip(".") + "."
