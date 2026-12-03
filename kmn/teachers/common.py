"""Shared pieces of the scripted, re-entrant teachers (pd_ee_delta_pose, batched torch).

Every teacher computes its action from the current privileged state only, so it can label
any state a student reaches (DAgger) and recovers from perturbations by itself.

pd_ee_delta_pose (mani_skill/agents/controllers/pd_ee_pose.py): action[:3] is a root-frame
translation scaled to +-0.1 m; action[3:6] are XYZ Euler angles scaled by rot_lower = -0.1
rad (a positive command rotates negatively, see scripts/debug_teacher.py) and left-multiplied
onto the current TCP rotation; action[6] is the gripper (-1 close, +1 open). The Panda root
frame is axis-aligned with the world in all tabletop tasks.
"""

import torch

from mani_skill.utils.geometry.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    matrix_to_euler_angles,
    quaternion_to_matrix,
)

POS_SCALE = 0.1
ROT_SCALE = 0.1


def rot_angle(R):
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0)
    return torch.arccos(cos)


def clip_norm(v, max_norm):
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return v * torch.clamp(max_norm / n, max=1.0)


def mat(q):
    return quaternion_to_matrix(q)


def pose_action(tgt_p, tgt_R, tcp_p, tcp_R, max_step, gain=None, shortest_arc=False):
    """Arm part of the action (6 dims) that moves the TCP toward (tgt_p, tgt_R).

    max_step and gain are [N, 1] tensors (or broadcastable). shortest_arc=True rotates along the
    shortest arc, at most ROT_SCALE per step, and converts only that small step to XYZ Euler
    angles; the default clamps the Euler components of the whole rotation, which bends the
    direction of large rotations (kept as default so the StackCube teacher stays unchanged)."""
    g = torch.ones_like(tgt_p[:, :1]) if gain is None else gain
    dp = clip_norm(g * (tgt_p - tcp_p), max_step)
    dR = tgt_R @ tcp_R.transpose(-1, -2)
    if shortest_arc:
        aa = clip_norm(g * matrix_to_axis_angle(dR), ROT_SCALE)
        euler = matrix_to_euler_angles(axis_angle_to_matrix(aa), "XYZ")
    else:
        euler = g * matrix_to_euler_angles(dR, "XYZ")
    return torch.cat([dp / POS_SCALE, (-euler / ROT_SCALE).clamp(-1.0, 1.0)], dim=-1).clamp(-1.0, 1.0)


def horizontal(v):
    v = v.clone()
    v[:, 2] = 0.0
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def topdown_grasp_R(closing_candidates, tcp_R, prefer=None):
    """Top-down grasp rotation (approach -z) whose closing axis is the candidate, among the given
    horizontal unit vectors and their negatives, closest to the current TCP closing axis, so the
    wrist turns as little as possible. closing_candidates: list of [N, 3].

    prefer: optional [N, 3] direction; then the closing axis is chosen so that the hand's x axis
    (closing x approach) points along it instead (fixes which way the wrist will later bend)."""
    if prefer is not None:
        c = horizontal(closing_candidates[0])
        approach = torch.zeros_like(c)
        approach[:, 2] = -1.0
        flip = ((torch.cross(c, approach, dim=-1) * prefer).sum(-1) < 0)[:, None]
        c = torch.where(flip, -c, c)
        return torch.stack([torch.cross(c, approach, dim=-1), c, approach], dim=-1)
    ty = tcp_R[:, :, 1]
    best, best_dot = None, None
    for c in closing_candidates:
        for s in (1.0, -1.0):
            cand = horizontal(c) * s
            d = (cand * ty).sum(-1)
            if best is None:
                best, best_dot = cand, d
            else:
                m = (d > best_dot)[:, None]
                best = torch.where(m, cand, best)
                best_dot = torch.maximum(d, best_dot)
    approach = torch.zeros_like(best)
    approach[:, 2] = -1.0
    ortho = torch.cross(best, approach, dim=-1)
    return torch.stack([ortho, best, approach], dim=-1)


def gripper_width(u):
    return u.agent.robot.get_qpos()[:, -2:].sum(-1)


def full(like, value):
    return torch.full_like(like, value)


def tilt_about_closing(R, toward, angle):
    """Turn a grasp frame R about its closing axis (y) by `angle` so that the approach axis (z)
    leans toward the horizontal direction `toward`: the wrist moves back from the TCP, which
    extends the arm's reach near the table."""
    c, a = R[:, :, 1], R[:, :, 2]
    s = torch.where((torch.cross(c, a, dim=-1) * toward).sum(-1) >= 0, 1.0, -1.0)
    return axis_angle_to_matrix(c * (s * angle)[:, None]) @ R
