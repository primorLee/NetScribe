"""Re-entrant scripted teacher for PegInsertionSide-v1 (pd_ee_delta_pose, batched torch).

The action is a function of the current privileged state only (no phase memory), so the
teacher can label any state a student reaches: that is what DAgger needs. It follows the
waypoints of ManiSkill's motion-planning solution (top-down grasp on the tail side, move
the peg in front of the hole, refine, push in) with proportional end-effector control.

pd_ee_delta_pose semantics (mani_skill/agents/controllers/pd_ee_pose.py): action[:3] is a
root-frame translation scaled to +-0.1 m, action[3:6] XYZ Euler angles scaled by -0.1 rad
(note the sign) and left-multiplied onto the current TCP rotation, action[6] the gripper
(-1 close, +1 open).
The Panda root frame is axis-aligned with the world in this task.
"""

import torch

from mani_skill.utils.geometry.rotation_conversions import (
    matrix_to_euler_angles,
    quaternion_to_matrix,
)

POS_SCALE = 0.1
ROT_SCALE = 0.1


def _rot_angle(R):
    cos = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0)
    return torch.arccos(cos)


def _clip_norm(v, max_norm):
    n = v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return v * torch.clamp(max_norm / n, max=1.0)


class PegInsertionTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.012, gain_near=3.0):
        self.u = env.unwrapped
        self.fast_step = fast_step
        self.slow_step = slow_step
        # Near the hole the arm sags under the peg's weight, so a unit-gain correction
        # leaves a ~2-3 mm steady-state error; a higher gain there removes most of it
        # (the stateless counterpart of the official solution's repeated refinement).
        self.gain_near = gain_near

    def _pose_action(self, tgt_p, tgt_R, tcp_p, tcp_R, max_step, gain=None):
        g = torch.ones_like(max_step) if gain is None else gain
        dp = _clip_norm(g * (tgt_p - tcp_p), max_step)
        dR = tgt_R @ tcp_R.transpose(-1, -2)
        euler = g * matrix_to_euler_angles(dR, "XYZ")
        # The controller scales the rotation part by rot_lower (= -0.1), so a positive
        # command rotates negatively (measured in scripts/debug_teacher.py): negate it.
        return torch.cat([dp / POS_SCALE, (-euler / ROT_SCALE).clamp(-1.0, 1.0)], dim=-1).clamp(-1.0, 1.0)

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp, peg = u.agent.tcp.pose, u.peg.pose
        tcp_p, tcp_R = tcp.p, quaternion_to_matrix(tcp.q)
        peg_R = quaternion_to_matrix(peg.q)
        half_len = u.peg_half_sizes[:, 0]
        n = tcp_p.shape[0]
        dev = tcp_p.device

        # ---- grasp target: top-down, closing across the peg, on the tail side ----
        px = peg_R[:, :, 0].clone()
        px[:, 2] = 0.0
        px = px / px.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        py = torch.stack([-px[:, 1], px[:, 0], torch.zeros_like(px[:, 0])], dim=-1)
        approach = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(n, 3)
        sign = torch.sign((tcp_R[:, :, 1] * py).sum(-1, keepdim=True))
        closing = py * torch.where(sign == 0, torch.ones_like(sign), sign)
        ortho = torch.cross(closing, approach, dim=-1)
        grasp_R = torch.stack([ortho, closing, approach], dim=-1)
        back = torch.clamp(half_len / 2 + 0.01, min=0.05)
        grasp_p = peg.p - back[:, None] * px
        above_p = grasp_p + torch.tensor([0.0, 0.0, 0.06], device=dev)

        g_err = grasp_p - tcp_p
        g_rot = _rot_angle(grasp_R @ tcp_R.transpose(-1, -2))
        width = u.agent.robot.get_qpos()[:, -2:].sum(-1)
        at_grasp = (g_err.norm(dim=-1) < 0.01) & (g_rot < 0.06)
        over_peg = (g_err[:, :2].norm(dim=-1) < 0.008) & (g_rot < 0.08)
        missed = (width < 0.004) & at_grasp  # closed on nothing: open and retry
        reach_p = torch.where(over_peg[:, None], grasp_p, above_p)
        reach_step = torch.where(over_peg, torch.full_like(half_len, 0.02), torch.full_like(half_len, self.fast_step))
        a_reach = self._pose_action(reach_p, grasp_R, tcp_p, tcp_R, reach_step[:, None])
        grip_reach = torch.where(at_grasp & ~missed, -1.0, 1.0)

        # ---- transport and insert: drive the peg pose in the goal (hole) frame ----
        goal = u.goal_pose
        goal_R = quaternion_to_matrix(goal.q)
        rel = peg.inv() * tcp  # grasp transform measured now, so slip is corrected
        rel_R = quaternion_to_matrix(rel.q)
        e_p = (goal_R.transpose(-1, -2) @ (peg.p - goal.p)[:, :, None])[:, :, 0]
        e_R = goal_R.transpose(-1, -2) @ peg_R
        yz = e_p[:, 1:].norm(dim=-1)
        ang = _rot_angle(e_R)
        # Stateless hysteresis: once the peg has advanced 5 mm past the pre-insert pose it
        # is committed and keeps going with a looser tolerance (clearance is 3 mm per side),
        # otherwise it chatters between "go" and "back off" right at the threshold.
        committed = e_p[:, 0] > -half_len - 0.010
        forward = ((yz < 0.0025) & (ang < 0.02)) | (committed & (yz < 0.0045) & (ang < 0.04))
        x_t = torch.where(forward, torch.clamp(e_p[:, 0] + 0.02, max=0.005), -half_len - 0.015)
        peg_t = goal.p + x_t[:, None] * goal_R[:, :, 0]
        tcp_t_R = goal_R @ rel_R
        tcp_t_p = peg_t + (goal_R @ rel.p[:, :, None])[:, :, 0]
        near = (e_p[:, 0] > -half_len - 0.05) & (yz < 0.02)
        step = torch.where(near | forward, torch.full_like(half_len, self.slow_step), torch.full_like(half_len, self.fast_step))
        gain = torch.where(near | forward, torch.full_like(half_len, self.gain_near), torch.ones_like(half_len))
        a_move = self._pose_action(tcp_t_p, tcp_t_R, tcp_p, tcp_R, step[:, None], gain[:, None])

        # Holding test with hysteresis: contact-based grasp, or fingers partly closed with
        # the TCP on the peg axis (contact forces flicker during transport).
        axis = peg_R[:, :, 0]
        v = tcp_p - peg.p
        off_axis = (v - (v * axis).sum(-1, keepdim=True) * axis).norm(dim=-1)
        peg_w = 2 * u.peg_half_sizes[:, 1]
        closed_on_peg = (width > peg_w - 0.01) & (width < peg_w + 0.004)
        grasped = u.agent.is_grasping(u.peg, max_angle=85) | (closed_on_peg & (off_axis < 0.015))
        arm = torch.where(grasped[:, None], a_move, a_reach)
        grip = torch.where(grasped, torch.full_like(half_len, -1.0), grip_reach)
        return torch.cat([arm, grip[:, None]], dim=-1)
