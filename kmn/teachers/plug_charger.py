"""PlugCharger-v1: grasp the charger by its base and plug both prongs into the receptacle.

Clearance is 0.5 mm per side and success needs the charger within 5 mm / 0.2 rad of the goal
pose. Same structure as the peg teacher: top-down grasp of the base (tilted 15 deg about the
closing axis like the official solution), bring the charger 5 cm in front of the receptacle
on the goal axis, refine with a high gain, then push in along the goal x axis. The grasp
transform is re-measured every step, so slip in the hand is corrected.
"""

import math

import torch

from kmn.teachers.common import full, gripper_width, mat, pose_action, rot_angle, topdown_grasp_R

BASE_HALF = (0.02, 0.015, 0.012)


def _ry(angle, like):
    c, s = math.cos(angle), math.sin(angle)
    R = torch.zeros(like.shape[0], 3, 3, device=like.device)
    R[:, 0, 0], R[:, 0, 2], R[:, 1, 1], R[:, 2, 0], R[:, 2, 2] = c, s, 1.0, -s, c
    return R


class PlugChargerTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.006, gain_near=3.0, tilt_deg=15.0, fwd_tol=0.0007,
                 shortest_arc=True, search_r=0.001):
        self.u = env.unwrapped
        self.fast, self.slow, self.gain_near = fast_step, slow_step, gain_near
        self.tilt = math.radians(tilt_deg)
        self.fwd_tol, self.shortest_arc, self.search_r = fwd_tol, shortest_arc, search_r

    def _act(self, *a, **k):
        return pose_action(*a, shortest_arc=self.shortest_arc, **k)

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        ch = u.charger.pose
        Rc = mat(ch.q)
        dev = tcp_p.device
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        width = gripper_width(u)
        one = full(width, 1.0)

        # ---- grasp the base from the top, closing across its 3 cm side ----
        base_p = ch.p - BASE_HALF[0] * Rc[:, :, 0]
        grasp_R = topdown_grasp_R([Rc[:, :, 1]], tcp_R) @ _ry(self.tilt, tcp_p)
        g_err = base_p - tcp_p
        g_rot = rot_angle(grasp_R @ tcp_R.transpose(-1, -2))
        at_grasp = (g_err.norm(dim=-1) < 0.006) & (g_rot < 0.06)
        over = (g_err[:, :2].norm(dim=-1) < 0.005) & (g_rot < 0.08)
        missed = (width < 0.004) & at_grasp
        reach_p = torch.where(over[:, None], base_p, base_p + 0.06 * up)
        reach_step = torch.where(over, full(width, 0.015), full(width, self.fast))[:, None]
        a_reach = self._act(reach_p, grasp_R, tcp_p, tcp_R, reach_step)
        grip_reach = torch.where(at_grasp & ~missed, -one, one)

        # ---- carry: drive the charger pose in the goal frame ----
        goal = u.goal_pose
        Rg = mat(goal.q)
        rel = ch.inv() * tcp
        Rrel = mat(rel.q)
        e_p = (Rg.transpose(-1, -2) @ (ch.p - goal.p)[:, :, None])[:, :, 0]
        yz = e_p[:, 1:].norm(dim=-1)
        ang = rot_angle(Rg.transpose(-1, -2) @ Rc)
        # Stateless hysteresis: past the pre-insert pose by 5 mm the push continues with a looser
        # tolerance; once the prongs are in the slots (charger within 12 mm of the goal) it keeps
        # pushing and holds there, instead of backing off and pulling the plug out again.
        committed = e_p[:, 0] > -0.045
        inserted = (e_p[:, 0] > -0.012) & (yz < 0.003)
        # Spiral search at the receptacle face (prong tips touch it at x ~ -16 mm): the lateral
        # error left by the controller (~1 mm) exceeds the 0.5 mm clearance, so instead of
        # backing off, keep pushing gently while circling the target laterally (phase from the
        # episode step counter, so the teacher still depends only on the current env state).
        at_face = committed & (e_p[:, 0] > -0.02) & ~inserted & (yz < 0.004) & (ang < 0.08)
        forward = ((yz < self.fwd_tol) & (ang < 0.012)) | (committed & (yz < 0.002) & (ang < 0.04)) | inserted | at_face
        x_t = torch.where(forward, torch.clamp(e_p[:, 0] + 0.01, max=0.002), full(width, -0.05))
        x_t = torch.where(at_face, e_p[:, 0] + 0.003, x_t)
        theta = 0.9 * u.elapsed_steps.float()
        spiral = torch.stack([torch.zeros_like(theta), torch.cos(theta), torch.sin(theta)], dim=-1) * self.search_r
        lateral = torch.where(at_face[:, None], (Rg @ spiral[:, :, None])[:, :, 0], torch.zeros_like(spiral))
        ch_t = goal.p + x_t[:, None] * Rg[:, :, 0] + lateral
        tcp_t_R = Rg @ Rrel
        tcp_t_p = ch_t + (Rg @ rel.p[:, :, None])[:, :, 0]
        near = (e_p[:, 0] > -0.08) & (yz < 0.02)
        step = torch.where(near | forward, full(width, self.slow), full(width, self.fast))[:, None]
        gain = torch.where(near | forward, full(width, self.gain_near), one)[:, None]
        a_move = self._act(tcp_t_p, tcp_t_R, tcp_p, tcp_R, step, gain=gain)

        v = tcp_p - base_p
        held = u.agent.is_grasping(u.charger, max_angle=85) | (
            (width > 0.02) & (width < 0.034) & (v.norm(dim=-1) < 0.02))
        self.dbg = dict(ex=e_p[:, 0], ey=e_p[:, 1], ez=e_p[:, 2], ang=ang, width=width, held=held,
                        forward=forward, committed=committed, g_err=g_err.norm(dim=-1))
        arm = torch.where(held[:, None], a_move, a_reach)
        grip = torch.where(held, -one, grip_reach)
        # Success is the charger within 5 mm / 0.2 rad of the goal pose; once there, stand still. The push that seated
        # it would otherwise keep driving it out of that window (success once, but not at the end of the episode).
        d, a = u._compute_distance()
        arm = torch.where(((d <= 5e-3) & (a <= 0.2))[:, None], torch.zeros_like(arm), arm)
        return torch.cat([arm, grip[:, None]], dim=-1)


def plug_charger_reward(u, info):
    """Dense reward in [0, 1] for PPO (the env only has a sparse reward): reach the base, hold
    it, bring the charger to the goal pose; 1 on success."""
    ch = u.charger.pose
    base_p = ch.p - BASE_HALF[0] * mat(ch.q)[:, :, 0]
    held = u.agent.is_grasping(u.charger, max_angle=85).float()
    reach = 1 - torch.tanh(10 * (u.agent.tcp.pose.p - base_p).norm(dim=-1))
    d, a = u._compute_distance()
    place = 1 - torch.tanh(20 * d + 2 * a)
    r = 0.2 * reach * (1 - held) + held * (0.3 + 0.6 * place)
    return torch.where(info["success"].bool(), torch.ones_like(r), r)
