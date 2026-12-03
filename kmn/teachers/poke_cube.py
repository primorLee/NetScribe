"""PokeCube-v1: grasp the peg lying on the table and push the cube with the peg's tip into the
goal disk 10 cm further along +x (5 cm radius); success also needs the robot to be static.

The peg (24 x 5 x 5 cm) is grasped at its middle across its width and turned to point along
x; its +x end (the tip) goes to a staging point 3 cm behind the cube's back face on the cube's
y, then pushes along +x and stops once the cube is inside the disk. The push ends up to 30 cm
in front of the base near the table, beyond a top-down hand's reach for the far placements
(the arm stalled there), so the hand leans tilt_deg toward the tip, which moves the wrist back.
"""

import math

import torch

from kmn.teachers.common import (full, gripper_width, horizontal, mat, pose_action, rot_angle, tilt_about_closing,
                                 topdown_grasp_R)

HALF_LEN = 0.12
CUBE_HALF = 0.02


class PokeCubeTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.015, push_step=0.012, push_z=0.03, gap=0.03, tilt_deg=30.0):
        self.u = env.unwrapped
        self.fast, self.slow, self.push = fast_step, slow_step, push_step
        self.push_z, self.gap, self.tilt = push_z, gap, math.radians(tilt_deg)

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        P = u.peg.pose
        RP = mat(P.q)
        ax = RP[:, :, 0]
        sgn = torch.where(ax[:, :1] >= 0, 1.0, -1.0)  # whichever end points toward +x is the tip
        tip = P.p + HALF_LEN * sgn * ax
        C, G = u.cube.pose.p, u.goal_region.pose.p
        dev = tcp_p.device
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        width = gripper_width(u)
        one = full(width, 1.0)

        # ---- reach and grasp the peg at its middle, closing across its width, hand leaning to the tip ----
        tip_dir = horizontal(sgn * ax)
        grasp_R = tilt_about_closing(topdown_grasp_R([RP[:, :, 1]], tcp_R), tip_dir, full(width, self.tilt))
        appr = grasp_R[:, :, 2]
        g_err = P.p - tcp_p
        g_rot = rot_angle(grasp_R @ tcp_R.transpose(-1, -2))
        at_grasp = (g_err.norm(dim=-1) < 0.008) & (g_rot < 0.08)
        off_line = g_err - (g_err * appr).sum(-1, keepdim=True) * appr  # error across the approach line
        over = (off_line.norm(dim=-1) < 0.006) & (g_rot < 0.1)
        missed = (width < 0.004) & at_grasp
        reach_p = torch.where(over[:, None], P.p, P.p - 0.06 * appr)
        reach_step = torch.where(over, full(width, self.slow), full(width, self.fast))[:, None]
        a_reach = pose_action(reach_p, grasp_R, tcp_p, tcp_R, reach_step)
        grip_reach = torch.where(at_grasp & ~missed, -one, one)

        # ---- held: tip to the staging point behind the cube, then push along +x ----
        wy = torch.zeros_like(tcp_p)
        wy[:, 1] = 1.0
        wx = torch.zeros_like(tcp_p)
        wx[:, 0] = 1.0
        # closing along world y keeps the peg along x; same lean as at the grasp
        carry_R = tilt_about_closing(topdown_grasp_R([wy], tcp_R), wx, full(width, self.tilt))
        dy = C[:, 1] - tip[:, 1]
        back = C[:, 0] - CUBE_HALF - self.gap
        behind = tip[:, 0] < C[:, 0] - 0.035
        ready = behind & (dy.abs() < 0.004) & ((tip[:, 0] - back).abs() < 0.006)
        pushing = (dy.abs() < 0.01) & (tip[:, 0] > C[:, 0] - 0.045) & (tip[:, 0] < C[:, 0])
        z = full(back, self.push_z)
        stage_t = torch.stack([back, C[:, 1], z], dim=-1)
        clear_t = torch.stack([back, tip[:, 1], z], dim=-1)  # beside the cube: back off in x first
        push_t = torch.stack([G[:, 0] - CUBE_HALF - 0.005, C[:, 1], z], dim=-1)
        go = ready | pushing
        tip_t = torch.where(go[:, None], push_t, torch.where(behind[:, None], stage_t, clear_t))
        step = torch.where(go, full(width, self.push), full(width, self.fast))[:, None]
        a_move = pose_action(tcp_p + (tip_t - tip), carry_R, tcp_p, tcp_R, step)

        # ---- cube well inside the disk (success radius 5 cm), or already level with its centre: hold still ----
        off = (C - G)[:, :2]
        done = (off.norm(dim=-1) < 0.03) | ((off[:, 0] > -0.008) & (off.norm(dim=-1) < 0.045))

        held = u.agent.is_grasping(u.peg, max_angle=85) | (
            (width > 0.04) & (width < 0.056) & ((tcp_p - P.p).norm(dim=-1) < 0.02))
        arm = torch.where(done[:, None], torch.zeros_like(a_move), torch.where(held[:, None], a_move, a_reach))
        grip = torch.where(held, -one, grip_reach)
        self.dbg = dict(held=held, go=go, done=done, dy=dy, tip_x=tip[:, 0] - C[:, 0], width=width,
                        goal_dx=off[:, 0], goal_dy=off[:, 1], static=u.agent.is_static(0.2))
        return torch.cat([arm, grip[:, None]], dim=-1)
