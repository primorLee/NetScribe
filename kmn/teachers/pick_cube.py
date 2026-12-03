"""PickCube-v1: grasp the 4 cm cube lying on the table and bring it to the goal point, anywhere up
to 30 cm above the table. Success needs the cube centre within 2.5 cm of the goal and the arm
static (every arm joint slower than 0.2 rad/s); the cube may stay in the hand.

The cube is grasped from the top across the pair of side faces closest to the current wrist yaw
(after a drop the cube may lie on any face), carried at least clear_h above the table until it
is over the goal, then lowered or raised onto the goal. Within hold_r of the goal the arm command
is zero (pd_ee_delta_pose then targets the current pose), so the joints settle while the cube
stays well inside the 2.5 cm ball.
"""

import torch

from kmn.teachers.common import full, gripper_width, mat, pose_action, rot_angle, topdown_grasp_R


class PickCubeTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.015, clear_h=0.045, hold_r=0.01):
        self.u = env.unwrapped
        self.fast, self.slow, self.clear_h, self.hold_r = fast_step, slow_step, clear_h, hold_r

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        C = u.cube.pose
        RC = mat(C.q)
        G = u.goal_site.pose.p
        dev = tcp_p.device
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        width = gripper_width(u)
        one = full(width, 1.0)

        # ---- reach and grasp the cube from the top, closing across one pair of side faces ----
        # (a knocked-over cube has its x or y axis vertical: use the two axes that are not)
        vert = RC[:, 2, :].abs().argmax(-1)
        side1 = torch.where((vert == 0)[:, None], RC[:, :, 1], RC[:, :, 0])
        side2 = torch.where((vert == 2)[:, None], RC[:, :, 1], RC[:, :, 2])
        grasp_R = topdown_grasp_R([side1, side2], tcp_R)
        g_err = C.p - tcp_p
        g_rot = rot_angle(grasp_R @ tcp_R.transpose(-1, -2))
        at_grasp = (g_err.norm(dim=-1) < 0.008) & (g_rot < 0.08)
        over = (g_err[:, :2].norm(dim=-1) < 0.006) & (g_rot < 0.1)
        missed = (width < 0.004) & at_grasp
        reach_p = torch.where(over[:, None], C.p, C.p + 0.06 * up)
        reach_step = torch.where(over, full(width, self.slow), full(width, self.fast))[:, None]
        a_reach = pose_action(reach_p, grasp_R, tcp_p, tcp_R, reach_step)
        grip_reach = torch.where(at_grasp & ~missed, -one, one)

        # ---- held: carry it clear of the table to above the goal, then onto the goal ----
        dxy = (G - C.p)[:, :2].norm(dim=-1)
        dist = (G - C.p).norm(dim=-1)
        C_t = G.clone()
        C_t[:, 2] = torch.where(dxy > 0.03, G[:, 2].clamp_min(self.clear_h), G[:, 2])
        step = torch.where(dist < 0.04, full(width, self.slow), full(width, self.fast))[:, None]
        a_move = pose_action(tcp_p + (C_t - C.p), tcp_R, tcp_p, tcp_R, step)

        # ---- at the goal: hold still ----
        held = u.agent.is_grasping(u.cube, max_angle=85) | (
            (width > 0.03) & (width < 0.045) & ((tcp_p - C.p).norm(dim=-1) < 0.015))
        done = held & (dist < self.hold_r)
        arm = torch.where(done[:, None], torch.zeros_like(a_move), torch.where(held[:, None], a_move, a_reach))
        grip = torch.where(held, -one, grip_reach)
        self.dbg = dict(held=held, done=done, dist=dist, z=C.p[:, 2], width=width, g_rot=g_rot,
                        static=u.agent.is_static(0.2))
        return torch.cat([arm, grip[:, None]], dim=-1)
