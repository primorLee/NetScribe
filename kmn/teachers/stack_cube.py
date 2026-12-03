"""StackCube-v1: put the red cube A on the green cube B and let go (A must end static, not held)."""

import torch

from kmn.teachers.common import full, gripper_width, mat, pose_action, rot_angle, topdown_grasp_R


class StackCubeTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.015):
        self.u = env.unwrapped
        self.fast, self.slow = fast_step, slow_step

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        A, B = u.cubeA.pose, u.cubeB.pose
        RA = mat(A.q)
        dev = tcp_p.device
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        width = gripper_width(u)
        one = full(width, 1.0)

        # ---- reach and grasp A from the top, closing across one pair of faces ----
        grasp_R = topdown_grasp_R([RA[:, :, 0], RA[:, :, 1]], tcp_R)
        g_err = A.p - tcp_p
        g_rot = rot_angle(grasp_R @ tcp_R.transpose(-1, -2))
        at_grasp = (g_err.norm(dim=-1) < 0.008) & (g_rot < 0.08)
        over = (g_err[:, :2].norm(dim=-1) < 0.006) & (g_rot < 0.1)
        missed = (width < 0.004) & at_grasp
        reach_p = torch.where(over[:, None], A.p, A.p + 0.06 * up)
        reach_step = torch.where(over, full(width, self.slow), full(width, self.fast))[:, None]
        a_reach = pose_action(reach_p, grasp_R, tcp_p, tcp_R, reach_step)
        grip_reach = torch.where(at_grasp & ~missed, -one, one)

        # ---- carry A above B, lower it onto B ----
        goal = B.p + 0.04 * up
        dxy = (goal - A.p)[:, :2].norm(dim=-1)
        aligned = dxy < 0.004
        low = A.p[:, 2] < goal[:, 2] + 0.03
        lift_t = A.p.clone()
        lift_t[:, 2] = goal[:, 2] + 0.05
        above_t = goal + 0.05 * up
        place_t = goal + 0.003 * up
        A_t = torch.where(aligned[:, None], place_t, torch.where(low[:, None], lift_t, above_t))
        step = torch.where(aligned, full(width, self.slow), full(width, self.fast))[:, None]
        a_move = pose_action(tcp_p + (A_t - A.p), tcp_R, tcp_p, tcp_R, step)

        # ---- once A sits on B: open, then back off upward ----
        off = A.p - B.p
        on_B = (off[:, :2].norm(dim=-1) < 0.01) & ((off[:, 2] - 0.04).abs() < 0.004)
        opened = width > 0.07
        retreat_t = tcp_p + 0.05 * up
        a_release = torch.where(opened[:, None], pose_action(retreat_t, tcp_R, tcp_p, tcp_R, full(width, self.fast)[:, None]),
                                torch.zeros_like(a_move))

        held = u.agent.is_grasping(u.cubeA, max_angle=85) | (
            (width > 0.03) & (width < 0.045) & ((tcp_p - A.p).norm(dim=-1) < 0.015))
        arm = torch.where(on_B[:, None], a_release, torch.where(held[:, None], a_move, a_reach))
        grip = torch.where(on_B, one, torch.where(held, -one, grip_reach))
        return torch.cat([arm, grip[:, None]], dim=-1)
