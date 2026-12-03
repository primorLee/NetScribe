"""PlaceSphere-v1: pick the 2 cm sphere and drop it into the small bin, then let go. Success
needs the sphere within 5 mm (xy) of the bin centre on its floor, static and not held.

The bin's pocket is 4 cm wide, the sphere's diameter: resting on the floor the sphere can be
off-centre by at most ~2.7 mm (the 1 cm walls touch it), so releasing it a few mm above the
floor inside the pocket is enough.
"""

import torch

from kmn.teachers.common import full, gripper_width, mat, pose_action, rot_angle, topdown_grasp_R

REST = 0.0225  # sphere centre above the bin origin when resting on the floor (floor half 0.0025 + radius)


class PlaceSphereTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.015, release_h=0.004):
        self.u = env.unwrapped
        self.fast, self.slow, self.release_h = fast_step, slow_step, release_h

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        S = u.obj.pose.p
        dev = tcp_p.device
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        width = gripper_width(u)
        one = full(width, 1.0)
        # the sphere is symmetric: stay top-down and keep the current wrist yaw
        down_R = topdown_grasp_R([tcp_R[:, :, 1]], tcp_R)

        # ---- reach and grasp the sphere from the top ----
        g_err = S - tcp_p
        g_rot = rot_angle(down_R @ tcp_R.transpose(-1, -2))
        at_grasp = (g_err.norm(dim=-1) < 0.006) & (g_rot < 0.08)
        over = (g_err[:, :2].norm(dim=-1) < 0.005) & (g_rot < 0.1)
        missed = (width < 0.004) & at_grasp
        reach_p = torch.where(over[:, None], S, S + 0.06 * up)
        reach_step = torch.where(over, full(width, self.slow), full(width, self.fast))[:, None]
        a_reach = pose_action(reach_p, down_R, tcp_p, tcp_R, reach_step)
        grip_reach = torch.where(at_grasp & ~missed, -one, one)

        # ---- carry it above the pocket, lower it to just above the floor ----
        goal = u.bin.pose.p + REST * up
        dxy = (goal - S)[:, :2].norm(dim=-1)
        low = S[:, 2] < goal[:, 2] + 0.03
        aligned = (dxy < 0.003) | ((dxy < 0.006) & (S[:, 2] < goal[:, 2] + 0.04))  # keep descending once in
        lift_t = S.clone()
        lift_t[:, 2] = goal[:, 2] + 0.05
        S_t = torch.where(aligned[:, None], goal + self.release_h * up,
                          torch.where(low[:, None], lift_t, goal + 0.05 * up))
        step = torch.where(aligned, full(width, self.slow), full(width, self.fast))[:, None]
        a_move = pose_action(tcp_p + (S_t - S), down_R, tcp_p, tcp_R, step)

        # ---- in the pocket: open, then back off upward ----
        off = S - goal
        in_bin = (off[:, :2].norm(dim=-1) < 0.005) & (off[:, 2].abs() < 0.006)
        opened = width > 0.07
        retreat_t = tcp_p.clone()
        retreat_t[:, 2] = goal[:, 2] + 0.12
        a_release = torch.where(opened[:, None], pose_action(retreat_t, down_R, tcp_p, tcp_R, full(width, self.fast)[:, None]),
                                torch.zeros_like(a_move))

        held = u.agent.is_grasping(u.obj, max_angle=85) | (
            (width > 0.03) & (width < 0.045) & ((tcp_p - S).norm(dim=-1) < 0.015))
        arm = torch.where(in_bin[:, None], a_release, torch.where(held[:, None], a_move, a_reach))
        grip = torch.where(in_bin, one, torch.where(held, -one, grip_reach))
        self.dbg = dict(held=held, in_bin=in_bin, dxy=dxy, z=S[:, 2], width=width)
        return torch.cat([arm, grip[:, None]], dim=-1)
