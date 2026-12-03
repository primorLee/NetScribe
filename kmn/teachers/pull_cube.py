"""PullCube-v1: pull the 4 cm cube toward the robot (-x) into the goal disk, whose centre lies
20 cm behind the cube's start (radius 10 cm); success is the cube's xy within the disk.

The gripper stays closed and top-down: the fingers go up and over to a staging point just
beyond the cube's far face (the side away from the goal, +x at the start) on the line from the
goal through the cube, come down to the cube's half height and drag it toward the goal centre,
re-aiming from the cube's current position every step (a cube knocked sideways is pulled back
onto the goal, not just along -x), then hold still. The stage follows from where the fingers are
relative to the cube (behind it on the line and low: pull; above the stage column: descend;
elsewhere and low: lift first so the fingers never sweep across the cube).
"""

import torch

from kmn.teachers.common import full, horizontal, mat, pose_action, topdown_grasp_R

CUBE_HALF = 0.02


class PullCubeTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.02, pull_step=0.03, gap=0.025, pull_z=0.02, safe_z=0.08):
        self.u = env.unwrapped
        self.fast, self.slow, self.pull = fast_step, slow_step, pull_step
        self.gap, self.pull_z, self.safe_z = gap, pull_z, safe_z

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        C, G = u.obj.pose.p, u.goal_region.pose.p
        down_R = topdown_grasp_R([tcp_R[:, :, 1]], tcp_R)  # top-down, keep the wrist yaw
        one = full(tcp_p[:, 0], 1.0)
        up = torch.zeros_like(C)
        up[:, 2] = 1.0
        d = horizontal(G - C)  # pull direction (-x at the start)
        n = torch.cross(up, d, dim=-1)

        # ---- staging point beyond the far face; the fingers' centre sits gap past the face ----
        stage = C - (CUBE_HALF + self.gap) * d
        stage[:, 2] = self.pull_z
        rel = tcp_p - C
        along, lat = (rel * d).sum(-1), (rel * n).sum(-1)
        low = tcp_p[:, 2] < self.pull_z + 0.012
        # behind the cube on its line and low: in pulling contact (or about to be)
        slot = (along < -(CUBE_HALF + 0.003)) & (along > -(CUBE_HALF + self.gap + 0.03)) & (lat.abs() < 0.015) & low
        # hysteresis on the stage column: tight up high, loose while descending
        ds = (tcp_p - stage)[:, :2].norm(dim=-1)
        col = torch.where(tcp_p[:, 2] > self.safe_z - 0.02, ds < 0.008, ds < 0.02)
        lift_t = tcp_p.clone()
        lift_t[:, 2] = self.safe_z
        above_t = stage.clone()
        above_t[:, 2] = self.safe_z
        hovering = tcp_p[:, 2] > self.safe_z - 0.02  # high enough to pass over the cube
        tgt = torch.where(col[:, None], stage, torch.where(hovering[:, None], above_t, lift_t))

        # ---- pull: drag the cube's centre onto the goal centre ----
        pull_t = G - (CUBE_HALF + self.gap) * d
        pull_t[:, 2] = self.pull_z
        tgt = torch.where(slot[:, None], pull_t, tgt)
        step = torch.where(slot, full(one, self.pull), torch.where(col, full(one, self.slow), full(one, self.fast)))[:, None]
        arm = pose_action(tgt, down_R, tcp_p, tcp_R, step)

        # ---- cube well inside the disk (success radius 10 cm): hold still ----
        off = (C - G)[:, :2]
        done = off.norm(dim=-1) < 0.03
        arm = torch.where(done[:, None], torch.zeros_like(arm), arm)
        self.dbg = dict(slot=slot, col=col, done=done, along=along, lat=lat, z=tcp_p[:, 2], goal_dx=off[:, 0],
                        goal_dy=off[:, 1])
        return torch.cat([arm, -one[:, None]], dim=-1)  # fingers closed throughout
