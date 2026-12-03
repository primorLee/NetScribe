"""PushCube-v1: push the 4 cm cube into the goal disk (10 cm radius) centred 20 cm in +x from
the cube's start; success only needs the cube centre inside the disk and the cube on the table
(no static or release condition).

The closed gripper, top-down with its fingers side by side across the push direction u (cube
to disk centre, so a cube knocked sideways is steered back), goes to a staging point behind the
cube at push_z, then pushes along u, steering to stay behind the cube's centre, and holds still
once the cube is within done_r of the disk centre. A hand that is not behind the cube (start,
or after losing it) first rises to clear_z, moves over the staging point and comes down. The
far pushes end ~80 cm in front of the base near the table, where a top-down hand stalls short of
done_r (still inside the disk), so the hand leans tilt_deg toward u, which moves the wrist back.
"""

import math

import torch

from kmn.teachers.common import full, horizontal, mat, pose_action, tilt_about_closing, topdown_grasp_R

CUBE_HALF = 0.02


class PushCubeTeacher:
    def __init__(self, env, fast_step=0.04, push_step=0.02, push_z=0.02, gap=0.025, clear_z=0.08, done_r=0.05,
                 tilt_deg=25.0):
        self.u = env.unwrapped
        self.fast, self.push = fast_step, push_step
        self.push_z, self.gap, self.clear_z, self.done_r = push_z, gap, clear_z, done_r
        self.tilt = math.radians(tilt_deg)

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        C, G = u.obj.pose.p, u.goal_region.pose.p
        d = horizontal(G - C)  # push direction
        side = torch.stack([-d[:, 1], d[:, 0], torch.zeros_like(d[:, 0])], dim=-1)
        push_R = tilt_about_closing(topdown_grasp_R([side], tcp_R), d, full(d[:, 0], self.tilt))
        z = tcp_p[:, 2]
        one = full(z, 1.0)
        zc = full(z, self.push_z)

        # ---- where the hand is relative to the cube, along d and across it ----
        rel = tcp_p - C
        s = (rel * d).sum(-1)
        lat = (rel * side).sum(-1)
        stage_s = -(CUBE_HALF + self.gap)
        behind = s < stage_s + 0.008  # the fingers are clear of the cube's back, whatever its yaw
        low = z < self.push_z + 0.015
        ready = behind & low & (lat.abs() < 0.006) & ((s - stage_s).abs() < 0.008)
        pushing = low & (lat.abs() < 0.015) & (s > stage_s - 0.01) & (s < 0.0)
        go = ready | pushing

        # ---- push: the TCP keeps its offset behind the cube and heads for the goal on the goal line ----
        push_t = G + s[:, None] * d
        push_t[:, 2] = zc
        # ---- get behind the cube: straight to the staging point, or over it at clear_z first ----
        stage_t = C + stage_s * d
        stage_t[:, 2] = zc
        above_t = stage_t.clone()
        above_t[:, 2] = self.clear_z
        rise_t = tcp_p.clone()
        rise_t[:, 2] = self.clear_z
        high = z > self.clear_z - 0.01
        tgt = torch.where(go[:, None], push_t, torch.where(behind[:, None], stage_t,
                                                          torch.where(high[:, None], above_t, rise_t)))
        step = torch.where(go, full(z, self.push), full(z, self.fast))[:, None]
        a_move = pose_action(tgt, push_R, tcp_p, tcp_R, step)

        # ---- cube well inside the disk: hold still ----
        off = (C - G)[:, :2]
        done = off.norm(dim=-1) < self.done_r
        arm = torch.where(done[:, None], torch.zeros_like(a_move), a_move)
        self.dbg = dict(go=go, behind=behind, done=done, s=s, lat=lat, tcp_z=z, goal_dx=off[:, 0], goal_dy=off[:, 1],
                        cube_z=C[:, 2])
        return torch.cat([arm, -one[:, None]], dim=-1)
