"""RollBall-v1: push the 3.5 cm-radius ball so that it rolls across the table into the goal
disk (radius 10 cm) about 1.2-1.6 m away; success is the ball's xy inside the disk at any step.

The robot base sits at (-0.1, 1.0) yawed by -90 deg (it faces -y), so world targets are turned
into the base frame before pose_action. The ball has no linear damping and little angular
damping: once launched it keeps nearly its speed, and only its heading matters.

The gripper stays closed with the fingers' faces across the push line. The fingers pass over the
ball, come down behind it on the line from the goal through the ball, then push it toward the
goal at full speed, re-aiming from the ball's current position every step, until it rolls at
launch_speed with a heading that passes within aim_tol of the goal centre; then the arm holds
still. The stage follows from the state: ball rolling on target: hold; fingers behind the ball on
the line and low: push; above the staging point: descend; elsewhere: go over at safe_z (lifting
straight up first when low, so the fingers never sweep into the ball).

The ball starts only 0.3-0.5 m in front of the base, so the staging point can be 0.22 m from it:
a top-down hand cannot get there (the elbow hits its joint limit below ~0.3 m), so near the base
the hand leans back toward it by up to tilt_deg (wrist over the ball, finger faces pushing
forward and slightly down), fading to top-down beyond tilt_far.
"""

import math

import torch

from kmn.teachers.common import full, horizontal, mat, pose_action, tilt_about_closing, topdown_grasp_R

R_BALL = 0.035
FINGER = 0.01  # half thickness of the closed fingers along the push line


def _rot(R, p):
    return (R @ p[:, :, None])[:, :, 0]


class RollBallTeacher:
    def __init__(self, env, fast_step=0.05, slow_step=0.02, push_step=0.1, gap=0.03, safe_z=0.12,
                 launch_speed=0.5, hold_speed=0.25, aim_tol=0.04, tilt_deg=35.0, tilt_near=0.24, tilt_far=0.34):
        self.u = env.unwrapped
        self.fast, self.slow, self.push = fast_step, slow_step, push_step
        self.gap, self.safe_z = gap, safe_z
        self.launch_speed, self.hold_speed, self.aim_tol = launch_speed, hold_speed, aim_tol
        self.tilt, self.tilt_near, self.tilt_far = math.radians(tilt_deg), tilt_near, tilt_far

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        Rb_T = mat(u.agent.robot.pose.q).transpose(-1, -2)  # world -> base rotation
        B, V, G = u.ball.pose.p, u.ball.linear_velocity, u.goal_region.pose.p
        dev = tcp_p.device
        up = torch.tensor([0.0, 0.0, 1.0], device=dev).expand_as(B)
        one = full(B[:, 0], 1.0)
        d = horizontal(G - B)  # push direction
        n = torch.cross(up, d, dim=-1)
        stage = B - (R_BALL + FINGER + self.gap) * d
        stage[:, 2] = R_BALL
        # closing across the push line (a finger face leads); near the base the hand leans back
        # toward it (wrist over the ball), else the elbow hits its limit before the fingers get behind the ball
        near = ((self.tilt_far - (stage - u.agent.robot.pose.p)[:, :2].norm(dim=-1)) / (self.tilt_far - self.tilt_near))
        down_R = tilt_about_closing(topdown_grasp_R([n], tcp_R), -d, self.tilt * near.clamp(0.0, 1.0))

        # ---- ball rolling on target: hold still ----
        to_g = (G - B)[:, :2]
        v = V[:, :2]
        speed = v.norm(dim=-1)
        vh = v / speed.clamp_min(1e-6)[:, None]
        miss = (vh[:, 0] * to_g[:, 1] - vh[:, 1] * to_g[:, 0]).abs()  # goal centre's distance from the rolling line
        aimed = (miss < self.aim_tol) & ((vh * to_g).sum(-1) > 0)
        rel = tcp_p - B
        apart = rel.norm(dim=-1) > R_BALL + FINGER + 0.03
        launched = aimed & ((speed > self.launch_speed) | ((speed > self.hold_speed) & apart))

        # ---- fingers behind the ball on the line and low: push toward the goal ----
        along, lat = (rel * d).sum(-1), (rel * n).sum(-1)
        low = tcp_p[:, 2] < R_BALL + 0.015
        slot = (along < -R_BALL) & (along > -(R_BALL + FINGER + self.gap + 0.02)) & (lat.abs() < 0.012) & low
        contact = B - (R_BALL + FINGER) * d
        contact[:, 2] = R_BALL
        push_t = contact + 0.1 * d  # far ahead on the line: the lateral error is corrected on the way

        # ---- otherwise go over the ball to the staging point behind it, then descend ----
        ds =(tcp_p - stage)[:, :2].norm(dim=-1)
        col = torch.where(tcp_p[:, 2] > self.safe_z - 0.03, ds < 0.008, ds < 0.015)
        hovering = tcp_p[:, 2] > self.safe_z - 0.03
        above_t = stage.clone()
        above_t[:, 2] = self.safe_z
        lift_t = tcp_p.clone()
        lift_t[:, 2] = self.safe_z
        tgt = torch.where(slot[:, None], push_t,
                          torch.where(col[:, None], stage, torch.where(hovering[:, None], above_t, lift_t)))
        step = torch.where(slot, full(one, self.push), torch.where(col, full(one, self.slow), full(one, self.fast)))[:, None]

        # the controller takes deltas in the base frame
        arm = pose_action(_rot(Rb_T, tgt), Rb_T @ down_R, _rot(Rb_T, tcp_p), Rb_T @ tcp_R, step, shortest_arc=True)
        arm = torch.where(launched[:, None], torch.zeros_like(arm), arm)
        self.dbg = dict(launched=launched, slot=slot, col=col, along=along, lat=lat, z=tcp_p[:, 2], speed=speed,
                        miss=miss, goal_d=to_g.norm(dim=-1), ball_y=B[:, 1])
        return torch.cat([arm, -one[:, None]], dim=-1)  # fingers closed throughout
