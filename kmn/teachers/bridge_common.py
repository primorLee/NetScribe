"""Shared pieces of the scripted, re-entrant teachers of the Bridge digital twins (kmn.bridge_envs, WidowX 250S).

Control mode arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos, unnormalized arm: the arm controller keeps a
target pose of ee_gripper_link in the robot base frame, and every action moves that target by a[:3] metres and
rotates it by the XYZ Euler angles a[3:6] (left-multiplied, base frame); IK + joint PD then track the target at
5 Hz control. The teachers steer the target, not the measured hand pose: the arm action is the clipped difference
between the desired pose and the current target, which is part of the state (agent/controller/arm/target_pose), so
the teachers remain functions of the state. a[6] is the gripper: +1 open, -1 close. The base is rotated 180 deg
about z (base x = -world x).

WidowX hand frame (ee_gripper_link): x = approach (out of the palm), y = closing axis, z = x cross y. The fingertips
reach 1.6 cm beyond the link along x, the pads are 5.5 cm long (x) and 2.9 cm wide (z); the inner pad faces sit at
|y| = q - 0.011 for the finger joint q in [0.015 (closed), 0.037 (open)], so the jaw opens to 5.2 cm.

BridgePickPlaceTeacher is the common pick-and-place strategy (stage chosen from the state each step):
done      the source rests on the target and the hand is open: back off upward;
release   the source is low over the place point: hold the arm still and open;
carry     the source is held: lift it to carry_h above the place point, move over it, lower it to the place point;
reach     otherwise: top-down grasp pose over the grasp point, descend, close; a jaw closed on nothing re-opens
          and lifts before trying again.
Tasks override grasp_frame(), place_point() and the thresholds.
"""

import torch

from mani_skill.utils.geometry.rotation_conversions import (
    axis_angle_to_matrix,
    matrix_to_axis_angle,
    matrix_to_euler_angles,
)

from kmn.teachers.common import clip_norm, full, horizontal, mat, rot_angle

Q_OPEN, Q_CLOSED = 0.037, 0.015


def target_pose_world(u):
    """The arm controller's target pose of ee_gripper_link in the world (sub-scene) frame."""
    B = u.agent.robot.pose
    RB = mat(B.q)
    t = u.agent.controller.controllers["arm"]._target_pose
    return B.p + (RB @ t.p[..., None])[..., 0], RB @ mat(t.q)


def ee_action(u, p_des, R_des, max_step, max_rot):
    """Arm part of the action (6 dims) that moves the controller target toward the world pose (p_des, R_des) by at
    most max_step metres and max_rot radians (shortest arc). R_des None: keep the target rotation."""
    RB_T = mat(u.agent.robot.pose.q).transpose(-1, -2)
    p_t, R_t = target_pose_world(u)
    dp = (RB_T @ clip_norm(p_des - p_t, max_step)[..., None])[..., 0]
    if R_des is None:
        return torch.cat([dp, torch.zeros_like(dp)], dim=-1)
    aa = matrix_to_axis_angle(RB_T @ (R_des @ R_t.transpose(-1, -2)) @ RB_T.transpose(-1, -2))
    euler = matrix_to_euler_angles(axis_angle_to_matrix(clip_norm(aa, max_rot)), "XYZ")
    return torch.cat([dp, euler], dim=-1)


def topdown_R(closing, R_now):
    """Hand rotation approaching straight down (x = -z world) whose closing axis (y) is the horizontal direction
    `closing` or its negative, whichever is closer to the current closing axis (least wrist turn)."""
    c = horizontal(closing)
    c = torch.where(((c * R_now[:, :, 1]).sum(-1) < 0)[:, None], -c, c)
    x = torch.zeros_like(c)
    x[:, 2] = -1.0
    return torch.stack([x, c, torch.cross(x, c, dim=-1)], dim=-1)


def finger_q(u):
    return u.agent.robot.get_qpos()[:, -2:].mean(-1)


class BridgePickPlaceTeacher:
    approach_h = 0.06    # height above the grasp point from which the hand descends
    carry_h = 0.06       # carry height of the source centre above the place point
    lift_first = 0.03    # lift the source straight up this much before moving sideways
    align_xy = 0.008     # hand within this of the grasp point (xy) before descending
    grasp_tol = 0.008    # and within this (3d) before closing
    release_xy = 0.02    # open when the source is this close (xy) to the place point and not above it
    done_xy = 0.05       # source counts as delivered within this of the place point (xy), hand open
    retreat_z = 0.08     # back-off height above the place point once done
    q_missed = 0.0165    # jaw closed beyond this: nothing between the fingers

    def __init__(self, env, fast_step=0.04, slow_step=0.012, max_rot=0.35):
        self.u = env.unwrapped
        self.fast, self.slow, self.max_rot = fast_step, slow_step, max_rot

    # ---- task-specific geometry
    def grasp_frame(self, p_s, R_s, R_hand):
        """(grasp point of the hand, hand rotation) for the source pose."""
        raise NotImplementedError

    def place_point(self):
        """Where the source centre is released."""
        raise NotImplementedError

    def is_held(self, p_s, p_e, q):
        u = self.u
        return u.agent.is_grasping(u.source) | ((q > self.q_missed + 0.001) & (q < Q_OPEN - 0.003) &
                                                ((p_s - p_e).norm(dim=-1) < 0.04))

    @torch.no_grad()
    def act(self):
        u = self.u
        e = u.tcp.pose
        p_e, R_e = e.p, mat(e.q)
        s = u.source.pose
        p_s, R_s = s.p, mat(s.q)
        q = finger_q(u)
        one = full(q, 1.0)
        up = torch.zeros_like(p_e)
        up[:, 2] = 1.0
        fast, slow = full(q, self.fast)[:, None], full(q, self.slow)[:, None]

        # ---- reach: over the grasp point with the grasp rotation, descend, close
        p_g, R_g = self.grasp_frame(p_s, R_s, R_e)
        err = p_g - p_e
        g_rot = rot_angle(R_g @ R_e.transpose(-1, -2))
        aligned = (err[:, :2].norm(dim=-1) < self.align_xy) & (g_rot < 0.12)
        at_grasp = aligned & (err.norm(dim=-1) < self.grasp_tol)
        missed = q < self.q_missed
        reach_p = torch.where((aligned & ~missed)[:, None], p_g, p_g + self.approach_h * up)
        a_reach = ee_action(u, reach_p, R_g, torch.where(aligned[:, None], slow, fast), self.max_rot)
        grip_reach = torch.where(at_grasp & ~missed, -one, one)

        # ---- carry: lift, move over the place point, lower onto it
        P = self.place_point()
        dxy = (P - p_s)[:, :2].norm(dim=-1)
        carry_z = P[:, 2] + self.carry_h
        S_t = P.clone()
        lift = (dxy > 0.03) & (p_s[:, 2] < carry_z - self.lift_first)
        S_t[:, 2] = torch.where(dxy > 0.01, carry_z, P[:, 2])
        S_t = torch.where(lift[:, None], torch.stack([p_s[:, 0], p_s[:, 1], carry_z], -1), S_t)
        a_carry = ee_action(u, p_e + (S_t - p_s), None, torch.where((dxy < 0.03)[:, None], slow, fast), self.max_rot)

        # ---- release over the place point, then back off
        low = p_s[:, 2] < P[:, 2] + 0.01
        opened = q > Q_OPEN - 0.003
        done = (dxy < self.done_xy) & low & opened
        release = (dxy < self.release_xy) & low & ~done
        retreat_p = p_e.clone()
        retreat_p[:, 2] = P[:, 2] + self.retreat_z
        a_done = ee_action(u, retreat_p, None, fast, self.max_rot)

        held = self.is_held(p_s, p_e, q)
        arm = torch.where(held[:, None], a_carry, a_reach)
        arm = torch.where(release[:, None], torch.zeros_like(arm), arm)
        arm = torch.where(done[:, None], a_done, arm)
        grip = torch.where(held, -one, grip_reach)
        grip = torch.where(release | done, one, grip)
        stage = torch.where(done, 3, torch.where(release, 2, torch.where(held, 1, 0)))
        p_t, _ = target_pose_world(u)
        self.dbg = dict(stage=stage, q=q, err=err.norm(dim=-1), ec=(err * R_g[:, :, 1]).sum(-1),
                        ew=(err * R_g[:, :, 2]).sum(-1), ez=err[:, 2], lag=(p_t - p_e).norm(dim=-1), g_rot=g_rot,
                        dxy=dxy, sz=p_s[:, 2] - P[:, 2], grasped=u.agent.is_grasping(u.source))
        return torch.cat([arm, grip[:, None]], dim=-1)
