"""TwoRobotStackCube-v1: stack the blue cube A (starts on the left robot's half, y in [-0.2, -0.1]) on
the green cube B (starts on the right robot's half, y in [0.1, 0.2]) with B on the goal disk (centre
at y = -0.1, x in [-0.05, 0.05], radius 6 cm; only B's xy counts). Success: A on B (centres within
3.3 cm in xy and 4 +- 0.5 cm apart in z), B on the disk, and neither cube grasped.

The disk lies beyond the right arm's reach (at table height it reaches y ~ 0 only with the hand
leaned, see two_robot_pick_cube), so B goes through a handover on the midline: the right arm grasps
B, sets it down at y = 0 with the closing axis along x, and backs off; the left arm brings B to the
disk centre, then grasps A and stacks it on B as in StackCube, opens and backs off. If A lies within
park_r (10 cm) of the disk centre, where B or the fingers placing B or later grasping A would hit
the other cube, the left arm first moves A radially out to park_d (11 cm, never toward the handover
spot) while the right arm is still busy with B. Every grasp is a top-down grasp leaned tilt_deg
toward the other robot; arm commands are in each robot's own base frame.
"""

import math

import torch

from kmn.teachers.common import full, mat
from kmn.teachers.two_robot_pick_cube import (CUBE_HALF, Y_SPLIT, arm_action, axes, back_off, grasp, hand_width,
                                              holds, leaned, low_near, put_down)


class TwoRobotStackCubeTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.015, tilt_deg=30.0, carry_h=0.06, park_r=0.1,
                 park_d=0.11):
        self.u = env.unwrapped
        self.fast, self.slow, self.tilt = fast_step, slow_step, math.radians(tilt_deg)
        self.carry_h, self.park_r, self.park_d = carry_h, park_r, park_d

    @torch.no_grad()
    def act(self):
        u = self.u
        fast, slow, tilt = self.fast, self.slow, self.tilt
        L, R = u.agent.agents
        lp, lR = L.tcp.pose.p, mat(L.tcp.pose.q)
        rp, rR = R.tcp.pose.p, mat(R.tcp.pose.q)
        A, B = u.cubeA.pose.p, u.cubeB.pose.p
        ex, ey = axes(A)
        up = torch.zeros_like(A)
        up[:, 2] = 1.0
        one = full(A[:, 0], 1.0)
        G = u.goal_region.pose.p.clone()
        G[:, 2] = CUBE_HALF  # B's place: the disk centre
        H = G.clone()
        H[:, 1] = 0.0  # handover spot on the midline

        held_lA, held_lB, held_rB = holds(L, u.cubeA, lp), holds(L, u.cubeB, lp), holds(R, u.cubeB, rp)
        B_low = B[:, 2] < CUBE_HALF + 0.005
        B_left = (B[:, 1] < Y_SPLIT) | (((B - H)[:, :2].norm(dim=-1) < 0.015) & B_low)  # the left arm's to move
        B_placed = ((B - G)[:, :2].norm(dim=-1) < 0.045) & B_low & ~held_lB & ~held_rB
        off = A - B
        A_on_B = (off[:, :2].norm(dim=-1) < 0.015) & ((off[:, 2] - 2 * CUBE_HALF).abs() < 0.005)
        rA = (A - G)[:, :2]
        A_clear = rA.norm(dim=-1) > self.park_r

        # ---- left arm, holding B: to the disk centre, set it down, open ----
        a_putB, g_putB, _ = put_down(L, u.cubeB, lp, lR, G, lR, fast, slow, self.carry_h)

        # ---- left arm, holding A: B placed -> lift, over B, lower onto it (StackCube); else park it ----
        goal = B + 2 * CUBE_HALF * up
        dxy = (goal - A)[:, :2].norm(dim=-1)
        low = A[:, 2] < goal[:, 2] + 0.03
        aligned = (dxy < 0.004) | ((dxy < 0.01) & (A[:, 2] < goal[:, 2] + 0.045))  # (keeps lowering)
        lift_t = A.clone()
        lift_t[:, 2] = goal[:, 2] + 0.05
        A_t = torch.where(aligned[:, None], goal + 0.003 * up, torch.where(low[:, None], lift_t, goal + 0.05 * up))
        step = torch.where(aligned, full(dxy, slow), full(dxy, fast))[:, None]
        a_stack = arm_action(L, lp + (A_t - A), lR, lp, lR, step)
        out = rA.clone()
        out[:, 1] = out[:, 1].clamp(max=0.0)  # radially out from the disk centre, never toward the handover spot
        out = torch.where((out.norm(dim=-1) > 1e-3)[:, None], out / out.norm(dim=-1, keepdim=True).clamp_min(1e-6),
                          -ey[:, :2])
        park = A.clone()
        park[:, :2] = G[:, :2] + self.park_d * out
        a_park, g_park, _ = put_down(L, u.cubeA, lp, lR, park, lR, fast, slow, self.carry_h)

        # ---- left arm, empty hand: grasp A (to park or stack it) or B (at the handover spot), else wait ----
        a_gA, g_gA = grasp(L, u.cubeA, lp, lR, ey, tilt, fast, slow)
        a_gB, g_gB = grasp(L, u.cubeB, lp, lR, ey, tilt, fast, slow)
        wait_l = torch.stack([G[:, 0], -0.08 * one, 0.12 * one], dim=-1)
        a_wait = back_off(L, lp, lR, [A, B], wait_l, leaned([ex], lR, ey, tilt), fast)
        rest_l = torch.stack([G[:, 0], -0.25 * one, 0.15 * one], dim=-1)
        a_done = back_off(L, lp, lR, [A, B], rest_l, lR, fast)

        release_A = A_on_B & B_placed
        carry_B = held_lB & ~held_rB & ~held_lA
        stack = held_lA & ~release_A & B_placed
        park_A = held_lA & ~release_A & ~B_placed
        empty = ~held_lA & ~held_lB & ~release_A
        want_A = empty & (B_placed | ~A_clear | A_on_B)  # (A on an unplaced B: take it off, park it)
        want_B = empty & ~want_A & B_left & ~B_placed & ~held_rB & ((rp - B).norm(dim=-1) > 0.08)
        # hand still low around the other cube (just let go of it): back out before moving sideways
        blocked = (want_A & low_near(lp, B, 0.03)) | (want_B & low_near(lp, A, 0.03))
        a_open = torch.where((hand_width(L) > 0.07)[:, None], a_done, torch.zeros_like(a_done))
        sel = [(release_A, a_open, one), (carry_B, a_putB, g_putB), (stack, a_stack, -one), (park_A, a_park, g_park),
               (blocked, a_wait, one), (want_A, a_gA, g_gA), (want_B, a_gB, g_gB)]
        arm_l, grip_l = a_wait, one
        for m, a, g in reversed(sel):  # first match wins
            arm_l = torch.where(m[:, None], a, arm_l)
            grip_l = torch.where(m, g, grip_l)

        # ---- right arm: grasp B on its side, set it down at the handover spot (closing along x), back off ----
        a_rc, g_rc, _ = put_down(R, u.cubeB, rp, rR, H, leaned([ex], rR, -ey, tilt), fast, slow, self.carry_h)
        a_rg, g_rg = grasp(R, u.cubeB, rp, rR, -ey, tilt, fast, slow)
        rest_r = torch.stack([G[:, 0], 0.25 * one, 0.15 * one], dim=-1)
        a_rb = back_off(R, rp, rR, [B], rest_r, rR, fast)
        carry_r = held_rB & ~held_lB
        grasp_r = ~held_rB & ~held_lB & ~B_left & ~B_placed
        arm_r = torch.where(carry_r[:, None], a_rc, torch.where(grasp_r[:, None], a_rg, a_rb))
        grip_r = torch.where(carry_r, g_rc, torch.where(grasp_r, g_rg, one))

        self.dbg = dict(held_lA=held_lA, held_lB=held_lB, held_rB=held_rB, B_placed=B_placed, A_on_B=A_on_B,
                        A_clear=A_clear, want_A=want_A, want_B=want_B, blocked=blocked, B_y=B[:, 1],
                        AB=off.norm(dim=-1), B_goal=(B - G)[:, :2].norm(dim=-1), w_l=hand_width(L))
        return torch.cat([arm_l, grip_l[:, None], arm_r, grip_r[:, None]], dim=-1)
