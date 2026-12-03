"""StackPyramid-v1: put the red cube A next to the green cube B, then the blue cube C on top of
both, and let go (A and C static and not held; centre distances within 6.2 cm).

Plan, recomputed from the state at every step:
  1. unless A already sits flush beside B (4-5.2 cm apart, faces aligned), pick A and place it
     4.7 cm from B along one of B's face normals, on the side away from C, turned so that its
     faces line up with B's; the side is the B axis perpendicular to the closing axis A will have
     once aligned, so the fingers never come between A and B;
  2. pick C and place it on the midpoint of A and B, 6 cm high, closing across the A-B line.
Each pick closes across the pair of faces whose fingers stay clear of the other cubes.
"""

import math

import torch

from kmn.teachers.common import full, gripper_width, horizontal, mat, pose_action, rot_angle, topdown_grasp_R

HALF = 0.02
GAP = 0.047  # A-B centre distance when placed (7 mm between faces: A must not touch B on the way down)


def yaw(R):
    return torch.atan2(R[:, 1, 0], R[:, 0, 0])


def wrap90(a):
    return torch.remainder(a + math.pi / 4, math.pi / 2) - math.pi / 4


def rot_z(v, a):
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c, torch.zeros_like(a)], dim=-1)


class StackPyramidTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.015):
        self.u = env.unwrapped
        self.fast, self.slow = fast_step, slow_step

    def _grasp_axis(self, X, RX, others, tcp_R):
        """Closing axis for a top-down grasp of cube X: the face axis whose open fingers (4.5 cm
        out) stay farther from the other cubes; the one needing less wrist turn when both are clear."""
        clear, axes = [], [RX[:, :, 0], RX[:, :, 1]]
        for k in axes:
            k = horizontal(k)
            d = torch.stack([torch.minimum((O - (X + 0.045 * k))[:, :2].norm(dim=-1), (O - (X - 0.045 * k))[:, :2].norm(dim=-1))
                             for O in others]).min(0).values
            clear.append(d)
        ty = tcp_R[:, :, 1]
        turn_x = (horizontal(axes[0]) * ty).sum(-1).abs() >= (horizontal(axes[1]) * ty).sum(-1).abs()
        both = (clear[0] > 0.035) & (clear[1] > 0.035)
        use_x = torch.where(both, turn_x, clear[0] >= clear[1])
        return torch.where(use_x[:, None], horizontal(axes[0]), horizontal(axes[1]))

    def _pick_place(self, X, RX, others, T, carry_c, held, tcp_p, tcp_R, width):
        """Action that moves cube X to centre T: grasp, carry with the closing axis turned to carry_c,
        lower, release, back off."""
        dev = tcp_p.device
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        one = full(width, 1.0)

        grasp_R = topdown_grasp_R([self._grasp_axis(X, RX, others, tcp_R)], tcp_R)
        g_err = X - tcp_p
        g_rot = rot_angle(grasp_R @ tcp_R.transpose(-1, -2))
        at_grasp = (g_err.norm(dim=-1) < 0.008) & (g_rot < 0.08)
        over = (g_err[:, :2].norm(dim=-1) < 0.006) & (g_rot < 0.1)
        missed = (width < 0.004) & at_grasp
        reach_p = torch.where(over[:, None], X, X + 0.06 * up)
        # low beside another cube (just let go of it): open fully, then rise before moving sideways
        low = (g_err[:, :2].norm(dim=-1) > 0.02) & (tcp_p[:, 2] < X[:, 2] + 0.05)
        rise_p = tcp_p.clone()
        rise_p[:, 2] = X[:, 2] + 0.07
        reach_p = torch.where(low[:, None], rise_p, reach_p)
        reach_step = torch.where(over, full(width, self.slow), full(width, self.fast))[:, None]
        a_reach = pose_action(reach_p, torch.where(low[:, None, None], tcp_R, grasp_R), tcp_p, tcp_R, reach_step)
        a_reach = torch.where((low & (width < 0.07))[:, None], torch.zeros_like(a_reach), a_reach)
        grip_reach = torch.where(at_grasp & ~missed, -one, one)

        carry_R = topdown_grasp_R([carry_c], tcp_R)
        turned = rot_angle(carry_R @ tcp_R.transpose(-1, -2)) < 0.06
        dxy = (T - X)[:, :2].norm(dim=-1)
        low = X[:, 2] < T[:, 2] + 0.03
        aligned = turned & ((dxy < 0.003) | ((dxy < 0.0045) & (X[:, 2] < T[:, 2] + 0.035)))
        lift_t = X.clone()
        lift_t[:, 2] = T[:, 2] + 0.05
        X_t = torch.where(aligned[:, None], T + 0.003 * up, torch.where(low[:, None], lift_t, T + 0.05 * up))
        step = torch.where(aligned, full(width, self.slow), full(width, self.fast))[:, None]
        a_move = pose_action(tcp_p + (X_t - X), carry_R, tcp_p, tcp_R, step)

        off = X - T
        placed = (off[:, :2].norm(dim=-1) < 0.008) & (off[:, 2].abs() < 0.005)
        opened = width > 0.07
        retreat_t = tcp_p.clone()
        retreat_t[:, 2] = T[:, 2] + 0.08
        a_release = torch.where(opened[:, None], pose_action(retreat_t, tcp_R, tcp_p, tcp_R, full(width, self.fast)[:, None]),
                                torch.zeros_like(a_move))
        arm = torch.where(placed[:, None], a_release, torch.where(held[:, None], a_move, a_reach))
        grip = torch.where(placed, one, torch.where(held, -one, grip_reach))
        return torch.cat([arm, grip[:, None]], dim=-1)

    def _held(self, actor, X, tcp_p, width):
        return self.u.agent.is_grasping(actor, max_angle=85) | (
            (width > 0.03) & (width < 0.045) & ((tcp_p - X).norm(dim=-1) < 0.015))

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        A, B, C = u.cubeA.pose, u.cubeB.pose, u.cubeC.pose
        RA, RB, RC = mat(A.q), mat(B.q), mat(C.q)
        width = gripper_width(u)
        held_A = self._held(u.cubeA, A.p, tcp_p, width)
        held_C = self._held(u.cubeC, C.p, tcp_p, width)
        bx, by = horizontal(RB[:, :, 0]), horizontal(RB[:, :, 1])

        # ---- is A flush beside B? ----
        dAB = (A.p - B.p)[:, :2]
        dist = dAB.norm(dim=-1)
        u_ab = dAB / dist.clamp_min(1e-6)[:, None]
        along = torch.maximum((u_ab * bx[:, :2]).sum(-1).abs(), (u_ab * by[:, :2]).sum(-1).abs())
        yaw_AB = wrap90(yaw(RA) - yaw(RB)).abs()
        A_ok = (dist > 0.041) & (dist < 0.054) & ((A.p[:, 2] - HALF).abs() < 0.004) & (along > math.cos(0.15)) \
            & (yaw_AB < 0.12) & ~held_A

        # ---- step 1: A beside B ----
        c_now = horizontal(tcp_R[:, :, 1])
        c_A = rot_z(c_now, wrap90(yaw(RB) - yaw(RA)))  # closing axis once A's faces line up with B's
        n = torch.where(((c_A * bx).sum(-1).abs() < (c_A * by).sum(-1).abs())[:, None], bx, by)
        s = torch.where((n * (C.p - B.p)).sum(-1) > 0, -1.0, 1.0)[:, None]  # the side away from C
        T_A = B.p + GAP * s * n
        T_A[:, 2] = HALF
        a1 = self._pick_place(A.p, RA, [B.p, C.p], T_A, c_A, held_A, tcp_p, tcp_R, width)

        # ---- step 2: C on top of both, closing across the A-B line ----
        T_C = 0.5 * (A.p + B.p)
        T_C[:, 2] = 3 * HALF
        m = torch.stack([-u_ab[:, 1], u_ab[:, 0], torch.zeros_like(dist)], dim=-1)
        a2 = self._pick_place(C.p, RC, [A.p, B.p], T_C, m, held_C, tcp_p, tcp_R, width)

        act = torch.where(A_ok[:, None], a2, a1)
        self.dbg = dict(A_ok=A_ok, held_A=held_A, held_C=held_C, dist=dist, along=along, yaw_AB=yaw_AB,
                        yaw_B=yaw(RB), dC=(C.p - T_C)[:, :2].norm(dim=-1), Cz=C.p[:, 2], width=width,
                        # the plan's parameters: where the current stage puts its cube, and the closing
                        # axis it carries it with (H3: a program hands these to a parametric skill)
                        target=torch.where(A_ok[:, None], T_C, T_A), carry=torch.where(A_ok[:, None], m, c_A))
        return act


def stack_pyramid_reward(u, info):
    """Dense reward in [0, 0.8] for PPO (the env only has a sparse reward), 1 on success: A at
    the right spacing beside B, then C over the A-B midpoint at 6 cm."""
    A, B, C = u.cubeA.pose.p, u.cubeB.pose.p, u.cubeC.pose.p
    on_table = ((A[:, 2] - HALF).abs() < 0.006).float()
    rA = on_table * (1 - torch.tanh(20 * ((A - B)[:, :2].norm(dim=-1) - GAP).abs()))
    T_C = 0.5 * (A + B)
    T_C[:, 2] = 3 * HALF
    rC = 1 - torch.tanh(10 * (C - T_C).norm(dim=-1))
    r = 0.3 * rA + 0.5 * rA * rC
    return torch.where(info["success"].bool(), torch.ones_like(r), r)
