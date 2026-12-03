"""StackPyramid-v1 scripted expert (own design). Replaces kmn.dyn_experts.stack_pyramid (its failures had A still held near its place:
the place test (1 cm) was never met while the PD hand hovered).

Official success (mani_skill stack_pyramid.py): |AB|xy <= 6.16 cm; C within 6.16 cm (xy) of A and of B and > 2 cm higher than each; A and C static
(lin 1 cm/s) and none of A, C grasped (B is never checked). 250 steps.

v2 (the DAgger student could not imitate v1): v1 chose the wrist turn modulo pi around a rest yaw read on the first call and by the
face pair away from the nearest neighbour; the targets jumped by up to pi/2 between nearby states, the labels said +1 / -1 rad side by side, the student
averaged them to no turn and never passed the "turned" gate (it stayed in "pick A"). v2 turns only by the cube's
own symmetry (modulo pi/2: at most 45 degrees, read from the cube / hand quaternions in the observation); no constant read at run time.

Control pd_ee_delta_pose. Markov plan, recomputed from the observation's state each step:
  A not placed (|AB| outside 4.5-6.0 cm, A not on the table or A held): pick A, lift to 7.5 cm, turn A square to B (modulo 90 degrees), carry over
    P_A = B + 5.4 cm * n (n = the face normal of B across the fingers, toward A, clear of C), lower, open on the table;
  A placed, C not on top: pick C, turn it square to B, carry at 10 cm over the midpoint of A and B, lower to 6 cm, open;
  both done: rise straight up to 18 cm with the gripper open, no turn.
  Pick: open hand above the grasp point (cube centre + 3 mm), turn the fingers square to the cube, descend when within 6 mm and turned, close
  within 8 mm; fingers closed on nothing (< 8 mm opening, not grasping): open and go back up.
"""
import math

import torch

from kmn.dyn_experts import _finger, _pose_action, _quat_axis

H = 0.02  # cube half size
SIDE = 0.054  # A centre from B centre (official limit 0.0616; touching faces 0.04, a turned A needs <= 0.0483)
WRIST = 1.6  # the fingers' yaw is kept within +-WRIST of 0 (their rest yaw is ~0: x axis), so the turns never add up to the wrist limit


def _wrap(a, period):
    return torch.remainder(a + period / 2, period) - period / 2


def _yaw(q, axis):
    v = _quat_axis(q, axis)
    return torch.atan2(v[:, 1], v[:, 0])


def _face_yaw(q):
    """Yaw of a cube's face normals modulo pi/2 (cubes are upright: their z turn is the only random one)."""
    return _wrap(_yaw(q, 0), math.pi / 2)


def _pick_place(u, cube, P, carry_z, psi_ref, rel_z, tcp, phi, one):
    """One Markov pick-and-place of `cube` to centre P [N, 3], turned square to the face yaw psi_ref; returns tool target, gripper, step, turn."""
    p = cube.pose.p
    g = u.agent.is_grasping(cube)
    fw = _finger(u)
    psi = _face_yaw(cube.pose.q)
    # pick
    gp = p.clone()
    gp[:, 2] += 0.003
    rel = gp - tcp
    dxy = torch.linalg.norm(rel[:, :2], dim=1)
    e_g = _wrap(psi - phi, math.pi / 2)
    above = gp.clone()
    above[:, 2] = torch.clamp(p[:, 2] + 0.07, min=0.09)
    high = tcp[:, 2] > above[:, 2] - 0.02
    go_down = (dxy < 0.006) & (e_g.abs() < 0.06)
    stay_low = (dxy < 0.01) & (tcp[:, 2] < gp[:, 2] + 0.03)  # already down by the cube: keep descending
    t_pick = torch.where((go_down | stay_low)[:, None], gp, above)
    rise = (dxy > 0.02) & ~high  # low and far: straight up first (do not sweep other cubes)
    up = tcp.clone()
    up[:, 2] = above[:, 2]
    t_pick = torch.where(rise[:, None], up, t_pick)
    near = (dxy < 0.008) & (rel[:, 2].abs() < 0.008)
    missed = near & ~g & (fw < 0.008)
    grip_pick = torch.where(near & ~missed, -one, one)
    t_pick = torch.where(missed[:, None], up, t_pick)
    s_pick = torch.where(go_down | stay_low, torch.clamp(0.6 * torch.linalg.norm(rel, dim=1), 0.006, 0.04), 0.07 * one)
    e_pick = torch.where(stay_low, torch.zeros_like(e_g), e_g)  # down by the cube: no turning into it
    # carry and place (held): the cube turns with the hand
    off = torch.linalg.norm((P - p)[:, :2], dim=1)
    e_p = _wrap(psi_ref - psi, math.pi / 2)
    over = (off < 0.005) & (e_p.abs() < 0.05)
    low_ok = (off < 0.01) & (p[:, 2] < carry_z - 0.01)  # already lowering: keep going unless drifted
    lift_first = (p[:, 2] < carry_z - 0.015) & (off > 0.02)
    tgt_c = P.clone()
    tgt_c[:, 2] = carry_z
    tgt_h = torch.where((over | low_ok)[:, None], P, tgt_c)
    lift = p.clone()
    lift[:, 2] = carry_z
    tgt_h = torch.where(lift_first[:, None], lift, tgt_h)
    t_held = tcp + (tgt_h - p)
    s_held = torch.where(over | low_ok, torch.clamp(0.6 * torch.linalg.norm(tgt_h - p, dim=1), 0.004, 0.03), 0.06 * one)
    release = (off < 0.007) & (p[:, 2] < rel_z)
    grip_held = torch.where(release, one, -one)
    e_held = torch.where(lift_first, torch.zeros_like(e_p), e_p)  # turn once clear of the table
    tgt = torch.where(g[:, None], t_held, t_pick)
    grip = torch.where(g, grip_held, grip_pick)
    step = torch.where(g, s_held, s_pick)
    turn = torch.where(g, e_held, e_pick)
    return tgt, grip, step, turn


def stack_pyramid(u):
    A, B, C = u.cubeA.pose.p, u.cubeB.pose.p, u.cubeC.pose.p
    tcp = u.agent.tcp.pose.p
    n_env = A.shape[0]
    dev = A.device
    one = torch.ones(n_env, device=dev)
    phi = _yaw(u.agent.tcp.pose.q, 1)  # finger closing axis
    gA, gC = u.agent.is_grasping(u.cubeA), u.agent.is_grasping(u.cubeC)
    # where A goes: a face normal of B across the fingers (the fingers then hang beside B, not between A and B), toward A, clear of C
    psiB = _face_yaw(u.cubeB.pose.q)
    ab = A[:, :2] - B[:, :2]
    best, best_s = None, None
    for k in range(4):
        a = psiB + k * math.pi / 2
        nk = torch.stack([torch.cos(a), torch.sin(a)], 1)
        Pk = B[:, :2] + SIDE * nk
        s = (ab * nk).sum(1) / torch.linalg.norm(ab, dim=1).clamp(min=1e-6)
        blocked = torch.linalg.norm(C[:, :2] - Pk, dim=1) < 0.062
        along = torch.abs(torch.cos(a - phi)) > 0.7071  # n along the finger axis
        s = s - 10.0 * blocked.float() - 3.0 * along.float() - 10.0 * (Pk[:, 0].abs() > 0.2).float() - 10.0 * (Pk[:, 1].abs() > 0.3).float()
        if best is None:
            best, best_s = a.clone(), s
        else:
            better = s > best_s
            best = torch.where(better, a, best)
            best_s = torch.where(better, s, best_s)
    nA = torch.stack([torch.cos(best), torch.sin(best)], 1)
    P_A = B.clone()
    P_A[:, :2] = B[:, :2] + SIDE * nA
    P_A[:, 2] = H - 0.002
    dab = torch.linalg.norm(ab, dim=1)
    a_ok = (dab >= 0.045) & (dab <= 0.060) & (A[:, 2] < H + 0.008) & ~gA
    tA, grA, sA, eA = _pick_place(u, u.cubeA, P_A, H + 0.055, psiB, H + 0.005, tcp, phi, one)
    # C on the midpoint of A and B, square to B
    M = 0.5 * (A + B)
    M[:, 2] = 3 * H - 0.002
    tC, grC, sC, eC = _pick_place(u, u.cubeC, M, 3 * H + 0.04, psiB, 3 * H + 0.004, tcp, phi, one)
    c_ok = (torch.linalg.norm((C - A)[:, :2], dim=1) < 0.05) & (torch.linalg.norm((C - B)[:, :2], dim=1) < 0.05) & (C[:, 2] > 2 * H + 0.008) & ~gC
    up = tcp.clone()
    up[:, 2] = 0.18
    a_done = (a_ok | gC) & ~gA  # the C phase (a C already in the hand is put down first)
    fin = a_done & c_ok
    tgt = torch.where(a_done[:, None], torch.where(c_ok[:, None], up, tC), tA)
    grip = torch.where(a_done, torch.where(c_ok, one, grC), grA)
    step = torch.where(a_done, torch.where(c_ok, 0.04 * one, sC), sA)
    dyaw = torch.where(a_done, eC, eA)
    # wrist range: a turn that would take the fingers beyond +-WRIST goes the other way round (the same square, 90 degrees away)
    nxt = phi + dyaw
    dyaw = torch.where(nxt > WRIST, dyaw - math.pi / 2, torch.where(nxt < -WRIST, dyaw + math.pi / 2, dyaw))
    dyaw = torch.where(fin, torch.zeros_like(dyaw), dyaw)
    d = tgt - tcp
    dn = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
    d = d * torch.clamp(step[:, None] / dn, max=1.0)
    u._dbg = dict(a_ok=a_ok.float(), c_ok=c_ok.float(), gA=gA.float(), gC=gC.float(), fw=_finger(u), dyaw=dyaw, phi=phi)
    return _pose_action(u, d, grip, dyaw)


EXPERTS = {"StackPyramid-v1": stack_pyramid}
CONTROL = {"StackPyramid-v1": "pd_ee_delta_pose"}
