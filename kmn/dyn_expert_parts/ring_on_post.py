"""Scripted expert for KMN-Dyn-RingOnPost-v1 (own design). Replaces dyn_experts.ring_on_post.

Why the old one failed (trace, 64 envs): it closed the gripper at a tool-point height of 2.2 cm. The Panda fingertips are ~1 cm below the tool
point (probe: the tcp stops at 1.0 cm when the tips touch the table), so the tips ended at the bar's top face (1.2 cm) and closed over it: grasped 0/64.
It also lowered the hand to the plate, where the hand body (bottom ~4.5 cm above the tcp, wide along the finger axis) would hit the 9.4 cm post top.

Markov phases (recomputed from the simulator state every step; u._dbg["phase"] for tracing):
  0 reach   not held: go above the +y bar's middle (the bar along the ring's x axis, the fingers close along world y), gripper half open (+-2.25 cm,
            the other finger must not land on the side bars when the ring is yawed 45 deg)
  1 descend xy within 6 mm: down to bar height (tcp = ring centre + 9 mm)
  2 close   tcp at the bar: close; if the fingers closed fully without a grasp, open again (retry)
  3 lift    held, ring not yet over the post: rise straight up until the ring clears the post top
  4 carry   held, ring above the post top: ring centre (not the hand) to the post axis at carry height
  5 lower   held, ring centre over the axis: lower until the tcp is RELEASE_Z (hand body still above the post top)
  6 release held, low enough: open; the ring falls down the post onto the plate
  7 away    not held, ring around the post below its top: wait until the fingers are open, then lift the hand
"""
import torch

from kmn.dyn_experts import _quat_axis, ee_action

GRIP_HALF = 0.3       # gripper action while reaching: target finger opening -0.01 + 0.65 * 0.05 = 0.0225 m per finger
GRASP_DZ = 0.009      # tcp above the ring centre when closing (the fingertips are ~1 cm below the tcp; 0.005 pushed the ring more often)
RELEASE_Z = 0.112     # tcp height at release: fingertips (~tcp - 0.9 cm) above the 9.4 cm post top, the fingers open freely; a free drop from 10 cm lands centred (probe)
CARRY_CLEAR = 0.02    # ring centre this far above the post top while carrying
GAIN = 2.0            # pd_ee_delta_pos lags (~35 % of the commanded delta per step): command GAIN x the remaining distance
GRIP_RELEASE = 1.0    # open fully at release
AWAY_OPEN = 0.03     # fingers at least this open (m) before the hand lifts away
GRASP_DX = 0.0      # (off-centre grasps make the ring swing about the pad normal and land off-centre; keep the grasp at the bar middle)
GRASP_T = 0.016      # how far along the bar (from its middle) the grasp may move: the pads (~1 cm wide) must stay off the side bars (bar half length 2.5 cm)
LEVEL_ZX = 1.0       # (gate off) release only while |ring normal x| < this; a tight gate left some rings held for ever (the tilt in the grasp is static, waiting does not level it)


def _move(u, tcp, tgt, grip, vmax):
    d = (tgt - tcp) * GAIN
    dn = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
    d = d * torch.clamp(vmax[:, None] / dn, max=1.0)
    return ee_action(u, d, grip)


def ring_on_post_v2(u):
    rp, tcp = u.ring.pose.p, u.agent.tcp.pose.p
    n = rp.shape[0]
    dev = rp.device
    one = torch.ones(n, device=dev)
    A, w = float(u.ring_outer), float(u.ring_bar)
    plate, post_h, post_r = float(u.plate_th), float(u.post_h), float(u.post_r)
    post_top = plate + post_h
    pp = u.post_pos
    grasped = u.agent.is_grasping(u.ring)
    fq = u.agent.robot.get_qpos()[:, -2:].mean(1)  # finger opening (m per finger)
    dxy = torch.linalg.norm((rp - pp)[:, :2], dim=1)
    hole = A - 2 * w
    phase = torch.zeros(n, device=dev)

    # --- not held: grasp the +y bar
    ey = _quat_axis(u.ring.pose.q, 1)
    s = torch.where(ey[:, 1:2] >= 0, one[:, None], -one[:, None])
    ex = _quat_axis(u.ring.pose.q, 0)
    b = s[:, 0] * ey[:, 0] * (A - w)  # world-x offset of the bar middle from the ring centre
    side = torch.where(b > 0.002, one, -one)  # (only used when GRASP_DX > 0)
    tt = 0 * b if GRASP_DX == 0 else ((side * GRASP_DX - b) / torch.where(ex[:, 0].abs() > 0.3, ex[:, 0], 0.3 * one)).clamp(-GRASP_T, GRASP_T)
    gp = rp + s * ey * (A - w) + tt[:, None] * ex
    gp[:, 2] = torch.clamp(rp[:, 2] + GRASP_DZ, min=0.013)
    dxy_g = torch.linalg.norm((gp - tcp)[:, :2], dim=1)
    above = gp.clone()
    above[:, 2] = torch.clamp(gp[:, 2] + 0.05, min=0.06)
    low_bar = tcp[:, 2] < gp[:, 2] + 0.006
    at_bar = (dxy_g < 0.005) & low_bar  # (a tighter 3 mm gate gave more failed grasps and the same landing errors)
    over_bar = dxy_g < 0.006
    tgt = torch.where(over_bar[:, None], gp, above)
    phase = torch.where(over_bar, 1.0 * one, phase)
    closed_empty = fq < 0.004  # fully closed without the ring: open again (retry)
    grip = torch.where(at_bar & ~closed_empty, -one, GRIP_HALF * one)
    phase = torch.where(at_bar, 2.0 * one, phase)
    vmax = torch.where(over_bar, 0.05 * one, 0.1 * one)

    # --- held
    off = tcp - rp
    carry_rz = post_top + CARRY_CLEAR
    ring_clear = rp[:, 2] > post_top + 0.01
    aligned = (dxy < 0.005) | ((rp[:, 2] < post_top + 0.005) & (dxy < 0.012))
    lift = tcp.clone()
    lift[:, 2] = carry_rz + off[:, 2] + 0.01
    over = tcp.clone()
    over[:, :2] = pp[:, :2] + off[:, :2]
    over[:, 2] = carry_rz + off[:, 2]
    down = over.clone()
    down[:, 2] = RELEASE_Z - 0.002
    h_tgt = torch.where(aligned[:, None], down, torch.where((ring_clear | (dxy < 0.012))[:, None], over, lift))
    h_phase = torch.where(aligned, 5.0 * one, torch.where(ring_clear | (dxy < 0.012), 4.0 * one, 3.0 * one))
    still = torch.linalg.norm(u.agent.tcp.linear_velocity, dim=1) < 0.04  # a release while the hand still moves kicks the ring off-centre (the held ring itself jitters at ~0.1 m/s)
    zr = _quat_axis(u.ring.pose.q, 2)
    level = zr[:, 0].abs() < LEVEL_ZX  # rings tilted about the pad normal (world y) slide off-centre when they land (free-drop probe)
    release = aligned & (tcp[:, 2] < RELEASE_Z + 0.003) & (dxy < 0.006) & still & level
    h_phase = torch.where(release, 6.0 * one, h_phase)
    h_v = torch.where(aligned, 0.04 * one, 0.1 * one)
    tgt = torch.where(grasped[:, None], h_tgt, tgt)
    grip = torch.where(grasped, torch.where(release, GRIP_RELEASE * one, -one), grip)
    phase = torch.where(grasped, h_phase, phase)
    vmax = torch.where(grasped, h_v, vmax)

    # --- released around the post: open fully, then lift away
    away = ~grasped & (dxy < hole - post_r) & (rp[:, 2] < post_top + 0.02)
    up = tcp.clone()
    up[:, 2] = torch.where(fq > AWAY_OPEN, 0.16 * one, tcp[:, 2])
    tgt = torch.where(away[:, None], up, tgt)
    grip = torch.where(away, GRIP_RELEASE * one, grip)
    phase = torch.where(away, 7.0 * one, phase)
    vmax = torch.where(away, 0.1 * one, vmax)

    zr = _quat_axis(u.ring.pose.q, 2)
    u._dbg = dict(phase=phase, grasped=grasped.float(), dxy=dxy, ringz=rp[:, 2], zx=zr[:, 0], zy=zr[:, 1])
    return _move(u, tcp, tgt, grip, vmax)


EXPERTS = {"KMN-Dyn-RingOnPost-v1": ring_on_post_v2}
