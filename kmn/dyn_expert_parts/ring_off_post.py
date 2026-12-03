"""KMN-Dyn-RingOffPost-v1 scripted expert (own design).

Task (kmn/dynamic_envs8.py RingOffPostEnv): the 8 cm square ring (bars 1.5 cm wide, 1.2 cm thick, 5 cm hole) lies around a 9 cm post (r 8 mm) on its
base plate; lift it off and lay it on the red mark. Success = ring centre within 2.5 cm of the mark (xy), level (tilt < 25 deg), centre < 2 cm up,
slower than 0.05 m/s and released.

Problem (from traces): with the hand pointing straight down, a radial grasp of a bar puts the post under the hand body (the tool point stalled at
6 cm, the hand on the post top); turning the closing axis away from radial (30 deg) wedged the bar and pushed the ring away instead of gripping it.
What works: a radial grasp GRASP_T = 1.8 cm off the bar's middle, with the hand tilted ROLL = 35 deg about the closing axis so that the hand body leans
away from the post (larger offsets put the inner finger on the next bar, smaller ones on the post). pd_ee_delta_pose (yaw + tilt + position).

Markov (every quantity from the current state):
  done (released within 2.5 cm of the mark, down)  -> open, keep still; once the fingers are open lift the hand straight up
  not held -> of the 8 grasp candidates (4 bars x 2 ends) take the one whose closing yaw is nearest the hand's (ties: nearer the robot base);
              far: travel 11 cm high above it, turning and tilting; turned and above: descend (once on the way down keep descending while the
              errors stay moderate - an exact-alignment gate made the hand bob up and down); within 6 mm of the grasp height: close without
              pressing further down (closed on nothing: go up 4 cm and open)
  held, ring still around the post and low      -> lift straight up (centring the ring on the post) to carry height 13 cm
  held, high, away from the mark                -> carry the ring centre over the mark
  held, over the mark (< 1.2 cm)                -> lower; ring centre < 1.8 cm and within 8 mm: open
"""
import math

import torch

from kmn.dyn_experts import ROT_SIGN, _finger, _qinv_rot, _quat_axis, _wrap_half, _yaw_of

GRASP_T = 0.018  # grasp this far from the bar's middle, along the bar
GRASP_ALPHA = 0 * math.pi / 180  # closing axis turned away from radial
GRASP_DZ = 0.010  # tool point height above the ring centre at the grasp
CARRY_Z = 0.13  # ring centre height while carrying (post top 0.094)
TIE_W = 1.0  # +1: prefer the grasp point nearer the robot base; -1: farther
ROLL = 35 * math.pi / 180  # tilt of the fingers along the bar while grasping
RELEASE_DZ = 0.012  # open once the ring centre is this close to its resting height
YAW_OK = 0.12  # start the descent once the closing yaw is this close
DESC_MIN = 0.01  # slowest descent step near the grasp height
HELD_STEP = 0.07  # largest step while holding the ring
LOWER_K = 0.8  # lowering step = this x the ring height left (+ 0.6 x the xy error)
PRE_GRIP = 1.0  # gripper command on the way down (sweep: half open never grasped, fully open 0.99)
NEAR_DZ = 0.006  # close once the tool point is this close above the grasp height
REL_OFF = 0.008  # open when the ring centre is this close to the mark (xy)
DONE_OFF = 0.025  # released this close: done
OPEN_FW = 0.035
HI_Z = 0.11  # tool point height when travelling to the grasp point (hand above the post top)


def _cands(u, rp, rq, hz):
    """The 8 grasp candidates: points [N, 8, 3] and closing yaws [N, 8]."""
    A, w = float(u.ring_outer), float(u.ring_bar)
    ex = _quat_axis(rq, 0)
    ex = torch.stack([ex[:, 0], ex[:, 1]], 1)
    ex = ex / torch.linalg.norm(ex, dim=1, keepdim=True).clamp(min=1e-6)
    ey = torch.stack([-ex[:, 1], ex[:, 0]], 1)
    pts, yaws, taus = [], [], []
    ca, sa = math.cos(GRASP_ALPHA), math.sin(GRASP_ALPHA)
    for o in (ex, -ex, ey, -ey):
        tau0 = torch.stack([-o[:, 1], o[:, 0]], 1)
        for sg in (1.0, -1.0):
            tau = sg * tau0
            p = rp[:, :2] + (A - w) * o + GRASP_T * tau
            c = ca * o - sa * tau
            pts.append(torch.cat([p, hz[:, None]], 1))
            yaws.append(torch.atan2(c[:, 1], c[:, 0]))
            taus.append(tau)
    return torch.stack(pts, 1), torch.stack(yaws, 1), torch.stack(taus, 1)


def ring_off_post(u):
    rp, rq = u.ring.pose.p, u.ring.pose.q
    tcp, tq = u.agent.tcp.pose.p, u.agent.tcp.pose.q
    n = rp.shape[0]
    dev = rp.device
    one = torch.ones(n, device=dev)
    ar = torch.arange(n, device=dev)
    A, th = float(u.ring_outer), float(u.ring_th)
    post_r = float(u.post_r)
    pp, mk = u.post_pos, u.mark_pos
    held = u.agent.is_grasping(u.ring)
    phi = _yaw_of(tq, 1)  # the closing axis (tool y) yaw
    fw = _finger(u)

    # ---- not held: grasp
    gz = torch.clamp(rp[:, 2] + GRASP_DZ, min=0.02)
    P, Y, TAU = _cands(u, rp, rq, gz)
    err = _wrap_half(Y - phi[:, None])
    # opposite bars give the same closing yaw: break the tie by the grasp point's distance to the robot base (fixed while the ring rests)
    base = u.agent.robot.pose.p[:, :2]
    if base.shape[0] != n:
        base = base.expand(n, 2)
    dist = torch.linalg.norm(P[:, :, :2] - base[:, None, :], dim=2)
    k = (err.abs() + TIE_W * dist).argmin(1)
    gp, e_yaw = P[ar, k], err[ar, k]
    rel = gp - tcp
    dxy = torch.linalg.norm(rel[:, :2], dim=1)
    zt = _quat_axis(tq, 2)
    dn_ = torch.zeros_like(zt)
    dn_[:, 2] = -1.0
    zdes = dn_.clone()
    if ROLL != 0:  # tilt the fingers along the bar (about the closing axis) so that the hand moves away from the post (tau of the chosen candidate)
        tau = TAU[ar, k]
        zdes = torch.cat([-math.sin(ROLL) * tau, torch.full((n, 1), -math.cos(ROLL), device=dev)], 1)
    e_tilt = torch.acos(((zt * zdes).sum(1)).clamp(-1.0, 1.0))
    aligned = (e_yaw.abs() < YAW_OK) & (e_tilt < 0.12)
    above = gp.clone()
    above[:, 2] = HI_Z  # descend only over the grasp point; far from it: travel at HI_Z (hand above the post top)
    # start the descent only when over the grasp point and turned; once on the way down keep going while the error stays moderate (no hysteresis:
    # the height says whether the descent has begun)
    low_h = tcp[:, 2] < HI_Z - 0.01
    over_ok = ((dxy < 0.006) & aligned) | (low_h & (dxy < 0.015) & (e_yaw.abs() < 0.2) & (e_tilt < 0.2))
    tgt = torch.where(over_ok[:, None], gp, above)
    near = (dxy < 0.008) & (rel[:, 2] > -NEAR_DZ)
    hold = gp.clone()
    hold[:, 2] = torch.maximum(gp[:, 2], tcp[:, 2])  # closing: do not press further down (trace: pressing on the plate shoved the hand off)
    tgt = torch.where(near[:, None], hold, tgt)
    grip = torch.where(near, -one, PRE_GRIP * one)
    missed = near & (fw < 0.004)
    up = tcp.clone()
    up[:, 2] = tcp[:, 2] + 0.04
    tgt = torch.where(missed[:, None], up, tgt)
    grip = torch.where(missed, PRE_GRIP * one, grip)
    dyaw = e_yaw
    step = 0.06 * one
    step = torch.where(over_ok, torch.clamp(0.5 * (tcp[:, 2] - gz), DESC_MIN, 0.04), step)

    # ---- held
    off = torch.linalg.norm((mk - rp)[:, :2], dim=1)
    post_xy = torch.linalg.norm((pp - rp)[:, :2], dim=1)
    on_post_low = (post_xy < A + post_r + 0.01) & (rp[:, 2] < CARRY_Z - 0.02)
    xy_ok = (rp[:, 2] > CARRY_Z - 0.02) | (off < 0.015)
    h_xy = torch.where(on_post_low[:, None], tcp[:, :2] + (pp - rp)[:, :2],
                       torch.where(xy_ok[:, None], tcp[:, :2] + (mk - rp)[:, :2], tcp[:, :2]))
    lowering = off < 0.012
    rz_goal = torch.where(lowering, torch.full_like(off, th + 0.001), torch.full_like(off, CARRY_Z))
    h_tgt = torch.cat([h_xy, (tcp[:, 2] + rz_goal - rp[:, 2])[:, None]], 1)
    h_step = HELD_STEP * one
    h_step = torch.where(off < 0.03, torch.clamp(0.6 * off + LOWER_K * (rp[:, 2] - th).clamp(min=0), 0.004, HELD_STEP), h_step)
    tgt = torch.where(held[:, None], h_tgt, tgt)
    step = torch.where(held, h_step, step)
    grip = torch.where(held, -one, grip)
    dyaw = torch.where(held, torch.zeros_like(dyaw), dyaw)
    release = held & (off < REL_OFF) & (rp[:, 2] < th + RELEASE_DZ)
    grip = torch.where(release, one, grip)

    # ---- done: released on the mark
    done = ~held & (off < DONE_OFF) & (rp[:, 2] < th + RELEASE_DZ + 0.01)  # success needs < 0.025: leave the ring alone (a new grasp only knocks it)
    away = tcp.clone()
    away[:, 2] = torch.where(fw > OPEN_FW, torch.full_like(fw, 0.12), tcp[:, 2])  # lift only once the fingers are fully open (sweep: 0.035 beat 0.039)
    tgt = torch.where(done[:, None], away, tgt)
    grip = torch.where(done, one, grip)
    dyaw = torch.where(done, torch.zeros_like(dyaw), dyaw)
    step = torch.where(done, 0.05 * one, step)

    d = tgt - tcp
    dn = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
    d = d * torch.clamp(step[:, None] / dn, max=1.0)
    zdes = torch.where(done[:, None], zt, zdes)  # just let go: no turning near the ring
    rot = torch.cross(zt, zdes, dim=1)
    rot[:, 2] = dyaw.clamp(-0.1, 0.1)
    u._dbg = dict(held=held.float(), k=k.float(), eyaw=e_yaw, etilt=e_tilt, dxy=dxy, off=off, rz=rp[:, 2], fw=fw, done=done.float())
    qb = u.agent.robot.pose.q
    if qb.shape[0] != n:
        qb = qb.expand(n, 4)
    a = torch.clamp(_qinv_rot(qb, d) / 0.1, -1.0, 1.0)
    r = ROT_SIGN * _qinv_rot(qb, rot) / 0.1
    r = r * torch.clamp(1.0 / torch.linalg.norm(r, dim=1, keepdim=True).clamp(min=1e-9), max=1.0)
    return torch.cat([a, r, grip[:, None]], 1)


EXPERTS = {"KMN-Dyn-RingOffPost-v1": ring_off_post}
CONTROL = {"KMN-Dyn-RingOffPost-v1": "pd_ee_delta_pose"}
