"""Scripted expert for ManiSkill PlugCharger-v1, pd_ee_delta_pose.

Success (mani_skill tabletop/plug_charger.py): charger origin within 5 mm of goal_pose (= receptacle pose turned by pi about z, z = 0.1 m in
the air) and orientation error <= 0.2 rad; 200 steps. The charger must still be held in the air at the end, so the gripper never lets go.

Markov, phases from the state each step:
  not held: hand points down, finger closing axis along the charger's y, over the back half of the base; descend, close when there.
  held:     the charger's own pose is servoed (closed loop on the charger, so slip in the fingers is corrected): wanted charger pose = goal
            orientation at x_t along the goal's x axis; x_t = -PRE (in front of the hole) until the charger's lateral / angle errors are small,
            then 0 (pushed in). The hand target follows from the current hand-in-charger transform.
"""
import torch

from kmn.dyn_experts import _pose_action_rot, _quat_axis, _finger

PRE = 0.045
GRASP_X = -0.028  # grasp point along the charger x (base spans -0.04 .. 0, pegs 0 .. 0.016)
GRASP_DZ = 0.007  # tcp height relative to the charger origin (base centre height 0.012)
LAT_GAIN = 3.0  # (sweep at 512 envs: 0 -> 0.54, 2 -> 0.98, 3 -> 0.986; with GRASP_DZ 0.007, 0.004 gave 0.81, -0.004 0.57)


def _qmul(a, b):
    w1, x1, y1, z1 = a.unbind(1)
    w2, x2, y2, z2 = b.unbind(1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def _qconj(q):
    return torch.cat([q[:, :1], -q[:, 1:]], 1)


def _qrot(q, v):
    w = q[:, 0:1]
    qv = q[:, 1:4]
    t = 2.0 * torch.cross(qv, v, dim=1)
    return v + w * t + torch.cross(qv, t, dim=1)


def _rotvec(q):
    """Axis-angle vector (shortest) of unit quaternions."""
    q = torch.where(q[:, :1] < 0, -q, q)
    s = torch.linalg.norm(q[:, 1:], dim=1).clamp(min=1e-9)
    ang = 2.0 * torch.atan2(s, q[:, 0])
    return q[:, 1:] * (ang / s)[:, None]


def _mat2quat(R):
    """Rotation matrices [N, 3, 3] -> quaternions (w, x, y, z); robust branchless version (Shepperd via the largest diagonal term)."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    t = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], 1)
    k = t.argmax(1)
    r = torch.sqrt(t.gather(1, k[:, None]).clamp(min=1e-12))[:, 0]
    qw = torch.stack([r, (R[:, 2, 1] - R[:, 1, 2]) / r, (R[:, 0, 2] - R[:, 2, 0]) / r, (R[:, 1, 0] - R[:, 0, 1]) / r], 1)
    qx = torch.stack([(R[:, 2, 1] - R[:, 1, 2]) / r, r, (R[:, 0, 1] + R[:, 1, 0]) / r, (R[:, 0, 2] + R[:, 2, 0]) / r], 1)
    qy = torch.stack([(R[:, 0, 2] - R[:, 2, 0]) / r, (R[:, 0, 1] + R[:, 1, 0]) / r, r, (R[:, 1, 2] + R[:, 2, 1]) / r], 1)
    qz = torch.stack([(R[:, 1, 0] - R[:, 0, 1]) / r, (R[:, 0, 2] + R[:, 2, 0]) / r, (R[:, 1, 2] + R[:, 2, 1]) / r, r], 1)
    q = torch.where((k == 0)[:, None], qw, torch.where((k == 1)[:, None], qx, torch.where((k == 2)[:, None], qy, qz))) * 0.5
    return q / torch.linalg.norm(q, dim=1, keepdim=True)


def _limit(d, step):
    n = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
    return d * torch.clamp(step[:, None] / n, max=1.0)


def plug_charger(u):
    ch = u.charger.pose
    cp, cq = ch.p, ch.q
    gp, gq = u.goal_pose.p, u.goal_pose.q
    tcp = u.agent.tcp.pose
    tp, tq = tcp.p, tcp.q
    n = tp.shape[0]
    dev = tp.device
    one = torch.ones(n, device=dev)
    if gp.shape[0] != n:
        gp, gq = gp.expand(n, 3), gq.expand(n, 4)
    fw = _finger(u)
    # (v2) "held" from the observation only (v1 used is_grasping = contact forces, not in the student's observation and stale right after a
    # reset): fingers closed to the base width (30 mm -> 0.0134-0.015 per finger) and the hand at the grasp point in the charger's frame
    off_c = _qrot(_qconj(cq), tp - cp)
    off_c[:, 0] -= GRASP_X
    held = (fw > 0.008) & (fw < 0.0165) & (off_c[:, :2].abs().amax(1) < 0.015) & (off_c[:, 2].abs() < 0.02)

    # ---- not held: grasp ----
    cx, cy = _quat_axis(cq, 0), _quat_axis(cq, 1)
    gpt = cp + GRASP_X * cx
    gpt[:, 2] = cp[:, 2] + GRASP_DZ
    yh = cy.clone()
    yh[:, 2] = 0
    yh = yh / torch.linalg.norm(yh, dim=1, keepdim=True).clamp(min=1e-9)
    ty = _quat_axis(tq, 1)
    yh = torch.where(((yh * ty).sum(1) < 0)[:, None], -yh, yh)  # the closer of the two finger directions
    zd = torch.zeros_like(yh)
    zd[:, 2] = -1.0
    xd = torch.cross(yh, zd, dim=1)
    Rd = torch.stack([xd, yh, zd], 2)
    qd = _mat2quat(Rd)
    rot_g = _rotvec(_qmul(qd, _qconj(tq)))
    rel = gpt - tp
    dxy = torch.linalg.norm(rel[:, :2], dim=1)
    rgn = torch.linalg.norm(rot_g, dim=1)
    # (v2, for the DAgger student) funnel instead of a gate: the allowed height over the grasp point grows smoothly with the sideways and
    # turn errors (v1 descended only once dxy < 6 mm and turn < 0.08 rad; the student hovered above that gate forever)
    hz = torch.clamp(5.0 * (dxy - 0.003).clamp(min=0) + 0.3 * (rgn - 0.03).clamp(min=0), max=0.06)
    tgt = gpt.clone()
    tgt[:, 2] = gpt[:, 2] + hz
    near = (dxy < 0.008) & (rel[:, 2] > -0.006)
    near = near | ((fw < 0.036) & (dxy < 0.012) & (rel[:, 2] > -0.01))  # already closing (finger opening is in the observation): keep closing
    grip = torch.where(near, -one, one)
    grip = torch.where(near & (fw < 0.002), one, grip)  # closed on nothing: open again
    step = torch.clamp(0.7 * torch.linalg.norm(tgt - tp, dim=1), 0.004, 0.05)
    d_g = _limit(tgt - tp, step)

    # ---- held: servo the charger pose ----
    gx = _quat_axis(gq, 0)
    e = cp - gp
    ex = (e * gx).sum(1)
    lat_v = e - ex[:, None] * gx
    lat = torch.linalg.norm(lat_v, dim=1)
    rq = _qmul(gq, _qconj(cq))  # world rotation that takes the charger to the goal orientation
    rot_h = _rotvec(rq)
    ang = torch.linalg.norm(rot_h, dim=1)
    engaged = ex > -0.014
    ok = torch.where(engaged, (lat < 0.003) & (ang < 0.12), (lat < 0.0012) & (ang < 0.04))
    low = cp[:, 2] < gp[:, 2] - 0.04
    bad = engaged & ((lat > 0.004) | (ang > 0.15))  # jammed / skewed in the hole: pull back out
    hold_x = torch.clamp(ex, max=-0.02)  # not yet aligned in front of the hole: stay (no retreat), correct sideways first
    hold_x = torch.where(ex < -PRE - 0.01, torch.full_like(ex, -PRE), hold_x)
    xt = torch.where(ok & ~low, torch.zeros_like(ex), torch.where(bad | low, torch.full_like(ex, -PRE), hold_x))
    want = gp + xt[:, None] * gx
    want = want - LAT_GAIN * lat_v * (~low)[:, None].float()  # extra lateral gain against the controller's steady sag (trace: ~1 mm)
    # hand target: wanted charger pose composed with the current charger->hand offset
    off_local = _qrot(_qconj(cq), tp - cp)
    tcp_want = want + _qrot(gq, off_local)
    d_h = tcp_want - tp
    lift = low & (tp[:, 2] < gp[:, 2])
    up = torch.zeros_like(d_h)
    up[:, 2] = 0.04
    # first lift (keeps clear of the table and the receptacle's front), then move
    d_h = torch.where(lift[:, None], up + 0.3 * torch.cat([d_h[:, :2], torch.zeros_like(d_h[:, :1])], 1), d_h)
    dist = torch.linalg.norm(d_h, dim=1)
    hstep = torch.clamp(0.7 * dist, 0.002, 0.03)
    hstep = torch.where(ok & ~low & (ex > -PRE + 0.005), torch.clamp(0.7 * dist, 0.001, 0.006), hstep)
    d_h = _limit(d_h, hstep)
    rot_h = rot_h * torch.clamp(0.1 / ang.clamp(min=1e-9), max=1.0)[:, None]

    d = torch.where(held[:, None], d_h, d_g)
    rot = torch.where(held[:, None], rot_h, rot_g)
    grip = torch.where(held, -one, grip)
    u._dbg = dict(held=held.float(), ex=ex, lat=lat, ang=ang, ok=ok.float(), fw=fw, cz=cp[:, 2], dxy=dxy, tz=tp[:, 2] - gpt[:, 2],
                  rg=torch.linalg.norm(rot_g, dim=1), near=near.float())
    return _pose_action_rot(u, d, grip, rot)


EXPERTS = {"PlugCharger-v1": plug_charger}
CONTROL = {"PlugCharger-v1": "pd_ee_delta_pose"}
