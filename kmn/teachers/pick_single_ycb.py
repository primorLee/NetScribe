"""PickSingleYCB-v1: pick a random YCB object (74 models, from a 1.7 cm die to a 27 cm toy airplane)
and hold it at a goal point. Success: the object's origin within 2.5 cm of the goal and the robot
static (joint speeds < 0.2); holding it there counts, nothing has to be released.

A third of the objects are wider than the 8 cm gripper at their centre (cups, bowl, mug, pitcher,
clamps, hammer, drill, spatula, ...), so a top-down grasp is searched at every step, from surface
points (with normals) sampled once per model from its collision mesh and placed at the current
object pose:
  1. height map (4 mm cells) of the object; candidates are 32 centres on it (mass centre and
     farthest-point samples of the footprint) x 12 closing directions 15 deg apart, starting from
     the object's most horizontal axis so that box faces are met square. A candidate is feasible
     when the material under the open fingers lies within +-3.8 cm, both finger columns are free
     down to the grasp height (2.5 cm below the local top, TCP at least 1.2 cm above the table)
     and the hand body clears everything above. Score: distance to the mass centre (lever arm),
     plus small terms for the distance to the hand and the wrist turn so the choice does not flip;
  2. the 5 best centres are checked exactly against the points in all 12 directions: the material
     in the finger band must be narrower than 7.5 cm, and its two contact patches must face out
     along the closing axis and sit mid-pad (a chord across a can or a box corner squeezes out);
     tight fits (> 6.2 cm) pay a penalty. The grasp closes on the middle of the material: across
     boxes and cans, on the rim of wide cups and bowls, on the handle of hammer, clamps, drill.
The wrist turns the shorter way to the closing axis unless that would run joint 7 into its limit.

Held (finger contact, or the closed fingers touching material between them), it lifts the object
until its bottom is 5 cm above the table, carries it at that height over the goal and moves its
origin onto the goal with the wrist unchanged.

Not solved: the 8.1 x 11 x 2 cm sponge (wider than the open gripper in every direction, too flat
to take from the side); the 7.6 cm cup 065-e and the 7.2 cm wide, 22 cm tall cracker box fail
often (tight fits that tip over); the marble bag tips over by itself and slips.

The geometry is cached per object model and re-read whenever the env reconfigures (a new merged
object actor); everything else is a function of the current state.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

from kmn.teachers.common import full, gripper_width, horizontal, mat, pose_action, rot_angle

N_PTS = 6144  # surface samples per object
N_CAND = 32  # grasp centres per object
N_DIR = 12  # closing directions, 15 deg apart, starting from the object's most horizontal axis
TOP_K = 5  # best height-map centres, checked exactly against the points in every direction
CELL, HALF = 0.004, 0.2  # height map: 4 mm cells, +-20 cm around the object origin
# height map (one cell lenient, the exact check decides): material within +-R_IN, open fingers sweep F_IN..F_OUT
R_IN, F_IN, F_OUT, F_B = 0.038, 0.042, 0.058, 0.008
W_MAX = 0.075  # widest material the open fingers (8 cm) take in the exact check
W_TIGHT, TIGHT = 0.062, 4.0  # wider grasps pay TIGHT m of score per m of width
ALIGN, ANTI = 0.9, 1.0  # contact patches should face out along the closing axis (mean cos) ...
OFF = 2.0  # ... and sit in the middle of the finger pad (penalty per m of offset)
HAND_A, HAND_B, HAND_UP = 0.1, 0.03, 0.045  # hand body half length / half width, its bottom above the TCP
TIP = 0.008  # fingertips below the TCP
DEPTH, Z_MIN = 0.025, 0.012  # TCP below the local top of the grasped part; lowest TCP height
CLEAR = 0.05  # carry height of the object's bottom above the table
Q7_MAX = 2.75  # keep the wrist joint this far inside its +-2.90 rad range

_MODELS = {}  # model id -> (surface points, their normals, grasp centre candidates, mass centre), object frame


def _surface(mesh, n, rng):
    t = mesh.triangles
    f = rng.choice(len(t), n, p=mesh.area_faces / mesh.area_faces.sum())
    r = rng.random((n, 2))
    r = np.where(r.sum(1, keepdims=True) > 1, 1 - r, r)
    t = t[f]
    return t[:, 0] + r[:, :1] * (t[:, 1] - t[:, 0]) + r[:, 1:] * (t[:, 2] - t[:, 0]), mesh.face_normals[f]


def _model(actor):
    key = actor.name.rsplit("-", 1)[0]
    if key not in _MODELS:
        pts, nrm = _surface(actor.get_first_collision_mesh(to_world_frame=False), N_PTS, np.random.default_rng(0))
        com = np.asarray(actor._bodies[0].cmass_local_pose.p, dtype=np.float64)
        # farthest-point samples of the footprint (the objects spawn upright in their own frame)
        d = ((pts[:, :2] - com[:2]) ** 2).sum(1)
        cand = [com]
        for _ in range(N_CAND - 1):
            far = int(d.argmax())
            cand.append(pts[far])
            d = np.minimum(d, ((pts[:, :2] - pts[far, :2]) ** 2).sum(1))
        f32 = lambda x: np.asarray(x, dtype=np.float32)  # noqa: E731
        _MODELS[key] = (f32(pts), f32(nrm), f32(np.stack(cand)), f32(com))
    return _MODELS[key]


def _grid(a, b):
    return torch.stack(torch.meshgrid(a, b, indexing="ij"), -1).reshape(-1, 2)


class PickSingleYCBTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.015):
        self.u = env.unwrapped
        self.fast, self.slow = fast_step, slow_step
        self._key = None
        dev = self.u.device
        b = torch.linspace(-F_B, F_B, 5)
        a_f = torch.linspace(F_IN, F_OUT, 5)
        inner = _grid(torch.linspace(-R_IN, R_IN, 19), b)
        fingers = _grid(torch.cat([-a_f, a_f]), b)
        hand = _grid(torch.linspace(-HAND_A, HAND_A, 11), torch.tensor([-HAND_B, 0.0, HAND_B]))
        self.sizes = [len(inner), len(fingers), len(hand)]
        self.ab = torch.cat([inner, fingers, hand]).to(dev)  # (S, 2): along / across the closing axis
        self.th = torch.arange(N_DIR, device=dev) * math.pi / N_DIR
        self.a_in = inner[:, 0].to(dev)

    def _geometry(self):
        u = self.u
        if self._key is u.obj:
            return
        pts, nrm, cand, com = zip(*[_model(o) for o in u._objs])
        t = lambda x: torch.tensor(np.stack(x), device=u.device)  # noqa: E731
        self.pts, self.nrm, self.cand, self.com = t(pts), t(nrm), t(cand), t(com)
        self._key = u.obj

    def _grasp(self, P, R, obj_p, tcp_p, tcp_R):
        """Best top-down grasp: centre xy, TCP height, closing axis (xy), material width, feasible."""
        n = P.shape[0]
        G = int(round(2 * HALF / CELL))
        org = obj_p[:, :2] - HALF
        ij = ((P[..., :2] - org[:, None]) / CELL).floor().long()
        inside = ((ij >= 0) & (ij < G)).all(-1)
        flat = torch.where(inside, ij[..., 0] * G + ij[..., 1], G * G)
        H = torch.zeros(n, G * G + 1, device=P.device).scatter_reduce_(1, flat, P[..., 2].clamp_min(0.0), "amax")
        H = H[:, :-1].view(n, 1, G, G)
        H = -F.max_pool2d(-F.max_pool2d(H, 3, 1, 1), 3, 1, 1)  # closing: fills holes between samples

        # closing axes: N_DIR directions starting from the object axis that is most horizontal, so
        # that box faces are met square whether the object stands or lies
        Rh = R[:, :2, :]
        ref = Rh[torch.arange(n, device=P.device), :, Rh.norm(dim=1).argmax(-1)]
        th = torch.atan2(ref[:, 1], ref[:, 0])[:, None] + self.th
        dirs = torch.stack([th.cos(), th.sin()], -1)  # (n, D, 2)
        ortho = torch.stack([-th.sin(), th.cos()], -1)
        off = self.ab[:, :1] * dirs[:, :, None] + self.ab[:, 1:] * ortho[:, :, None]  # (n, D, S, 2)

        C = obj_p[:, None] + self.cand @ R.transpose(-1, -2)  # (n, M, 3)
        xy = C[:, :, None, None, :2] + off[:, None]  # (n, M, D, S, 2)
        # grid_sample: last dim (x) indexes the second map axis (world y), align_corners=False
        g = (xy - org[:, None, None, None]) / (G * CELL) * 2.0 - 1.0
        h = F.grid_sample(H, g.flip(-1).view(n, -1, 1, 2), mode="nearest", align_corners=False).view(xy.shape[:-1])
        h_in, h_f, h_h = h.split(self.sizes, -1)
        top = h_in.max(-1).values
        gz = (top - DEPTH).clamp_min(Z_MIN)
        m = h_in > (gz - TIP + 0.002)[..., None]  # material within the finger span
        any_m = m.any(-1)
        ok = (top > 0.004) & any_m & (h_f.max(-1).values < gz - TIP) & (h_h.max(-1).values < gz + HAND_UP)
        lo = torch.where(m, self.a_in, torch.inf).min(-1).values
        hi = torch.where(m, self.a_in, -torch.inf).max(-1).values
        shift = torch.where(any_m, 0.5 * (lo + hi), 0.0)
        centre = C[:, :, None, :2] + shift[..., None] * dirs[:, None]  # (n, M, D, 2)

        com = obj_p + (R @ self.com[..., None])[..., 0]
        ty = horizontal(tcp_R[:, :, 1])[:, :2]
        turn = 1.0 - (dirs @ ty[..., None])[..., 0].abs()  # (n, D)
        # lever arm, plus distance from the hand and wrist turn so that the choice does not flip
        score = ((centre - com[:, None, None, :2]).norm(dim=-1) + 0.03 * turn[:, None] + 10.0 * (~ok)
                 + 0.15 * (centre - tcp_p[:, None, None, :2]).norm(dim=-1))

        # exact check of the best centres, in every direction, against the surface points: the
        # material in the finger band (above the fingertips, within the fingers' reach) must fit
        # between the open fingers; tight fits pay a penalty, so a wide cup is taken by its rim
        m_k = score.min(-1).values.topk(TOP_K, dim=-1, largest=False).indices  # (n, K) best centres
        k = torch.arange(n, device=P.device)[:, None]
        N = self.nrm @ R.transpose(-1, -2)
        side = (N[..., :2].norm(dim=-1) > 0.7)[:, None]  # surface facing sideways
        best = None
        for d in range(N_DIR):  # every direction at each of the best centres
            c = dirs[:, d][:, None]  # (n, 1, 2)
            cen, gz_i = centre[k, m_k, d], gz[k, m_k, d]  # (n, K, 2), (n, K)
            rel = P[:, None, :, :2] - cen[:, :, None]  # (n, K, P, 2)
            a = (rel * c[:, :, None]).sum(-1)
            b = rel[..., 1] * c[:, :, None, 0] - rel[..., 0] * c[:, :, None, 1]
            sel = (b.abs() < F_B + 0.002) & (a.abs() < F_OUT) & (P[:, None, :, 2] > (gz_i - TIP)[..., None])
            has = sel.any(-1)
            lo = torch.where(sel, a, torch.inf).min(-1).values
            hi = torch.where(sel, a, -torch.inf).max(-1).values
            # contact patches: side-facing points within 2 mm of either extreme; they must face out
            # along the closing axis and sit in the middle of the finger pad, not at its edge
            nc = (N[:, None, :, :2] * c[:, :, None]).sum(-1)
            near = [sel & side & (a > hi[..., None] - 0.002), sel & side & (a < lo[..., None] + 0.002)]
            cnt = [x.sum(-1).clamp_min(1) for x in near]
            align = torch.minimum((nc * near[0]).sum(-1) / cnt[0], (-nc * near[1]).sum(-1) / cnt[1])
            pad = torch.maximum(((b * near[0]).sum(-1) / cnt[0]).abs(), ((b * near[1]).sum(-1) / cnt[1]).abs())
            w = torch.where(has, hi - lo, 0.0)
            good = ok[k, m_k, d] & has & (w < W_MAX)
            s = (score[k, m_k, d] + TIGHT * (w - W_TIGHT).clamp_min(0.0) + ANTI * (ALIGN - align).clamp_min(0.0)
                 + OFF * pad + 10.0 * (~good))
            j = s.argmin(-1, keepdim=True)
            pick = lambda x: x.gather(1, j if x.dim() == 2 else j[..., None].expand(-1, -1, 2))[:, 0]  # noqa: E731
            cen = cen + torch.where(has, 0.5 * (lo + hi), 0.0)[..., None] * c
            cand = (pick(s), pick(cen), pick(gz_i), c[:, 0], pick(w), pick(good), pick(align))
            if best is None:
                best = cand
            else:
                better = cand[0] < best[0]
                best = tuple(torch.where(better.view(-1, *[1] * (x.dim() - 1)), x, y) for x, y in zip(cand, best))
        return best[1:]

    @torch.no_grad()
    def act(self):
        u = self.u
        self._geometry()
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        obj = u.obj.pose
        R = mat(obj.q)
        P = obj.p[:, None] + self.pts @ R.transpose(-1, -2)  # object surface points, world
        dev = tcp_p.device
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        width = gripper_width(u)
        one = full(width, 1.0)

        # ---- reach and grasp from the top ----
        centre, gz, c, mat_w, ok, align = self._grasp(P, R, obj.p, tcp_p, tcp_R)
        g = torch.cat([centre, gz[:, None]], -1)
        # closing sign: the smaller wrist turn, unless it would drive joint 7 (which turns the
        # pointing-down hand by minus its angle) past its limit; then the other way round
        ty = horizontal(tcp_R[:, :, 1])
        turn = torch.atan2(c[:, 1], c[:, 0]) - torch.atan2(ty[:, 1], ty[:, 0])
        turn = torch.remainder(turn + math.pi / 2, math.pi) - math.pi / 2  # (-90, 90] deg
        q7 = u.agent.robot.get_qpos()[:, 6]
        flip = (q7 - turn).abs() > Q7_MAX
        turn = torch.where(flip, turn - torch.sign(turn) * math.pi, turn)
        cc = torch.atan2(ty[:, 1], ty[:, 0]) + turn
        close_ax = torch.stack([cc.cos(), cc.sin(), torch.zeros_like(cc)], -1)
        approach = torch.zeros_like(close_ax)
        approach[:, 2] = -1.0
        grasp_R = torch.stack([torch.cross(close_ax, approach, dim=-1), close_ax, approach], dim=-1)
        g_err = g - tcp_p
        g_rot = rot_angle(grasp_R @ tcp_R.transpose(-1, -2))
        # tight objects need the centre and the wrist yaw more exactly before descending
        tol = ((0.08 - mat_w) / 2 - 0.001).clamp(0.002, 0.008)
        rot_tol = (tol * 12.0).clamp(0.04, 0.1)
        e_xy = g_err[:, :2].norm(dim=-1)
        over = (e_xy < tol) & (g_rot < rot_tol)
        hover = torch.maximum(gz + 0.06, P[..., 2].max(-1).values + 0.03)
        reach_p = torch.where(over[:, None], g, torch.cat([centre, hover[:, None]], -1))
        # low and off to the side (just lost the object): rise straight up before moving over
        rise = (e_xy > tol + 0.01) & (tcp_p[:, 2] < hover - 0.03)
        reach_p = torch.where(rise[:, None], torch.cat([tcp_p[:, :2], hover[:, None]], -1), reach_p)
        reach_step = torch.where(over, full(width, self.slow), full(width, self.fast))[:, None]
        a_reach = pose_action(reach_p, torch.where(rise[:, None, None], tcp_R, grasp_R), tcp_p, tcp_R, reach_step)

        # material between the fingers, in the TCP frame (x across the fingers, y closing, z down)
        loc = (P - tcp_p[:, None]) @ tcp_R
        between = (loc[..., 0].abs() < 0.012) & (loc[..., 1].abs() < width[:, None] / 2 + 0.004) \
            & (loc[..., 2] > -HAND_UP) & (loc[..., 2] < TIP + 0.002)
        n_btw = between.sum(-1)
        span = (torch.where(between, loc[..., 1], -1.0).max(-1).values
                - torch.where(between, loc[..., 1], 1.0).min(-1).values)
        at_grasp = (e_xy < tol) & (g_err[:, 2].abs() < 0.008) & (g_rot < 0.08)
        closing = (width < 0.077) & (n_btw >= 3) & (g_err[:, 2].abs() < 0.015)  # keep closing once it has begun
        missed = width < 0.004
        grip_reach = torch.where((at_grasp | closing) & ~missed, -one, one)
        a_reach = torch.where((closing & ~missed)[:, None], torch.zeros_like(a_reach), a_reach)  # hold still meanwhile

        # ---- held: lift clear of the table, carry over the goal, put the origin on the goal ----
        goal = u.goal_site.pose.p
        bottom = P[..., 2].min(-1).values
        dxy = (goal - obj.p)[:, :2].norm(dim=-1)
        far = dxy > 0.02
        low = bottom < CLEAR - 0.02
        lift_t = obj.p + (CLEAR - bottom)[:, None] * up
        via = goal.clone()
        via[:, 2] = torch.maximum(goal[:, 2], obj.p[:, 2] + CLEAR - bottom)
        O_t = torch.where(far[:, None], torch.where(low[:, None], lift_t, via), goal)
        near = (O_t - obj.p).norm(dim=-1) < 0.03
        step = torch.where(near, full(width, self.slow), full(width, self.fast))[:, None]
        a_move = pose_action(tcp_p + (O_t - obj.p), tcp_R, tcp_p, tcp_R, step)

        held = u.agent.is_grasping(u.obj, max_angle=85) | (
            (n_btw >= 3) & (width > 0.002) & (width < span + 0.006) & (width < 0.077))
        arm = torch.where(held[:, None], a_move, a_reach)
        grip = torch.where(held, -one, grip_reach)
        self.dbg = dict(held=held, ok=ok, align=align, e_xy=e_xy, e_z=g_err[:, 2], g_rot=g_rot, gz=gz, mat_w=mat_w,
                        width=width, n_btw=n_btw, d_goal=(goal - obj.p).norm(dim=-1), bottom=bottom,
                        upright=R[:, 2, 2], q7=q7)
        return torch.cat([arm, grip[:, None]], dim=-1)
