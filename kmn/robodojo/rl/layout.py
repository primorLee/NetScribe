"""Pure-torch pieces of the GPU-parallel tasks (no Isaac imports, CPU-tested): random object placement inside a
task config's ranges (also on one half of the table, or at most some distance from an anchor), rotations about z,
yaw alignment of two orientations, and the policy-action mapping to RoboDojo joint actions (with one arm idle)."""

import torch

from kmn.robodojo.rl.success import quat2mat


def quat_mul(a, b):
    """Hamilton product of wxyz quaternions, batched."""
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def yaw_quat(yaw, base=(1.0, 0.0, 0.0, 0.0)):
    """Rotation about world z by yaw (radians, (n,)) applied after the base orientation, (n, 4) wxyz."""
    h = yaw / 2
    z = torch.zeros_like(h)
    q = torch.stack([torch.cos(h), z, z, torch.sin(h)], -1)
    return quat_mul(q, torch.as_tensor(base, dtype=q.dtype, device=q.device).expand_as(q))


def sample_positions(n, k, x_ranges, y_ranges, min_sep, device="cpu", tries=64):
    """(n, k, 2) random positions: object j uniform in one of x_ranges[j]'s intervals (picked uniformly) times
    y_ranges[j], all pairwise distances >= min_sep (a number or a (k, k) matrix); per env the first of `tries`
    candidate sets that satisfies it, else the first set. x_ranges[j]: (lo, hi) or a list of such intervals."""
    xs, ys = [], []
    for j in range(k):
        iv = x_ranges[j] if isinstance(x_ranges[j][0], (list, tuple)) else [x_ranges[j]]
        iv = torch.tensor(iv, dtype=torch.float32, device=device)
        pick = iv[torch.randint(len(iv), (n, tries), device=device)]
        xs.append(pick[..., 0] + (pick[..., 1] - pick[..., 0]) * torch.rand(n, tries, device=device))
        lo, hi = y_ranges[j]
        ys.append(lo + (hi - lo) * torch.rand(n, tries, device=device))
    cand = torch.stack([torch.stack(xs, -1), torch.stack(ys, -1)], -1)  # (n, tries, k, 2)
    sep = torch.as_tensor(min_sep, dtype=torch.float32, device=device)
    if sep.dim() == 0:
        sep = sep.expand(k, k)
    d = (cand[:, :, :, None, :] - cand[:, :, None, :, :]).norm(dim=-1) + torch.eye(k, device=device) * 1e3
    ok = (d >= sep).flatten(2).all(-1)
    first = torch.where(ok.any(1), ok.float().argmax(1), torch.zeros(n, dtype=torch.long, device=device))
    return cand[torch.arange(n, device=device), first]


def same_half_positions(n, left, x_halves, y_ranges, min_sep, device="cpu"):
    """(n, k, 2) positions as sample_positions, with the k objects of an env all on one half of the table: left (n,)
    bool picks the half per env (True: x_halves[j][0], False: x_halves[j][1]), x_halves[j] = (interval, interval)."""
    xy = torch.empty(n, len(x_halves), 2, device=device)
    for flag, half in ((True, 0), (False, 1)):
        ids = (left == flag).nonzero(as_tuple=True)[0]
        if len(ids):
            xy[ids] = sample_positions(len(ids), len(x_halves), [h[half] for h in x_halves], y_ranges, min_sep, device)
    return xy


def pull_toward(p, anchor, min_dist, max_dist):
    """(n, 2) points p moved along the line to `anchor` (n, 2) until their distance is min(current, d) with d uniform in
    [min_dist, max_dist]: far points end up at most max_dist away, near points stay (a curriculum on start distance)."""
    d = p - anchor
    dist = d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    target = min_dist + (max_dist - min_dist) * torch.rand(len(p), 1, device=p.device)
    return anchor + d / dist * torch.minimum(dist, target)


def x_axis_misalignment(qa, qb):
    """Angle (rad, 0..pi/2) between the x axes of the orientations qa and qb (wxyz, batched) projected on the table;
    the two opposite directions count as aligned."""
    xa = quat2mat(qa.double())[:, :2, 0]
    xb = quat2mat(qb.double())[:, :2, 0]
    cos = (xa * xb).sum(-1).abs() / (xa.norm(dim=-1) * xb.norm(dim=-1)).clamp(min=1e-6)
    return torch.acos(cos.clamp(0, 1)).float()


def mask_idle_arm(actions, left_active):
    """Policy actions (n, 14) with the arm that is not active replaced by hold (0) and an open gripper (+1)."""
    idle = torch.zeros_like(actions)
    idle[:, 6] = 1.0
    idle[:, 13] = 1.0
    use_left = left_active[:, None]
    return torch.cat([torch.where(use_left, actions[:, :7], idle[:, :7]),
                      torch.where(~use_left, actions[:, 7:], idle[:, 7:])], 1)


def point_jacobian(jac, offset):
    """Jacobian (n, 6, k) of the link origin (rows 0-2 linear, 3-5 angular velocity, one frame) -> Jacobian of the point at
    `offset` (n, 3) from the origin in that frame: v_point = v_origin + w x offset = v_origin - skew(offset) w."""
    x, y, z = offset.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(-1, 3, 3)
    return torch.cat([jac[:, :3] - skew @ jac[:, 3:], jac[:, 3:]], 1)


def damped_least_squares(jac, twist, damping=0.05):
    """Joint deltas dq (n, k) with jac (n, 6, k) @ dq ~ twist (n, 6): dq = J^T (J J^T + damping^2 I)^-1 twist."""
    eye = torch.eye(jac.shape[1], device=jac.device, dtype=jac.dtype)
    jt = jac.transpose(1, 2)
    return (jt @ torch.linalg.solve(jac @ jt + damping ** 2 * eye, twist[..., None]))[..., 0]


def to_joint_actions(hold, actions, scale):
    """Policy actions (n, 14) in [-1, 1] -> RoboDojo joint actions: arm joints move by up to `scale` rad from the
    current joints (hold, as hold actions), gripper openings are (a + 1) / 2."""
    a = actions.clamp(-1, 1).to(hold.dtype)
    out = hold.clone()
    for j in (0, 7):
        out[:, j:j + 6] = hold[:, j:j + 6] + scale * a[:, j:j + 6]
        out[:, j + 6] = (a[:, j + 6] + 1) / 2
    return out


def clamp_norm(v, max_norm):
    """Vectors (..., k) scaled down to a norm of at most max_norm (direction kept)."""
    n = v.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return v * (max_norm / n).clamp(max=1.0)


def frame_from_axes(x, y):
    """Rotation matrices (n, 3, 3) with columns x, the part of y orthogonal to x, and x cross that (both normalised)."""
    x = x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    y = y - (y * x).sum(-1, keepdim=True) * x
    y = y / y.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], -1)


def matrix_to_quat(r):
    """wxyz unit quaternions (n, 4), w >= 0, of rotation matrices (n, 3, 3); inverse of success.quat2mat (Shepperd's
    method: of the four candidate formulas the one with the largest pivot is used)."""
    m00, m11, m22 = r[:, 0, 0], r[:, 1, 1], r[:, 2, 2]
    tr = m00 + m11 + m22
    piv = torch.stack([tr, m00, m11, m22], -1).argmax(-1)
    d21, d02, d10 = r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]
    s01, s02, s12 = r[:, 0, 1] + r[:, 1, 0], r[:, 0, 2] + r[:, 2, 0], r[:, 1, 2] + r[:, 2, 1]
    w = torch.sqrt((1 + tr).clamp(min=1e-12)) / 2
    x = torch.sqrt((1 + m00 - m11 - m22).clamp(min=1e-12)) / 2
    y = torch.sqrt((1 - m00 + m11 - m22).clamp(min=1e-12)) / 2
    z = torch.sqrt((1 - m00 - m11 + m22).clamp(min=1e-12)) / 2
    cands = torch.stack([torch.stack([w, d21 / (4 * w), d02 / (4 * w), d10 / (4 * w)], -1),
                         torch.stack([d21 / (4 * x), x, s01 / (4 * x), s02 / (4 * x)], -1),
                         torch.stack([d02 / (4 * y), s01 / (4 * y), y, s12 / (4 * y)], -1),
                         torch.stack([d10 / (4 * z), s02 / (4 * z), s12 / (4 * z), z], -1)], 1)
    q = cands[torch.arange(len(r), device=r.device), piv]
    q = q / q.norm(dim=-1, keepdim=True)
    return torch.where(q[:, :1] < 0, -q, q)


def rotvec_from_matrix(r):
    """Axis-angle vectors (n, 3), angle in [0, pi], of rotation matrices (n, 3, 3)."""
    q = matrix_to_quat(r)
    v = q[:, 1:]
    s = v.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(s, q[:, :1])
    return torch.where(s > 1e-9, v / s.clamp(min=1e-12) * angle, 2 * v)


def horizontal(v):
    """Vectors (n, 3) projected on the table plane (z = 0) and normalised."""
    h = torch.cat([v[:, :2], torch.zeros_like(v[:, :1])], 1)
    return h / h.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def posture_least_squares(jac, twist, weights, bias, damping=0.05):
    """Joint deltas dq (n, k) minimising |jac dq - twist|^2 + damping^2 |dq|^2 + sum_i weights_i (dq_i - bias_i)^2: damped
    least squares with a weak pull of chosen joints towards bias (e.g. a gain times preferred minus current joints). Where
    jac is well conditioned the twist wins; near a singularity the posture term picks the branch."""
    jt = jac.transpose(1, 2)
    a = jt @ jac + torch.diag_embed(damping ** 2 + weights)
    return torch.linalg.solve(a, (jt @ twist[..., None])[..., 0] + weights * bias)
