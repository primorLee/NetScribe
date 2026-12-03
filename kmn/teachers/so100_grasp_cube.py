"""SO100GraspCube-v1 (5-DoF SO100 arm, joint-space control only): grasp the 2.2-2.8 cm cube lying on the
table and bring the arm back to its rest pose holding it. Success needs the cube grasped (both jaws pressing
it), lifted (centre >= half size + 1 mm) and the controller's *target* arm joints within 0.2 (L2 norm) of
rest_qpos[:5] = [0, 0, 0, pi/2, pi/2] (at rest the jaws point straight down about 9 cm above the table).

The arm is planar: shoulder_lift, elbow_flex and wrist_flex turn about parallel horizontal axes in the vertical
plane through the (vertical) shoulder_pan axis, and wrist_roll turns the jaws about the approach axis. The
teacher plans the grasp in Cartesian space and converts it to joint targets with closed-form IK (pan angle,
two-link solution for the wrist_flex axis, wrist pitch from the approach tilt, roll), batched over envs:
- approach: in the arm plane, tilted outward from vertical by the smallest tilt (0-80 deg, 5 deg grid) at which
  the grasp and a pre-grasp h_pre further back along the approach are both reachable inside the joint limits
  (near cubes are grasped top-down, far ones from up to ~50 deg; the arm cannot reach them top-down);
- closing axis: wrist_roll aligns the jaws as well as the tilt allows with one of the cube's horizontal face
  normals, choosing the solution nearest the rest roll pi/2;
- grasp point: the fixed jaw's inner face side_clear outside the cube's extent along the closing axis (larger than
  the half size when the jaws cannot align with the cube's yaw; the moving jaw then pushes the cube onto the fixed
  jaw), the cube as deep in the jaws as the table allows (jaw ends tip_clear above it).

Gripper: the gap between the jaws is narrowest ~1 cm from their ends and the moving jaw's PD (stiffness 1e3, 100 Nm
limit) saturates for any target more than 0.1 rad past contact, which wedges the cube out of the jaw tips. So the
gripper closes to g_close = -0.85, just past contact for these cube sizes (-0.825...-0.875 all succeed; -0.8
misses the small cubes, -0.9 drops some, -1.1 almost all).

Stage from the state: not grasped -> rate-limited joint move to the pre-grasp until the grasp point is on the
approach line, then slide down the line (IK of a point desc_step further along it) to the grasp; at the grasp
(tolerances per jaw axis) close the gripper; held (is_grasping, or the cube lifted between the partly closed jaws,
since is_grasping flickers while carrying) -> rate-limited joint move to rest_qpos with the gripper closed, which
lifts the cube. A cube that slips out is re-grasped: the jaws open again once they no longer hold it.

Action layout: dims 0-4 arm joints, dim 5 gripper (0 open, negative closes). In pd_joint_pos the action is the
absolute joint target (radians, not [-1, 1]); in pd_joint_target_delta_pos / pd_joint_delta_pos the same
targets are sent as normalized deltas from the current target / current qpos (+-0.05 rad arm, +-0.2 gripper).
"""

import math

import torch

from kmn.teachers.common import mat

# SO100 geometry from mani_skill/assets/robots/so100/so100.urdf. Frame A = robot root turned +90 deg about z
# (the world frame in this task): the pan axis is vertical through (PAN_X, 0); arm-plane coordinates are u (away
# from the pan axis), v (height above PAN_Z) and X (out of the plane).
PAN_X, PAN_Z = 0.0452, 0.0165
SH_U, SH_V = 0.0306, 0.1025                                      # shoulder_lift axis
L1, A1 = math.hypot(0.11257, 0.028), math.atan2(0.028, 0.11257)  # shoulder_lift -> elbow_flex
L2, A2 = math.hypot(0.0052, 0.1349), math.atan2(0.1349, 0.0052)  # elbow_flex -> wrist_flex
WR = 0.0601                                                      # wrist_flex axis -> Fixed_Jaw origin
JAW_END = 0.1064   # Fixed_Jaw frame: jaws end at y = -JAW_END (approach -y, closing +x towards the fixed jaw)
JAW_FACE = 0.0095  # x of the fixed jaw's inner face near its end
Q_LIM = (2.0, 1.5708, 1.5708, 1.8, math.pi)
REST = (0.0, 0.0, 0.0, math.pi / 2, math.pi / 2)
TILTS = torch.deg2rad(torch.arange(0.0, 81.0, 5.0))


def _rz90(R):
    """Rz(+90 deg) @ R for [N, 3, 3]."""
    return torch.stack([-R[:, 1], R[:, 0], R[:, 2]], 1)


def _wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def planar_ik(P, theta, q4, gx, gy):
    """Joints (pan, lift, elbow, wrist_flex) that put the Fixed_Jaw point (gx, gy, 0) at P (frame A) with the
    approach (-y of Fixed_Jaw) tilted outward from straight down by theta in the arm plane and wrist_roll q4.
    Shapes broadcast ([N, K] scalars, [N, K, 3] points). Also returns cos of the elbow angle (> 1: unreachable)."""
    Q3 = -theta
    X, Y, Z = -gx * torch.sin(q4), gy, -gx * torch.cos(q4)       # grasp point in the rotated wrist frame
    ug = Y * torch.sin(Q3) + Z * torch.cos(Q3)
    vg = Y * torch.cos(Q3) - Z * torch.sin(Q3)
    uf, vf = -WR * torch.sin(Q3), -WR * torch.cos(Q3)
    dx, dy = P[..., 0] - PAN_X, P[..., 1]
    uP = (dx * dx + dy * dy - X * X).clamp_min(1e-8).sqrt()
    q0 = _wrap(torch.atan2(X, uP) - torch.atan2(dy, dx))
    Du = uP - ug - uf - SH_U
    Dv = P[..., 2] - PAN_Z - vg - vf - SH_V
    c2 = (Du * Du + Dv * Dv - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    delta = torch.acos(c2.clamp(-1.0, 1.0))
    phi1 = torch.atan2(Du, Dv) - torch.atan2(L2 * torch.sin(delta), L1 + L2 * torch.cos(delta))
    q1 = phi1 - A1
    q2 = delta - A2 + A1
    q3 = math.pi / 2 - theta - q1 - q2
    return torch.stack([q0, q1, q2, q3], -1), c2


def toward(q, target, max_step):
    """Joint-space step from q toward target, scaled so that no joint moves more than max_step ([N, 1])."""
    d = target - q
    m = d.abs().amax(-1, keepdim=True).clamp_min(1e-9)
    return q + d * torch.clamp(max_step / m, max=1.0)


class SO100GraspCubeTeacher:
    def __init__(self, env, fast_step=0.25, rest_step=0.25, desc_step=0.02, h_pre=0.04, tip_clear=0.006,
                 side_clear=0.003, g_open=0.0, g_close=-0.85, line_tol=0.012, grasp_tol=0.006, max_c2=0.98,
                 min_depth=0.0, align_tilt_max=90.0):
        self.u = env.unwrapped
        self.fast, self.rest_step, self.desc = fast_step, rest_step, desc_step
        self.h_pre, self.tip_clear, self.side_clear = h_pre, tip_clear, side_clear
        self.g_open, self.g_close = g_open, g_close
        self.line_tol, self.grasp_tol, self.max_c2 = line_tol, grasp_tol, max_c2
        self.min_depth, self.align_tilt_max = min_depth, math.radians(align_tilt_max)

    def _depth(self, hs, th):
        """Fixed_Jaw y of the cube centre: as deep in the jaws as the table allows (jaw ends tip_clear above it)."""
        d = ((hs[:, None] - self.tip_clear) / torch.cos(th)).clamp(min=self.min_depth, max=0.02)
        return -(JAW_END - d)

    def _plan(self, Pc, n1, n2, hs):
        """Per env: smallest feasible approach tilt, the matching roll, approach direction, joint targets of the grasp
        and the pre-grasp, and the grasp point (gx, gy) in the Fixed_Jaw frame."""
        dev = Pc.device
        N, K = Pc.shape[0], len(TILTS)
        th = TILTS.to(dev)[None].expand(N, K)
        gy = self._depth(hs, th)
        psi = torch.atan2(Pc[:, 1], Pc[:, 0] - PAN_X)
        f = torch.stack([torch.cos(psi), torch.sin(psi), torch.zeros_like(psi)], -1)
        s = torch.stack([-torch.sin(psi), torch.cos(psi), torch.zeros_like(psi)], -1)
        # closing axis c = -sin(q4) s - cos(q4) cos(th) f - cos(q4) sin(th) z: best |c.n| at atan2(s.n, cos(th) f.n)
        cands = []
        for n in (n1, n2):
            base = torch.atan2((s * n).sum(-1)[:, None].expand(N, K), torch.cos(th) * (f * n).sum(-1)[:, None])
            cands += [_wrap(base), _wrap(base + math.pi)]
        cands = torch.stack(cands, -1)
        q4 = cands.gather(-1, _wrap(cands - math.pi / 2).abs().argmin(-1, keepdim=True))[..., 0]
        q4 = torch.where(th > self.align_tilt_max, torch.full_like(q4, math.pi / 2), q4)  # steep: jaws vertical
        z = torch.tensor([0.0, 0.0, 1.0], device=dev)
        a = torch.sin(th)[..., None] * f[:, None] - torch.cos(th)[..., None] * z
        # the fixed jaw's inner face side_clear outside the cube's extent along the closing axis (a cube the jaws
        # cannot fully align with sticks out further than its half size)
        c = (-torch.sin(q4)[..., None] * s[:, None] - (torch.cos(q4) * torch.cos(th))[..., None] * f[:, None]
             - (torch.cos(q4) * torch.sin(th))[..., None] * z)
        ext = hs[:, None] * ((c * n1[:, None]).sum(-1).abs() + (c * n2[:, None]).sum(-1).abs() + c[..., 2].abs())
        gx = JAW_FACE - ext - self.side_clear
        Pg = Pc[:, None].expand(N, K, 3)
        Pp = Pg - self.h_pre * a
        qg, cg = planar_ik(Pg, th, q4, gx, gy)
        qp, cp = planar_ik(Pp, th, q4, gx, gy)
        lim = torch.tensor(Q_LIM[:4], device=dev) - 0.03
        viol = ((cg - self.max_c2).clamp_min(0) + (cp - self.max_c2).clamp_min(0)
                + ((qg.abs() - lim).clamp_min(0) + (qp.abs() - lim).clamp_min(0)).sum(-1))
        k = (th + 100.0 * (viol > 0).float() + viol).argmin(-1, keepdim=True)  # none feasible: least violation
        pick = lambda x: x.gather(1, k[..., None].expand(N, 1, x.shape[-1]))[:, 0] if x.dim() == 3 else x.gather(1, k)[:, 0]
        return pick(th), pick(q4), pick(a), pick(qg), pick(qp), pick(gx), pick(gy)

    @torch.no_grad()
    def act(self):
        u = self.u
        robot = u.agent.robot
        dev = u.device
        root = robot.pose
        RA = _rz90(mat(root.q).transpose(1, 2))
        to_A = lambda p: (RA @ (p - root.p)[..., None])[..., 0]
        qpos = robot.get_qpos()
        q, g = qpos[:, :5], qpos[:, 5]
        N = qpos.shape[0]
        hs = u.cube_half_sizes.to(dev).expand(N)
        C = u.cube.pose
        Pc = to_A(C.p)
        RC = RA @ mat(C.q)
        # the cube's two horizontal axes (a knocked-over cube has its x or y axis vertical)
        vert = RC[:, 2, :].abs().argmax(-1)
        n1 = torch.where((vert == 0)[:, None], RC[:, :, 1], RC[:, :, 0])
        n2 = torch.where((vert == 2)[:, None], RC[:, :, 1], RC[:, :, 2])
        flat = torch.tensor([1.0, 1.0, 0.0], device=dev)
        n1 = n1 * flat / (n1 * flat).norm(dim=-1, keepdim=True).clamp_min(1e-6)
        n2 = n2 * flat / (n2 * flat).norm(dim=-1, keepdim=True).clamp_min(1e-6)
        th, q4, a, qg, qp, gx, gy = self._plan(Pc, n1, n2, hs)

        # current jaws and grasp point
        FJ = u.agent.finger1_link.pose
        Rf = RA @ mat(FJ.q)
        G = torch.stack([gx, gy, torch.zeros_like(gx)], -1)
        P_act = to_A(FJ.p) + (Rf @ G[..., None])[..., 0]
        e = P_act - Pc
        along = (e * a).sum(-1)
        perp = (e - along[:, None] * a).norm(dim=-1)
        app_err = torch.arccos((-Rf[:, :, 1] * a).sum(-1).clamp(-1.0, 1.0))
        roll_err = _wrap(q[:, 4] - q4).abs()
        oriented = (app_err < 0.15) & (roll_err < 0.2)
        on_line = oriented & (perp < self.line_tol)
        # grasp-point error in the jaw frame: x closing (+ = cube farther from the fixed jaw, fine: the moving jaw
        # slides it over), y along the jaws (+ = cube not as deep as planned), z along the 1 cm wide hinge axis
        ex, ey, ez = ((Rf.transpose(1, 2) @ e[..., None])[..., 0]).unbind(-1)
        at_grasp = (oriented & (ex > -self.grasp_tol) & (ex < 2 * self.grasp_tol) & (ey > -self.grasp_tol)
                    & (ey < 2 * self.grasp_tol) & (ez.abs() < self.grasp_tol))

        # ---- reach: joint move to the pre-grasp, then down the approach line ----
        P_car = Pc + (along + self.desc).clamp(max=0.0)[:, None] * a
        qc, _ = planar_ik(P_car, th, q4, gx, gy)
        q_line = torch.cat([qc, q4[:, None]], -1)
        q_pre = torch.cat([qp, q4[:, None]], -1)
        fast = torch.full_like(g[:, None], self.fast)
        arm_reach = torch.where(on_line[:, None], q_line, toward(q, q_pre, fast))

        # ---- grasp state ----
        # (is_grasping flickers while carrying: a cube between the partly closed jaws and off the table is held)
        grasped = u.agent.is_grasping(u.cube)
        closing = g < self.g_open - 0.15
        in_jaws = closing & (e.norm(dim=-1) < 0.02) & (g > self.g_close - 0.08)
        z_lift = C.p[:, 2] - hs
        carry = grasped | (in_jaws & (z_lift > 0.003))
        hold_still = in_jaws & ~carry

        # ---- held: back to the rest pose ----
        rest = torch.tensor(REST, device=dev).expand(N, 5)
        arm_rest = toward(q, rest, torch.full_like(fast, self.rest_step))
        arm = torch.where(carry[:, None], arm_rest,
                          torch.where(hold_still[:, None], torch.cat([qg, q4[:, None]], -1), arm_reach))
        close = carry | in_jaws | at_grasp
        grip = torch.where(close, torch.full_like(g, self.g_close), torch.full_like(g, self.g_open))

        stage = torch.where(carry, 3, torch.where(close, 2, torch.where(on_line, 1, 0)))
        self.dbg = dict(stage=stage, tilt=torch.rad2deg(th), perp=perp, along=along, app=app_err, roll=roll_err,
                        g=g, grasped=grasped.int(),
                        z_lift=z_lift, d_rest=(u.agent.controller._target_qpos[:, :5] - rest).norm(dim=-1))
        return self._to_action(arm, grip, qpos)

    def _to_action(self, arm, grip, qpos):
        """Joint targets -> action in the env's control mode."""
        u = self.u
        mode = u.control_mode
        lim = torch.tensor(Q_LIM, device=qpos.device)
        if mode == "pd_joint_pos":
            return torch.cat([torch.maximum(torch.minimum(arm, lim[:5]), -lim[:5]), grip[:, None]], -1)
        ctrl = u.agent.controller
        base = ctrl._target_qpos if mode == "pd_joint_target_delta_pos" else qpos
        hi = torch.tensor(ctrl.config.upper, device=qpos.device, dtype=qpos.dtype)
        tgt = torch.cat([toward(base[:, :5], arm, torch.full_like(grip[:, None], float(hi[0]))), grip[:, None]], -1)
        return ((tgt - base) / hi).clamp(-1.0, 1.0)
