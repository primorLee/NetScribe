"""AssemblingKits-v1: pick the loose shape lying on the kit and drop it into its own slot.

Success: the shape's xy within 2 cm of the slot, its yaw within 4 deg of the slot's (modulo the
shape's rotational symmetry) and its origin below z = 3 mm (seated in the slot).

The grasp is planned once per env from the shape's collision mesh (in the shape's frame): among
closing directions and lateral offsets, the strip under the finger pads with the smallest
width that the open gripper still spans, near the shape's centre. Every step the teacher then
reaches that grasp (top-down, pads just below the top face), and once the shape is held drives
the shape pose (grasp transform re-measured every step): up to a carry height, over the slot
with the slot's yaw (the nearest symmetric copy), down until the shape hovers just above the
slot, release so it drops in; if it is left on the rim, press it down with the closed gripper.
"""

import math

import numpy as np
import torch
from sapien import physx

from mani_skill.utils.geometry.rotation_conversions import axis_angle_to_matrix
from mani_skill.utils.geometry.trimesh_utils import get_component_meshes, merge_meshes

from kmn.teachers.common import full, gripper_width, mat, pose_action, rot_angle, topdown_grasp_R


def _yaw(R):
    return torch.atan2(R[:, 1, 0], R[:, 0, 0])


def _rz(angle):
    axis = torch.zeros(angle.shape[0], 3, device=angle.device)
    axis[:, 2] = 1.0
    return axis_angle_to_matrix(axis * angle[:, None])


def _wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def plan_grasp(points, pad=0.008, max_width=0.068):
    """points [M, 3] in the shape frame -> (grasp xy, closing direction xy, width, z_min, z_max)."""
    xy = points[:, :2]
    c = xy.mean(0)
    best = None
    for th in np.linspace(0.0, np.pi, 24, endpoint=False):
        d = np.array([np.cos(th), np.sin(th)])
        e = np.array([-d[1], d[0]])
        pd, pe = (xy - c) @ d, (xy - c) @ e
        for s in np.linspace(-0.02, 0.02, 9):
            m = np.abs(pe - s) < pad
            if m.sum() < 8:
                continue
            lo, hi = pd[m].min(), pd[m].max()
            w = hi - lo
            if w > max_width:
                continue
            score = w + 0.5 * abs(s)
            if best is None or score < best[0]:
                best = (score, c + d * (lo + hi) / 2 + e * s, d, w)
    if best is None:  # nothing fits: grasp across the centre along the narrowest direction
        best = (0.0, c, np.array([1.0, 0.0]), max_width)
    return best[1], best[2], best[3], points[:, 2].min(), points[:, 2].max()


class AssemblingKitsTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.01, grasp_depth=0.006, carry_clear=0.03,
                 hover=0.004, xy_tol=0.002, yaw_tol=0.03):
        self.u = env.unwrapped
        self.fast, self.slow = fast_step, slow_step
        self.carry_clear, self.hover, self.xy_tol, self.yaw_tol = carry_clear, hover, xy_tol, yaw_tol
        dev = self.u.device
        g, d, w, z0, z1 = [], [], [], [], []
        rng = np.random.default_rng(0)
        for ent in self.u.obj._objs:
            meshes = [merge_meshes(get_component_meshes(c)) for c in ent.components
                      if isinstance(c, physx.PhysxRigidBaseComponent)]
            mesh = merge_meshes([m for m in meshes if m is not None])
            pts = np.concatenate([mesh.vertices, mesh.sample(3000, seed=int(rng.integers(1 << 30)))]) \
                if hasattr(mesh, "sample") else mesh.vertices
            gi, di, wi, lo, hi = plan_grasp(np.asarray(pts))
            g.append(gi), d.append(di), w.append(wi), z0.append(lo), z1.append(hi)
        t = lambda x: torch.tensor(np.array(x), dtype=torch.float32, device=dev)  # noqa: E731
        self.g_local = torch.cat([t(g), torch.zeros(len(g), 1, device=dev)], dim=-1)
        self.g_local[:, 2] = t(z1) - min(grasp_depth, 0.6) * 0 - grasp_depth
        self.d_local = torch.cat([t(d), torch.zeros(len(d), 1, device=dev)], dim=-1)
        self.width, self.z_min, self.z_max = t(w), t(z0), t(z1)
        self.sym = self.u.symmetry[self.u.object_ids].to(dev).float()

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        ob = u.obj.pose
        Ro = mat(ob.q)
        dev = tcp_p.device
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        width = gripper_width(u)
        one = full(width, 1.0)

        # ---- reach: top-down grasp across the planned strip ----
        grasp_p = ob.p + (Ro @ self.g_local[:, :, None])[:, :, 0]
        grasp_R = topdown_grasp_R([(Ro @ self.d_local[:, :, None])[:, :, 0]], tcp_R)
        g_err = grasp_p - tcp_p
        g_rot = rot_angle(grasp_R @ tcp_R.transpose(-1, -2))
        at_grasp = (g_err.norm(dim=-1) < 0.006) & (g_rot < 0.08)
        over = (g_err[:, :2].norm(dim=-1) < 0.005) & (g_rot < 0.1)
        missed = (width < 0.004) & at_grasp
        reach_p = torch.where(over[:, None], grasp_p, grasp_p + 0.06 * up)
        reach_step = torch.where(over, full(width, self.slow), full(width, self.fast))[:, None]
        a_reach = pose_action(reach_p, grasp_R, tcp_p, tcp_R, reach_step, shortest_arc=True)
        grip_reach = torch.where(at_grasp & ~missed, -one, one)

        # ---- held: carry the shape over its slot with the slot's yaw, lower, hover ----
        yaw = _yaw(Ro)
        sym = self.sym
        period = torch.where(sym > 0, sym, full(sym, 2 * math.pi))
        dyaw = torch.remainder(u.goal_rot - yaw + period / 2, period) - period / 2
        yaw_t = yaw + dyaw
        e_xy = (u.goal_pos - ob.p)[:, :2].norm(dim=-1)
        aligned = (e_xy < self.xy_tol) & (dyaw.abs() < self.yaw_tol)
        near = (e_xy < 0.01) & (dyaw.abs() < 0.1)
        bottom = ob.p[:, 2] + self.z_min
        slot_top = u.goal_pos[:, 2] + self.z_max  # shape seated: its top flush with the kit
        carry_z = slot_top + self.carry_clear - self.z_min
        hover_z = slot_top + self.hover - self.z_min
        z_t = torch.where(aligned | near & (bottom < slot_top + 0.01), hover_z, carry_z)
        low = bottom < slot_top + self.carry_clear - 0.01
        far = e_xy > 0.01
        lift = low & far  # lift straight up before moving sideways
        ob_t = torch.stack([u.goal_pos[:, 0], u.goal_pos[:, 1], z_t], dim=-1)
        ob_t = torch.where(lift[:, None], torch.stack([ob.p[:, 0], ob.p[:, 1], carry_z], dim=-1), ob_t)
        R_t = _rz(yaw_t)
        rel = ob.inv() * tcp
        tcp_t_R = R_t @ mat(rel.q)
        tcp_t_p = ob_t + (R_t @ rel.p[:, :, None])[:, :, 0]
        step = torch.where(near, full(width, self.slow), full(width, self.fast))[:, None]
        gain = torch.where(near, full(width, 2.0), one)[:, None]
        a_carry = pose_action(tcp_t_p, tcp_t_R, tcp_p, tcp_R, step, gain=gain, shortest_arc=True)
        release = aligned & ((ob.p[:, 2] - hover_z).abs() < 0.003)

        # ---- not held, shape over its slot: press it down / back off ----
        over_slot = (e_xy < 0.008) & (dyaw.abs() < 0.08) & (bottom < slot_top + 0.006)
        seated = over_slot & (ob.p[:, 2] < 0.003)
        top_p = ob.p + self.z_max[:, None] * up
        press_p = torch.where(((tcp_p - top_p)[:, :2].norm(dim=-1) < 0.01)[:, None], top_p - 0.01 * up,
                              top_p + 0.03 * up)
        opened = width > 0.07
        a_press = pose_action(press_p, tcp_R, tcp_p, tcp_R, full(width, self.slow)[:, None])
        a_back = pose_action(tcp_p + 0.05 * up, tcp_R, tcp_p, tcp_R, full(width, self.fast)[:, None])

        held = u.agent.is_grasping(u.obj, max_angle=85) | (
            (width > 0.004) & (width < self.width + 0.004) & (g_err.norm(dim=-1) < 0.02))
        held = held & ~release
        self.dbg = dict(e_xy=e_xy, dyaw=dyaw, z=ob.p[:, 2], bottom=bottom, width=width, held=held,
                        aligned=aligned, release=release, over_slot=over_slot, g_err=g_err.norm(dim=-1))
        arm = torch.where(held[:, None], a_carry, a_reach)
        grip = torch.where(held, -one, grip_reach)
        arm = torch.where((release | over_slot & ~held & ~opened)[:, None], torch.zeros_like(arm), arm)
        grip = torch.where(release | over_slot & ~opened & ~held, one, grip)
        arm = torch.where((over_slot & ~held & opened)[:, None], torch.where(seated[:, None], a_back, a_press), arm)
        grip = torch.where(over_slot & ~held & opened & ~seated, -one, grip)
        return torch.cat([arm, grip[:, None]], dim=-1)
