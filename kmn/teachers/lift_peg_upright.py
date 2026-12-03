"""LiftPegUpright-v1: stand a peg lying on the table upright (axis vertical, resting on the table).

Grasp near one end from the top, lift high enough, rotate the wrist so the peg axis becomes
vertical (grasped end on top), lower until the bottom end touches the table, release, back off.

The 90 deg wrist turn can run into the Panda's wrist joint limit; which way the wrist has to
bend depends on the hand's yaw at the grasp, so `hand_x` fixes it: the hand's x axis points
along the peg axis ("along"), against it ("against"), or whatever needs the least yaw (None).
"""

import torch

from mani_skill.utils.geometry.rotation_conversions import axis_angle_to_matrix

from kmn.teachers.common import full, gripper_width, mat, pose_action, rot_angle, topdown_grasp_R

HALF_LEN, HALF_W = 0.12, 0.025
GRASP_OFF = 0.08  # grasp point from the peg centre along its axis


def align_rotation(a, b):
    """Rotation matrices taking unit vectors a to b (shortest arc)."""
    axis = torch.cross(a, b, dim=-1)
    s = axis.norm(dim=-1, keepdim=True)
    c = (a * b).sum(-1, keepdim=True)
    ang = torch.atan2(s, c)
    return axis_angle_to_matrix(axis / s.clamp_min(1e-8) * ang)


class LiftPegUprightTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.015, lift_z=0.30, hand_x="along", vertical_cos=0.995):
        self.u = env.unwrapped
        self.fast, self.slow, self.lift_z = fast_step, slow_step, lift_z
        self.hand_x, self.vertical_cos = hand_x, vertical_cos

    def _act(self, *a, **k):
        return pose_action(*a, shortest_arc=True, **k)

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        peg = u.peg.pose
        R = mat(peg.q)
        ax = R[:, :, 0]
        dev = tcp_p.device
        up = torch.tensor([0.0, 0.0, 1.0], device=dev).expand_as(ax)
        width = gripper_width(u)
        one = full(width, 1.0)

        # ---- grasp near the +x end, closing across the peg ----
        grasp_p = peg.p + GRASP_OFF * ax
        perp = torch.cross(ax, up, dim=-1)
        prefer = {"along": ax, "against": -ax}.get(self.hand_x)
        grasp_R = topdown_grasp_R([perp], tcp_R, prefer=prefer)
        g_err = grasp_p - tcp_p
        g_rot = rot_angle(grasp_R @ tcp_R.transpose(-1, -2))
        at_grasp = (g_err.norm(dim=-1) < 0.01) & (g_rot < 0.08)
        over = (g_err[:, :2].norm(dim=-1) < 0.008) & (g_rot < 0.1)
        missed = (width < 0.004) & at_grasp
        reach_p = torch.where(over[:, None], grasp_p, grasp_p + 0.06 * up)
        reach_step = torch.where(over, full(width, self.slow), full(width, self.fast))[:, None]
        a_reach = self._act(reach_p, grasp_R, tcp_p, tcp_R, reach_step)
        grip_reach = torch.where(at_grasp & ~missed, -one, one)

        # ---- held: lift, turn upright (+x end up), lower onto the table ----
        vertical = ax[:, 2] > self.vertical_cos
        turning = ax[:, 2] > 0.3  # hysteresis: once the turn is under way, do not go back to lifting
        high = (tcp_p[:, 2] > self.lift_z - 0.02) | turning
        lift_t = tcp_p.clone()
        lift_t[:, 2] = self.lift_z
        a_lift = self._act(lift_t, tcp_R, tcp_p, tcp_R, full(width, self.fast)[:, None])
        turn_R = align_rotation(ax, up) @ tcp_R
        # hold the lift height while turning: with "stay where you are" as the position target
        # the arm drifted down during the turn until the peg hit the table
        a_turn = self._act(lift_t, turn_R, tcp_p, tcp_R, full(width, self.fast)[:, None])
        lower_t = tcp_p.clone()
        lower_t[:, 2] += (HALF_LEN + 0.002) - peg.p[:, 2]
        a_lower = self._act(lower_t, turn_R, tcp_p, tcp_R, full(width, self.slow)[:, None], gain=full(width, 2.0)[:, None])
        a_held = torch.where(vertical[:, None], a_lower, torch.where(high[:, None], a_turn, a_lift))

        # ---- standing on the table: open, then back off upward ----
        standing = (ax[:, 2].abs() > 0.995) & ((peg.p[:, 2] - HALF_LEN).abs() < 0.006)
        opened = width > 0.07
        a_release = torch.where(opened[:, None],
                                self._act(tcp_p + 0.05 * up, tcp_R, tcp_p, tcp_R, full(width, self.fast)[:, None]),
                                torch.zeros_like(a_lift))

        held = u.agent.is_grasping(u.peg, max_angle=85) | (
            (width > 0.04) & (width < 0.056) & ((tcp_p - grasp_p).norm(dim=-1) < 0.03))
        self.dbg = dict(ax_z=ax[:, 2], peg_z=peg.p[:, 2], tcp_z=tcp_p[:, 2], width=width, held=held,
                        vertical=vertical, high=high, standing=standing, g_err=g_err.norm(dim=-1), g_rot=g_rot)
        arm = torch.where(standing[:, None], a_release, torch.where(held[:, None], a_held, a_reach))
        grip = torch.where(standing, one, torch.where(held, -one, grip_reach))
        return torch.cat([arm, grip[:, None]], dim=-1)
