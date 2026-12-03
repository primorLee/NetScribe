"""KMN-PutEggplantInBasketScene-v1 (Bridge real2sim sink scene, WidowX 250S): put the eggplant into the yellow
basket. Success (no contact needed): eggplant centre within 7.9 cm (xy) of the invisible target plane lying in the
basket, above it by at most ~5-8 cm (the original's signed, orientation-dependent box test).

The eggplant (7.8 cm long, 3.8 cm thick) lies in the sink basin at a random yaw; it is grasped at its centre,
closing across its long axis, from above but turned 0.3 rad about that axis so that the wrist leans toward the sink
centre (a straight top-down hand hits the sink rim with the gripper bar when the eggplant lies near a wall), lifted
straight up until it clears the sink walls, carried over the target plane, lowered to 1.5 cm above its resting
height there and released (BridgePickPlaceTeacher, see bridge_common).
"""

import torch

from kmn.teachers.bridge_common import BridgePickPlaceTeacher, topdown_R


class BridgeEggplantTeacher(BridgePickPlaceTeacher):
    grasp_dz = 0.005     # hand above the eggplant centre (fingertips 1.6 cm below the hand)
    rest_dz = 0.02       # eggplant centre above the target plane when it lies in the basket
    place_dz = 0.015     # release height above that
    carry_h = 0.08       # the sink walls reach ~5 cm above the release point
    lift_first = 0.01

    tilt = 0.3           # rad, grasp frame turned about the eggplant's long axis, wrist toward the sink centre

    def grasp_frame(self, p_s, R_s, R_hand):
        up = torch.zeros_like(p_s)
        up[:, 2] = 1.0
        closing = torch.cross(up, R_s[:, :, 0], dim=-1)  # horizontal, across the long axis
        R = topdown_R(closing, R_hand)
        # With the jaw closing toward a nearby sink wall, the gripper bar (5 cm above the fingertips, wider than the
        # jaw) lands on the rim. The eggplant is round about its long axis, so the grasp is turned about that axis
        # (hand z): fingertips lean toward the wall, wrist and bar away from it.
        x, c = R[:, :, 0], R[:, :, 1]
        out = p_s - self.u.sink.pose.p
        phi = self.tilt * torch.where((c * out).sum(-1, keepdim=True) >= 0, 1.0, -1.0)
        R = torch.stack([phi.cos() * x + phi.sin() * c, phi.cos() * c - phi.sin() * x, R[:, :, 2]], dim=-1)
        return p_s + self.grasp_dz * up, R

    def place_point(self):
        P = self.u.target.pose.p.clone()
        P[:, 2] += self.rest_dz + self.place_dz
        return P
