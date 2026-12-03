"""KMN-PutCarrotOnPlateInScene-v1 (Bridge real2sim, WidowX 250S): put the carrot on the plate. Success: carrot
centre within 8 cm (xy) of the plate centre, at most 2 cm above resting height, touching the plate.

The carrot (11.5 x 3.2 x 3.8 cm) lies on the table; it is grasped top-down at its centre, closing across its long
axis, carried 6 cm above the plate centre, lowered until it is 1 cm above its resting height on the plate and
released (BridgePickPlaceTeacher, see bridge_common).
"""

import torch

from kmn.teachers.bridge_common import BridgePickPlaceTeacher, topdown_R


class BridgeCarrotTeacher(BridgePickPlaceTeacher):
    grasp_dz = 0.004   # hand above the carrot centre (fingertips 1.6 cm below the hand, carrot 1.9 cm half height)
    place_dz = 0.01    # release height above resting on the plate

    def grasp_frame(self, p_s, R_s, R_hand):
        up = torch.zeros_like(p_s)
        up[:, 2] = 1.0
        closing = torch.cross(up, R_s[:, :, 0], dim=-1)  # horizontal, across the long axis
        return p_s + self.grasp_dz * up, topdown_R(closing, R_hand)

    def place_point(self):
        u = self.u
        P = u.target.pose.p.clone()
        P[:, 2] += (u.tgt_bbox_world[:, 2].abs() + u.src_bbox_world[:, 2].abs()) / 2 + self.place_dz
        return P
