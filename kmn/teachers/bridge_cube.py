"""KMN-StackGreenCubeOnYellowCubeBakedTexInScene-v1 (Bridge real2sim, WidowX 250S): stack the green 3 cm cube on
the yellow one. Success: green centre within 2.4 cm (xy) of the yellow centre, above it by at most 5 cm, touching it.

The green cube is grasped top-down across the pair of side faces closest to the current wrist yaw (fingertips
3 mm above the table), carried 6 cm above the yellow cube, lowered until it hovers 5 mm above it with the
centres aligned within 6 mm and released (BridgePickPlaceTeacher, see bridge_common).
"""

import torch

from kmn.teachers.bridge_common import BridgePickPlaceTeacher, topdown_R
from kmn.teachers.common import rot_angle


class BridgeCubeTeacher(BridgePickPlaceTeacher):
    grasp_dz = 0.006     # hand above the cube centre (fingertips 1.6 cm below the hand, cube half size 1.5 cm)
    place_dz = 0.005     # release height above resting on the yellow cube
    release_xy = 0.006
    done_xy = 0.02

    def grasp_frame(self, p_s, R_s, R_hand):
        up = torch.zeros_like(p_s)
        up[:, 2] = 1.0
        # the cube's two horizontal face normals (a tipped cube has one of x, y vertical: use the other two)
        vert = R_s[:, 2, :].abs().argmax(-1)
        a1 = torch.where((vert == 0)[:, None], R_s[:, :, 1], R_s[:, :, 0])
        a2 = torch.where((vert == 2)[:, None], R_s[:, :, 1], R_s[:, :, 2])
        R1, R2 = topdown_R(a1, R_hand), topdown_R(a2, R_hand)
        pick2 = rot_angle(R2 @ R_hand.transpose(-1, -2)) < rot_angle(R1 @ R_hand.transpose(-1, -2))
        return p_s + self.grasp_dz * up, torch.where(pick2[:, None, None], R2, R1)

    def place_point(self):
        u = self.u
        P = u.target.pose.p.clone()
        P[:, 2] += (u.tgt_bbox_world[:, 2].abs() + u.src_bbox_world[:, 2].abs()) / 2 + self.place_dz
        return P
