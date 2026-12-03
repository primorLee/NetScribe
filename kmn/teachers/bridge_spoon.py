"""KMN-PutSpoonOnTableClothInScene-v1 (Bridge real2sim, WidowX 250S): put the spoon on the towel. Success (no
contact needed): spoon centre within 7.4 cm (xy) of the towel centre and above it by at most ~4.5 cm.

The spoon (14 cm long, bowl 3.5 cm wide, handle 1.4-2.4 cm) lies on the table, rolled by up to ~15 deg; it is
grasped top-down at its centre (the neck), closing across its long axis, with the fingertips 3 mm above the
table, carried over the towel centre and released 1 cm above it (BridgePickPlaceTeacher, see bridge_common).
"""

import torch

from kmn.teachers.bridge_common import BridgePickPlaceTeacher, topdown_R


class BridgeSpoonTeacher(BridgePickPlaceTeacher):
    grasp_dz = 0.008     # hand above the spoon centre: fingertips (1.6 cm below the hand) just clear the table
    rest_dz = 0.017      # spoon centre above the towel centre when it lies on the towel
    place_dz = 0.01      # release height above that

    def grasp_frame(self, p_s, R_s, R_hand):
        up = torch.zeros_like(p_s)
        up[:, 2] = 1.0
        closing = torch.cross(up, R_s[:, :, 0], dim=-1)  # horizontal, across the long axis
        return p_s + self.grasp_dz * up, topdown_R(closing, R_hand)

    def place_point(self):
        P = self.u.target.pose.p.clone()
        P[:, 2] += self.rest_dz + self.place_dz
        return P
