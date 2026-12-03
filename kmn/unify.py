"""One action and proprio space for all environment families (the written network is an MLP over frozen shared visual features
plus joint state, with the action "end-effector delta pose, 7-d"). Chunk = 4 steps. Meta-World's 4-d action [dx, dy, dz, gripper] sits at indices (0, 1, 2, 6) of the
7-d [dx, dy, dz, drx, dry, drz, gripper] (the rotation dims are 0 there); LIBERO's action already is 7-d. Proprio vectors are zero padded to the longest one.
Pure torch.
"""

import torch
import torch.nn.functional as F

ACT = 7
CHUNK = 4
MW_ACT_INDEX = (0, 1, 2, 6)


def unify_y(y, act_in):
    """Action chunks [N, CHUNK * act_in] -> [N, CHUNK * ACT]."""
    if act_in == ACT:
        return y
    assert act_in == 4, f"no mapping for {act_in}-d actions"
    a = y.reshape(y.shape[0], CHUNK, act_in)
    out = a.new_zeros(y.shape[0], CHUNK, ACT)
    out[:, :, list(MW_ACT_INDEX)] = a
    return out.reshape(y.shape[0], CHUNK * ACT)


def speed_scale(y, s):
    """The same behaviour at speed s: the motion dimensions (0-5 of each 7-d step) of the unified action chunks [N, CHUNK * ACT] are multiplied by s and clipped to the
    actions' range [-1, 1]; the gripper dimension is kept. (Meta-World's unused rotation dimensions are zero and stay zero.)"""
    a = y.reshape(y.shape[0], CHUNK, ACT).clone()
    a[:, :, :6] = (a[:, :, :6] * s).clamp(-1.0, 1.0)
    return a.reshape(y.shape[0], CHUNK * ACT)


def pad_p(p, p_max):
    """Proprio [N, P] -> [N, p_max] (zero padded)."""
    return p if p.shape[1] == p_max else F.pad(p, (0, p_max - p.shape[1]))


def native_action(out, family_act):
    """The first action of the predicted unified chunk [B, CHUNK * ACT] in the family's own action space [B, family_act]."""
    first = out[:, :ACT]
    return first if family_act == ACT else first[:, list(MW_ACT_INDEX)]
