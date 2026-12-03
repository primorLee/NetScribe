"""A tenth set of arm tasks for ManiSkill 3 (GPU-parallel, Panda gripper, fixed base on the table). Task definitions and parameters are our own design.
New starts / goals on scenes that already passed the physics check (kmn/dynamic_envs5.py, 6.py, 7.py, 8.py, 9.py); every goal is visible.

  KMN-Dyn-CloseOneFlap-v1  both half lids of OpenTwoFlaps start open on their stops; close only the one WITHOUT the red mark (the mark shows the flap that
                           stays open): success = that one < 0.15 rad, the other > 1.9 rad, both slower than 0.2 rad/s, for the last 10 control steps
  KMN-Dyn-MoveDoor-v1      the OpenDoor door starts 0.3-0.5 rad from its target (0.6-1.3 rad, the red mark), either side: OpenDoor's success test (0.08 rad,
                           slower than 0.2 rad/s, last 10 control steps)
  KMN-Dyn-PlaceRing-v1     the RingOnPost ring lies flat on the table; lay it on the red mark 10-15 cm away (the post stands elsewhere): RingOffPost's test
                           (centre within 2.5 cm of the mark, flat within 25 deg, < 2 cm up, slower than 0.05 m/s, released)
  KMN-Dyn-TileToMark-v1    the InsertTileInSlot tile stands upright on the table; stand it on the red mark 10-15 cm away: TileOutOfSlot's test (2 cm,
                           upright within 15 deg, bottom < 1 cm up, slower than 0.05 m/s, released)

Variant knobs: as the forward tasks (flap_*; door_w, door_h, door_density, door_damping; ring_outer, ring_density; tile_half_w, tile_density).
  physics check: python scripts/check_art_envs.py [N] KMN-Dyn-CloseOneFlap-v1,KMN-Dyn-MoveDoor-v1,KMN-Dyn-PlaceRing-v1,KMN-Dyn-TileToMark-v1
"""
import numpy as np
import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

from kmn.dynamic_envs5 import OpenDoorEnv
from kmn.dynamic_envs6 import RingOnPostEnv
from kmn.dynamic_envs7 import InsertTileInSlotEnv
from kmn.dynamic_envs8 import RingOffPostEnv, TileOutOfSlotEnv
from kmn.dynamic_envs9 import _FlapGoals


# ----------------------------------------------------------------------------------------------------------------------------------------------- close one flap
@register_env("KMN-Dyn-CloseOneFlap-v1", max_episode_steps=100)
class CloseOneFlapEnv(_FlapGoals):
    """ Both flaps start open (start_angle, on their stops); close only the one without the red mark."""

    start_angle = 2.1

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            self.flapbox.set_qpos(torch.full((b, 2), self.start_angle))
            self.flapbox.set_qvel(torch.zeros((b, 2)))
            a = (torch.rand(b) < 0.5).float()
            self._set_goals(env_idx, torch.stack([a, 1 - a], 1))  # goal 1 = stays open (marked)


# ----------------------------------------------------------------------------------------------------------------------------------------------- move door
@register_env("KMN-Dyn-MoveDoor-v1", max_episode_steps=100)
class MoveDoorEnv(OpenDoorEnv):
    """ OpenDoor with the door starting 0.3-0.5 rad from the target (either side, within 0-1.55 rad)."""

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)  # target, mark
        with torch.device(self.device):
            b = len(env_idx)
            t = self.target[env_idx]
            d = 0.3 + torch.rand(b) * 0.2
            q0 = torch.where(t > 0.95, t - d, t + d).clamp(0.0, 1.55)
            self.door_art.set_qpos(q0[:, None])


def _mark_away(p, b, rmin=0.1, rmax=0.15, ymin=0.03):
    """A table point 10-15 cm from p [b, 3] in a random direction, kept at y >= ymin (away from the post / slot side of these scenes)."""
    ang = torch.rand(b) * 2 * np.pi
    r = rmin + torch.rand(b) * (rmax - rmin)
    m = p.clone()
    m[:, 0] = p[:, 0] + r * torch.cos(ang)
    dy = r * torch.sin(ang)
    m[:, 1] = torch.where(p[:, 1] + dy < ymin, p[:, 1] - dy, p[:, 1] + dy)
    m[:, 0] = m[:, 0].clamp(-0.2, 0.2)
    m[:, 2] = 0.001
    return m


# ----------------------------------------------------------------------------------------------------------------------------------------------- place ring
@register_env("KMN-Dyn-PlaceRing-v1", max_episode_steps=100)
class PlaceRingEnv(RingOffPostEnv):
    """ The ring starts flat on the table (where RingOnPost puts it); lay it on the mark 10-15 cm away."""

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        RingOnPostEnv._initialize_episode(self, env_idx, options)  # ring on the table, post elsewhere
        with torch.device(self.device):
            b = len(env_idx)
            if self.mark_pos.device != torch.device(self.device):
                self.mark_pos = self.mark_pos.to(self.device)
            mp = _mark_away(self.ring.pose.p[env_idx], b)
            self.mark_pos[env_idx] = mp
            self.mark.set_pose(Pose.create_from_pq(p=mp))


# ----------------------------------------------------------------------------------------------------------------------------------------------- tile to mark
@register_env("KMN-Dyn-TileToMark-v1", max_episode_steps=100)
class TileToMarkEnv(TileOutOfSlotEnv):
    """ The tile starts upright on the table (where InsertTileInSlot puts it); stand it on the mark 10-15 cm away."""

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        InsertTileInSlotEnv._initialize_episode(self, env_idx, options)  # tile upright on the table, slot elsewhere
        with torch.device(self.device):
            b = len(env_idx)
            if self.mark_pos.device != torch.device(self.device):
                self.mark_pos = self.mark_pos.to(self.device)
            mp = _mark_away(self.tile.pose.p[env_idx], b)
            self.mark_pos[env_idx] = mp
            self.mark.set_pose(Pose.create_from_pq(p=mp))
