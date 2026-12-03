"""An eighth set of arm tasks for ManiSkill 3 (GPU-parallel, Panda gripper, fixed base on the table). Task definitions and parameters are our own design.
Each is the reverse of an existing task, with the same scene and objects (kmn/dynamic_envs4.py, 6.py, 7.py); every goal is visible.

  KMN-Dyn-CloseDrawer-v1     the OpenDrawer drawer starts open by 0.08-0.15 m; push it shut: success = within OpenDrawer's tolerance of closed and slower than
                             0.01 m/s, for the last 10 control steps (the red mark shows where the drawer's front face is when closed)
  KMN-Dyn-CloseTwoFlaps-v1   the two half lids of OpenTwoFlaps start open on their stops; close both: success = both angles < 0.15 rad and slower than
                             0.2 rad/s, for the last 10 control steps (two joints)
  KMN-Dyn-RingOffPost-v1     the RingOnPost ring starts around the post, down on its base plate; lift it off and lay it on the red mark on the table: success =
                             ring centre within 2.5 cm of the mark, lying flat (within 25 deg) on the table (centre < 2 cm up), slower than 0.05 m/s, released
  KMN-Dyn-TileOutOfSlot-v1   the InsertTileInSlot tile starts all the way down in the slot; pull it out and stand it on the red mark: success = tile centre within
                             2 cm of the mark, upright (within 15 deg), down (bottom < 1 cm above the table), slower than 0.05 m/s, released

Variant knobs (class attributes, train_state_ppo.py --set k=v): as the forward tasks (drawer_half, drawer_density, drawer_damping; flap_half, flap_density,
flap_damping; ring_outer, ring_density, post_r, post_h; tile_half_w, tile_density, slot_clear); start_min / start_max (drawer), start_angle (flaps).
  physics check: python scripts/check_art_envs.py [N] KMN-Dyn-CloseDrawer-v1,KMN-Dyn-CloseTwoFlaps-v1,KMN-Dyn-RingOffPost-v1,KMN-Dyn-TileOutOfSlot-v1
"""
from typing import Any

import numpy as np
import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import Array

from kmn.dynamic_envs2 import _visual_marker, _yaw_q
from kmn.dynamic_envs4 import OpenDrawerEnv
from kmn.dynamic_envs6 import RingOnPostEnv
from kmn.dynamic_envs7 import InsertTileInSlotEnv, OpenTwoFlapsEnv


# ----------------------------------------------------------------------------------------------------------------------------------------------- close drawer
@register_env("KMN-Dyn-CloseDrawer-v1", max_episode_steps=100)
class CloseDrawerEnv(OpenDrawerEnv):
    """ The OpenDrawer drawer open by start_min-start_max; push it shut (target 0, OpenDrawer's success test and reward)."""

    start_min = 0.08
    start_max = 0.15

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            q0 = self.start_min + torch.rand(b) * (self.start_max - self.start_min)
            self.drawer_art.set_qpos(q0[:, None])
            self.target[env_idx] = 0.0
            mp = self.center[env_idx].clone()
            mp[:, 0] += self.joint_x - self.drawer_half
            mp[:, 1] += self.drawer_half + 0.02
            mp[:, 2] = 0.001
            self.mark.set_pose(Pose.create_from_pq(p=mp))


# ----------------------------------------------------------------------------------------------------------------------------------------------- close two flaps
@register_env("KMN-Dyn-CloseTwoFlaps-v1", max_episode_steps=100)
class CloseTwoFlapsEnv(OpenTwoFlapsEnv):
    """ The two half lids start open at start_angle (past vertical, they rest against their stops); close both. Success = both < close_angle and slower
    than 0.2 rad/s for the last 10 control steps."""

    start_angle = 2.1
    close_angle = 0.15

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            self.flapbox.set_qpos(torch.full((b, 2), self.start_angle))
            self.flapbox.set_qvel(torch.zeros((b, 2)))

    def evaluate(self):
        q, qd = self.flapbox.qpos, self.flapbox.qvel
        each = (q < self.close_angle) & (torch.abs(qd) < 0.2)
        ok = each.all(1)
        return {"success": self._hold(ok), "both_open": ok, "flaps_open": each.float().sum(1), "flap_angles": q}  # both_open = both closed here

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        q = self.flapbox.qpos
        tp = self._tab_pos()
        d = torch.linalg.norm(tp - self.agent.tcp.pose.p[:, None, :], dim=2)
        open_ = q > self.close_angle
        d = torch.where(open_, d, torch.full_like(d, 10.0))
        reach = (1 - torch.tanh(5 * d.min(1).values)) * open_.any(1)  # go to a flap that is not closed yet
        closed = torch.clamp(1 - q / self.stop_angle, 0, 1).mean(1)
        still = (1 - torch.tanh(torch.abs(self.flapbox.qvel).sum(1))) * info["both_open"]
        reward = reach + 3 * closed + still
        reward[info["success"]] = 5.0
        return reward


def _mark_xy(b, x0, x1, y0, y1):
    p = torch.zeros((b, 3))
    p[:, 0] = x0 + torch.rand(b) * (x1 - x0)
    p[:, 1] = y0 + torch.rand(b) * (y1 - y0)
    p[:, 2] = 0.001
    return p


# ----------------------------------------------------------------------------------------------------------------------------------------------- ring off the post
@register_env("KMN-Dyn-RingOffPost-v1", max_episode_steps=100)
class RingOffPostEnv(RingOnPostEnv):
    """ The ring starts around the post, resting on the base plate; lift it off and lay it on the mark (where RingOnPost's ring starts)."""

    def _build_objects(self):
        super()._build_objects()
        self.mark = _visual_marker(self.scene, "ring_mark", radius=0.012)
        self.mark_pos = torch.zeros((self.num_envs, 3))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            if self.mark_pos.device != torch.device(self.device):
                self.mark_pos = self.mark_pos.to(self.device)
            rp = self.post_pos[env_idx].clone()
            rp[:, 2] = self.plate_th + self.ring_th + 1e-4
            self.ring.set_pose(Pose.create_from_pq(p=rp, q=_yaw_q((torch.rand(b) * 2 - 1) * np.pi / 4)))
            self.ring.set_linear_velocity(torch.zeros((b, 3)))
            self.ring.set_angular_velocity(torch.zeros((b, 3)))
            mp = _mark_xy(b, -0.04, 0.1, 0.06, 0.16)
            self.mark_pos[env_idx] = mp
            self.mark.set_pose(Pose.create_from_pq(p=mp))

    def evaluate(self):
        rp = self.ring.pose.p
        d = torch.linalg.norm(rp[:, :2] - self.mark_pos[:, :2], dim=1)
        level = self._ring_axis_z() > np.cos(np.deg2rad(25))
        low = rp[:, 2] < 0.02
        slow = torch.linalg.norm(self.ring.linear_velocity, dim=1) < 0.05
        grasped = self.agent.is_grasping(self.ring)
        post_xy = torch.linalg.norm(rp[:, :2] - self.post_pos[:, :2], dim=1)
        clear = (post_xy > self.ring_outer + self.post_r) | (rp[:, 2] > self.plate_th + self.post_h + 0.01)  # the ring no longer around the post
        return {"success": (d < 0.025) & level & low & slow & ~grasped, "clear": clear, "is_grasped": grasped, "ring_mark_xy": d, "ring_post_xy": post_xy}

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs.update(mark_pos=self.mark_pos, ring_to_mark=self.mark_pos - self.ring.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # reach a bar, grasp, lift the ring above the post top, carry it over the mark, put it down there and let go
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self._grasp_point() - self.agent.tcp.pose.p, dim=1))
        g = info["is_grasped"].float()
        rp = self.ring.pose.p
        top = self.plate_th + self.post_h + 0.02
        lift = (1 - torch.tanh(10 * (top - rp[:, 2]).clamp(min=0))) * g
        over = self.mark_pos.clone()
        over[:, 2] = top
        carry = (1 - torch.tanh(5 * torch.linalg.norm(rp - over, dim=1))) * info["clear"].float()
        down = (info["ring_mark_xy"] < 0.025).float() * (1 - torch.tanh(10 * rp[:, 2]))
        reward = reach + g + lift + 1.5 * carry + 1.5 * down
        reward[info["success"]] = 6.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 6.0


# ----------------------------------------------------------------------------------------------------------------------------------------------- tile out of the slot
@register_env("KMN-Dyn-TileOutOfSlot-v1", max_episode_steps=100)
class TileOutOfSlotEnv(InsertTileInSlotEnv):
    """ The tile starts all the way down in the slot; pull it out and stand it upright on the mark (where InsertTileInSlot's tile starts)."""

    def _build_objects(self):
        super()._build_objects()
        self.mark = _visual_marker(self.scene, "tile_mark", half_size=[0.03, 0.006, 0.001])
        self.mark_pos = torch.zeros((self.num_envs, 3))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            if self.mark_pos.device != torch.device(self.device):
                self.mark_pos = self.mark_pos.to(self.device)
            p = self.slot_pos[env_idx].clone()
            p[:, 2] = self.tile_half_h + 1e-4
            self.tile.set_pose(Pose.create_from_pq(p=p, q=_yaw_q(self.slot_yaw[env_idx])))
            self.tile.set_linear_velocity(torch.zeros((b, 3)))
            self.tile.set_angular_velocity(torch.zeros((b, 3)))
            mp = _mark_xy(b, -0.03, 0.1, 0.06, 0.16)
            self.mark_pos[env_idx] = mp
            self.mark.set_pose(Pose.create_from_pq(p=mp))

    def evaluate(self):
        tp = self.tile.pose.p
        d = torch.linalg.norm(tp[:, :2] - self.mark_pos[:, :2], dim=1)
        _, ez = self._axes()
        upright = ez[:, 2] > float(np.cos(np.deg2rad(15)))
        down = (tp[:, 2] - self.tile_half_h) < 0.01
        slow = torch.linalg.norm(self.tile.linear_velocity, dim=1) < 0.05
        grasped = self.agent.is_grasping(self.tile)
        along, across = self._in_slot_frame()
        in_slot = (torch.abs(across) < 0.01) & (torch.abs(along) < self.wall_half[0]) & ((tp[:, 2] - self.tile_half_h) < 2 * self.wall_half[2])
        return {"success": (d < 0.02) & upright & down & slow & ~grasped, "in_slot": in_slot, "is_grasped": grasped, "tile_mark_xy": d,
                "tile_across": across, "tile_along": along}

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs.update(mark_pos=self.mark_pos, tile_to_mark=self.mark_pos - self.tile.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # reach the tile's top, grasp, lift it out above the walls, carry it over the mark, stand it down there and let go
        gp = self.tile.pose.p.clone()
        gp[:, 2] += 0.6 * self.tile_half_h
        reach = 1 - torch.tanh(5 * torch.linalg.norm(gp - self.agent.tcp.pose.p, dim=1))
        g = info["is_grasped"].float()
        tp = self.tile.pose.p
        top = 2 * self.wall_half[2] + self.tile_half_h + 0.02
        lift = (1 - torch.tanh(10 * (top - tp[:, 2]).clamp(min=0))) * g
        over = self.mark_pos.clone()
        over[:, 2] = top
        carry = (1 - torch.tanh(5 * torch.linalg.norm(tp - over, dim=1))) * (~info["in_slot"]).float()
        _, ez = self._axes()
        down = (info["tile_mark_xy"] < 0.02).float() * (1 - torch.tanh(10 * (tp[:, 2] - self.tile_half_h).clamp(min=0))) * ez[:, 2].clamp(min=0)
        reward = reach + g + lift + 1.5 * carry + 1.5 * down
        # A fixed success reward of 6.0 paid barely more than holding the tile on the mark without letting go (~5), and PPO fine-tunes of the
        # DAgger students learned not to let go; success now pays max(3 x that step's shaping, 6.0) as in the RoboDojo envs
        s = info["success"]
        reward[s] = torch.clamp(3.0 * reward.detach()[s], min=6.0)
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 6.0
