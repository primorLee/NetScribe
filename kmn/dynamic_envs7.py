"""A seventh set of arm tasks for ManiSkill 3 (GPU-parallel, Panda gripper, fixed base on the table). Task definitions and parameters are our own design.
Scene, robot and cameras as kmn/dynamic_envs2.py (PushCube-v1's); every goal is visible.

  KMN-Dyn-CloseSlidingDoor-v1  the sliding door of KMN-Dyn-SlidingDoor-v1 open by 0.08-0.15 m; slide it shut: success = within 6 mm of closed and slower than
                               0.01 m/s, for the last 10 control steps (the red mark shows the handle's closed place)
  KMN-Dyn-OpenTwoFlaps-v1      a box with two half lids hinged along its left and right edges (red tabs near the middle); open BOTH past vertical onto their
                               stops: success = both angles > 1.9 rad and slower than 0.2 rad/s, for the last 10 control steps (two joints)
  KMN-Dyn-InsertTileInSlot-v1  an upright tile (6 x 1 x 5 cm) stands on the table; insert it into a slot between two walls (1.4 cm wide: 2 mm clearance on
                               each side) all the way down: success = tile inside the slot (centre within 4 mm across and 2 cm along it), down (bottom < 1 cm
                               above the table), upright and aligned with the slot (both within 15 deg) and slower than 0.05 m/s (fine insertion)

Variant knobs (class attributes, train_state_ppo.py --set k=v): (CloseSlidingDoor) as SlidingDoor; flap_half, flap_density, flap_damping, box_h;
tile_half_w, tile_density, slot_clear.
  physics check: python scripts/check_art_envs.py [N] KMN-Dyn-CloseSlidingDoor-v1,KMN-Dyn-OpenTwoFlaps-v1,KMN-Dyn-InsertTileInSlot-v1
"""
from typing import Any

import numpy as np
import sapien
import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import Array

from kmn.dynamic_envs2 import _ArtBase, _mat, _visual_marker, _yaw_q
from kmn.dynamic_envs4 import _no_joint_friction
from kmn.dynamic_envs6 import SlidingDoorEnv

_RZ_180 = [0.0, 0.0, 0.0, 1.0]


# ----------------------------------------------------------------------------------------------------------------------------------------------- close sliding door
@register_env("KMN-Dyn-CloseSlidingDoor-v1", max_episode_steps=100)
class CloseSlidingDoorEnv(SlidingDoorEnv):
    """ The SlidingDoor panel open by start_min-start_max; slide it shut. Success = q < 6 mm and slower than 0.01 m/s for the last 10 control steps."""

    start_min = 0.08
    start_max = 0.15

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            q0 = self.start_min + torch.rand(b) * (self.start_max - self.start_min)
            self.sdoor_art.set_qpos(q0[:, None])
            self.target[env_idx] = 0.0
            mp = self.center[env_idx].clone()
            mp[:, 0] -= 0.04
            mp[:, 1] += 0.05 - self.sdoor_w + 0.015
            mp[:, 2] = 0.001
            self.mark.set_pose(Pose.create_from_pq(p=mp))


# ----------------------------------------------------------------------------------------------------------------------------------------------- two flaps
@register_env("KMN-Dyn-OpenTwoFlaps-v1", max_episode_steps=100)
class OpenTwoFlapsEnv(_ArtBase):
    """ A box (2 flap_half square, box_h high) with two half lids (each 2 flap_half x flap_half, 1 cm thick, density flap_density), hinged along the
    box's +y and -y edges (axes along x, 5 mm outside the box, 6 mm above its top; limits 0-2.2 rad; damping flap_damping); each has a red tab on top near the
    middle line (at different x, so they never touch). Open both past vertical. Success = both angles > 1.9 rad and slower than 0.2 rad/s for the last 10
    control steps."""

    flap_half = 0.06
    flap_density = 500.0
    flap_damping = 0.02
    box_h = 0.05
    open_angle = 1.9
    stop_angle = 2.2

    def _build_objects(self):
        a, h = self.flap_half, self.box_h
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("flapbox")
        root.add_box_collision(pose=sapien.Pose(p=[0, 0, h / 2]), half_size=[a, a, h / 2])
        root.add_box_visual(pose=sapien.Pose(p=[0, 0, h / 2]), half_size=[a, a, h / 2], material=_mat([0.55, 0.35, 0.2, 1]))
        for k, sgn in (("flap_a", 1.0), ("flap_b", -1.0)):
            f = b.create_link_builder(root)
            f.set_name(k)
            # child frame on the hinge, world-aligned when closed; the half lid lies toward the box's middle line, 1 mm above the box
            plate = sapien.Pose(p=[0, -sgn * (a / 2 + 0.005), 0])
            # 1.5 mm narrower on each side: the two flaps are links of one articulation and would touch along the middle line (jointed links collide here)
            f.add_box_collision(pose=plate, half_size=[a, a / 2 - 0.0015, 0.005], density=self.flap_density)
            f.add_box_visual(pose=plate, half_size=[a, a / 2 - 0.0015, 0.005], material=_mat([0.1, 0.3, 0.9, 1]))
            tab = sapien.Pose(p=[sgn * a / 2, -sgn * (a + 0.005 - 0.012), 0.009])
            f.add_box_collision(pose=tab, half_size=[0.012, 0.008, 0.004], density=self.flap_density)
            f.add_box_visual(pose=tab, half_size=[0.012, 0.008, 0.004], material=_mat([0.9, 0.1, 0.1, 1]))
            f.set_joint_name(k + "_hinge")
            # flap_a (hinge on +y): the joint axis points along -x so that positive angles lift its inner edge; flap_b (hinge on -y): along +x
            jq = _RZ_180 if sgn > 0 else [1.0, 0.0, 0.0, 0.0]
            f.set_joint_properties(type="revolute", limits=[[0.0, self.stop_angle]], pose_in_parent=sapien.Pose(p=[0, sgn * (a + 0.005), h + 0.006], q=jq),
                                   pose_in_child=sapien.Pose(q=jq), friction=0.0, damping=self.flap_damping)
        b.initial_pose = sapien.Pose(p=[0.07, 0, 0])
        self.flapbox = b.build(name="flapbox", fix_root_link=True)
        _no_joint_friction(self.flapbox)
        self.center = torch.zeros((self.num_envs, 3))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            if self.center.device != torch.device(self.device):
                self.center = self.center.to(self.device)
            c = torch.zeros((b, 3))
            c[:, 0] = 0.05 + torch.rand(b) * 0.08
            c[:, 1] = (torch.rand(b) * 2 - 1) * 0.08
            self.center[env_idx] = c
            self.flapbox.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
            self.flapbox.set_qpos(torch.zeros((b, 2)))
            self.flapbox.set_qvel(torch.zeros((b, 2)))
            self._reset_streak(env_idx)

    def _tab_pos(self):
        """Both tabs' centres [N, 2, 3]: a point at distance r inward of a hinge, height e above it, rotated by the flap angle (inner edge up)."""
        q = self.flapbox.qpos
        a, h = self.flap_half, self.box_h
        r, e = a + 0.005 - 0.012, 0.009
        out = []
        for i, sgn in enumerate((1.0, -1.0)):
            qi = q[:, i]
            p = self.center.clone()
            p[:, 0] += sgn * a / 2
            p[:, 1] += sgn * (a + 0.005) - sgn * (r * torch.cos(qi) - e * torch.sin(qi))
            p[:, 2] = h + 0.006 + r * torch.sin(qi) + e * torch.cos(qi)
            out.append(p)
        return torch.stack(out, 1)

    def evaluate(self):
        q, qd = self.flapbox.qpos, self.flapbox.qvel
        each = (q > self.open_angle) & (torch.abs(qd) < 0.2)
        ok = each.all(1)
        return {"success": self._hold(ok), "both_open": ok, "flaps_open": each.float().sum(1), "flap_angles": q}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.flapbox.qpos, self.flapbox.qvel
            tp = self._tab_pos()
            obs.update(box_center=self.center, tab_a=tp[:, 0], tab_b=tp[:, 1], tcp_to_tab_a=tp[:, 0] - self.agent.tcp.pose.p,
                       tcp_to_tab_b=tp[:, 1] - self.agent.tcp.pose.p, flaps=torch.cat([torch.cos(q), torch.sin(q), qd], 1))
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        q = self.flapbox.qpos
        tp = self._tab_pos()
        d = torch.linalg.norm(tp - self.agent.tcp.pose.p[:, None, :], dim=2)  # [N, 2]
        closed = q < self.open_angle
        d = torch.where(closed, d, torch.full_like(d, 10.0))
        reach = (1 - torch.tanh(5 * d.min(1).values)) * closed.any(1)  # go to a flap that is not open yet
        opened = torch.clamp(q / self.open_angle, 0, 1).mean(1)
        still = (1 - torch.tanh(torch.abs(self.flapbox.qvel).sum(1))) * info["both_open"]
        reward = reach + 3 * opened + still
        reward[info["success"]] = 5.0
        return reward


# ----------------------------------------------------------------------------------------------------------------------------------------------- tile into slot
@register_env("KMN-Dyn-InsertTileInSlot-v1", max_episode_steps=100)
class InsertTileInSlotEnv(_ArtBase):
    """ An upright tile (2 tile_half_l x 2 tile_half_w x 2 tile_half_h, density tile_density, orange) stands on the table; a slot (two grey walls 8 x 2 x
    4 cm, gap 2 (tile_half_w + slot_clear)) stands elsewhere at a random yaw. Insert the tile all the way down. Success = tile centre within 4 mm across and
    2 cm along the slot, bottom < 1 cm above the table, upright and aligned (both within 15 deg), slower than 0.05 m/s."""

    tile_half_l = 0.03
    tile_half_w = 0.005
    tile_half_h = 0.025
    tile_density = 500.0
    slot_clear = 0.002
    wall_half = (0.04, 0.01, 0.02)

    def _build_objects(self):
        tb = self.scene.create_actor_builder()
        hs = [self.tile_half_l, self.tile_half_w, self.tile_half_h]
        tb.add_box_collision(half_size=hs, density=self.tile_density)
        tb.add_box_visual(half_size=hs, material=_mat([0.95, 0.55, 0.1, 1]))
        tb.initial_pose = sapien.Pose(p=[0, 0.1, self.tile_half_h])
        self.tile = tb.build(name="tile")
        sb = self.scene.create_actor_builder()
        gap = self.tile_half_w + self.slot_clear
        wx, wy, wz = self.wall_half
        for s in (1.0, -1.0):
            wp = sapien.Pose(p=[0, s * (gap + wy), wz])
            sb.add_box_collision(pose=wp, half_size=list(self.wall_half))
            sb.add_box_visual(pose=wp, half_size=list(self.wall_half), material=_mat([0.35, 0.35, 0.4, 1]))
        sb.initial_pose = sapien.Pose(p=[0.05, -0.1, 0])
        self.slot = sb.build_kinematic(name="slot")
        self.slot_pos = torch.zeros((self.num_envs, 3))
        self.slot_yaw = torch.zeros(self.num_envs)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            if self.slot_pos.device != torch.device(self.device):
                self.slot_pos, self.slot_yaw = self.slot_pos.to(self.device), self.slot_yaw.to(self.device)
            sp = torch.zeros((b, 3))
            sp[:, 0] = 0.0 + torch.rand(b) * 0.1
            sp[:, 1] = -0.16 + torch.rand(b) * 0.1
            yaw = (torch.rand(b) * 2 - 1) * 0.5
            self.slot_pos[env_idx] = sp
            self.slot_yaw[env_idx] = yaw
            self.slot.set_pose(Pose.create_from_pq(p=sp, q=_yaw_q(yaw)))
            tp = torch.zeros((b, 3))
            tp[:, 0] = -0.03 + torch.rand(b) * 0.13
            tp[:, 1] = 0.06 + torch.rand(b) * 0.1
            tp[:, 2] = self.tile_half_h + 1e-4
            self.tile.set_pose(Pose.create_from_pq(p=tp, q=_yaw_q((torch.rand(b) * 2 - 1) * 0.3)))
            self.tile.set_linear_velocity(torch.zeros((b, 3)))
            self.tile.set_angular_velocity(torch.zeros((b, 3)))

    def _axes(self):
        q = self.tile.pose.q
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        ex = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1)
        ez = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)
        return ex, ez

    def _in_slot_frame(self):
        d = self.tile.pose.p - self.slot_pos
        c, s = torch.cos(self.slot_yaw), torch.sin(self.slot_yaw)
        along = c * d[:, 0] + s * d[:, 1]
        across = -s * d[:, 0] + c * d[:, 1]
        return along, across

    def evaluate(self):
        along, across = self._in_slot_frame()
        ex, ez = self._axes()
        cos15 = float(np.cos(np.deg2rad(15)))
        slot_x = torch.stack([torch.cos(self.slot_yaw), torch.sin(self.slot_yaw)], 1)
        aligned = torch.abs((ex[:, :2] * slot_x).sum(1)) > cos15
        upright = ez[:, 2] > cos15
        down = (self.tile.pose.p[:, 2] - self.tile_half_h) < 0.01
        inside = (torch.abs(across) < 0.004) & (torch.abs(along) < 0.02)
        slow = torch.linalg.norm(self.tile.linear_velocity, dim=1) < 0.05
        grasped = self.agent.is_grasping(self.tile)
        return {"success": inside & down & upright & aligned & slow, "inside": inside, "is_grasped": grasped, "tile_across": across, "tile_along": along}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            gp = self.tile.pose.p.clone()
            gp[:, 2] += 0.6 * self.tile_half_h  # grasp near the top
            obs.update(tile_pose=self.tile.pose.raw_pose, tile_vel=self.tile.linear_velocity, slot_pos=self.slot_pos,
                       slot_dir=torch.stack([torch.cos(self.slot_yaw), torch.sin(self.slot_yaw)], 1), tcp_to_grasp=gp - self.agent.tcp.pose.p,
                       tile_to_slot=self.slot_pos - self.tile.pose.p, is_grasped=info["is_grasped"].float()[:, None])
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # staged like PegInsertionSide: reach the tile's top, grasp, bring it above the slot aligned with it, lower it in
        gp = self.tile.pose.p.clone()
        gp[:, 2] += 0.6 * self.tile_half_h
        reach = 1 - torch.tanh(5 * torch.linalg.norm(gp - self.agent.tcp.pose.p, dim=1))
        g = info["is_grasped"].float()
        ex, _ = self._axes()
        slot_x = torch.stack([torch.cos(self.slot_yaw), torch.sin(self.slot_yaw)], 1)
        align = torch.abs((ex[:, :2] * slot_x).sum(1))
        above = self.slot_pos.clone()
        above[:, 2] = 2 * self.wall_half[2] + self.tile_half_h + 0.02
        carry = (1 - torch.tanh(5 * torch.linalg.norm(self.tile.pose.p - above, dim=1))) * g
        over = ((torch.abs(info["tile_across"]) < 0.004) & (torch.abs(info["tile_along"]) < 0.02)).float()
        lower = over * (1 - torch.tanh(10 * (self.tile.pose.p[:, 2] - self.tile_half_h).clamp(min=0)))
        reward = reach + g + torch.maximum(carry, over) * (0.5 + 0.5 * align) + 1.5 * lower
        # A fixed success reward of 5.0 paid barely more than holding the tile in the slot (~4.5), and PPO fine-tunes of the DAgger students
        # learned not to finish; success now pays max(3 x that step's shaping, 5.0) as in the RoboDojo envs
        s = info["success"]
        reward[s] = torch.clamp(3.0 * reward.detach()[s], min=5.0)
        return reward
