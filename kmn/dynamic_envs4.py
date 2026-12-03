"""A fourth set of arm tasks with jointed objects for ManiSkill 3 (GPU-parallel, Panda gripper, fixed base on the table).
Task definitions and parameters are our own design. Same scene, robot and cameras as kmn/dynamic_envs2.py (PushCube-v1's); every goal is visible.

  KMN-Dyn-FlipLever-v1   a lever (grey bar with a red knob) on a hinge along x rests leaning on one of its two stops (+-0.6 rad); push it over the top so that it
                         falls onto the other stop, the side with the red mark on the table: success = within 0.1 rad of that stop and slower than 0.2 rad/s,
                         for the last 10 control steps
  KMN-Dyn-CloseLid-v1    the box of KMN-Dyn-OpenLid-v1 with its lid open, resting on the 2.2 rad stop; push it back over vertical so that it falls shut:
                         success = lid angle < 0.05 rad and slower than 0.2 rad/s, for the last 10 control steps
  KMN-Dyn-OpenDrawer-v1  a drawer (box with a red handle facing the robot) on a prismatic joint toward the robot (travel 0-0.16 m), closed at the start; pull
                         it out to the red mark beside it (0.06-0.14 m): success = within 6 mm and slower than 0.01 m/s, for the last 10 control steps

Variant knobs (class attributes, train_state_ppo.py --set k=v): lever_height, lever_density, lever_damping; (CloseLid) lid_half, lid_density,
hinge_damping; drawer_half, drawer_density, drawer_damping.
  physics check: python scripts/check_art_envs.py [N] KMN-Dyn-FlipLever-v1,KMN-Dyn-CloseLid-v1,KMN-Dyn-OpenDrawer-v1
"""
from typing import Any

import numpy as np
import sapien
import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import Array

from kmn.dynamic_envs2 import _ArtBase, _mat, _visual_marker
from kmn.dynamic_envs3 import OpenLidEnv

_RZ_180 = [0.0, 0.0, 0.0, 1.0]  # rotation about z by 180 deg: a joint frame whose x-axis points along -x (toward the robot)


def _no_joint_friction(art):
    """set_joint_properties(friction=0.0) leaves 0.05 (pendulum check of kmn/dynamic_envs2.py)."""
    for j in art.active_joints:
        for o in j._objs:
            o.friction = 0.0


# ----------------------------------------------------------------------------------------------------------------------------------------------- lever
@register_env("KMN-Dyn-FlipLever-v1", max_episode_steps=100)
class FlipLeverEnv(_ArtBase):
    """ A grey bar (lever_height high, 1.6 cm square, density lever_density) with a red knob (r 1.4 cm) on a hinge along x on top of a 3 cm base block;
    limits +-limit, damping lever_damping. It starts leaning on one stop; push it over the top onto the other stop (the side of the red mark on the table).
    Success = within 0.1 rad of the target stop and slower than 0.2 rad/s for the last 10 control steps."""

    lever_height = 0.08
    lever_density = 500.0
    lever_damping = 0.01
    limit = 0.6
    base_h = 0.03

    def _build_objects(self):
        h = self.lever_height
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("lever_base")
        blk = sapien.Pose(p=[0, 0, self.base_h / 2])
        root.add_box_collision(pose=blk, half_size=[0.03, 0.04, self.base_h / 2])
        root.add_box_visual(pose=blk, half_size=[0.03, 0.04, self.base_h / 2], material=_mat([0.35, 0.35, 0.4, 1]))
        lv = b.create_link_builder(root)
        lv.set_name("lever")
        bar = sapien.Pose(p=[0, 0, 0.006 + h / 2])  # the bar starts 6 mm above the hinge, the hinge 6 mm above the block: jointed links collide here
        lv.add_box_collision(pose=bar, half_size=[0.008, 0.008, h / 2], density=self.lever_density)
        lv.add_box_visual(pose=bar, half_size=[0.008, 0.008, h / 2], material=_mat([0.85, 0.85, 0.85, 1]))
        knob = sapien.Pose(p=[0, 0, 0.006 + h + 0.012])
        lv.add_sphere_collision(pose=knob, radius=0.014, density=self.lever_density)
        lv.add_sphere_visual(pose=knob, radius=0.014, material=_mat([0.9, 0.1, 0.1, 1]))
        lv.set_joint_name("lever_hinge")
        lv.set_joint_properties(type="revolute", limits=[[-self.limit, self.limit]], pose_in_parent=sapien.Pose(p=[0, 0, self.base_h + 0.006]),
                                pose_in_child=sapien.Pose(), friction=0.0, damping=self.lever_damping)
        b.initial_pose = sapien.Pose(p=[0.05, 0, 0])
        self.lever_art = b.build(name="lever", fix_root_link=True)
        _no_joint_friction(self.lever_art)
        self.mark = _visual_marker(self.scene, "lever_mark", half_size=[0.015, 0.015, 0.001])
        self.target = torch.zeros(self.num_envs)
        self.center = torch.zeros((self.num_envs, 3))
        self._knob_r = self.base_h + 0.006 + h + 0.012  # knob centre above the table when upright; distance from the hinge: h + 0.018

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            if self.target.device != torch.device(self.device):
                self.target, self.center = self.target.to(self.device), self.center.to(self.device)
            c = torch.zeros((b, 3))
            c[:, 0] = 0.0 + torch.rand(b) * 0.1
            c[:, 1] = (torch.rand(b) * 2 - 1) * 0.1
            self.center[env_idx] = c
            self.lever_art.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
            s = torch.where(torch.rand(b) < 0.5, -1.0, 1.0)
            self.lever_art.set_qpos((s * self.limit)[:, None])
            self.lever_art.set_qvel(torch.zeros((b, 1)))
            t = -s * self.limit
            self.target[env_idx] = t
            r = self.lever_height + 0.018
            mp = c.clone()
            mp[:, 1] -= r * torch.sin(t)  # under the knob's place at the target stop (rotation about +x moves +z toward -y)
            mp[:, 2] = 0.001
            self.mark.set_pose(Pose.create_from_pq(p=mp))
            self._reset_streak(env_idx)

    def _knob_pos(self):
        q = self.lever_art.qpos[:, 0]
        r = self.lever_height + 0.018
        p = self.center.clone()
        p[:, 1] -= r * torch.sin(q)
        p[:, 2] = self.base_h + 0.006 + r * torch.cos(q)
        return p

    def evaluate(self):
        q, qd = self.lever_art.qpos[:, 0], self.lever_art.qvel[:, 0]
        err = q - self.target
        ok = (torch.abs(err) < 0.1) & (torch.abs(qd) < 0.2)
        return {"success": self._hold(ok), "on_target": ok, "angle_err": err}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.lever_art.qpos[:, 0], self.lever_art.qvel[:, 0]
            kp = self._knob_pos()
            obs.update(lever_base=self.center, knob_pos=kp, tcp_to_knob=kp - self.agent.tcp.pose.p, lever=torch.stack([q, qd, self.target, info["angle_err"]], 1))
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        d = torch.linalg.norm(self._knob_pos() - self.agent.tcp.pose.p, axis=1)
        reach = 1 - torch.tanh(5 * d)
        flip = 1 - torch.abs(info["angle_err"]) / (2 * self.limit)
        still = (1 - torch.tanh(torch.abs(self.lever_art.qvel[:, 0]))) * info["on_target"]
        reward = reach + 3 * flip + still
        reward[info["success"]] = 5.0
        return reward


# ----------------------------------------------------------------------------------------------------------------------------------------------- lid
@register_env("KMN-Dyn-CloseLid-v1", max_episode_steps=100)
class CloseLidEnv(OpenLidEnv):
    """ The OpenLid box with the lid open on its 2.2 rad stop; push it back over vertical so that it falls shut. Success = lid angle < 0.05 rad and slower
    than 0.2 rad/s for the last 10 control steps."""

    close_angle = 0.05

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            self.lidbox.set_qpos(torch.full((b, 1), self.stop_angle))
            self.lidbox.set_qvel(torch.zeros((b, 1)))

    def evaluate(self):
        q, qd = self.lidbox.qpos[:, 0], self.lidbox.qvel[:, 0]
        ok = (q < self.close_angle) & (torch.abs(qd) < 0.2)
        return {"success": self._hold(ok), "closed": ok, "lid_angle": q}

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        d = torch.linalg.norm(self._lip_pos() - self.agent.tcp.pose.p, axis=1)
        reach = (1 - torch.tanh(5 * d)) * (info["lid_angle"] > 0.5)  # go to the lid while it is open
        shut = torch.clamp(1 - info["lid_angle"] / self.stop_angle, 0, 1)
        still = (1 - torch.tanh(torch.abs(self.lidbox.qvel[:, 0]))) * info["closed"]
        reward = reach + 3 * shut + still
        reward[info["success"]] = 5.0
        return reward


# ----------------------------------------------------------------------------------------------------------------------------------------------- drawer
@register_env("KMN-Dyn-OpenDrawer-v1", max_episode_steps=100)
class OpenDrawerEnv(_ArtBase):
    """ A drawer (2 drawer_half square, 6 cm high, density drawer_density) with a red handle (4 x 2.4 x 1.6 cm) on its face toward the robot, on a prismatic
    joint along -x (toward the robot; travel 0-0.16 m; damping drawer_damping) above a grey slab; closed at the start. Pull it out to the red mark beside it
    (open_min-open_max m). Success = within 6 mm of the mark and slower than 0.01 m/s for the last 10 control steps."""

    drawer_half = 0.05
    drawer_density = 300.0
    drawer_damping = 2.0
    travel = 0.16
    open_min = 0.06
    open_max = 0.14
    tol = 0.006
    joint_x = 0.06  # the drawer's centre when closed, from the slab's centre (far side)

    def _build_objects(self):
        a = self.drawer_half
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("drawer_slab")
        slab = sapien.Pose(p=[0, 0, 0.005])
        root.add_box_collision(pose=slab, half_size=[0.14, a, 0.005])
        root.add_box_visual(pose=slab, half_size=[0.14, a, 0.005], material=_mat([0.35, 0.35, 0.4, 1]))
        d = b.create_link_builder(root)
        d.set_name("drawer")
        d.add_box_collision(half_size=[a, a, 0.03], density=self.drawer_density)
        d.add_box_visual(half_size=[a, a, 0.03], material=_mat([0.55, 0.35, 0.2, 1]))
        hp = sapien.Pose(p=[-(a + 0.02), 0, 0.005])
        d.add_box_collision(pose=hp, half_size=[0.02, 0.012, 0.008], density=self.drawer_density)
        d.add_box_visual(pose=hp, half_size=[0.02, 0.012, 0.008], material=_mat([0.9, 0.1, 0.1, 1]))
        d.set_joint_name("drawer_slide")
        # the drawer floats 0.5 mm above the slab (jointed links collide); its link frame is world-aligned when closed, the joint axis points along -x
        d.set_joint_properties(type="prismatic", limits=[[0.0, self.travel]], pose_in_parent=sapien.Pose(p=[self.joint_x, 0, 0.01 + 0.0005 + 0.03], q=_RZ_180),
                               pose_in_child=sapien.Pose(q=_RZ_180), friction=0.0, damping=self.drawer_damping)
        b.initial_pose = sapien.Pose(p=[0.0, 0, 0])
        self.drawer_art = b.build(name="drawer", fix_root_link=True)
        self.drawer = self.drawer_art.links_map["drawer"]
        _no_joint_friction(self.drawer_art)
        self.mark = _visual_marker(self.scene, "drawer_mark", half_size=[0.003, 0.012, 0.001])
        self.target = torch.zeros(self.num_envs)
        self.center = torch.zeros((self.num_envs, 3))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            if self.target.device != torch.device(self.device):
                self.target, self.center = self.target.to(self.device), self.center.to(self.device)
            c = torch.zeros((b, 3))
            c[:, 0] = 0.0 + torch.rand(b) * 0.08
            c[:, 1] = (torch.rand(b) * 2 - 1) * 0.1
            self.center[env_idx] = c
            self.drawer_art.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
            self.drawer_art.set_qpos(torch.zeros((b, 1)))
            self.drawer_art.set_qvel(torch.zeros((b, 1)))
            t = self.open_min + torch.rand(b) * (self.open_max - self.open_min)
            self.target[env_idx] = t
            mp = c.clone()
            mp[:, 0] += self.joint_x - self.drawer_half - t  # where the drawer's front face (robot side) has to be
            mp[:, 1] += self.drawer_half + 0.02  # beside the slab
            mp[:, 2] = 0.001
            self.mark.set_pose(Pose.create_from_pq(p=mp))
            self._reset_streak(env_idx)

    def _handle_pos(self):
        q = self.drawer_art.qpos[:, 0]
        p = self.center.clone()
        p[:, 0] += self.joint_x - q - (self.drawer_half + 0.02)
        p[:, 2] = 0.01 + 0.0005 + 0.03 + 0.005
        return p

    def evaluate(self):
        q, qd = self.drawer_art.qpos[:, 0], self.drawer_art.qvel[:, 0]
        err = q - self.target
        ok = (torch.abs(err) < self.tol) & (torch.abs(qd) < 0.01)
        return {"success": self._hold(ok), "on_target": ok, "pos_err": err}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.drawer_art.qpos[:, 0], self.drawer_art.qvel[:, 0]
            hp = self._handle_pos()
            obs.update(drawer_center=self.center, handle_pos=hp, tcp_to_handle=hp - self.agent.tcp.pose.p, slide=torch.stack([q, qd, self.target, info["pos_err"]], 1))
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        d = torch.linalg.norm(self._handle_pos() - self.agent.tcp.pose.p, axis=1)
        reach = 1 - torch.tanh(5 * d)
        move = 1 - torch.tanh(20 * torch.abs(info["pos_err"]))
        still = (1 - torch.tanh(50 * torch.abs(self.drawer_art.qvel[:, 0]))) * info["on_target"]
        reward = reach + 2 * move + still
        reward[info["success"]] = 5.0
        return reward
