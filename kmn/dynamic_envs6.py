"""A sixth set of arm tasks for ManiSkill 3 (GPU-parallel, Panda gripper, fixed base on the table). Task definitions and parameters are our own design.
Scene, robot and cameras as kmn/dynamic_envs2.py (PushCube-v1's); every goal is visible.

  KMN-Dyn-SlidingDoor-v1  a 12 x 12 cm door panel on a floor rail (prismatic joint along -y, travel 0-0.16 m), closed at the start; slide it open by its red
                          handle to the red mark on the table (0.06-0.14 m): success = within 6 mm and slower than 0.01 m/s, for the last 10 control steps
  KMN-Dyn-RotateValve-v1  a three-spoke valve wheel (spokes 9 cm, one red) on a vertical axle; turn it by 1.0-2.0 rad (random direction) so that the red spoke
                          points at the red mark on the table: success = within 0.1 rad (modulo 2 pi) and slower than 0.2 rad/s, for the last 10 steps
  KMN-Dyn-RingOnPost-v1   a square ring (8 cm outside, 5 cm hole, 1.2 cm thick) lies on the table; put it over a thin post (r 8 mm, 9 cm high, on a base plate):
                          success = ring centre within 1.5 cm of the post axis, lowered below 4 cm above the plate, level (tilt < 25 deg) and slower than
                          0.05 m/s (fine insertion)

Variant knobs (class attributes, train_state_ppo.py --set k=v): sdoor_w, sdoor_density, sdoor_damping; spoke_len, valve_damping, valve_density;
ring_outer, ring_density, post_r, post_h.
  physics check: python scripts/check_art_envs.py [N] KMN-Dyn-SlidingDoor-v1,KMN-Dyn-RotateValve-v1,KMN-Dyn-RingOnPost-v1
"""
from typing import Any

import numpy as np
import sapien
import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import Array

from kmn.dynamic_envs2 import _RY_M90, _RY_P90, _ArtBase, _mat, _visual_marker, _yaw_q
from kmn.dynamic_envs4 import _no_joint_friction

_RZ_M90 = [0.7071068, 0.0, 0.0, -0.7071068]  # rotation about z by -90 deg: a joint frame whose x-axis points along -y


# ----------------------------------------------------------------------------------------------------------------------------------------------- sliding door
@register_env("KMN-Dyn-SlidingDoor-v1", max_episode_steps=100)
class SlidingDoorEnv(_ArtBase):
    """ A door panel (1 cm thick, 2 sdoor_w wide, 12 cm high, density sdoor_density) standing 0.5 mm above a grey floor rail (32 cm long, along y), on a
    prismatic joint along -y (travel 0-0.16 m, damping sdoor_damping), with a red handle on the robot side near its -y edge; closed at the start. Slide it to
    the red mark on the table. Success = within 6 mm of the mark and slower than 0.01 m/s for the last 10 control steps."""

    sdoor_w = 0.06
    sdoor_h = 0.06
    sdoor_density = 400.0
    sdoor_damping = 2.0
    travel = 0.16
    open_min = 0.06
    open_max = 0.14
    tol = 0.006

    def _build_objects(self):
        w, h = self.sdoor_w, self.sdoor_h
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("sdoor_rail")
        rail = sapien.Pose(p=[0, -0.03, 0.005])
        root.add_box_collision(pose=rail, half_size=[0.012, 0.16 + w / 2, 0.005])
        root.add_box_visual(pose=rail, half_size=[0.012, 0.16 + w / 2, 0.005], material=_mat([0.35, 0.35, 0.4, 1]))
        d = b.create_link_builder(root)
        d.set_name("sdoor")
        d.add_box_collision(half_size=[0.005, w, h], density=self.sdoor_density)
        d.add_box_visual(half_size=[0.005, w, h], material=_mat([0.55, 0.35, 0.2, 1]))
        hp = sapien.Pose(p=[-0.005 - 0.012, -w + 0.015, 0.0])
        d.add_box_collision(pose=hp, half_size=[0.012, 0.008, 0.025], density=self.sdoor_density)
        d.add_box_visual(pose=hp, half_size=[0.012, 0.008, 0.025], material=_mat([0.9, 0.1, 0.1, 1]))
        d.set_joint_name("sdoor_slide")
        # the panel's centre sits at y = +0.05 of the rail frame when closed; the joint axis points along -y; the child frame stays world-aligned
        d.set_joint_properties(type="prismatic", limits=[[0.0, self.travel]], pose_in_parent=sapien.Pose(p=[0, 0.05, 0.01 + 0.0005 + h], q=_RZ_M90),
                               pose_in_child=sapien.Pose(q=_RZ_M90), friction=0.0, damping=self.sdoor_damping)
        b.initial_pose = sapien.Pose(p=[0.1, 0, 0])
        self.sdoor_art = b.build(name="sliding_door", fix_root_link=True)
        _no_joint_friction(self.sdoor_art)
        self.mark = _visual_marker(self.scene, "sdoor_mark", half_size=[0.012, 0.003, 0.001])
        self.target = torch.zeros(self.num_envs)
        self.center = torch.zeros((self.num_envs, 3))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            if self.target.device != torch.device(self.device):
                self.target, self.center = self.target.to(self.device), self.center.to(self.device)
            c = torch.zeros((b, 3))
            c[:, 0] = 0.08 + torch.rand(b) * 0.08
            c[:, 1] = (torch.rand(b) * 2 - 1) * 0.06
            self.center[env_idx] = c
            self.sdoor_art.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
            self.sdoor_art.set_qpos(torch.zeros((b, 1)))
            self.sdoor_art.set_qvel(torch.zeros((b, 1)))
            t = self.open_min + torch.rand(b) * (self.open_max - self.open_min)
            self.target[env_idx] = t
            mp = c.clone()
            mp[:, 0] -= 0.04  # on the table in front of the rail, under where the handle has to be
            mp[:, 1] += 0.05 - self.sdoor_w + 0.015 - t
            mp[:, 2] = 0.001
            self.mark.set_pose(Pose.create_from_pq(p=mp))
            self._reset_streak(env_idx)

    def _handle_pos(self):
        q = self.sdoor_art.qpos[:, 0]
        p = self.center.clone()
        p[:, 0] += -0.017
        p[:, 1] += 0.05 - self.sdoor_w + 0.015 - q
        p[:, 2] = 0.01 + 0.0005 + self.sdoor_h
        return p

    def evaluate(self):
        q, qd = self.sdoor_art.qpos[:, 0], self.sdoor_art.qvel[:, 0]
        err = q - self.target
        ok = (torch.abs(err) < self.tol) & (torch.abs(qd) < 0.01)
        return {"success": self._hold(ok), "on_target": ok, "pos_err": err}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.sdoor_art.qpos[:, 0], self.sdoor_art.qvel[:, 0]
            hp = self._handle_pos()
            obs.update(rail_center=self.center, handle_pos=hp, tcp_to_handle=hp - self.agent.tcp.pose.p, slide=torch.stack([q, qd, self.target, info["pos_err"]], 1))
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        d = torch.linalg.norm(self._handle_pos() - self.agent.tcp.pose.p, axis=1)
        reach = 1 - torch.tanh(5 * d)
        move = 1 - torch.tanh(20 * torch.abs(info["pos_err"]))
        still = (1 - torch.tanh(50 * torch.abs(self.sdoor_art.qvel[:, 0]))) * info["on_target"]
        reward = reach + 2 * move + still
        reward[info["success"]] = 5.0
        return reward


# ----------------------------------------------------------------------------------------------------------------------------------------------- valve
@register_env("KMN-Dyn-RotateValve-v1", max_episode_steps=100)
class RotateValveEnv(_ArtBase):
    """(spoke geometry after ManiSkill's RotateValve / ROBEL valve, made larger for a gripper) Three capsule spokes (length spoke_len, r 1.2 cm, 120 deg
    apart, one red) on a vertical axle 6.5 cm above the table on a grey block; damping valve_damping. Turn it by 1.0-2.0 rad so that the red spoke points at
    the red mark on the table. Success = within 0.1 rad (modulo 2 pi) and slower than 0.2 rad/s for the last 10 control steps."""

    spoke_len = 0.09
    spoke_r = 0.012
    valve_density = 500.0
    valve_damping = 0.3
    axle_h = 0.065
    turn_min = 1.0
    turn_max = 2.0
    tol = 0.1

    def _build_objects(self):
        L = self.spoke_len
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("valve_base")
        blk = sapien.Pose(p=[0, 0, 0.015])
        root.add_box_collision(pose=blk, half_size=[0.025, 0.025, 0.015])
        root.add_box_visual(pose=blk, half_size=[0.025, 0.025, 0.015], material=_mat([0.35, 0.35, 0.4, 1]))
        root.add_cylinder_visual(pose=sapien.Pose(p=[0, 0, 0.03 + (self.axle_h - 0.03 - self.spoke_r) / 2], q=_RY_P90), radius=0.007,
                                 half_length=(self.axle_h - 0.03 - self.spoke_r) / 2, material=_mat([0.35, 0.35, 0.4, 1]))  # the axle, visual only
        v = b.create_link_builder(root)
        v.set_name("valve")
        for i in range(3):
            a = 2 * np.pi * i / 3
            pose = sapien.Pose(p=[np.cos(a) * L / 2, np.sin(a) * L / 2, 0], q=[np.cos(a / 2), 0, 0, np.sin(a / 2)])  # capsule along local x, rotated to angle a
            col = [0.9, 0.1, 0.1, 1] if i == 0 else [0.85, 0.85, 0.85, 1]
            v.add_capsule_collision(pose=pose, radius=self.spoke_r, half_length=L / 2, density=self.valve_density)
            v.add_capsule_visual(pose=pose, radius=self.spoke_r, half_length=L / 2, material=_mat(col))
        v.set_joint_name("valve_axle")
        # axis +z; the spokes' lowest point (axle_h - spoke_r) stays above the block (3 cm): jointed links collide here
        v.set_joint_properties(type="revolute", limits=[[-np.inf, np.inf]], pose_in_parent=sapien.Pose(p=[0, 0, self.axle_h], q=_RY_M90),
                               pose_in_child=sapien.Pose(q=_RY_M90), friction=0.0, damping=self.valve_damping)
        b.initial_pose = sapien.Pose(p=[0.05, 0, 0])
        self.valve_art = b.build(name="valve", fix_root_link=True)
        _no_joint_friction(self.valve_art)
        self.mark = _visual_marker(self.scene, "valve_mark", half_size=[0.02, 0.005, 0.001])
        self.target = torch.zeros(self.num_envs)
        self.center = torch.zeros((self.num_envs, 3))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            if self.target.device != torch.device(self.device):
                self.target, self.center = self.target.to(self.device), self.center.to(self.device)
            c = torch.zeros((b, 3))
            c[:, 0] = 0.02 + torch.rand(b) * 0.12
            c[:, 1] = (torch.rand(b) * 2 - 1) * 0.12
            self.center[env_idx] = c
            self.valve_art.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
            q0 = (torch.rand(b) * 2 - 1) * np.pi
            self.valve_art.set_qpos(q0[:, None])
            self.valve_art.set_qvel(torch.zeros((b, 1)))
            t = q0 + torch.where(torch.rand(b) < 0.5, -1.0, 1.0) * (self.turn_min + torch.rand(b) * (self.turn_max - self.turn_min))
            t = torch.atan2(torch.sin(t), torch.cos(t))
            self.target[env_idx] = t
            r = self.spoke_len + 0.035
            mp = c.clone()
            mp[:, 0] += r * torch.cos(t)
            mp[:, 1] += r * torch.sin(t)
            mp[:, 2] = 0.001
            self.mark.set_pose(Pose.create_from_pq(p=mp, q=_yaw_q(t)))
            self._reset_streak(env_idx)

    def _tip_pos(self):
        q = self.valve_art.qpos[:, 0]
        p = self.center.clone()
        p[:, 0] += 0.75 * self.spoke_len * torch.cos(q)
        p[:, 1] += 0.75 * self.spoke_len * torch.sin(q)
        p[:, 2] = self.axle_h
        return p

    def evaluate(self):
        q, qd = self.valve_art.qpos[:, 0], self.valve_art.qvel[:, 0]
        err = torch.atan2(torch.sin(q - self.target), torch.cos(q - self.target))  # PhysX wraps unlimited joint angles (TurnCrank check)
        ok = (torch.abs(err) < self.tol) & (torch.abs(qd) < 0.2)
        return {"success": self._hold(ok), "on_target": ok, "angle_err": err}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.valve_art.qpos[:, 0], self.valve_art.qvel[:, 0]
            tp = self._tip_pos()
            obs.update(valve_center=self.center, red_spoke=tp, tcp_to_red_spoke=tp - self.agent.tcp.pose.p,
                       valve=torch.stack([torch.cos(q), torch.sin(q), qd, torch.cos(self.target), torch.sin(self.target), info["angle_err"]], 1))
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # reaching any spoke is fine for turning; the red one is the simplest single point to reward
        d = torch.linalg.norm(self._tip_pos() - self.agent.tcp.pose.p, axis=1)
        reach = 1 - torch.tanh(5 * d)
        turn = 1 - torch.tanh(2 * torch.abs(info["angle_err"]))
        still = (1 - torch.tanh(torch.abs(self.valve_art.qvel[:, 0]))) * info["on_target"]
        reward = reach + 2 * turn + still
        reward[info["success"]] = 5.0
        return reward


# ----------------------------------------------------------------------------------------------------------------------------------------------- ring on post
@register_env("KMN-Dyn-RingOnPost-v1", max_episode_steps=100)
class RingOnPostEnv(_ArtBase):
    """ A square ring (outer half size ring_outer, bars 1.5 cm wide and 1.2 cm thick, density ring_density, orange) lies flat on the table; a grey post
    (radius post_r, height post_h) stands on a 7 x 7 x 0.8 cm base plate. Put the ring over the post. Success = ring centre within (hole half size - post_r -
    2 mm) of the post axis, ring lower than 4 cm above the plate, tilt < 25 deg and slower than 0.05 m/s."""

    ring_outer = 0.04
    ring_bar = 0.0075
    ring_th = 0.006
    ring_density = 500.0
    post_r = 0.008
    post_h = 0.09
    plate_th = 0.004

    def _build_objects(self):
        A, w, th = self.ring_outer, self.ring_bar, self.ring_th
        rb = self.scene.create_actor_builder()
        col = _mat([0.95, 0.55, 0.1, 1])
        for p, hs in (([A - w, 0, 0], [w, A, th]), ([-(A - w), 0, 0], [w, A, th]), ([0, A - w, 0], [A - 2 * w, w, th]), ([0, -(A - w), 0], [A - 2 * w, w, th])):
            rb.add_box_collision(pose=sapien.Pose(p=p), half_size=hs, density=self.ring_density)
            rb.add_box_visual(pose=sapien.Pose(p=p), half_size=hs, material=col)
        rb.initial_pose = sapien.Pose(p=[0, 0.1, th])
        self.ring = rb.build(name="ring")
        pb = self.scene.create_actor_builder()
        pb.add_box_collision(pose=sapien.Pose(p=[0, 0, self.plate_th / 2]), half_size=[0.035, 0.035, self.plate_th / 2])
        pb.add_box_visual(pose=sapien.Pose(p=[0, 0, self.plate_th / 2]), half_size=[0.035, 0.035, self.plate_th / 2], material=_mat([0.35, 0.35, 0.4, 1]))
        cp = sapien.Pose(p=[0, 0, self.plate_th + self.post_h / 2], q=_RY_P90)
        pb.add_cylinder_collision(pose=cp, radius=self.post_r, half_length=self.post_h / 2)
        pb.add_cylinder_visual(pose=cp, radius=self.post_r, half_length=self.post_h / 2, material=_mat([0.3, 0.3, 0.3, 1]))
        pb.initial_pose = sapien.Pose(p=[0.05, -0.1, 0])
        self.post = pb.build_kinematic(name="post")
        self.post_pos = torch.zeros((self.num_envs, 3))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            if self.post_pos.device != torch.device(self.device):
                self.post_pos = self.post_pos.to(self.device)
            pp = torch.zeros((b, 3))
            pp[:, 0] = 0.0 + torch.rand(b) * 0.1
            pp[:, 1] = -0.16 + torch.rand(b) * 0.1
            self.post_pos[env_idx] = pp
            self.post.set_pose(Pose.create_from_pq(p=pp))
            rp = torch.zeros((b, 3))
            rp[:, 0] = -0.04 + torch.rand(b) * 0.14
            rp[:, 1] = 0.06 + torch.rand(b) * 0.1
            rp[:, 2] = self.ring_th + 1e-4
            self.ring.set_pose(Pose.create_from_pq(p=rp, q=_yaw_q((torch.rand(b) * 2 - 1) * np.pi / 4)))
            self.ring.set_linear_velocity(torch.zeros((b, 3)))
            self.ring.set_angular_velocity(torch.zeros((b, 3)))

    def _ring_axis_z(self):
        q = self.ring.pose.q  # (w, x, y, z): z component of the ring's local z axis
        return 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2)

    def _grasp_point(self):
        q = self.ring.pose.q
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        ex = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1)  # the ring's local x axis in the world
        return self.ring.pose.p + (self.ring_outer - self.ring_bar) * ex

    def evaluate(self):
        rp = self.ring.pose.p
        dxy = torch.linalg.norm(rp[:, :2] - self.post_pos[:, :2], dim=1)
        hole = self.ring_outer - 2 * self.ring_bar
        around = dxy < hole - self.post_r - 0.002
        low = rp[:, 2] < self.plate_th + 0.04
        level = self._ring_axis_z() > np.cos(np.deg2rad(25))
        slow = torch.linalg.norm(self.ring.linear_velocity, dim=1) < 0.05
        grasped = self.agent.is_grasping(self.ring)
        return {"success": around & low & level & slow, "around": around, "is_grasped": grasped, "ring_post_xy": dxy}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            gp = self._grasp_point()
            obs.update(ring_pose=self.ring.pose.raw_pose, ring_vel=self.ring.linear_velocity, post_pos=self.post_pos, grasp_point=gp,
                       tcp_to_grasp=gp - self.agent.tcp.pose.p, ring_to_post=self.post_pos - self.ring.pose.p, is_grasped=info["is_grasped"].float()[:, None])
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # staged like ManiSkill's StackCube / PegInsertionSide rewards: reach a bar, grasp, bring the ring above the post, lower it around the post
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self._grasp_point() - self.agent.tcp.pose.p, dim=1))
        g = info["is_grasped"].float()
        above = self.post_pos.clone()
        above[:, 2] = self.plate_th + self.post_h + 0.03
        rp = self.ring.pose.p
        xy = info["ring_post_xy"]
        carry = (1 - torch.tanh(5 * torch.linalg.norm(rp - above, dim=1)))
        aligned = (xy < 0.01).float()
        lower = aligned * (1 - torch.tanh(10 * (rp[:, 2] - self.plate_th - 0.02).clamp(min=0)))
        reward = reach + g + 1.5 * torch.maximum(carry * g, aligned) + 1.5 * lower
        reward[info["success"]] = 5.0
        return reward
