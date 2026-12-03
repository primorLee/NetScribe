"""A fifth set of arm tasks with jointed objects for ManiSkill 3 (GPU-parallel, Panda gripper, fixed base on the table).
Task definitions and parameters are our own design. Same scene, robot and cameras as kmn/dynamic_envs2.py (PushCube-v1's); every goal is visible.

  KMN-Dyn-OpenDoor-v1    a cabinet door (12 x 12 cm panel, red handle at its free edge, facing the robot) on a vertical hinge at its left edge; closed at the
                         start; pull it open toward the robot to the red mark on the table (0.6-1.3 rad): success = within 0.08 rad and slower than 0.2 rad/s,
                         for the last 10 control steps
  KMN-Dyn-CloseDoor-v1   the same door open at 1.0-1.5 rad; push it shut: success = angle < 0.05 rad and slower than 0.2 rad/s, for the last 10 control steps
  KMN-Dyn-TurnCrank-v1   a crank facing the robot (disk r 5 cm on a horizontal axle along x, 15 cm above the table, red knob at 4 cm radius); turn it by
                         2-4 rad (random direction) to the red mark on the plate behind it: success = within 0.1 rad and slower than 0.2 rad/s, for the last 10 steps

Variant knobs (class attributes, train_state_ppo.py --set k=v): door_w, door_density, door_damping; crank_radius, crank_density, crank_damping.
  physics check: python scripts/check_art_envs.py [N] KMN-Dyn-OpenDoor-v1,KMN-Dyn-CloseDoor-v1,KMN-Dyn-TurnCrank-v1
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


# ----------------------------------------------------------------------------------------------------------------------------------------------- door
@register_env("KMN-Dyn-OpenDoor-v1", max_episode_steps=100)
class OpenDoorEnv(_ArtBase):
    """ A door panel (1 cm thick, door_w wide, 12 cm high, density door_density) facing the robot, on a vertical hinge at its left end (seen from the
    robot, +y side), mounted on a grey post; damping door_damping, limits 0..1.6 rad (opening swings the free edge toward the robot). A red handle sits on the
    robot side near the free edge. Closed at the start; open it to the red mark on the table. Success = within 0.08 rad and slower than 0.2 rad/s for the last
    10 control steps."""

    door_w = 0.12
    door_h = 0.12
    door_density = 400.0
    door_damping = 0.3
    open_min = 0.6
    open_max = 1.3
    tol = 0.08

    def _build_objects(self):
        w, h = self.door_w, self.door_h
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("door_post")
        post = sapien.Pose(p=[0.02, 0.012, (h + 0.02) / 2])  # behind the hinge line (far side), so the panel never touches it
        root.add_box_collision(pose=post, half_size=[0.012, 0.008, (h + 0.02) / 2])
        root.add_box_visual(pose=post, half_size=[0.012, 0.008, (h + 0.02) / 2], material=_mat([0.35, 0.35, 0.4, 1]))
        d = b.create_link_builder(root)
        d.set_name("door")
        # child frame at the hinge (bottom of the left edge); the panel extends toward -y; opening = rotation about -z (free edge toward -x, the robot)
        panel = sapien.Pose(p=[0, -w / 2 - 0.003, h / 2])
        d.add_box_collision(pose=panel, half_size=[0.005, w / 2, h / 2], density=self.door_density)
        d.add_box_visual(pose=panel, half_size=[0.005, w / 2, h / 2], material=_mat([0.55, 0.35, 0.2, 1]))
        hp = sapien.Pose(p=[-0.005 - 0.012, -w + 0.015, h / 2])
        d.add_box_collision(pose=hp, half_size=[0.012, 0.008, 0.025], density=self.door_density)
        d.add_box_visual(pose=hp, half_size=[0.012, 0.008, 0.025], material=_mat([0.9, 0.1, 0.1, 1]))
        d.set_joint_name("door_hinge")
        # joint x-axis along -z (q = rotation about y by +90 deg): positive joint angle turns the panel clockwise seen from above, i.e. the free edge to -x
        d.set_joint_properties(type="revolute", limits=[[0.0, 1.6]], pose_in_parent=sapien.Pose(p=[0, 0, 0.003], q=_RY_P90),
                               pose_in_child=sapien.Pose(q=_RY_P90), friction=0.0, damping=self.door_damping)
        b.initial_pose = sapien.Pose(p=[0.1, 0.06, 0])
        self.door_art = b.build(name="door", fix_root_link=True)
        self.door = self.door_art.links_map["door"]
        _no_joint_friction(self.door_art)
        self.mark = _visual_marker(self.scene, "door_mark", half_size=[0.02, 0.005, 0.001])
        self.target = torch.zeros(self.num_envs)
        self.center = torch.zeros((self.num_envs, 3))

    def _place(self, env_idx):
        b = len(env_idx)
        if self.target.device != torch.device(self.device):
            self.target, self.center = self.target.to(self.device), self.center.to(self.device)
        c = torch.zeros((b, 3))
        c[:, 0] = 0.08 + torch.rand(b) * 0.08  # the hinge; the door spans y from c_y - door_w to c_y
        c[:, 1] = 0.0 + torch.rand(b) * 0.15
        self.center[env_idx] = c
        self.door_art.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
        return c

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            c = self._place(env_idx)
            self.door_art.set_qpos(torch.zeros((b, 1)))
            self.door_art.set_qvel(torch.zeros((b, 1)))
            t = self.open_min + torch.rand(b) * (self.open_max - self.open_min)
            self.target[env_idx] = t
            r = self.door_w + 0.03  # the mark lies just beyond the free edge's arc at the target angle
            mp = c.clone()
            mp[:, 0] -= r * torch.sin(t)
            mp[:, 1] -= r * torch.cos(t)
            mp[:, 2] = 0.001
            self.mark.set_pose(Pose.create_from_pq(p=mp, q=_yaw_q(-np.pi / 2 - t)))  # radial: the direction (-sin t, -cos t) from the hinge
            self._reset_streak(env_idx)

    def _handle_pos(self):
        q = self.door_art.qpos[:, 0]
        a, s = self.door_w - 0.015, 0.017  # handle centre in the door frame: (-s, -a) at angle 0
        p = self.center.clone()
        # clockwise rotation by q: (x, y) -> (x cos q + y sin q, -x sin q + y cos q)
        p[:, 0] += -s * torch.cos(q) - a * torch.sin(q)
        p[:, 1] += s * torch.sin(q) - a * torch.cos(q)
        p[:, 2] = 0.003 + self.door_h / 2
        return p

    def evaluate(self):
        q, qd = self.door_art.qpos[:, 0], self.door_art.qvel[:, 0]
        err = q - self.target
        ok = (torch.abs(err) < self.tol) & (torch.abs(qd) < 0.2)
        return {"success": self._hold(ok), "on_target": ok, "angle_err": err}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.door_art.qpos[:, 0], self.door_art.qvel[:, 0]
            hp = self._handle_pos()
            obs.update(hinge_pos=self.center, handle_pos=hp, tcp_to_handle=hp - self.agent.tcp.pose.p, door=torch.stack([q, qd, self.target, info["angle_err"]], 1))
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        d = torch.linalg.norm(self._handle_pos() - self.agent.tcp.pose.p, axis=1)
        reach = 1 - torch.tanh(5 * d)
        turn = 1 - torch.tanh(2 * torch.abs(info["angle_err"]))
        still = (1 - torch.tanh(torch.abs(self.door_art.qvel[:, 0]))) * info["on_target"]
        reward = reach + 2 * turn + still
        reward[info["success"]] = 5.0
        return reward


@register_env("KMN-Dyn-CloseDoor-v1", max_episode_steps=100)
class CloseDoorEnv(OpenDoorEnv):
    """ The OpenDoor door open at 1.0-1.5 rad; push it shut. Success = angle < 0.05 rad and slower than 0.2 rad/s for the last 10 control steps. The mark
    lies at the closed position of the free edge."""

    start_min = 1.0
    start_max = 1.5
    close_angle = 0.05

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            c = self._place(env_idx)
            q0 = self.start_min + torch.rand(b) * (self.start_max - self.start_min)
            self.door_art.set_qpos(q0[:, None])
            self.door_art.set_qvel(torch.zeros((b, 1)))
            self.target[env_idx] = 0.0
            mp = c.clone()
            mp[:, 0] -= 0.03  # in front of the closed door's free edge, parallel to it
            mp[:, 1] -= self.door_w - 0.02
            mp[:, 2] = 0.001
            self.mark.set_pose(Pose.create_from_pq(p=mp, q=_yaw_q(torch.full((b,), np.pi / 2))))
            self._reset_streak(env_idx)

    def evaluate(self):
        q, qd = self.door_art.qpos[:, 0], self.door_art.qvel[:, 0]
        ok = (q < self.close_angle) & (torch.abs(qd) < 0.2)
        return {"success": self._hold(ok), "on_target": ok, "angle_err": q}

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        q = self.door_art.qpos[:, 0]
        d = torch.linalg.norm(self._handle_pos() - self.agent.tcp.pose.p, axis=1)
        reach = (1 - torch.tanh(5 * d)) * (q > 0.3)  # go to the door while it is open (push its outside or pull the handle)
        shut = torch.clamp(1 - q / self.start_max, 0, 1)
        still = (1 - torch.tanh(torch.abs(self.door_art.qvel[:, 0]))) * info["on_target"]
        reward = reach + 3 * shut + still
        reward[info["success"]] = 5.0
        return reward


# ----------------------------------------------------------------------------------------------------------------------------------------------- crank
@register_env("KMN-Dyn-TurnCrank-v1", max_episode_steps=100)
class TurnCrankEnv(_ArtBase):
    """ A crank disk (radius crank_radius, 1.2 cm thick, density crank_density) on a horizontal axle along x, 15 cm above the table on a grey post, facing
    the robot, with a red knob (r 1.2 cm, 2 cm long, toward the robot) at 0.8 x radius; damping crank_damping. Turn it by 2-4 rad (random direction) so that
    the knob points at the red mark on the plate behind the disk. Success = within 0.1 rad and slower than 0.2 rad/s for the last 10 control steps."""

    crank_radius = 0.05
    crank_density = 400.0
    crank_damping = 0.2
    axle_h = 0.15
    turn_min = 2.0  # (the knob must end up pointing at the mark: modulo 2 pi)
    turn_max = 4.0
    tol = 0.1

    def _build_objects(self):
        R, H = self.crank_radius, self.axle_h
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("crank_post")
        post = sapien.Pose(p=[0.03, 0, (H + R + 0.01) / 2])
        root.add_box_collision(pose=post, half_size=[0.008, R + 0.012, (H + R + 0.01) / 2])  # the plate behind the disk (far side)
        root.add_box_visual(pose=post, half_size=[0.008, R + 0.012, (H + R + 0.01) / 2], material=_mat([0.35, 0.35, 0.4, 1]))
        k = b.create_link_builder(root)
        k.set_name("crank")
        disk = sapien.Pose(p=[0, 0, 0])  # cylinder axis = local x = the axle
        k.add_cylinder_collision(pose=disk, radius=R, half_length=0.006, density=self.crank_density)
        k.add_cylinder_visual(pose=disk, radius=R, half_length=0.006, material=_mat([0.85, 0.85, 0.85, 1]))
        kp = sapien.Pose(p=[-0.006 - 0.01, 0, 0.8 * R])
        k.add_cylinder_collision(pose=kp, radius=0.012, half_length=0.01, density=self.crank_density)
        k.add_cylinder_visual(pose=kp, radius=0.012, half_length=0.01, material=_mat([0.9, 0.1, 0.1, 1]))
        k.set_joint_name("crank_axle")
        # joint x-axis = world x; the disk sits 1.4 cm in front of the plate (jointed links collide here)
        k.set_joint_properties(type="revolute", limits=[[-np.inf, np.inf]], pose_in_parent=sapien.Pose(p=[0.03 - 0.008 - 0.014, 0, H]),
                               pose_in_child=sapien.Pose(), friction=0.0, damping=self.crank_damping)
        b.initial_pose = sapien.Pose(p=[0.1, 0, 0])
        self.crank_art = b.build(name="crank", fix_root_link=True)
        _no_joint_friction(self.crank_art)
        self.mark = _visual_marker(self.scene, "crank_mark", radius=0.009)
        self.target = torch.zeros(self.num_envs)
        self.center = torch.zeros((self.num_envs, 3))
        self._jx = 0.03 - 0.008 - 0.014

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            if self.target.device != torch.device(self.device):
                self.target, self.center = self.target.to(self.device), self.center.to(self.device)
            c = torch.zeros((b, 3))
            c[:, 0] = 0.08 + torch.rand(b) * 0.08  # (check: from 0.06 on, 4% of the layouts touched the gripper's rest pose)
            c[:, 1] = (torch.rand(b) * 2 - 1) * 0.12
            self.center[env_idx] = c
            self.crank_art.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
            q0 = (torch.rand(b) * 2 - 1) * np.pi
            self.crank_art.set_qpos(q0[:, None])
            self.crank_art.set_qvel(torch.zeros((b, 1)))
            t = q0 + torch.where(torch.rand(b) < 0.5, -1.0, 1.0) * (self.turn_min + torch.rand(b) * (self.turn_max - self.turn_min))
            self.target[env_idx] = t
            mp = self._ring(c, t, self.crank_radius + 0.008)
            mp[:, 0] = c[:, 0] + 0.03 - 0.008 - 0.001  # on the plate's face toward the robot
            self.mark.set_pose(Pose.create_from_pq(p=mp))
            self._reset_streak(env_idx)

    def _ring(self, c, ang, r):
        """Points on a circle around the axle: rotation about +x by ang takes +z to -y."""
        p = c.clone()
        p[:, 0] = c[:, 0] + self._jx
        p[:, 1] = c[:, 1] - r * torch.sin(ang)
        p[:, 2] = self.axle_h + r * torch.cos(ang)
        return p

    def _knob_pos(self):
        p = self._ring(self.center, self.crank_art.qpos[:, 0], 0.8 * self.crank_radius)
        p[:, 0] -= 0.016
        return p

    def evaluate(self):
        q, qd = self.crank_art.qpos[:, 0], self.crank_art.qvel[:, 0]
        # (check) PhysX wraps the unlimited joint's angle (targets beyond 2 pi failed the oracle test): compare angles modulo 2 pi, i.e. the knob has
        # to point at the mark; the wrapped distance from the start is still >= 2 pi - 4 = 2.28 rad
        err = torch.atan2(torch.sin(q - self.target), torch.cos(q - self.target))
        ok = (torch.abs(err) < self.tol) & (torch.abs(qd) < 0.2)
        return {"success": self._hold(ok), "on_target": ok, "angle_err": err}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.crank_art.qpos[:, 0], self.crank_art.qvel[:, 0]
            kp = self._knob_pos()
            obs.update(axle_pos=self.center, knob_pos=kp, tcp_to_knob=kp - self.agent.tcp.pose.p,
                       crank=torch.stack([torch.cos(q), torch.sin(q), qd, torch.cos(self.target), torch.sin(self.target), info["angle_err"]], 1))
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        d = torch.linalg.norm(self._knob_pos() - self.agent.tcp.pose.p, axis=1)
        reach = 1 - torch.tanh(5 * d)
        turn = 1 - torch.tanh(torch.abs(info["angle_err"]))
        still = (1 - torch.tanh(torch.abs(self.crank_art.qvel[:, 0]))) * info["on_target"]
        reward = reach + 2 * turn + still
        reward[info["success"]] = 5.0
        return reward
