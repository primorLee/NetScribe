"""A third set of arm tasks with jointed objects for ManiSkill 3 (GPU-parallel, Panda gripper, fixed base on the table).
Task definitions and parameters are our own design. Same scene, robot and cameras as kmn/dynamic_envs2.py (PushCube-v1's); every goal is visible in the images.

  KMN-Dyn-StopWheel-v1   a wheel (white disc with a red stripe on a vertical axle) spins freely at 4-8 rad/s; stop it: success = |speed| < 0.3 rad/s for the
                         last 10 control steps (the wheel may be held)
  KMN-Dyn-SpinWheel-v1   the same wheel at rest; spin it to the target speed (2-5 rad/s, either direction; shown by the distance between a black and a red mark
                         on the table, 2.5 cm per rad/s) and let go: success = | |speed| - target | < 0.5 rad/s and the tool point >= 5 cm outside the rim or
                         >= 5 cm above the disc, for the last 10 control steps
  KMN-Dyn-OpenLid-v1     a box whose lid is hinged along its far edge (red lip at the front edge, toward the robot); open it past vertical so that it falls
                         open onto its stop at 2.2 rad: success = lid angle > 1.9 rad and slower than 0.2 rad/s, for the last 10 control steps
  KMN-Dyn-StopCart-v1    a cart glides along a 0.37 m rail (prismatic joint along y, no friction) at 0.08-0.16 m/s from near one end toward the other; stop
                         it at the red mark beside the rail: success = within 5 mm and slower than 0.01 m/s, for the last 10 control steps

Variant knobs (class attributes, train_state_ppo.py --set k=v): wheel_radius, wheel_density, wheel_damping, speed_min / speed_max (StopWheel),
target_min / target_max (SpinWheel); lid_half, lid_density, hinge_damping; cart_half, cart_density, cart_damping, speed_min / speed_max (StopCart).
  physics check: python scripts/check_art_envs.py [N] KMN-Dyn-StopWheel-v1,KMN-Dyn-SpinWheel-v1,KMN-Dyn-OpenLid-v1,KMN-Dyn-StopCart-v1
"""
from typing import Any

import numpy as np
import sapien
import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import Array

from kmn.dynamic_envs2 import _RY_M90, _RY_P90, _RZ_90, _ArtBase, _mat, _visual_marker


def _free(art, links):
    """A freely spinning / gliding part has to keep its speed: PhysX gives every link 0.05 linear / angular damping, and set_joint_properties(friction=0.0)
    leaves the joint friction at 0.05 (both found in the pendulum check of kmn/dynamic_envs2.py)."""
    for link in links:
        for o in link._objs:
            o.linear_damping = 0.0
            o.angular_damping = 0.0
    for j in art.active_joints:
        for o in j._objs:
            o.friction = 0.0


# ----------------------------------------------------------------------------------------------------------------------------------------------- wheel
class _WheelBase(_ArtBase):
    """ A white disc (radius wheel_radius, 2 cm thick, density wheel_density) with a red stripe, so that its turning shows in the images, on a vertical
    axle: a fixed post (r 1.5 cm, post_h high) and the disc's revolute joint on top (no friction, damping wheel_damping)."""

    wheel_radius = 0.07
    wheel_density = 500.0
    wheel_damping = 0.0
    post_h = 0.04

    def _build_objects(self):
        R = self.wheel_radius
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("wheel_post")
        cyl = sapien.Pose(p=[0, 0, self.post_h / 2], q=_RY_P90)
        root.add_cylinder_collision(pose=cyl, radius=0.015, half_length=self.post_h / 2)
        root.add_cylinder_visual(pose=cyl, radius=0.015, half_length=self.post_h / 2, material=_mat([0.35, 0.35, 0.4, 1]))
        w = b.create_link_builder(root)
        w.set_name("wheel")
        disk = sapien.Pose(p=[0, 0, 0.011], q=_RY_P90)  # 1 mm above the post: jointed links collide with each other here (see the pendulum)
        w.add_cylinder_collision(pose=disk, radius=R, half_length=0.01, density=self.wheel_density)
        w.add_cylinder_visual(pose=disk, radius=R, half_length=0.01, material=_mat([0.92, 0.92, 0.92, 1]))
        w.add_box_visual(pose=sapien.Pose(p=[0.6 * R, 0, 0.0215]), half_size=[0.35 * R, 0.006, 0.001], material=_mat([0.9, 0.1, 0.1, 1]))
        w.set_joint_name("axle")
        w.set_joint_properties(type="revolute", limits=[[-np.inf, np.inf]], pose_in_parent=sapien.Pose(p=[0, 0, self.post_h], q=_RY_M90),
                               pose_in_child=sapien.Pose(q=_RY_M90), friction=0.0, damping=self.wheel_damping)
        b.initial_pose = sapien.Pose(p=[0.06, 0, 0])
        self.wheel_art = b.build(name="wheel", fix_root_link=True)
        self.wheel = self.wheel_art.links_map["wheel"]
        _free(self.wheel_art, [self.wheel])
        self.center = torch.zeros((self.num_envs, 3))

    def _place_wheel(self, env_idx):
        b = len(env_idx)
        if self.center.device != torch.device(self.device):
            self.center = self.center.to(self.device)
        c = torch.zeros((b, 3))
        c[:, 0] = 0.03 + torch.rand(b) * 0.09
        c[:, 1] = (torch.rand(b) * 2 - 1) * 0.12
        self.center[env_idx] = c
        self.wheel_art.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
        q0 = (torch.rand(b) * 2 - 1) * np.pi
        self.wheel_art.set_qpos(q0[:, None])
        return c

    def _rim(self):
        """Signed distance of the tool point from the rim in the xy plane (positive outside the disc) and its height above the disc's top."""
        tcp = self.agent.tcp.pose.p
        dxy = torch.linalg.norm(tcp[:, :2] - self.center[:, :2], axis=1)
        return dxy - self.wheel_radius, tcp[:, 2] - (self.post_h + 0.021)

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.wheel_art.qpos[:, 0], self.wheel_art.qvel[:, 0]
            obs.update(wheel_center=self.center, tcp_to_center=self.center - self.agent.tcp.pose.p,
                       wheel=torch.stack([torch.cos(q), torch.sin(q), qd, info["rim_dist"]], 1))
        return obs


@register_env("KMN-Dyn-StopWheel-v1", max_episode_steps=100)
class StopWheelEnv(_WheelBase):
    """ The wheel spins at speed_min-speed_max rad/s (random direction); stop it. Success = |speed| < 0.3 rad/s for the last 10 control steps."""

    speed_min = 4.0
    speed_max = 8.0
    rest_speed = 0.3

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._place_wheel(env_idx)
            w0 = torch.where(torch.rand(b) < 0.5, -1.0, 1.0) * (self.speed_min + torch.rand(b) * (self.speed_max - self.speed_min))
            self.wheel_art.set_qvel(w0[:, None])
            self._reset_streak(env_idx)

    def evaluate(self):
        qd = self.wheel_art.qvel[:, 0]
        rim, _ = self._rim()
        calm = torch.abs(qd) < self.rest_speed
        return {"success": self._hold(calm), "calm": calm, "speed": qd, "rim_dist": rim}

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        rim, dz = self._rim()
        reach = 1 - torch.tanh(5 * torch.sqrt(rim ** 2 + dz ** 2))
        calm = 1 - torch.tanh(0.5 * torch.abs(info["speed"]))
        reward = reach + 3 * calm
        reward[info["success"]] = 5.0
        return reward


@register_env("KMN-Dyn-SpinWheel-v1", max_episode_steps=100)
class SpinWheelEnv(_WheelBase):
    """ The wheel is at rest; spin it to the target speed (target_min-target_max rad/s, either direction) and let go. The target is the distance between
    a black and a red mark on the table in front of the wheel, 2.5 cm per rad/s. Success = | |speed| - target | < 0.5 rad/s and the tool point >= 5 cm
    outside the rim or >= 5 cm above the disc (check: the gripper's rest pose is 12 cm above most wheels), for the last 10 control steps."""

    target_min = 2.0
    target_max = 5.0
    speed_tol = 0.5
    away = 0.05

    def _build_objects(self):
        super()._build_objects()
        self.mark_0 = _visual_marker(self.scene, "speed_mark_0", half_size=[0.006, 0.006, 0.001], rgba=(0.05, 0.05, 0.05, 1))
        self.mark_t = _visual_marker(self.scene, "speed_mark_t", half_size=[0.006, 0.006, 0.001])
        self.target_speed = torch.zeros(self.num_envs)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            c = self._place_wheel(env_idx)
            self.wheel_art.set_qvel(torch.zeros((b, 1)))
            if self.target_speed.device != torch.device(self.device):
                self.target_speed = self.target_speed.to(self.device)
            t = self.target_min + torch.rand(b) * (self.target_max - self.target_min)
            self.target_speed[env_idx] = t
            p0 = c.clone()
            p0[:, 0] -= self.wheel_radius + 0.03  # in front of the wheel (robot side), left of its centre
            p0[:, 1] -= 0.065
            p0[:, 2] = 0.001
            pt = p0.clone()
            pt[:, 1] += 0.025 * t
            self.mark_0.set_pose(Pose.create_from_pq(p=p0))
            self.mark_t.set_pose(Pose.create_from_pq(p=pt))
            self._reset_streak(env_idx)

    def evaluate(self):
        qd = self.wheel_art.qvel[:, 0]
        rim, dz = self._rim()
        free = (rim >= self.away) | (dz >= self.away)
        on = (torch.abs(torch.abs(qd) - self.target_speed) < self.speed_tol) & free
        return {"success": self._hold(on), "on_target": on, "speed": qd, "rim_dist": rim, "free": free}

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs.update(target_speed=self.target_speed[:, None])
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        rim, dz = self._rim()
        spd = torch.abs(info["speed"])
        reach = (1 - torch.tanh(5 * torch.sqrt(rim ** 2 + dz ** 2))) * (spd < 0.5)  # go to the rim while the wheel stands still
        close = 1 - torch.tanh(torch.abs(spd - self.target_speed))
        reward = 0.5 * reach + 2 * close + close * info["free"].float()
        reward[info["success"]] = 5.0
        return reward


# ----------------------------------------------------------------------------------------------------------------------------------------------- lid
@register_env("KMN-Dyn-OpenLid-v1", max_episode_steps=100)
class OpenLidEnv(_ArtBase):
    """ A box (2 lid_half square, box_h high) whose lid (1 cm thick, density lid_density, with a red 2 cm lip at its front edge, toward the robot) is
    hinged along the far edge (axis along y, 5 mm behind the box and 6 mm above its top; limits 0-2.2 rad; damping hinge_damping). Open it past vertical so
    that it falls open onto its stop. Success = lid angle > 1.9 rad and slower than 0.2 rad/s for the last 10 control steps."""

    lid_half = 0.06
    lid_density = 500.0
    hinge_damping = 0.02
    box_h = 0.05
    open_angle = 1.9
    stop_angle = 2.2

    def _build_objects(self):
        h, a = self.box_h, self.lid_half
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("box")
        root.add_box_collision(pose=sapien.Pose(p=[0, 0, h / 2]), half_size=[a, a, h / 2])
        root.add_box_visual(pose=sapien.Pose(p=[0, 0, h / 2]), half_size=[a, a, h / 2], material=_mat([0.55, 0.35, 0.2, 1]))
        lid = b.create_link_builder(root)
        lid.set_name("lid")
        # in the lid's frame (origin on the hinge axis, world-aligned when closed) the plate lies forward of the axis (-x, toward the robot) and 1 mm above
        # the box when closed: jointed links collide, so they must not touch at the hinge
        plate = sapien.Pose(p=[-(a + 0.005), 0, 0])
        lid.add_box_collision(pose=plate, half_size=[a, a, 0.005], density=self.lid_density)
        lid.add_box_visual(pose=plate, half_size=[a, a, 0.005], material=_mat([0.1, 0.3, 0.9, 1]))
        lip = sapien.Pose(p=[-(2 * a + 0.005 + 0.01), 0, 0])
        lid.add_box_collision(pose=lip, half_size=[0.01, 0.025, 0.004], density=self.lid_density)
        lid.add_box_visual(pose=lip, half_size=[0.01, 0.025, 0.004], material=_mat([0.9, 0.1, 0.1, 1]))
        lid.set_joint_name("lid_hinge")
        lid.set_joint_properties(type="revolute", limits=[[0.0, self.stop_angle]], pose_in_parent=sapien.Pose(p=[a + 0.005, 0, h + 0.006], q=_RZ_90),
                                 pose_in_child=sapien.Pose(q=_RZ_90), friction=0.0, damping=self.hinge_damping)
        b.initial_pose = sapien.Pose(p=[0.07, 0, 0])
        self.lidbox = b.build(name="lidbox", fix_root_link=True)
        self.lid = self.lidbox.links_map["lid"]
        for j in self.lidbox.active_joints:
            for o in j._objs:
                o.friction = 0.0
        self.center = torch.zeros((self.num_envs, 3))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            if self.center.device != torch.device(self.device):
                self.center = self.center.to(self.device)
            c = torch.zeros((b, 3))
            c[:, 0] = 0.03 + torch.rand(b) * 0.08
            c[:, 1] = (torch.rand(b) * 2 - 1) * 0.12
            self.center[env_idx] = c
            self.lidbox.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
            self.lidbox.set_qpos(torch.zeros((b, 1)))
            self.lidbox.set_qvel(torch.zeros((b, 1)))
            self._reset_streak(env_idx)

    def _lip_pos(self):
        """The lip's centre: the hinge plus the lid rotated by its angle about +y (positive angles lift the front edge)."""
        q = self.lidbox.qpos[:, 0]
        d = 2 * self.lid_half + 0.015
        p = self.center.clone()
        p[:, 0] += self.lid_half + 0.005 - d * torch.cos(q)
        p[:, 2] = self.box_h + 0.006 + d * torch.sin(q)
        return p

    def evaluate(self):
        q, qd = self.lidbox.qpos[:, 0], self.lidbox.qvel[:, 0]
        ok = (q > self.open_angle) & (torch.abs(qd) < 0.2)
        return {"success": self._hold(ok), "open": ok, "lid_angle": q}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.lidbox.qpos[:, 0], self.lidbox.qvel[:, 0]
            lp = self._lip_pos()
            obs.update(box_center=self.center, lip_pos=lp, tcp_to_lip=lp - self.agent.tcp.pose.p, lid=torch.stack([torch.cos(q), torch.sin(q), qd], 1))
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        d = torch.linalg.norm(self._lip_pos() - self.agent.tcp.pose.p, axis=1)
        reach = (1 - torch.tanh(5 * d)) * (info["lid_angle"] < self.open_angle)
        lift = torch.clamp(info["lid_angle"] / self.open_angle, 0, 1)
        still = (1 - torch.tanh(torch.abs(self.lidbox.qvel[:, 0]))) * info["open"]
        reward = reach + 3 * lift + still
        reward[info["success"]] = 5.0
        return reward


# ----------------------------------------------------------------------------------------------------------------------------------------------- cart
@register_env("KMN-Dyn-StopCart-v1", max_episode_steps=100)
class StopCartEnv(_ArtBase):
    """ A cart (2 cart_half square, 3 cm tall, density cart_density) glides along a rail along y (prismatic joint, travel +-0.16 m, no friction, damping
    cart_damping) at speed_min-speed_max m/s from near one end toward the other; stop it at the red mark beside the rail (at least 6 cm from where it starts,
    in its direction of travel, never at the stop). Success = within 5 mm of the mark and slower than 0.01 m/s for the last 10 control steps."""

    cart_half = 0.02
    cart_density = 500.0
    cart_damping = 0.0
    travel = 0.16
    speed_min = 0.08
    speed_max = 0.16
    tol = 0.005

    def _build_objects(self):
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("cart_rail")
        rail = sapien.Pose(p=[0, 0, 0.01])
        root.add_box_collision(pose=rail, half_size=[0.02, self.travel + 0.025, 0.01])
        root.add_box_visual(pose=rail, half_size=[0.02, self.travel + 0.025, 0.01], material=_mat([0.35, 0.35, 0.4, 1]))
        k = b.create_link_builder(root)
        k.set_name("cart")
        k.add_box_collision(half_size=[self.cart_half, self.cart_half, 0.015], density=self.cart_density)
        k.add_box_visual(half_size=[self.cart_half, self.cart_half, 0.015], material=_mat([0.1, 0.6, 0.2, 1]))
        k.set_joint_name("cart_slide")
        k.set_joint_properties(type="prismatic", limits=[[-self.travel, self.travel]], pose_in_parent=sapien.Pose(p=[0, 0, 0.02 + 0.015 + 0.0005], q=_RZ_90),
                               pose_in_child=sapien.Pose(q=_RZ_90), friction=0.0, damping=self.cart_damping)
        b.initial_pose = sapien.Pose(p=[0.0, 0, 0])
        self.cart_rail = b.build(name="cart_rail", fix_root_link=True)
        self.cart = self.cart_rail.links_map["cart"]
        _free(self.cart_rail, [self.cart])
        self.mark = _visual_marker(self.scene, "cart_mark", half_size=[0.012, 0.003, 0.001])
        self.target = torch.zeros(self.num_envs)
        self.center = torch.zeros((self.num_envs, 3))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            if self.target.device != torch.device(self.device):
                self.target, self.center = self.target.to(self.device), self.center.to(self.device)
            c = torch.zeros((b, 3))
            c[:, 0] = -0.05 + torch.rand(b) * 0.13
            c[:, 1] = (torch.rand(b) * 2 - 1) * 0.04
            self.center[env_idx] = c
            self.cart_rail.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
            side = torch.where(torch.rand(b) < 0.5, -1.0, 1.0)  # starts near this end and glides toward the other
            q0 = side * (0.08 + torch.rand(b) * 0.06)
            v0 = -side * (self.speed_min + torch.rand(b) * (self.speed_max - self.speed_min))
            t = (torch.rand(b) * 2 - 1) * 0.12
            t = torch.where(torch.abs(t - q0) < 0.06, q0 - side * 0.08, t)  # at least 6 cm to go, in the direction of travel
            self.cart_rail.set_qpos(q0[:, None])
            self.cart_rail.set_qvel(v0[:, None])
            self.target[env_idx] = t
            mp = c.clone()
            mp[:, 0] += 0.02 + 0.012 + 0.004  # on the table right beside the rail, on the far side (never under the gripper)
            mp[:, 1] += t
            mp[:, 2] = 0.001
            self.mark.set_pose(Pose.create_from_pq(p=mp))
            self._reset_streak(env_idx)

    def evaluate(self):
        q, qd = self.cart_rail.qpos[:, 0], self.cart_rail.qvel[:, 0]
        err = q - self.target
        ok = (torch.abs(err) < self.tol) & (torch.abs(qd) < 0.01)
        return {"success": self._hold(ok), "on_target": ok, "pos_err": err, "speed": qd}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.cart_rail.qpos[:, 0], self.cart_rail.qvel[:, 0]
            kp = self.cart.pose.p
            obs.update(rail_center=self.center, cart_pos=kp, tcp_to_cart=kp - self.agent.tcp.pose.p, slide=torch.stack([q, qd, self.target, info["pos_err"]], 1))
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        d = torch.linalg.norm(self.cart.pose.p - self.agent.tcp.pose.p, axis=1)
        reach = 1 - torch.tanh(5 * d)
        move = 1 - torch.tanh(20 * torch.abs(info["pos_err"]))
        still = (1 - torch.tanh(50 * torch.abs(info["speed"]))) * info["on_target"]
        reward = reach + 2 * move + still
        reward[info["success"]] = 5.0
        return reward
