"""More arm tasks with jointed objects for ManiSkill 3 (GPU-parallel, Panda gripper, fixed base on the table).
Task definitions and parameters are our own design. Scene, robot pose and cameras are PushCube-v1's (robot base at x = -0.615 looking along +x, the base camera
and the hand camera), so the visual-student pipeline works unchanged; the goal of every task is visible in the images (markers).

  KMN-Dyn-StopPendulum-v1   a pendulum (ball on a rod, hinged above the table, swinging across in front of the robot, 0.3-0.6 rad) has to be brought to rest
                            hanging down: success = its swing amplitude (from the energy) < 0.1 rad for the last 10 control steps
  KMN-Dyn-SwingPendulum-v1  the same pendulum at rest; strike it so that it swings freely with the amplitude shown by two red markers (0.5-0.9 rad): success =
                            amplitude within 0.08 rad of the target and the gripper at least 0.08 m from the ball, for the last 10 control steps
  KMN-Dyn-TurnDial-v1       a knob on a vertical hinge with a one-sided pointer (red tip); turn it by 0.6-1.6 rad to the red mark on the table and leave it there:
                            success = within 0.05 rad and slower than 0.2 rad/s, for the last 10 control steps
  KMN-Dyn-SetSlider-v1      a knob on a 0.3 m rail (prismatic joint along y); slide it to the red mark beside the rail: success = within 4 mm and slower than
                            0.01 m/s, for the last 10 control steps

The ids start with KMN-Dyn- so that train_state_ppo.py / distill_vision_ppo.py load them through kmn.dynamic_envs (which imports this module).
Variant knobs (class attributes, train_state_ppo.py --set k=v): rod_length, bob_radius, bob_density, amp_min / amp_max, pend_damping; dial_damping,
dial_friction; slider_damping, slider_friction, knob_half.
  physics check: python scripts/check_art_envs.py [N]
"""
from typing import Any

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import Array

G = 9.81
_RY_M90 = [0.7071068, 0.0, -0.7071068, 0.0]  # rotation about y by -90 deg: a joint frame whose x-axis (SAPIEN's joint axis) points along +z
_RZ_90 = [0.7071068, 0.0, 0.0, 0.7071068]  # rotation about z by +90 deg: joint x-axis along +y
_RY_P90 = [0.7071068, 0.0, 0.7071068, 0.0]  # capsule (local x-axis) standing upright


def _big_gpu_memory():
    from kmn.dynamic_envs import _big_gpu_memory as f

    return f()


def _mat(rgba):
    return sapien.render.RenderMaterial(base_color=rgba)


def _visual_marker(scene, name, half_size=None, radius=None, rgba=(0.9, 0.1, 0.1, 1)):
    b = scene.create_actor_builder()
    if radius is not None:
        b.add_sphere_visual(radius=radius, material=_mat(list(rgba)))
    else:
        b.add_box_visual(half_size=half_size, material=_mat(list(rgba)))
    b.initial_pose = sapien.Pose(p=[0, 0, 0.5])
    return b.build_kinematic(name=name)


def _yaw_q(yaw):
    """Quaternions (w, x, y, z) of rotations about z, yaw [b]."""
    q = torch.zeros((yaw.shape[0], 4), device=yaw.device)
    q[:, 0] = torch.cos(yaw / 2)
    q[:, 3] = torch.sin(yaw / 2)
    return q


class _ArtBase(PushCubeEnv):
    """PushCube-v1's table, robot and cameras without its cube and goal; subclasses build a jointed object. Success needs `hold_steps` consecutive steps."""

    hold_steps = 10

    @property
    def _default_sim_config(self):
        return _big_gpu_memory()

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self._build_objects()
        self._streak = torch.zeros(self.num_envs)

    def _hold(self, ok):
        if self._streak.device != ok.device:
            self._streak = self._streak.to(ok.device)
        self._streak = torch.where(ok, self._streak + 1, torch.zeros_like(self._streak))
        return self._streak >= self.hold_steps

    def _reset_streak(self, env_idx):
        if self._streak.device != torch.device(self.device):
            self._streak = self._streak.to(self.device)
        self._streak[env_idx] = 0

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 5.0


# ----------------------------------------------------------------------------------------------------------------------------------------------- pendulum
class _PendulumBase(_ArtBase):
    """A ball (radius bob_radius) on a thin rod of length rod_length, hinged at a pivot 0.45 m above the table; the hinge axis is the world x-axis (the robot's
    viewing direction), so the ball swings across in front of the robot in the y-z plane. Angle q = 0 hanging down."""

    rod_length = 0.25
    bob_radius = 0.03
    bob_density = 1000.0
    rod_radius = 0.006
    rod_density = 1000.0
    pivot_height = 0.45
    pend_damping = 0.0005

    def _build_objects(self):
        L, r = self.rod_length, self.bob_radius
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("pivot")
        # (check) links joined by a joint DO collide here: the rod's end inside this block jammed the hinge (the pendulum stopped dead at -0.08 rad), so the
        # block sits 1.8 cm above the hinge and the rod ends 1.5 cm below it
        blk = sapien.Pose(p=[0, 0, 0.03])
        root.add_box_collision(pose=blk, half_size=[0.03, 0.012, 0.012])
        root.add_box_visual(pose=blk, half_size=[0.03, 0.012, 0.012], material=_mat([0.3, 0.3, 0.3, 1]))
        root.add_cylinder_visual(pose=sapien.Pose(q=[1, 0, 0, 0]), radius=0.003, half_length=0.03, material=_mat([0.3, 0.3, 0.3, 1]))  # the axle, visual only
        arm = b.create_link_builder(root)
        arm.set_name("bob")
        arm.add_sphere_collision(radius=r, density=self.bob_density)
        arm.add_sphere_visual(radius=r, material=_mat([0.1, 0.3, 0.9, 1]))
        half = (L - 0.015 - r) / 2
        cap = sapien.Pose(p=[0, 0, r + half], q=_RY_P90)
        arm.add_capsule_collision(pose=cap, radius=self.rod_radius, half_length=half, density=self.rod_density)
        arm.add_capsule_visual(pose=cap, radius=self.rod_radius, half_length=half, material=_mat([0.6, 0.6, 0.6, 1]))
        arm.set_joint_name("hinge")
        arm.set_joint_properties(type="revolute", limits=[[-np.inf, np.inf]], pose_in_parent=sapien.Pose(), pose_in_child=sapien.Pose(p=[0, 0, L]),
                                 friction=0.0, damping=self.pend_damping)
        b.initial_pose = sapien.Pose(p=[0.15, 0, self.pivot_height])
        self.pend = b.build(name="pendulum", fix_root_link=True)
        self.bob = self.pend.links_map["bob"]
        for o in self.bob._objs:  # PhysX gives every link 0.05 linear / angular damping (air drag); a free swing should keep its amplitude
            o.linear_damping = 0.0
            o.angular_damping = 0.0
        for j in self.pend.active_joints:  # (check) set_joint_properties(friction=0.0) left the joint friction at 0.05: PhysX scales it with the joint
            for o in j._objs:  # force, largest at the bottom of the swing, and the pendulum stopped dead there after half a swing
                o.friction = 0.0
        # compound pendulum: I about the hinge and m*d (mass times distance of the centre of mass), for the amplitude from the energy
        mb = self.bob_density * 4.0 / 3.0 * np.pi * r ** 3
        lc = 2 * half
        mr = self.rod_density * (np.pi * self.rod_radius ** 2 * lc + 4.0 / 3.0 * np.pi * self.rod_radius ** 3)
        dr = L - (r + half)  # the rod's centre lies (r + half) above the ball's centre, i.e. this far below the hinge
        self._I = mb * L ** 2 + 0.4 * mb * r ** 2 + mr * (lc ** 2 / 12 + dr ** 2)
        self._md = mb * L + mr * dr
        self.pivot_pos = torch.zeros((self.num_envs, 3))

    def _place_pendulum(self, env_idx):
        b = len(env_idx)
        p = torch.zeros((b, 3))
        p[:, 0] = 0.12 + torch.rand(b) * 0.06  # 0.12-0.18 m in front of the table centre: clear of the gripper's rest pose
        p[:, 1] = (torch.rand(b) * 2 - 1) * 0.08
        p[:, 2] = self.pivot_height
        if self.pivot_pos.device != torch.device(self.device):
            self.pivot_pos = self.pivot_pos.to(self.device)
        self.pivot_pos[env_idx] = p
        self.pend.set_pose(Pose.create_from_pq(p=p, q=[1, 0, 0, 0]))
        return p

    def _angle(self):
        return self.pend.qpos[:, 0], self.pend.qvel[:, 0]

    def _amplitude(self):
        """The amplitude the pendulum would reach swinging freely from its current state (energy conservation), in rad; pi when it would go over the top."""
        q, qd = self._angle()
        c = torch.cos(q) - self._I * qd ** 2 / (2 * self._md * G)
        return torch.arccos(torch.clamp(c, -1.0, 1.0))

    def _bob_at(self, ang):
        """Ball centre for angles ang [n] (same envs as pivot_pos)."""
        p = self.pivot_pos.clone()
        p[:, 1] += self.rod_length * torch.sin(ang)
        p[:, 2] -= self.rod_length * torch.cos(ang)
        return p

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self._angle()
            obs.update(bob_pos=self.bob.pose.p, bob_vel=self.bob.linear_velocity, pivot_pos=self.pivot_pos, hinge=torch.stack([q, qd, info["amplitude"]], 1),
                       tcp_to_bob=self.bob.pose.p - self.agent.tcp.pose.p)
        return obs


@register_env("KMN-Dyn-StopPendulum-v1", max_episode_steps=100)
class StopPendulumEnv(_PendulumBase):
    """ The pendulum swings at the start (amplitude amp_min-amp_max, random phase); bring it to rest hanging down. Success = amplitude < 0.1 rad for the
    last 10 control steps (the ball may be held)."""

    amp_min = 0.3
    amp_max = 0.6
    rest_amp = 0.1

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._place_pendulum(env_idx)
            A = self.amp_min + torch.rand(b) * (self.amp_max - self.amp_min)
            ph = torch.rand(b) * 2 * np.pi
            w = float(np.sqrt(self._md * G / self._I))
            self.pend.set_qpos((A * torch.cos(ph))[:, None])
            self.pend.set_qvel((-A * w * torch.sin(ph))[:, None])
            self._reset_streak(env_idx)

    def evaluate(self):
        amp = self._amplitude()
        calm = amp < self.rest_amp
        return {"success": self._hold(calm), "calm": calm, "amplitude": amp}

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        d = torch.linalg.norm(self.bob.pose.p - self.agent.tcp.pose.p, axis=1)
        reach = 1 - torch.tanh(5 * d)
        calm = 1 - torch.tanh(3 * info["amplitude"])
        reward = reach + 3 * calm
        reward[info["success"]] = 5.0
        return reward


@register_env("KMN-Dyn-SwingPendulum-v1", max_episode_steps=100)
class SwingPendulumEnv(_PendulumBase):
    """ The pendulum hangs at rest; strike / push it so that it swings freely with the target amplitude (amp_min-amp_max), shown by two red markers at the
    ball's turning points. Success = |amplitude - target| < 0.08 rad and the gripper >= 0.08 m from the ball, for the last 10 control steps."""

    amp_min = 0.5
    amp_max = 0.9
    amp_tol = 0.08
    away = 0.08

    def _build_objects(self):
        super()._build_objects()
        self.mark_l = _visual_marker(self.scene, "amp_mark_l", radius=0.012)
        self.mark_r = _visual_marker(self.scene, "amp_mark_r", radius=0.012)
        self.target_amp = torch.zeros(self.num_envs)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            p = self._place_pendulum(env_idx)
            self.pend.set_qpos(torch.zeros((b, 1)))
            self.pend.set_qvel(torch.zeros((b, 1)))
            if self.target_amp.device != torch.device(self.device):
                self.target_amp = self.target_amp.to(self.device)
            a = self.amp_min + torch.rand(b) * (self.amp_max - self.amp_min)
            self.target_amp[env_idx] = a
            for m, s in ((self.mark_l, -1.0), (self.mark_r, 1.0)):
                mp = p.clone()
                mp[:, 1] += s * self.rod_length * torch.sin(a)
                mp[:, 2] -= self.rod_length * torch.cos(a)
                mp[:, 0] -= self.bob_radius + 0.02  # just in front of the swing plane (toward the robot), so the ball never hides it
                m.set_pose(Pose.create_from_pq(p=mp))
            self._reset_streak(env_idx)

    def evaluate(self):
        amp = self._amplitude()
        d = torch.linalg.norm(self.bob.pose.p - self.agent.tcp.pose.p, axis=1)
        on = (torch.abs(amp - self.target_amp) < self.amp_tol) & (d >= self.away)
        return {"success": self._hold(on), "on_target": on, "amplitude": amp, "tcp_bob_dist": d}

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs.update(target_amp=self.target_amp[:, None])
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        err = torch.abs(info["amplitude"] - self.target_amp)
        reach = (1 - torch.tanh(5 * info["tcp_bob_dist"])) * (info["amplitude"] < 0.2)  # go to the ball while it hangs still
        amp = 1 - torch.tanh(4 * err)
        away = (info["tcp_bob_dist"] >= self.away).float()
        reward = 0.5 * reach + 2 * amp + amp * away
        reward[info["success"]] = 5.0
        return reward


# ----------------------------------------------------------------------------------------------------------------------------------------------- dial
@register_env("KMN-Dyn-TurnDial-v1", max_episode_steps=100)
class TurnDialEnv(_ArtBase):
    """ A knob on a vertical hinge (base: cylinder r 0.045 m, h 0.04 m) with a one-sided pointer bar (0.04 m long, red tip). Turn it by 0.6-1.6 rad (random
    direction) to the red mark on the table and leave it there. Success = |angle - target| < 0.05 rad and |speed| < 0.2 rad/s for the last 10 control steps."""

    base_h = 0.04
    dial_damping = 0.5
    dial_friction = 0.05
    turn_min = 0.6
    turn_max = 1.6
    tol = 0.05

    def _build_objects(self):
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("dial_base")
        cyl = sapien.Pose(p=[0, 0, self.base_h / 2], q=_RY_P90)
        root.add_cylinder_collision(pose=cyl, radius=0.045, half_length=self.base_h / 2)
        root.add_cylinder_visual(pose=cyl, radius=0.045, half_length=self.base_h / 2, material=_mat([0.35, 0.35, 0.4, 1]))
        knob = b.create_link_builder(root)
        knob.set_name("knob")
        disk = sapien.Pose(p=[0, 0, 0.007], q=_RY_P90)  # 1 mm above the base: jointed links collide with each other here (see the pendulum)
        knob.add_cylinder_collision(pose=disk, radius=0.04, half_length=0.006, density=500)
        knob.add_cylinder_visual(pose=disk, radius=0.04, half_length=0.006, material=_mat([0.85, 0.85, 0.85, 1]))
        bar = sapien.Pose(p=[0.02, 0, 0.013 + 0.015])
        knob.add_box_collision(pose=bar, half_size=[0.02, 0.008, 0.015], density=500)
        knob.add_box_visual(pose=bar, half_size=[0.02, 0.008, 0.015], material=_mat([0.15, 0.15, 0.15, 1]))
        tip = sapien.Pose(p=[0.036, 0, 0.013 + 0.031])
        knob.add_box_visual(pose=tip, half_size=[0.004, 0.0085, 0.002], material=_mat([0.9, 0.1, 0.1, 1]))
        knob.set_joint_name("dial")
        knob.set_joint_properties(type="revolute", limits=[[-np.inf, np.inf]], pose_in_parent=sapien.Pose(p=[0, 0, self.base_h], q=_RY_M90),
                                  pose_in_child=sapien.Pose(q=_RY_M90), friction=self.dial_friction, damping=self.dial_damping)
        b.initial_pose = sapien.Pose(p=[0.0, 0, 0])
        self.dial = b.build(name="dial", fix_root_link=True)
        self.knob = self.dial.links_map["knob"]
        self.mark = _visual_marker(self.scene, "dial_mark", half_size=[0.022, 0.006, 0.001])
        self.target = torch.zeros(self.num_envs)
        self.center = torch.zeros((self.num_envs, 3))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            if self.target.device != torch.device(self.device):
                self.target, self.center = self.target.to(self.device), self.center.to(self.device)
            c = torch.zeros((b, 3))
            c[:, 0] = -0.05 + torch.rand(b) * 0.15
            c[:, 1] = (torch.rand(b) * 2 - 1) * 0.15
            self.center[env_idx] = c
            self.dial.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
            q0 = (torch.rand(b) * 2 - 1) * np.pi
            self.dial.set_qpos(q0[:, None])
            self.dial.set_qvel(torch.zeros((b, 1)))
            t = q0 + torch.where(torch.rand(b) < 0.5, -1.0, 1.0) * (self.turn_min + torch.rand(b) * (self.turn_max - self.turn_min))
            self.target[env_idx] = t
            mp = c.clone()
            mp[:, 0] += 0.075 * torch.cos(t)
            mp[:, 1] += 0.075 * torch.sin(t)
            mp[:, 2] = 0.001
            self.mark.set_pose(Pose.create_from_pq(p=mp, q=_yaw_q(t)))
            self._reset_streak(env_idx)

    def _handle_pos(self):
        q = self.dial.qpos[:, 0]
        p = self.center.clone()
        p[:, 0] += 0.02 * torch.cos(q)
        p[:, 1] += 0.02 * torch.sin(q)
        p[:, 2] = self.base_h + 0.028
        return p

    def evaluate(self):
        q, qd = self.dial.qpos[:, 0], self.dial.qvel[:, 0]
        err = q - self.target
        ok = (torch.abs(err) < self.tol) & (torch.abs(qd) < 0.2)
        return {"success": self._hold(ok), "on_target": ok, "angle_err": err}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.dial.qpos[:, 0], self.dial.qvel[:, 0]
            h = self._handle_pos()
            obs.update(dial_center=self.center, handle_pos=h, tcp_to_handle=h - self.agent.tcp.pose.p,
                       dial=torch.stack([torch.cos(q), torch.sin(q), qd, torch.cos(self.target), torch.sin(self.target), info["angle_err"]], 1))
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        d = torch.linalg.norm(self._handle_pos() - self.agent.tcp.pose.p, axis=1)
        reach = 1 - torch.tanh(5 * d)
        turn = 1 - torch.tanh(2 * torch.abs(info["angle_err"]))
        still = (1 - torch.tanh(torch.abs(self.dial.qvel[:, 0]))) * info["on_target"]
        reward = reach + 2 * turn + still
        reward[info["success"]] = 5.0
        return reward


# ----------------------------------------------------------------------------------------------------------------------------------------------- slider
@register_env("KMN-Dyn-SetSlider-v1", max_episode_steps=100)
class SetSliderEnv(_ArtBase):
    """ A knob (0.03 x 0.03 x 0.05 m) on a 0.32 m rail along y (prismatic joint, travel +-0.13 m); slide it to the red mark beside the rail. Success =
    within 4 mm of the mark and slower than 0.01 m/s for the last 10 control steps."""

    slider_damping = 2.0
    slider_friction = 0.05
    knob_half = 0.015
    travel = 0.13
    tol = 0.004

    def _build_objects(self):
        b = self.scene.create_articulation_builder()
        root = b.create_link_builder()
        root.set_name("rail")
        root.add_box_collision(pose=sapien.Pose(p=[0, 0, 0.01]), half_size=[0.02, 0.16, 0.01])
        root.add_box_visual(pose=sapien.Pose(p=[0, 0, 0.01]), half_size=[0.02, 0.16, 0.01], material=_mat([0.35, 0.35, 0.4, 1]))
        k = b.create_link_builder(root)
        k.set_name("slider_knob")
        k.add_box_collision(half_size=[self.knob_half, self.knob_half, 0.025], density=500)
        k.add_box_visual(half_size=[self.knob_half, self.knob_half, 0.025], material=_mat([0.1, 0.3, 0.9, 1]))
        k.set_joint_name("slide")
        k.set_joint_properties(type="prismatic", limits=[[-self.travel, self.travel]], pose_in_parent=sapien.Pose(p=[0, 0, 0.02 + 0.025 + 0.0005], q=_RZ_90),
                               pose_in_child=sapien.Pose(q=_RZ_90), friction=self.slider_friction, damping=self.slider_damping)
        b.initial_pose = sapien.Pose(p=[0.0, 0, 0])
        self.slider = b.build(name="slider", fix_root_link=True)
        self.sknob = self.slider.links_map["slider_knob"]
        self.mark = _visual_marker(self.scene, "slider_mark", half_size=[0.012, 0.003, 0.001])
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
            c[:, 1] = (torch.rand(b) * 2 - 1) * 0.05
            self.center[env_idx] = c
            self.slider.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
            q0 = (torch.rand(b) * 2 - 1) * 0.1
            t = (torch.rand(b) * 2 - 1) * 0.1
            close = torch.abs(t - q0) < 0.05
            t = torch.where(close, torch.where(q0 > 0, q0 - 0.06, q0 + 0.06), t)  # at least 5 cm to go
            self.slider.set_qpos(q0[:, None])
            self.slider.set_qvel(torch.zeros((b, 1)))
            self.target[env_idx] = t
            mp = c.clone()
            mp[:, 0] += 0.02 + 0.012 + 0.004  # on the table right beside the rail (robot side is -x; the mark is on the far side, never under the gripper)
            mp[:, 1] += t
            mp[:, 2] = 0.001
            self.mark.set_pose(Pose.create_from_pq(p=mp))
            self._reset_streak(env_idx)

    def evaluate(self):
        q, qd = self.slider.qpos[:, 0], self.slider.qvel[:, 0]
        err = q - self.target
        ok = (torch.abs(err) < self.tol) & (torch.abs(qd) < 0.01)
        return {"success": self._hold(ok), "on_target": ok, "pos_err": err}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            q, qd = self.slider.qpos[:, 0], self.slider.qvel[:, 0]
            kp = self.sknob.pose.p
            obs.update(rail_center=self.center, knob_pos=kp, tcp_to_knob=kp - self.agent.tcp.pose.p,
                       slide=torch.stack([q, qd, self.target, info["pos_err"]], 1))
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        d = torch.linalg.norm(self.sknob.pose.p - self.agent.tcp.pose.p, axis=1)
        reach = 1 - torch.tanh(5 * d)
        move = 1 - torch.tanh(20 * torch.abs(info["pos_err"]))
        still = (1 - torch.tanh(50 * torch.abs(self.slider.qvel[:, 0]))) * info["on_target"]
        reward = reach + 2 * move + still
        reward[info["success"]] = 5.0
        return reward
