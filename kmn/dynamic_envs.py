"""Dynamic arm tasks for ManiSkill 3 (GPU-parallel, Panda gripper, fixed base on the table).

They use the layout of ManiSkill's RollBall-v1 (robot at the far end of the long table, looking down its length; the same cameras and observation style), so the
visual-student pipeline works unchanged. Task definitions are our own unless noted.

  KMN-Dyn-StopBall-v1       a ball rolls across in front of the robot (0.3-0.5 m/s); success = ball inside the goal circle AND slower than 0.05 m/s
  KMN-Dyn-SlidePuck-v1      FetchSlide (Plappert et al. 2018, "Multi-Goal Reinforcement Learning"): a puck on a low-friction plate, goal out of the arm's reach,
                            success = puck within 0.05 m of the goal (FetchSlide's threshold); reward structure copied from RollBall-v1 (hit pose behind the object, latch, goal)
  KMN-Dyn-HitMovingBall-v1  RollBall-v1 with a ball that is already rolling sideways (0.15-0.4 m/s) when the episode starts; RollBall's success and reward unchanged
  KMN-Dyn-TossBall-v1       grasp the ball and throw it into a bin beyond reach (setting after TossingBot, Zeng et al. 2019); success = ball inside the bin
  KMN-Dyn-TrackTarget-v1 keep the gripper on a target circling in the air (0.08-0.15 m radius, 1-2 rad/s); success = within 0.03 m for the last 10 steps
  KMN-Dyn-BounceBall-v1 keep a bouncy ball in the air with the stick robot (panda_stick); success = it never touched the table and stays within 0.2 m (xy),
                            from control step 40 on
  KMN-Dyn-PushMovingGoal-v1 PushCube-v1 with the goal circle sliding sideways (0.1 m, 0.5-1 rad/s); success = PushCube's test for the last 10 steps
  KMN-Dyn-CatchRollingBall-v1 a ball rolls toward the robot (0.2-0.4 m/s); grasp it while it rolls and lift it 0.05 m
  KMN-Dyn-TossMovingBin-v1 TossBall with the bin sliding sideways (0.15 m, 0.5-1 rad/s)
  KMN-Dyn-RedirectSlidingPuck-v1 the puck slides sideways across (0.3-0.5 m/s); stop it and push it into a goal circle within reach, at rest
  KMN-Dyn-RollToMovingGoal-v1 RollBall with the goal circle sliding sideways (0.2 m, 0.3-0.6 rad/s); a goal counts once scored
  KMN-Dyn-ShootHoop-v1 TossBall with the basket raised 0.25 m on a post: an arc throw
  KMN-Dyn-CatchFallingBall-v1 / KeepBallInZone-v1 / ReturnRollingBall-v1 / TrackRollingBall-v1 / StopTwoBalls-v1 / KeepPuckInZone-v1 / ThrowOverWall-v1: see the classes

Variant knobs (class attributes, set with train_state_ppo.py --set k=v): ball_radius, ball_density, ball_speed_min / ball_speed_max, goal_radius, puck_half_size,
puck_density, plate_friction, bin_half_size.
  python -c "import kmn.dynamic_envs"   registers the environments (train_state_ppo.py imports this module for env ids starting with KMN-Dyn-)
"""
from typing import Any

import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from mani_skill.envs.tasks.tabletop.roll_ball import RollBallEnv
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import Array
from mani_skill.utils.scene_builder.table import TableSceneBuilder


def _material(friction, restitution=0.0):
    return sapien.physx.PhysxMaterial(static_friction=friction, dynamic_friction=friction, restitution=restitution)


def _sphere(scene, radius, density, color, name):
    b = scene.create_actor_builder()
    b.add_sphere_collision(radius=radius, density=density)
    b.add_sphere_visual(radius=radius, material=sapien.render.RenderMaterial(base_color=color))
    b.initial_pose = sapien.Pose(p=[0, 0, radius + 0.05])
    return b.build(name=name)


def _big_gpu_memory():
    """GPU PhysX buffers for 16,384 environments: RollBall's / PushCube's 2**18 rigid patches (and the default contact count) overflowed
    at 16k environments (NaN observations, one 'illegal memory access'), so every buffer is 8x larger (a few GB of GPU memory)."""
    from mani_skill.utils.structs.types import GPUMemoryConfig, SimConfig

    return SimConfig(gpu_memory_config=GPUMemoryConfig(temp_buffer_capacity=2**26, max_rigid_contact_count=2**23, max_rigid_patch_count=2**21,
                                                       heap_capacity=2**28, found_lost_pairs_capacity=2**27, found_lost_aggregate_pairs_capacity=2**27,
                                                       total_aggregate_pairs_capacity=2**27))


class _DynBase(RollBallEnv):
    """RollBall's scene, robot pose and cameras; subclasses add their objects and define success / reward."""

    ball_radius = 0.035
    ball_density = 1000.0
    goal_radius = 0.1

    @property
    def _default_sim_config(self):
        return _big_gpu_memory()

    def _place_robot(self):
        # RollBall-v1: robot at the far end of the table, facing along -y
        self.agent.robot.set_pose(Pose.create_from_pq(p=[-0.1, 1.0, 0], q=[0.7071, 0, 0, -0.7072]))

    def _set_goal(self, xyz):
        self.goal_region.set_pose(Pose.create_from_pq(p=xyz, q=euler2quat(0, np.pi / 2, 0)))

    def _goal_marker(self, radius):
        return actors.build_red_white_target(self.scene, radius=radius, thickness=1e-5, name="goal_region", add_collision=False, body_type="kinematic",
                                             initial_pose=sapien.Pose(p=[0, 0, 0.1]))


@register_env("KMN-Dyn-StopBall-v1", max_episode_steps=100)
class StopBallEnv(_DynBase):
    """A ball rolls sideways across the table in front of the robot and would leave the table; stop it inside the goal circle on its path."""

    ball_speed_min = 0.3
    ball_speed_max = 0.5
    stop_speed = 0.05

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.ball = _sphere(self.scene, self.ball_radius, self.ball_density, [0, 0.2, 0.8, 1], "ball")
        self.goal_region = self._goal_marker(self.goal_radius)
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._place_robot()
            side = torch.where(torch.rand(b) < 0.5, -1.0, 1.0)
            gx = (torch.rand(b) * 2 - 1) * 0.1 - 0.1
            y = torch.rand(b) * 0.15 + 0.45
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = gx + side * (0.35 + torch.rand(b) * 0.1)  # starts 0.35-0.45 m to the side of the goal
            xyz[:, 1] = y
            xyz[:, 2] = self.ball_radius
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            speed = self.ball_speed_min + torch.rand(b) * (self.ball_speed_max - self.ball_speed_min)
            v = torch.zeros((b, 3))
            v[:, 0] = -side * speed
            self.ball.set_linear_velocity(v)
            self.ball.set_angular_velocity(torch.stack([torch.zeros(b), -side * speed / self.ball_radius, torch.zeros(b)], 1))  # rolling, not sliding
            g = torch.zeros((b, 3))
            g[:, 0] = gx
            g[:, 1] = y
            g[:, 2] = 1e-3
            self._set_goal(g)
        self.reached_status[env_idx] = 0.0

    def evaluate(self):
        d = torch.linalg.norm(self.ball.pose.p[..., :2] - self.goal_region.pose.p[..., :2], axis=1)
        speed = torch.linalg.norm(self.ball.linear_velocity, axis=1)
        return {"success": (d < self.goal_radius) & (speed < self.stop_speed), "ball_in_goal": d < self.goal_radius, "ball_speed": speed}

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # reach the ball + bring it to the goal + slow it down inside the goal
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self.ball.pose.p - self.agent.tcp.pose.p, axis=1))
        d = torch.linalg.norm(self.ball.pose.p[..., :2] - self.goal_region.pose.p[..., :2], axis=1)
        to_goal = 1 - torch.tanh(5 * d)
        slow = (1 - torch.tanh(5 * info["ball_speed"])) * info["ball_in_goal"]
        reward = reach + 2 * to_goal + 2 * slow
        reward[info["success"]] = 6.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 6.0


@register_env("KMN-Dyn-HitMovingBall-v1", max_episode_steps=80)
class HitMovingBallEnv(_DynBase):
    """RollBall-v1 (same goal, success and reward), but the ball already rolls sideways when the episode starts: the robot has to time the hit."""

    ball_speed_min = 0.15
    ball_speed_max = 0.4

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.ball = _sphere(self.scene, self.ball_radius, self.ball_density, [0, 0.2, 0.8, 1], "ball")
        self.goal_region = self._goal_marker(self.goal_radius)
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)  # RollBall: table, robot pose, ball, goal
        with torch.device(self.device):
            b = len(env_idx)
            side = torch.where(torch.rand(b) < 0.5, -1.0, 1.0)
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = -0.1 + side * (0.25 + torch.rand(b) * 0.1)  # start to one side, roll across the RollBall start region
            xyz[:, 1] = torch.rand(b) * 0.2 + 0.5
            xyz[:, 2] = self.ball_radius
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            speed = self.ball_speed_min + torch.rand(b) * (self.ball_speed_max - self.ball_speed_min)
            v = torch.zeros((b, 3))
            v[:, 0] = -side * speed
            self.ball.set_linear_velocity(v)
            self.ball.set_angular_velocity(torch.stack([torch.zeros(b), -side * speed / self.ball_radius, torch.zeros(b)], 1))
            if not hasattr(self, "scored") or self.scored.device != torch.device(self.device):
                self.scored = torch.zeros(self.num_envs, dtype=torch.bool)
            self.scored[env_idx] = False

    def evaluate(self):
        # a goal counts once scored: the ball rolls on without friction after crossing the goal circle (as in RollBall, whose success at the
        # end of an episode is therefore about 0), so the success is latched for the rest of the episode
        info = super().evaluate()
        if not hasattr(self, "scored"):
            self.scored = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.scored |= info["success"]
        info["in_goal_now"] = info["success"]
        info["success"] = self.scored.clone()
        return info


@register_env("KMN-Dyn-SlidePuck-v1", max_episode_steps=100)
class SlidePuckEnv(_DynBase):
    """FetchSlide on the Panda: a puck on a low-friction plate must be pushed so that it slides to a goal the arm cannot reach."""

    puck_half_size = 0.025
    puck_density = 500.0
    plate_friction = 0.02  # puck and plate, PhysX averages the two
    goal_radius = 0.05  # FetchSlide's distance threshold
    plate_half = (0.35, 0.65, 0.005)
    plate_center = (-0.1, 0.25)

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        pb = self.scene.create_actor_builder()
        pb.add_box_collision(half_size=list(self.plate_half), material=_material(self.plate_friction))
        pb.add_box_visual(half_size=list(self.plate_half), material=sapien.render.RenderMaterial(base_color=[0.85, 0.9, 0.95, 1]))
        pb.initial_pose = sapien.Pose(p=[self.plate_center[0], self.plate_center[1], self.plate_half[2]])
        self.plate = pb.build_static(name="plate")
        h = self.puck_half_size
        kb = self.scene.create_actor_builder()
        kb.add_box_collision(half_size=[h, h, 0.4 * h], material=_material(self.plate_friction), density=self.puck_density)
        kb.add_box_visual(half_size=[h, h, 0.4 * h], material=sapien.render.RenderMaterial(base_color=[0.1, 0.1, 0.1, 1]))
        kb.initial_pose = sapien.Pose(p=[0, 0.5, 0.1])
        self.ball = kb.build(name="puck")  # named ball so that RollBall's observation code applies
        self.goal_region = self._goal_marker(self.goal_radius)
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._place_robot()
            top = 2 * self.plate_half[2]
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = (torch.rand(b) * 2 - 1) * 0.1 - 0.1
            xyz[:, 1] = torch.rand(b) * 0.1 + 0.45  # within reach
            xyz[:, 2] = top + 0.4 * self.puck_half_size
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            g = torch.zeros((b, 3))
            g[:, 0] = (torch.rand(b) * 2 - 1) * 0.15 - 0.1
            g[:, 1] = torch.rand(b) * 0.2 - 0.15  # 0.95-1.15 m from the robot base: out of reach (Panda reach about 0.85 m)
            g[:, 2] = top + 1e-3
            self._set_goal(g)
        self.reached_status[env_idx] = 0.0

    stop_speed = 0.05

    def evaluate(self):
        # FetchSlide reads the distance at the end of the episode, when the puck has come to rest; with success counted at every step a puck sliding THROUGH
        # the goal would count (check: zero actions after a push gave success_once 1.0), so the puck must also be at rest (< 0.05 m/s)
        d = torch.linalg.norm(self.ball.pose.p[..., :2] - self.goal_region.pose.p[..., :2], axis=1)
        speed = torch.linalg.norm(self.ball.linear_velocity, axis=1)
        return {"success": (d < self.goal_radius) & (speed < self.stop_speed), "puck_in_goal": d < self.goal_radius}
    # reward: RollBall-v1's (hit pose behind the object, latch, distance to the goal)


@register_env("KMN-Dyn-TossBall-v1", max_episode_steps=100)
class TossBallEnv(_DynBase):
    """Grasp the ball and throw it into a bin that stands beyond the arm's reach."""

    ball_radius = 0.03
    ball_density = 300.0
    bin_half_size = 0.1  # inner half width
    bin_wall = 0.06  # wall height

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.ball = _sphere(self.scene, self.ball_radius, self.ball_density, [0, 0.2, 0.8, 1], "ball")
        s, w, t = self.bin_half_size, self.bin_wall, 0.005
        bb = self.scene.create_actor_builder()
        mat = sapien.render.RenderMaterial(base_color=[0.6, 0.4, 0.2, 1])
        for p, hs in [([0, 0, t], [s + t, s + t, t]), ([s + t, 0, w / 2], [t, s + t, w / 2]), ([-s - t, 0, w / 2], [t, s + t, w / 2]),
                      ([0, s + t, w / 2], [s + t, t, w / 2]), ([0, -s - t, w / 2], [s + t, t, w / 2])]:
            bb.add_box_collision(pose=sapien.Pose(p=p), half_size=hs)
            bb.add_box_visual(pose=sapien.Pose(p=p), half_size=hs, material=mat)
        bb.initial_pose = sapien.Pose(p=[0, 0, 0])
        self.bin = bb.build_kinematic(name="bin")
        self.goal_region = self._goal_marker(self.bin_half_size)  # marks the bin floor (no collision)
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)  # here: the ball has been lifted while grasped

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._place_robot()
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = (torch.rand(b) * 2 - 1) * 0.1 - 0.1
            xyz[:, 1] = torch.rand(b) * 0.1 + 0.5
            xyz[:, 2] = self.ball_radius
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            g = torch.zeros((b, 3))
            g[:, 0] = (torch.rand(b) * 2 - 1) * 0.15 - 0.1
            g[:, 1] = torch.rand(b) * 0.2 - 0.2  # 1.0-1.2 m from the robot base: a throw is needed
            self.bin.set_pose(Pose.create_from_pq(p=g, q=[1, 0, 0, 0]))
            if not hasattr(self, "bin_center") or self.bin_center.device != self.reached_status.device:
                self.bin_center = torch.zeros((self.num_envs, 3))
            self.bin_center[env_idx] = g.clone()  # kept for TossMovingBinEnv
            g[:, 2] = 0.011
            self._set_goal(g)
        self.reached_status[env_idx] = 0.0

    def evaluate(self):
        rel = self.ball.pose.p - self.goal_region.pose.p
        inside = (rel[:, 0].abs() < self.bin_half_size) & (rel[:, 1].abs() < self.bin_half_size) & (self.ball.pose.p[:, 2] < self.bin_wall + 0.01)
        return {"success": inside, "is_grasped": self.agent.is_grasping(self.ball)}

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # (staged like ManiSkill's PickCube reward) reach + grasp, latch once lifted while grasped, then ball to a point above the bin
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self.ball.pose.p - self.agent.tcp.pose.p, axis=1))
        grasped = info["is_grasped"].float()
        self.reached_status[(grasped > 0) & (self.ball.pose.p[:, 2] > self.ball_radius + 0.05)] = 1.0
        target = self.goal_region.pose.p.clone()
        target[:, 2] = self.bin_wall + 0.1
        to_bin = 1 - torch.tanh(2 * torch.linalg.norm(self.ball.pose.p - target, axis=1))
        reward = (reach + grasped) * (1 - self.reached_status) + (2 + 5 * to_bin) * self.reached_status
        reward[info["success"]] = 10.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 10.0


@register_env("KMN-Dyn-TrackTarget-v1", max_episode_steps=100)
class TrackTargetEnv(_DynBase):
    """ A target point circles in the air in front of the robot; keep the gripper's tool point on it. Success = within 0.03 m of the target for the last
    10 control steps. The target is a visible sphere without collision, moved before every control step."""

    radius_min = 0.08
    radius_max = 0.15
    omega_min = 1.0  # rad/s
    omega_max = 2.0
    track_dist = 0.03
    streak_need = 10

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        b = self.scene.create_actor_builder()
        b.add_sphere_visual(radius=0.02, material=sapien.render.RenderMaterial(base_color=[0.9, 0.1, 0.1, 1]))
        b.initial_pose = sapien.Pose(p=[0, 0, 0.3])
        self.target = b.build_kinematic(name="target")
        z = torch.zeros(self.num_envs)
        self.circ = dict(c=torch.zeros(self.num_envs, 3), r=z.clone(), w=z.clone(), ph=z.clone())
        self.streak = torch.zeros(self.num_envs)

    def _target_at(self, t):
        c = self.circ
        a = c["ph"] + c["w"] * t
        p = c["c"].clone()
        p[:, 0] += c["r"] * torch.cos(a)
        p[:, 1] += c["r"] * torch.sin(a)
        v = torch.zeros_like(p)
        v[:, 0] = -c["r"] * c["w"] * torch.sin(a)
        v[:, 1] = c["r"] * c["w"] * torch.cos(a)
        return p, v

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            for k in self.circ:
                self.circ[k] = self.circ[k].to(self.device)
            self.streak = self.streak.to(self.device)
            b = len(env_idx)
            self.table_scene.initialize(env_idx)  # default robot pose (base at x = -0.615, looking along +x)
            c = torch.zeros((b, 3))
            c[:, 0] = (torch.rand(b) * 2 - 1) * 0.05
            c[:, 1] = (torch.rand(b) * 2 - 1) * 0.1
            c[:, 2] = 0.2 + torch.rand(b) * 0.1
            self.circ["c"][env_idx] = c
            self.circ["r"][env_idx] = self.radius_min + torch.rand(b) * (self.radius_max - self.radius_min)
            self.circ["w"][env_idx] = (self.omega_min + torch.rand(b) * (self.omega_max - self.omega_min)) * torch.where(torch.rand(b) < 0.5, -1.0, 1.0)
            self.circ["ph"][env_idx] = torch.rand(b) * 2 * np.pi
            self.streak[env_idx] = 0
            p, _ = self._target_at(torch.zeros(self.num_envs, device=self.device))
            self.target.set_pose(Pose.create_from_pq(p=p[env_idx]))

    def _time(self):
        return self.elapsed_steps.float() / self.control_freq

    def _before_control_step(self):
        # actors are not written to the GPU simulation during step() (only the robot's targets are): move the target, then apply
        p, _ = self._target_at(self._time() + 1.0 / self.control_freq)  # where the target is at the end of this control step
        self.target.set_pose(Pose.create_from_pq(p=p))
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()

    def evaluate(self):
        d = torch.linalg.norm(self.target.pose.p - self.agent.tcp.pose.p, axis=1)
        near = d < self.track_dist
        self.streak = torch.where(near, self.streak + 1, torch.zeros_like(self.streak))
        return {"success": self.streak >= self.streak_need, "near": near, "dist": d}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            p, v = self._target_at(self._time())
            obs.update(target_pos=p, target_vel=v, tcp_to_target=p - self.agent.tcp.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        reward = 1 - torch.tanh(10 * info["dist"]) + info["near"].float()
        reward[info["success"]] = 3.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 3.0


@register_env("KMN-Dyn-BounceBall-v1", max_episode_steps=100)
class BounceBallEnv(_DynBase):
    """ Keep a bouncy ball in the air with the stick robot (panda_stick, as in PushT): the ball is dropped above the stick tip and must never touch the
    table. Success = the ball has not touched the table and is within 0.2 m (xy) of where it was dropped, from control step 40 on."""

    SUPPORTED_ROBOTS = ["panda_stick"]
    ball_radius = 0.03
    ball_density = 200.0
    ball_restitution = 0.9
    drop_height = 0.3  # above the stick tip
    keep_radius = 0.2
    tip_x = 0.013  # default tip position of panda_stick in this layout (measured with scripts/check_dynamic_envs.py)
    tip_y = 0.040
    tip_z = 0.136

    def __init__(self, *args, robot_uids="panda_stick", **kwargs):
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        b = self.scene.create_actor_builder()
        b.add_sphere_collision(radius=self.ball_radius, density=self.ball_density, material=_material(0.3, self.ball_restitution))
        b.add_sphere_visual(radius=self.ball_radius, material=sapien.render.RenderMaterial(base_color=[0.9, 0.5, 0.1, 1]))
        b.initial_pose = sapien.Pose(p=[0, 0, 0.5])
        self.ball = b.build(name="ball")
        self.goal_region = self._goal_marker(self.keep_radius)  # marks the area where the ball must stay (no collision)
        self.dropped = torch.zeros(self.num_envs, dtype=torch.bool)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.dropped = self.dropped.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)  # default robot pose (base at x = -0.615, looking along +x)
            c = torch.zeros((b, 3))
            c[:, 0] = self.tip_x + (torch.rand(b) * 2 - 1) * 0.03
            c[:, 1] = self.tip_y + (torch.rand(b) * 2 - 1) * 0.03
            g = c.clone()
            g[:, 2] = 1e-3
            self._set_goal(g)
            c[:, 2] = self.tip_z + self.drop_height
            self.ball.set_pose(Pose.create_from_pq(p=c, q=[1, 0, 0, 0]))
            self.ball.set_linear_velocity(torch.zeros((b, 3)))
        self.dropped[env_idx] = False

    def evaluate(self):
        p = self.ball.pose.p
        self.dropped |= p[:, 2] < self.ball_radius + 0.005
        off = torch.linalg.norm(p[:, :2] - self.goal_region.pose.p[:, :2], axis=1)
        alive = (~self.dropped) & (off < self.keep_radius)
        return {"success": alive & (self.elapsed_steps >= 40), "alive": alive, "off": off}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(goal_pos=self.goal_region.pose.p, ball_pose=self.ball.pose.raw_pose, ball_vel=self.ball.linear_velocity,
                       tcp_to_ball_pos=self.ball.pose.p - self.agent.tcp.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # alive bonus + ball near the centre + tip under the ball (xy)
        under = 1 - torch.tanh(5 * torch.linalg.norm((self.ball.pose.p - self.agent.tcp.pose.p)[:, :2], axis=1))
        reward = info["alive"].float() * (1 + (1 - torch.tanh(5 * info["off"])) + under)
        reward[info["success"]] = 4.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 4.0


def _moving_init(env, env_idx, omega_min, omega_max):
    """Per-environment angular frequency (random sign) and phase of a sinusoidal motion, kept on the environment (second batch of dynamic tasks)."""
    b = len(env_idx)
    if not hasattr(env, "_mw") or env._mw.device != torch.device(env.device):
        env._mw = torch.zeros(env.num_envs, device=env.device)
        env._mph = torch.zeros(env.num_envs, device=env.device)
        env._streak = torch.zeros(env.num_envs, device=env.device)
    with torch.device(env.device):
        env._mw[env_idx] = (omega_min + torch.rand(b) * (omega_max - omega_min)) * torch.where(torch.rand(b) < 0.5, -1.0, 1.0)
        env._mph[env_idx] = torch.rand(b) * 2 * np.pi
    env._streak[env_idx] = 0


def _moving_offset(env, amp, dt=0.0, at_start=False):
    """Offset and velocity of the sinusoidal motion at time elapsed_steps / control_freq + dt (at_start: t = 0, used inside resets)."""
    t = 0.0 if at_start else env.elapsed_steps.float() / env.control_freq + dt
    a = env._mph + env._mw * t
    return amp * torch.sin(a), amp * env._mw * torch.cos(a)


from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv  # noqa: E402


@register_env("KMN-Dyn-PushMovingGoal-v1", max_episode_steps=100)
class PushMovingGoalEnv(PushCubeEnv):
    """ PushCube-v1 (same scene, cube, goal circle, reward and success test), but the goal circle slides back and forth sideways (amplitude 0.1 m,
    0.5-1 rad/s, so up to 0.1 m/s): the cube has to be kept inside the moving circle. Success = PushCube's test holds for the last 10 control steps."""

    goal_amp = 0.1
    goal_omega_min = 0.5
    goal_omega_max = 1.0
    hold_steps = 10

    @property
    def _default_sim_config(self):
        return _big_gpu_memory()

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):  # PushCube-v1's initialisation, with the goal centre kept for the motion
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            xyz = torch.zeros((b, 3))
            xyz[..., :2] = torch.rand((b, 2)) * 0.2 - 0.1
            xyz[..., 2] = self.cube_half_size
            self.obj.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            g = xyz + torch.tensor([0.1 + self.goal_radius, 0, 0])
            g[..., 2] = 1e-3
            if not hasattr(self, "goal_center") or self.goal_center.device != torch.device(self.device):
                self.goal_center = torch.zeros((self.num_envs, 3))
            self.goal_center[env_idx] = g
            _moving_init(self, env_idx, self.goal_omega_min, self.goal_omega_max)
            off, _ = _moving_offset(self, self.goal_amp, at_start=True)
            p = self.goal_center[env_idx].clone()  # only the environments being reset (set_pose inside a reset is masked to them)
            p[:, 1] += off[env_idx]
            self.goal_region.set_pose(Pose.create_from_pq(p=p, q=euler2quat(0, np.pi / 2, 0)))

    def _before_control_step(self):
        off, _ = _moving_offset(self, self.goal_amp, 1.0 / self.control_freq)
        p = self.goal_center.clone()
        p[:, 1] += off
        self.goal_region.set_pose(Pose.create_from_pq(p=p, q=euler2quat(0, np.pi / 2, 0)))
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()

    def evaluate(self):
        info = super().evaluate()
        self._streak = torch.where(info["success"], self._streak + 1, torch.zeros_like(self._streak))
        info["in_goal_now"] = info["success"]
        info["success"] = self._streak >= self.hold_steps
        return info

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            _, v = _moving_offset(self, self.goal_amp)
            gv = torch.zeros((self.num_envs, 3), device=self.device)
            gv[:, 1] = v
            obs.update(goal_vel=gv)
        return obs


@register_env("KMN-Dyn-CatchRollingBall-v1", max_episode_steps=100)
class CatchRollingBallEnv(_DynBase):
    """ A ball rolls along the table toward the robot (0.2-0.4 m/s); grasp it while it rolls and lift it 0.05 m. Success = grasped and lifted."""

    ball_radius = 0.03
    ball_density = 300.0
    ball_speed_min = 0.2
    ball_speed_max = 0.4
    lift_height = 0.05

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.ball = _sphere(self.scene, self.ball_radius, self.ball_density, [0, 0.2, 0.8, 1], "ball")
        self.goal_region = self._goal_marker(0.05)  # marks where the ball starts (no collision)
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._place_robot()  # RollBall layout: base at y = 1.0 looking along -y
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = (torch.rand(b) * 2 - 1) * 0.1 - 0.1
            xyz[:, 1] = (torch.rand(b) * 2 - 1) * 0.1  # about 1 m from the base: out of reach at the start
            xyz[:, 2] = self.ball_radius
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            speed = self.ball_speed_min + torch.rand(b) * (self.ball_speed_max - self.ball_speed_min)
            v = torch.zeros((b, 3))
            v[:, 1] = speed  # toward the robot
            self.ball.set_linear_velocity(v)
            self.ball.set_angular_velocity(torch.stack([-speed / self.ball_radius, torch.zeros(b), torch.zeros(b)], 1))  # rolling: v_y = -w_x r
            g = xyz.clone()
            g[:, 2] = 1e-3
            self._set_goal(g)
        self.reached_status[env_idx] = 0.0

    def evaluate(self):
        grasped = self.agent.is_grasping(self.ball)
        lifted = self.ball.pose.p[:, 2] > self.ball_radius + self.lift_height
        return {"success": grasped & lifted, "is_grasped": grasped}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(ball_pose=self.ball.pose.raw_pose, ball_vel=self.ball.linear_velocity, tcp_to_ball_pos=self.ball.pose.p - self.agent.tcp.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # (staged like ManiSkill's PickCube reward) reach the ball, grasp it, lift it
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self.ball.pose.p - self.agent.tcp.pose.p, axis=1))
        grasped = info["is_grasped"].float()
        short = torch.clamp(self.ball_radius + self.lift_height + 0.02 - self.ball.pose.p[:, 2], min=0)
        reward = reach + grasped + 2 * grasped * (1 - torch.tanh(5 * short))
        reward[info["success"]] = 5.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 5.0


@register_env("KMN-Dyn-TossMovingBin-v1", max_episode_steps=100)
class TossMovingBinEnv(TossBallEnv):
    """ TossBall-v1 (same ball, bin, success and reward), but the bin slides back and forth sideways (amplitude 0.15 m, 0.5-1 rad/s): the throw has
    to lead the moving bin."""

    bin_amp = 0.15
    bin_omega_min = 0.5
    bin_omega_max = 1.0

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)  # TossBall: ball, bin centre (kept in bin_center), goal marker
        _moving_init(self, env_idx, self.bin_omega_min, self.bin_omega_max)
        self._move_bin(0.0, env_idx)

    def _move_bin(self, dt, env_idx=None):
        off, _ = _moving_offset(self, self.bin_amp, dt, at_start=env_idx is not None)
        p = self.bin_center.clone()
        p[:, 0] += off
        if env_idx is not None:  # inside a reset: only the environments being reset
            p = p[env_idx]
        self.bin.set_pose(Pose.create_from_pq(p=p, q=[1, 0, 0, 0]))
        p = p.clone()
        p[:, 2] = 0.011
        self._set_goal(p)

    def _before_control_step(self):
        self._move_bin(1.0 / self.control_freq)
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            _, v = _moving_offset(self, self.bin_amp)
            bv = torch.zeros((self.num_envs, 3), device=self.device)
            bv[:, 0] = v
            obs.update(bin_vel=bv)
        return obs


@register_env("KMN-Dyn-RedirectSlidingPuck-v1", max_episode_steps=100)
class RedirectSlidingPuckEnv(SlidePuckEnv):
    """ SlidePuck's low-friction plate and puck, but the puck already slides sideways across in front of the robot (0.3-0.5 m/s) and would leave the
    plate; stop it and push it into a goal circle within reach, next to its path. Success = SlidePuck's test (puck in the goal and at rest, < 0.05 m/s)."""

    goal_radius = 0.06
    puck_speed_min = 0.3
    puck_speed_max = 0.5

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._place_robot()
            top = 2 * self.plate_half[2]
            side = torch.where(torch.rand(b) < 0.5, -1.0, 1.0)
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = -0.1 + side * (0.2 + torch.rand(b) * 0.08)  # on the plate (x from -0.45 to 0.25)
            xyz[:, 1] = torch.rand(b) * 0.1 + 0.5
            xyz[:, 2] = top + 0.4 * self.puck_half_size
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            v = torch.zeros((b, 3))
            v[:, 0] = -side * (self.puck_speed_min + torch.rand(b) * (self.puck_speed_max - self.puck_speed_min))
            self.ball.set_linear_velocity(v)
            g = torch.zeros((b, 3))
            g[:, 0] = (torch.rand(b) * 2 - 1) * 0.15 - 0.1
            g[:, 1] = torch.rand(b) * 0.1 + 0.3  # 0.6-0.7 m from the base: within reach, nearer the far end than the puck's path
            g[:, 2] = top + 1e-3
            self._set_goal(g)
        self.reached_status[env_idx] = 0.0


@register_env("KMN-Dyn-RollToMovingGoal-v1", max_episode_steps=80)
class RollToMovingGoalEnv(_DynBase):
    """ RollBall-v1 (same ball, start region, goal region and reward), but the goal circle slides back and forth sideways (amplitude 0.2 m,
    0.3-0.6 rad/s): the ball has to be rolled where the goal will be. A goal counts once scored (latched, as in KMN-Dyn-HitMovingBall-v1)."""

    goal_amp = 0.2
    goal_omega_min = 0.3
    goal_omega_max = 0.6

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.ball = _sphere(self.scene, self.ball_radius, self.ball_density, [0, 0.2, 0.8, 1], "ball")
        self.goal_region = self._goal_marker(self.goal_radius)
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):  # RollBall-v1's initialisation, with the goal centre kept for the motion
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._place_robot()
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = (torch.rand(b) * 2 - 1) * 0.3 - 0.1
            xyz[:, 1] = torch.rand(b) * 0.2 + 0.5
            xyz[:, 2] = self.ball_radius
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            g = torch.zeros((b, 3))
            g[:, 0] = (torch.rand(b) * 2 - 1) * 0.3 - 0.1
            g[:, 1] = torch.rand(b) * 0.2 - 1.0 + self.goal_radius
            g[:, 2] = 1e-3
            if not hasattr(self, "goal_center") or self.goal_center.device != torch.device(self.device):
                self.goal_center = torch.zeros((self.num_envs, 3))
                self.scored = torch.zeros(self.num_envs, dtype=torch.bool)
            self.goal_center[env_idx] = g
            self.scored[env_idx] = False
            _moving_init(self, env_idx, self.goal_omega_min, self.goal_omega_max)
            off, _ = _moving_offset(self, self.goal_amp, at_start=True)
            p = g.clone()
            p[:, 0] += off[env_idx]
            self._set_goal(p)
        self.reached_status[env_idx] = 0.0

    def _before_control_step(self):
        off, _ = _moving_offset(self, self.goal_amp, 1.0 / self.control_freq)
        p = self.goal_center.clone()
        p[:, 0] += off
        self._set_goal(p)
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()

    def evaluate(self):
        info = super().evaluate()  # RollBall: ball within goal_radius of the goal (xy)
        self.scored |= info["success"]
        info["in_goal_now"] = info["success"]
        info["success"] = self.scored.clone()
        return info

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            _, v = _moving_offset(self, self.goal_amp)
            gv = torch.zeros((self.num_envs, 3), device=self.device)
            gv[:, 0] = v
            obs.update(goal_vel=gv)
        return obs


@register_env("KMN-Dyn-ShootHoop-v1", max_episode_steps=100)
class ShootHoopEnv(TossBallEnv):
    """ TossBall-v1 with the bin raised on a post (bin floor 0.25 m above the table): the ball has to be thrown in an arc into the raised basket.
    Success = the ball inside the basket (within its walls, above its floor)."""

    hoop_height = 0.25

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        pb = self.scene.create_actor_builder()  # a post under the basket, visual only (the basket itself is kinematic and needs no support)
        pb.add_box_visual(pose=sapien.Pose(p=[0, 0, -self.hoop_height / 2]), half_size=[0.01, 0.01, self.hoop_height / 2],
                          material=sapien.render.RenderMaterial(base_color=[0.4, 0.4, 0.4, 1]))
        pb.initial_pose = sapien.Pose(p=[0, 0, self.hoop_height])
        self.post = pb.build_kinematic(name="post")

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)  # TossBall: ball, bin centre (bin_center), goal marker on the table
        with torch.device(self.device):
            p = self.bin_center[env_idx].clone()
            p[:, 2] = self.hoop_height
            self.bin.set_pose(Pose.create_from_pq(p=p, q=[1, 0, 0, 0]))
            self.post.set_pose(Pose.create_from_pq(p=p, q=[1, 0, 0, 0]))
            p = p.clone()
            p[:, 2] = self.hoop_height + 0.011
            self._set_goal(p)

    def evaluate(self):
        rel = self.ball.pose.p - self.goal_region.pose.p
        inside = (rel[:, 0].abs() < self.bin_half_size) & (rel[:, 1].abs() < self.bin_half_size) & (rel[:, 2] > -0.011) & (rel[:, 2] < self.bin_wall)
        return {"success": inside, "is_grasped": self.agent.is_grasping(self.ball)}

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # TossBall's reward with the aim point above the raised basket
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self.ball.pose.p - self.agent.tcp.pose.p, axis=1))
        grasped = info["is_grasped"].float()
        self.reached_status[(grasped > 0) & (self.ball.pose.p[:, 2] > self.ball_radius + 0.05)] = 1.0
        target = self.goal_region.pose.p.clone()
        target[:, 2] += self.bin_wall + 0.1
        to_bin = 1 - torch.tanh(2 * torch.linalg.norm(self.ball.pose.p - target, axis=1))
        reward = (reach + grasped) * (1 - self.reached_status) + (2 + 5 * to_bin) * self.reached_status
        reward[info["success"]] = 10.0
        return reward


class _BallOnTable(_DynBase):
    """Default robot pose (base at x = -0.615 looking along +x, as PushCube) and one ball; the third batch of dynamic tasks ."""

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.ball = _sphere(self.scene, self.ball_radius, self.ball_density, [0.9, 0.5, 0.1, 1], "ball")
        self.goal_region = self._goal_marker(self.goal_radius)
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(goal_pos=self.goal_region.pose.p, ball_pose=self.ball.pose.raw_pose, ball_vel=self.ball.linear_velocity,
                       tcp_to_ball_pos=self.ball.pose.p - self.agent.tcp.pose.p)
        return obs


@register_env("KMN-Dyn-CatchFallingBall-v1", max_episode_steps=60)
class CatchFallingBallEnv(_BallOnTable):
    """ A ball is dropped from 0.9 m above the table (it lands after about 0.4 s) at a random spot within reach; catch it with the gripper before
    it touches the table. Success = the ball is grasped, 0.05 m or more above the table, and it never touched the table."""

    ball_radius = 0.03
    ball_density = 300.0
    goal_radius = 0.05
    drop_height = 0.9

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)  # here: the ball has touched the table
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = torch.rand(b) * 0.2 - 0.05
            xyz[:, 1] = (torch.rand(b) * 2 - 1) * 0.15
            g = xyz.clone()
            g[:, 2] = 1e-3
            self._set_goal(g)  # marks the landing spot (no collision)
            xyz[:, 2] = self.drop_height
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            self.ball.set_linear_velocity(torch.zeros((b, 3)))
        self.reached_status[env_idx] = 0.0

    def evaluate(self):
        z = self.ball.pose.p[:, 2]
        self.reached_status[z < self.ball_radius + 0.005] = 1.0
        grasped = self.agent.is_grasping(self.ball)
        return {"success": grasped & (z > self.ball_radius + 0.05) & (self.reached_status < 0.5), "is_grasped": grasped}

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # be under the ball, get to it, hold it; nothing after it has touched the table
        d = self.ball.pose.p - self.agent.tcp.pose.p
        under = 1 - torch.tanh(5 * torch.linalg.norm(d[:, :2], axis=1))
        near = 1 - torch.tanh(5 * torch.linalg.norm(d, axis=1))
        reward = (under + near + 2 * info["is_grasped"].float()) * (1 - self.reached_status)
        reward[info["success"]] = 6.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 6.0


@register_env("KMN-Dyn-KeepBallInZone-v1", max_episode_steps=120)
class KeepBallInZoneEnv(_BallOnTable):
    """ A ball lies in a circle (radius 0.12 m) on the table and gets a random sideways kick (0.3-0.5 m/s) every second; keep it inside the circle.
    Success (from control step 60 on) = the ball is inside now and was inside for at least 80 % of the steps since step 20."""

    ball_radius = 0.035
    ball_density = 1000.0
    goal_radius = 0.12
    kick_min = 0.3
    kick_max = 0.5
    kick_every = 20

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = torch.rand(b) * 0.15 - 0.05
            xyz[:, 1] = (torch.rand(b) * 2 - 1) * 0.1
            g = xyz.clone()
            g[:, 2] = 1e-3
            self._set_goal(g)
            xyz[:, 2] = self.ball_radius
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            self.ball.set_linear_velocity(torch.zeros((b, 3)))
            if not hasattr(self, "inside_n") or self.inside_n.device != torch.device(self.device):
                self.inside_n = torch.zeros(self.num_envs)
            self.inside_n[env_idx] = 0
        self.reached_status[env_idx] = 0.0

    def _before_control_step(self):
        # a kick at steps 10, 30, 50, ...: the ball's velocity gets a random horizontal push
        kick = (self.elapsed_steps % self.kick_every) == (self.kick_every // 2)
        if bool(kick.any()):
            with torch.device(self.device):
                n = self.num_envs
                ang = torch.rand(n) * 2 * np.pi
                sp = self.kick_min + torch.rand(n) * (self.kick_max - self.kick_min)
                v = self.ball.linear_velocity.clone()
                dv = torch.stack([sp * torch.cos(ang), sp * torch.sin(ang), torch.zeros(n)], 1)
                v = torch.where(kick[:, None], v + dv, v)
                self.ball.set_linear_velocity(v)
                if self.gpu_sim_enabled:
                    self.scene._gpu_apply_all()

    def evaluate(self):
        d = torch.linalg.norm(self.ball.pose.p[:, :2] - self.goal_region.pose.p[:, :2], axis=1)
        inside = (d < self.goal_radius) & (self.ball.pose.p[:, 2] > 0)
        t = self.elapsed_steps
        self.inside_n = self.inside_n + (inside & (t >= 20)).float()
        frac = self.inside_n / torch.clamp(t - 19, min=1).float()
        return {"success": inside & (t >= 60) & (frac >= 0.8), "inside": inside, "dist": d}

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # ball inside and near the centre, ball slow, tool near the ball
        speed = torch.linalg.norm(self.ball.linear_velocity[:, :2], axis=1)
        near = 1 - torch.tanh(5 * torch.linalg.norm(self.ball.pose.p - self.agent.tcp.pose.p, axis=1))
        reward = 2 * info["inside"].float() + (1 - torch.tanh(5 * info["dist"])) + info["inside"].float() * (1 - torch.tanh(5 * speed)) + 0.5 * near
        reward[info["success"]] = 5.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 5.0


@register_env("KMN-Dyn-ReturnRollingBall-v1", max_episode_steps=100)
class ReturnRollingBallEnv(_DynBase):
    """ RollBall's layout and reward, but the ball comes rolling toward the robot (0.2-0.4 m/s) from the far end; hit it back into a goal circle
    at the far end. A goal counts once scored (latched)."""

    ball_speed_min = 0.2
    ball_speed_max = 0.4

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.ball = _sphere(self.scene, self.ball_radius, self.ball_density, [0, 0.2, 0.8, 1], "ball")
        self.goal_region = self._goal_marker(self.goal_radius)
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._place_robot()  # RollBall layout: base at y = 1.0 looking along -y
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = (torch.rand(b) * 2 - 1) * 0.15 - 0.1
            xyz[:, 1] = (torch.rand(b) * 2 - 1) * 0.1
            xyz[:, 2] = self.ball_radius
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            speed = self.ball_speed_min + torch.rand(b) * (self.ball_speed_max - self.ball_speed_min)
            v = torch.zeros((b, 3))
            v[:, 1] = speed
            self.ball.set_linear_velocity(v)
            self.ball.set_angular_velocity(torch.stack([-speed / self.ball_radius, torch.zeros(b), torch.zeros(b)], 1))
            g = torch.zeros((b, 3))
            g[:, 0] = (torch.rand(b) * 2 - 1) * 0.2 - 0.1
            g[:, 1] = torch.rand(b) * 0.2 - 0.7  # behind where the ball came from
            g[:, 2] = 1e-3
            self._set_goal(g)
            if not hasattr(self, "scored") or self.scored.device != torch.device(self.device):
                self.scored = torch.zeros(self.num_envs, dtype=torch.bool)
            self.scored[env_idx] = False
        self.reached_status[env_idx] = 0.0

    def evaluate(self):
        info = super().evaluate()
        self.scored |= info["success"]
        info["in_goal_now"] = info["success"]
        info["success"] = self.scored.clone()
        return info


@register_env("KMN-Dyn-TrackRollingBall-v1", max_episode_steps=100)
class TrackRollingBallEnv(_BallOnTable):
    """ A bouncy ball rolls around inside a low walled rink (0.45 x 0.5 m, elastic walls) at 0.25-0.4 m/s; keep the gripper hovering right above it.
    Success = tool point within 0.03 m of the ball in the plane and 0.03-0.12 m above it, for the last 10 control steps."""

    ball_radius = 0.035
    ball_density = 300.0
    goal_radius = 0.03
    ball_speed_min = 0.25  # above PhysX's bounce threshold (about 0.2 m/s): slower impacts do not bounce
    ball_speed_max = 0.4
    rink = (-0.2, 0.25, -0.25, 0.25)  # x0, x1, y0, y1 (inner)

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        b = self.scene.create_actor_builder()
        b.add_sphere_collision(radius=self.ball_radius, density=self.ball_density, material=_material(0.3, 0.9))
        b.add_sphere_visual(radius=self.ball_radius, material=sapien.render.RenderMaterial(base_color=[0.9, 0.5, 0.1, 1]))
        b.initial_pose = sapien.Pose(p=[0, 0, self.ball_radius])
        self.ball = b.build(name="ball")
        x0, x1, y0, y1 = self.rink
        t, h = 0.01, 0.04
        wb = self.scene.create_actor_builder()
        wm = sapien.render.RenderMaterial(base_color=[0.5, 0.5, 0.55, 1])
        for p, hs in [([(x0 + x1) / 2, y0 - t, h / 2], [(x1 - x0) / 2 + 2 * t, t, h / 2]), ([(x0 + x1) / 2, y1 + t, h / 2], [(x1 - x0) / 2 + 2 * t, t, h / 2]),
                      ([x0 - t, (y0 + y1) / 2, h / 2], [t, (y1 - y0) / 2, h / 2]), ([x1 + t, (y0 + y1) / 2, h / 2], [t, (y1 - y0) / 2, h / 2])]:
            wb.add_box_collision(pose=sapien.Pose(p=p), half_size=hs, material=_material(0.1, 0.9))
            wb.add_box_visual(pose=sapien.Pose(p=p), half_size=hs, material=wm)
        wb.initial_pose = sapien.Pose(p=[0, 0, 0])
        self.rink_walls = wb.build_static(name="rink")
        self.goal_region = self._goal_marker(self.goal_radius)  # follows nothing: kept for the common observation code
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = torch.rand(b) * 0.15 - 0.05
            xyz[:, 1] = (torch.rand(b) * 2 - 1) * 0.1
            xyz[:, 2] = self.ball_radius
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            ang = torch.rand(b) * 2 * np.pi
            sp = self.ball_speed_min + torch.rand(b) * (self.ball_speed_max - self.ball_speed_min)
            v = torch.stack([sp * torch.cos(ang), sp * torch.sin(ang), torch.zeros(b)], 1)
            self.ball.set_linear_velocity(v)
            self.ball.set_angular_velocity(torch.stack([-v[:, 1] / self.ball_radius, v[:, 0] / self.ball_radius, torch.zeros(b)], 1))  # rolling
            g = xyz.clone()
            g[:, 2] = 1e-3
            self._set_goal(g)
            if not hasattr(self, "_streak") or self._streak.device != torch.device(self.device):
                self._streak = torch.zeros(self.num_envs)
            self._streak[env_idx] = 0
        self.reached_status[env_idx] = 0.0

    def evaluate(self):
        d = self.agent.tcp.pose.p - self.ball.pose.p
        dxy = torch.linalg.norm(d[:, :2], axis=1)
        ok = (dxy < 0.03) & (d[:, 2] > 0.03) & (d[:, 2] < 0.12)
        self._streak = torch.where(ok, self._streak + 1, torch.zeros_like(self._streak))
        return {"success": self._streak >= 10, "above": ok, "dxy": dxy, "dz": d[:, 2]}

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # close in the plane, at a height of about 0.07 m above the ball
        reward = (1 - torch.tanh(10 * info["dxy"])) + (1 - torch.tanh(10 * (info["dz"] - 0.07).abs())) + info["above"].float()
        reward[info["success"]] = 4.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 4.0


@register_env("KMN-Dyn-StopTwoBalls-v1", max_episode_steps=120)
class StopTwoBallsEnv(_DynBase):
    """ Two balls roll in from both sides (0.25-0.4 m/s) on two lanes in front of the robot; stop both inside the goal circle (radius 0.12 m).
    Success = both balls inside the circle and slower than 0.05 m/s."""

    ball_speed_min = 0.25
    ball_speed_max = 0.4
    goal_radius = 0.12
    stop_speed = 0.05

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.ball = _sphere(self.scene, self.ball_radius, self.ball_density, [0, 0.2, 0.8, 1], "ball")
        self.ball2 = _sphere(self.scene, self.ball_radius, self.ball_density, [0.8, 0.2, 0.1, 1], "ball2")
        self.goal_region = self._goal_marker(self.goal_radius)
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._place_robot()  # RollBall layout
            gx = (torch.rand(b) * 2 - 1) * 0.08 - 0.1
            side = torch.where(torch.rand(b) < 0.5, -1.0, 1.0)
            for k, (ball, lane, sgn) in enumerate([(self.ball, 0.48, side), (self.ball2, 0.62, -side)]):
                xyz = torch.zeros((b, 3))
                xyz[:, 0] = gx + sgn * (0.35 + torch.rand(b) * 0.1)
                xyz[:, 1] = lane + (torch.rand(b) * 2 - 1) * 0.02
                xyz[:, 2] = self.ball_radius
                ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
                sp = self.ball_speed_min + torch.rand(b) * (self.ball_speed_max - self.ball_speed_min)
                v = torch.zeros((b, 3))
                v[:, 0] = -sgn * sp
                ball.set_linear_velocity(v)
                ball.set_angular_velocity(torch.stack([torch.zeros(b), -sgn * sp / self.ball_radius, torch.zeros(b)], 1))
            g = torch.zeros((b, 3))
            g[:, 0] = gx
            g[:, 1] = 0.55
            g[:, 2] = 1e-3
            self._set_goal(g)
        self.reached_status[env_idx] = 0.0

    def _ball_state(self, ball):
        d = torch.linalg.norm(ball.pose.p[:, :2] - self.goal_region.pose.p[:, :2], axis=1)
        sp = torch.linalg.norm(ball.linear_velocity, axis=1)
        return d, sp, (d < self.goal_radius) & (sp < self.stop_speed)

    def evaluate(self):
        d1, s1, ok1 = self._ball_state(self.ball)
        d2, s2, ok2 = self._ball_state(self.ball2)
        return {"success": ok1 & ok2, "d1": d1, "d2": d2, "s1": s1, "s2": s2, "ok1": ok1, "ok2": ok2}

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(goal_pos=self.goal_region.pose.p, ball_pose=self.ball.pose.raw_pose, ball_vel=self.ball.linear_velocity,
                       ball2_pose=self.ball2.pose.raw_pose, ball2_vel=self.ball2.linear_velocity,
                       tcp_to_ball_pos=self.ball.pose.p - self.agent.tcp.pose.p, tcp_to_ball2_pos=self.ball2.pose.p - self.agent.tcp.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        # each ball: to the goal and slow inside it; the tool goes to the ball that is not settled yet (the faster-moving one first)
        r = torch.zeros(self.num_envs, device=self.device)
        for d, s in ((info["d1"], info["s1"]), (info["d2"], info["s2"])):
            inside = (d < self.goal_radius).float()
            r = r + (1 - torch.tanh(5 * d)) + 2 * inside * (1 - torch.tanh(5 * s))
        t1 = torch.linalg.norm(self.ball.pose.p - self.agent.tcp.pose.p, axis=1)
        t2 = torch.linalg.norm(self.ball2.pose.p - self.agent.tcp.pose.p, axis=1)
        tgt = torch.where(info["ok1"], t2, torch.where(info["ok2"], t1, torch.where(info["s1"] > info["s2"], t1, t2)))
        r = r + 0.5 * (1 - torch.tanh(5 * tgt))
        r[info["success"]] = 8.0
        return r

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 8.0


@register_env("KMN-Dyn-KeepPuckInZone-v1", max_episode_steps=120)
class KeepPuckInZoneEnv(KeepBallInZoneEnv):
    """ KeepBallInZone with a puck on SlidePuck's low-friction plate instead of a ball: after each kick (0.2-0.35 m/s) the puck slides far.
    Same success rule (inside now and for 80 % of the steps since step 20, from step 60 on)."""

    puck_half_size = 0.025
    puck_density = 500.0
    plate_friction = 0.02
    kick_min = 0.2
    kick_max = 0.35
    plate_half = (0.35, 0.35, 0.005)
    plate_center = (0.025, 0.0)

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        pb = self.scene.create_actor_builder()
        pb.add_box_collision(half_size=list(self.plate_half), material=_material(self.plate_friction))
        pb.add_box_visual(half_size=list(self.plate_half), material=sapien.render.RenderMaterial(base_color=[0.85, 0.9, 0.95, 1]))
        pb.initial_pose = sapien.Pose(p=[self.plate_center[0], self.plate_center[1], self.plate_half[2]])
        self.plate = pb.build_static(name="plate")
        h = self.puck_half_size
        kb = self.scene.create_actor_builder()
        kb.add_box_collision(half_size=[h, h, 0.4 * h], material=_material(self.plate_friction), density=self.puck_density)
        kb.add_box_visual(half_size=[h, h, 0.4 * h], material=sapien.render.RenderMaterial(base_color=[0.1, 0.1, 0.1, 1]))
        kb.initial_pose = sapien.Pose(p=[0, 0, 0.1])
        self.ball = kb.build(name="puck")  # named ball so that the common code applies
        self.goal_region = self._goal_marker(self.goal_radius)
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)  # KeepBallInZone: zone, ball position, counters
        with torch.device(self.device):
            b = len(env_idx)
            g = torch.zeros((b, 3))
            g[:, 0] = torch.rand(b) * 0.15 - 0.05
            g[:, 1] = (torch.rand(b) * 2 - 1) * 0.1
            g[:, 2] = 2 * self.plate_half[2] + 1e-3
            self._set_goal(g)
            p = g.clone()
            p[:, 2] = 2 * self.plate_half[2] + 0.4 * self.puck_half_size
            self.ball.set_pose(Pose.create_from_pq(p=p, q=[1, 0, 0, 0]))
            self.ball.set_linear_velocity(torch.zeros((b, 3)))


@register_env("KMN-Dyn-ThrowOverWall-v1", max_episode_steps=100)
class ThrowOverWallEnv(TossBallEnv):
    """ TossBall-v1 with a wall (0.25 m high, 0.5 m wide) standing between the robot and the bin, 0.25 m in front of the bin: the ball has to be
    lobbed over it. Same success and reward as TossBall."""

    wall_height = 0.25

    def _load_scene(self, options: dict):
        super()._load_scene(options)
        wb = self.scene.create_actor_builder()
        hs = [0.25, 0.01, self.wall_height / 2]
        wb.add_box_collision(pose=sapien.Pose(p=[0, 0, self.wall_height / 2]), half_size=hs)
        wb.add_box_visual(pose=sapien.Pose(p=[0, 0, self.wall_height / 2]), half_size=hs, material=sapien.render.RenderMaterial(base_color=[0.55, 0.55, 0.6, 1]))
        wb.initial_pose = sapien.Pose(p=[0, 0.5, 0])
        self.wall = wb.build_kinematic(name="wall")

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)  # TossBall: ball, bin (bin_center), goal marker
        with torch.device(self.device):
            p = self.bin_center[env_idx].clone()
            p[:, 1] += 0.25  # toward the robot
            p[:, 2] = 0
            self.wall.set_pose(Pose.create_from_pq(p=p, q=[1, 0, 0, 0]))


@register_env("KMN-Dyn-VolleyBall-v1", max_episode_steps=80)
class VolleyBallEnv(_DynBase):
    """ RollBall's layout; a ball is lobbed from the far end toward the robot (about 1.2 m/s along the table, 2.5 m/s up, it lands near the robot
    after about 0.5 s); hit it back, in the air or on the bounce, into a goal circle at the far end. A goal counts once scored (latched)."""

    ball_speed_min = 1.0  # along the table, toward the robot
    ball_speed_max = 1.4
    lob_up = 2.5

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.ball = _sphere(self.scene, self.ball_radius, self.ball_density, [0.9, 0.9, 0.1, 1], "ball")
        self.goal_region = self._goal_marker(self.goal_radius)
        self.reached_status = torch.zeros(self.num_envs, dtype=torch.float32)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        self.reached_status = self.reached_status.to(self.device)
        with torch.device(self.device):
            b = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._place_robot()
            xyz = torch.zeros((b, 3))
            xyz[:, 0] = (torch.rand(b) * 2 - 1) * 0.1 - 0.1
            xyz[:, 1] = (torch.rand(b) * 2 - 1) * 0.05 - 0.1
            xyz[:, 2] = self.ball_radius
            self.ball.set_pose(Pose.create_from_pq(p=xyz, q=[1, 0, 0, 0]))
            v = torch.zeros((b, 3))
            v[:, 0] = (torch.rand(b) * 2 - 1) * 0.1
            v[:, 1] = self.ball_speed_min + torch.rand(b) * (self.ball_speed_max - self.ball_speed_min)
            v[:, 2] = self.lob_up
            self.ball.set_linear_velocity(v)
            g = torch.zeros((b, 3))
            g[:, 0] = (torch.rand(b) * 2 - 1) * 0.2 - 0.1
            g[:, 1] = torch.rand(b) * 0.2 - 0.6  # behind where the ball came from
            g[:, 2] = 1e-3
            self._set_goal(g)
            if not hasattr(self, "scored") or self.scored.device != torch.device(self.device):
                self.scored = torch.zeros(self.num_envs, dtype=torch.bool)
            self.scored[env_idx] = False
        self.reached_status[env_idx] = 0.0

    def evaluate(self):
        info = super().evaluate()  # RollBall: ball within goal_radius of the goal (xy)
        on_table = self.ball.pose.p[:, 2] < self.ball_radius + 0.02
        self.scored |= info["success"] & on_table
        info["in_goal_now"] = info["success"]
        info["success"] = self.scored.clone()
        return info


@register_env("KMN-Dyn-HitToMovingGoal-v1", max_episode_steps=80)
class HitToMovingGoalEnv(HitMovingBallEnv):
    """ KMN-Dyn-HitMovingBall-v1 (the ball rolls sideways at the start; a goal counts once scored) with the goal circle also sliding sideways
    (amplitude 0.15 m, 0.3-0.6 rad/s): both the ball and the goal move."""

    goal_amp = 0.15
    goal_omega_min = 0.3
    goal_omega_max = 0.6

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)  # HitMovingBall: rolling ball, RollBall's goal, scored flags
        with torch.device(self.device):
            b = len(env_idx)
            g = torch.zeros((b, 3))
            g[:, 0] = (torch.rand(b) * 2 - 1) * 0.2 - 0.1
            g[:, 1] = torch.rand(b) * 0.2 - 1.0 + self.goal_radius  # RollBall's goal range
            g[:, 2] = 1e-3
            if not hasattr(self, "goal_center") or self.goal_center.device != torch.device(self.device):
                self.goal_center = torch.zeros((self.num_envs, 3))
            self.goal_center[env_idx] = g
            _moving_init(self, env_idx, self.goal_omega_min, self.goal_omega_max)
            off, _ = _moving_offset(self, self.goal_amp, at_start=True)
            p = g.clone()
            p[:, 0] += off[env_idx]
            self._set_goal(p)

    def _before_control_step(self):
        off, _ = _moving_offset(self, self.goal_amp, 1.0 / self.control_freq)
        p = self.goal_center.clone()
        p[:, 0] += off
        self._set_goal(p)
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            _, v = _moving_offset(self, self.goal_amp)
            gv = torch.zeros((self.num_envs, 3), device=self.device)
            gv[:, 0] = v
            obs.update(goal_vel=gv)
        return obs


# jointed-object tasks (pendulum, dial, slider) live in kmn/dynamic_envs2.py; the import is guarded so that a problem there never breaks the tasks above
try:
    from kmn import dynamic_envs2  # noqa: F401, E402
except Exception as _e:  # noqa: BLE001
    print("kmn.dynamic_envs2 not loaded:", repr(_e)[:300], flush=True)
# wheel / lid / cart tasks live in kmn/dynamic_envs3.py; guarded the same way
try:
    from kmn import dynamic_envs3  # noqa: F401, E402
except Exception as _e:  # noqa: BLE001
    print("kmn.dynamic_envs3 not loaded:", repr(_e)[:300], flush=True)
# lever / closing lid / drawer tasks live in kmn/dynamic_envs4.py; guarded the same way
try:
    from kmn import dynamic_envs4  # noqa: F401, E402
except Exception as _e:  # noqa: BLE001
    print("kmn.dynamic_envs4 not loaded:", repr(_e)[:300], flush=True)
# door / crank tasks live in kmn/dynamic_envs5.py; guarded the same way
try:
    from kmn import dynamic_envs5  # noqa: F401, E402
except Exception as _e:  # noqa: BLE001
    print("kmn.dynamic_envs5 not loaded:", repr(_e)[:300], flush=True)
# sliding door / valve / ring-on-post tasks live in kmn/dynamic_envs6.py; guarded the same way
try:
    from kmn import dynamic_envs6  # noqa: F401, E402
except Exception as _e:  # noqa: BLE001
    print("kmn.dynamic_envs6 not loaded:", repr(_e)[:300], flush=True)
# closing sliding door / two flaps / tile-in-slot tasks live in kmn/dynamic_envs7.py; guarded the same way
try:
    from kmn import dynamic_envs7  # noqa: F401, E402
except Exception as _e:  # noqa: BLE001
    print("kmn.dynamic_envs7 not loaded:", repr(_e)[:300], flush=True)
# closing drawer / closing two flaps / ring off the post / tile out of the slot live in kmn/dynamic_envs8.py; guarded the same way
try:
    from kmn import dynamic_envs8  # noqa: F401, E402
except Exception as _e:  # noqa: BLE001
    print("kmn.dynamic_envs8 not loaded:", repr(_e)[:300], flush=True)
# moving drawer / moving sliding door / swapping flaps / one flap live in kmn/dynamic_envs9.py; guarded the same way
try:
    from kmn import dynamic_envs9  # noqa: F401, E402
except Exception as _e:  # noqa: BLE001
    print("kmn.dynamic_envs9 not loaded:", repr(_e)[:300], flush=True)
# closing one flap / moving door / placing ring / tile to mark live in kmn/dynamic_envs10.py; guarded the same way
try:
    from kmn import dynamic_envs10  # noqa: F401, E402
except Exception as _e:  # noqa: BLE001
    print("kmn.dynamic_envs10 not loaded:", repr(_e)[:300], flush=True)
# open-then-close tasks (drawer, door, sliding door, flaps) live in kmn/dynamic_envs11.py; guarded the same way
try:
    from kmn import dynamic_envs11  # noqa: F401, E402
except Exception as _e:  # noqa: BLE001
    print("kmn.dynamic_envs11 not loaded:", repr(_e)[:300], flush=True)
