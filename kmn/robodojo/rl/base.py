"""The part every GPU-parallel RoboDojo task shares: two ARX X5 arms on RoboDojo's table, driven by RoboDojo's
joint actions, replicated over num_envs environments (Isaac Lab DirectRLEnv).

- Actions: (n, 14) = [left arm 6, left gripper opening 0..1, right arm 6, right gripper], absolute targets at 25 Hz,
  applied over 10 physics substeps of 4 ms with RoboDojo's interpolation, gripper rate limit and mimic joint
  (kmn/robodojo/control.py arithmetic, batched on the sim device).
- Physics: dt 0.004 and IsaacLab's PhysxCfg defaults, which are RoboDojo's settings (env/environment/base_env.py),
  on GPU PhysX as RoboDojo forces it (overwrite_gpu_setting(1)); larger GPU contact buffers for thousands of envs.
- Robot state: joints as hold actions, arm joint velocities, end-effector (link6) and fingertip poses; the
  back-to-origin reference is link6's pose at the init joints, which every reset restores.

A task subclass adds its objects (_setup_objects, filling self.objects), their resets (_reset_objects),
observations, success and rewards.
"""

import torch

from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.utils import configclass

from kmn.robodojo import control
from kmn.robodojo.rl import layout, scene, success

SIDES = ("left", "right")


@configclass
class DualX5Cfg(DirectRLEnvCfg):
    decimation = control.SUBSTEPS
    action_space = 14
    state_space = 0
    sim: SimulationCfg = SimulationCfg(dt=0.004, render_interval=control.SUBSTEPS,
                                       physx=PhysxCfg(gpu_max_rigid_contact_count=2 ** 24,
                                                      gpu_max_rigid_patch_count=2 ** 22,
                                                      # IsaacLab's 2**26: plug_in_charger's DAgger logged "collisionStackSize
                                                      # buffer overflow ... Contacts have been dropped" (asking for up to 231 MB)
                                                      gpu_collision_stack_size=2 ** 29))
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1024, env_spacing=2.5, replicate_physics=True)
    # True: every object's rigid body gets a MassAPI with its configured mass (spawn.mass_props.mass), as RoboDojo's
    # rigid.py set_mass does. The objects' USDs carry no MassAPI, so the spawner's mass_props changed nothing ("Could not perform
    # 'modify_mass_properties'") and PhysX took the mass from the collision volume. False: that old behaviour.
    object_mass_api: bool = True


def episode_seconds(step_lim):
    """Episode length of step_lim 25 Hz actions."""
    return step_lim * control.SUBSTEPS * 0.004


class DualX5Env(DirectRLEnv):
    cfg: DualX5Cfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        self.n_done, self.n_success = 0, 0  # finished episodes / successful ones since count_episodes() last ran
        super().__init__(cfg, render_mode, **kwargs)
        for name, o in self.objects.items():  # the masses PhysX uses (object_mass_api)
            print(f"{name}: PhysX mass {float(o.root_physx_view.get_masses().mean()):.4f} kg", flush=True)
        r = self.robots
        self.arm_ids = {s: r[s].find_joints(scene.ARM_JOINTS, preserve_order=True)[0] for s in SIDES}
        self.grip_ids = {s: r[s].find_joints(scene.GRIPPER_JOINTS, preserve_order=True)[0] for s in SIDES}
        self.ee_body = {s: r[s].find_bodies("link6")[0][0] for s in SIDES}
        self.finger_bodies = {s: r[s].find_bodies(["link7", "link8"], preserve_order=True)[0] for s in SIDES}
        n = self.num_envs
        self.targets = torch.zeros(n, 14, device=self.device, dtype=torch.float64)
        self.arm_start = {s: torch.zeros(n, 6, device=self.device) for s in SIDES}
        self.grip_start = {s: torch.zeros(n, device=self.device, dtype=torch.float64) for s in SIDES}
        self.substep = 0
        self.ee_origin = {s: self.ee_pose(s).clone() for s in SIDES}  # the robots are at their init joints here

    # --- scene ---------------------------------------------------------------------------------------------------
    def _setup_scene(self):
        self.robots = {s: Articulation(scene.x5_cfg(f"/World/envs/env_.*/Robot_{s}", s)) for s in SIDES}
        self.objects = {}
        self._setup_objects()
        if self.cfg.object_mass_api:
            for name, o in self.objects.items():
                mass = getattr(getattr(o.cfg.spawn, "mass_props", None), "mass", None)
                if mass is not None:
                    scene.define_mass(o.cfg.prim_path.replace("env_.*", "env_0"), mass)
                    print(f"{name}: mass {mass:.3f} kg (MassAPI)", flush=True)
        scene.spawn_table_and_ground()
        self.scene.clone_environments(copy_from_source=False)
        for s, r in self.robots.items():
            self.scene.articulations[f"robot_{s}"] = r
        for name, o in self.objects.items():
            self.scene.rigid_objects[name] = o

    def _setup_objects(self):
        raise NotImplementedError

    # --- actions -------------------------------------------------------------------------------------------------
    def _pre_physics_step(self, actions):
        self.targets = actions.to(self.device, torch.float64).clone()
        for s in SIDES:
            q = self.robots[s].data.joint_pos
            self.arm_start[s] = q[:, self.arm_ids[s]].clone()
            self.grip_start[s] = q[:, self.grip_ids[s][0]].double()
        self.substep = 0

    def _apply_action(self):
        k = min(self.substep, control.SUBSTEPS - 1)
        a = control.alphas()[k]
        for j, s in enumerate(SIDES):
            target = self.targets[:, 7 * j:7 * j + 6]
            arm = target.float() if k >= control.INTERP else \
                ((self.arm_start[s] * (1 - a)).double() + a * target).float()
            g_tgt = control.gripper_joint(self.targets[:, 7 * j + 6], scene.GRIPPER_SCALE, 1)
            g = g_tgt if k >= control.INTERP else (1 - a) * self.grip_start[s] + a * g_tgt
            g = g.clamp(*scene.GRIPPER_SCALE)
            g = control.rate_limit(g, self.robots[s].data.joint_pos[:, self.grip_ids[s][0]], scene.GRIPPER_SCALE)
            self.robots[s].set_joint_position_target(arm, joint_ids=self.arm_ids[s])
            self.robots[s].set_joint_position_target(control.mimic(g, (0,) + scene.GRIPPER_MIMIC).to(self.device),
                                                     joint_ids=self.grip_ids[s])
        self.substep += 1

    # --- state ---------------------------------------------------------------------------------------------------
    def joint_actions(self):
        """Current joints as hold actions, (num_envs, 14) float64 (gripper openings in 0..1)."""
        out = []
        s0, s1 = scene.GRIPPER_SCALE
        for s in SIDES:
            q = self.robots[s].data.joint_pos
            out += [q[:, self.arm_ids[s]].double(),
                    ((q[:, self.grip_ids[s][0]].double() - s0) / (s1 - s0)).clamp(0, 1)[:, None]]
        return torch.cat(out, 1)

    def ee_pose(self, s):
        """End-effector link pose (num_envs, 7) [xyz env-relative, quat wxyz world], as RoboDojo reads it."""
        p = self.robots[s].data.body_link_pose_w[:, self.ee_body[s]].clone()
        p[:, :3] -= self.scene.env_origins
        return p

    def tcp(self, s):
        """Midpoint of the two fingers, (num_envs, 3) env-relative."""
        p = self.robots[s].data.body_link_pos_w[:, self.finger_bodies[s]].mean(1)
        return p - self.scene.env_origins

    def tcp_jacobian(self, s):
        """(n, 6, 6) Jacobian of side s's fingertip midpoint (rows: linear, then angular velocity, env-frame axes) with
        respect to its arm joints, from PhysX's link6 Jacobian."""
        r = self.robots[s]
        jac = r.root_physx_view.get_jacobians()[:, self.ee_body[s] - 1][:, :, self.arm_ids[s]]  # fixed base: body - 1
        offset = r.data.body_link_pos_w[:, self.finger_bodies[s]].mean(1) - r.data.body_link_pos_w[:, self.ee_body[s]]
        return layout.point_jacobian(jac, offset)

    def cartesian_arm_targets(self, s, twist, damping=0.05):
        """Arm joint targets (n, 6) of side s: the current joints plus the damped-least-squares joint delta that moves the
        fingertip midpoint by twist[:, :3] (m) and turns the hand about it by twist[:, 3:] (rad, axis-angle), both in the
        env frame (its axes are the world's). Clamped to the soft joint limits."""
        r = self.robots[s]
        jac = self.tcp_jacobian(s)
        dq = layout.damped_least_squares(jac, twist.to(jac.dtype), damping)
        limits = r.data.soft_joint_pos_limits[:, self.arm_ids[s]]
        return (r.data.joint_pos[:, self.arm_ids[s]] + dq).clamp(limits[..., 0], limits[..., 1])

    def object_pose(self, name):
        """(num_envs, 3) position relative to the env origin, (num_envs, 4) quaternion wxyz."""
        o = self.objects[name]
        return o.data.root_pos_w - self.scene.env_origins, o.data.root_quat_w

    def robot_obs(self):
        """Joints as actions (14), arm joint velocities (12), end-effector poses (14), fingertip midpoints (6)."""
        vel = torch.cat([self.robots[s].data.joint_vel[:, self.arm_ids[s]] for s in SIDES], 1)
        ee = torch.cat([self.ee_pose(s) for s in SIDES] + [self.tcp(s) for s in SIDES], 1)
        return torch.cat([self.joint_actions().float(), vel, ee], 1)

    def back_to_origin(self):
        return success.all_robot_back_to_origin([self.ee_pose(s) for s in SIDES], [self.ee_origin[s] for s in SIDES])

    # --- resets --------------------------------------------------------------------------------------------------
    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robots["left"]._ALL_INDICES
        ls = getattr(self, "last_success", None)  # set by the task's _get_dones (True: the episode ended in success)
        if ls is not None:
            self.n_done += len(env_ids)
            self.n_success = self.n_success + ls[env_ids].sum()  # stays on the device (no sync per reset)
        super()._reset_idx(env_ids)
        for s in SIDES:
            r = self.robots[s]
            r.write_joint_state_to_sim(r.data.default_joint_pos[env_ids], r.data.default_joint_vel[env_ids],
                                       env_ids=env_ids)
            r.set_joint_position_target(r.data.default_joint_pos[env_ids], env_ids=env_ids)
        self._reset_objects(env_ids)
        self.scene.write_data_to_sim()

    def _reset_objects(self, env_ids):
        raise NotImplementedError

    def count_episodes(self):
        """(finished episodes, successful ones) since the last call, then zeroed: the trainer's stop rule. An
        episode ends at its first success (terminated), so the share is the official-style "success once"."""
        d, s = self.n_done, int(self.n_success)
        self.n_done, self.n_success = 0, 0
        return d, s

    def place(self, name, env_ids, xy, z, quat):
        """Put object `name` at rest at env-relative (xy, z) with quaternion quat in the given envs."""
        o = self.objects[name]
        state = o.data.default_root_state[env_ids].clone()
        state[:, 0:2] = xy
        state[:, 2] = z
        state[:, 3:7] = quat
        state[:, 7:] = 0.0
        state[:, :3] += self.scene.env_origins[env_ids]
        o.write_root_state_to_sim(state, env_ids=env_ids)

