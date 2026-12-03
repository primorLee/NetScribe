"""ManiSkill3 Bridge digital twins (WidowX 250S, SIMPLER real2sim scenes) adapted for state-based GPU RL.

Importing this module registers KMN-<original id> for the four Bridge tasks. Each subclasses the original env
(ManiSkill itself is not modified) and changes only what the state-based pipeline needs:

- obs_mode "state" / "state_dict" (the originals allow only "rgb+segmentation"): agent qpos (8: 6 arm joints +
  2 fingers), qvel (8), the arm controller's target EE pose in the robot base frame (7; the arm controller works
  on that target, so it belongs to the Markov state), then extra = TCP pose, instantaneous is_grasped(source),
  source pose, target pose, tcp->source, source->target: 51 dims. No camera is needed: with
  render_backend="none" no sensor is built and the greenscreen overlay is switched off (rgb_overlay_mode "none");
  "rgb+segmentation" still works with a render backend.
- reward_mode "normalized_dense" (also "dense", "sparse"): staged reach / grasp / carry over the target / release,
  below 5/6 until success, 1 on success (see compute_dense_reward).
- success exactly as the original evaluate() (bbox overlap of source over target, plus source-target contact for
  carrot and cube), except that the bounding boxes are each env's own (the original rotates every env's boxes by
  env 0's object orientation, a single-env leftover).
- resets without stepping physics: the original _initialize_episode lets every env's physics run 0.1 s (6.6 s if
  anything still moves anywhere) on every reset, which on partial resets (auto-reset after success) moves all other
  envs as well and costs up to 650 sim steps. Here the settled object poses of all xyz x quat configurations are
  computed once by the original settle procedure (first full reset) and later resets just place the settled poses.
  A partial reset also keeps the other envs' arm controller targets (see reset()).

The robot base is rotated 180 deg about z (base x = -world x). Control mode (unchanged):
arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos, 7 dims, unnormalized arm: a[:3] = target translation in
metres in the base frame, a[3:6] = XYZ Euler angles in radians left-multiplied onto the target rotation (base frame),
both applied to the previous *target* pose (use_target); a[6] = gripper, normalized: -1 closed (0.014), +1 open (0.038).
"""

import numpy as np
import sapien
import torch

from mani_skill.envs.tasks.digital_twins.bridge_dataset_eval.put_on_in_scene import (
    PutCarrotOnPlateInScene,
    PutEggplantInBasketScene,
    PutSpoonOnTableClothInScene,
    StackGreenCubeOnYellowCubeBakedTexInScene,
)
from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose

CONTROL_MODE = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"
GRIPPER_OPEN, GRIPPER_CLOSED = 0.037, 0.015  # finger joint range (each finger)

# measured initial arm configurations and robot base poses of the two Bridge setups (original _initialize_episode)
_INIT = {
    "flat_table": ([-0.01840777, 0.0398835, 0.22242722, -0.00460194, 1.36524296, 0.00153398, 0.037, 0.037],
                   sapien.Pose([0.147, 0.028, 0.870], q=[0, 0, 0, 1])),
    "sink": ([-0.2600599, -0.12875618, 0.04461369, -0.00652761, 1.7033415, -0.26983038, 0.037, 0.037],
             sapien.Pose([0.127, 0.060, 0.85], q=[0, 0, 0, 1])),
}


class _StateBridgeMixin:
    SUPPORTED_OBS_MODES = ("state", "state_dict", "none", "rgb+segmentation")
    SUPPORTED_REWARD_MODES = ("normalized_dense", "dense", "sparse", "none")
    eval_kwargs: dict = {}
    _init_cache = None  # settled object poses per configuration: p [K, n_obj, 3], q [K, n_obj, 4]

    def __init__(self, *args, obs_mode=None, **kwargs):
        # the greenscreen needs camera images; without them it is switched off
        self.rgb_overlay_mode = "background" if obs_mode == "rgb+segmentation" else "none"
        super().__init__(*args, obs_mode=obs_mode, **kwargs)

    # ---------------------------------------------------------------- helpers
    @property
    def tcp(self):
        """The arm controller's end-effector link (between the fingertips)."""
        return self.agent.robot.links_map["ee_gripper_link"]

    @property
    def source(self):
        return self.objs[self.source_obj_name]

    @property
    def target(self):
        return self.objs[self.target_obj_name]

    def _settle_all(self, seconds):
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()
        for _ in range(int(self.sim_freq * seconds / self.control_freq)):
            self.scene.step()
        if self.gpu_sim_enabled:
            self.scene._gpu_fetch_all()

    def _build_init_cache(self, qpos, robot_pose):
        """Settle every configuration once (original procedure: 0.5 s, 6 s more if anything still moves), with the
        robot at its initial configuration, and keep the resulting object poses."""
        n_q = len(self.quat_configs)
        K = len(self.xyz_configs) * n_q
        objs = list(self.objs.values())
        ps, qs = [], []
        for start in range(0, K, self.num_envs):
            k = torch.arange(start, start + self.num_envs, device=self.device).clamp(max=K - 1)
            for i, actor in enumerate(objs):
                actor.set_pose(Pose.create_from_pq(p=self.xyz_configs[k // n_q, i], q=self.quat_configs[k % n_q, i]))
                actor.set_linear_velocity(torch.zeros(3, device=self.device))
                actor.set_angular_velocity(torch.zeros(3, device=self.device))
            self.agent.robot.set_pose(robot_pose)
            self.agent.reset(init_qpos=qpos)
            self.agent.robot.set_joint_drive_targets(qpos.expand(self.num_envs, -1),
                                                     joints=self.agent.robot.get_active_joints())
            self._settle_all(0.5)
            moving = sum(torch.linalg.norm(o.linear_velocity, dim=-1).sum() for o in objs) > 1e-3 or \
                sum(torch.linalg.norm(o.angular_velocity, dim=-1).sum() for o in objs) > 1e-2
            if moving:
                self._settle_all(6)
            n = min(self.num_envs, K - start)
            ps.append(torch.stack([o.pose.p[:n] for o in objs], 1))
            qs.append(torch.stack([o.pose.q[:n] for o in objs], 1))
        type(self)._init_cache = (torch.cat(ps).cpu(), torch.cat(qs).cpu())

    # ---------------------------------------------------------------- resets
    def reset(self, seed=None, options=None):
        """A partial reset (options["env_idx"]) leaves the other envs' arm controller targets as they were: BaseEnv
        resets every controller with an all-true reset mask, which would snap each env's target pose to its current
        EE pose whenever any env resets (use_target controller), so under auto-reset the controller would behave
        differently than in fixed-length evaluation."""
        env_idx = (options or {}).get("env_idx")
        arm, saved = None, None
        if env_idx is not None:
            arm = getattr(getattr(getattr(self, "agent", None), "controller", None), "controllers", {}).get("arm")
        if arm is not None and getattr(arm, "_target_pose", None) is not None:
            saved = arm._target_pose.raw_pose.clone()
        obs, info = super().reset(seed=seed, options=options)
        if saved is not None:
            keep = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            keep[torch.as_tensor(env_idx, device=self.device)] = False
            arm._target_pose.raw_pose[keep] = saved[keep]
            obs = self.get_obs(info)
            self._last_obs = obs
        return obs, info

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            b = len(env_idx)
            qpos, robot_pose = _INIT[self.scene_setting]
            qpos = torch.tensor(qpos, dtype=torch.float32)
            if self._init_cache is None:
                mask = self.scene._reset_mask.clone()
                self.scene._reset_mask[:] = True
                self._build_init_cache(qpos, robot_pose)
                self.scene._reset_mask[:] = mask
            cache_p, cache_q = (c.to(self.device) for c in self._init_cache)
            n_q = len(self.quat_configs)
            K = len(self.xyz_configs) * n_q
            if "episode_id" in options:  # same mapping as the original (episode_id % K)
                k = torch.as_tensor(options["episode_id"], device=self.device).reshape(-1) % K
                k = k.expand(b) if len(k) == 1 else k
            else:
                k = torch.randint(0, len(self.xyz_configs), size=(b,)) * n_q + torch.randint(0, n_q, size=(b,))
            for i, actor in enumerate(self.objs.values()):
                actor.set_pose(Pose.create_from_pq(p=cache_p[k, i], q=cache_q[k, i]))
                actor.set_linear_velocity(torch.zeros((b, 3)))
                actor.set_angular_velocity(torch.zeros((b, 3)))
            self.agent.robot.set_pose(robot_pose)
            self.agent.reset(init_qpos=qpos)

            names = list(self.objs.keys())
            if getattr(self, "src_bbox_world", None) is None:
                n = self.num_envs
                self.src_bbox_world = torch.zeros((n, 3))
                self.tgt_bbox_world = torch.zeros((n, 3))
                self.episode_obj_xyzs_after_settle = {name: torch.zeros((n, 3)) for name in names}
                self.consecutive_grasp = torch.zeros(n, dtype=torch.int32)
                self.episode_stats = {key: torch.zeros(n, dtype=torch.bool) for key in
                                      ("moved_correct_obj", "moved_wrong_obj", "is_src_obj_grasped",
                                       "consecutive_grasp", "src_on_target")}
            # bbox sizes rotated by each env's own settled orientation (the original uses env 0's for all envs)
            i_s, i_t = names.index(self.source_obj_name), names.index(self.target_obj_name)
            size_s = self.episode_model_bbox_sizes[self.source_obj_name].float()
            size_t = self.episode_model_bbox_sizes[self.target_obj_name].float()
            self.src_bbox_world[env_idx] = (quaternion_to_matrix(cache_q[k, i_s]) @ size_s[:, None])[..., 0]
            self.tgt_bbox_world[env_idx] = (quaternion_to_matrix(cache_q[k, i_t]) @ size_t[:, None])[..., 0]
            for i, name in enumerate(names):
                self.episode_obj_xyzs_after_settle[name][env_idx] = cache_p[k, i]
            self.episode_source_obj_xyz_after_settle = self.episode_obj_xyzs_after_settle[self.source_obj_name]
            self.episode_target_obj_xyz_after_settle = self.episode_obj_xyzs_after_settle[self.target_obj_name]
            self.consecutive_grasp[env_idx] = 0
            for v in self.episode_stats.values():
                v[env_idx] = False

    # ---------------------------------------------------------------- success (original _evaluate, per-env boxes)
    def evaluate(self):
        return self._kmn_evaluate(**self.eval_kwargs)

    def _kmn_evaluate(self, success_require_src_completely_on_target=True, z_flag_required_offset=0.02):
        src, tgt = self.source, self.target
        is_grasped = self.agent.is_grasping(src)
        self.consecutive_grasp += is_grasped
        self.consecutive_grasp[~is_grasped] = 0
        tgt_half = self.tgt_bbox_world / 2
        src_half = self.src_bbox_world / 2
        offset = src.pose.p - tgt.pose.p
        xy_flag = torch.linalg.norm(offset[:, :2], dim=1) <= torch.linalg.norm(tgt_half[:, :2], dim=1) + 0.003
        z_flag = (offset[:, 2] > 0) & (offset[:, 2] - tgt_half[:, 2] - src_half[:, 2] <= z_flag_required_offset)
        src_on_target = xy_flag & z_flag
        if success_require_src_completely_on_target:
            forces = self.scene.get_pairwise_contact_forces(src, tgt)
            src_on_target = src_on_target & (torch.linalg.norm(forces, dim=1) > 0.05)
        st = self.episode_stats
        st["src_on_target"] = src_on_target
        st["is_src_obj_grasped"] = st["is_src_obj_grasped"] | is_grasped
        st["consecutive_grasp"] = st["consecutive_grasp"] | (self.consecutive_grasp >= 5)
        return dict(**st, success=src_on_target, is_grasped=is_grasped, xy_flag=xy_flag, z_flag=z_flag)

    # ---------------------------------------------------------------- state observation
    def _get_obs_extra(self, info: dict):
        tcp = self.tcp.pose
        src, tgt = self.source.pose, self.target.pose
        return dict(tcp_pose=tcp.raw_pose, is_grasped=info["is_grasped"].float()[:, None],
                    src_pose=src.raw_pose, tgt_pose=tgt.raw_pose,
                    tcp_to_src=src.p - tcp.p, src_to_tgt=tgt.p - src.p)

    # ---------------------------------------------------------------- reward
    def place_goal(self):
        """Where the source's centre rests when it lies on the target (target centre + both half heights)."""
        goal = self.target.pose.p.clone()
        goal[:, 2] += (self.tgt_bbox_world[:, 2].abs() + self.src_bbox_world[:, 2].abs()) / 2
        return goal

    def compute_dense_reward(self, obs, action, info):
        """reach (0-1); grasped: 2 + carry (2-3); source over the target (the success box test without the
        contact): 4 + released (4-5); success: 6."""
        src_p, tcp_p = self.source.pose.p, self.tcp.pose.p
        reach = 1 - torch.tanh(5 * torch.linalg.norm(src_p - tcp_p, dim=1))
        goal = self.place_goal()
        dxy = torch.linalg.norm((goal - src_p)[:, :2], dim=1)
        carry_t = goal.clone()
        carry_t[:, 2] += dxy.clamp(max=0.05)  # lifted while away from the target, lowered as it gets over it
        carry = 1 - torch.tanh(5 * torch.linalg.norm(carry_t - src_p, dim=1))
        grasped = info["is_grasped"]
        over = info["xy_flag"] & info["z_flag"]
        r = reach
        r = torch.where(grasped, 2 + carry, r)
        r = torch.where(over, 4 + (~grasped).float(), r)
        return torch.where(info["success"], torch.full_like(r, 6.0), r)

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs, action, info) / 6.0


@register_env("KMN-PutCarrotOnPlateInScene-v1", max_episode_steps=60, asset_download_ids=["bridge_v2_real2sim"])
class KMNPutCarrotOnPlateInScene(_StateBridgeMixin, PutCarrotOnPlateInScene):
    eval_kwargs = dict(success_require_src_completely_on_target=True)


@register_env("KMN-PutEggplantInBasketScene-v1", max_episode_steps=120, asset_download_ids=["bridge_v2_real2sim"])
class KMNPutEggplantInBasketScene(_StateBridgeMixin, PutEggplantInBasketScene):
    eval_kwargs = dict(success_require_src_completely_on_target=False, z_flag_required_offset=0.06)


@register_env("KMN-PutSpoonOnTableClothInScene-v1", max_episode_steps=60, asset_download_ids=["bridge_v2_real2sim"])
class KMNPutSpoonOnTableClothInScene(_StateBridgeMixin, PutSpoonOnTableClothInScene):
    eval_kwargs = dict(success_require_src_completely_on_target=False)


@register_env("KMN-StackGreenCubeOnYellowCubeBakedTexInScene-v1", max_episode_steps=60,
              asset_download_ids=["bridge_v2_real2sim"])
class KMNStackGreenCubeOnYellowCubeBakedTexInScene(_StateBridgeMixin, StackGreenCubeOnYellowCubeBakedTexInScene):
    eval_kwargs = dict(success_require_src_completely_on_target=True)


ENV_IDS = ("KMN-PutCarrotOnPlateInScene-v1", "KMN-PutEggplantInBasketScene-v1",
           "KMN-PutSpoonOnTableClothInScene-v1", "KMN-StackGreenCubeOnYellowCubeBakedTexInScene-v1")
