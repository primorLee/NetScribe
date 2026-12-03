"""A ninth set of arm tasks for ManiSkill 3 (GPU-parallel, Panda gripper, fixed base on the table). Task definitions and parameters are our own design.
New goals on scenes that already passed the physics check (kmn/dynamic_envs4.py, 6.py, 7.py); every goal is visible.

  KMN-Dyn-MoveDrawer-v1       the OpenDrawer drawer starts at a random opening; move it to the red mark (0.06-0.14 m), which is 4-10 cm away in either direction
                              (push in or pull out): OpenDrawer's success test (6 mm, slower than 0.01 m/s, last 10 control steps)
  KMN-Dyn-MoveSlidingDoor-v1  the same for the SlidingDoor panel
  KMN-Dyn-SwapFlaps-v1        of the two half lids of OpenTwoFlaps one starts open (on its stop) and one closed; reverse both: success = the open one < 0.15 rad,
                              the closed one > 1.9 rad, both slower than 0.2 rad/s, for the last 10 control steps
  KMN-Dyn-OpenOneFlap-v1      both half lids closed; open only the one on the side of the red mark: success = that one > 1.9 rad, the other < 0.15 rad, both
                              slower than 0.2 rad/s, for the last 10 control steps

Variant knobs (class attributes, train_state_ppo.py --set k=v): as the forward tasks (drawer_half, drawer_density, drawer_damping; sdoor_w, sdoor_h,
sdoor_density, sdoor_damping; flap_half, flap_density, flap_damping).
  physics check: python scripts/check_art_envs.py [N] KMN-Dyn-MoveDrawer-v1,KMN-Dyn-MoveSlidingDoor-v1,KMN-Dyn-SwapFlaps-v1,KMN-Dyn-OpenOneFlap-v1
"""
from typing import Any

import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import Array

from kmn.dynamic_envs2 import _visual_marker
from kmn.dynamic_envs4 import OpenDrawerEnv
from kmn.dynamic_envs6 import SlidingDoorEnv
from kmn.dynamic_envs7 import OpenTwoFlapsEnv


def _start_away(t, travel, b):
    """A start position 4-10 cm from target t (inside the joint's travel): below t for targets above the middle, above it otherwise."""
    d = 0.04 + torch.rand(b) * 0.06
    q0 = torch.where(t > 0.1, t - d, t + d)
    return q0.clamp(0.0, travel - 0.005)


# ----------------------------------------------------------------------------------------------------------------------------------------------- move drawer
@register_env("KMN-Dyn-MoveDrawer-v1", max_episode_steps=100)
class MoveDrawerEnv(OpenDrawerEnv):
    """ OpenDrawer with the drawer starting 4-10 cm from the target (either side)."""

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)  # target, mark
        with torch.device(self.device):
            b = len(env_idx)
            self.drawer_art.set_qpos(_start_away(self.target[env_idx], self.travel, b)[:, None])


# ----------------------------------------------------------------------------------------------------------------------------------------------- move sliding door
@register_env("KMN-Dyn-MoveSlidingDoor-v1", max_episode_steps=100)
class MoveSlidingDoorEnv(SlidingDoorEnv):
    """ SlidingDoor with the panel starting 4-10 cm from the target (either side)."""

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            self.sdoor_art.set_qpos(_start_away(self.target[env_idx], self.travel, b)[:, None])


# ----------------------------------------------------------------------------------------------------------------------------------------------- flaps with per-flap goals
class _FlapGoals(OpenTwoFlapsEnv):
    """OpenTwoFlaps with a goal per flap (goal [N, 2]: 1 = open, 0 = closed), shown to the policy (obs flap_goal) and by a red mark on the side of every flap
    that has to end up open."""

    close_angle = 0.15

    def _build_objects(self):
        super()._build_objects()
        self.goal_marks = [_visual_marker(self.scene, f"flap_mark_{k}", half_size=[0.02, 0.006, 0.001]) for k in ("a", "b")]
        self.goal = torch.zeros((self.num_envs, 2))

    def _set_goals(self, env_idx, g):
        if self.goal.device != torch.device(self.device):
            self.goal = self.goal.to(self.device)
        self.goal[env_idx] = g
        for i, (m, sgn) in enumerate(zip(self.goal_marks, (1.0, -1.0))):
            p = self.center[env_idx].clone()
            p[:, 1] += sgn * (self.flap_half + 0.05)
            p[:, 2] = torch.where(g[:, i] > 0.5, torch.full_like(p[:, 2], 0.001), torch.full_like(p[:, 2], -0.05))  # hidden under the table when not needed
            m.set_pose(Pose.create_from_pq(p=p))

    def _each_ok(self):
        q, qd = self.flapbox.qpos, self.flapbox.qvel
        want = self.goal > 0.5
        return torch.where(want, q > self.open_angle, q < self.close_angle) & (torch.abs(qd) < 0.2)

    def evaluate(self):
        each = self._each_ok()
        ok = each.all(1)
        return {"success": self._hold(ok), "both_open": ok, "flaps_open": each.float().sum(1), "flap_angles": self.flapbox.qpos}

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs.update(flap_goal=self.goal)
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        q = self.flapbox.qpos
        tp = self._tab_pos()
        d = torch.linalg.norm(tp - self.agent.tcp.pose.p[:, None, :], dim=2)
        todo = ~self._each_ok()
        d = torch.where(todo, d, torch.full_like(d, 10.0))
        reach = (1 - torch.tanh(5 * d.min(1).values)) * todo.any(1)  # go to a flap that is not where it should be
        want = self.goal > 0.5
        prog = torch.where(want, torch.clamp(q / self.open_angle, 0, 1), torch.clamp(1 - q / self.stop_angle, 0, 1)).mean(1)
        still = (1 - torch.tanh(torch.abs(self.flapbox.qvel).sum(1))) * info["both_open"]
        reward = reach + 3 * prog + still
        reward[info["success"]] = 5.0
        return reward


@register_env("KMN-Dyn-SwapFlaps-v1", max_episode_steps=100)
class SwapFlapsEnv(_FlapGoals):
    """ One flap starts open (start_angle, against its stop), the other closed; reverse both."""

    start_angle = 2.1

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            a_open = torch.rand(b) < 0.5
            q0 = torch.stack([torch.where(a_open, self.start_angle, 0.0), torch.where(a_open, 0.0, self.start_angle)], 1)
            self.flapbox.set_qpos(q0)
            self.flapbox.set_qvel(torch.zeros((b, 2)))
            self._set_goals(env_idx, (q0 < 1.0).float())


@register_env("KMN-Dyn-OpenOneFlap-v1", max_episode_steps=100)
class OpenOneFlapEnv(_FlapGoals):
    """ Both flaps closed; open only the one on the side of the red mark."""

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        with torch.device(self.device):
            b = len(env_idx)
            a = (torch.rand(b) < 0.5).float()
            self._set_goals(env_idx, torch.stack([a, 1 - a], 1))
