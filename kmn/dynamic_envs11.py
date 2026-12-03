"""An eleventh set of arm tasks for ManiSkill 3 (GPU-parallel, Panda gripper, fixed base on the table). Task definitions and parameters are our own design.
Two-phase tasks on scenes that already passed the physics check: open the object past a mark, then close it again. Whether the object has been
opened is part of the observation (obs "opened"), so the policy stays Markov.

  KMN-Dyn-PeekDrawer-v1       the OpenDrawer drawer (closed): pull it out past 10 cm (the red mark), then push it shut: success = it has been past 10 cm and is
                              now within 6 mm of closed and slower than 0.01 m/s, for the last 10 control steps
  KMN-Dyn-PeekDoor-v1         the OpenDoor door (closed): open it past 1.0 rad (the red mark), then shut it: success = has been past 1.0 rad, now < 0.05 rad
                              and slower than 0.2 rad/s, for the last 10 control steps
  KMN-Dyn-PeekSlidingDoor-v1  the SlidingDoor panel (closed): slide it past 10 cm (the red mark), then back shut: success = has been past 10 cm, now within
                              6 mm of closed and slower than 0.01 m/s, for the last 10 control steps
  KMN-Dyn-PeekFlaps-v1        the two half lids of OpenTwoFlaps (closed): open each past 1.9 rad, then close both: success = each has been past 1.9 rad, both
                              now < 0.15 rad and slower than 0.2 rad/s, for the last 10 control steps

Variant knobs: as the forward tasks (drawer_*, door_*, sdoor_*, flap_*).
  physics check: python scripts/check_art_envs.py [N] KMN-Dyn-PeekDrawer-v1,KMN-Dyn-PeekDoor-v1,KMN-Dyn-PeekSlidingDoor-v1,KMN-Dyn-PeekFlaps-v1
"""
from typing import Any

import torch

from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.types import Array

from kmn.dynamic_envs4 import OpenDrawerEnv
from kmn.dynamic_envs5 import OpenDoorEnv
from kmn.dynamic_envs6 import SlidingDoorEnv
from kmn.dynamic_envs7 import OpenTwoFlapsEnv


class _Peek:
    """Mixin for one-joint objects: latch `opened` once q > open_at; success = opened and q < close_tol and |qd| < vmax, held hold_steps. The forward task's
    open_min = open_max = open_at, so its red mark shows how far to open. Subclasses give _joint() -> (q, qd)."""

    open_at = 0.1
    close_tol = 0.006
    vmax = 0.01

    def _latch(self):
        if not hasattr(self, "opened"):
            self.opened = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        elif self.opened.device != self.agent.tcp.pose.p.device:  # ("cuda" != "cuda:0": move, never recreate, or the latch is lost every call)
            self.opened = self.opened.to(self.agent.tcp.pose.p.device)
        return self.opened

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        self._latch()[env_idx] = False

    def evaluate(self):
        q, qd = self._joint()
        opened = self._latch()
        opened |= q > self.open_at
        ok = opened & (q < self.close_tol) & (torch.abs(qd) < self.vmax)
        return {"success": self._hold(ok), "on_target": ok, "opened": opened.clone(), "pos_err": q - self.target, "angle_err": q - self.target}

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs.update(opened=info["opened"].float()[:, None])
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        q, qd = self._joint()
        d = torch.linalg.norm(self._handle_pos() - self.agent.tcp.pose.p, axis=1)
        reach = 1 - torch.tanh(5 * d)
        op = info["opened"]
        prog = torch.where(op, 2 + 2 * torch.clamp(1 - q / self.open_at, 0, 1), 2 * torch.clamp(q / self.open_at, 0, 1))
        still = (1 - torch.tanh(10 * torch.abs(qd))) * info["on_target"]
        reward = reach + prog + still
        reward[info["success"]] = 6.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 6.0


@register_env("KMN-Dyn-PeekDrawer-v1", max_episode_steps=150)
class PeekDrawerEnv(_Peek, OpenDrawerEnv):
    """ Open the drawer past 10 cm, then close it."""

    open_min = 0.1
    open_max = 0.1

    def _joint(self):
        return self.drawer_art.qpos[:, 0], self.drawer_art.qvel[:, 0]


@register_env("KMN-Dyn-PeekSlidingDoor-v1", max_episode_steps=150)
class PeekSlidingDoorEnv(_Peek, SlidingDoorEnv):
    """ Slide the panel past 10 cm, then back shut."""

    open_min = 0.1
    open_max = 0.1

    def _joint(self):
        return self.sdoor_art.qpos[:, 0], self.sdoor_art.qvel[:, 0]


@register_env("KMN-Dyn-PeekDoor-v1", max_episode_steps=150)
class PeekDoorEnv(_Peek, OpenDoorEnv):
    """ Open the door past 1.0 rad, then shut it."""

    open_at = 1.0
    close_tol = 0.05
    vmax = 0.2
    open_min = 1.0
    open_max = 1.0

    def _joint(self):
        return self.door_art.qpos[:, 0], self.door_art.qvel[:, 0]


@register_env("KMN-Dyn-PeekFlaps-v1", max_episode_steps=150)
class PeekFlapsEnv(OpenTwoFlapsEnv):
    """ Open each flap past 1.9 rad, then close both (< 0.15 rad)."""

    close_angle = 0.15

    def _latch(self):
        if not hasattr(self, "opened"):
            self.opened = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        elif self.opened.device != self.agent.tcp.pose.p.device:
            self.opened = self.opened.to(self.agent.tcp.pose.p.device)
        return self.opened

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        super()._initialize_episode(env_idx, options)
        self._latch()[env_idx] = False

    def evaluate(self):
        q, qd = self.flapbox.qpos, self.flapbox.qvel
        opened = self._latch()
        opened |= q > self.open_angle
        ok = opened.all(1) & (q < self.close_angle).all(1) & (torch.abs(qd) < 0.2).all(1)
        return {"success": self._hold(ok), "both_open": ok, "opened": opened.clone(), "flaps_open": opened.float().sum(1), "flap_angles": q}

    def _get_obs_extra(self, info: dict):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            obs.update(opened=info["opened"].float())
        return obs

    def compute_dense_reward(self, obs: Any, action: Array, info: dict):
        q = self.flapbox.qpos
        tp = self._tab_pos()
        d = torch.linalg.norm(tp - self.agent.tcp.pose.p[:, None, :], dim=2).min(1).values
        reach = 1 - torch.tanh(5 * d)
        op = info["opened"]
        prog = torch.where(op, 2 + 2 * torch.clamp(1 - q / self.stop_angle, 0, 1), 2 * torch.clamp(q / self.open_angle, 0, 1)).mean(1)
        still = (1 - torch.tanh(torch.abs(self.flapbox.qvel).sum(1))) * info["both_open"]
        reward = reach + prog + still
        reward[info["success"]] = 6.0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: Array, info: dict):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 6.0
