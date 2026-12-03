"""CPU-simulator adapters for scripts/train_state_ppo_cpu.py: robosuite, Meta-World v3, Gymnasium-Robotics and dm_control.
Optional benchmark packages may live in a separate folder named by the environment variable KMN_BM_PKGS; it is appended to sys.path, so the interpreter's own packages win.

Every adapter is one environment with `reset() -> obs vector`, `step(action) -> (obs vector, reward, done, success, final obs or None)` (it resets itself when an episode ends and
returns the observation of the new episode, the terminal observation in the last field), and the attributes obs_dim, action_low, action_high, horizon. Episodes always run to the horizon
(no early termination: the hold recipe of this project). success:
  robosuite       env._check_success() at every step
  metaworld       info["success"] (the 50 v3 tasks, random goal / object positions at every reset)
  gymrobotics     info["is_success"]
  dmc             no success signal exists: success = the return so far has reached half of the largest possible return (horizon x 1.0), our definition for qualifying a dm_control expert
"""

import os
import sys

import numpy as np

BM_PKGS = os.environ.get("KMN_BM_PKGS", "")
if BM_PKGS and BM_PKGS not in sys.path:
    sys.path.append(BM_PKGS)


class _Base:
    obs_dim = 0
    horizon = 0

    def _finish(self, obs, r, done, succ):
        fin = None
        if done:
            fin = obs
            obs = self.reset()
        return obs, float(r), bool(done), bool(succ), fin


class Robosuite(_Base):
    def __init__(self, task, robot, horizon, controller, seed):
        import robosuite as suite
        from robosuite.controllers import load_controller_config

        name, kw = task, {}
        if task.startswith("PickPlaceSingle_"):
            name, kw = "PickPlace", dict(single_object_mode=2, object_type=task.split("_")[1].lower())
        self.horizon = horizon or 250
        self.env = suite.make(name, robots=robot.split("+") if "+" in robot else robot, controller_configs=load_controller_config(default_controller=controller), has_renderer=False,
                              has_offscreen_renderer=False, use_camera_obs=False, use_object_obs=True, reward_shaping=True, control_freq=20, horizon=self.horizon, ignore_done=False,
                              hard_reset=False, **kw)
        lo, hi = self.env.action_spec
        self.action_low, self.action_high = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        self.obs_dim = self._flat(self.env.reset()).shape[0]

    @staticmethod
    def _flat(obs):
        keys = sorted(k for k in obs if k.endswith("proprio-state")) + (["object-state"] if "object-state" in obs else [])
        return np.concatenate([np.asarray(obs[k], dtype=np.float64).ravel() for k in keys]).astype(np.float32)

    def reset(self):
        return self._flat(self.env.reset())

    def step(self, a):
        o, r, done, _ = self.env.step(a)
        try:
            succ = bool(self.env._check_success())
        except Exception:
            succ = False
        return self._finish(self._flat(o), r, done, succ)


class Metaworld(_Base):
    def __init__(self, task, robot, horizon, controller, seed):
        import random

        import metaworld

        mt = metaworld.MT1(task, seed=seed)
        self.env = mt.train_classes[task]()
        self.tasks, self.rng = mt.train_tasks, random.Random(seed)
        self.horizon = min(horizon or 500, 500)
        self.action_low, self.action_high = self.env.action_space.low.astype(np.float32), self.env.action_space.high.astype(np.float32)
        self.t = 0
        self.obs_dim = self.reset().shape[0]

    def reset(self):
        self.env.set_task(self.rng.choice(self.tasks))
        obs, _ = self.env.reset()
        self.t = 0
        return np.asarray(obs, np.float32)

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        self.t += 1
        return self._finish(np.asarray(obs, np.float32), r, term or trunc or self.t >= self.horizon, float(info.get("success", 0.0)) > 0.5)


class GymRobotics(_Base):
    def __init__(self, task, robot, horizon, controller, seed):
        import gymnasium as gym
        import gymnasium_robotics

        gym.register_envs(gymnasium_robotics)
        self.env = gym.make(task)
        self.horizon = horizon or self.env.spec.max_episode_steps or 100
        self.action_low, self.action_high = self.env.action_space.low.astype(np.float32), self.env.action_space.high.astype(np.float32)
        self.seed, self.first, self.t = seed, True, 0
        self.obs_dim = self.reset().shape[0]

    @staticmethod
    def _flat(obs):
        if isinstance(obs, dict):
            return np.concatenate([np.asarray(obs[k], np.float64).ravel() for k in sorted(obs)]).astype(np.float32)
        return np.asarray(obs, np.float32).ravel()

    def reset(self):
        obs, _ = self.env.reset(seed=self.seed if self.first else None)
        self.first, self.t = False, 0
        return self._flat(obs)

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        self.t += 1
        return self._finish(self._flat(obs), r, term or trunc or self.t >= self.horizon, bool(info.get("is_success", False)))


class DMC(_Base):
    def __init__(self, task, robot, horizon, controller, seed):
        import os

        d = BM_PKGS + "_dmc_1.0.28"  # dm_control 1.0.51 (in bm_pkgs) needs a newer mujoco than 3.3.0 ('MjModel' object has no attribute 'B_colind'); 1.0.28 loads
        if os.path.isdir(d) and d not in sys.path:
            sys.path.insert(sys.path.index(BM_PKGS), d)
        from dm_control import suite

        dom, name = task.split(":")
        self.env = suite.load(dom, name, task_kwargs=dict(random=seed))
        spec = self.env.action_spec()
        self.action_low, self.action_high = np.asarray(spec.minimum, np.float32), np.asarray(spec.maximum, np.float32)
        self.horizon = horizon or 1000
        self.t, self.ret = 0, 0.0
        self.obs_dim = self.reset().shape[0]

    @staticmethod
    def _flat(ts):
        return np.concatenate([np.asarray(v, np.float64).ravel() for v in ts.observation.values()]).astype(np.float32)

    def reset(self):
        ts = self.env.reset()
        self.t, self.ret = 0, 0.0
        return self._flat(ts)

    def step(self, a):
        ts = self.env.step(a)
        r = float(ts.reward or 0.0)
        self.t += 1
        self.ret += r
        return self._finish(self._flat(ts), r, ts.last() or self.t >= self.horizon, self.ret >= 0.5 * self.horizon)


ADAPTERS = dict(robosuite=Robosuite, metaworld=Metaworld, gymrobotics=GymRobotics, dmc=DMC)


def make_cpu_env(bm, task, robot, horizon, controller, seed=0):
    if bm not in ADAPTERS:
        raise ValueError("unknown benchmark " + bm)
    return ADAPTERS[bm](task, robot, horizon, controller, seed)
