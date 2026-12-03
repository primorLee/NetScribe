"""One GPU-simulated ManiSkill env per process (ManiSkill allows a single GPU sim per process),
plus rollouts with a chunked policy that keep a per-env chunk buffer."""

import os

import gymnasium as gym
import numpy as np
import torch

from kmn import headless


def make_env(env_id, num_envs, max_steps, reward_mode="normalized_dense"):
    """State-observation GPU env with the task's control mode (kmn.teachers.spec); a multi-robot task's dict
    action space is flattened to one vector (robots in ManiSkill's order, e.g. 2 x 7 for two Pandas)."""
    headless.install()
    import mani_skill.envs  # noqa: F401  (registers the environments)
    from kmn.teachers import spec

    if env_id.startswith("KMN-"):
        import kmn.bridge_envs  # noqa: F401  (registers our WidowX digital-twin versions)
    s = spec(env_id)
    env = gym.make(env_id, num_envs=num_envs, obs_mode="state", control_mode=s["control_mode"],
                   sim_backend="physx_cuda", render_backend="none", max_episode_steps=max_steps,
                   reward_mode=reward_mode, **s.get("env_kwargs", {}))
    mid = os.environ.get("KMN_YCB_MODEL")  # PickSingleYCB with ONE fixed object (one PPO expert per YCB object); unset = ManiSkill's own object per env
    if mid and env_id == "PickSingleYCB-v1":
        env.unwrapped.all_model_ids = np.array([mid])
    if isinstance(env.action_space, gym.spaces.Dict):
        from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper
        env = FlattenActionSpaceWrapper(env)
    return env


class ChunkRunner:
    """Executes action chunks: env i re-plans when its own step counter hits a multiple of
    exec_horizon, so envs that reset at different times stay correct."""

    def __init__(self, num_envs, chunk, act_dim, exec_horizon, device):
        self.h = exec_horizon
        self.buf = torch.zeros(num_envs, chunk, act_dim, device=device)
        self.k = torch.zeros(num_envs, dtype=torch.long, device=device)

    def reset(self, mask=None):
        if mask is None:
            self.k.zero_()
        else:
            self.k[mask] = 0

    def action(self, policy, obs):
        replan = self.k % self.h == 0
        if replan.any():
            self.buf[replan] = policy(obs[replan]).clamp(-1.0, 1.0)
        a = self.buf[torch.arange(len(self.k), device=self.k.device), self.k % self.h]
        self.k += 1
        return a


@torch.no_grad()
def rollout(env, seed, max_steps, act_fn, label_fn=None, stop_at_success=True):
    """Run one batch of episodes from reset(seed, reconfigure).

    act_fn(obs) -> action executed; label_fn() -> teacher action for the current state
    (queried before stepping). Returns per-env episodes cut at the first success
    (if stop_at_success), and success statistics.
    """
    obs, _ = env.reset(seed=seed, options=dict(reconfigure=True))
    n = obs.shape[0]
    dev = obs.device
    obs_hist, act_hist, lab_hist = [], [], []
    once = torch.zeros(n, dtype=torch.bool, device=dev)
    first = torch.full((n,), max_steps, dtype=torch.long, device=dev)
    for t in range(max_steps):
        lab = label_fn() if label_fn is not None else None
        a = act_fn(obs)
        obs_hist.append(obs.float())
        act_hist.append(a.float())
        if lab is not None:
            lab_hist.append(lab.float())
        obs, _, _, _, info = env.step(a)
        s = info["success"].bool()
        first[s & ~once] = t + 1
        once |= s
    end = info["success"].bool()
    obs_hist = torch.stack(obs_hist, 1)
    act_hist = torch.stack(act_hist, 1)
    lab_hist = torch.stack(lab_hist, 1) if lab_hist else None
    episodes = []
    lengths = first if stop_at_success else torch.full_like(first, max_steps)
    for i in range(n):
        T = int(lengths[i])
        ep = dict(obs=obs_hist[i, :T].cpu().numpy(), actions=act_hist[i, :T].cpu().numpy(), success=bool(once[i]),
                  success_at_end=bool(end[i]))
        if lab_hist is not None:
            ep["labels"] = lab_hist[i, :T].cpu().numpy()
        episodes.append(ep)
    stats = dict(success_once=once.float().mean().item(), success_at_end=end.float().mean().item(),
                 steps_to_success=first[once].float().mean().item() if once.any() else None)
    return episodes, stats
