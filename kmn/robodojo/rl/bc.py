"""Behaviour cloning of a scripted teacher (kmn/robodojo/rl/teacher_plug.py) for the GPU-parallel RoboDojo envs, and the
frozen chunked base the residual PPO runs on: the ManiSkill recipe (kmn/policy.py ChunkMLP, chunks of 8 actions re-planned
every 4 steps; residual PPO on top, scripts/run_residual_ppo.py). Pure torch.

Actions here are the env's joint-delta actions (n, 14) in [-1, 1]: arm joints move by action_scale * a from the current
joints, grippers open to (a + 1) / 2 (plug_in_charger with absolute_actions off). The teacher records RoboDojo joint actions
(absolute targets); delta_actions converts them with the joints of the observation taken when they were chosen (its first
14 numbers are the joints as hold actions: left arm 6, left gripper opening, right arm 6, right gripper opening).
"""

import torch

from kmn.policy import ChunkMLP

ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP = [6, 13]


def delta_actions(obs, abs_actions, action_scale):
    """Normalized joint-delta actions (..., 14) from absolute teacher actions and the observations they were chosen at."""
    out = torch.empty_like(abs_actions)
    out[..., ARM] = ((abs_actions[..., ARM] - obs[..., ARM]) / action_scale).clamp(-1, 1)
    out[..., GRIP] = (2 * abs_actions[..., GRIP] - 1).clamp(-1, 1)
    return out


def chunk_targets(actions, chunk):
    """(N, T, 14) actions -> (N, T, chunk, 14): the next `chunk` actions of every step; past the episode's end the arms
    hold still (0) and the grippers keep their last command (kmn/data.py build_chunk_targets for two grippers)."""
    n, t, a = actions.shape
    pad = torch.zeros(n, chunk - 1, a, dtype=actions.dtype, device=actions.device)
    pad[..., GRIP] = actions[:, -1:, GRIP]
    padded = torch.cat([actions, pad], 1)
    idx = torch.arange(t, device=actions.device)[:, None] + torch.arange(chunk, device=actions.device)[None, :]
    return padded[:, idx]


def save_policy(path, model, config, extra=None):
    torch.save(dict(model=model.state_dict(), config=config, **(extra or {})), path)


def load_policy(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    c = ck["config"]
    net = ChunkMLP(c["obs_dim"], c["act_dim"], c["chunk"], c["hidden"], c["depth"]).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return net, c


class ChunkBase:
    """A frozen ChunkMLP run per env: env i re-plans its chunk when its own step counter is a multiple of `horizon`
    (reset(env_ids) restarts the counters of those envs). action(obs) gives this step's base action and can be called
    more than once per step; advance() moves every env one step on."""

    def __init__(self, path, num_envs, device, horizon=4, binary=False):
        self.net, self.config = load_policy(path, device)
        self.horizon = horizon
        # True: the grippers' base actions as +-1 (sign), as robodojo_dagger.py --binary_gripper evaluates its students (the
        # policy.pt it keeps is the best round by that evaluation); False: as the network gives them (the earlier PPO runs)
        self.binary = binary
        self.buf = torch.zeros(num_envs, self.config["chunk"], self.config["act_dim"], device=device)
        self.k = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.planned = torch.full((num_envs,), -1, dtype=torch.long, device=device)  # step k of each env's current plan

    def reset(self, env_ids=None):
        if env_ids is None:
            self.k.zero_()
            self.planned.fill_(-1)
        else:
            self.k[env_ids] = 0
            self.planned[env_ids] = -1

    @torch.no_grad()
    def action(self, obs):
        replan = (self.k % self.horizon == 0) & (self.planned != self.k)  # once per chunk start, however often called
        if replan.any():
            a = self.net(obs[replan]).clamp(-1.0, 1.0)
            if self.binary:
                a[..., GRIP] = torch.where(a[..., GRIP] >= 0, 1.0, -1.0)
            self.buf[replan] = a
            self.planned[replan] = self.k[replan]
        return self.buf[torch.arange(len(self.k), device=self.k.device), self.k % self.horizon]

    def advance(self):
        self.k += 1
