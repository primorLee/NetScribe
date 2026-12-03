"""Residual state PPO on a frozen DAgger student, for ManiSkill / KMN-Dyn task types. Recipe: scripted prior -> DAgger -> residual PPO.
Full PPO from the student (train_state_ppo.py --init-from) can lose what the student had learned on some task types; the residual keeps
the student as a frozen base.

Residual policy learning (Silver et al. 2018, "Residual Policy Learning"; Johannink et al. 2019, "Residual Reinforcement Learning for Robot Control"),
with the settings of our RoboDojo residual (train_robodojo_expert.py: residual_scale 0.25, small init, std 0.05, entropy 0):
  mean(obs) = clamp(base(obs), -1, 1) + residual_scale * residual(obs)
The base is the student of --init-from (frozen, not trained); the residual is a new MLP of the student's size whose last layer starts at zero, so the
policy at iteration 0 is the student exactly (train_state_ppo.py evaluates it before any update and keeps it as ckpt_best.pt); the critic is new
(use --critic-warmup). Everything else is train_state_ppo.py's loop unchanged: this script only replaces its Agent class.

  python scripts/train_state_rppo.py --residual-scale 0.25 <train_state_ppo.py arguments, with --init-from <DAgger ckpt_dagger.pt> --init-logstd -3>
Checkpoints hold the base inside ("actor_mean.base.*"), so they load only into this class; the eval line has kind "residual_ppo_on_dagger" and "base".
"""
import json
import math
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_state_ppo as T  # noqa: E402

SCALE = 0.25
if "--residual-scale" in sys.argv:
    i = sys.argv.index("--residual-scale")
    SCALE = float(sys.argv[i + 1])
    del sys.argv[i:i + 2]


class ResidualMean(nn.Module):
    def __init__(self, base, res, scale):
        super().__init__()
        self.base, self.res, self.scale = base, res, scale
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x):
        with torch.no_grad():
            b = self.base(x).clamp(-1.0, 1.0)
        return b + self.scale * self.res(x)


class ResidualAgent(nn.Module):
    """train_state_ppo.Agent's interface (critic, actor_mean, actor_logstd, value, dist) with a frozen base inside actor_mean."""

    def __init__(self, obs_dim, act_dim, hidden=256, init_logstd=-0.5, layers=3):
        super().__init__()
        self.critic = T.mlp(obs_dim, 1, hidden, 1.0, layers)
        base = T.mlp(obs_dim, act_dim, hidden, 0.01 * math.sqrt(2), layers)
        res = T.mlp(obs_dim, act_dim, hidden, 0.01 * math.sqrt(2), layers)
        nn.init.zeros_(res[-1].weight)
        nn.init.zeros_(res[-1].bias)
        self.actor_mean = ResidualMean(base, res, SCALE)
        self.actor_logstd = nn.Parameter(torch.ones(1, act_dim) * init_logstd)

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def dist(self, x):
        mean = self.actor_mean(x)
        return torch.distributions.Normal(mean, self.actor_logstd.exp().expand_as(mean))

    def load_state_dict(self, sd, strict=True, **kw):
        if any(k.startswith("actor_mean.base.") for k in sd):  # our own checkpoint (--resume)
            return super().load_state_dict(sd, strict=strict, **kw)
        # a plain train_state_ppo / dagger_prior Agent (the --init-from student): its actor becomes the frozen base; critic and residual stay new
        base = {k[len("actor_mean."):]: v for k, v in sd.items() if k.startswith("actor_mean.")}
        self.actor_mean.base.load_state_dict(base)
        return None


T.Agent = ResidualAgent

if __name__ == "__main__":
    base_ckpt = sys.argv[sys.argv.index("--init-from") + 1] if "--init-from" in sys.argv else None
    eval_out = sys.argv[sys.argv.index("--eval-out") + 1] if "--eval-out" in sys.argv else None
    n_before = sum(1 for _ in open(eval_out)) if eval_out and os.path.exists(eval_out) else 0
    T.main()
    if eval_out and os.path.exists(eval_out):  # the line train_state_ppo.py wrote says kind pure_ppo: name what this is
        lines = open(eval_out).read().splitlines()
        if len(lines) > n_before:
            r = json.loads(lines[-1])
            r.update(kind="residual_ppo_on_dagger", base=base_ckpt, residual_scale=SCALE)
            lines[-1] = json.dumps(r)
            with open(eval_out, "w") as f:
                f.write("\n".join(lines) + "\n")
