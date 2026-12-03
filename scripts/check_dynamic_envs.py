"""Physics check of the dynamic tasks in kmn/dynamic_envs.py : builds each task on the GPU with N environments, runs zero actions (the arm holds still),
and reports the success rate (should be about 0), how far the object moved, and its speed at the start and end. For SlidePuck the puck is given a push of
PUSH m/s toward the goal to show how far it slides on the plate.
  CUDA_VISIBLE_DEVICES=0 python scripts/check_dynamic_envs.py [N=256]
"""
import sys

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import torch

import kmn.dynamic_envs  # noqa: F401

N = int(sys.argv[1]) if len(sys.argv) > 1 else 256
PUSH = float(sys.argv[2]) if len(sys.argv) > 2 else 0.6
for eid in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["KMN-Dyn-StopBall-v1", "KMN-Dyn-HitMovingBall-v1", "KMN-Dyn-SlidePuck-v1", "KMN-Dyn-TossBall-v1", "KMN-Dyn-TrackTarget-v1", "KMN-Dyn-BounceBall-v1"]):
    env = gym.make(eid, num_envs=N, obs_mode="state", sim_backend="physx_cuda", render_backend="none", reward_mode="dense")
    obs, _ = env.reset(seed=0)
    u = env.unwrapped
    g0 = u.goal_region.pose.p.clone() if hasattr(u, "goal_region") else None
    if not hasattr(u, "ball"):  # TrackTarget: the moving target plays the part of the object; PushMovingGoal: the cube
        u.ball = u.target if hasattr(u, "target") else u.obj
    print(f"  {eid}: tool point after reset {u.agent.tcp.pose.p[0].tolist()}", flush=True)
    p0 = u.ball.pose.p.clone()
    if "SlidePuck" in eid:
        d = u.goal_region.pose.p - p0
        d[:, 2] = 0
        u.ball.set_linear_velocity(PUSH * d / torch.linalg.norm(d, dim=1, keepdim=True))
        u.scene._gpu_apply_all()  # a state set outside reset reaches the GPU simulation only after this
    v0 = torch.linalg.norm(u.ball.linear_velocity, dim=1).mean().item()
    zero = torch.zeros((N,) + env.action_space.shape[1:], device=u.device)
    succ_any = torch.zeros(N, dtype=torch.bool, device=u.device)
    rew = 0.0
    T = gym.spec(eid).max_episode_steps
    for t in range(T):
        obs, r, term, trunc, info = env.step(zero)
        succ_any |= info["success"].bool()
        rew += r.mean().item()
    p1 = u.ball.pose.p
    moved = torch.linalg.norm((p1 - p0)[:, :2], dim=1)
    if g0 is not None:
        print(f"  goal / bin marker moved {torch.linalg.norm((u.goal_region.pose.p - g0)[:, :2], dim=1).mean().item():.3f} m (mean over envs)", flush=True)
    print(f"{eid}: obs {tuple(obs.shape)}, act {tuple(env.action_space.shape)}, zero-action success once {succ_any.float().mean().item():.3f} at end "
          f"{info['success'].float().mean().item():.3f}, object moved {moved.mean().item():.2f} m (min {moved.min().item():.2f}), speed start {v0:.2f} end "
          f"{torch.linalg.norm(u.ball.linear_velocity, dim=1).mean().item():.2f} m/s, z end {p1[:, 2].mean().item():.3f}, mean reward/step {rew / T:.3f}", flush=True)
    if "SlidePuck" in eid:
        dist = torch.linalg.norm((u.goal_region.pose.p - p1)[:, :2], dim=1)
        print(f"  puck pushed at {PUSH} m/s toward the goal: final distance to goal {dist.mean().item():.2f} m, start distance "
              f"{torch.linalg.norm((u.goal_region.pose.p - p0)[:, :2], dim=1).mean().item():.2f} m", flush=True)
    env.close()
print("CHECK_DONE")
