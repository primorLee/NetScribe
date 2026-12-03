"""Physics check of the jointed-object tasks in kmn/dynamic_envs*.py. For every task, on the GPU with N environments:
  1) zero actions for a whole episode: success rate (should be about 0) and how the object behaves (pendulum amplitude at the start / end: a free swing keeps
     it; dial / slider: how far the joint moved on its own: should be about 0);
  2) "oracle state": right after the reset the joint is put at the goal (pendulum: at rest hanging down / at the target amplitude; dial / slider: at the target)
     and zero actions follow for 15 steps: success rate (should be about 1; a lower number means the success test or the scene is wrong);
  3) random actions for a whole episode: no NaN in observations or rewards.
  CUDA_VISIBLE_DEVICES=0 python scripts/check_art_envs.py [N=256] [ids, comma separated]
"""
import sys
import time

import gymnasium as gym
import mani_skill.envs  # noqa: F401
import torch

import kmn.dynamic_envs  # noqa: F401
import kmn.dynamic_envs2  # noqa: F401
import kmn.dynamic_envs3  # noqa: F401  (wheel, lid, cart)
import kmn.dynamic_envs4  # noqa: F401  (lever, closing lid, drawer)
import kmn.dynamic_envs5  # noqa: F401  (door, crank)
import kmn.dynamic_envs6  # noqa: F401  (sliding door, valve, ring on post)
import kmn.dynamic_envs7  # noqa: F401  (closing sliding door, two flaps, tile in slot)
import kmn.dynamic_envs8  # noqa: F401  (closing drawer, closing flaps, ring off post, tile out of slot)
import kmn.dynamic_envs9  # noqa: F401  (moving drawer, moving sliding door, swapping flaps, one flap)
import kmn.dynamic_envs10  # noqa: F401  (closing one flap, moving door, placing ring, tile to mark)
import kmn.dynamic_envs11  # noqa: F401  (open-then-close drawer, door, sliding door, flaps)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 256
IDS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["KMN-Dyn-StopPendulum-v1", "KMN-Dyn-SwingPendulum-v1", "KMN-Dyn-TurnDial-v1", "KMN-Dyn-SetSlider-v1"]


def joint_state(u):
    for k in ("pend", "dial", "slider", "wheel_art", "lidbox", "cart_rail", "lever_art", "drawer_art", "door_art", "crank_art", "sdoor_art", "valve_art", "flapbox"):
        if hasattr(u, k):
            a = getattr(u, k)
            return a.qpos[:, 0].clone(), a.qvel[:, 0].clone()
    for k in ("ring", "tile"):  # RingOnPost / InsertTileInSlot: no joint; the object's height and speed stand in for it
        if hasattr(u, k):
            o = getattr(u, k)
            return o.pose.p[:, 2].clone(), torch.linalg.norm(o.linear_velocity, dim=1)


def put_at_goal(u, eid):
    z = torch.zeros((u.num_envs, 1), device=u.device)
    if "StopPendulum" in eid:
        u.pend.set_qpos(z), u.pend.set_qvel(z)
    elif "SwingPendulum" in eid:
        u.pend.set_qpos(u.target_amp[:, None]), u.pend.set_qvel(z)
    elif "TurnDial" in eid:
        u.dial.set_qpos(u.target[:, None]), u.dial.set_qvel(z)
    elif "SetSlider" in eid:
        u.slider.set_qpos(u.target[:, None]), u.slider.set_qvel(z)
    elif "StopWheel" in eid:
        u.wheel_art.set_qvel(z)
    elif "SpinWheel" in eid:
        u.wheel_art.set_qvel(u.target_speed[:, None])
    elif "OpenLid" in eid:
        u.lidbox.set_qpos(z + u.stop_angle), u.lidbox.set_qvel(z)
    elif "StopCart" in eid:
        u.cart_rail.set_qpos(u.target[:, None]), u.cart_rail.set_qvel(z)
    elif "FlipLever" in eid:
        u.lever_art.set_qpos(u.target[:, None]), u.lever_art.set_qvel(z)
    elif "CloseLid" in eid:
        u.lidbox.set_qpos(z), u.lidbox.set_qvel(z)
    elif "Peek" in eid:  # opened once (latched), now closed
        u._latch()[:] = True
        a = next(getattr(u, k) for k in ("drawer_art", "door_art", "sdoor_art", "flapbox") if hasattr(u, k))
        zq = torch.zeros((u.num_envs, a.qpos.shape[1]), device=u.device)
        a.set_qpos(zq), a.set_qvel(zq)
    elif "CloseDrawer" in eid:
        u.drawer_art.set_qpos(z), u.drawer_art.set_qvel(z)
    elif "MoveDrawer" in eid:
        u.drawer_art.set_qpos(u.target[:, None]), u.drawer_art.set_qvel(z)
    elif "SwapFlaps" in eid or "OpenOneFlap" in eid or "CloseOneFlap" in eid:
        u.flapbox.set_qpos(u.goal * u.stop_angle), u.flapbox.set_qvel(torch.zeros((u.num_envs, 2), device=u.device))
    elif "CloseTwoFlaps" in eid:
        z2 = torch.zeros((u.num_envs, 2), device=u.device)
        u.flapbox.set_qpos(z2), u.flapbox.set_qvel(z2)
    elif "RingOffPost" in eid or "TileOutOfSlot" in eid or "PlaceRing" in eid or "TileToMark" in eid:
        from mani_skill.utils.structs.pose import Pose
        o = u.ring if hasattr(u, "ring") else u.tile
        p = u.mark_pos.clone()
        p[:, 2] = (u.ring_th + 1e-4) if hasattr(u, "ring") else (u.tile_half_h + 1e-4)
        o.set_pose(Pose.create_from_pq(p=p, q=[1, 0, 0, 0]))
        o.set_linear_velocity(torch.zeros((u.num_envs, 3), device=u.device))
        o.set_angular_velocity(torch.zeros((u.num_envs, 3), device=u.device))
    elif "OpenDrawer" in eid:
        u.drawer_art.set_qpos(u.target[:, None]), u.drawer_art.set_qvel(z)
    elif "OpenDoor" in eid or "MoveDoor" in eid:
        u.door_art.set_qpos(u.target[:, None]), u.door_art.set_qvel(z)
    elif "CloseDoor" in eid:
        u.door_art.set_qpos(z), u.door_art.set_qvel(z)
    elif "TurnCrank" in eid:
        u.crank_art.set_qpos(u.target[:, None]), u.crank_art.set_qvel(z)
    elif "CloseSlidingDoor" in eid:
        u.sdoor_art.set_qpos(z), u.sdoor_art.set_qvel(z)
    elif "SlidingDoor" in eid:
        u.sdoor_art.set_qpos(u.target[:, None]), u.sdoor_art.set_qvel(z)
    elif "OpenTwoFlaps" in eid:
        z2 = torch.zeros((u.num_envs, 2), device=u.device)
        u.flapbox.set_qpos(z2 + u.stop_angle), u.flapbox.set_qvel(z2)
    elif "InsertTileInSlot" in eid:
        from mani_skill.utils.structs.pose import Pose
        from kmn.dynamic_envs2 import _yaw_q
        p = u.slot_pos.clone()
        p[:, 2] = u.tile_half_h + 1e-4
        u.tile.set_pose(Pose.create_from_pq(p=p, q=_yaw_q(u.slot_yaw)))
        u.tile.set_linear_velocity(torch.zeros((u.num_envs, 3), device=u.device))
        u.tile.set_angular_velocity(torch.zeros((u.num_envs, 3), device=u.device))
    elif "RotateValve" in eid:
        u.valve_art.set_qpos(u.target[:, None]), u.valve_art.set_qvel(z)
    elif "RingOnPost" in eid:
        from mani_skill.utils.structs.pose import Pose
        p = u.post_pos.clone()
        p[:, 2] = u.plate_th + u.ring_th + 1e-4
        u.ring.set_pose(Pose.create_from_pq(p=p, q=[1, 0, 0, 0]))
        u.ring.set_linear_velocity(torch.zeros((u.num_envs, 3), device=u.device))
        u.ring.set_angular_velocity(torch.zeros((u.num_envs, 3), device=u.device))
    u.scene._gpu_apply_all()


for eid in IDS:
    t0 = time.time()
    env = gym.make(eid, num_envs=N, obs_mode="state", sim_backend="physx_cuda", render_backend="none", reward_mode="dense")
    u = env.unwrapped
    T = gym.spec(eid).max_episode_steps
    zero = torch.zeros((N,) + env.action_space.shape[1:], device=u.device)
    # 1) zero actions
    obs, info = env.reset(seed=0)
    print(f"{eid}: obs dim {obs.shape[-1]}, built in {time.time() - t0:.1f} s; tool point after reset {[round(x, 3) for x in u.agent.tcp.pose.p[0].tolist()]}", flush=True)
    q0, qd0 = joint_state(u)
    a0 = info["amplitude"].mean().item() if "amplitude" in info else None
    s0 = info["speed"].abs().mean().item() if "speed" in info else None
    succ = torch.zeros(N, dtype=torch.bool, device=u.device)
    rsum, t1 = 0.0, time.time()
    for t in range(T):
        obs, r, term, trunc, info = env.step(zero)
        succ |= info["success"].bool()
        rsum += r.mean().item()
    sps = N * T / (time.time() - t1)
    q1, _ = joint_state(u)
    line = f"  zero actions: success_once {succ.float().mean():.3f}, mean reward/step {rsum / T:.3f}, joint moved |dq| mean {(q1 - q0).abs().mean():.4f} max {(q1 - q0).abs().max():.4f}"
    if a0 is not None:
        line += f", amplitude start {a0:.3f} end {info['amplitude'].mean().item():.3f}"
    if s0 is not None:
        line += f", |speed| start {s0:.3f} end {info['speed'].abs().mean().item():.3f}"
    if "lid_angle" in info:
        line += f", lid angle end mean {info['lid_angle'].mean().item():.3f}"
    print(line + f", {sps:.0f} env-steps/s", flush=True)
    # 2) oracle state
    obs, info = env.reset(seed=1)
    put_at_goal(u, eid)
    succ = torch.zeros(N, dtype=torch.bool, device=u.device)
    for t in range(15):
        obs, r, term, trunc, info = env.step(zero)
        succ |= info["success"].bool()
    extra = ""
    for k in ("amplitude", "angle_err", "pos_err", "tcp_bob_dist", "speed", "rim_dist", "lid_angle"):
        if k in info:
            extra += f", {k} mean |.| {info[k].abs().mean().item():.4f}"
    print(f"  oracle state: success after 15 steps {info['success'].float().mean():.3f} (once {succ.float().mean():.3f}){extra}", flush=True)
    # 3) random actions
    obs, info = env.reset(seed=2)
    bad = 0
    for t in range(T):
        obs, r, term, trunc, info = env.step(2 * torch.rand_like(zero) - 1)
        bad += int((~torch.isfinite(obs)).any().item()) + int((~torch.isfinite(r)).any().item())
    print(f"  random actions: steps with NaN/inf {bad}, success_at_end {info['success'].float().mean():.3f}", flush=True)
    env.close()
