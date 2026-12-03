"""Scripted expert for KMN-Dyn-CatchFallingBall-v1.

The ball falls straight down from 0.9 m (no horizontal velocity) onto the goal marker, which marks the landing spot. A downward-pointing gripper cannot
catch it (the ball hits the hand housing), so the hand turns PALM UP (tcp orientation = identity: fingers point up, the ball falls
between the open fingers onto the palm; the ball's restitution is 0, it stays) under the landing spot, then the gripper closes on it.
Control: pd_ee_pose (absolute target pose in the robot base frame, IK every step): the 180-degree turn takes ~5 control steps, the ball needs ~7 to come
down to the hand. All action entries lie in [-1, 1] (base-frame x 0.56-0.77, |y| <= 0.15, z ~0.25, euler angles ~0).
Markov: target = palm-up pose over the goal marker (plus LEAD x the remaining xy error, to speed up the one-IK-step-per-control-step controller);
gripper closes once the ball is in the hand (see the rule below), open otherwise.
The catch height and the palm tilt (ROLL, PITCH: the ball rolls against a finger instead of out of the open side) and LEAD were chosen by sweeps."""
import torch

# the parameters may be tensors [num_envs] (so that a sweep can set them per env group)
CATCH_Z = 0.25
LEAD = 0.4
CLOSE_RULE = 0  # 0: ball within 6 cm of the tool point; 1: ball settled in the hand (dz < DZ_MAX, xy < 2.5 cm, slower than 0.5 m/s); 2: never
DZ_MAX = 0.005
SPEED_MAX = 0.5
GRIP_CLOSED = -1.0  # gripper command when closed (-1 = finger target -0.01 m; 0.2 = 0.02 m, a softer squeeze)
ROLL = 0.2  # euler x of the target (tilts the palm toward one finger)
PITCH = 0.08  # euler y of the target (trace: the palm sags ~2 deg so the ball rolls out of the open +x side)


def _t(x, n, dev):
    return x.to(dev) if torch.is_tensor(x) else torch.full((n,), float(x), device=dev)


def catch_falling_ball(u):
    bp = u.agent.robot.pose.p
    g = u.goal_region.pose.p
    p = u.ball.pose.p
    v = u.ball.linear_velocity
    tcp = u.agent.tcp.pose.p
    n = p.shape[0]
    dev = p.device
    if bp.shape[0] != n:
        bp = bp.expand(n, 3)
    tgt = torch.zeros((n, 3), device=dev)
    tgt[:, :2] = g[:, :2] + _t(LEAD, n, dev)[:, None] * (g[:, :2] - tcp[:, :2])
    tgt[:, 2] = _t(CATCH_Z, n, dev)
    rel = p - tcp
    near = torch.linalg.norm(rel, dim=1) < 0.06
    settled = (rel[:, 2] < _t(DZ_MAX, n, dev)) & (torch.linalg.norm(rel[:, :2], dim=1) < 0.025) & (torch.linalg.norm(v, dim=1) < _t(SPEED_MAX, n, dev))
    rule = _t(CLOSE_RULE, n, dev)
    close = torch.where(rule == 0, near, torch.where(rule == 1, settled, torch.zeros_like(near)))
    grip = torch.where(close, _t(GRIP_CLOSED, n, dev), torch.ones(n, device=dev))
    rot = torch.zeros((n, 3), device=dev)
    rot[:, 0] = _t(ROLL, n, dev)
    rot[:, 1] = _t(PITCH, n, dev)
    return torch.cat([tgt - bp, rot, grip[:, None]], 1)


EXPERTS = {"KMN-Dyn-CatchFallingBall-v1": catch_falling_ball}
CONTROL = {"KMN-Dyn-CatchFallingBall-v1": "pd_ee_pose"}
