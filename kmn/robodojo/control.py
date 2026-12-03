"""RoboDojo's joint control for all envs at once: one 25 Hz joint action -> 10 physics substeps of joint targets.

Same arithmetic as RoboDojo f57e163, which does it one env and one substep at a time:
- src/eval_client/eval_env.py process_control_info: from the joint positions measured when the action
  starts, the arm targets of substeps 0..7 interpolate linearly with alpha = (k + 1) / 9 and substeps 8, 9
  hold the target. The opening (0..1) of a parallel gripper becomes a joint value v * (s1 - s0) + s0
  (gripper_move sign 1, else (1 - v) * (s1 - s0) + s0), interpolated the same way from the measured first
  gripper joint and clipped to [s0, s1];
- env/robot_manager/control_manager.py process_gripper_val: at every substep the gripper target moves at
  most 20 % of the range away from the joint's measured value; the second gripper joint gets g * m1 + m2.

Dtypes follow RoboDojo's numpy 1.26 arithmetic, so the float32 targets come out bit-identical: arm
(1 - alpha) * current is float32 (measured joints are float32), alpha * target is float64 (actions are lists of
floats), their sum float64; the gripper arithmetic is float64 throughout. Pure torch, no simulator needed.
"""

import torch

SUBSTEPS = 10  # 1 / (dt 0.004 s * 25 Hz)
INTERP = 8  # floor(0.8 * SUBSTEPS) interpolated substeps, then the target is held
RATE = 0.2  # fraction of the gripper range a substep may move away from the measured joint


def alphas(substeps=SUBSTEPS, interp=INTERP):
    """Interpolation weight of each substep: (k + 1) / (interp + 1) for the first `interp`, then 1."""
    return [(k + 1) / (interp + 1) if k < interp else 1.0 for k in range(substeps)]


def arm_schedule(current, target, substeps=SUBSTEPS, interp=INTERP):
    """current: measured arm joints (n, j) float32; target: action (n, j) float64 -> targets (substeps, n, j) float32."""
    current = current.to(torch.float32)
    target = target.to(torch.float64)
    out = []
    for k, a in enumerate(alphas(substeps, interp)):
        if k < interp:
            out.append(((current * (1 - a)).to(torch.float64) + a * target).to(torch.float32))
        else:
            out.append(target.to(torch.float32))
    return torch.stack(out)


def gripper_joint(opening, scale, sign):
    """XPolicyLab gripper opening (any shape, clipped to 0..1) -> gripper joint value, float64."""
    v = opening.to(torch.float64).clamp(0.0, 1.0)
    s0, s1 = float(scale[0]), float(scale[1])
    return v * (s1 - s0) + s0 if sign == 1 else (1 - v) * (s1 - s0) + s0


def gripper_schedule(current, target, scale, substeps=SUBSTEPS, interp=INTERP):
    """current: measured first gripper joint (n,) ; target: gripper joint value (n,) float64 ->
    clipped targets (substeps, n) float64, before the per-substep rate limit."""
    s0, s1 = float(scale[0]), float(scale[1])
    current = current.to(torch.float32).to(torch.float64)
    target = target.to(torch.float64)
    out = []
    for k, a in enumerate(alphas(substeps, interp)):
        g = (1 - a) * current + a * target if k < interp else target
        out.append(g.clamp(s0, s1))
    return torch.stack(out)


def rate_limit(target, measured, scale, rate=RATE):
    """Per-substep gripper rate limit from the measured joint value (both (n,)) -> float64 (n,)."""
    span = float(scale[1]) - float(scale[0])
    measured = measured.to(torch.float32).to(torch.float64)
    target = target.to(torch.float64)
    step = torch.where(target > measured, measured + span * rate, measured - span * rate)
    return torch.where((target - measured).abs() / span < rate, target, step)


def mimic(g, mimic_cfg):
    """Both gripper joint targets [g, g * m1 + m2] as float32 (n, 2); mimic_cfg is RoboDojo's gripper_move["mimic"]."""
    m1, m2 = float(mimic_cfg[1]), float(mimic_cfg[2])
    return torch.stack([g, g * m1 + m2], -1).to(torch.float32)
