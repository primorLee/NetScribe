"""PullCubeTool-v1: grasp the L-shaped tool and pull the out-of-reach cube toward the robot.

Tool frame: handle along +x from the origin (0.2 m), hook at the far end extending +y
(x in [0.15, 0.2], y in [0, 0.1]). Grasp the handle 2 cm from the origin, lift, carry the
tool high until the cube sits in the hook's pocket (cube at (0.09, 0.067) in the tool frame,
as in the official solution), lower straight down, then pull toward the robot (-x).

The tool pivots about the fingers under its own weight (friction cannot hold it level, and
correcting the wrist for it made things worse), so it is carried high enough (28 cm) that
the drooping hook clears the cube; lowering lets the hook touch down first and the handle
settle flat.
"""

import torch

from kmn.teachers.common import full, gripper_width, horizontal, mat, pose_action, rot_angle, topdown_grasp_R

POCKET = (0.09, 0.067)  # cube position in the tool frame when hooking
TOOL_Z = 0.025  # tool centre height when it rests on the table


class PullCubeToolTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.015, pull_step=0.03, safe_z=0.28):
        self.u = env.unwrapped
        self.fast, self.slow, self.pull, self.safe_z = fast_step, slow_step, pull_step, safe_z

    def _act(self, *a, **k):
        return pose_action(*a, shortest_arc=True, **k)

    @torch.no_grad()
    def act(self):
        u = self.u
        tcp = u.agent.tcp.pose
        tcp_p, tcp_R = tcp.p, mat(tcp.q)
        tool, cube = u.l_shape_tool.pose, u.cube.pose
        Rt = mat(tool.q)
        dev = tcp_p.device
        up = torch.tensor([0.0, 0.0, 1.0], device=dev)
        width = gripper_width(u)
        one = full(width, 1.0)

        # ---- grasp the handle from the top, closing across its 5 cm width ----
        grasp_p = tool.p + 0.02 * Rt[:, :, 0]
        grasp_R = topdown_grasp_R([Rt[:, :, 1]], tcp_R)
        g_err = grasp_p - tcp_p
        g_rot = rot_angle(grasp_R @ tcp_R.transpose(-1, -2))
        at_grasp = (g_err.norm(dim=-1) < 0.01) & (g_rot < 0.08)
        over = (g_err[:, :2].norm(dim=-1) < 0.008) & (g_rot < 0.1)
        missed = (width < 0.004) & at_grasp
        reach_p = torch.where(over[:, None], grasp_p, grasp_p + 0.06 * up)
        reach_step = torch.where(over, full(width, self.slow), full(width, self.fast))[:, None]
        a_reach = self._act(reach_p, grasp_R, tcp_p, tcp_R, reach_step)
        grip_reach = torch.where(at_grasp & ~missed, -one, one)

        # ---- held: target position of the tool origin ----
        xh = horizontal(Rt[:, :, 0])
        zh = up.expand_as(xh)
        R_level = torch.stack([xh, torch.cross(zh, xh, dim=-1), zh], dim=-1)  # only for the tilt readout
        c_rel = (R_level.transpose(-1, -2) @ (cube.p - tool.p)[:, :, None])[:, :, 0]
        in_pocket = (c_rel[:, 0] > 0.0) & (c_rel[:, 0] < 0.15) & (c_rel[:, 1] > 0.03) & (c_rel[:, 1] < 0.11)
        lowered = tool.p[:, 2] < TOOL_Z + 0.015
        pulling = in_pocket & lowered
        pull_t = tool.p - torch.tensor([self.pull, 0.0, 0.0], device=dev)
        pull_t[:, 2] = TOOL_Z

        D = cube.p.clone()
        D[:, 0] -= POCKET[0]
        D[:, 1] -= POCKET[1]
        D[:, 2] = TOOL_Z
        # hysteresis: tight xy tolerance up high, looser once descending; lift only when clearly low
        dxy = (tool.p - D)[:, :2].norm(dim=-1)
        high_up = tool.p[:, 2] > self.safe_z - 0.05
        far = torch.where(high_up, dxy > 0.012, dxy > 0.03)
        low = tool.p[:, 2] < self.safe_z - 0.08
        lift_t = tool.p.clone()
        lift_t[:, 2] = self.safe_z
        above_t = D.clone()
        above_t[:, 2] = self.safe_z
        place_t = torch.where(far[:, None], torch.where(low[:, None], lift_t, above_t), D)
        tool_t = torch.where(pulling[:, None], pull_t, place_t)
        slow = pulling | ~far
        step = torch.where(slow, full(width, self.slow), full(width, self.fast))[:, None]
        a_move = self._act(tcp_p + (tool_t - tool.p), grasp_R, tcp_p, tcp_R, step)

        held = u.agent.is_grasping(u.l_shape_tool, max_angle=85) | (
            (width > 0.04) & (width < 0.056) & ((tcp_p - grasp_p).norm(dim=-1) < 0.02))
        self.dbg = dict(tool_x=tool.p[:, 0], tool_y=tool.p[:, 1], tool_z=tool.p[:, 2], tilt=rot_angle(R_level.transpose(-1, -2) @ Rt),
                        cube_x=cube.p[:, 0], cube_y=cube.p[:, 1], crel_x=c_rel[:, 0], crel_y=c_rel[:, 1], width=width,
                        held=held, in_pocket=in_pocket, lowered=lowered, far=far)
        arm = torch.where(held[:, None], a_move, a_reach)
        grip = torch.where(held, -one, grip_reach)
        return torch.cat([arm, grip[:, None]], dim=-1)


def pull_cube_tool_reward(u, info):
    """ManiSkill's normalized_dense reward for this task adds a success bonus of 5 and divides by
    5, but the shaping terms alone reach 8.5, so a policy that never succeeds earns up to 1.7
    per step, more than the absorbing success value of 1 per step: residual PPO learned to hold
    the cube just outside the success radius. Shaping scaled into [-0.12, 0.5],
    1 on success."""
    shaped = u.compute_dense_reward(None, None, {}) / 8.5  # no "success" key: no bonus
    return torch.where(info["success"].bool(), torch.ones_like(shaped), 0.5 * shaped.clamp(-0.25, 1.0))
