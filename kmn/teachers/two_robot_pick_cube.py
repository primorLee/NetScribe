"""TwoRobotPickCube-v1: the 4 cm cube starts on the left robot's half of the table (y in [-0.2, -0.1]),
the goal point (up to 30 cm above the table) is on the right robot's half (y in [0.1, 0.2]), and
neither arm reaches both. Success needs the cube centre within 2.5 cm of the goal and the right arm
static (every arm joint slower than 0.2 rad/s); the left arm may still move.

The bases stand at y = -0.75 (left, agents[0], action dims 0-6) and y = +0.75 (right, agents[1],
dims 7-13), each turned to face the other, so every arm command is computed in that robot's own
base frame (arm_action). The cube is handed over on the table at the midline (y = 0), which an arm
reaches at table height only with the hand leaned toward the other robot about its closing axis
(the wrist moves back): at table height an upright hand reaches ~ 0.73 m from its base, one leaned
30 deg ~ 0.76 m. Leaning costs joint-6 range, which runs out near the base (its limit is hit at
35-40 deg for cubes 0.5-0.6 m away), so every grasp is a top-down grasp leaned tilt_deg = 30 deg. The
left arm grasps the cube, turns it while carrying so that the closing axis lies along x (the right
hand then leans across the same faces), sets it down flat at the handover point and backs off; the
right arm waits beside the handover point until the left hand is clear, grasps the cube, carries it
to the goal while straightening the hand (the cube's orientation does not matter there) and holds
still at the goal (zero arm command).
"""

import math

import torch

from kmn.teachers.common import full, mat, pose_action, rot_angle, tilt_about_closing, topdown_grasp_R

CUBE_HALF = 0.02
Y_SPLIT = -0.01  # a cube left of this line (y) is the left arm's to move, else the right arm's


def to_base(agent, v):
    """World vectors [N, 3] or rotations [N, 3, 3] expressed in the agent's base frame."""
    Rt = mat(agent.robot.pose.q).transpose(-1, -2)
    return Rt @ v if v.dim() == 3 else (Rt @ v[..., None])[..., 0]


def arm_action(agent, tgt_p, tgt_R, tcp_p, tcp_R, step):
    """pose_action for one arm (6 dims): pd_ee_delta_pose acts in the robot's own base frame."""
    return pose_action(to_base(agent, tgt_p - tcp_p), to_base(agent, tgt_R), torch.zeros_like(tcp_p),
                       to_base(agent, tcp_R), step, shortest_arc=True)


def hand_width(agent):
    return agent.robot.get_qpos()[:, -2:].sum(-1)


def holds(agent, obj, tcp_p):
    """Grasp contact, or (contacts flicker) a hand closed to a cube's width around it."""
    w = hand_width(agent)
    return agent.is_grasping(obj, max_angle=85) | (
        (w > 0.03) & (w < 0.045) & ((tcp_p - obj.pose.p).norm(dim=-1) < 0.015))


def low_near(tcp_p, p, r=0.06):
    """The hand is low beside point p (moving sideways would sweep the fingers through it)."""
    return ((tcp_p - p)[:, :2].norm(dim=-1) < r) & (tcp_p[:, 2] < p[:, 2] + r)


def leaned(closing, tcp_R, toward, tilt):
    """Top-down grasp frame closing along one of `closing` (list of [N, 3], the one turning the wrist least),
    leaned by `tilt` rad about the closing axis so that the fingers point toward `toward`."""
    return tilt_about_closing(topdown_grasp_R(closing, tcp_R), toward, full(tcp_R[:, 0, 0], tilt))


def cube_faces(R):
    """The two horizontal face normals of a cube (a knocked-over cube has its x or y axis vertical)."""
    vert = R[:, 2, :].abs().argmax(-1)
    return [torch.where((vert == 0)[:, None], R[:, :, 1], R[:, :, 0]),
            torch.where((vert == 2)[:, None], R[:, :, 1], R[:, :, 2])]


def grasp(agent, obj, tcp_p, tcp_R, toward, tilt, fast, slow):
    """Reach a cube along the leaned approach axis and close on it: (arm [N, 6], gripper [N]). An arm that
    stopped short of the grasp rotation (a joint limit, e.g. after a student wound up the wrist) goes on anyway."""
    w = hand_width(agent)
    one = full(w, 1.0)
    P = obj.pose
    R = leaned(cube_faces(mat(P.q)), tcp_R, toward, tilt)
    appr = R[:, :, 2]
    err = P.p - tcp_p
    rot = rot_angle(R @ tcp_R.transpose(-1, -2))
    still = agent.is_static(0.05)
    at = (err.norm(dim=-1) < 0.008) & ((rot < 0.08) | still)
    off_line = err - (err * appr).sum(-1, keepdim=True) * appr  # error across the approach line
    over = (off_line.norm(dim=-1) < 0.006) & ((rot < 0.1) | still)
    missed = (w < 0.004) & at
    p = torch.where(over[:, None], P.p, P.p - 0.06 * appr)
    step = torch.where(over, full(w, slow), full(w, fast))[:, None]
    return arm_action(agent, p, R, tcp_p, tcp_R, step), torch.where(at & ~missed, -one, one)


def put_down(agent, obj, tcp_p, tcp_R, spot, carry_R, fast, slow, carry_h):
    """Held cube: lift it to carry_h, carry it over `spot` (xy) while turning the hand to carry_R, lower it
    onto the table and open once it rests there: (arm, gripper, resting at the spot). As in grasp, an arm
    stuck short of carry_R lowers anyway."""
    C = obj.pose.p
    w = hand_width(agent)
    one = full(w, 1.0)
    d = (spot - C)[:, :2].norm(dim=-1)
    rot_ok = (rot_angle(carry_R @ tcp_R.transpose(-1, -2)) < 0.05) | agent.is_static(0.05)
    lowering = ((d < 0.005) & rot_ok) | ((d < 0.012) & (C[:, 2] < carry_h - 0.01))
    lift = (C[:, 2] < carry_h - 0.025) & (d > 0.03)
    t = torch.where(lift[:, None], C, spot).clone()
    t[:, 2] = torch.where(lowering, full(w, CUBE_HALF + 0.002), full(w, carry_h))
    step = torch.where(d < 0.03, full(w, slow), full(w, fast))[:, None]
    down = (d < 0.01) & (C[:, 2] < CUBE_HALF + 0.004)
    arm = arm_action(agent, tcp_p + (t - C), carry_R, tcp_p, tcp_R, step)
    arm = torch.where(down[:, None], torch.zeros_like(arm), arm)
    return arm, torch.where(down, one, -one), down


def back_off(agent, tcp_p, tcp_R, objs, rest_p, rest_R, fast):
    """Back the (open) hand out along its approach axis while it is low beside a cube, then go to rest."""
    near = torch.zeros_like(tcp_p[:, 0], dtype=torch.bool)
    for p in objs:
        near |= low_near(tcp_p, p)
    t = torch.where(near[:, None], tcp_p - 0.05 * tcp_R[:, :, 2], rest_p)
    R = torch.where(near[:, None, None], tcp_R, rest_R)
    return arm_action(agent, t, R, tcp_p, tcp_R, full(tcp_p[:, :1], fast))


def axes(like):
    ex, ey = torch.zeros_like(like), torch.zeros_like(like)
    ex[:, 0] = 1.0
    ey[:, 1] = 1.0
    return ex, ey


class TwoRobotPickCubeTeacher:
    def __init__(self, env, fast_step=0.04, slow_step=0.015, tilt_deg=30.0, clear_h=0.06, hold_r=0.01):
        self.u = env.unwrapped
        self.fast, self.slow, self.tilt = fast_step, slow_step, math.radians(tilt_deg)
        self.clear_h, self.hold_r = clear_h, hold_r

    @torch.no_grad()
    def act(self):
        u = self.u
        fast, slow, tilt = self.fast, self.slow, self.tilt
        L, R = u.agent.agents
        lp, lR = L.tcp.pose.p, mat(L.tcp.pose.q)
        rp, rR = R.tcp.pose.p, mat(R.tcp.pose.q)
        C, G = u.cube.pose.p, u.goal_site.pose.p
        ex, ey = axes(C)
        one = full(C[:, 0], 1.0)
        H = torch.stack([G[:, 0], 0.0 * one, CUBE_HALF * one], dim=-1)  # handover spot on the midline

        held_l, held_r = holds(L, u.cube, lp), holds(R, u.cube, rp)
        left_side = C[:, 1] < Y_SPLIT

        # ---- left arm: grasp the cube on its side, set it down at H (closing along x), else back off ----
        a_lg, g_lg = grasp(L, u.cube, lp, lR, ey, tilt, fast, slow)
        a_lc, g_lc, _ = put_down(L, u.cube, lp, lR, H, leaned([ex], lR, ey, tilt), fast, slow, self.clear_h)
        rest_l = torch.stack([G[:, 0], -0.2 * one, 0.15 * one], dim=-1)
        a_lb = back_off(L, lp, lR, [C], rest_l, lR, fast)
        carry_l = held_l & ~held_r
        grasp_l = left_side & ~held_l & ~held_r
        arm_l = torch.where(carry_l[:, None], a_lc, torch.where(grasp_l[:, None], a_lg, a_lb))
        grip_l = torch.where(carry_l, g_lc, torch.where(grasp_l, g_lg, one))

        # ---- right arm: wait beside H until the cube is on its side and the left hand is clear, grasp it ----
        grasp_r = ~left_side & ~held_l & ((lp - C).norm(dim=-1) > 0.08)
        a_rg, g_rg = grasp(R, u.cube, rp, rR, -ey, tilt, fast, slow)
        wait_r = torch.stack([G[:, 0], 0.1 * one, 0.1 * one], dim=-1)
        a_rw = back_off(R, rp, rR, [C], wait_r, leaned([ex], rR, -ey, tilt), fast)

        # ---- held: carry it clear of the table to above the goal (hand turning upright), onto it, hold still ----
        dxy = (G - C)[:, :2].norm(dim=-1)
        dist = (G - C).norm(dim=-1)
        C_t = G.clone()
        C_t[:, 2] = torch.where(dxy > 0.03, G[:, 2].clamp_min(self.clear_h), G[:, 2])
        step = torch.where(dist < 0.04, full(dist, slow), full(dist, fast))[:, None]
        a_rc = arm_action(R, rp + (C_t - C), topdown_grasp_R([rR[:, :, 1]], rR), rp, rR, step)
        done = held_r & (dist < self.hold_r)
        arm_r = torch.where(done[:, None], torch.zeros_like(a_rc),
                            torch.where(held_r[:, None], a_rc, torch.where(grasp_r[:, None], a_rg, a_rw)))
        grip_r = torch.where(held_r, -one, torch.where(grasp_r, g_rg, one))

        self.dbg = dict(held_l=held_l, held_r=held_r, grasp_l=grasp_l, grasp_r=grasp_r, done=done, dist=dist,
                        cube_y=C[:, 1], cube_z=C[:, 2], w_l=hand_width(L), w_r=hand_width(R),
                        static_r=R.is_static(0.2))
        return torch.cat([arm_l, grip_l[:, None], arm_r, grip_r[:, None]], dim=-1)
