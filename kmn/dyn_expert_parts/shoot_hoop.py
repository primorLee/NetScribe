"""KMN-Dyn-ShootHoop-v1 scripted expert (own design).

Replaces make_thrower2 (pd_ee_target_delta_pos, ~0.80), which read the controller's accumulated target (not in the observation) and is_grasping
(contact forces). The throw needs ~1.3-1.7 m/s at the release; pd_ee_delta_pos (target = current tool point + at most 0.1 m) gives only ~0.7 m/s.
This expert runs pd_joint_delta_pos (joint target = current qpos + at most 0.1 rad per joint and step: Markov on the observed qpos) and maps
Cartesian wishes to joint deltas with the arm Jacobian (damped least squares, ManiSkill's own pytorch_kinematics chain; a static model, no state).
For the sweep only the tool POSITION is constrained (7 joints, minimum-norm), the joint delta vector is scaled so that its largest entry is 0.1 rad:
the fastest tool motion along the throw line the controller allows.
Markov modes, recomputed from the observation every step:
  held = ball within 2 cm of the tool point and the finger gap about the ball diameter (no contact forces);
  ball lying on the table, not held: approach from above, descend, close (gripper pointing down);
  held, not on the throw line: carry it to the wind-up point W (on the base -> basket line, wind_r from the base, wind_h high);
  held, on the line through W rising at angle_deg toward the basket: sweep at full joint speed (plus a pull back onto the line);
  sweeping, and a ball released now would come down (at the basket floor height) `lead` before the aim point: open the gripper;
  ball in the air / in the basket: hand back to W (raised), gripper open.
"""
import math

import torch

from kmn.dyn_experts import _grasp_modes, _landing, _qinv_rot, _quat_axis

_KIN = {}


def _kin(u):
    """ManiSkill's Kinematics (pytorch_kinematics chain of the Panda, base frame) for this env; a static robot model, built once per env object."""
    k = _KIN.get(id(u))
    if k is None:
        from mani_skill.agents.controllers.utils.kinematics import Kinematics

        cfg = u.agent._controller_configs["pd_ee_delta_pos"]["arm"]
        arm = u.agent.controller.controllers["arm"]
        k = Kinematics(cfg.urdf_path, cfg.ee_link, u.agent.robot, arm.active_joint_indices)
        _KIN[id(u)] = k
    return k


def _jac(u):
    k = _kin(u)
    q = u.agent.robot.get_qpos()
    return k.pk_chain.jacobian(q[:, k.active_ancestor_joint_idxs])[:, :, k.qmask]  # [N, 6, 7], base frame


def _dq(u, J, dx_w, rot_w, w_rot, dqmax, lam=1e-3):
    """Joint deltas (rad) for a wanted world-frame tool displacement dx_w [N, 3] and rotation vector rot_w [N, 3] (weight w_rot; 0 = position only),
    damped least squares, scaled so that the largest |dq| is at most dqmax [N]."""
    n = dx_w.shape[0]
    qb = u.agent.robot.pose.q
    if qb.shape[0] != n:
        qb = qb.expand(n, 4)
    e = torch.cat([_qinv_rot(qb, dx_w), w_rot * _qinv_rot(qb, rot_w)], 1)
    Jw = J.clone()
    Jw[:, 3:] = Jw[:, 3:] * w_rot
    A = Jw @ Jw.transpose(1, 2) + lam * torch.eye(6, device=J.device)
    dq = (Jw.transpose(1, 2) @ torch.linalg.solve(A, e.unsqueeze(-1))).squeeze(-1)
    m = dq.abs().amax(1).clamp(min=1e-9)
    return dq * torch.clamp(dqmax / m, max=1.0)[:, None]


def make(angle_deg=40.0, wind_r=0.35, wind_h=0.25, lead=0.1, aim_back=0.0, side_tol=0.05, vmin=0.6, carry=0.05, kperp=0.5, grab_step=0.08,
         hold_lo=0.045, hold_hi=0.066, near_d=0.012, k_down=1.0, w_rot=0.3, sweep_dq=0.1, gain=1.0, away_h=0.15, w_tol=0.04, vgo=0.4, vel_k=1.0, kline=0.0):
    ca, sa = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))

    def shoot_hoop(u):
        p, v, tcp = u.ball.pose.p, u.ball.linear_velocity, u.agent.tcp.pose.p
        n = p.shape[0]
        dev = p.device
        one = torch.ones(n, device=dev)
        r = float(u.ball_radius)
        qpos = u.agent.robot.get_qpos()
        gap = qpos[:, 7] + qpos[:, 8]
        dbt = torch.linalg.norm(p - tcp, dim=1)
        held = (dbt < 0.02) & (gap > hold_lo) & (gap < hold_hi)
        zt = torch.full((n,), float(u.hoop_height) + 0.01 + r, device=dev)
        _, land, ok = _landing(p, v, zt)
        T = u.goal_region.pose.p[:, :2]
        base = u.agent.robot.pose.p[:, :2]
        if base.shape[0] != n:
            base = base.expand(n, 2)
        dxy = T - base
        dxy = dxy / torch.linalg.norm(dxy, dim=1, keepdim=True).clamp(min=1e-6)
        W = torch.zeros_like(p)
        W[:, :2] = base + dxy * wind_r
        W[:, 2] = wind_h
        d = torch.cat([dxy * ca, torch.full((n, 1), sa, device=dev)], 1)
        rel = tcp - W
        s = (rel * d).sum(1)
        perpv = rel - s[:, None] * d
        perp = torch.linalg.norm(perpv, dim=1)
        vt = u.agent.tcp.linear_velocity
        speed_d = (vt * d).sum(1)
        # throw: starts at W (slow), continues while the hand moves fast along d (the whip path curves: no line test)
        at_w = (torch.linalg.norm(rel, dim=1) < w_tol) & (torch.linalg.norm(u.agent.tcp.linear_velocity, dim=1) < 0.3)
        sweep = held & (at_w | ((s > -0.05) & (speed_d > vgo)))
        Ta = T - dxy * aim_back
        along = ((land - Ta) * dxy).sum(1)
        side = (land - Ta)[:, 0] * dxy[:, 1] - (land - Ta)[:, 1] * dxy[:, 0]
        rel_ok = sweep & ok & (along >= -lead) & (side.abs() < side_tol) & (speed_d > vmin)
        # position targets for the non-sweep modes
        tgt_g, grip_g, near = _grasp_modes(u, p, v, tcp, n, dev)
        near = (dbt < near_d) & ~held
        grip_g = torch.where(near, -one, one)
        flying = ~held & ~near & ((p[:, 2] > r + 0.02) | (torch.linalg.norm(v, dim=1) > 0.3))
        away = W.clone()
        away[:, 2] = wind_h + away_h
        tgt = torch.where(held[:, None], W, tgt_g)
        step = torch.where(held, carry * one, grab_step * one)
        tgt = torch.where(flying[:, None], away, tgt)
        step = torch.where(flying, 0.05 * one, step)
        dx = tgt - tcp
        dn = torch.linalg.norm(dx, dim=1, keepdim=True).clamp(min=1e-9)
        dx = dx * torch.clamp(step[:, None] / dn, max=1.0) * gain
        # keep the tool z axis pointing down (any yaw: the ball is a sphere)
        zt_axis = _quat_axis(u.agent.tcp.pose.q, 2)
        down = torch.zeros_like(zt_axis)
        down[:, 2] = -1.0
        rotv = k_down * torch.cross(zt_axis, down, dim=1)
        J = _jac(u)
        dq_pos = _dq(u, J, dx, rotv, w_rot, 0.1 * one)
        # sweep (whip): the pitch joints j2, j4, j6 at full speed in the sense that moves the tool along d (bang-bang: much faster than the
        # minimum-norm solution), the other joints (j1, j3, j5, j7) cancel the sideways motion and pull the tool back into the vertical throw plane
        qb = u.agent.robot.pose.q
        if qb.shape[0] != n:
            qb = qb.expand(n, 4)
        Jl = J[:, :3, :]
        d_b = _qinv_rot(qb, d)
        c = (Jl.transpose(1, 2) @ d_b.unsqueeze(-1)).squeeze(-1)  # [N, 7] tool motion along d per rad
        main = torch.zeros(7, dtype=torch.bool, device=dev)
        main[[1, 3, 5]] = True
        e_s = torch.stack([-dxy[:, 1], dxy[:, 0], torch.zeros(n, device=dev)], 1)  # horizontal, across the throw plane
        e_sb = _qinv_rot(qb, e_s)
        # the three pitch joints: maximise the motion along d with NO motion across d in the throw plane (a small LP: at the optimum two joints
        # are at the limit, the third solves the constraint; all 12 vertices are tried)
        e_pb = _qinv_rot(qb, torch.cross(e_s, d, dim=1))
        mi = [1, 3, 5]
        Jm = Jl[:, :, mi]
        al = (Jm * d_b[:, :, None]).sum(1)
        pp = (Jm * e_pb[:, :, None]).sum(1)
        pw = -kline * (perpv * torch.cross(e_s, d, dim=1)).sum(1)  # wanted motion across d (toward the line), metres per step
        best = torch.full((n,), -1e9, device=dev)
        bdq = torch.zeros((n, 3), device=dev)
        for k in range(3):
            o0, o1 = [i for i in range(3) if i != k]
            for s0 in (-1.0, 1.0):
                for s1 in (-1.0, 1.0):
                    q0, q1 = s0 * sweep_dq, s1 * sweep_dq
                    den = torch.where(pp[:, k].abs() > 1e-6, pp[:, k], torch.full_like(pp[:, k], 1e-6))
                    qk = (pw - q0 * pp[:, o0] - q1 * pp[:, o1]) / den
                    val = q0 * al[:, o0] + q1 * al[:, o1] + qk * al[:, k]
                    better = (qk.abs() <= sweep_dq) & (val > best)
                    best = torch.where(better, val, best)
                    cand = torch.zeros((n, 3), device=dev)
                    cand[:, o0] = q0
                    cand[:, o1] = q1
                    cand[:, k] = qk
                    bdq = torch.where(better[:, None], cand, bdq)
        dq_main = torch.zeros_like(c)
        dq_main[:, mi] = bdq
        side_v = ((Jl @ dq_main.unsqueeze(-1)).squeeze(-1) * e_sb).sum(1)
        side_x = ((tcp[:, :2] - base) * e_s[:, :2]).sum(1)
        want = -(side_v + kperp * side_x)[:, None] * e_sb  # base frame
        Jc = Jl[:, :, ~main]
        A = Jc @ Jc.transpose(1, 2) + 1e-3 * torch.eye(3, device=dev)
        dqc = (Jc.transpose(1, 2) @ torch.linalg.solve(A, want.unsqueeze(-1))).squeeze(-1).clamp(-0.1, 0.1)
        dq_sw = dq_main.clone()
        dq_sw[:, ~main] = dqc
        dq = torch.where(sweep[:, None], dq_sw, dq_pos)
        grip = torch.where(held, -one, grip_g)
        grip = torch.where(rel_ok, one, grip)
        grip = torch.where(flying, one, grip)
        u._dbg = dict(held=held.float(), sweep=sweep.float(), rel=rel_ok.float(), fly=flying.float(), s=s, perp=perp, vd=speed_d, gap=gap,
                      along=along, side=side, sx=side_x)
        a = (dq / 0.1).clamp(-1.0, 1.0)
        if u.action_space.shape[-1] == 15:  # pd_joint_delta_pos_vel: [7 deltas, 7 velocity targets (rad/s), gripper]; velocity only in the whip
            vel = torch.where(sweep[:, None], vel_k * a, torch.zeros_like(a))
            return torch.cat([a, vel, grip[:, None]], 1)
        return torch.cat([a, grip[:, None]], 1)

    return shoot_hoop




def make_t(target_fn=None, angle_deg=35.0, lead=0.25, wind_h=0.10, wind_back=0.20, aim_back=0.05, side_tol=0.07, tau=0.1, hold_lo=0.045,
           hold_hi=0.066, near_d=0.012, vmin=0.5, stall_s=0.3, sweep_step=0.1, away_h=0.1):
    """make_thrower2 (pd_ee_target_delta_pos; its tuned throw: 35 deg, lead 0.25) made OBSERVATION-Markov: the deltas add to the
    controller's hidden target; instead of reading it (make_thrower2's _ref) the target is ESTIMATED from the observation: the joint PD holds the
    target about (damping / stiffness = 0.1 s) x velocity ahead of the tool, so target ~ tcp + tau * tcp velocity (tcp velocity from qpos/qvel).
    Grasp test: geometric (ball within 2 cm of the tool point, finger gap about the ball diameter), not contact forces."""
    from kmn.dyn_experts import G_ACC, _go  # noqa: F401
    ca, sa = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))

    def shoot_hoop_t(u):
        p, v, tcp = u.ball.pose.p, u.ball.linear_velocity, u.agent.tcp.pose.p
        n = p.shape[0]
        dev = p.device
        r = float(u.ball_radius)
        one = torch.ones(n, device=dev)
        qpos = u.agent.robot.get_qpos()
        gap = qpos[:, 7] + qpos[:, 8]
        dbt = torch.linalg.norm(p - tcp, dim=1)
        grasped = (dbt < 0.02) & (gap > hold_lo) & (gap < hold_hi)
        zt = torch.full((n,), float(u.hoop_height) + 0.01 + r, device=dev)
        _, land, ok = _landing(p, v, zt)
        T_now = u.goal_region.pose.p[:, :2]
        base = u.agent.robot.pose.p
        if base.shape[0] != n:
            base = base.expand(n, 3)
        W = torch.zeros_like(p)
        W[:, 0] = 0.5 * (base[:, 0] + T_now[:, 0])
        W[:, 1] = base[:, 1] - wind_back
        W[:, 2] = wind_h
        dxy = T_now - W[:, :2]
        dxy = dxy / torch.linalg.norm(dxy, dim=1, keepdim=True).clamp(min=1e-6)
        d = torch.cat([dxy * ca, torch.full((n, 1), sa, device=dev)], 1)
        rel = tcp - W
        s = (rel * d).sum(1)
        perp = torch.linalg.norm(rel - s[:, None] * d, dim=1)
        vt = u.agent.tcp.linear_velocity
        speed_d = (vt * d).sum(1)
        on_line = (s > -0.03) & (perp < 0.04)
        stalled = on_line & (s > stall_s) & (speed_d < 0.2)
        sweep = grasped & on_line & ~stalled
        T = T_now - dxy * aim_back
        along = ((land - T) * dxy).sum(1)
        side = (land - T)[:, 0] * dxy[:, 1] - (land - T)[:, 1] * dxy[:, 0]
        rel_ok = sweep & ok & (along >= -lead) & (side.abs() < side_tol) & (speed_d > vmin)
        ref = tcp + tau * vt  # estimated controller target
        tgt_g, grip_g, near = _grasp_modes(u, p, v, tcp, n, dev)
        near = (dbt < near_d) & ~grasped
        grip_g = torch.where(near, -one, one)
        sr = ((ref - W) * d).sum(1)
        sweep_tgt = W + (sr + sweep_step)[:, None] * d
        tgt = torch.where(grasped[:, None], W, tgt_g)
        step = torch.where(grasped, 0.05 * one, 0.1 * one)
        tgt = torch.where(sweep[:, None], sweep_tgt, tgt)
        step = torch.where(sweep, 0.1 * one, step)
        grip = torch.where(grasped, -one, grip_g)
        grip = torch.where(rel_ok, one, grip)
        flying = ~grasped & ((p[:, 2] > r + 0.02) | (torch.linalg.norm(v, dim=1) > 0.3))  # (trace) not "~near": the ball just released is near
        away = W.clone()
        away[:, 2] = wind_h + away_h
        tgt = torch.where(flying[:, None], away, tgt)
        grip = torch.where(flying, one, grip)
        step = torch.where(flying, 0.05 * one, step)
        u._dbg = dict(held=grasped.float(), sweep=sweep.float(), rel=rel_ok.float(), fly=flying.float(), s=s, perp=perp, vd=speed_d, gap=gap,
                      along=along, side=side)
        u._ref_est = ref
        return _go(u, ref, tgt, grip, step)

    return shoot_hoop_t


EXPERTS = {"KMN-Dyn-ShootHoop-v1": make_t(tau=0.1)}
CONTROL = {"KMN-Dyn-ShootHoop-v1": "pd_ee_target_delta_pos"}
