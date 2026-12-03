"""KMN-Dyn-SlidePuck-v1 scripted expert (own design). Replaces kmn.dyn_experts.slide_puck; parameters from sweeps.

Measured first: the free puck decelerates at 0.098 m/s^2 (q05..q95 0.096-0.098) and slides straight, so a launch on the right line at the right speed
always stops in the goal. The old expert struck the resting puck from 3.5 cm behind: the strike set the speed (often too fast: overshoot) and the
low-friction square puck left along the pusher's face normal (world -y) instead of the aim line (lateral misses up to 11 cm).
This one (pd_ee_target_delta_pose):
  - turns the gripper about z so that the pushing face (tool x axis) faces the aim line puck -> goal (the puck leaves along the face normal);
  - rests the fingers against the puck (no strike), then CARRIES it along the aim line (re-computed every step) as far as the arm reaches
    (tool point 0.76 m from the base), the hand speed ramping toward v*(D) - 0.017, where v*(D) = sqrt(2 a D) is the speed at which the puck, released
    now, would stop at the goal (D = remaining distance). Contacts come as small kicks that leave the puck about 0.017 m/s faster than the hand,
    so the puck itself rides on the v* curve and the hand decelerates with it;
  - steers against the puck's sideways velocity (ks) and pulls the hand onto the line through the puck centre (lat_gain);
  - fingers half open (grip -0.5): a wider pusher.
Markov modes, recomputed from the simulator state every step (incl. the controller's target pose, to which the deltas are added):
  puck resting in the goal, or sliding (not pushed) with its stopping point at or beyond the goal, or out of reach: hand up and back;
  hand low, behind the puck near its line (up to 12 cm behind), within reach, face turned: push;
  otherwise: go to the point just behind the puck (low if already behind it near the line, else from above), turning the gripper on the way.
Remaining failure mode: a late kick (the puck spins and its corner hits the pusher) puts the puck 3-9 cm over the curve before the reach limit.
"""
import torch

from kmn.dyn_experts import _pose_action_rot, _quat_axis, _ref, ee_action

DT = 0.05


def make(decel=0.098, rlim=0.76, touch=0.011, vmax=0.8, kv=0.0, lat_gain=0.1, zhi=0.06, dv=0.03, tlead=0.1, ks=1.0, settle=0.03, lead=0.0,
         push_ref=1.0, max_ahead=0.03, kp=1.0, c_app=0.25, dvmin=0.0, grip=-0.5, dvb=0.017, k_ang=0.0, rot=1.0, yaw_ok=0.08, win=0.12, lat_ok=0.02,
         low_app=1.0, app_gain=1.0, gap_desc=0.0, ramp_hand=0.0, pyw=0.0, dvb_far=0.0, far_len=0.15, vmode=0.0, vtau=0.1, vmove=0.4, kz=5.0,
         latk=2.0, wk=5.0, kpos=0.5, vgain=1.0):
    def slide_puck2(u):
        p3, v3, g3, tcp = u.ball.pose.p, u.ball.linear_velocity, u.goal_region.pose.p, u.agent.tcp.pose.p
        n = p3.shape[0]
        dev = p3.device
        one = torch.ones(n, device=dev)
        h = float(u.puck_half_size)
        zc = 2 * u.plate_half[2] + 0.4 * h
        zp = zc + 0.005
        p, v, g = p3[:, :2], v3[:, :2], g3[:, :2]
        dg = g - p
        D = torch.linalg.norm(dg, dim=1)
        dh = dg / D.clamp(min=1e-6)[:, None]
        sp = torch.linalg.norm(v, dim=1)
        # (sweep) the puck leaves closer to the pushing face normal (world -y, the gripper keeps its yaw) than the hand moves: over-aim the hand line
        nf = torch.zeros_like(dh)
        nf[:, 1] = -1.0
        da = dh + k_ang * (dh - nf)
        da = da / torch.linalg.norm(da, dim=1, keepdim=True).clamp(min=1e-6)
        vpar = (v * dh).sum(1)
        stop_over = vpar * vpar.abs() / (2 * decel) - D  # > 0: the puck released now would pass the goal (along the line)
        vstar = torch.sqrt(2 * decel * (D + lead).clamp(min=0.0)).clamp(max=vmax)
        base = u.agent.robot.pose.p[:, :2]
        if base.shape[0] != n:
            base = base.expand(n, 2)
        r_tcp = torch.linalg.norm(tcp[:, :2] - base, dim=1)
        r_puck = torch.linalg.norm(p - base, dim=1)
        in_reach = r_tcp < rlim
        rel = p - tcp[:, :2]
        along = (rel * da).sum(1)
        latv = rel - along[:, None] * da  # from the hand to the line through the puck along da
        lat = torch.linalg.norm(latv, dim=1)
        low = tcp[:, 2] < zc + 0.015
        # (trace) contacts are a series of small kicks: a kicked puck can run several cm ahead; follow it low (the speed ramp limits the closing speed)
        # instead of re-approaching from above
        behind_ok = (along > h - 0.008) & (along < h + touch + win) & (lat < lat_ok + 0.1 * (along - h - touch).clamp(min=0.0))
        if rot:
            # pose control: turn the gripper about z so that the pushing face (normal = tool x axis, either sign) faces along da; the errors are taken
            # from the controller target orientation (deltas add to it), the tilt correction keeps the tool z axis pointing down
            c = u.agent.controller.controllers["arm"]
            if getattr(c.config, "use_target", False):
                tq = (u.agent.robot.pose * c._target_pose).q
            else:  # observation-only: orientation errors from the current tool pose
                tq = u.agent.tcp.pose.q
            if tq.shape[0] != n:
                tq = tq.expand(n, 4)
            xa = _quat_axis(tq, 0)[:, :2]
            xa = xa / torch.linalg.norm(xa, dim=1, keepdim=True).clamp(min=1e-6)
            sg = (xa * da).sum(1, keepdim=True)
            fa = xa * torch.where(sg >= 0, torch.ones_like(sg), -torch.ones_like(sg))
            dt = da
            if pyw:  # turn the pusher face toward the puck face nearest the aim line (flush contact, less spin)
                px = _quat_axis(u.ball.pose.q, 0)[:, :2]
                px = px / torch.linalg.norm(px, dim=1, keepdim=True).clamp(min=1e-6)
                py = torch.stack([-px[:, 1], px[:, 0]], 1)
                cands = torch.stack([px, -px, py, -py], 1)
                k = (cands * da[:, None, :]).sum(-1).argmax(1)
                df = cands[torch.arange(n, device=dev), k]
                dt = (1 - pyw) * da + pyw * df
                dt = dt / torch.linalg.norm(dt, dim=1, keepdim=True).clamp(min=1e-6)
            yaw_err = torch.atan2(fa[:, 0] * dt[:, 1] - fa[:, 1] * dt[:, 0], (fa * dt).sum(1))
            zt = _quat_axis(tq, 2)
            down = torch.zeros_like(zt)
            down[:, 2] = -1.0
            rotv = torch.cross(zt, down, dim=1)
            rotv[:, 2] = yaw_err.clamp(-0.1, 0.1)
        else:
            yaw_err = torch.zeros(n, device=dev)
        pushing = in_reach & low & behind_ok & (stop_over < settle) & (yaw_err.abs() < yaw_ok)
        # push direction: aim line, over-steered against the puck's sideways velocity
        vperp = v - vpar[:, None] * dh
        hd = da - ks * vperp / sp.clamp(min=0.05)[:, None]
        hd = hd / torch.linalg.norm(hd, dim=1, keepdim=True).clamp(min=1e-6)
        vtgt = vstar - dvb - dvb_far * ((rlim - r_tcp) / far_len).clamp(0.0, 1.0)  # far from the release point the hand stays further below the curve (a kick there overshoots)# (trace) each contact kicks the puck about dvb faster than the hand: aim the hand below the curve
        vb = vpar
        if ramp_hand:  # delta mode: ramp on the hand speed (the puck speed jumps at every kick and the loop ran away)
            vb = (u.agent.tcp.linear_velocity[:, :2] * da).sum(1)
        dv_eff = (c_app * (vtgt - vb)).clamp(min=dvmin, max=dv)  # ramp: gentle as the puck nears the curve (overshoot of the hand otherwise)
        vcmd = torch.minimum(vtgt + kv * (vstar - vpar), vb.clamp(min=0.0) + dv_eff).clamp(min=0.0, max=vmax)
        ref = _ref(u)
        push = tcp.clone()
        if push_ref:
            # integral speed control: the controller target advances by exactly vcmd * DT per step (the hand then moves at vcmd), but it may not run
            # more than max_ahead in front of the hand (start of the push, or the hand held back by the puck)
            ahead = ((ref[:, :2] - tcp[:, :2]) * hd).sum(1)
            base_xy = torch.where((ahead > max_ahead)[:, None], tcp[:, :2] + hd * max_ahead, ref[:, :2])
            base_xy = torch.where((ahead < 0)[:, None], tcp[:, :2], base_xy)
            push[:, :2] = base_xy + hd * (vcmd * DT)[:, None] + lat_gain * latv
        else:
            # proportional speed control with feed-forward: the target sits tlead seconds of motion ahead of the hand, plus kp times the speed error
            vh = (u.agent.tcp.linear_velocity[:, :2] * hd).sum(1)
            lead_d = (vcmd * tlead + kp * (vcmd - vh) * tlead).clamp(min=-0.02, max=0.08)
            push[:, :2] = tcp[:, :2] + hd * lead_d[:, None] + lat_gain * latv
        push[:, 2] = zp
        # approach: just behind the puck (finger face touching), from above unless close
        behind = torch.zeros_like(p3)
        behind[:, :2] = p - da * (h + touch + gap_desc)  # descend with a gap: fingers coming down on the puck edge flung it
        behind[:, 2] = zp
        off = torch.linalg.norm(behind[:, :2] - tcp[:, :2], dim=1)
        approach = behind.clone()
        high = off > 0.015
        if low_app:  # already behind the puck and near its line: stay low (no detour over it)
            high = high & ~((along > h + 0.005) & (lat < 0.03))
        approach[:, 2] = torch.where(high, torch.full_like(off, zc + zhi), torch.full_like(off, zp))
        # away: up and back toward the robot
        away = tcp.clone()
        away[:, :2] = tcp[:, :2] - dh * 0.04
        away[:, 2] = zc + 0.15
        settled = (D < 0.03) & (sp < 0.03)
        sliding_ok = ~pushing & (sp > 0.02) & (stop_over > -0.01)
        out = ~in_reach | (r_puck > rlim + h)
        leave = settled | sliding_ok | (out & ~pushing)
        tgt = torch.where(pushing[:, None], push, approach)
        tgt = torch.where(leave[:, None], away, tgt)
        u._dbg = dict(D=D, vstar=vstar, vc=vcmd, vpar=vpar, vh=(u.agent.tcp.linear_velocity[:, :2] * dh).sum(1), al=along, lat=lat, wz=u.ball.angular_velocity[:, 2],
                      so=stop_over, push=pushing.float(), leave=leave.float(), r=r_tcp, ye=yaw_err)
        if vmode:
            # joint velocity control (pd_joint_delta_pos_vel, Markov on qpos/qvel): the wanted tool velocity goes to joint velocity
            # targets through the arm Jacobian; pushing: hand velocity = vcmd along hd (no proportional speed loop), lateral and height corrections
            d = tgt - tcp
            gxy = torch.ones_like(d)
            gxy[:, :2] = app_gain
            d = d * gxy / vtau
            dn = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
            vw = d * torch.clamp(vmove / dn, max=1.0)
            vp = torch.zeros_like(vw)
            vp[:, :2] = hd * (vgain * vcmd)[:, None] + latk * latv
            vp[:, 2] = kz * (zp - tcp[:, 2])
            vw = torch.where(pushing[:, None], vp, vw)
            return _vel_action(u, vw, wk * rotv, grip * one, kpos)
        if rot:
            d = tgt - ref
            gxy = torch.ones_like(d)
            gxy[:, :2] = app_gain
            d = torch.where(pushing[:, None], d, d * gxy)  # delta mode: slow down (xy) near the approach point (no target to settle on)
            dn = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
            d = d * torch.clamp(0.1 / dn, max=1.0)
            return _pose_action_rot(u, d, grip * one, rotv)
        return ee_action(u, tgt - ref, grip * one)

    return slide_puck2


def _vel_action(u, v_w, w_w, grip, kpos=0.5, qd_max=1.0, lam=1e-3):
    """pd_joint_delta_pos_vel action for a wanted world-frame tool velocity v_w (m/s) and angular velocity w_w (rad/s): joint velocities by damped
    least squares on the arm Jacobian (largest |qd| at most qd_max rad/s), joint position deltas kpos * qd * DT (kpos 0.5: the drive's position
    term then averages to zero over the control step, so the joints run at qd)."""
    from kmn.dyn_expert_parts.shoot_hoop import _jac
    from kmn.dyn_experts import _qinv_rot

    J = _jac(u)
    n = v_w.shape[0]
    qb = u.agent.robot.pose.q
    if qb.shape[0] != n:
        qb = qb.expand(n, 4)
    e = torch.cat([_qinv_rot(qb, v_w), _qinv_rot(qb, w_w)], 1)
    A = J @ J.transpose(1, 2) + lam * torch.eye(6, device=J.device)
    qd = (J.transpose(1, 2) @ torch.linalg.solve(A, e.unsqueeze(-1))).squeeze(-1)
    m = qd.abs().amax(1).clamp(min=1e-9)
    qd = qd * torch.clamp(qd_max / m, max=1.0)[:, None]
    return torch.cat([(kpos * qd * DT / 0.1).clamp(-1.0, 1.0), qd.clamp(-1.0, 1.0), grip[:, None]], 1)


# the student failed on the target-mode expert (it reads the controller target, not in the observation, and needs 1-2 %
# speed precision): the expert in use is OBSERVATION-ONLY: pd_ee_delta_pose (deltas from the current tool pose), speed by proportional control on the
# hand velocity (lead = 0.14 s), ramp on the hand speed, descent 1.2 cm behind the puck. Kicks at contact are larger in this mode (up to +0.09 m/s
# above the hand), the main remaining error.
# v2 (parameter sweeps): the kicks came from puck SPIN set at the first contact (the spinning corners hit the pusher):
# pusher face turned flush to the puck face nearest the aim line (pyw=1, puck pose is observed), no sideways steering (ks=0), stronger centring
# (lat_gain 0.3) + 10 % over-aim (k_ang); the hand stays 0.03 m/s below the curve far from the release point and goes 0.05 m/s above it at the
# reach limit (dvb_far / dvb, measured kick bias).
OBS_ONLY = dict(push_ref=0.0, tlead=0.14, kp=0.5, app_gain=0.5, gap_desc=0.012, ramp_hand=1.0, grip=-1.0, ks=0.0, pyw=1.0, dvb=-0.05, dvb_far=0.08,
                far_len=0.25, lat_gain=0.3, k_ang=0.1)
EXPERTS = {"KMN-Dyn-SlidePuck-v1": make(**OBS_ONLY)}
CONTROL = {"KMN-Dyn-SlidePuck-v1": "pd_ee_delta_pose"}  # rot=1 needs a pose controller; non-target: observation-only
