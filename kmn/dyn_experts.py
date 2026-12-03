"""Scripted priors ("coding priors") for dynamic tasks that state PPO does not learn from scratch. Each expert reads the simulator state of all
environments (env.unwrapped) and returns pd_ee_delta_pos actions
(3 root-frame position deltas scaled to [-1, 1] = +-0.1 m, then the gripper: +1 open, -1 closed). The experts are Markov (no internal phase), so that
DAgger can ask them for a label in ANY state the student visits. The final teacher is still a network: scripts/dagger_prior.py distils the expert into
train_state_ppo.py's Agent by DAgger, PPO then fine-tunes it (--init-from).

  EXPERTS[env_id](u) -> action tensor [num_envs, 4]
"""
import torch


def _qinv_rot(q, v):
    """Rotate vectors v [N, 3] by the inverse of unit quaternions q [N, 4] (w, x, y, z)."""
    w = q[:, 0:1]
    qv = -q[:, 1:4]
    t = 2.0 * torch.cross(qv, v, dim=1)
    return v + w * t + torch.cross(qv, t, dim=1)


def ee_action(u, delta_world, grip, max_step=0.1):
    """pd_ee_delta_pos action for a wanted world-frame displacement of the tool point (clipped to max_step metres per control step) and gripper command."""
    n = torch.linalg.norm(delta_world, dim=1, keepdim=True).clamp(min=1e-9)
    d = delta_world * torch.clamp(max_step / n, max=1.0)
    q = u.agent.robot.pose.q
    if q.shape[0] != d.shape[0]:
        q = q.expand(d.shape[0], 4)
    a = torch.clamp(_qinv_rot(q, d) / 0.1, -1.0, 1.0)
    if u.action_space.shape[-1] == 3:  # panda_stick: no gripper
        return a
    return torch.cat([a, grip[:, None]], 1)


def redirect_sliding_puck(u):
    """KMN-Dyn-RedirectSlidingPuck-v1. Grasping fails (trace: the puck's own friction is 0.02, it slips out of the fingers), so the closed gripper is used
    as a pusher at puck height:
      sliding (> 0.15 m/s): wait on the puck's path at the point nearest the goal (a fixed point while the puck slides along the line), so that it stops there;
      at rest: go behind it (opposite the goal), approaching from above, then push it toward the goal, slower near the goal (the puck keeps the last push
      speed on the low-friction plate: from 1 cm per step it slides < 1 cm);
      resting in the goal circle (< 2 cm from its centre): lift away."""
    p, v, g, tcp = u.ball.pose.p, u.ball.linear_velocity, u.goal_region.pose.p, u.agent.tcp.pose.p
    n = p.shape[0]
    dev = p.device
    one = torch.ones(n, device=dev)
    h = u.puck_half_size
    zc = 2 * u.plate_half[2] + 0.4 * h  # puck centre height
    zp = zc + 0.005  # tool point when pushing: finger tips at puck height, clear of the plate
    speed = torch.linalg.norm(v[:, :2], dim=1)
    vh = v[:, :2] / speed.clamp(min=1e-6)[:, None]
    # 1) sliding: the point of the path nearest the goal, or 12 cm ahead once the puck has passed that point by 3 cm
    s = ((g[:, :2] - p[:, :2]) * vh).sum(1)
    s = torch.where(s > -0.03, s.clamp(min=0.0), torch.full_like(s, 0.12))  # keep the point until the puck has passed it (trace: switching at 6 cm made the hand run away)
    wait = torch.zeros_like(p)
    wait[:, :2] = p[:, :2] + vh * s[:, None]
    wait[:, 2] = zp
    # 2) at rest: push toward the goal
    dg = g[:, :2] - p[:, :2]
    dist = torch.linalg.norm(dg, dim=1)
    dh = dg / dist.clamp(min=1e-6)[:, None]
    behind = torch.zeros_like(p)
    behind[:, :2] = p[:, :2] - dh * (h + 0.025)
    behind[:, 2] = zp
    off = torch.linalg.norm(behind[:, :2] - tcp[:, :2], dim=1)
    approach = behind.clone()
    approach[:, 2] = torch.where(off > 0.02, torch.full_like(off, zc + 0.06), torch.full_like(off, zp))  # from above, so as not to hit the puck on the way
    push = behind.clone()
    push[:, :2] = behind[:, :2] + dh * 0.02
    rest_tgt = torch.where((off < 0.02)[:, None], push, approach)
    sliding = speed > 0.15  # a pushed puck moves at most 0.1 m/s
    # soft catch (trace: a puck hitting the PD-held hand bounced back faster, 0.39 -> 0.7 m/s): once the puck is within 9 cm and coming toward the hand,
    # the hand moves along at 70 % of the puck's velocity, so the contact is slow and both slow down together step by step
    rel = tcp[:, :2] - p[:, :2]
    ahead = (rel * vh).sum(1) > 0
    catch = sliding & ahead & (torch.linalg.norm(rel, dim=1) < 0.09)
    soft = tcp.clone()
    soft[:, :2] = tcp[:, :2] + 0.7 * v[:, :2] * 0.05
    soft[:, 2] = zp
    wait = torch.where(catch[:, None], soft, wait)
    tgt = torch.where(sliding[:, None], wait, rest_tgt)
    # push 2-5 mm per control step (0.04-0.1 m/s), slower near the goal; 0.1 m per step otherwise
    step = torch.where(~sliding & (off < 0.02), torch.clamp(0.25 * dist, 0.002, 0.005), torch.full((n,), 0.1, device=dev))
    # 3) done
    done = (dist < 0.02) & (speed < 0.03)
    up = tcp.clone()
    up[:, 2] = zc + 0.12
    up[:, :2] = tcp[:, :2] - dh * 0.05
    tgt = torch.where(done[:, None], up, tgt)
    d = tgt - tcp
    dn = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
    d = d * torch.clamp(step[:, None] / dn, max=1.0)
    return ee_action(u, d, -one)


def _go(u, tcp, tgt, grip, step):
    """Move the tool point toward tgt by at most `step` metres (per environment) and command the gripper."""
    d = tgt - tcp
    dn = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
    d = d * torch.clamp(step[:, None] / dn, max=1.0)
    return ee_action(u, d, grip)


def keep_ball_in_zone(u):
    """KMN-Dyn-KeepBallInZone-v1. Grasp the ball and hold it at the centre of the circle, so the
    kicks (a velocity change every second) cannot move it. Markov modes, read off the state every step:
      grasped: carry it to the circle centre, 1 cm above the table, 3 cm per step at most;
      tool point within 1.2 cm of the ball centre: close;
      within 1.5 cm horizontally: go down to the ball centre with the gripper open;
      otherwise: above the ball's position 0.1 s ahead, 6 cm over its centre, gripper open."""
    p, v, g, tcp = u.ball.pose.p, u.ball.linear_velocity, u.goal_region.pose.p, u.agent.tcp.pose.p
    n = p.shape[0]
    dev = p.device
    r = float(u.ball_radius)
    grasped = u.agent.is_grasping(u.ball)
    pred = p.clone()
    pred[:, :2] = p[:, :2] + v[:, :2] * 0.1
    rel = p - tcp
    dxy = torch.linalg.norm((pred - tcp)[:, :2], dim=1)
    near = torch.linalg.norm(rel, dim=1) < 0.012
    above = pred.clone()
    above[:, 2] = p[:, 2] + 0.06
    down = pred.clone()
    down[:, 2] = p[:, 2]
    hold = g.clone()
    hold[:, 2] = r + 0.01
    tgt = torch.where((dxy < 0.015)[:, None], down, above)
    tgt = torch.where(near[:, None], p, tgt)
    tgt = torch.where(grasped[:, None], hold, tgt)
    grip = torch.where(grasped | near, -torch.ones(n, device=dev), torch.ones(n, device=dev))
    step = torch.where(grasped, torch.full((n,), 0.03, device=dev), torch.full((n,), 0.1, device=dev))
    return _go(u, tcp, tgt, grip, step)


G_ACC = 9.81


def _ref(u):
    """Where the arm controller's position target is now (world frame): with a *_target_* controller (use_target) the deltas add to that target, otherwise
    to the current tool point ."""
    c = getattr(u.agent.controller, "controllers", {}).get("arm")
    if c is not None and getattr(c.config, "use_target", False) and getattr(c, "_target_pose", None) is not None:
        return (u.agent.robot.pose * c._target_pose).p
    return u.agent.tcp.pose.p


def _landing(p, v, zt):
    """A ball released now (position p, velocity v): time until its centre comes down through height zt, and the xy there; ok = it gets there."""
    disc = v[:, 2] ** 2 + 2 * G_ACC * (p[:, 2] - zt)
    t = (v[:, 2] + torch.sqrt(disc.clamp(min=0.0))) / G_ACC
    return t, p[:, :2] + v[:, :2] * t[:, None], disc >= 0


def _grasp_modes(u, p, v, tcp, n, dev):
    """Approach -> descend -> close on a ball lying on the table (the modes of keep_ball_in_zone). Returns target, gripper command, near flag."""
    pred = p.clone()
    pred[:, :2] = p[:, :2] + v[:, :2] * 0.1
    dxy = torch.linalg.norm((pred - tcp)[:, :2], dim=1)
    near = torch.linalg.norm(p - tcp, dim=1) < 0.012
    above = pred.clone()
    above[:, 2] = p[:, 2] + 0.06
    down = pred.clone()
    down[:, 2] = p[:, 2]
    tgt = torch.where((dxy < 0.015)[:, None], down, above)
    tgt = torch.where(near[:, None], p, tgt)
    grip = torch.where(near, -torch.ones(n, device=dev), torch.ones(n, device=dev))
    return tgt, grip, near


def make_thrower(target_fn, zt_fn, angle_deg=30.0, wall_fn=None, lead=0.0, wind_h=0.10, wind_back=0.20, aim_back=0.05):
    """Scripted throw for the TossBall family. target_fn(u, t) -> [N, 2] where the ball should come down (t = time of flight, for moving targets);
    zt_fn(u) -> [N] the height at which it should come down; wall_fn(u) -> (y of the wall, height of its top) or None. Markov modes:
      ball lying on the table, not held: grasp it (approach from above, descend, close);
      held, not on the throw line: carry it to the wind-up point W (between the robot and the target, wind_h above the table), 5 cm per step;
      held, on the line through W toward the target, rising at angle_deg: sweep along it at the full 0.1 m per step;
      held and sweeping, and a ball released now would come down at the target (prediction from the ball's position and velocity, `lead` metres early
      along the throw, clear of the wall): open the gripper;
      ball in the air or resting at the target: keep the hand up and away, gripper open.
    (trace) With pd_ee_delta_pos the hand reached only ~0.7 m/s along the throw (the joint PD lags a goal at most 0.1 m away) and every throw fell
    short, so the throwers run pd_ee_target_delta_pos (EXPERT_CONTROL): the deltas add to the controller's target (_ref), which can run ahead of the hand."""
    import math
    ca, sa = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))

    def expert(u):
        p, v, tcp = u.ball.pose.p, u.ball.linear_velocity, u.agent.tcp.pose.p
        n = p.shape[0]
        dev = p.device
        r = float(u.ball_radius)
        one = torch.ones(n, device=dev)
        grasped = u.agent.is_grasping(u.ball)
        zt = zt_fn(u)
        t_l, land, ok = _landing(p, v, zt)
        T = target_fn(u, t_l)
        T_now = target_fn(u, torch.full((n,), 0.6, device=dev))
        base = u.agent.robot.pose.p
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
        stalled = on_line & (s > 0.3) & (speed_d < 0.2)
        sweep = grasped & on_line & ~stalled
        # release: the prediction has reached the target along the throw (minus `lead`), sideways within 5 cm, the ball moving forward; (trace) the aim
        # point is `aim_back` short of the bin centre (the bin floor is 0.2 m long; the hand could not throw much farther than the near half)
        T = T - dxy * aim_back
        along = ((land - T) * dxy).sum(1)
        side = (land - T)[:, 0] * dxy[:, 1] - (land - T)[:, 1] * dxy[:, 0]
        rel_ok = sweep & ok & (along >= -lead) & (side.abs() < 0.05) & (speed_d > 0.5)
        if wall_fn is not None:
            wy, wtop = wall_fn(u)
            vy = v[:, 1]
            tw = (wy - p[:, 1]) / torch.where(vy.abs() > 1e-3, vy, torch.full_like(vy, -1e-3))
            zw = p[:, 2] + v[:, 2] * tw - 0.5 * G_ACC * tw ** 2
            rel_ok = rel_ok & ((tw < 0) | (zw > wtop + r + 0.02))
        # targets (deltas are taken from the controller's target, _ref)
        ref = _ref(u)
        tgt_g, grip_g, near = _grasp_modes(u, p, v, tcp, n, dev)
        sr = ((ref - W) * d).sum(1)
        sweep_tgt = W + (sr + 0.1)[:, None] * d  # the target runs along the line, 0.1 m per step
        tgt = torch.where(grasped[:, None], W, tgt_g)
        step = torch.where(grasped, 0.05 * one, 0.1 * one)
        tgt = torch.where(sweep[:, None], sweep_tgt, tgt)
        step = torch.where(sweep, 0.1 * one, step)
        grip = torch.where(grasped, -one, grip_g)
        grip = torch.where(rel_ok, one, grip)
        # ball not held and off the table (in flight) or not reachable on the table: hand up and back, gripper open
        flying = ~grasped & ~near & ((p[:, 2] > r + 0.02) | (torch.linalg.norm(v, dim=1) > 0.3))
        away = W.clone()
        away[:, 2] = wind_h + 0.1
        tgt = torch.where(flying[:, None], away, tgt)
        grip = torch.where(flying, one, grip)
        step = torch.where(flying, 0.05 * one, step)
        u._dbg = dict(sweep=sweep.float(), rel=rel_ok.float(), s=s, perp=perp, vd=speed_d, land=land, T=T)
        return _go(u, ref, tgt, grip, step)

    return expert


def _bin_xy(u, t):
    return u.goal_region.pose.p[:, :2]


def _moving_bin_xy(u, t):
    from kmn.dynamic_envs import _moving_offset

    off, _ = _moving_offset(u, u.bin_amp, dt=t)
    xy = u.bin_center[:, :2].clone()
    xy[:, 0] = xy[:, 0] + off
    return xy


def _bin_z(u):  # TossBall: the ball centre once it lies in the bin (floor 0.01 m) - success needs z < wall + 0.01
    return torch.full((u.num_envs,), 0.01 + float(u.ball_radius), device=u.device)


def _hoop_z(u):
    return torch.full((u.num_envs,), float(u.hoop_height) + 0.01 + float(u.ball_radius), device=u.device)


def _wall(u):
    return u.wall.pose.p[:, 1], float(u.wall_height)


def bounce_ball(u):
    """KMN-Dyn-BounceBall-v1 (panda_stick). Success only needs the ball off the table and within 0.2 m of the drop point from step 40 on, so the ball is
    caught on the stick tip and held there: the tip stays under the point where the falling ball will meet it; when the ball is falling and less
    than 6 cm above the tip, the tip moves down at 80 % of the ball's speed, so the impact is soft and the bounces die out; otherwise the tip goes back to
    0.2 m height, 1 cm per step (a ball resting on it rides along)."""
    p, v, tcp = u.ball.pose.p, u.ball.linear_velocity, u.agent.tcp.pose.p
    n = p.shape[0]
    dev = p.device
    r = float(u.ball_radius)
    one = torch.ones(n, device=dev)
    gap = p[:, 2] - r - tcp[:, 2]
    vz = v[:, 2]
    t_imp = (vz + torch.sqrt((vz ** 2 + 2 * G_ACC * gap.clamp(min=0.0)))) / G_ACC
    tgt = tcp.clone()
    tgt[:, :2] = p[:, :2] + v[:, :2] * t_imp.clamp(max=0.3)[:, None]
    absorb = (vz < -0.05) & (gap < 0.06)
    tgt[:, 2] = torch.where(absorb, tcp[:, 2] + 0.8 * vz * 0.05, torch.full((n,), 0.2, device=dev)).clamp(min=0.08)
    step = torch.where(absorb, 0.1 * one, 0.01 * one)
    d = tgt - tcp
    dz = d[:, 2].clamp(-step, step)  # vertical speed limit; horizontal tracking at up to 0.1 m per step
    dxy = d[:, :2]
    nxy = torch.linalg.norm(dxy, dim=1, keepdim=True).clamp(min=1e-9)
    dxy = dxy * torch.clamp(0.1 / nxy, max=1.0)
    u._dbg = dict(gap=gap, absorb=absorb.float(), tz=tgt[:, 2])
    return ee_action(u, torch.cat([dxy, dz[:, None]], 1), one)


def slide_puck(u, decel=0.098):
    """KMN-Dyn-SlidePuck-v1 (FetchSlide on the Panda). The puck must slide to a goal out of reach on a plate with friction 0.02, i.e. it decelerates at about
    mu * g = 0.2 m/s^2 (`decel`; measured: 0.098 m/s^2, 0.454 -> 0.292 m/s in 1.65 s): from the puck's position and velocity its stopping point is p + v |v| / (2 decel). Markov modes:
      puck at rest (or slower than 0.03 m/s) and reachable: put the closed gripper behind it on the line puck -> goal (from above, at puck height), then push
      along that line at the launch speed sqrt(2 decel D) for the remaining distance D;
      puck moving and its stopping point at or beyond the goal (along the line): lift the hand up and back, so it slides alone;
      puck moving, stopping point short, hand right behind it: keep pushing at the launch speed."""
    p, v, g, tcp = u.ball.pose.p, u.ball.linear_velocity, u.goal_region.pose.p, u.agent.tcp.pose.p
    n = p.shape[0]
    dev = p.device
    one = torch.ones(n, device=dev)
    h = float(u.puck_half_size)
    zc = 2 * u.plate_half[2] + 0.4 * h
    zp = zc + 0.005
    dg = g[:, :2] - p[:, :2]
    D = torch.linalg.norm(dg, dim=1)
    dh = dg / D.clamp(min=1e-6)[:, None]
    sp = torch.linalg.norm(v[:, :2], dim=1)
    stop = p[:, :2] + v[:, :2] * (sp / (2 * decel))[:, None]
    short = ((stop - g[:, :2]) * dh).sum(1) < -0.01
    v_req = torch.sqrt(2 * decel * D)
    # (trace) the first version pushed before the hand was down and settled the fingers on the puck's edge: now come down 3.5 cm behind the puck first,
    # and push only from there (hand low, behind the puck on the line, within 6 cm of its face)
    behind = torch.zeros_like(p)
    behind[:, :2] = p[:, :2] - dh * (h + 0.035)
    behind[:, 2] = zp
    off = torch.linalg.norm(behind[:, :2] - tcp[:, :2], dim=1)
    approach = behind.clone()
    approach[:, 2] = torch.where(off > 0.01, torch.full_like(off, zc + 0.06), torch.full_like(off, zp))
    rel = p[:, :2] - tcp[:, :2]
    along = (rel * dh).sum(1)
    lat = (rel[:, 0] * dh[:, 1] - rel[:, 1] * dh[:, 0]).abs()
    low = tcp[:, 2] < zc + 0.015
    pushing = short & low & (along > h - 0.005) & (along < h + 0.06) & (lat < 0.015)
    ref = _ref(u)  # target mode: the push target runs ahead at the launch speed
    push_tgt = ref.clone()
    push_tgt[:, :2] = ref[:, :2] + dh * (v_req * 0.05)[:, None]
    push_tgt[:, 2] = zp
    lift = tcp.clone()
    lift[:, :2] = tcp[:, :2] - dh * 0.03
    lift[:, 2] = zc + 0.15
    tgt = torch.where(pushing[:, None], push_tgt, approach)
    step = torch.where(pushing, v_req * 0.05, 0.1 * one)
    gone = ~short & (sp > 0.03)  # sliding to the goal: stay clear
    tgt = torch.where(gone[:, None], lift, tgt)
    step = torch.where(gone, 0.05 * one, step)
    done = (D < 0.03) & (sp < 0.03)
    u._dbg = dict(D=D, short=short.float(), push=pushing.float(), off=off, vreq=v_req, stop=stop)
    tgt = torch.where(done[:, None], lift, tgt)
    return _go(u, ref, tgt, -one, step)


def _pick_place(u, obj, place, carry_z, tcp, one, release_z):
    """One pick-and-place of `obj` to `place` [N, 3] (centre when resting there), Markov: not held -> approach from above, descend, close;
    held, away from the place -> lift to carry_z and move over it; held over it -> lower; held at it (below release_z) -> open.
    Returns target, gripper command."""
    p = obj.pose.p
    n = p.shape[0]
    dev = p.device
    held = u.agent.is_grasping(obj)
    dxy = torch.linalg.norm((p - tcp)[:, :2], dim=1)
    near = torch.linalg.norm(p - tcp, dim=1) < 0.012
    above = p.clone()
    above[:, 2] = p[:, 2] + 0.06
    tgt = torch.where((dxy < 0.012)[:, None], p, above)
    grip = torch.where(near, -one, one)
    off = torch.linalg.norm((place - p)[:, :2], dim=1)
    carry = place.clone()
    carry[:, 2] = carry_z
    lift = tcp.clone()
    lift[:, 2] = carry_z
    lower = place.clone()
    held_tgt = torch.where((off > 0.01)[:, None], torch.where((tcp[:, 2] < carry_z - 0.02)[:, None] & (off > 0.03)[:, None], lift, carry), lower)
    tgt = torch.where(held[:, None], held_tgt, tgt)
    grip = torch.where(held, -one, grip)
    grip = torch.where(held & (off < 0.01) & (p[:, 2] < release_z), one, grip)
    return tgt, grip


def stack_pyramid(u):
    """StackPyramid-v1 (ManiSkill). Success: A next to B (centres within
    6.2 cm), C above both (within 6.2 cm of each, higher by > 2 cm), all static and released. Markov:
      A not next to B (or A not resting on the table): pick A and put it 5.2 cm from B on A's own side;
      else C not on top: pick C and put it on the midpoint of A and B, 6 cm up;
      else: lift the hand away."""
    A, B, C = u.cubeA.pose.p, u.cubeB.pose.p, u.cubeC.pose.p
    tcp = u.agent.tcp.pose.p
    n = A.shape[0]
    dev = A.device
    one = torch.ones(n, device=dev)
    h = 0.02
    ab = A[:, :2] - B[:, :2]
    dab = torch.linalg.norm(ab, dim=1)
    a_ok = (dab <= 0.058) & (dab >= 0.042) & (A[:, 2] < h + 0.005) & ~u.agent.is_grasping(u.cubeA)
    a_place = B.clone()
    a_place[:, :2] = B[:, :2] + ab / dab.clamp(min=1e-6)[:, None] * 0.052
    a_place[:, 2] = h + 0.002
    tA, gA = _pick_place(u, u.cubeA, a_place, 0.08, tcp, one, h + 0.006)
    M = 0.5 * (A + B)
    M[:, 2] = 3 * h + 0.003
    c_ok = (torch.linalg.norm((C - M)[:, :2], dim=1) < 0.02) & (C[:, 2] > 2 * h + 0.012) & ~u.agent.is_grasping(u.cubeC)
    tC, gC = _pick_place(u, u.cubeC, M, 0.12, tcp, one, 3 * h + 0.008)
    up = tcp.clone()
    up[:, 2] = 0.15
    tgt = torch.where(a_ok[:, None], torch.where(c_ok[:, None], up, tC), tA)
    grip = torch.where(a_ok, torch.where(c_ok, one, gC), gA)
    step = 0.05 * one
    u._dbg = dict(a_ok=a_ok.float(), c_ok=c_ok.float(), dab=dab)
    return _go(u, tcp, tgt, grip, step)


def draw_triangle(u):
    """DrawTriangle-v1 (ManiSkill, panda_stick). A dot is drawn wherever the tip is below 0.028 m; success = every one of the 153
    reference points along the three edges has a dot within 2.5 cm and no dot is farther than 2.5 cm from the triangle. Markov: take the edge the
    tip is nearest to (the next edge once within 1.2 cm of its end vertex); within 1 cm of the path: press down (0.02 m) and move 2 cm ahead along that
    edge; otherwise lift (0.06 m) and go to the nearest point of the path. From any start point this goes round the whole triangle and keeps going."""
    V = u.vertices.float()[:, :, :2]
    tcp = u.agent.tcp.pose.p
    n = tcp.shape[0]
    dev = tcp.device
    one = torch.ones(n, device=dev)
    ar = torch.arange(n, device=dev)
    p = tcp[:, :2]
    a = V
    b = V[:, [1, 2, 0], :]
    ab = b - a
    t = (((p[:, None] - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-9)).clamp(0.0, 1.0)
    proj = a + t[..., None] * ab
    d = torch.linalg.norm(p[:, None] - proj, dim=-1)
    i = d.argmin(1)
    near_end = torch.linalg.norm(p - b[ar, i], dim=1) < 0.012
    i = torch.where(near_end, (i + 1) % 3, i)
    dmin = d.min(1).values
    e_dir = ab[ar, i] / torch.linalg.norm(ab[ar, i], dim=1, keepdim=True).clamp(min=1e-9)
    base = torch.where(near_end[:, None], a[ar, i], proj[ar, i])
    rem = torch.linalg.norm(b[ar, i] - base, dim=1)
    ahead = base + e_dir * torch.clamp(rem, max=0.02)[:, None]
    on = dmin < 0.01
    tgt = tcp.clone()
    tgt[:, :2] = torch.where(on[:, None], ahead, proj[ar, d.argmin(1)])
    low = torch.linalg.norm(tgt[:, :2] - p, dim=1) < 0.03
    tgt[:, 2] = torch.where(on | (low & (dmin < 0.015)), torch.full((n,), 0.02, device=dev), torch.full((n,), 0.06, device=dev))
    u._dbg = dict(edge=i.float(), dmin=dmin, on=on.float())
    return _go(u, tcp, tgt, one, 0.05 * one)


def _quat_axis(q, axis):
    """World direction of a body axis (0 = x, 1 = y, 2 = z) for unit quaternions q [N, 4] (w, x, y, z)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    if axis == 0:
        return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], 1)
    if axis == 1:
        return torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], 1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], 1)


def ring_on_post(u):
    """KMN-Dyn-RingOnPost-v1. Markov:
      ring not held (and not done): grasp the bar whose across direction is nearest the fingers' closing axis (the ring's +-y bars: the closing axis is about
      world y, the ring's yaw is within +-45 deg), approach from above, descend to the bar, close;
      held, ring centre not over the post (> 4 mm): first lift until the ring is 3 cm above the post top, then carry it so that the ring centre (not the hand)
      is over the post axis (the hand keeps the grasp offset);
      held and over the post: lower; once the ring centre is less than 3 cm above the base plate: open;
      ring around the post and down, released: lift the hand away."""
    rp, tcp = u.ring.pose.p, u.agent.tcp.pose.p
    n = rp.shape[0]
    dev = rp.device
    one = torch.ones(n, device=dev)
    A, w, th = float(u.ring_outer), float(u.ring_bar), float(u.ring_th)
    plate, post_h, post_r = float(u.plate_th), float(u.post_h), float(u.post_r)
    pp = u.post_pos
    grasped = u.agent.is_grasping(u.ring)
    ey = _quat_axis(u.ring.pose.q, 1)
    s = torch.where((ey[:, 1:2] >= 0), one[:, None], -one[:, None])  # the +y or -y bar: the one whose offset points toward the robot side (+y)
    gp = rp + s * ey * (A - w)
    # (trace) the finger tips reach the table at a tool point height of about 2 cm, and the 1.2 cm bar lies flat: grasp at 2.2 cm, the pads straddle it
    gp[:, 2] = torch.clamp(gp[:, 2], min=0.022)
    dxy_g = torch.linalg.norm((gp - tcp)[:, :2], dim=1)
    near = (dxy_g < 0.008) & (torch.abs(gp[:, 2] - tcp[:, 2]) < 0.008)
    above = gp.clone()
    above[:, 2] = gp[:, 2] + 0.05
    tgt = torch.where((dxy_g < 0.006)[:, None], gp, above)
    grip = torch.where(near, -one, one)
    # held
    off = tcp - rp  # the grasp offset
    dxy = torch.linalg.norm((rp - pp)[:, :2], dim=1)
    carry_z = plate + post_h + th + 0.03
    lift = tcp.clone()
    lift[:, 2] = carry_z + off[:, 2]
    over = tcp.clone()
    over[:, :2] = pp[:, :2] + off[:, :2]
    over[:, 2] = carry_z + off[:, 2]
    down = over.clone()
    down[:, 2] = plate + th + 0.002 + off[:, 2]
    low_ring = rp[:, 2] < plate + post_h + th + 0.02
    held_tgt = torch.where((dxy > 0.004)[:, None], torch.where((low_ring & (dxy > 0.012))[:, None], lift, over), down)
    tgt = torch.where(grasped[:, None], held_tgt, tgt)
    grip = torch.where(grasped, -one, grip)
    release = grasped & (dxy < 0.006) & (rp[:, 2] < plate + 0.03)
    grip = torch.where(release, one, grip)
    hole = A - 2 * w
    done = ~grasped & (dxy < hole - post_r - 0.002) & (rp[:, 2] < plate + 0.04)
    up = tcp.clone()
    up[:, 2] = carry_z + 0.05
    tgt = torch.where(done[:, None], up, tgt)
    grip = torch.where(done, one, grip)
    step = torch.where(grasped, 0.03 * one, 0.06 * one)
    u._dbg = dict(grasped=grasped.float(), dxy=dxy, ringz=rp[:, 2], done=done.float())
    return _go(u, tcp, tgt, grip, step)


EXPERTS = {
    "KMN-Dyn-RingOnPost-v1": ring_on_post,
    "DrawTriangle-v1": draw_triangle,
    "StackPyramid-v1": stack_pyramid,
    "KMN-Dyn-SlidePuck-v1": slide_puck,
    "KMN-Dyn-BounceBall-v1": bounce_ball,
    "KMN-Dyn-RedirectSlidingPuck-v1": redirect_sliding_puck,
    "KMN-Dyn-KeepBallInZone-v1": keep_ball_in_zone,
    "KMN-Dyn-TossBall-v1": make_thrower(_bin_xy, _bin_z),  # calibration only (TossBall has enough PPO teachers)
    "KMN-Dyn-TossMovingBin-v1": make_thrower(_moving_bin_xy, _bin_z),
    "KMN-Dyn-ShootHoop-v1": make_thrower(_bin_xy, _hoop_z, angle_deg=50.0),
    "KMN-Dyn-ThrowOverWall-v1": make_thrower(_bin_xy, _bin_z, angle_deg=60.0, wall_fn=_wall),
}

# control mode each expert acts in (the DAgger student and the PPO teacher use the same); default pd_ee_delta_pos
EXPERT_CONTROL = {e: "pd_ee_target_delta_pos" for e in ("KMN-Dyn-TossBall-v1", "KMN-Dyn-TossMovingBin-v1", "KMN-Dyn-ShootHoop-v1", "KMN-Dyn-ThrowOverWall-v1",
                                                   "KMN-Dyn-SlidePuck-v1")}


def control_mode(env_id):
    return EXPERT_CONTROL.get(env_id, "pd_ee_delta_pos")


import math

import torch



# ------------------------------------------------------------------------------------------------------------------- experts for the
# types that had no qualified teacher (articulated drawer / sliding door / cart, tiles, ring off the post, two balls, falling ball). Own designs.
# Pose experts act in pd_ee_delta_pose (EXPERT_CONTROL): the gripper's yaw has to follow the tile, the rest keeps the gripper pointing down.
ROT_SIGN = -1.0  # (check) ManiSkill's PDEEPoseController multiplies the normalised rotation by rot_lower (-0.1): +1 turns by -0.1 rad


def _wrap_half(a):
    """An angle modulo pi, into [-pi/2, pi/2) (the two fingers are symmetric)."""
    return torch.remainder(a + math.pi / 2, math.pi) - math.pi / 2


def _yaw_of(q, axis=0):
    v = _quat_axis(q, axis)
    return torch.atan2(v[:, 1], v[:, 0])


def _pose_action(u, delta_world, grip, dyaw, max_step=0.1):
    """pd_ee_delta_pose action: world-frame displacement of the tool point (clipped to max_step per control step), a turn about the world z axis by dyaw
    (rad, at most 0.1 per step) and a tilt correction that keeps the tool z axis pointing straight down."""
    n = torch.linalg.norm(delta_world, dim=1, keepdim=True).clamp(min=1e-9)
    d = delta_world * torch.clamp(max_step / n, max=1.0)
    qb = u.agent.robot.pose.q
    if qb.shape[0] != d.shape[0]:
        qb = qb.expand(d.shape[0], 4)
    a = torch.clamp(_qinv_rot(qb, d) / 0.1, -1.0, 1.0)
    z = _quat_axis(u.agent.tcp.pose.q, 2)
    down = torch.zeros_like(z)
    down[:, 2] = -1.0
    rot = torch.cross(z, down, dim=1)
    rot[:, 2] = dyaw
    r = ROT_SIGN * _qinv_rot(qb, rot) / 0.1
    rn = torch.linalg.norm(r, dim=1, keepdim=True).clamp(min=1e-9)
    r = r * torch.clamp(1.0 / rn, max=1.0)
    return torch.cat([a, r, grip[:, None]], 1)


def _go_pose(u, tcp, tgt, grip, step, dyaw):
    d = tgt - tcp
    dn = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
    d = d * torch.clamp(step[:, None] / dn, max=1.0)
    return _pose_action(u, d, grip, dyaw)


def _finger(u):
    """Opening of one finger (m, 0 closed .. 0.04 open), from the robot's joint positions (in the observation)."""
    return u.agent.robot.get_qpos()[:, -1]


def _handle_mover(u, hp, hp_goal, half_w, zoff=0.0):
    """Grasp a handle at hp [N, 3] (fingers closing along world y across its half width half_w) and move it to hp_goal; Markov:
      tool point within 8 mm of the grasp point: close; closed on it (finger < half_w + 4 mm): move the handle toward hp_goal (the step shrinks near the
      goal: half the remaining error, 2.5 cm at most), and hold it there;
      within 1 cm horizontally: descend to the grasp point, open; otherwise: 6 cm above it, open."""
    tcp = u.agent.tcp.pose.p
    n = tcp.shape[0]
    dev = tcp.device
    one = torch.ones(n, device=dev)
    gp = hp.clone()
    gp[:, 2] += zoff
    rel = gp - tcp
    dxy = torch.linalg.norm(rel[:, :2], dim=1)
    at = (dxy < 0.008) & (rel[:, 2].abs() < 0.008)
    fw = _finger(u)
    held = at & (fw < half_w + 0.004)
    above = gp.clone()
    above[:, 2] += 0.06
    tgt = torch.where((dxy < 0.01)[:, None], gp, above)
    err = hp_goal - hp
    move = tcp + err
    tgt = torch.where(held[:, None], move, tgt)
    en = torch.linalg.norm(err, dim=1)
    step = torch.where(held, torch.clamp(0.5 * en, max=0.025), 0.06 * one)
    grip = torch.where(at, -one, one)
    u._dbg = dict(at=at.float(), held=held.float(), fw=fw, err=en)
    return _go(u, tcp, tgt, grip, step)


def move_drawer(u):
    """KMN-Dyn-MoveDrawer-v1 (and Open/CloseDrawer): grasp the red handle from above (the fingers straddle its 2.4 cm width) and slide the drawer to the
    target opening (the handle moves along -x with the opening q: goal = handle + (q - target) along x)."""
    q = u.drawer_art.qpos[:, 0]
    hp = u._handle_pos()
    goal = hp.clone()
    goal[:, 0] += q - u.target
    return _handle_mover(u, hp, goal, 0.012)


def move_sliding_door(u):
    """KMN-Dyn-MoveSlidingDoor-v1 (and SlidingDoor): grasp the red handle bar from above (1.6 cm wide across y) and slide the panel to the target (the
    handle moves along -y with q). (trace) The palm sat on the panel's top edge at a tool point height of 9 cm (panel top 13 cm): grasp the upper
    part of the handle with the tool point at 9.25 cm."""
    q = u.sdoor_art.qpos[:, 0]
    hp = u._handle_pos()
    goal = hp.clone()
    goal[:, 1] += q - u.target
    return _handle_mover(u, hp, goal, 0.008, zoff=0.022)


def stop_cart(u):
    """KMN-Dyn-StopCart-v1. Grasp the gliding cart from above (fingers before and behind it along the rail, the tool point 0.75 cm above the cart centre so
    the finger tips stay clear of the rail) and hold it at the mark: Markov, as _handle_mover with the grasp point 0.1 s ahead of the moving cart."""
    q, qd = u.cart_rail.qpos[:, 0], u.cart_rail.qvel[:, 0]
    kp = u.cart.pose.p
    tcp = u.agent.tcp.pose.p
    n = tcp.shape[0]
    dev = tcp.device
    one = torch.ones(n, device=dev)
    gp = kp.clone()
    gp[:, 2] += 0.0075
    rel = gp - tcp
    dxy = torch.linalg.norm(rel[:, :2], dim=1)
    at = (dxy < 0.01) & (rel[:, 2].abs() < 0.008)
    fw = _finger(u)
    held = at & (fw < 0.024)
    lead = gp.clone()
    lead[:, 1] += qd * 0.1
    above = lead.clone()
    above[:, 2] += 0.05
    tgt = torch.where((torch.linalg.norm((lead - tcp)[:, :2], dim=1) < 0.012)[:, None], lead, above)
    err = torch.zeros_like(tcp)
    err[:, 1] = u.target - q
    tgt = torch.where(held[:, None], tcp + err, tgt)
    step = torch.where(held, torch.clamp(0.5 * err[:, 1].abs(), max=0.02), 0.06 * one)
    grip = torch.where(at, -one, one)
    u._dbg = dict(at=at.float(), held=held.float(), fw=fw, err=err[:, 1], qd=qd)
    return _go(u, tcp, tgt, grip, step)


# ----------------------------------------------------------------------------------------------------------------------------------- tiles (pose control)
def _tile_place(u, place_xy, place_z, lift_z, yaw_goal=None, grasp_dz=None, pre_grip=1.0):
    """Pick the upright tile and stand it down at place_xy [N, 2] with its centre at place_z (resting height), passing at lift_z (tile centre) on the way;
    yaw_goal [N] = the tile's long axis direction wanted at the place (mod pi), None = any. Markov:
      not held: turn the gripper so that the fingers close across the tile (along its local y), come down from 5 cm above the grasp point (grasp_dz above
      the tile centre) once over it and turned (within 0.08 rad), close within 5 mm;
      held, not over the place (> 4 mm): first up to lift_z (if lower than 1 cm below it and more than 2 cm off), then over the place, turning the tile to
      yaw_goal; held over it: lower; held down (centre < place_z + 4 mm) and over it: open;
      not held, the tile standing at the place: open fully, then up 8 cm."""
    tile = u.tile
    tp, tq = tile.pose.p, tile.pose.q
    tcp = u.agent.tcp.pose.p
    n = tcp.shape[0]
    dev = tcp.device
    one = torch.ones(n, device=dev)
    hh = float(u.tile_half_h)
    gdz = 0.6 * hh if grasp_dz is None else grasp_dz
    held = u.agent.is_grasping(tile)
    psi = _yaw_of(tq, 0)  # tile long axis
    phi = _yaw_of(u.agent.tcp.pose.q, 1)  # finger closing axis
    e_grasp = _wrap_half(psi + math.pi / 2 - phi)
    gp = tp.clone()
    gp[:, 2] += gdz
    rel = gp - tcp
    dxy = torch.linalg.norm(rel[:, :2], dim=1)
    near = (dxy < 0.005) & (rel[:, 2].abs() < 0.008)
    above = gp.clone()
    above[:, 2] += 0.05
    ok_turn = e_grasp.abs() < 0.08
    tgt = torch.where(((dxy < 0.008) & ok_turn)[:, None], gp, above)
    grip = torch.where(near, -one, pre_grip * one)
    dyaw = e_grasp
    # held
    off = torch.linalg.norm(place_xy - tp[:, :2], dim=1)
    if yaw_goal is None:
        e_place = torch.zeros(n, device=dev)
    else:
        e_place = _wrap_half(yaw_goal - psi)
    over = torch.zeros_like(tcp)
    over[:, :2] = tcp[:, :2] + (place_xy - tp[:, :2])
    over[:, 2] = tcp[:, 2] + (lift_z - tp[:, 2])
    low = tp[:, 2] < lift_z - 0.01
    up = tcp.clone()
    up[:, 2] = tcp[:, 2] + (lift_z - tp[:, 2])
    lower = over.clone()
    lower[:, 2] = tcp[:, 2] + (place_z - tp[:, 2])
    aligned = e_place.abs() < 0.05
    h_tgt = torch.where((off > 0.004)[:, None] | ~aligned[:, None], torch.where((low & (off > 0.02))[:, None], up, over), lower)
    tgt = torch.where(held[:, None], h_tgt, tgt)
    dyaw = torch.where(held, e_place, dyaw)
    release = held & (off < 0.006) & (tp[:, 2] < place_z + 0.004)
    grip = torch.where(held, -one, grip)
    grip = torch.where(release, one, grip)
    # done
    ez = _quat_axis(tq, 2)
    standing = (ez[:, 2] > 0.97) & (tp[:, 2] < place_z + 0.006) & (off < 0.012)
    done = ~held & standing
    fw = _finger(u)
    away = tcp.clone()
    away[:, 2] = torch.where(fw > 0.035, tcp[:, 2] + 0.08, tcp[:, 2])
    tgt = torch.where(done[:, None], away, tgt)
    grip = torch.where(done, one, grip)
    dyaw = torch.where(done, torch.zeros_like(dyaw), dyaw)
    step = torch.where(held, 0.03 * one, 0.05 * one)
    step = torch.where(held & (off < 0.02), torch.clamp(0.6 * off, 0.004, 0.03), step)
    u._dbg = dict(held=held.float(), eg=e_grasp, ep=e_place, off=off, tz=tp[:, 2], done=done.float(), fw=fw)
    return _go_pose(u, tcp, tgt, grip, step, dyaw.clamp(-0.1, 0.1))


def tile_to_mark(u):
    """KMN-Dyn-TileToMark-v1: carry the tile 1.5 cm up and stand it on the mark (no yaw needed)."""
    hh = float(u.tile_half_h)
    return _tile_place(u, u.mark_pos[:, :2], hh + 0.001, hh + 0.02)


def insert_tile_in_slot(u):
    """KMN-Dyn-InsertTileInSlot-v1: pick the tile, turn its long axis to the slot direction, bring it over the slot with its bottom 1.5 cm above the walls,
    lower it in all the way, open."""
    hh = float(u.tile_half_h)
    wall_top = 2 * float(u.wall_half[2])
    return _tile_place(u, u.slot_pos[:, :2], hh + 0.001, wall_top + hh + 0.015, yaw_goal=u.slot_yaw)


_FORK_EXPERTS_1115 = {
    "KMN-Dyn-MoveDrawer-v1": move_drawer,
    "KMN-Dyn-MoveSlidingDoor-v1": move_sliding_door,
    "KMN-Dyn-StopCart-v1": stop_cart,
    "KMN-Dyn-TileToMark-v1": tile_to_mark,
    "KMN-Dyn-InsertTileInSlot-v1": insert_tile_in_slot,
}
EXPERTS.update(_FORK_EXPERTS_1115)
EXPERT_CONTROL.update({e: "pd_ee_delta_pose" for e in ("KMN-Dyn-TileToMark-v1", "KMN-Dyn-InsertTileInSlot-v1")})


def _pose_action_rot(u, d, grip, rot_world):
    """pd_ee_delta_pose action for a world-frame displacement d (already limited) and a world-frame rotation vector rot_world (at most 0.1 rad per step)."""
    qb = u.agent.robot.pose.q
    if qb.shape[0] != d.shape[0]:
        qb = qb.expand(d.shape[0], 4)
    a = torch.clamp(_qinv_rot(qb, d) / 0.1, -1.0, 1.0)
    r = ROT_SIGN * _qinv_rot(qb, rot_world) / 0.1
    rn = torch.linalg.norm(r, dim=1, keepdim=True).clamp(min=1e-9)
    r = r * torch.clamp(1.0 / rn, max=1.0)
    return torch.cat([a, r, grip[:, None]], 1)


def _tile_place2(u, place_xy, place_z, lift_z, yaw_goal=None, grasp_dz=None, pre_grip=1.0, away_z=0.15, upright_z=0.0):
    """_tile_place with two changes (trace of TileOutOfSlot): held over the place, the tile goes down at up to 2 cm per step (40 % of the remaining
    height, at least 3 mm), not at the horizontal approach speed (4 mm per step took 30 steps); done: the hand goes up to away_z and stays there."""
    tile = u.tile
    tp, tq = tile.pose.p, tile.pose.q
    tcp = u.agent.tcp.pose.p
    n = tcp.shape[0]
    dev = tcp.device
    one = torch.ones(n, device=dev)
    hh = float(u.tile_half_h)
    gdz = 0.6 * hh if grasp_dz is None else grasp_dz
    held = u.agent.is_grasping(tile)
    psi = _yaw_of(tq, 0)
    phi = _yaw_of(u.agent.tcp.pose.q, 1)
    e_grasp = _wrap_half(psi + math.pi / 2 - phi)
    gp = tp.clone()
    gp[:, 2] += gdz
    rel = gp - tcp
    dxy = torch.linalg.norm(rel[:, :2], dim=1)
    near = (dxy < 0.005) & (rel[:, 2].abs() < 0.008)
    above = gp.clone()
    above[:, 2] += 0.05
    ok_turn = e_grasp.abs() < 0.08
    tgt = torch.where(((dxy < 0.008) & ok_turn)[:, None], gp, above)
    grip = torch.where(near, -one, pre_grip * one)
    dyaw = e_grasp
    off = torch.linalg.norm(place_xy - tp[:, :2], dim=1)
    e_place = torch.zeros(n, device=dev) if yaw_goal is None else _wrap_half(yaw_goal - psi)
    over = torch.zeros_like(tcp)
    over[:, :2] = tcp[:, :2] + (place_xy - tp[:, :2])
    over[:, 2] = tcp[:, 2] + (lift_z - tp[:, 2])
    low = tp[:, 2] < lift_z - 0.01
    up = tcp.clone()
    up[:, 2] = tcp[:, 2] + (lift_z - tp[:, 2])
    lower = over.clone()
    lower[:, 2] = tcp[:, 2] + (place_z - tp[:, 2])
    aligned = e_place.abs() < 0.05
    lowering = (off <= 0.004) & aligned
    h_tgt = torch.where(~lowering[:, None], torch.where((low & (off > 0.02))[:, None], up, over), lower)
    tgt = torch.where(held[:, None], h_tgt, tgt)
    dyaw = torch.where(held, e_place, dyaw)
    ez = _quat_axis(tq, 2)
    release = held & (off < 0.006) & (tp[:, 2] < place_z + 0.003) & (ez[:, 2] > 0.996)
    grip = torch.where(held, -one, grip)
    grip = torch.where(release, one, grip)
    standing = (ez[:, 2] > 0.97) & (tp[:, 2] < place_z + 0.006) & (off < 0.012)
    done = ~held & standing
    fw = _finger(u)
    away = tcp.clone()
    away[:, 2] = torch.where(fw > 0.035, torch.full_like(fw, away_z), tcp[:, 2])
    tgt = torch.where(done[:, None], away, tgt)
    grip = torch.where(done, one, grip)
    dyaw = torch.where(done, torch.zeros_like(dyaw), dyaw)
    step = torch.where(held, 0.03 * one, 0.05 * one)
    step = torch.where(held & (off < 0.02), torch.clamp(0.6 * off, 0.004, 0.03), step)
    step = torch.where(held & lowering, torch.clamp(0.4 * (tp[:, 2] - place_z), 0.003, 0.02), step)
    # tilt: held, the hand turns so that the tile stands upright (it pivots in a grasp on its top edge, trace: 7 deg, it fell over when let go);
    # otherwise the gripper is kept pointing down
    zt = _quat_axis(u.agent.tcp.pose.q, 2)
    dn = torch.zeros_like(zt)
    dn[:, 2] = -1.0
    upv = -dn
    upr = torch.cross(ez, upv, dim=1)
    upr = upr * torch.clamp(0.05 / torch.linalg.norm(upr, dim=1, keepdim=True).clamp(min=1e-9), max=1.0)
    fix = held
    if upright_z > 0:  # not while the tile is still between the walls (trace: turning the hand there tore the grasp off)
        along, across = u._in_slot_frame()
        in_slot = (across.abs() < 0.012) & (along.abs() < float(u.wall_half[0]) + 0.01) & (tp[:, 2] < upright_z)
        fix = held & ~in_slot
    rot = torch.where(fix[:, None], upr, torch.cross(zt, dn, dim=1))
    rot[:, 2] = dyaw.clamp(-0.1, 0.1)
    still = done & (tcp[:, 2] < tp[:, 2] + hh + 0.03)  # just let go: no turning near the tile (trace: levelling the hand there knocked it over)
    rot = torch.where(still[:, None], torch.zeros_like(rot), rot)
    u._dbg = dict(held=held.float(), eg=e_grasp, ep=e_place, off=off, tz=tp[:, 2], done=done.float(), fw=fw, tilt=ez[:, 2])
    d = tgt - tcp
    dnn = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
    d = d * torch.clamp(step[:, None] / dnn, max=1.0)
    return _pose_action_rot(u, d, grip, rot)


def tile_out_of_slot(u):
    """KMN-Dyn-TileOutOfSlot-v1: only the top 1 cm of the tile is above the 4 cm walls, and open fingers come down outside the walls (trace: they
    closed on the walls' outer faces). So the fingers come down half closed (1.2 cm each, they fit on the wall tops) with the tool point at the tile top
    (the height was chosen by a sweep), close on the tile's top edge, lift it until its bottom is 1.5 cm
    above the walls, carry it to the mark and stand it there."""
    hh = float(u.tile_half_h)
    wall_top = 2 * float(u.wall_half[2])
    return _tile_place2(u, u.mark_pos[:, :2], hh - 0.002, wall_top + hh + 0.015, grasp_dz=hh, pre_grip=-0.12,
                        upright_z=wall_top + hh + 0.005)


EXPERTS["KMN-Dyn-TileOutOfSlot-v1"] = tile_out_of_slot
EXPERT_CONTROL["KMN-Dyn-TileOutOfSlot-v1"] = "pd_ee_delta_pose"


def stop_two_balls(u):
    """KMN-Dyn-StopTwoBalls-v1. Two balls roll through the goal circle on two lanes, in opposite directions, and roll on (off the
    table). Grasp them one after the other while they roll and put each down at rest inside the circle. (From traces: keep_ball_in_zone's grasp never came
    down on a ball rolling at 0.39 m/s; blocking a ball with the still hand bounced it back at 60 % of its speed.) Markov modes:
      a ball held: if it is inside the circle (by 3.5 cm), put it down right there, else carry it 3 cm above the table to 5 cm from the centre on its lane
      side; open 1 cm above the table once it is slower than 0.05 m/s;
      no ball held: grasp an unsettled ball (settled = inside by 2 cm, slower than 0.03 m/s, on the table, not held), the one further along its lane
      (relative to the circle centre) if both are unsettled: the hand aims 0.126 s ahead of the ball (the controller lag at constant speed, so the hand
      moves with it), comes down 3 cm per step once within 8 mm of it horizontally, closes within 1.2 cm (the hand low and more than 3 cm off: up first);
      both settled: hand up to 15 cm, open."""
    tcp = u.agent.tcp.pose.p
    n = tcp.shape[0]
    dev = tcp.device
    one = torch.ones(n, device=dev)
    r = float(u.ball_radius)
    g = u.goal_region.pose.p
    R = float(u.goal_radius)
    P = [u.ball.pose.p, u.ball2.pose.p]
    V = [u.ball.linear_velocity, u.ball2.linear_velocity]
    H = [u.agent.is_grasping(u.ball), u.agent.is_grasping(u.ball2)]
    S = []
    for p, v, h in zip(P, V, H):
        d = torch.linalg.norm(p[:, :2] - g[:, :2], dim=1)
        S.append((d < R - 0.02) & (torch.linalg.norm(v, dim=1) < 0.03) & ~h & (p[:, 2] < r + 0.005))
    held = H[0] | H[1]
    tc = [(P[i][:, 0] - g[:, 0]) * torch.sign(V[i][:, 0]) for i in (0, 1)]  # > 0: past the centre along its motion
    k2 = torch.where(held, H[1], (~S[1]) & (S[0] | (tc[1] > tc[0])))
    p = torch.where(k2[:, None], P[1], P[0])
    v = torch.where(k2[:, None], V[1], V[0])
    # grasp (rolling or at rest)
    pred = p.clone()
    pred[:, :2] = p[:, :2] + v[:, :2] * 0.126
    over = torch.linalg.norm((p - tcp)[:, :2], dim=1)
    near = torch.linalg.norm(p - tcp, dim=1) < 0.012
    t_grasp = pred.clone()
    t_grasp[:, 2] = torch.where(over < 0.008, p[:, 2], p[:, 2] + 0.06)
    # carry / place
    place = g.clone()
    side = torch.sign(p[:, 1] - g[:, 1])
    side = torch.where(side == 0, one, side)
    place[:, 1] = g[:, 1] + side * 0.05
    inside = torch.linalg.norm(p[:, :2] - g[:, :2], dim=1) < R - 0.035
    place[:, :2] = torch.where(inside[:, None], p[:, :2], place[:, :2])
    place[:, 2] = r + 0.008  # (trace) pressed onto the table in the closed fingers, the ball shot out at 0.66 m/s when let go
    off_p = torch.linalg.norm((place - p)[:, :2], dim=1)
    carry = place.clone()
    carry[:, 2] = r + 0.03
    t_carry = torch.where((off_p > 0.008)[:, None], tcp + (carry - p), tcp + (place - p))
    lift_c = tcp.clone()
    lift_c[:, 2] = tcp[:, 2] + (r + 0.03 - p[:, 2])
    t_carry = torch.where(((p[:, 2] < r + 0.02) & (off_p > 0.03))[:, None], lift_c, t_carry)
    release = (off_p < 0.012) & (p[:, 2] < r + 0.012) & (torch.linalg.norm(v, dim=1) < 0.05)
    tgt = torch.where(held[:, None], t_carry, t_grasp)
    grip = torch.where(held, torch.where(release, one, -one), torch.where(near, -one, one))
    done = ~held & S[0] & S[1]
    up = tcp.clone()
    up[:, 2] = 0.15
    tgt = torch.where(done[:, None], up, tgt)
    grip = torch.where(done, one, grip)
    far = torch.linalg.norm((tgt - tcp)[:, :2], dim=1) > 0.03
    low = tcp[:, 2] < r + 0.04
    lift = tcp.clone()
    lift[:, 2] = r + 0.08
    tgt = torch.where((far & low & ~held & ~done & (over > 0.03))[:, None], lift, tgt)
    d = tgt - tcp
    d[:, 2] = d[:, 2].clamp(-0.03, 0.05)
    lim = torch.where(held, 0.03 * one, 0.1 * one)
    dn = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
    d = d * torch.clamp(lim[:, None] / dn, max=1.0)
    u._dbg = dict(k2=k2.float(), held=held.float(), s1=S[0].float(), s2=S[1].float())
    return ee_action(u, d, grip)


EXPERTS["KMN-Dyn-StopTwoBalls-v1"] = stop_two_balls


def redirect_sliding_puck2(u):
    """KMN-Dyn-RedirectSlidingPuck-v1, second expert (trace of redirect_sliding_puck: the puck hitting the waiting hand bounced
    back at the same speed, the hand followed it and pushed it off the plate; success 0.) Grasp the sliding puck instead, as StopTwoBalls' balls: the hand
    aims LEAD s ahead of the puck (the controller lag at constant speed), comes down 3 cm per step once within 8 mm of it horizontally (fingers along the
    sliding direction, 1.5 cm to spare on each side of the 5 cm puck), closes within 1 cm; held: carry it 2 cm above the plate over the goal centre, lower,
    open 5 mm above the plate once the hand is still; done (released, in the goal by 2 cm, at rest): hand up to 15 cm."""
    lead = 0.126
    gdz = 0.002
    p, v, g, tcp = u.ball.pose.p, u.ball.linear_velocity, u.goal_region.pose.p, u.agent.tcp.pose.p
    n = p.shape[0]
    dev = p.device
    one = torch.ones(n, device=dev)
    h = float(u.puck_half_size)
    top = 2 * u.plate_half[2]
    zc = top + 0.4 * h  # resting centre height
    held = u.agent.is_grasping(u.ball)
    pred = p.clone()
    pred[:, :2] = p[:, :2] + v[:, :2] * lead
    gp = p.clone()
    gp[:, 2] = p[:, 2] + gdz
    over = torch.linalg.norm((p - tcp)[:, :2], dim=1)
    near = (over < 0.01) & ((gp - tcp)[:, 2].abs() < 0.008)
    t_grasp = pred.clone()
    t_grasp[:, 2] = torch.where(over < 0.008, gp[:, 2], p[:, 2] + 0.06)
    place = g.clone()
    place[:, 2] = zc + 0.004
    off = torch.linalg.norm((place - p)[:, :2], dim=1)
    carry = place.clone()
    carry[:, 2] = zc + 0.02
    t_carry = torch.where((off > 0.006)[:, None], tcp + (carry - p), tcp + (place - p))
    lift_c = tcp + (torch.cat([p[:, :2], carry[:, 2:3]], 1) - p)
    t_carry = torch.where(((p[:, 2] < zc + 0.012) & (off > 0.03))[:, None], lift_c, t_carry)
    # (trace) a puck squeezed in the fingers reports a velocity of 0.1 m/s while it does not move: the hand's speed decides
    release = held & (off < 0.01) & (p[:, 2] < zc + 0.007) & (torch.linalg.norm(u.agent.tcp.linear_velocity, dim=1) < 0.03)
    tgt = torch.where(held[:, None], t_carry, t_grasp)
    grip = torch.where(held, torch.where(release, one, -one), torch.where(near, -one, one))
    d_goal = torch.linalg.norm((g - p)[:, :2], dim=1)
    done = ~held & (d_goal < float(u.goal_radius) - 0.02) & (torch.linalg.norm(v, dim=1) < 0.03) & (p[:, 2] < zc + 0.003)
    fw = u.agent.robot.get_qpos()[:, -1]
    up = tcp.clone()
    up[:, 2] = torch.where(fw > 0.035, torch.full_like(fw, 0.15), tcp[:, 2])
    tgt = torch.where(done[:, None], up, tgt)
    grip = torch.where(done, one, grip)
    far = torch.linalg.norm((tgt - tcp)[:, :2], dim=1) > 0.03
    low = tcp[:, 2] < zc + 0.04
    lift = tcp.clone()
    lift[:, 2] = zc + 0.07
    tgt = torch.where((far & low & ~held & ~done & (over > 0.03))[:, None], lift, tgt)
    d = tgt - tcp
    d[:, 2] = d[:, 2].clamp(-0.03, 0.05)
    lim = torch.where(held, 0.03 * one, 0.1 * one)
    dn = torch.linalg.norm(d, dim=1, keepdim=True).clamp(min=1e-9)
    d = d * torch.clamp(lim[:, None] / dn, max=1.0)
    u._dbg = dict(held=held.float(), over=over, off=off, done=done.float(), fw=fw)
    return ee_action(u, d, grip)


EXPERTS["KMN-Dyn-RedirectSlidingPuck-v1"] = redirect_sliding_puck2  # replaces redirect_sliding_puck


def make_thrower2(target_fn, zt_fn, angle_deg=30.0, wall_fn=None, lead=0.2, wind_h=0.10, wind_back=0.20, aim_back=0.05, side_tol=0.07):
    """make_thrower with two fixes from traces: (1) right after the release the ball is still within 1.2 cm of the tool point, and make_thrower's
    grasp mode closed the fingers on it again (now: a ball that is not held and is off the table or faster than 0.3 m/s is in flight, whatever its distance);
    (2) the ball leaves faster than the prediction at the release step (the hand still accelerates while the fingers open), so the release comes `lead`
    (0.2 m) before the predicted landing reaches the aim point, and sideways within side_tol (0.07 m). Expert alone (256 envs): TossBall 0.98, TossMovingBin
    0.92 (lead 0.05-0.06: 0). Otherwise make_thrower's description:
    Scripted throw for the TossBall family. target_fn(u, t) -> [N, 2] where the ball should come down (t = time of flight, for moving targets);
    zt_fn(u) -> [N] the height at which it should come down; wall_fn(u) -> (y of the wall, height of its top) or None. Markov modes:
      ball lying on the table, not held: grasp it (approach from above, descend, close);
      held, not on the throw line: carry it to the wind-up point W (between the robot and the target, wind_h above the table), 5 cm per step;
      held, on the line through W toward the target, rising at angle_deg: sweep along it at the full 0.1 m per step;
      held and sweeping, and a ball released now would come down at the target (prediction from the ball's position and velocity, `lead` metres early
      along the throw, clear of the wall): open the gripper;
      ball in the air or resting at the target: keep the hand up and away, gripper open.
    (trace) With pd_ee_delta_pos the hand reached only ~0.7 m/s along the throw (the joint PD lags a goal at most 0.1 m away) and every throw fell
    short, so the throwers run pd_ee_target_delta_pos (EXPERT_CONTROL): the deltas add to the controller's target (_ref), which can run ahead of the hand."""
    import math
    ca, sa = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))

    def expert(u):
        p, v, tcp = u.ball.pose.p, u.ball.linear_velocity, u.agent.tcp.pose.p
        n = p.shape[0]
        dev = p.device
        r = float(u.ball_radius)
        one = torch.ones(n, device=dev)
        grasped = u.agent.is_grasping(u.ball)
        zt = zt_fn(u)
        t_l, land, ok = _landing(p, v, zt)
        T = target_fn(u, t_l)
        T_now = target_fn(u, torch.full((n,), 0.6, device=dev))
        base = u.agent.robot.pose.p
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
        stalled = on_line & (s > 0.3) & (speed_d < 0.2)
        sweep = grasped & on_line & ~stalled
        # release: the prediction has reached the target along the throw (minus `lead`), sideways within 5 cm, the ball moving forward; (trace) the aim
        # point is `aim_back` short of the bin centre (the bin floor is 0.2 m long; the hand could not throw much farther than the near half)
        T = T - dxy * aim_back
        along = ((land - T) * dxy).sum(1)
        side = (land - T)[:, 0] * dxy[:, 1] - (land - T)[:, 1] * dxy[:, 0]
        rel_ok = sweep & ok & (along >= -lead) & (side.abs() < side_tol) & (speed_d > 0.5)
        if wall_fn is not None:
            wy, wtop = wall_fn(u)
            vy = v[:, 1]
            tw = (wy - p[:, 1]) / torch.where(vy.abs() > 1e-3, vy, torch.full_like(vy, -1e-3))
            zw = p[:, 2] + v[:, 2] * tw - 0.5 * G_ACC * tw ** 2
            rel_ok = rel_ok & ((tw < 0) | (zw > wtop + r + 0.02))
        # targets (deltas are taken from the controller's target, _ref)
        ref = _ref(u)
        tgt_g, grip_g, near = _grasp_modes(u, p, v, tcp, n, dev)
        sr = ((ref - W) * d).sum(1)
        sweep_tgt = W + (sr + 0.1)[:, None] * d  # the target runs along the line, 0.1 m per step
        tgt = torch.where(grasped[:, None], W, tgt_g)
        step = torch.where(grasped, 0.05 * one, 0.1 * one)
        tgt = torch.where(sweep[:, None], sweep_tgt, tgt)
        step = torch.where(sweep, 0.1 * one, step)
        grip = torch.where(grasped, -one, grip_g)
        grip = torch.where(rel_ok, one, grip)
        # ball not held and off the table (in flight) or not reachable on the table: hand up and back, gripper open
        # (trace) right after the release the ball is still within 1.2 cm of the tool point: the grasp mode closed the fingers on it again
        flying = ~grasped & ((p[:, 2] > r + 0.02) | (torch.linalg.norm(v, dim=1) > 0.3))
        away = W.clone()
        away[:, 2] = wind_h + 0.1
        tgt = torch.where(flying[:, None], away, tgt)
        grip = torch.where(flying, one, grip)
        step = torch.where(flying, 0.05 * one, step)
        u._dbg = dict(sweep=sweep.float(), rel=rel_ok.float(), s=s, perp=perp, vd=speed_d, land=land, T=T)
        return _go(u, ref, tgt, grip, step)

    return expert




EXPERTS["KMN-Dyn-TossMovingBin-v1"] = make_thrower2(_moving_bin_xy, _bin_z)  # replaces make_thrower

EXPERTS["KMN-Dyn-ShootHoop-v1"] = make_thrower2(_bin_xy, _hoop_z, angle_deg=35.0, lead=0.25)  # replaces make_thrower


def _wall_low(u):
    """ThrowOverWall's wall for make_thrower2's clearance test, 0.32 m lower: the ball leaves faster than the prediction at the release step,
    so the predicted path at the wall is too low; with the real height the release never came (the margin was chosen by a sweep)."""
    y, top = _wall(u)
    return y, top - 0.32


EXPERTS["KMN-Dyn-ThrowOverWall-v1"] = make_thrower2(_bin_xy, _bin_z, angle_deg=40.0, wall_fn=_wall_low, lead=0.3)  # replaces make_thrower


def insert_tile_in_slot2(u):
    """KMN-Dyn-InsertTileInSlot-v1 with _tile_place2 : fast lowering, the hand turns the tile upright while carrying it (not between the
    walls), and the tile is pushed 2 mm into its resting height before the fingers open."""
    hh = float(u.tile_half_h)
    wall_top = 2 * float(u.wall_half[2])
    return _tile_place2(u, u.slot_pos[:, :2], hh - 0.002, wall_top + hh + 0.015, yaw_goal=u.slot_yaw, upright_z=wall_top + hh + 0.005)


EXPERTS["KMN-Dyn-InsertTileInSlot-v1"] = insert_tile_in_slot2  # replaces insert_tile_in_slot


# Per-task expert files, one file per task:
# kmn/dyn_expert_parts/<name>.py defines EXPERTS = {env_id: fn(u) -> action} and optionally CONTROL = {env_id: control mode}. They are loaded
# last and replace the entries above. A file that fails to import is reported on stderr and skipped; the rest still load.
def _load_parts():
    import importlib
    import os
    import sys
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dyn_expert_parts")
    if not os.path.isdir(d):
        return
    for f in sorted(os.listdir(d)):
        if f.endswith(".py") and not f.startswith("_"):
            name = f"kmn.dyn_expert_parts.{f[:-3]}"
            try:
                m = importlib.import_module(name)
            except Exception as e:  # noqa: BLE001
                print(f"dyn_experts: {name} failed to import ({e!r}), skipped", file=sys.stderr, flush=True)
                continue
            EXPERTS.update(getattr(m, "EXPERTS", {}))
            EXPERT_CONTROL.update(getattr(m, "CONTROL", {}))


_load_parts()
