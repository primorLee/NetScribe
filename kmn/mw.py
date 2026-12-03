"""Meta-World v3 (50 tasks, each with a scripted expert policy) as the many-task testbed for the network writer.

Policy interface (same idea as the ManiSkill students): camera images + a small proprio / task-parameter vector in, the expert's next
CHUNK actions out. The scripted experts read the full 39-d state (object poses included) and only label; the student sees
  images  CAMERAS rendered at IMG x IMG,
  p       [hand xyz, gripper opening, previous hand xyz, previous gripper opening, goal xyz]  (P_DIM = 11)
where the goal position is the task parameter (it is not drawn in the scene). Run with MUJOCO_GL=egl (set here if unset).
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402

CAMERAS = ("corner2", "topview")
IMG = 96
CHUNK = 4
ACT = 4
P_DIM = 11
ML45_TEST = ("bin-picking-v3", "box-close-v3", "door-lock-v3", "door-unlock-v3", "hand-insert-v3")


def task_names():
    from metaworld.policies import ENV_POLICY_MAP
    return sorted(ENV_POLICY_MAP)


def proprio(obs):
    """[hand xyz, gripper, previous hand xyz, previous gripper, goal xyz] from the 39-d observation(s) [..., 39]."""
    obs = np.asarray(obs)
    return np.concatenate([obs[..., 0:4], obs[..., 18:22], obs[..., 36:39]], axis=-1).astype(np.float32)


def chunk_labels(actions, chunk=CHUNK):
    """[T, A] expert actions along one episode -> [T, chunk * A]: the expert's actions at this and the next chunk-1 steps
    (the last action repeated past the end)."""
    a = np.asarray(actions, dtype=np.float32)
    n = len(a)
    idx = np.minimum(np.arange(n)[:, None] + np.arange(chunk)[None], n - 1)
    return a[idx].reshape(n, chunk * a.shape[1])


class MWEnv:
    """One Meta-World task with image observations. reset() / step() return (images [n_cams, IMG, IMG, 3] uint8, obs39, info)."""

    def __init__(self, name, seed=0, img=IMG, cams=CAMERAS):
        import gymnasium as gym
        import metaworld  # noqa: F401  (registers Meta-World/*)
        import mujoco
        self.name, self.cams, self.img = name, tuple(cams), img
        self.env = gym.make("Meta-World/MT1", env_name=name, seed=seed)
        self.u = self.env.unwrapped
        self.renderer = mujoco.Renderer(self.u.model, height=img, width=img)
        self.gain, self.offset = np.ones(3, np.float32), np.zeros(3, np.float32)  # control miscalibration (kmn/shift.py)

    def set_shift(self, gain, offset):
        """From now on the hand executes gain * a + offset (clipped) instead of the commanded a (xyz)."""
        self.gain, self.offset = np.asarray(gain, np.float32), np.asarray(offset, np.float32)

    def render(self):
        out = []
        for c in self.cams:
            self.renderer.update_scene(self.u.data, camera=c)
            out.append(self.renderer.render().copy())
        return np.stack(out)

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        return self.render(), obs, info

    def step(self, action):
        a = np.array(action, dtype=np.float32)
        a[:3] = np.clip(self.gain * a[:3] + self.offset, -1.0, 1.0)
        obs, _, term, trunc, info = self.env.step(a)
        info = dict(info, terminated=bool(term), truncated=bool(trunc))
        return self.render(), obs, info

    def close(self):
        self.env.close()


def _worker(conn, name, seed, img, cams, expert):
    env = MWEnv(name, seed, img, cams)
    pol = None
    if expert:
        from metaworld.policies import ENV_POLICY_MAP
        pol = ENV_POLICY_MAP[name]()

    def label(obs):  # the scripted expert's action at this state (zeros without an expert)
        return np.clip(pol.get_action(obs), -1.0, 1.0).astype(np.float32) if pol is not None else np.zeros(ACT, np.float32)

    last = None
    while True:
        cmd, data = conn.recv()
        if cmd == "shift":
            env.set_shift(*data)
            conn.send("ok")
            continue
        if cmd == "reset":
            im, obs, _ = env.reset(seed=data)
            last = (im, obs, 0.0, False, label(obs))
        elif cmd == "step":
            if data is not None:  # None: this env is finished, repeat its last reply without stepping
                im, obs, info = env.step(data)
                last = (im, obs, float(info.get("success", 0.0)), bool(info["truncated"] or info["terminated"]), label(obs))
        else:
            env.close()
            conn.send(None)
            return
        conn.send(last)


class VecMW:
    """n copies of one Meta-World task in n processes (rendering included), stepped together.
    reset(seeds) / step(actions [n, ACT], active [n] bool) -> images [n, cams, IMG, IMG, 3], obs [n, 39], success [n], done [n].
    With expert=True the scripted expert's action at the returned state is in self.expert_actions [n, ACT]."""

    def __init__(self, name, n, seed=0, img=IMG, cams=CAMERAS, egl_device=0, expert=False):
        import multiprocessing as mp
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(egl_device)
        ctx = mp.get_context("spawn")
        self.n, self.conns, self.procs, self.expert_actions = n, [], [], None
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, name, seed * 1000 + i, img, tuple(cams), expert), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)

    def _gather(self):
        r = [c.recv() for c in self.conns]
        self.expert_actions = np.stack([x[4] for x in r])
        return np.stack([x[0] for x in r]), np.stack([x[1] for x in r]), np.array([x[2] for x in r]), np.array([x[3] for x in r])

    def set_shifts(self, shifts):
        """shifts: one (gain xyz, offset xyz) per env; applies to the following steps."""
        for c, s in zip(self.conns, shifts):
            c.send(("shift", s))
        for c in self.conns:
            c.recv()

    def reset(self, seeds):
        for c, s in zip(self.conns, seeds):
            c.send(("reset", int(s)))
        return self._gather()

    def step(self, actions, active=None):
        for i, c in enumerate(self.conns):
            c.send(("step", None if active is not None and not active[i] else np.asarray(actions[i], dtype=np.float32)))
        return self._gather()

    def close(self):
        for c in self.conns:
            c.send(("close", None))
        for c in self.conns:
            c.recv()
        for p in self.procs:
            p.join(timeout=5)


def hold_step(hit, t, success, after_success):
    """The "stay after success" rule (as scripts/ms_features.py --after-success for ManiSkill) after the environment step at time t of a demonstration episode:
    returns (hit, stop, drop). hit = the step of the first success (None before it). After the first success the episode goes on for after_success more steps, but only
    while the goal is still held: the first step after which the success flag is lost ends the episode and that step's frame (its action broke the success) is dropped."""
    if hit is None:
        if not success:
            return None, False, False
        hit = t  # the first success: fall through to the stop test (after_success = 0 ends the episode right here)
    elif not success:
        return hit, True, True
    return hit, t >= hit + after_success, False


def collect_task(name, episodes, noise, seed, max_steps=200, after_success=2, img=IMG, clean_every=4, hold=False):
    """Scripted-expert episodes with DART noise on the executed hand motion (every clean_every-th episode is noise free); the labels
    are the clean expert's actions at the visited states. Returns dict(img, p, y, ep, t, src, success).
    hold=True: the after_success steps after the first success are kept only while the success flag stays on (hold_step); the default keeps the original behaviour (two plain
    steps after the first success, the success flag not looked at again)."""
    from metaworld.policies import ENV_POLICY_MAP
    env = MWEnv(name, seed, img)
    pol = ENV_POLICY_MAP[name]()
    rng = np.random.default_rng(seed)
    IM, P, Y, EP, T, SRC, SUCC = [], [], [], [], [], [], []
    for e in range(episodes):
        clean = e % clean_every == 0
        sigma = 0.0 if clean else noise * rng.uniform(0.3, 1.0)
        im, obs, _ = env.reset(seed=int(rng.integers(1 << 30)))
        ims, ps, acts, hit = [], [], [], None
        for t in range(max_steps):
            a = np.clip(pol.get_action(obs), -1.0, 1.0).astype(np.float32)
            ims.append(im)
            ps.append(proprio(obs))
            acts.append(a)
            ex = a.copy()
            ex[:3] = np.clip(ex[:3] + sigma * rng.standard_normal(3), -1.0, 1.0)
            im, obs, info = env.step(ex)
            if hold:
                hit, stop, drop = hold_step(hit, t, info.get("success", 0.0) > 0, after_success)
                if drop:
                    ims.pop(), ps.pop(), acts.pop()
                if stop or info["truncated"] or info["terminated"]:
                    break
                continue
            if info.get("success", 0.0) > 0 and hit is None:
                hit = t
            if hit is not None and t >= hit + after_success:
                break
            if info["truncated"] or info["terminated"]:
                break
        n = len(acts)
        IM.append(np.stack(ims))
        P.append(np.stack(ps))
        Y.append(chunk_labels(acts))
        EP.append(np.full(n, e, dtype=np.int32))
        T.append(np.arange(n, dtype=np.int16))
        SRC.append(np.full(n, 0 if clean else 1, dtype=np.uint8))
        SUCC.append(hit is not None)
    env.close()
    return dict(img=np.concatenate(IM), p=np.concatenate(P), y=np.concatenate(Y).astype(np.float16), ep=np.concatenate(EP),
                t=np.concatenate(T), src=np.concatenate(SRC), success=np.array(SUCC), clean_success=np.array(SUCC)[::clean_every])
