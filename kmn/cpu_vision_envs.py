"""Camera + joint-state versions of the CPU-simulator adapters of kmn/cpu_envs.py, for the visual distillation of the Meta-World and robosuite state experts.

The physics, the expert's observation vector, the reward, the horizon and the success flag are exactly those of the adapters the experts were trained with (the vision classes subclass / copy them and only
add offscreen cameras); every environment returns, next to the expert's privileged state vector (which only labels), what the STUDENT may use:
  images   [n_cams, img, img, 3] uint8
  proprio  Meta-World : [hand xyz, gripper opening, previous hand xyz, previous gripper opening, goal xyz]  (kmn.mw.proprio: the writer testbed's student interface; the goal position is the task
                         parameter, as the goal of PickCube is for the ManiSkill students)
           robosuite  : per robot [joint_pos cos, joint_pos sin, joint_vel, gripper_qpos, gripper_qvel]  (joint state only, no end-effector pose, no object state)
Cameras: Meta-World corner2 + topview (kmn.mw.CAMERAS, 96 x 96); robosuite agentview + robot0_eye_in_hand (128 x 128, flipped upright). MUJOCO_GL=egl; MUJOCO_EGL_DEVICE_ID picks the GPU.

VisionVec: n environments in n / per_worker forked processes (fork BEFORE the parent initialises CUDA), stepped together:
  reset() -> (state [n, obs_dim], images [n, cams, H, W, 3], proprio [n, P])
  step(actions in the benchmark's own range [n, act_dim]) -> (state, images, proprio, reward [n], done [n], success [n])   (an episode that ends is followed by a reset inside the same call, as in
  kmn.cpu_envs; success belongs to the step that was taken)
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import multiprocessing as mp  # noqa: E402

import numpy as np  # noqa: E402

from kmn.cpu_envs import Metaworld, Robosuite, _Base  # noqa: E402

MW_CAMS = ("corner2", "topview")
RS_CAMS = ("agentview", "robot0_eye_in_hand")


class MetaworldVision(Metaworld):
    """kmn.cpu_envs.Metaworld plus rendering of the model's cameras."""

    def __init__(self, task, robot, horizon, controller, seed, img=96, cams=MW_CAMS):
        super().__init__(task, robot, horizon, controller, seed)
        import mujoco

        self.cams, self.img = tuple(cams), img
        self.renderer = mujoco.Renderer(self.env.model, height=img, width=img)
        self.prop_dim = 11

    def views(self, obs):
        ims = []
        for c in self.cams:
            self.renderer.update_scene(self.env.data, camera=c)
            ims.append(self.renderer.render().copy())
        return np.stack(ims), np.concatenate([obs[0:4], obs[18:22], obs[36:39]]).astype(np.float32)

    def skip(self, k):
        """Advance this environment's draw of start positions by k episodes (so that a later process does not repeat an earlier one's episodes)."""
        for _ in range(k):
            self.rng.choice(self.tasks)

    def reset_v(self):
        obs = self.reset()
        return (obs,) + self.views(obs)

    def step_v(self, a):
        obs, r, done, succ, _ = self.step(a)  # (resets itself when the episode ended: obs / views are of the new episode)
        return (obs,) + self.views(obs) + (r, done, succ)


class RobosuiteVision(_Base):
    """The environment of kmn.cpu_envs.Robosuite (same arguments) with offscreen cameras on."""

    def __init__(self, task, robot, horizon, controller, seed, img=128, cams=RS_CAMS):
        import robosuite as suite
        from robosuite.controllers import load_controller_config

        name, kw = task, {}
        if task.startswith("PickPlaceSingle_"):
            name, kw = "PickPlace", dict(single_object_mode=2, object_type=task.split("_")[1].lower())
        self.horizon = horizon or 250
        self.cams, self.img = tuple(cams), img
        self.robots = robot.split("+") if "+" in robot else [robot]
        self.env = suite.make(name, robots=self.robots if len(self.robots) > 1 else self.robots[0], controller_configs=load_controller_config(default_controller=controller), has_renderer=False,
                              has_offscreen_renderer=True, use_camera_obs=True, camera_names=list(self.cams), camera_heights=img, camera_widths=img, use_object_obs=True, reward_shaping=True,
                              control_freq=20, horizon=self.horizon, ignore_done=False, hard_reset=False, **kw)
        lo, hi = self.env.action_spec
        self.action_low, self.action_high = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
        o = self.env.reset()
        self.obs_dim = Robosuite._flat(o).shape[0]
        self.prop_dim = self._prop(o).shape[0]

    def _prop(self, o):
        x = []
        for i in range(len(self.robots)):
            for k in ("joint_pos_cos", "joint_pos_sin", "joint_vel", "gripper_qpos", "gripper_qvel"):
                x.append(np.asarray(o["robot%d_%s" % (i, k)], np.float64).ravel())
        return np.concatenate(x).astype(np.float32)

    def _views(self, o):
        return np.stack([np.ascontiguousarray(o[c + "_image"][::-1]) for c in self.cams]), self._prop(o)  # (robosuite renders upside down)

    def skip(self, k):
        for _ in range(k):
            self.env.reset()

    def reset_v(self):
        o = self.env.reset()
        return (Robosuite._flat(o),) + self._views(o)

    def step_v(self, a):
        o, r, done, _ = self.env.step(a)
        try:
            succ = bool(self.env._check_success())
        except Exception:
            succ = False
        if done:
            o = self.env.reset()
        return (Robosuite._flat(o),) + self._views(o) + (float(r), bool(done), succ)


def make_vision_env(bm, task, robot, horizon, controller, seed=0, img=0, cams=None):
    if bm == "metaworld":
        return MetaworldVision(task, robot, horizon, controller, seed, img or 96, cams or MW_CAMS)
    if bm == "robosuite":
        return RobosuiteVision(task, robot, horizon, controller, seed, img or 128, cams or RS_CAMS)
    raise ValueError("no vision adapter for " + bm)


def _worker(conn, spec, idxs, img, cams):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    envs = [make_vision_env(*spec, seed=i, img=img, cams=cams) for i in idxs]
    conn.send(("ready", envs[0].obs_dim, envs[0].prop_dim, envs[0].horizon, getattr(envs[0], "action_low", None), getattr(envs[0], "action_high", None)))
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            conn.send([e.reset_v() for e in envs])
        elif cmd == "step":
            conn.send([e.step_v(a) for e, a in zip(envs, data)])
        elif cmd == "skip":
            for e in envs:
                e.skip(data)
            conn.send("ok")
        else:
            break


class VisionVec:
    def __init__(self, spec, n, img=0, cams=None, per_worker=2):
        ctx = mp.get_context("fork")
        self.parents, self.procs, self.groups = [], [], []
        for s in range(0, n, per_worker):
            idxs = list(range(s, min(n, s + per_worker)))
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, spec, idxs, img, cams), daemon=True)
            p.start()
            child.close()
            self.parents.append(parent)
            self.procs.append(p)
            self.groups.append(idxs)
        self.n = n
        _, self.obs_dim, self.prop_dim, self.horizon, self.action_low, self.action_high = self.parents[0].recv()
        for p in self.parents[1:]:
            p.recv()

    def reset(self):
        for p in self.parents:
            p.send(("reset", None))
        rows = [r for p in self.parents for r in p.recv()]
        return np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows])

    def step(self, acts):
        for p, idxs in zip(self.parents, self.groups):
            p.send(("step", acts[idxs[0]:idxs[-1] + 1]))
        rows = [r for p in self.parents for r in p.recv()]
        return (np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows]), np.array([r[3] for r in rows], np.float32),
                np.array([r[4] for r in rows]), np.array([r[5] for r in rows]))

    def skip(self, k):
        for p in self.parents:
            p.send(("skip", k))
        for p in self.parents:
            p.recv()

    def close(self):
        for p in self.parents:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
