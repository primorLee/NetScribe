"""Camera + joint-state student: one small CNN per camera view (128 x 128 RGB, uint8) with
spatial-softmax keypoints plus a pooled feature, fused with qpos/qvel, predicting the action of the
current step in the task's control mode (kmn.teachers.spec: 7 dims for one Panda or WidowX, 14 for
two Pandas, 6 for SO100).

The student never sees privileged simulator state; the expert that labels its states does. Tasks whose goal
marker is hidden from the cameras give the student the goal position as a task instruction (proprio).

Cameras (default_cams): the task's scene camera plus one wrist camera per arm, all named hand_camera as in
ManiSkill (<robot uid>-<i>-hand_camera on two-robot tasks).
"""

import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F


def agents(u):
    """The env's robot agents in ManiSkill's order: [u.agent], or a MultiAgent's list (two Pandas: left, right)."""
    return list(u.agent.agents) if hasattr(u.agent, "agents") else [u.agent]


def _hand_name(u, i):
    """ManiSkill names a MultiAgent's sensors <robot uid>-<i>-<sensor>; a single robot's have the bare name."""
    return f"{u.agent.agents[i].uid}-{i}-hand_camera" if hasattr(u.agent, "agents") else "hand_camera"


def _wrist_mounts():
    """Sensor-only wrist cameras by the link they ride on: (pose in that link's frame, fov). Each looks along
    the fingers from the arm's side of the gripper, so the fingertips are at the bottom of the image as in
    Panda's (poses picked from rendered candidates).
    panda_hand: the pose of panda_wristcam's camera_link (panda_v3.urdf: panda_hand -> realsense_joint ->
    camera_base_link -> camera_link_joint -> camera_link).
    gripper_link (WidowX 250S; x = approach axis, fingertips at x = 9.4 cm, fingers open along y, -z points to the
    arm): 8 cm off the approach axis on the arm's side, 5 cm along it, looking at a point 15 cm further along it.
    On the other side, or closer to the axis, the gripper bar fills the lower half of the image.
    Fixed_Jaw (SO100; jaws extend along -y and close along x, +z points to the arm): 6 cm off the jaw plane on the
    arm's side, looking down between the jaws. From the other side the wrist motor sits in the image corner."""
    import numpy as np
    import sapien
    from transforms3d.euler import euler2quat

    return {
        "panda_hand": (sapien.Pose([0.035, 0.0, 0.036], euler2quat(0.0, -1.5707, 3.1415, "sxyz"))
                       * sapien.Pose([0.0, 0.02, 0.0115]), np.pi / 2),
        "gripper_link": (_look([0.05, 0.0, -0.08], [0.20, 0.0, 0.02], [0.0, 0.0, -1.0]), np.pi / 2),
        "Fixed_Jaw": (_look([0.0, -0.01, 0.06], [-0.03, -0.11, 0.0], [0.0, 0.0, 1.0]), np.pi / 2),
        # link_6 (WidowX AI, wxai_base.urdf has no camera): the pose of ManiSkill's own widowxai_wristcam camera_link
        # (wxai_follower.urdf: link_6 -> camera_mount_joint -> camera_joint (pitch 20 deg) -> camera_link_joint), camera pose identity there, fov 90 deg
        "link_6": (sapien.Pose([0.012, 0.0, 0.0]) * sapien.Pose([0.02927207801, 0.0, 0.03824951197], euler2quat(0.0, 0.3490658503988659, 0.0, "sxyz"))
                   * sapien.Pose([0.01085, 0.009, 0.021]), np.pi / 2),
    }


def _look(eye, target, up):
    """Camera pose (SAPIEN: x forward, z up) at eye looking at target, in the mount link's frame."""
    import numpy as np
    import sapien
    from transforms3d.quaternions import mat2quat

    eye, target, up = (np.asarray(v, dtype=float) for v in (eye, target, up))
    f = (target - eye) / np.linalg.norm(target - eye)
    left = np.cross(up, f)
    left /= np.linalg.norm(left)
    return sapien.Pose(eye, mat2quat(np.stack([f, left, np.cross(f, left)], axis=1)))


def _add_hand_camera(env_id):
    """Give every arm without a wrist camera a sensor-only one (_wrist_mounts). Switching the plain-panda
    tasks to panda_wristcam instead breaks their experts: its camera adds a 0.56 kg body with a collision box to the hand. A mounted sensor
    changes nothing physical. Arms with their own camera_link (panda_wristcam, e.g. both TwoRobot arms)
    keep their own hand_camera."""
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils.registration import REGISTERED_ENVS

    cls = REGISTERED_ENVS[env_id].cls
    if getattr(cls, "_kmn_hand_camera", False):
        return
    orig = cls._default_sensor_configs
    mounts = _wrist_mounts()

    def configs(self):
        out = orig.fget(self)
        out = list(out) if isinstance(out, (list, tuple)) else [out]
        for i, agent in enumerate(agents(self)):
            links = agent.robot.links_map
            link = next((k for k in mounts if k in links), None)
            if "camera_link" not in links and link is not None:
                pose, fov = mounts[link]
                out.append(CameraConfig(_hand_name(self, i), pose, 128, 128, fov, 0.01, 100, mount=links[link]))
        return out

    cls._default_sensor_configs = property(configs)
    cls._kmn_hand_camera = True


def _allow_rgb_state(env_id):
    """ManiSkill's digital twins (Bridge, SO100) list only rgb+segmentation, for their greenscreen overlay;
    rgb+state renders the same cameras without it (overlay off, as in kmn.bridge_envs and SO100 without an
    overlay image) and adds the flattened state the expert reads."""
    from mani_skill.utils.registration import REGISTERED_ENVS

    cls = REGISTERED_ENVS[env_id].cls
    if "any_textures" not in cls.SUPPORTED_OBS_MODES and "rgb+state" not in cls.SUPPORTED_OBS_MODES:
        cls.SUPPORTED_OBS_MODES = (*cls.SUPPORTED_OBS_MODES, "rgb+state")


def _bridge_intrinsic(img):
    """Bridge's 3rd_view_camera is the dataset's 640 x 480 Logitech C920 (same intrinsics in both scene setups);
    the student's square image keeps its full width (and 80 px more above and below), so nothing the real
    camera sees is cut off."""
    import numpy as np

    k = np.array([[623.588, 0.0, 319.501], [0.0, 623.588, 239.545 + 80.0], [0.0, 0.0, 1.0]])
    k[:2] *= img / 640.0
    return k


def make_vision_env(env_id, num_envs, max_steps, reward_mode, img=128, render_mode=None):
    """GPU physics with GPU-rendered cameras: obs["sensor_data"][cam]["rgb"] for the student and
    the flattened privileged obs["state"] (same layout as obs_mode="state") for the expert, in the task's
    control mode; a multi-robot task's dict action space is flattened as in kmn.gpu_env.make_env.
    The robot is the one the expert was trained with; its wrist camera is panda_wristcam's own
    (PegInsertionSide, PlugCharger, StackCube, TwoRobot* default to it) or a mounted one (_add_hand_camera).
    Needs a GPU Vulkan renderer, not the headless patch."""
    import mani_skill.envs  # noqa: F401

    from kmn.teachers import spec

    if env_id.startswith("KMN-"):
        import kmn.bridge_envs  # noqa: F401  (registers our WidowX digital-twin versions)
    s = spec(env_id)
    _allow_rgb_state(env_id)
    _add_hand_camera(env_id)
    sensors = dict(width=img, height=img)
    if env_id.startswith("KMN-"):
        sensors["3rd_view_camera"] = dict(intrinsic=_bridge_intrinsic(img))
    env = gym.make(env_id, num_envs=num_envs, obs_mode="rgb+state", control_mode=s["control_mode"],
                   sim_backend="physx_cuda", max_episode_steps=max_steps, reward_mode=reward_mode,
                   sensor_configs=sensors, render_mode=render_mode, **s.get("env_kwargs", {}))
    import os

    mid = os.environ.get("KMN_YCB_MODEL")  # same one-fixed-object switch as kmn.gpu_env.make_env (one PPO expert per YCB object, so its vision student must see that object too); takes effect at the next reset(reconfigure=True), which every rollout of scripts/run_vision_dagger.py does
    if mid and env_id == "PickSingleYCB-v1":
        import numpy as np

        env.unwrapped.all_model_ids = np.array([mid])
    if isinstance(env.action_space, gym.spaces.Dict):
        from mani_skill.utils.wrappers.flatten import FlattenActionSpaceWrapper
        env = FlattenActionSpaceWrapper(env)
    return env


def default_cams(env):
    """The student's cameras: the task's scene camera (Bridge: the dataset's 3rd_view_camera, else base_camera)
    plus every arm's wrist camera."""
    u = env.unwrapped
    scene = "3rd_view_camera" if "3rd_view_camera" in u._sensors else "base_camera"
    return [scene] + [_hand_name(u, i) for i in range(len(agents(u)))]


def camera_obs(obs, cams):
    """[N, n_cams, H, W, 3] uint8 from a rgb+state observation."""
    return torch.stack([obs["sensor_data"][c]["rgb"] for c in cams], dim=1)


def proprio(u):
    """Non-image input the student may use: qpos and qvel of the arm and gripper (two robots: qpos of both in
    ManiSkill's robot order, then qvel of both), plus the task's instruction input if its registry entry has one
    (kmn.teachers task_input: the goal of tasks whose goal marker ManiSkill hides from the cameras, e.g. PickCube;
    where to bring the object is part of the task, not object state)."""
    from kmn.teachers import TASKS

    robots = [a.robot for a in agents(u)]
    x = [r.get_qpos() for r in robots] + [r.get_qvel() for r in robots]
    task_input = TASKS.get(getattr(u.spec, "id", None), {}).get("task_input")
    if task_input is not None:
        x.append(task_input(u))
    return torch.cat(x, dim=-1).float()


class SpatialSoftmax(nn.Module):
    """Expected image coordinates of num_kp learned heat maps (2 values each)."""

    def __init__(self, channels, h, w, num_kp):
        super().__init__()
        self.kp = nn.Conv2d(channels, num_kp, 1)
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        self.register_buffer("pos", torch.stack([xs.reshape(-1), ys.reshape(-1)], dim=0))  # [2, H*W]

    def forward(self, f):
        a = F.softmax(self.kp(f).flatten(2), dim=-1)  # [B, K, H*W]
        return torch.einsum("bkn,cn->bkc", a, self.pos).flatten(1)  # [B, 2K]


class ConvEncoder(nn.Module):
    def __init__(self, img=128, num_kp=32, pooled=64):
        super().__init__()

        def block(cin, cout, stride):
            return [nn.Conv2d(cin, cout, 3, stride, 1), nn.GroupNorm(8, cout), nn.ReLU(inplace=True)]

        self.net = nn.Sequential(*block(3, 32, 2), *block(32, 64, 2), *block(64, 128, 2), *block(128, 128, 1))
        s = img // 8
        self.ss = SpatialSoftmax(128, s, s, num_kp)
        self.pool = nn.Linear(128, pooled)
        self.out_dim = 2 * num_kp + pooled

    def forward(self, x):
        f = self.net(x)
        return torch.cat([self.ss(f), self.pool(f.mean((2, 3)))], dim=-1)


def random_shift(x, pad=4):
    """DrQ-style augmentation: each image translated by up to +-pad pixels (edge padding)."""
    n, c, h, w = x.shape
    x = F.pad(x, (pad,) * 4, mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    ar = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=x.device)[:h]
    ys, xs = torch.meshgrid(ar, ar, indexing="ij")
    base = torch.stack([xs, ys], dim=-1)[None].expand(n, h, w, 2)
    shift = torch.randint(0, 2 * pad + 1, (n, 1, 1, 2), device=x.device).float() * 2.0 / (h + 2 * pad)
    return F.grid_sample(x, base + shift, padding_mode="zeros", align_corners=False)


class VisionPolicy(nn.Module):
    def __init__(self, n_cams, prop_dim=18, act_dim=7, img=128, num_kp=32, hidden=512):
        super().__init__()
        self.enc = nn.ModuleList([ConvEncoder(img, num_kp) for _ in range(n_cams)])
        feat = sum(e.out_dim for e in self.enc) + prop_dim
        self.head = nn.Sequential(nn.Linear(feat, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden),
                                  nn.ReLU(inplace=True), nn.Linear(hidden, act_dim))
        self.register_buffer("prop_mean", torch.zeros(prop_dim))
        self.register_buffer("prop_std", torch.ones(prop_dim))

    def forward(self, imgs, prop, augment=False):
        """imgs: [B, n_cams, H, W, 3] uint8; prop: [B, prop_dim]."""
        x = imgs.permute(0, 1, 4, 2, 3).float().div_(255.0).sub_(0.5).div_(0.25)
        feats = []
        for i, enc in enumerate(self.enc):
            xi = x[:, i]
            feats.append(enc(random_shift(xi) if augment else xi))
        feats.append((prop - self.prop_mean) / self.prop_std)
        return self.head(torch.cat(feats, dim=-1))
