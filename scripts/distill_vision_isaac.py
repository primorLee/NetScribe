"""Visual distillation of a pure-PPO state expert of Isaac Lab: the DAgger recipe of scripts/distill_vision_ppo.py (ManiSkill) and
scripts/distill_vision_cpu.py (Meta-World, robosuite) on an Isaac Lab arm task. The expert is the rsl-rl checkpoint of scripts/train_state_ppo_isaac.py (runs/<tag>/model_final.pt, an MLP over the
task's privileged "policy" observation); the student (kmn.vision.VisionPolicy: one small CNN per camera with spatial softmax + proprio) sees only
  images   a scene camera (TiledCamera on the environment, looking at the robot and its workspace) and a wrist camera (on the hand link), 128 x 128 RGB
  proprio  the robot's joint positions and velocities (all joints, absolute) + the task's command (Reach: the target end-effector pose; Lift: the goal pose of the object: the goal is a task
           input as it is for ManiSkill's PickCube, the cameras do not show it); Open-Drawer has no command
The environment's own observation (object pose, drawer joint, ...) is read by the expert only, to label every state the student visits (DAgger: round 0 driven by the expert, later rounds by the
student, frames aggregated in a ring buffer that keeps round 0, bf16 MSE with random-shift augmentation). Success is scored exactly as in scripts/train_state_ppo_isaac.py (the same rules and
thresholds: ee_pose_reach, object_goal, drawer_open, evaluated at the end of the episode), for the student alone, --eval-passes episodes per environment; success_once = success_at_end here.
Output (<out> = runs/vision_ppo/<tag>): policy_final.pt, history.json, args.json, eval/ent_hold_s0.jsonl (policy "student", kind "visual_dagger_ppo", bm "isaaclab").
  python scripts/distill_vision_isaac.py --task Isaac-Reach-Franka-v0 --ckpt-dir runs/i_reach_franka --out runs/vision_ppo/i_reach_franka   (Isaac Lab Python environment)
  --probe <png>: only render the cameras (scene camera and six candidate wrist-camera orientations at the hand origin) after a few expert steps and save a montage.
"""

import argparse
import json
import os
import sys
import time

IL = os.environ.get("ISAACLAB_DIR", os.path.join(os.path.expanduser("~"), "IsaacLab"))  # an Isaac Lab source checkout (for its scripts/reinforcement_learning/rsl_rl/cli_args.py)
sys.path.insert(0, os.path.join(IL, "scripts", "reinforcement_learning", "rsl_rl"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from isaaclab.app import AppLauncher  # noqa: E402

import cli_args  # noqa: E402  (Isaac Lab's scripts/reinforcement_learning/rsl_rl/cli_args.py)

parser = argparse.ArgumentParser(description="Visual distillation of an Isaac Lab state expert")
parser.add_argument("--task", required=True)
parser.add_argument("--ckpt-dir", required=True, help="runs/<tag> of scripts/train_state_ppo_isaac.py (model_final.pt)")
parser.add_argument("--out", required=True)
parser.add_argument("--num-envs", type=int, default=64)
parser.add_argument("--rounds", type=int, default=6)
parser.add_argument("--grad-steps0", type=int, default=8000)
parser.add_argument("--grad-steps", type=int, default=3000)
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--lr", type=float, default=3e-4)
parser.add_argument("--img", type=int, default=128)
parser.add_argument("--eval-passes", type=int, default=2)
parser.add_argument("--gpu-data-gb", type=float, default=6.0)
parser.add_argument("--max-frames", type=int, default=60_000)
parser.add_argument("--probe", default="", help="save a montage of the cameras to this png after a few expert steps and exit")
parser.add_argument("--video", default="", help="record one teacher episode (scene + wrist camera) to this mp4 and exit")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--pos-tol", type=float, default=0.03)
parser.add_argument("--rot-tol", type=float, default=0.3)
parser.add_argument("--obj-tol", type=float, default=0.05)
parser.add_argument("--drawer-open", type=float, default=0.2)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
args_cli.headless = True
args_cli.enable_cameras = True
if args_cli.video:
    args_cli.video = os.path.abspath(args_cli.video)
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib.metadata as metadata  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from packaging import version  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402
from isaaclab.utils.math import combine_frame_transforms  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402

from kmn.vision import VisionPolicy  # noqa: E402

installed_version = metadata.version("rsl-rl-lib")

# ----------------------------------------------------------------------------------------------------------------------------------- cameras
# Per task: the hand link that carries the wrist camera, the command the student gets as task input, the scene camera (eye, target; metres, in the environment's frame, the robot base at the origin).
SCENES = {
    "Reach-Franka": dict(hand="panda_hand", cmd="ee_pose", eye=(1.25, 0.0, 0.7), target=(0.35, 0.0, 0.3)),
    "Reach-UR10": dict(hand="ee_link", cmd="ee_pose", eye=(1.6, 0.0, 0.8), target=(0.6, 0.0, 0.35)),
    "Reach-OpenArm": dict(hand="openarm_hand", cmd="ee_pose", eye=(1.0, 0.0, 0.6), target=(0.25, 0.0, 0.3)),
    "Lift-Cube-Franka": dict(hand="panda_hand", cmd="object_pose", eye=(1.2, 0.0, 0.65), target=(0.35, 0.0, 0.25)),
    "Lift-Cube-OpenArm": dict(hand="openarm_hand", cmd="object_pose", eye=(1.0, 0.0, 0.6), target=(0.25, 0.0, 0.25)),
    "Open-Drawer-Franka": dict(hand="panda_hand", cmd=None, eye=(0.4, -1.5, 0.9), target=(0.4, 0.0, 0.35)),
}
# Wrist camera pose in the hand link's frame (ROS convention: x right, y down, z forward): Isaac Lab's own Franka wrist camera (stack_ik_rel_visuomotor_cosmos_env_cfg.py); the other hands are
# set from the probe montages (--probe: six candidate orientations at the hand origin).
FRANKA_WRIST_ISAACLAB = dict(pos=(0.13, 0.0, -0.15), rot=(-0.70614, 0.03701, 0.03701, -0.70614), convention="ros")
# The approach axis of every hand was read from the probes : panda_hand +z (fingers open along y), openarm_hand +z (TCP 9.3 cm along +z, fingers open along y), UR10 ee_link +x (the Reach
# command's pitch = pi / 2 turns +x down; no gripper). Camera = ROS convention (z forward = the approach axis, x right = the finger-opening axis, y down), 10 cm behind the hand origin and 5-6 cm
# displaced towards the top of its image, so that the fingers / the target are in the lower half of the picture.
WRIST = {
    "panda_hand": dict(pos=(0.06, 0.0, -0.10), rot=(0.70711, 0.0, 0.0, 0.70711), convention="ros"),
    "ee_link": dict(pos=(-0.10, 0.0, -0.05), rot=(0.5, 0.5, 0.5, 0.5), convention="ros"),
    "openarm_hand": dict(pos=(0.06, 0.0, -0.10), rot=(0.70711, 0.0, 0.0, 0.70711), convention="ros"),
}
PROBE_ROTS = {"+z": (1.0, 0.0, 0.0, 0.0), "-z": (0.0, 1.0, 0.0, 0.0), "+x": (0.70711, 0.0, 0.70711, 0.0), "-x": (0.70711, 0.0, -0.70711, 0.0), "+y": (0.70711, -0.70711, 0.0, 0.0), "-y": (0.70711, 0.70711, 0.0, 0.0)}


def scene_for(task):
    for k, v in SCENES.items():
        if k in task:
            return v
    raise ValueError("no camera layout for " + task)


def quat_from_rot(R):
    """(w, x, y, z) of a 3 x 3 rotation matrix."""
    t = float(np.trace(R))
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = [0.0] * 4
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return tuple(q)


def look_at_world_quat(eye, target):
    """Orientation (w, x, y, z) of a camera at eye looking at target in Isaac Lab's "world" convention (forward +x, up +z)."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = (target - eye) / np.linalg.norm(target - eye)
    left = np.cross([0.0, 0.0, 1.0], f)
    left /= np.linalg.norm(left)
    up = np.cross(f, left)
    return quat_from_rot(np.stack([f, left, up], axis=1))


def add_cameras(env_cfg, task, img, probe=False):
    sc = scene_for(task)
    pin = sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.05, 10.0))
    common = dict(update_period=0.0, height=img, width=img, data_types=["rgb"], spawn=pin)
    env_cfg.scene.scene_cam = TiledCameraCfg(prim_path="{ENV_REGEX_NS}/scene_cam", offset=TiledCameraCfg.OffsetCfg(pos=sc["eye"], rot=look_at_world_quat(sc["eye"], sc["target"]), convention="world"), **common)
    if probe:
        for name, rot in PROBE_ROTS.items():
            setattr(env_cfg.scene, "probe_" + {"+": "p", "-": "m"}[name[0]] + name[1], TiledCameraCfg(prim_path="{ENV_REGEX_NS}/Robot/%s/probe_%s" % (sc["hand"], name[0] == "+" and "p" + name[1] or "m" + name[1]),
                    offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=rot, convention="ros"), **common))
    w = WRIST[sc["hand"]]  # (in probe mode too: the configured wrist camera is the second column of the montage)
    env_cfg.scene.wrist_cam = TiledCameraCfg(prim_path="{ENV_REGEX_NS}/Robot/%s/wrist_cam" % sc["hand"], offset=TiledCameraCfg.OffsetCfg(pos=w["pos"], rot=w["rot"], convention=w["convention"]), **common)
    return sc


def camera_stack(u, names):
    ims = []
    for n in names:
        rgb = u.scene[n].data.output["rgb"]
        ims.append(rgb[..., :3])
    return torch.stack(ims, dim=1)  # [N, n_cams, H, W, 3] uint8


def student_proprio(u, cmd):
    robot = u.scene["robot"]
    x = [robot.data.joint_pos, robot.data.joint_vel]
    if cmd:
        x.append(u.command_manager.get_command(cmd))
    return torch.cat(x, dim=-1).float()


# ----------------------------------------------------------------------------------------------------------------------------------- success (as scripts/train_state_ppo_isaac.py)
def command_terms(u):
    cm = getattr(u, "command_manager", None)
    if cm is None:
        return {}
    return {name: cm.get_term(name) for name in cm.active_terms}


def snapshot(u, terms):
    snap = {name: {k: v.detach().clone() for k, v in t.metrics.items()} for name, t in terms.items()}
    snap["_object"] = None
    try:
        if "object" in u.scene.keys() and "object_pose" in terms:
            robot, obj = u.scene["robot"], u.scene["object"]
            des_pos_b = u.command_manager.get_command("object_pose")[:, :3]
            des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, des_pos_b)
            snap["_object"] = torch.norm(des_pos_w - obj.data.root_pos_w, dim=1)
    except Exception as e:  # noqa: BLE001
        snap["_object_error"] = str(e)[:100]
    snap["_drawer"] = None
    try:
        if "cabinet" in u.scene.keys():
            cab = u.scene["cabinet"]
            jid = cab.find_joints("drawer_top_joint")[0][0]
            snap["_drawer"] = cab.data.joint_pos[:, jid].clone()
    except Exception as e:  # noqa: BLE001
        snap["_drawer_error"] = str(e)[:100]
    return snap


def success_of(snap, terms, early, a):
    ok_time = ~early
    pose_terms = [nm for nm in terms if "position_error" in snap.get(nm, {})]
    if snap.get("_object") is not None:
        return ok_time & (snap["_object"] < a.obj_tol), "object_goal"
    if snap.get("_drawer") is not None:
        return ok_time & (snap["_drawer"] > a.drawer_open), "drawer_open"
    if pose_terms:
        good = ok_time.clone()
        for nm in pose_terms:
            good &= snap[nm]["position_error"] < a.pos_tol
            if "orientation_error" in snap[nm]:
                good &= snap[nm]["orientation_error"] < a.rot_tol
        return good, "ee_pose_reach"
    return ok_time, "survival"


# ----------------------------------------------------------------------------------------------------------------------------------- data
class Frames:
    """Aggregated (images, proprio, expert action) in a preallocated ring buffer (as scripts/distill_vision_ppo.py): the oldest student frames are overwritten when it is full, round 0's expert
    frames are kept; images live in host memory, mirrored on the GPU while they fit gpu_gb."""

    def __init__(self, dev, gpu_gb, max_frames):
        self.dev, self.gpu_gb, self.cap = dev, gpu_gb, max_frames
        self.imgs = self.props = self.labels = self.gpu_imgs = None
        self.n, self.keep, self.cursor = 0, 0, 0

    def add(self, imgs, props, labels, keep=False):
        if self.imgs is None:
            self.imgs = torch.empty((self.cap,) + imgs.shape[1:], dtype=imgs.dtype)
            self.props = torch.empty((self.cap,) + props.shape[1:], dtype=props.dtype, device=self.dev)
            self.labels = torch.empty((self.cap,) + labels.shape[1:], dtype=labels.dtype, device=self.dev)
        s = 0
        while s < imgs.shape[0]:
            m = min(4096, imgs.shape[0] - s)
            if self.n < self.cap:
                m = min(m, self.cap - self.n)
                pos = torch.arange(self.n, self.n + m)
                self.n += m
            else:
                span = self.cap - self.keep
                pos = self.keep + (self.cursor + torch.arange(m)) % span
                self.cursor = (self.cursor + m) % span
            self.imgs[pos] = imgs[s:s + m]
            self.props[pos.to(self.dev)] = props[s:s + m].to(self.dev)
            self.labels[pos.to(self.dev)] = labels[s:s + m].to(self.dev)
            s += m
        if keep:
            self.keep = self.n
        self.gpu_imgs = None
        torch.cuda.empty_cache()
        if self.n * self.imgs[0].numel() / 1e9 <= self.gpu_gb:
            self.gpu_imgs = self.imgs[:self.n].to(self.dev)

    def __len__(self):
        return self.n

    def batch(self, b):
        idx = torch.randint(0, self.n, (b,), device=self.dev)
        im = self.gpu_imgs[idx] if self.gpu_imgs is not None else self.imgs[idx.cpu()].pin_memory().to(self.dev, non_blocking=True)
        return im, self.props[idx], self.labels[idx]


def train(policy, opt, data, steps, batch, step0, log):
    policy.train()
    t0 = time.time()
    for i in range(steps):
        im, pr, lab = data.batch(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = policy(im, pr, augment=True)
        loss = (pred.float().view_as(lab) - lab).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if i % 1000 == 0 or i == steps - 1:
            log.write(json.dumps(dict(step=step0 + i, loss=round(loss.item(), 6))) + "\n")
            log.flush()
    policy.eval()
    return loss.item(), time.time() - t0


@torch.no_grad()
def collect(env, policy, student, cams, cmd, a, record=True):
    """Full episodes in every environment from reset, driven by the expert (student None) or the student; every visited state is labelled with the expert's action. Returns
    (images, proprio, labels) of every step (if record), the success per environment at the end (as scripts/train_state_ppo_isaac.py) and the criterion's name."""
    u = env.unwrapped
    n, T = u.num_envs, int(u.max_episode_length)
    obs, _ = env.reset()
    terms = command_terms(u)
    early = torch.zeros(n, dtype=torch.bool, device=u.device)
    alive = torch.ones(n, dtype=torch.bool, device=u.device)
    IM, PR, LB = [], [], []
    snap = {}
    for t in range(T):
        ta = policy(obs).float()
        if student is None:
            act = ta
        else:
            im, pr = camera_stack(u, cams), student_proprio(u, cmd)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                act = student(im, pr).float().nan_to_num_()
        if record:
            IM.append(camera_stack(u, cams).cpu())
            PR.append(student_proprio(u, cmd))
            LB.append(ta)
        obs, rew, dones, _ = env.step(act)
        if version.parse(installed_version) >= version.parse("4.0.0"):
            policy.reset(dones)
        early |= u.reset_terminated.bool() & alive
        alive &= ~dones.bool()
        if t == T - 2:  # the step before the last one: the last step resets the environments
            snap = snapshot(u, terms)
    succ, criterion = success_of(snap, terms, early, a)
    if not record:
        return None, succ, criterion
    return (torch.cat(IM), torch.cat(PR), torch.cat(LB)), succ, criterion


def save_png(path, arr):
    try:
        from PIL import Image

        Image.fromarray(arr).save(path)
    except Exception:  # noqa: BLE001
        import cv2

        cv2.imwrite(path, arr[..., ::-1])


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg):
    t_start = time.time()
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)
    env_cfg.seed = args_cli.seed
    agent_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if hasattr(env_cfg, "num_rerenders_on_reset"):
        env_cfg.num_rerenders_on_reset = 2  # the cameras show the new episode right after a reset
    cmds = getattr(env_cfg, "commands", None)  # (Open-Drawer has no command manager: None)
    if cmds is not None:
        for name_c, term_c in list(vars(cmds).items()):  # the commands' debug markers (goal and current end-effector frames) are drawn into the camera images: off; the student gets the command as numbers
            if hasattr(term_c, "debug_vis"):
                term_c.debug_vis = False
    sc = add_cameras(env_cfg, args_cli.task, args_cli.img, probe=bool(args_cli.probe))
    os.makedirs(args_cli.out, exist_ok=True)
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(os.path.join(args_cli.ckpt_dir, "model_final.pt"))
    u = env.unwrapped
    dev = u.device
    policy = runner.get_inference_policy(device=dev)
    act_dim = int(env.num_actions)
    if args_cli.probe:
        obs, _ = env.reset()
        with torch.no_grad():
            for _ in range(30):
                obs, _, dones, _ = env.step(policy(obs).float())
        names = ["scene_cam", "wrist_cam"] + ["probe_" + k[0].replace("+", "p").replace("-", "m") + k[1] for k in PROBE_ROTS]
        rows = []
        for e in (0, 1):
            rows.append(np.concatenate([u.scene[nm].data.output["rgb"][e, ..., :3].cpu().numpy() for nm in names], axis=1))
        save_png(args_cli.probe, np.concatenate(rows, axis=0))
        r = u.scene["robot"]
        names_b = list(r.data.body_names)
        hi = names_b.index(sc["hand"])
        rel = {}
        try:
            from isaaclab.utils import math as mu

            inv = getattr(mu, "quat_apply_inverse", None) or getattr(mu, "quat_rotate_inverse")
            for nm in names_b:
                if "finger" in nm or "hand" in nm or "tcp" in nm or "ee" in nm or "tool" in nm or "flange" in nm:
                    rel[nm] = [round(float(x), 3) for x in inv(r.data.body_quat_w[0, hi:hi + 1], (r.data.body_pos_w[0, names_b.index(nm)] - r.data.body_pos_w[0, hi])[None])[0]]
        except Exception as e:  # noqa: BLE001
            rel = {"error": str(e)[:80]}
        print("PROBE_SAVED", args_cli.probe, "columns: scene_cam, wrist_cam (configured), wrist candidates", list(PROBE_ROTS), "hand", sc["hand"], "envs", u.num_envs, "episode_steps", int(u.max_episode_length),
              "joints", int(r.data.joint_pos.shape[-1]), "bodies", names_b[-12:], "positions relative to the hand frame", rel, flush=True)
        sys.stdout.flush()
        os._exit(0)  # (simulation_app.close() hangs after a probe: the leftover processes kept their GPU memory)
    cams = ["scene_cam", "wrist_cam"]
    T = int(u.max_episode_length)
    cmd = sc["cmd"]
    if args_cli.video:  # one teacher episode as an mp4 (scene + wrist camera side by side), the first environment that succeeds
        import imageio.v2 as imageio

        frames, succ, criterion = collect(env, policy, None, cams, cmd, args_cli)
        im, n = frames[0], int(u.num_envs)
        ok = succ.cpu().numpy()
        e = int(np.argmax(ok)) if ok.any() else 0
        clip = [np.concatenate([im[t * n + e, c].numpy() for c in range(len(cams))], axis=1) for t in range(im.shape[0] // n)]
        imageio.mimsave(args_cli.video, clip, fps=max(1, int(round(1.0 / u.step_dt))), macro_block_size=8)
        rec = dict(env_id=args_cli.task, teacher=os.path.join(args_cli.ckpt_dir, "model_final.pt"), env=e, success=bool(ok[e]), success_rate_of_the_batch=float(ok.mean()), criterion=criterion, steps=len(clip))
        json.dump(rec, open(args_cli.video[:-4] + ".json", "w"))
        print("VIDEO_DONE", json.dumps(rec), flush=True)
        sys.stdout.flush()
        os._exit(0)
    obs, _ = env.reset()
    prop_dim = int(student_proprio(u, cmd).shape[-1])
    cfg = dict(vars(args_cli), env_id=args_cli.task, bm="isaaclab", episode_len=T, cams=cams, prop_dim=prop_dim, act_dim=act_dim, hand=sc["hand"], command=cmd)
    cfg = {k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool, list, type(None)))}
    with open(os.path.join(args_cli.out, "args.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    log = open(os.path.join(args_cli.out, "train_loss.jsonl"), "a")
    torch.manual_seed(args_cli.seed)
    student = VisionPolicy(len(cams), prop_dim=prop_dim, act_dim=act_dim, img=args_cli.img).to(dev)
    opt = torch.optim.Adam(student.parameters(), lr=args_cli.lr)
    data = Frames(dev, args_cli.gpu_data_gb, args_cli.max_frames)
    history, step = [], 0
    for rnd in range(args_cli.rounds + 1):
        t0 = time.time()
        frames, succ, criterion = collect(env, policy, None if rnd == 0 else student, cams, cmd, args_cli)
        im, pr, lab = frames
        if rnd == 0:
            student.prop_mean.copy_(pr.mean(0))
            student.prop_std.copy_(pr.std(0).clamp_min(1e-3))
        data.add(im, pr, lab, keep=rnd == 0)
        del frames, im, pr, lab
        t_collect = time.time() - t0
        n_steps = args_cli.grad_steps0 if rnd == 0 else args_cli.grad_steps
        loss, t_train = train(student, opt, data, n_steps, args_cli.batch, step, log)
        step += n_steps
        rec = dict(round=rnd, rollout_policy="expert" if rnd == 0 else "student", rollout=dict(success=float(succ.float().mean()), criterion=criterion, n=int(succ.numel())), n_frames=len(data),
                   final_loss=loss, t_collect=round(t_collect, 1), t_train=round(t_train, 1), minutes=round((time.time() - t_start) / 60, 1))
        history.append(rec)
        print(json.dumps(rec), flush=True)
        with open(os.path.join(args_cli.out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
    succs = []
    for _ in range(args_cli.eval_passes):  # the student alone, fresh episodes
        _, s, criterion = collect(env, policy, student, cams, cmd, args_cli, record=False)
        succs.append(s)
    first = succs[0]
    allv = torch.cat(succs)
    torch.save(dict(model=student.state_dict(), args=cfg, rounds=args_cli.rounds, cams=cams, act_dim=act_dim, bm="isaaclab", prop_dim=prop_dim, img=args_cli.img), os.path.join(args_cli.out, "policy_final.pt"))
    rate = float(allv.float().mean())
    r = dict(env_id=args_cli.task, bm="isaaclab", robot=None, control_mode=None, object=None, overrides=[], teacher=os.path.join(args_cli.ckpt_dir, "model_final.pt"), policy="student", condition="nominal",
             seed=args_cli.seed, n=int(allv.numel()), success_once=rate, success_at_end=rate, success_once_first10=float(first[:10].float().mean()), success_at_end_first10=float(first[:10].float().mean()),
             frames=len(data), rounds=args_cli.rounds, kind="visual_dagger_ppo", ckpt=os.path.join(args_cli.out, "policy_final.pt"), cams=cams, criterion=criterion, minutes=round((time.time() - t_start) / 60, 1))
    print("VISUAL_EVAL", json.dumps(r), flush=True)
    os.makedirs(os.path.join(args_cli.out, "eval"), exist_ok=True)
    with open(os.path.join(args_cli.out, "eval", "ent_hold_s0.jsonl"), "a") as fh:
        fh.write(json.dumps(r) + "\n")
    print("distillation finished", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:  # noqa: BLE001  (Hydra exits with SystemExit after an error; a Kit process that only exits normally can stay alive and keep its GPU memory)
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)  # Isaac Sim's shutdown can hang; everything is written
