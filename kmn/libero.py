"""LIBERO demonstrations as frames for the expert networks (environment family 2). One hdf5 per task (50 human
demonstrations): 128 x 128 agent-view and wrist cameras, end-effector pose, gripper and joint states, 7-d delta end-effector actions in [-1, 1]
(delta position 3, delta rotation 3, gripper 1) at the controller's rate. The images are stored with the OpenGL convention; like the OpenVLA / LIBERO
evaluation code they are rotated by 180 degrees (img[::-1, ::-1]) before use, in the demonstrations and in the environment alike.
Pure numpy + h5py (no robosuite import), so the data side runs without the simulator.
"""

import glob
import json
import os

import numpy as np

ACT = 7
CHUNK = 4
P_DIM = 15  # ee position 3, ee orientation (axis-angle) 3, gripper fingers 2, joints 7
CAMERAS = ("agentview", "eye_in_hand")
SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10", "libero_90")


def task_files(data_dir, suites=SUITES):
    """[(suite, stem, path)] of every downloaded task, sorted; `stem` is the file name without '_demo.hdf5'."""
    out = []
    for s in suites:
        for path in sorted(glob.glob(os.path.join(data_dir, s, "*_demo.hdf5"))):
            out.append((s, os.path.basename(path)[:-len("_demo.hdf5")], path))
    return out


def task_id(suite, stem):
    return f"{suite}__{stem}"


def upright(img):
    """[..., H, W, 3] images in the simulator's orientation -> rotated by 180 degrees (as the OpenVLA / LIBERO evaluation code)."""
    return np.ascontiguousarray(img[..., ::-1, ::-1, :])


def chunk_labels(actions, chunk=CHUNK):
    """[T, A] actions along one episode -> [T, chunk * A]: the actions at this and the next chunk-1 steps (the last one repeated past the end);
    the same convention as kmn.mw.chunk_labels."""
    a = np.asarray(actions, dtype=np.float32)
    n = len(a)
    idx = np.minimum(np.arange(n)[:, None] + np.arange(chunk)[None], n - 1)
    return a[idx].reshape(n, chunk * a.shape[1])


def proprio(ee_pos, ee_ori, gripper, joints):
    return np.concatenate([ee_pos, ee_ori, gripper, joints], axis=-1).astype(np.float32)


def read_task(path, max_demos=None):
    """-> dict(lang, bddl, im [N, 2, 128, 128, 3] uint8 (upright), p [N, 15], y [N, 28], ep [N], first [D, 2, 128, 128, 3] first frame of every demo)."""
    import h5py
    with h5py.File(path, "r") as f:
        d = f["data"]
        info = json.loads(d.attrs["problem_info"])
        demos = sorted(d.keys(), key=lambda s: int(s.split("_")[1]))[:max_demos]
        ims, ps, ys, eps, first = [], [], [], [], []
        for k, name in enumerate(demos):
            g, o = d[name], d[name]["obs"]
            im = np.stack([upright(o["agentview_rgb"][:]), upright(o["eye_in_hand_rgb"][:])], axis=1)
            ims.append(im)
            first.append(im[0])
            ps.append(proprio(o["ee_pos"][:], o["ee_ori"][:], o["gripper_states"][:], o["joint_states"][:]))
            ys.append(chunk_labels(g["actions"][:]))
            eps.append(np.full(len(im), k, dtype=np.int64))
        return dict(lang=info["language_instruction"], bddl=str(d.attrs["bddl_file_name"]), im=np.concatenate(ims), p=np.concatenate(ps),
                    y=np.concatenate(ys), ep=np.concatenate(eps), first=np.stack(first))
