"""Load ManiSkill3 trajectory files (obs_mode="state") into arrays for behavior cloning."""

import json
import os

import h5py
import numpy as np


def load_maniskill_h5(h5_path):
    """Return (meta, episodes). Each episode is a dict with obs [T+1, D], actions [T, A]."""
    json_path = os.path.splitext(h5_path)[0] + ".json"
    with open(json_path) as f:
        meta = json.load(f)
    episodes = []
    with h5py.File(h5_path, "r") as f:
        for ep_meta in meta["episodes"]:
            g = f[f"traj_{ep_meta['episode_id']}"]
            success = np.asarray(g["success"]) if "success" in g else None
            if success is not None and not success.any():
                continue  # keep only demos that solve the task
            episodes.append(
                dict(
                    obs=np.asarray(g["obs"], dtype=np.float32),
                    actions=np.asarray(g["actions"], dtype=np.float32),
                    episode_id=ep_meta["episode_id"],
                )
            )
    return meta, episodes


def build_chunk_targets(episodes, chunk=8):
    """Pair each step's observation with the next `chunk` actions.

    Past the end of an episode the target holds still: zero end-effector motion and
    the last gripper command, which is the right "stop" for delta-pose control.
    """
    obs_list, tgt_list = [], []
    for ep in episodes:
        actions = ep["actions"]
        T, A = actions.shape
        obs = ep["obs"][:T]
        pad = np.zeros((chunk - 1, A), np.float32)
        pad[:, -1] = actions[-1, -1]
        padded = np.concatenate([actions, pad], axis=0)
        idx = np.arange(T)[:, None] + np.arange(chunk)[None, :]
        obs_list.append(obs)
        tgt_list.append(padded[idx])
    return np.concatenate(obs_list), np.concatenate(tgt_list)


def episode_length_stats(episodes):
    lengths = np.array([len(ep["actions"]) for ep in episodes])
    return dict(
        n=int(len(lengths)),
        mean=float(lengths.mean()),
        p50=float(np.percentile(lengths, 50)),
        p95=float(np.percentile(lengths, 95)),
        max=int(lengths.max()),
    )
