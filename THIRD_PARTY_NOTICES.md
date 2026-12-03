# Third-party notices

This code builds on the following projects. No third-party source file is vendored in this release; the parts listed below follow,
subclass or re-implement upstream code, and their upstream licenses apply to those parts. Please check each project's current license.

| Project | Where it is used | Relation |
|---|---|---|
| ManiSkill3 (Haosu Lab; Apache-2.0) | `kmn/dynamic_envs*.py`, `kmn/bridge_envs.py`, `kmn/teachers/`, `kmn/vision.py`, `kmn/gpu_env.py`, `scripts/train_state_ppo.py` | The custom `KMN-Dyn-*` tasks subclass ManiSkill3 task classes and reuse their scene layouts, success tests and reward structures (e.g. RollBall-v1, PushCube-v1); `kmn/bridge_envs.py` subclasses ManiSkill3's Bridge digital-twin tasks; `train_state_ppo.py` follows the settings of ManiSkill3's PPO baseline (itself derived from CleanRL, MIT). |
| CleanRL (MIT) | `scripts/train_state_ppo.py` | PPO structure in the style of the ManiSkill3 / CleanRL single-file PPO. |
| Meta-World (MIT) | `kmn/mw.py`, `kmn/cpu_envs.py`, `kmn/cpu_vision_envs.py`, `scripts/mw_state_dagger.py` | Environments and the benchmark's scripted policies (used as DAgger teachers); `mw_state_dagger.py` changes the label rule of one task. |
| robosuite (MIT), Gymnasium-Robotics (MIT), dm_control (Apache-2.0) | `kmn/cpu_envs.py`, `kmn/cpu_vision_envs.py` | Environment adapters. |
| Isaac Lab (BSD-3-Clause) and rsl-rl (BSD-3-Clause) | `scripts/train_state_ppo_isaac.py`, `scripts/distill_vision_isaac.py`, `kmn/robodojo/rl/` | Training follows Isaac Lab's rsl-rl training script and imports its `cli_args.py` from an Isaac Lab checkout (`ISAACLAB_DIR`); RoboDojo tasks are Isaac Lab `DirectRLEnv`s. |
| RoboDojo (see the benchmark's license) | `kmn/robodojo/` | Robots, objects, physics settings and success predicates follow RoboDojo's own configuration; RoboDojo's files are not modified or included. |
| DINOv2 (Meta AI; Apache-2.0) | `kmn/dino.py` | Frozen pretrained encoder loaded through Hugging Face `transformers`; weights are not included. |
| LIBERO (MIT) | `kmn/libero.py` | Reader for LIBERO demonstration files (used by `kmn/msdata.py`). |
| DAgger (Ross et al., 2011), Residual Policy Learning (Silver et al., 2018) | DAgger and residual-PPO scripts | Algorithms re-implemented from the papers. |
