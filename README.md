<p align="center">
  <img src="assets/netscribe_logo.png" height="100" alt="NetScribe">
</p>

<h2 align="center">Write the Network, Not the Code: Vision-Language Models that Write Visual Manipulation Policies</h2>

<p align="center">
  Wenzhen Li<sup>1,2,*,†</sup> · Haojian Huang<sup>3,4,*</sup> · Xiaofang Wu<sup>5,*</sup> · Chenxu Zhang<sup>6</sup> · Yunlong Jia<sup>7</sup> ·
  Weitao Ma<sup>8</sup> · Xinjie Zhi<sup>9</sup> · Peiwen Wu<sup>9</sup> · Ming Li<sup>10</sup> · Dongfu Yin<sup>11,†</sup>
</p>

<p align="center">
  <sup>1</sup>University of Macau · <sup>2</sup>Qwen Team, Alibaba Group · <sup>3</sup>The University of Hong Kong · <sup>4</sup>The Hong Kong University of Science and Technology (GZ) · <sup>5</sup>Hunan University ·
  <sup>6</sup>Imperial College London · <sup>7</sup>University of Southern California · <sup>8</sup>City University of Hong Kong ·
  <sup>9</sup>Southern University of Science and Technology · <sup>10</sup>The Hong Kong University of Science and Technology ·
  <sup>11</sup>Guangdong Laboratory of Artificial Intelligence and Digital Economy (SZ)
  <br>
  <sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author · Project lead: Wenzhen Li
</p>

<p align="center">
  <a href="https://primorlee.github.io/NetScribe/"><b>Project Page</b></a> ·
  <b>arXiv</b> (coming soon) ·
  <a href="https://huggingface.co/wenqqqq/NetScribe"><b>Weights</b></a> ·
  <a href="https://huggingface.co/datasets/wenqqqq/NetScribe"><b>Data</b></a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="NetScribe writes policy networks for manipulation tasks it has never seen">
</p>

**NetScribe** is a vision-language model that takes a language instruction and a few scene images and writes, token by
token, a small set of weights; added to a base network shared by all tasks, they yield a closed-loop visual policy for
the new task, with no further training. It is trained on expert networks produced by an automatic factory
(LLM-written scripted controller, DAgger, PPO, distillation into the writable format). On Meta-World, ManiSkill3 and
RoboDojo, written networks reach 93.2% success on seen tasks and 29.2% zero-shot on unseen tasks.

## Release plan

- [x] Project page
- [ ] arXiv paper
- [x] Expert-network factory and writable-format code (this repository)
- [ ] Writer code
- [x] State expert networks, one per task, 177 tasks ([Hugging Face](https://huggingface.co/wenqqqq/NetScribe/tree/main/experts/state))
- [ ] Vision-based expert networks and writer weights
- [ ] Data

This is a partial code release: it contains the expert-network factory and the writable format, but not the writer.
What is not here yet is listed under [Not included yet](#not-included-yet).

## Method in one paragraph

NetScribe is a vision-language model that reads a language instruction and a few scene images and writes, as a sequence of tokens, a small set of
weights. Added to a base network shared by all tasks, these weights form a closed-loop visuomotor policy for the new task, with no further training.
All tasks share one policy network on top of a frozen DINOv2 encoder and a frozen linear (PCA) compression of its features; a task differs from
the others only by a low-rank delta of that base (per layer W + A·Bᵀ, with the down-projections B shared by all tasks). This is the *writable
format*. The writer is supervised with networks rather than trajectories: for every training task an automatic *expert-network factory* starts from
a scripted controller written by a frontier LLM, distills it into a state-based policy with DAgger, fine-tunes that policy with PPO, and distills the
result into a vision-based expert in the writable format. Every expert is evaluated in closed loop and enters the label set only if its success rate
exceeds a threshold.

## What is in this release

| Part of the method | Files |
|---|---|
| Writable format: shared base MLP + low-rank task delta | `kmn/lowrank.py` (`LowRankMLP`), `kmn/writer.py` (`DeltaLayout`, `forward_with_delta`), `kmn/unify.py`, `kmn/policy_artifact.py` (checkpoint metadata adapter) |
| Frozen visual encoder + frozen PCA | `kmn/dino.py` (`DinoEncoder`), `scripts/lib_pca.py` (fit / apply the fixed projection) |
| Fitting the shared base and the per-task deltas | `scripts/fe_train.py` (`--native` for the factory's feature files; `kmn/meta.py` optional meta term), `scripts/fit_lowrank.py` (older chunked variant) |
| Distillation into the writable format (DAgger on DINOv2 features) and closed-loop evaluation | `scripts/lib_collect_ppo.py` (ManiSkill3), `scripts/lib_collect_cpu.py` (Meta-World, robosuite), `scripts/ms_dagger.py`, `scripts/mw_dagger.py` |
| Scripted controllers (factory stage 1) | `kmn/teachers/` (ManiSkill3 tasks), `kmn/dyn_experts.py` + `kmn/dyn_expert_parts/` (custom dynamic / articulated tasks), Meta-World's own scripted policies (`scripts/mw_state_dagger.py`), `kmn/robodojo/rl/teacher_plug.py` (RoboDojo plug_in_charger) |
| DAgger into a state-based policy (stage 2) | `scripts/dagger_prior.py` (custom ManiSkill3 tasks), `scripts/run_dagger.py`, `scripts/mw_state_dagger.py`, `scripts/robodojo_dagger_state.py` |
| PPO fine-tuning of the state expert (stage 3) | `scripts/train_state_ppo.py` (ManiSkill3, GPU), `scripts/train_state_rppo.py` (residual PPO on a frozen DAgger student), `scripts/train_state_ppo_cpu.py` (Meta-World, robosuite, Gymnasium-Robotics, dm_control), `scripts/train_state_ppo_isaac.py` (Isaac Lab, rsl-rl) |
| Distillation into a vision expert (stage 4) | `scripts/distill_vision_ppo.py`, `scripts/distill_vision_cpu.py`, `scripts/distill_vision_isaac.py` (end-to-end camera students, `kmn/vision.py`), then `scripts/lib_collect_*.py` + `scripts/fe_train.py` for the writable format |
| Custom ManiSkill3 tasks (`KMN-Dyn-*`) | `kmn/dynamic_envs.py` … `kmn/dynamic_envs11.py`; physics checks in `scripts/check_dynamic_envs.py`, `scripts/check_art_envs.py` |
| Packing experts for distribution | `scripts/pack_experts.py` (state actors, fp16), `scripts/pack_students.py` (camera students, fp16) |
| Task instructions (paraphrases) | `specs/*.json` |

**Released expert networks.** One state expert per task, 177 tasks over ManiSkill3, Meta-World, RoboDojo, Isaac Lab,
dm_control, robosuite and Gymnasium-Robotics, is on
[Hugging Face](https://huggingface.co/wenqqqq/NetScribe/tree/main/experts/state): the actors packed as safetensors,
with a manifest that records each expert's task (env id, robot, control mode, `--set` overrides), network and
evaluation, and `forward.py`, a numpy implementation of every network type. The model card shows how to load them.

**Closed-loop admission.** Every training script writes one evaluation line per run to `<run>/eval/ent_hold_s0.jsonl` with `success_once`
(success at any step) and `success_at_end` (success at the last step), the number of episodes `n` and, for aborted runs, `aborted: true`. An expert
enters the library only if it passes the success threshold; the thresholds are arguments (`--stop-success`, `--stop-end`, `--abort-below` of the
PPO scripts, `--stop` of the DAgger scripts), and `scripts/pack_experts.py` packs only runs that pass its own filter.

## Installation

Python 3.10+ and a CUDA GPU. Install the core requirements, then only the simulators you need:

```bash
pip install -r requirements.txt          # torch, ManiSkill3 (mani-skill), transformers, ...
# optional, per simulator:
pip install metaworld                    # Meta-World v3 (CPU, MuJoCo)
pip install robosuite                    # robosuite (CPU, MuJoCo)
pip install gymnasium-robotics dm_control
# Isaac Lab (Isaac Sim 5.1, Isaac Lab 2.3.2, rsl-rl-lib 5.0.1 were used): follow the Isaac Lab installation guide
# RoboDojo: follow the benchmark's own instructions (its assets are needed by kmn/robodojo/)
```

Run every command from the repository root (the scripts add the root to `sys.path`; or set `PYTHONPATH=.`).

### Environment variables

| Variable | Used by | Meaning |
|---|---|---|
| `DINOV2_DIR` | `kmn/dino.py`, `scripts/lib_collect_*.py` | DINOv2 weights: a local folder or a Hugging Face id (default `facebook/dinov2-base`). Overrides the encoder path stored in a released fit. |
| `ISAACLAB_DIR` | `scripts/*_isaac.py` | Isaac Lab source checkout (for `scripts/reinforcement_learning/rsl_rl/cli_args.py`; default `~/IsaacLab`) |
| `ISAAC_ASSET_ROOT` | `scripts/train_state_ppo_isaac.py` | optional local copy of the Isaac assets |
| `KMN_ROBODOJO_ASSETS` | `kmn/robodojo/rl/scene.py` | RoboDojo's `Assets/` directory |
| `KMN_BM_PKGS` | `kmn/cpu_envs.py` | optional extra folder with benchmark packages, appended to `sys.path` |
| `KMN_YCB_MODEL` | `kmn/gpu_env.py`, `kmn/vision.py` | PickSingleYCB with one fixed object (one expert per YCB object) |
| `LIB_RESIDUAL_SCALE` | `scripts/lib_collect_ppo.py` | residual scale of experts from `train_state_rppo.py` (default 0.25) |
| `MUJOCO_GL=egl`, `MUJOCO_EGL_DEVICE_ID` | Meta-World / robosuite rendering | standard MuJoCo settings |

All outputs go to the paths given on the command line (the examples use a relative `runs/` folder).

## Example commands

Train a state expert for one task (ManiSkill3; a task variant is given with `--set key=value`):

```bash
python scripts/train_state_ppo.py --env-id PickCube-v1 --robot panda --set cube_half_size=0.02 \
    --out runs/pickcube_v0 --eval-out runs/pickcube_v0/eval/ent_hold_s0.jsonl
```

For a custom dynamic task, distill the scripted controller with DAgger first, then fine-tune with PPO (or residual PPO):

```bash
python scripts/dagger_prior.py --env-id KMN-Dyn-RedirectSlidingPuck-v1 --out runs/dg_puck
python scripts/train_state_ppo.py --env-id KMN-Dyn-RedirectSlidingPuck-v1 --control-mode pd_ee_delta_pos \
    --init-from runs/dg_puck/ckpt_dagger.pt --init-logstd -1.5 --out runs/dgp_puck --eval-out runs/dgp_puck/eval/ent_hold_s0.jsonl
# Meta-World: python scripts/mw_state_dagger.py --task assembly-v3 --out runs/mwd_assembly_v3
# Meta-World / robosuite PPO: python scripts/train_state_ppo_cpu.py --bm metaworld --task reach-v3 --out runs/m_reach_v3 --eval-out runs/m_reach_v3/eval/ent_hold_s0.jsonl
```

Distill a vision expert (end-to-end camera student by DAgger from the state expert):

```bash
python scripts/distill_vision_ppo.py --ckpt runs/pickcube_v0/ckpt_final.pt --out runs/vision_ppo/pickcube_v0
```

Distill into the writable format: collect frozen-DINOv2 frames labelled by the state expert, fit the fixed PCA, fit the shared base and the
low-rank deltas, then run DAgger rounds driven by the library itself:

```bash
python scripts/lib_collect_ppo.py --ckpt runs/pickcube_v0/ckpt_final.pt --out runs/lib/feat_r0/pickcube_v0.pt --drivers expert,student
python scripts/lib_pca.py --fit runs/lib/feat_r0 --k 512 --out runs/lib/proj512.pt
python scripts/lib_pca.py --proj runs/lib/proj512.pt --convert runs/lib/feat_r0 --to runs/lib/p512/feat_r0
python scripts/fe_train.py --native --feat-dir runs/lib/p512/feat_r0 --hidden 512 --rank 8 --out runs/lib/fit_r0.pt
python scripts/lib_collect_ppo.py --ckpt runs/pickcube_v0/ckpt_final.pt --fit runs/lib/fit_r0.pt --proj runs/lib/proj512.pt \
    --drivers library --seed 1000 --base-feat runs/lib/p512/feat_r0/pickcube_v0.pt --out runs/lib/p512/feat_r1/pickcube_v0.pt
```

Evaluate an expert in the writable format in closed loop (no `--out`: evaluation only). The task's state-expert checkpoint defines the environment variant
(robot, control mode, `--set` overrides, episode length) and the success check, so it is needed next to the released fit:

```bash
python scripts/lib_collect_ppo.py --ckpt <state_expert>/ckpt_final.pt --task <tag> --fit <fit.pt> --proj <proj512.pt> \
    --drivers library --seed 1000 --eval-out eval_library.jsonl
# the state expert itself: --drivers expert; its camera student: --drivers student --student <policy_final.pt>
# Meta-World / robosuite: scripts/lib_collect_cpu.py with the same arguments
```

## Not included yet

- The writer: training code and checkpoint of the vision-language model that writes the deltas.
- The vision-based experts in the writable format (fits and the fixed PCA projection).
- Data: cached DINOv2 features, demonstrations and evaluation logs.
- Most of the RoboDojo expert pipeline (only the plug_in_charger task with its scripted teacher and DAgger is included) and the
  RoboDojo / Isaac Lab assets themselves.
- Two lazily registered ManiSkill3 teachers named in `kmn/teachers/__init__.py` (TurnFaucet, PickClutterYCB) have no module; building
  them raises an import error.
- Some docstrings refer to helper scripts of the original code base that are not part of this release.

## Citation

```bibtex
@article{li2026netscribe,
  title   = {Write the Network, Not the Code: Vision-Language Models
             that Write Visual Manipulation Policies},
  author  = {Li, Wenzhen and Huang, Haojian and Wu, Xiaofang and Zhang, Chenxu
             and Jia, Yunlong and Ma, Weitao and Zhi, Xinjie and Wu, Peiwen
             and Li, Ming and Yin, Dongfu},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

The code in this repository is released under the [Apache License 2.0](LICENSE). Simulators, benchmarks and pretrained
encoders used by the code keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
