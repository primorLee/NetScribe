"""Frozen-DINOv2 frames of a pure-PPO state expert's task of a CPU benchmark (Meta-World, robosuite) for the writable-format library (shared base MLP
+ one small delta per task: the object the writer writes): scripts/lib_collect_ppo.py (ManiSkill) on the adapters of kmn/cpu_vision_envs.py, same output
format, same arguments, so scripts/fe_train.py --native takes both. Per task (one process, the simulators in forked worker processes):
  * the environment is the expert's own (benchmark, task, robot, controller, horizon of the checkpoint of scripts/train_state_ppo_cpu.py) with offscreen cameras;
  * every batch of --n-envs full episodes is driven by one of --drivers: "expert", "student" (the task's end-to-end camera student of scripts/distill_vision_cpu.py; --student auto takes
    the better of runs/vision_ppo/<task> and runs/vision_ppo/<task>_cam3) or "library" (the task's network of a --fit library: DAgger round and closed-loop evaluation);
  * EVERY visited state is labelled with the expert's own per-step action in [-1, 1] (the expert reads the privileged state vector);
  * kept per frame: f = DINOv2 features of the library's cameras (--proj: compressed), p = the student's non-image input of kmn/cpu_vision_envs.py, y = the expert's action, ep, drv.
Cameras of the library: Meta-World corner2 + topview + behindGripper (some tasks need the third camera), robosuite agentview + robot0_eye_in_hand;
128 px. A student trained at another size or on fewer cameras gets its own cameras resized (it only drives).
--seed moves every environment's draw of start positions (Meta-World: the 50 fixed training positions of the benchmark per environment), so that an evaluation round does not repeat
the episodes of the collection or of another round: seed 0 = collection, 1000 + k = round k.
Run in a Python environment with CUDA torch, mujoco, robosuite and Meta-World, MUJOCO_GL=egl, CUDA_VISIBLE_DEVICES=<gpu> MUJOCO_EGL_DEVICE_ID=<gpu>:
  python scripts/lib_collect_cpu.py --ckpt runs/m_reach_v3/ckpt_final.pt --out runs/lib_cpu/mw/feat/m_reach_v3.pt --drivers expert,student
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

LIB_CAMS = dict(metaworld=("corner2", "topview", "behindGripper"), robosuite=("agentview", "robot0_eye_in_hand"))


def load_library(path, dev):
    from kmn.lowrank import LowRankMLP

    ck = torch.load(path, map_location=dev, weights_only=False)
    c = ck["config"]
    model = LowRankMLP(c["d_in"], c["d_out"], c["hidden"], c["rank"], c["bias_delta"], c.get("share_b", False)).to(dev)
    for n in ck["tasks"]:
        model.add_task(n, dev)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, {k: v.to(dev) for k, v in ck["norm"].items()}, ck["p_max"], ck["tasks"]


def pick_student(task):
    """The better end-to-end student of the task (success once, then at the end) among runs/vision_ppo/<task> and <task>_cam3."""
    best = None
    for tag in (task, task + "_cam3"):
        ev, pt = os.path.join("runs", "vision_ppo", tag, "eval", "ent_hold_s0.jsonl"), os.path.join("runs", "vision_ppo", tag, "policy_final.pt")
        if os.path.exists(ev) and os.path.exists(pt):
            j = json.loads(open(ev).read().strip().splitlines()[-1])
            key = (j["success_once"], j["success_at_end"])
            if best is None or key > best[0]:
                best = (key, pt)
    assert best is not None, f"no student of {task} in runs/vision_ppo"
    return best[1]


@torch.no_grad()
def run_batch(vec, T, dev, enc, agent, lo, hi, drive, record, keep_every=1):
    """One batch of full episodes from reset. drive(im, f, p, expert_action) -> the executed action in [-1, 1]. Returns (f, p, y) of every step (episode-major) and the statistics."""
    state, im, pr = vec.reset()
    n = vec.n
    once = np.zeros(n, bool)
    s = once
    fs, ps, ys = [], [], []
    for t in range(T):
        ta = agent.actor_mean(agent.norm(torch.as_tensor(state, device=dev))).clamp(-1.0, 1.0)
        imt, p = torch.as_tensor(im, device=dev), torch.as_tensor(pr, device=dev)
        f = enc(imt)
        a = drive(imt, f, p, ta)
        if record and t % keep_every == 0:
            fs.append(f.half().cpu())
            ps.append(p.cpu())
            ys.append(ta.cpu())
        state, im, pr, _, _, succ = vec.step(lo + (a.float().cpu().numpy() + 1.0) * 0.5 * (hi - lo))
        once |= succ
        s = succ
    stats = dict(success_once=float(once.mean()), success_at_end=float(s.mean()), success_once_first10=float(once[:10].mean()), success_at_end_first10=float(s[:10].mean()), n=int(n))
    if not record:
        return None, stats
    return tuple(torch.stack(x, 1).flatten(0, 1) for x in (fs, ps, ys)), stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="the state expert: <dir>/<task>/ckpt_final.pt of scripts/train_state_ppo_cpu.py")
    p.add_argument("--task", default=None, help="the task's name in the library (default: the checkpoint's folder name)")
    p.add_argument("--out", default=None, help="feature file to write (omit: evaluation only)")
    p.add_argument("--base-feat", default=None, help="an earlier feature file of this task: the new frames are appended to its frames (DAgger aggregation)")
    p.add_argument("--drivers", default="expert,student", help="comma list of expert / student / library: one batch of episodes each")
    p.add_argument("--student", default="auto", help="policy_final.pt of scripts/distill_vision_cpu.py; auto: the better of runs/vision_ppo/<task> and <task>_cam3")
    p.add_argument("--fit", default=None, help="the library (scripts/fe_train.py --native) for the driver 'library'")
    p.add_argument("--no-delta", action="store_true", help="driver 'library': the base alone")
    p.add_argument("--dino", default=os.environ.get("DINOV2_DIR", "facebook/dinov2-base"), help="DINOv2 weights: a local folder or a Hugging Face model id (env DINOV2_DIR)")
    p.add_argument("--grid", type=int, default=2)
    p.add_argument("--proj", default=None, help="fixed linear compression of the features (scripts/lib_pca.py)")
    p.add_argument("--cams", default="", help="the library's cameras (default: LIB_CAMS of the benchmark)")
    p.add_argument("--n-envs", type=int, default=32)
    p.add_argument("--per-worker", type=int, default=4, help="environments per simulator process")
    p.add_argument("--img", type=int, default=128)
    p.add_argument("--keep-every", type=int, default=1, help="store every n-th step only (a thin sample of many episodes, e.g. for scripts/lib_pca.py)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--eval-out", default=None)
    p.add_argument("--label", default="", help="free text copied into the --eval-out lines (e.g. the round)")
    a = p.parse_args()
    t0 = time.time()
    task = a.task or os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    drivers = [d for d in a.drivers.split(",") if d]
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    dagger_state = "args" not in ck and "chunk" in (ck.get("config") or {})
    if dagger_state:
        # a Meta-World state teacher of scripts/mw_state_dagger.py (policy.pt: kmn/policy.py ChunkMLP on the raw 39-d state, input
        # normalisation inside, actions in [-1, 1] = Meta-World's action space), e.g. runs/mwd_<task>, for the types PPO did not learn
        cd = ck["config"]
        ck = dict(ck, args=dict(bm="metaworld", task=cd["task"], robot="Sawyer", horizon=0, controller="OSC_POSE"),
                  obs_dim=cd["obs_dim"], act_dim=cd["act_dim"], act_low=[-1.0] * cd["act_dim"], act_high=[1.0] * cd["act_dim"])
    c = ck["args"]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cams = [x for x in a.cams.split(",") if x] or list(LIB_CAMS[c["bm"]])
    from kmn.cpu_vision_envs import VisionVec

    vec = VisionVec((c["bm"], c["task"], c["robot"], c["horizon"], c["controller"]), a.n_envs, img=a.img, cams=tuple(cams), per_worker=a.per_worker)  # forks: before anything touches CUDA
    vec.skip((a.seed // 1000) * 500 + (a.seed % 1000) * 10)  # (a batch uses two draws per environment: its reset and the reset at its last step)
    T = int(vec.horizon)
    import train_state_ppo_cpu as tcpu  # noqa: E402  (Agent)
    from kmn.dino import DinoEncoder  # noqa: E402
    from kmn.lowrank import make_input  # noqa: E402
    from kmn.vision import VisionPolicy  # noqa: E402

    dev = torch.device("cuda")
    obs_dim, act_dim = int(ck["obs_dim"]), int(ck["act_dim"])
    assert vec.obs_dim == obs_dim, f"state size mismatch: env {vec.obs_dim}, checkpoint {obs_dim}"
    lo, hi = np.asarray(ck["act_low"], np.float32), np.asarray(ck["act_high"], np.float32)
    if dagger_state:
        from kmn.policy import ChunkMLP

        cd = ck["config"]
        net = ChunkMLP(cd["obs_dim"], cd["act_dim"], cd["chunk"], cd["hidden"], cd["depth"]).to(dev)
        net.load_state_dict(ck["model"])
        net.eval()

        class _StateTeacher:  # the interface run_batch uses: actor_mean(norm(state)); the normalisation is inside ChunkMLP
            def norm(self, x):
                return x.float()

            def actor_mean(self, x):
                return net(x)[:, 0]

        agent = _StateTeacher()
    else:
        agent = tcpu.Agent(obs_dim, act_dim).to(dev)
        agent.load_state_dict(ck["model"])
        agent.eval()
    dino = DinoEncoder(a.dino, n_cams=len(cams), grid=a.grid).to(dev).eval()
    enc = dino
    if a.proj:
        pj = torch.load(a.proj, map_location=dev, weights_only=False)
        # a projection fitted over several simulators reads the features zero-padded to its own length (2 cameras -> 3-camera slots)
        assert pj["W"].shape[0] >= dino.out_dim, f"{a.proj} is for {pj['W'].shape[0]} features, the encoder gives {dino.out_dim}"

        def enc(im):
            f = dino(im)
            return (F.pad(f, (0, pj["W"].shape[0] - f.shape[-1])) - pj["mean"]) @ pj["W"]

    def expert_drive(im, f, p, ta):
        return ta

    drive = {"expert": expert_drive}
    student_path = None
    if "student" in drivers:
        student_path = pick_student(task) if a.student == "auto" else a.student
        sk = torch.load(student_path, map_location=dev, weights_only=False)
        s_img = int(sk["img"])
        student = VisionPolicy(len(sk["cams"]), prop_dim=int(sk["prop_dim"]), act_dim=act_dim, img=s_img).to(dev)
        student.load_state_dict(sk["model"])
        student.eval()
        assert all(x in cams for x in sk["cams"]), f"the student's cameras {sk['cams']} are not among {cams}"
        s_idx = [cams.index(x) for x in sk["cams"]]

        def student_drive(im, f, p, ta):
            x = im[:, s_idx]
            if s_img != a.img:  # (rendered at the library's size; the student was trained at its own)
                B, C = x.shape[:2]
                x = F.interpolate(x.reshape(B * C, *x.shape[2:]).permute(0, 3, 1, 2).float(), size=(s_img, s_img), mode="bilinear", antialias=True, align_corners=False)
                x = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).reshape(B, C, s_img, s_img, 3)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return student(x, p).float().clamp(-1.0, 1.0)

        drive["student"] = student_drive
    if "library" in drivers:
        model, norm, p_max, lib_tasks = load_library(a.fit, dev)
        assert a.no_delta or task in lib_tasks, f"{task} is not in {a.fit}"

        def library_drive(im, f, p, ta):
            x = make_input(f.float(), p, norm, p_max)
            return model(x, None if a.no_delta else task)[:, :act_dim].clamp(-1.0, 1.0)

        drive["library"] = library_drive
    F_, P_, Y_, E_, D_, stats = [], [], [], [], [], []
    ep0, drv0 = 0, 0
    if a.base_feat:
        b = torch.load(a.base_feat, map_location="cpu", weights_only=False)
        F_.append(b["f"]); P_.append(b["p"]); Y_.append(b["y"]); E_.append(b["ep"]); D_.append(b["drv"])
        ep0, drv0, stats = int(b["ep"].max()) + 1, int(b["drv"].max()) + 1, list(b["stats"])
    for k, d in enumerate(drivers):
        frames, st = run_batch(vec, T, dev, enc, agent, lo, hi, drive[d], a.out is not None, a.keep_every)
        st.update(driver=d, task=task, seed=a.seed * 1000 + k, label=a.label, fit=a.fit if d == "library" else None, no_delta=a.no_delta if d == "library" else None, steps=T,
                  student=student_path if d == "student" else None)
        stats.append(st)
        print("LIB_BATCH", json.dumps(st), flush=True)
        if a.eval_out:
            os.makedirs(os.path.dirname(os.path.abspath(a.eval_out)), exist_ok=True)
            with open(a.eval_out, "a") as fh:
                fh.write(json.dumps(st) + "\n")
        if frames is not None:
            f, pp, y = frames
            n = a.n_envs
            F_.append(f); P_.append(pp); Y_.append(y)
            E_.append(ep0 + torch.arange(n).repeat_interleave(len(f) // n))
            D_.append(torch.full((len(f),), drv0 + k, dtype=torch.int64))
            ep0 += n
    if a.out:
        d = dict(f=torch.cat(F_), p=torch.cat(P_).float(), y=torch.cat(Y_).float(), ep=torch.cat(E_).long(), drv=torch.cat(D_), encoder=dino.spec(), proj=a.proj, task=task, suite="cpu",
                 env_id="%s:%s" % (c["bm"], c["task"]), bm=c["bm"], robot=c["robot"], control_mode=c["controller"], overrides=[], episode_len=T, cams=cams, img=a.img, act_dim=act_dim,
                 teacher=a.ckpt, stats=stats, lang=c["task"])
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        torch.save(d, a.out + ".tmp")
        os.replace(a.out + ".tmp", a.out)
        print(f"LIB_SAVED {a.out}: {len(d['f'])} frames, {d['f'].shape[1]} features, proprio {d['p'].shape[1]}, action {act_dim}, {time.time() - t0:.0f} s", flush=True)
    print("LIB_COLLECT_DONE", task, flush=True)
    vec.close()
    sys.stdout.flush()
    os._exit(0)  # (the EGL contexts' destructors print errors at interpreter exit; everything is written)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
