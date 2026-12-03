"""Fixed linear compression of the frozen DINOv2 features of the writable-format library (the 7,680 fp16 features per frame of scripts/lib_collect_ppo.py
are large to store for hundreds of tasks). PCA on a sample of stored frames: f' = (f - mean) @ W, W [7680, k]. The projection is
fitted once, never trained, and applied right after the encoder (lib_collect_ppo.py --proj), so the library's networks simply read k features instead of 7,680.

  fit:      python scripts/lib_pca.py --fit runs/lib_ppo/pilot/feat_r2 runs/lib_ppo/f_grasp40/feat_r3 --k 1024 --out runs/lib_ppo/proj1024.pt
  convert:  python scripts/lib_pca.py --proj runs/lib_ppo/proj1024.pt --convert runs/lib_ppo/f_grasp40/feat_r3 --to runs/lib_ppo/p1024/feat_r0
"""

import argparse
import glob
import os
import time

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fit", nargs="*", default=None, help="folders of feature files to fit the projection on")
    p.add_argument("--per-file", type=int, default=4000, help="frames sampled per feature file for the fit")
    p.add_argument("--k", type=int, default=1024)
    p.add_argument("--out", default=None)
    p.add_argument("--proj", default=None, help="a fitted projection (for --convert)")
    p.add_argument("--convert", default=None, help="folder of feature files to project")
    p.add_argument("--to", default=None, help="output folder of --convert")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pad-to", type=int, default=0, help="zero-pad every feature vector to this length first: one projection for 2-camera (7,680) and 3-camera (11,520) tasks")
    a = p.parse_args()
    dev = "cuda"
    t0 = time.time()
    if a.fit:
        g = torch.Generator().manual_seed(a.seed)
        files = sorted(f for d in a.fit for f in glob.glob(os.path.join(d, "*.pt")))
        n, s, ss = 0, None, None
        for path in files:
            f = torch.load(path, map_location="cpu", weights_only=False)["f"]
            x = f[torch.randperm(len(f), generator=g)[: a.per_file]].to(dev).double()
            if a.pad_to:
                x = torch.nn.functional.pad(x, (0, a.pad_to - x.shape[1]))
            if s is None:
                s = torch.zeros(x.shape[1], dtype=torch.float64, device=dev)
                ss = torch.zeros(x.shape[1], x.shape[1], dtype=torch.float64, device=dev)
            n += len(x)
            s += x.sum(0)
            ss += x.T @ x
        mean = s / n
        cov = ss / n - torch.outer(mean, mean)
        ev, vec = torch.linalg.eigh(cov)  # ascending
        ev, vec = ev.flip(0), vec.flip(1)
        W = vec[:, : a.k].float().cpu()
        kept = (ev[: a.k].sum() / ev.sum()).item()
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        torch.save(dict(mean=mean.float().cpu(), W=W, k=a.k, d_in=W.shape[0], variance_kept=kept, fitted_on=a.fit, files=len(files), frames=n, pad_to=a.pad_to), a.out)
        print(f"LIB_PCA_FIT {a.out}: {len(files)} files, {n} frames, {W.shape[0]} -> {a.k} features, variance kept {kept:.4f}, "
              f"at 256 / 512 / 1024: {(ev[:256].sum() / ev.sum()).item():.4f} / {(ev[:512].sum() / ev.sum()).item():.4f} / {(ev[:1024].sum() / ev.sum()).item():.4f}, {time.time() - t0:.0f} s", flush=True)
    if a.convert:
        pj = torch.load(a.proj or a.out, map_location=dev, weights_only=False)
        os.makedirs(a.to, exist_ok=True)
        files = sorted(glob.glob(os.path.join(a.convert, "*.pt")))
        for path in files:
            d = torch.load(path, map_location="cpu", weights_only=False)
            out = []
            for i in range(0, len(d["f"]), 8192):
                x = d["f"][i:i + 8192].to(dev).float()
                x = torch.nn.functional.pad(x, (0, pj["W"].shape[0] - x.shape[1]))  # no-op unless the projection was fitted with --pad-to
                out.append(((x - pj["mean"]) @ pj["W"]).half().cpu())
            d["f"] = torch.cat(out)
            d["proj"] = os.path.abspath(a.proj or a.out)
            dst = os.path.join(a.to, os.path.basename(path))
            torch.save(d, dst + ".tmp")
            os.replace(dst + ".tmp", dst)
        print(f"LIB_PCA_CONVERTED {len(files)} files -> {a.to}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
