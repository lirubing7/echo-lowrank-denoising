"""
Train LR-TBSN.

Synthetic (self-supervised; add --supervised for the clean-target upper bound):
    python dl/train.py --data synthetic --out runs/syn_ss
CAMUS (self-supervised, patient-level fold split):
    python dl/train.py --data camus --root <CAMUS>/database_nifti --fold 0 --out runs/camus_f0
DICOM fine-tuning on the other long-axis slices of one volume:
    python dl/train.py --data dicom --root path/to/002A.dcm --init runs/camus_f0/model.pt --out runs/dicom
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data as D  # noqa: E402
from model import LRTBSN  # noqa: E402


def collect(a):
    """-> list of sample dicts (one per video)."""
    offs = [int(o) for o in a.offsets.split(",")]
    kw = dict(k=a.k, offsets=offs, domain=a.domain, use_prior=not a.no_prior)
    vids = []
    if a.data == "synthetic":
        rng = np.random.default_rng(1000)          # test phantom uses seed 0 -> no overlap
        phantom = D.load_fn(a.phantom) if a.phantom else D.random_phantom
        sim = D.load_fn(a.sim) if a.sim else D.default_speckle
        pk, sk = json.loads(a.phantom_kw), json.loads(a.sim_kw)
        for i in range(a.n_videos):
            clean = phantom(rng, **pk)
            if a.sim:   # new simulator: supervise with the PSF-blurred speckle-free reference
                noisy, ref = sim(clean, seed=1000 + i, return_reference=True, **sk)
            else:
                noisy, ref = sim(clean, seed=1000 + i), clean
            if a.aug:
                noisy, ref = D.augment_display(noisy, ref, rng)
            vids.append(D.build_samples(noisy, clean=ref, **kw))
            print(f"  simulated video {i + 1}/{a.n_videos} {clean.shape}", flush=True)
    elif a.data == "camus":
        train, _ = D.camus_split(a.root, a.fold)
        for p in train:
            try:
                v, _, _ = D.load_camus_video(p, scale=a.scale)
            except FileNotFoundError:
                continue
            vids.append(D.build_samples(v, **kw))
    elif a.data == "dicom":
        for v in D.dicom_train_slices(a.root, scale=a.scale):
            vids.append(D.build_samples(v, **kw))
    print(f"{len(vids)} videos, {sum(len(v['inp']) for v in vids)} frames")
    return vids


def batches(vids, bs, patch, supervised, rng):
    while True:
        X, Y = [], []
        for _ in range(bs):
            v = vids[rng.integers(len(vids))]
            t = rng.integers(len(v["inp"]))
            _, H, W = v["inp"][t].shape
            ph, pw = min(patch, H), min(patch, W)
            i, j = rng.integers(H - ph + 1), rng.integers(W - pw + 1)
            x = v["inp"][t][:, i:i + ph, j:j + pw]
            y = (v["clean"] if supervised else v["tgt"])[t][:, i:i + ph, j:j + pw]
            if rng.random() < 0.5:                              # left-right flip
                x, y = x[..., ::-1], y[..., ::-1]
            X.append(x.copy()); Y.append(y.copy())
        yield torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(Y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "camus", "dicom"], required=True)
    ap.add_argument("--root", help="CAMUS database_nifti folder or a .dcm file")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--n_videos", type=int, default=64, help="synthetic training videos")
    ap.add_argument("--sim", default="", help="module:function speckle simulator, e.g. sim_new:simulate")
    ap.add_argument("--phantom", default="", help="module:function phantom generator(rng)")
    ap.add_argument("--sim_kw", default="{}", help='JSON kwargs for the simulator, e.g. \'{"temporal_rho": 0.9}\'')
    ap.add_argument("--phantom_kw", default="{}", help='JSON kwargs for the phantom, e.g. \'{"H": 128, "W": 128}\'')
    ap.add_argument("--aug", action="store_true",
                    help="sim-to-real display augmentation (random gamma, slight blur of the input)")
    ap.add_argument("--loss", choices=["l2", "l1"], default="l2",
                    help="l2 = Noise2Noise estimates the mean (unbiased when E[noisy] = clean)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--offsets", default="-3,-2,2,3")
    ap.add_argument("--domain", choices=["log", "linear"], default="linear",
                    help="linear = the (already log-compressed) display image, as in DICOM/CAMUS")
    ap.add_argument("--no_prior", action="store_true", help="ablation: no low-rank channel")
    ap.add_argument("--direct", action="store_true", help="ablation: no residual connection")
    ap.add_argument("--supervised", action="store_true", help="clean targets (synthetic only)")
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--init", default="", help="checkpoint to fine-tune from")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    vids = collect(a)
    in_ch = len(a.offsets.split(",")) + 1
    net = LRTBSN(in_ch, base=a.base, residual=not a.direct).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev)["state"])
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params on {dev}")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    gen = batches(vids, a.bs, a.patch, a.supervised, np.random.default_rng(0))
    t0, run = time.time(), 0.0
    for step in range(1, a.steps + 1):
        x, y = next(gen)
        x, y = x.to(dev), y.to(dev)
        loss = (F.mse_loss if a.loss == "l2" else F.l1_loss)(net(x), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 200 == 0 or step == a.steps:
            print(f"step {step:5d}  loss {run:.4f}  {time.time() - t0:.0f}s", flush=True)
    cfg = {k: v for k, v in vars(a).items()}
    torch.save({"state": net.state_dict(), "cfg": cfg}, os.path.join(a.out, "model.pt"))
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    print("saved", os.path.join(a.out, "model.pt"))


if __name__ == "__main__":
    main()
