"""
Region-wise processing with expert CAMUS labels (an upper bound: "if segmentation were perfect").

Regions per frame (ED labels for the first half of the half sequence, ES labels for the second):
    valve band  : the mitral valve, inferred geometrically as a band around the junction of
                  the LV cavity (label 1) and the left atrium (label 3)  -> current frame, lightly smoothed
    blood pool  : LV cavity + LA outside the valve band                 -> network (strongest smoothing)
    myocardium  : label 2 outside the valve band                        -> low-rank k=3 (keeps structure)
    everything else                                                     -> hybrid (edge + motion)
Region weights are Gaussian-softened so there are no seams.

    python experiments/region_oracle.py --root ..\\data\\CAMUS_public\\CAMUS_public\\database_nifti --fold 0 ^
        --model runs/sim2real/sup/model.pt --out results/region_oracle
Note: the same labels define the regions and the CNR / speckle / edge ROIs, so this is optimistic.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import data as D  # noqa: E402
import lowrank as lr  # noqa: E402
from evaluate import dump, summarise  # noqa: E402
from infer import denoise, load_model  # noqa: E402
from postprocess import edge_fusion, motion_adaptive  # noqa: E402


def valve_band(lab, spacing_mm, band_mm=4.0, touch_mm=2.0):
    """Band around the LV-LA junction (mitral valve) from one label image."""
    lv, la = lab == 1, lab == 3
    if not lv.any() or not la.any():
        return np.zeros_like(lv)
    it = max(1, int(round(touch_mm / spacing_mm)))
    junction = ndimage.binary_dilation(lv, iterations=it) & ndimage.binary_dilation(la, iterations=it)
    if not junction.any():
        return np.zeros_like(lv)
    return ndimage.binary_dilation(junction, iterations=max(1, int(round(band_mm / spacing_mm))))


def region_maps(ed, es, T, spacing_mm):
    """-> dict of (H, W, T) bool masks: valve, blood, myo."""
    out = {k: [] for k in ("valve", "blood", "myo")}
    cache = {}
    for t in range(T):
        lab = ed if (t < T / 2 or es is None) else es
        key = id(lab)
        if key not in cache:
            v = valve_band(lab, spacing_mm)
            cache[key] = dict(valve=v, blood=((lab == 1) | (lab == 3)) & ~v, myo=(lab == 2) & ~v)
        for k in out:
            out[k].append(cache[key][k])
    return {k: np.stack(v, -1) for k, v in out.items()}


def region_fuse(sources, masks, soft=2.0):
    """sources: dict region -> video, plus 'rest'. Soft, normalised blending."""
    w = {k: ndimage.gaussian_filter(masks[k].astype(float), (soft, soft, 0)) for k in masks}
    w_rest = np.clip(1 - sum(w.values()), 0, 1)
    tot = sum(w.values()) + w_rest + 1e-12
    out = w_rest * sources["rest"]
    for k in masks:
        out = out + w[k] * sources[k]
    return np.clip(out / tot, 0, 1)


def main():
    import run_camus
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--model", required=True)
    ap.add_argument("--target_mm", type=float, default=0.3)
    ap.add_argument("--out", default="results/region_oracle")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    net, cfg, dev = load_model(a.model)
    _, test = D.camus_split(a.root, a.fold)
    rows = []
    for i, p in enumerate(test):
        try:
            vid, ed, es = D.load_camus_video(p, scale=1.0)
        except FileNotFoundError:
            continue
        if ed is None:
            continue
        sp = D.camus_spacing(p)
        T = vid.shape[-1]
        y = denoise(net, cfg, dev, vid, spacing_mm=sp, target_mm=a.target_mm)
        U, s, Vt, meta = lr.svd_video(vid, log_domain=False)
        L2, L3 = lr.reconstruct(U, s, Vt, meta, 2), lr.reconstruct(U, s, Vt, meta, 3)
        hyb = motion_adaptive(edge_fusion(y, L3)[0], vid, L3)[0]
        masks = region_maps(ed, es, T, float(np.mean(sp)))
        cur = ndimage.gaussian_filter(vid, (1, 1, 0))
        reg = region_fuse(dict(valve=cur, blood=y, myo=L3, rest=hyb), masks)
        meth = {"original": vid, "LR linear k=2": L2, "LR linear k=3": L3, "network": y,
                "hybrid (edge + motion)": hyb, "region oracle (labels + valve band)": reg}
        pid = os.path.basename(p)
        for m, x in meth.items():
            rows.append(dict(patient=pid, method=m, **run_camus.evaluate(vid, x, ed, es)))
        if i < 3:
            col = int(np.mean(np.nonzero(masks["valve"][..., 0])[1])) if masks["valve"][..., 0].any() \
                else vid.shape[1] // 2
            fig, axs = plt.subplots(2, len(meth) + 1, figsize=(2.6 * (len(meth) + 1), 5.4))
            axs[0, 0].imshow(vid[..., 0], cmap="gray", vmin=0, vmax=1)
            axs[0, 0].contour(masks["valve"][..., 0], [0.5], colors="r", linewidths=0.8)
            axs[0, 0].contour(masks["blood"][..., 0], [0.5], colors="c", linewidths=0.6)
            axs[0, 0].contour(masks["myo"][..., 0], [0.5], colors="y", linewidths=0.6)
            axs[0, 0].set_title("regions (red = valve band)", fontsize=8)
            axs[1, 0].axis("off")
            for j, (m, x) in enumerate(meth.items(), 1):
                axs[0, j].imshow(x[..., 0], cmap="gray", vmin=0, vmax=1)
                axs[0, j].axvline(col, color="y", lw=0.5)
                axs[0, j].set_title(m, fontsize=7)
                axs[1, j].imshow(x[:, col, :], cmap="gray", vmin=0, vmax=1, aspect="auto")
            for ax in axs.ravel():
                ax.set_xticks([]); ax.set_yticks([])
            fig.tight_layout(); fig.savefig(os.path.join(a.out, f"fig_{pid}.png"), dpi=150); plt.close(fig)
        print(f"[{i + 1}/{len(test)}] {pid}", flush=True)
    dump(os.path.join(a.out, "metrics.csv"), rows)
    summary = summarise(rows)
    dump(os.path.join(a.out, "summary.csv"), summary)
    for r in summary:
        print(f"{r['method']:40s} " + "  ".join(f"{k}={v:.3f}" for k, v in r.items() if k != "method"))


if __name__ == "__main__":
    main()
