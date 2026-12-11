"""
Figures and valve-region numbers for the ICIP paper, from the trained GPU model.

    python analysis/paper_figs.py --model runs/sim2real/sup/model.pt ^
        --dicom "<recording>.dcm" ^
        --camus ..\\data\\CAMUS_public\\CAMUS_public\\database_nifti --patient patient0006 ^
        --ann results/annotations/002A_valve.csv --out paper/figs
Writes paper/figs/fig_compare.pdf (+.png) and paper/figs/valve_metrics.json.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse, csv, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from scipy import ndimage
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import lowrank as lr, data as D
from infer import load_model, denoise
from postprocess import edge_fusion, motion_adaptive, _grad2d


def methods(net, cfg, dev, vid, spacing):
    y = denoise(net, cfg, dev, vid, spacing_mm=spacing, target_mm=0.3)
    U, s, Vt, meta = lr.svd_video(vid, log_domain=False)
    L3 = lr.reconstruct(U, s, Vt, meta, 3)
    B = motion_adaptive(edge_fusion(y, L3)[0], vid, L3)[0]
    return {"Original": vid, "Low-rank ($k$=3)": L3, "Network": y, "Hybrid B": B}


def valve_metrics(meth, vid, ann, dz, dx):
    pts = {}
    for r in csv.DictReader(open(ann)):
        pts.setdefault(int(r["frame"]), {})[r["point"]] = (float(r["row"]), float(r["col"]))
    rr, cc = np.mgrid[0:vid.shape[0], 0:vid.shape[1]]
    rois = {}
    for t, p in pts.items():
        d = np.min([np.hypot((rr - q[0]) * dz, (cc - q[1]) * dx) for q in p.values()], 0)
        rois[t] = d < 3.0
    roiT = np.stack(list(rois.values())).any(0)
    out = {}
    for k, v in meth.items():
        g = _grad2d(v, 1.0)
        sharp = float(np.mean([g[..., t][m].mean() for t, m in rois.items()]))
        a, b = np.diff(vid, axis=-1)[roiT].ravel(), np.diff(v, axis=-1)[roiT].ravel()
        a, b = a - a.mean(), b - b.mean()
        out[k] = dict(sharpness=sharp, tcorr=float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())))
    return out


def panel(axs_img, axs_mm, meth, t, col, aspect, crop=None):
    for j, (k, v) in enumerate(meth.items()):
        im = v[..., t] if crop is None else v[crop[0]:crop[1], crop[2]:crop[3], t]
        axs_img[j].imshow(im, cmap="gray", vmin=0, vmax=1, aspect=aspect)
        c = col if crop is None else col - crop[2]
        axs_img[j].axvline(c, color="w", lw=0.5, ls="--")
        axs_mm[j].imshow(v[:, col, :] if crop is None else v[crop[0]:crop[1], col, :], cmap="gray",
                         vmin=0, vmax=1, aspect="auto")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--dicom", required=True)
    ap.add_argument("--camus", required=True); ap.add_argument("--patient", default="patient0006")
    ap.add_argument("--ann", default=""); ap.add_argument("--out", default="paper/figs")
    ap.add_argument("--dicom_col", type=int, default=120)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    net, cfg, dev = load_model(a.model)
    vid, _ = lr.load_philips3d_dicom(a.dicom, "apical"); vid = vid.astype(float)
    dz, dx = D.dicom_spacing(a.dicom)
    md = methods(net, cfg, dev, vid, (dz, dx))
    res = {}
    if a.ann and os.path.exists(a.ann):
        res["valve_002A"] = valve_metrics(md, vid, a.ann, dz, dx)
    p = os.path.join(a.camus, a.patient)
    cv, ed, es = D.load_camus_video(p, scale=1.0)
    mc = methods(net, cfg, dev, cv, D.camus_spacing(p))
    ccol = int(np.mean(np.nonzero(ed == 1)[1])) if ed is not None else cv.shape[1] // 2
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, axs = plt.subplots(4, 4, figsize=(7.0, 6.4), gridspec_kw=dict(height_ratios=[1.25, 0.6, 1.25, 0.6]))
    panel(axs[0], axs[1], mc, 0, ccol, "auto")
    panel(axs[2], axs[3], md, vid.shape[-1] // 2, a.dicom_col, dz / dx, crop=(60, 200, 40, 190))
    for j, k in enumerate(mc):
        axs[0, j].set_title(k, fontsize=9)
    axs[0, 0].set_ylabel("CAMUS", fontsize=9); axs[1, 0].set_ylabel("M-mode", fontsize=8)
    axs[2, 0].set_ylabel("3D echo (slice)", fontsize=9); axs[3, 0].set_ylabel("M-mode", fontsize=8)
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.3, h_pad=0.3, w_pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_compare.{ext}"), dpi=300)
    json.dump(res, open(os.path.join(a.out, "valve_metrics.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
