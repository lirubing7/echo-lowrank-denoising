"""
Compare LR-TBSN with the low-rank baseline using the project's existing metrics.

    python dl/evaluate.py --data synthetic --models runs/syn_ss/model.pt runs/syn_sup/model.pt --out results/dl_synthetic
    python dl/evaluate.py --data camus --root <CAMUS>/database_nifti --fold 0 --models runs/camus_f0/model.pt --out results/dl_camus
    python dl/evaluate.py --data dicom --root 002A.dcm --models runs/camus_f0/model.pt runs/dicom/model.pt --out results/dl_dicom

Writes metrics.csv (one row per method[, patient]), summary.csv (means) and figures.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import data as D  # noqa: E402
import lowrank as lr  # noqa: E402
from infer import denoise, load_model  # noqa: E402


def lowrank_methods(vid, ranks, domain="linear"):
    U, s, Vt, meta = lr.svd_video(vid, log_domain=(domain == "log"))
    return {f"LR {domain} k={k}": lr.reconstruct(U, s, Vt, meta, k) for k in ranks if k < vid.shape[-1]}


FUSION_K = 3


def dl_methods(models, vid, spacing=None, target_mm=None, fusion=True):
    """Network outputs, plus each fused with the rank-3 low-rank reconstruction at edges
    (postprocess.edge_fusion: network in flat regions, low-rank on walls/valves)."""
    from postprocess import edge_fusion, motion_adaptive
    out = {}
    lrk = None
    for name, (net, cfg, dev) in models.items():
        y = denoise(net, cfg, dev, vid, spacing_mm=spacing, target_mm=target_mm)
        out[name] = y
        if fusion:
            if lrk is None:
                U, s, Vt, meta = lr.svd_video(vid, log_domain=False)
                lrk = lr.reconstruct(U, s, Vt, meta, FUSION_K)
            fused = edge_fusion(y, lrk)[0]
            out[f"{name} + LR{FUSION_K} edge fusion"] = fused
            out[f"{name} + hybrid (edge + motion)"] = motion_adaptive(fused, vid, lrk)[0]
    return out


def syn_metrics(clean, x, cav, myo):
    T = clean.shape[-1]
    return dict(psnr=lr.psnr(clean, x), ssim=lr.ssim_video(clean, x),
                enl_myo=float(np.mean([lr.enl(x[..., t], myo[..., t]) for t in range(T)])),
                cnr=float(np.mean([lr.cnr(x[..., t], myo[..., t], cav[..., t]) for t in range(T)])),
                epi=float(np.mean([lr.edge_preservation_index(clean[..., t], x[..., t]) for t in range(T)])),
                motion_corr=lr.temporal_diff_corr(clean, x))


def figure(vid, methods, out, t=None, col=None, title=""):
    names = ["original"] + list(methods)
    vids = [vid] + list(methods.values())
    t = vid.shape[-1] // 2 if t is None else t
    col = vid.shape[1] // 2 if col is None else col
    fig, axs = plt.subplots(2, len(names), figsize=(2.6 * len(names), 5.4))
    for i, (n, v) in enumerate(zip(names, vids)):
        axs[0, i].imshow(v[..., t], cmap="gray", vmin=0, vmax=1)
        axs[0, i].axvline(col, color="y", lw=0.6)
        axs[0, i].set_title(n, fontsize=8)
        axs[1, i].imshow(lr.mmode(v, col), cmap="gray", vmin=0, vmax=1, aspect="auto")
        for ax in axs[:, i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def tradeoff(summary, xkey, ykey, out, xlabel, ylabel):
    """Low-rank ranks as a curve, each DL model as a point."""
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    lrs = [r for r in summary if r["method"].startswith("LR ")]
    ax.plot([r[xkey] for r in lrs], [r[ykey] for r in lrs], "o-", color="gray", label="low-rank (k)")
    for r in lrs:
        ax.annotate(r["method"].split("k=")[1], (r[xkey], r[ykey]), fontsize=7)
    for r in summary:
        if r["method"] == "original":
            ax.plot(r[xkey], r[ykey], "k*", ms=10, label="original")
        elif not r["method"].startswith("LR "):
            ax.plot(r[xkey], r[ykey], "s", ms=8, label=r["method"])
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def dump(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def summarise(rows):
    out = []
    for m in dict.fromkeys(r["method"] for r in rows):
        rr = [r for r in rows if r["method"] == m]
        s = {"method": m}
        for k, v in rr[0].items():
            if isinstance(v, (int, float, np.floating)) and k not in ("T",):
                s[k] = float(np.nanmean([r[k] for r in rr]))
        out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["synthetic", "camus", "dicom"], required=True)
    ap.add_argument("--root")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--sim", default="", help="module:function, e.g. speckle_sim:simulate")
    ap.add_argument("--phantom", default="speckle_sim:phantom")
    ap.add_argument("--sim_kw", default="{}")
    ap.add_argument("--phantom_kw", default="{}")
    ap.add_argument("--target_mm", type=float, default=0.0,
                    help="pixel size the models were trained at (0.3 for speckle_sim); real data are "
                         "resampled to it before denoising and back afterwards. 0 = no resampling")
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = a.names or [os.path.basename(os.path.dirname(p)) for p in a.models]
    models = {n: load_model(p) for n, p in zip(names, a.models)}
    rows = []

    if a.data == "synthetic":
        if a.sim:   # new simulator: fixed random phantom, PSF-blurred reference as ground truth
            import json
            ph_fn = D.load_fn(a.phantom)
            raw, obj = ph_fn(np.random.default_rng(0), return_obj=True, **json.loads(a.phantom_kw))
            noisy, clean = D.load_fn(a.sim)(raw, seed=0, return_reference=True, **json.loads(a.sim_kw))
            mk = [obj.masks(t, 2) for t in range(raw.shape[-1])]
            cav, myo = np.stack([m[0] for m in mk], -1), np.stack([m[1] for m in mk], -1)
        else:       # old phantom + frame-independent speckle (same as run_synthetic.py)
            clean = lr.synthetic_phantom(T=40)
            noisy = D.default_speckle(clean, seed=0)
            cav, myo = lr.lv_masks_from_phantom(T=40)
        meth = {"original": noisy, **lowrank_methods(noisy, [2, 3, 4, 5, 6, 8, 10]),
                **dl_methods(models, noisy)}
        for m, x in meth.items():
            rows.append(dict(method=m, **syn_metrics(clean, x, cav, myo)))
            print(f"{m:22s} " + "  ".join(f"{k}={v:.3f}" for k, v in rows[-1].items() if k != "method"))
        show = {k: v for k, v in meth.items() if k in ("LR linear k=3", "LR linear k=5") or k.endswith("hybrid (edge + motion)") or k in models}
        figure(noisy, {"clean": clean, **show}, os.path.join(a.out, "fig_example.png"))
        summary = rows
        tradeoff(summary, "epi", "psnr", os.path.join(a.out, "fig_tradeoff.png"), "EPI", "PSNR (dB)")
        tradeoff(summary, "motion_corr", "ssim", os.path.join(a.out, "fig_tradeoff_motion.png"),
                 "motion fidelity", "SSIM")

    elif a.data == "camus":
        import run_camus
        _, test = D.camus_split(a.root, a.fold)
        for i, p in enumerate(test):
            try:
                vid, ed, es = D.load_camus_video(p, scale=a.scale)
            except FileNotFoundError:
                continue
            meth = {"original": vid, **lowrank_methods(vid, [1, 2, 3, 5, 8, 10]),
                    **dl_methods(models, vid, (D.camus_spacing(p)[0] / a.scale, D.camus_spacing(p)[1] / a.scale),
                                 a.target_mm)}
            pid = os.path.basename(p)
            for m, x in meth.items():
                rows.append(dict(patient=pid, method=m, **run_camus.evaluate(vid, x, ed, es)))
            if i == 0:
                col = int(np.mean(np.nonzero(ed == 1)[1])) if ed is not None else None
                show = {k: v for k, v in meth.items() if k in ("LR linear k=3", "LR linear k=5") or k.endswith("hybrid (edge + motion)") or k in models}
                figure(vid, show, os.path.join(a.out, "fig_example.png"), t=0, col=col, title=pid)
            print(f"[{i + 1}/{len(test)}] {pid}", flush=True)
        summary = summarise(rows)
        tradeoff(summary, "edge_endo", "si_myo", os.path.join(a.out, "fig_tradeoff.png"),
                 "endocardial edge strength", "speckle index (myocardium)")
        tradeoff(summary, "flow_corr", "cnr", os.path.join(a.out, "fig_tradeoff_motion.png"),
                 "optical-flow corr.", "CNR")

    else:
        import run_dicom
        vid, _ = lr.load_philips3d_dicom(a.root, mode="apical", scale=1.0)
        vid = vid.astype(np.float64)
        sector = lr.sector_mask(vid)
        meth = {"original": vid, **lowrank_methods(vid, [1, 2, 3, 5, 8, 10]),
                **dl_methods(models, vid, D.dicom_spacing(a.root), a.target_mm)}
        for m, x in meth.items():
            rows.append(dict(method=m, **run_dicom.metrics2d(vid, x, sector)))
            print(f"{m:22s} " + "  ".join(f"{k}={v:.3f}" for k, v in rows[-1].items() if k != "method"))
        show = {k: v for k, v in meth.items() if k in ("LR linear k=3", "LR linear k=5") or k.endswith("hybrid (edge + motion)") or k in models}
        figure(vid, show, os.path.join(a.out, "fig_example.png"))
        summary = rows
        tradeoff(summary, "epi", "si_local", os.path.join(a.out, "fig_tradeoff.png"), "EPI", "local speckle index")

    dump(os.path.join(a.out, "metrics.csv"), rows)
    dump(os.path.join(a.out, "summary.csv"), summary)
    print("saved to", a.out)


if __name__ == "__main__":
    main()
