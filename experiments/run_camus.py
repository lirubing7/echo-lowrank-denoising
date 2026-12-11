"""
Experiment 2: real echocardiography (CAMUS, no clean ground truth).

    python experiments/run_camus.py --data /path/to/CAMUS/database_nifti --n 50 --out results/camus

All metrics are computed on the reconstruction, using the expert ED/ES
segmentations as regions of interest. "Preservation" metrics compare the
reconstruction with the original (unfiltered) sequence.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import csv
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

import lowrank as lr


def frame_metrics(img, gt):
    """No-reference metrics on one annotated frame."""
    cav, myo = gt == 1, gt == 2
    return dict(cnr=lr.cnr(img, myo, cav),
                si_myo=lr.speckle_index(img, myo),
                edge_endo=lr.edge_strength(img, cav))


def evaluate(orig, x, ed, es):
    m = {}
    for name, gt, t in (("ED", ed, 0), ("ES", es, -1)):
        if gt is None:
            continue
        for key, v in frame_metrics(x[..., t], gt).items():
            m.setdefault(key, []).append(v)
    m = {k: float(np.mean(v)) for k, v in m.items()}
    # structure / motion preservation w.r.t. the original sequence
    wall = (ed == 2) | (es == 2) if ed is not None else None
    m["epi_wall"] = float(np.mean([lr.edge_preservation_index(orig[..., t], x[..., t],
                                   ndimage.binary_dilation(wall, iterations=5))
                                   for t in range(orig.shape[-1])])) if wall is not None else np.nan
    band = ((ed == 1) ^ (es == 1)) if ed is not None and es is not None else None
    m["lv_profile_corr"] = lr.motion_preservation(orig, x, band) if band is not None else np.nan
    m["flow_corr"] = lr.flow_preservation(orig, x)
    m["residual"] = lr.relative_residual(orig, x)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing patientXXXX/ subfolders")
    ap.add_argument("--view", default="4CH")
    ap.add_argument("--n", type=int, default=50, help="number of patients")
    ap.add_argument("--patients", default="",
                    help="comma-separated patient ids (e.g. patient0101,patient0107); overrides --n")
    ap.add_argument("--scale", type=float, default=0.5, help="spatial downsampling for speed")
    ap.add_argument("--out", default="results/camus")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if a.patients:
        pats = [os.path.join(a.data, p.strip()) for p in a.patients.split(",") if p.strip()]
    else:
        pats = sorted(glob.glob(os.path.join(a.data, "patient*")))[: a.n]
    ranks = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]
    rows, auto_rows = [], []
    for i, p in enumerate(pats):
        try:
            vid, ed, es = lr.load_camus(p, a.view)
        except FileNotFoundError as e:
            print("skip", e)
            continue
        if a.scale != 1:
            vid = ndimage.zoom(vid, (a.scale, a.scale, 1), order=1)
            ed = None if ed is None else ndimage.zoom(ed, a.scale, order=0)
            es = None if es is None else ndimage.zoom(es, a.scale, order=0)
        H, W, T = vid.shape
        pid = os.path.basename(p)
        base = evaluate(vid, vid, ed, es)
        rows.append(dict(patient=pid, domain="original", k=T, T=T, **base))
        for log_domain in (False, True):
            dom = "log" if log_domain else "linear"
            U, s, Vt, meta = lr.svd_video(vid, log_domain)
            auto_rows.append(dict(patient=pid, domain=dom, T=T,
                                  energy95=lr.rank_energy(s, .95),
                                  energy99=lr.rank_energy(s, .99),
                                  gavish_donoho=lr.rank_gavish_donoho(s, H * W, T),
                                  elbow=lr.rank_elbow(s)))
            for k in [k for k in ranks if k < T]:
                x = lr.reconstruct(U, s, Vt, meta, k)
                rows.append(dict(patient=pid, domain=dom, k=k, T=T, **evaluate(vid, x, ed, es)))
            if i == 0 and log_domain:
                example_figures(vid, U, s, Vt, meta, ed, a.out)
        print(f"[{i + 1}/{len(pats)}] {pid}  T={T}")

    def dump(name, rr):
        with open(os.path.join(a.out, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader(); w.writerows(rr)
    dump("metrics_per_patient.csv", rows)
    dump("auto_ranks.csv", auto_rows)
    summary_figures(rows, a.out)
    print("saved to", a.out)


def example_figures(vid, U, s, Vt, meta, ed, out):
    show = [1, 3, 5, 10]
    t0 = 0
    col = int(np.mean(np.nonzero(ed == 1)[1])) if ed is not None else vid.shape[1] // 2
    recs = [(vid, "original")] + [(lr.reconstruct(U, s, Vt, meta, k), f"k={k}") for k in show
                                  if k < vid.shape[-1]]
    fig, axs = plt.subplots(2, len(recs), figsize=(2.4 * len(recs), 5))
    for j, (v, t) in enumerate(recs):
        axs[0, j].imshow(v[..., t0], cmap="gray", vmin=0, vmax=1); axs[0, j].set_title(t)
        axs[0, j].axvline(col, color="y", lw=0.6)
        axs[0, j].axis("off")
        axs[1, j].imshow(lr.mmode(v, col), cmap="gray", vmin=0, vmax=1, aspect="auto")
        axs[1, j].set_xlabel("frame"); axs[1, j].set_yticks([])
    axs[1, 0].set_ylabel("M-mode (yellow line)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_example.png"), dpi=200)

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.semilogy(np.arange(1, len(s) + 1), s / s[0], "o-", ms=3)
    ax.set_xlabel("index i"); ax.set_ylabel(r"$\sigma_i/\sigma_1$")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_spectrum.png"), dpi=200)


def summary_figures(rows, out):
    keys = [("cnr", "CNR (myo vs cavity)"), ("si_myo", "Speckle index (myo)"),
            ("edge_endo", "Endocardial edge strength"), ("epi_wall", "Edge preservation"),
            ("lv_profile_corr", "LV motion corr."), ("flow_corr", "Optical-flow corr.")]
    orig = [r for r in rows if r["domain"] == "original"]
    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    summ = []
    for (key, lab), ax in zip(keys, axs.ravel()):
        for dom, st in (("linear", "o-"), ("log", "s-")):
            ks = sorted({r["k"] for r in rows if r["domain"] == dom})
            mu = [np.nanmean([r[key] for r in rows if r["domain"] == dom and r["k"] == k]) for k in ks]
            sd = [np.nanstd([r[key] for r in rows if r["domain"] == dom and r["k"] == k]) for k in ks]
            ax.errorbar(ks, mu, yerr=sd, fmt=st, ms=4, capsize=2, label=dom)
            for k, m_, s_ in zip(ks, mu, sd):
                summ.append(dict(metric=key, domain=dom, k=k, mean=m_, std=s_))
        ax.axhline(np.nanmean([r[key] for r in orig]), color="gray", ls="--", lw=1, label="original")
        ax.set_xscale("log"); ax.set_xlabel("rank k"); ax.set_title(lab, fontsize=10)
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_metrics_vs_rank.png"), dpi=200)

    # trade-off: denoising (speckle index drop) vs preservation (optical-flow corr)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    for dom, st in (("linear", "o-"), ("log", "s-")):
        ks = sorted({r["k"] for r in rows if r["domain"] == dom})
        sx = [np.nanmean([r["si_myo"] for r in rows if r["domain"] == dom and r["k"] == k]) for k in ks]
        fy = [np.nanmean([r["epi_wall"] for r in rows if r["domain"] == dom and r["k"] == k]) for k in ks]
        ax.plot(sx, fy, st, ms=4, label=dom)
        for k, x_, y_ in zip(ks, sx, fy):
            ax.annotate(str(k), (x_, y_), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("speckle index in myocardium (lower = smoother)")
    ax.set_ylabel("edge preservation")
    ax.legend(); fig.tight_layout(); fig.savefig(os.path.join(out, "fig_tradeoff.png"), dpi=200)

    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)


if __name__ == "__main__":
    main()
