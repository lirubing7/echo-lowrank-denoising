"""
Experiment 1: synthetic phantom with known ground truth.

    python experiments/run_synthetic.py --out results/synthetic

Produces CSV of metrics vs rank (linear and log domain) and paper figures.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import lowrank as lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/synthetic")
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--looks", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    clean = lr.synthetic_phantom(T=a.T)
    noisy = lr.add_speckle(clean, looks=a.looks, seed=a.seed)
    cav, myo = lr.lv_masks_from_phantom(T=a.T)
    H, W, T = clean.shape
    ranks = [k for k in [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, T] if k <= T]

    rows, recon = [], {}
    for log_domain in (False, True):
        U, s, Vt, meta = lr.svd_video(noisy, log_domain=log_domain)
        dom = "log" if log_domain else "linear"
        np.save(os.path.join(a.out, f"singular_values_{dom}.npy"), s)
        auto = dict(energy95=lr.rank_energy(s, 0.95),
                    energy99=lr.rank_energy(s, 0.99),
                    gavish_donoho=lr.rank_gavish_donoho(s, H * W, T),
                    elbow=lr.rank_elbow(s))
        print(dom, "auto ranks:", auto)
        for k in ranks:
            x = lr.reconstruct(U, s, Vt, meta, k)
            recon[(dom, k)] = x
            rows.append(dict(
                domain=dom, k=k,
                psnr=lr.psnr(clean, x),
                ssim=lr.ssim_video(clean, x),
                enl_myo=np.mean([lr.enl(x[..., t], myo[..., t]) for t in range(T)]),
                cnr=np.mean([lr.cnr(x[..., t], myo[..., t], cav[..., t]) for t in range(T)]),
                epi=np.mean([lr.edge_preservation_index(clean[..., t], x[..., t]) for t in range(T)]),
                motion_corr=lr.temporal_diff_corr(clean, x),
            ))
        with open(os.path.join(a.out, f"auto_ranks_{dom}.txt"), "w") as f:
            f.write(str(auto) + "\n")

    base = dict(domain="noisy", k=T, psnr=lr.psnr(clean, noisy), ssim=lr.ssim_video(clean, noisy),
                enl_myo=np.mean([lr.enl(noisy[..., t], myo[..., t]) for t in range(T)]),
                cnr=np.mean([lr.cnr(noisy[..., t], myo[..., t], cav[..., t]) for t in range(T)]),
                epi=np.mean([lr.edge_preservation_index(clean[..., t], noisy[..., t]) for t in range(T)]),
                motion_corr=lr.temporal_diff_corr(clean, noisy))
    rows.append(base)
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- Figure: metrics vs rank --------------------------------------
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.2))
    for key, ax, lab in zip(["psnr", "ssim", "epi", "motion_corr"], axs,
                            ["PSNR (dB)", "SSIM", "Edge preservation index", "Motion fidelity (frame-diff corr.)"]):
        for dom, st in (("linear", "o-"), ("log", "s-")):
            r = [x for x in rows if x["domain"] == dom]
            ax.plot([x["k"] for x in r], [x[key] for x in r], st, ms=4, label=dom)
        ax.axhline(base[key], color="gray", ls="--", lw=1, label="noisy")
        ax.set_xscale("log"); ax.set_xlabel("rank k"); ax.set_ylabel(lab)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_metrics_vs_rank.png"), dpi=200)

    # ---- Figure: visual comparison ------------------------------------
    show = [k for k in [1, 3, 5, 10, 20] if k <= T]
    t0 = T // 2
    fig, axs = plt.subplots(1, len(show) + 2, figsize=(2.2 * (len(show) + 2), 2.6))
    axs[0].imshow(clean[..., t0], cmap="gray", vmin=0, vmax=1); axs[0].set_title("clean")
    axs[1].imshow(noisy[..., t0], cmap="gray", vmin=0, vmax=1); axs[1].set_title("noisy")
    for ax, k in zip(axs[2:], show):
        ax.imshow(recon[("log", k)][..., t0], cmap="gray", vmin=0, vmax=1); ax.set_title(f"k={k}")
    for ax in axs: ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_visual.png"), dpi=200)

    # ---- Figure: M-mode (motion over time) -----------------------------
    fig, axs = plt.subplots(1, len(show) + 2, figsize=(2.2 * (len(show) + 2), 2.6))
    for ax, (v, t) in zip(axs, [(clean, "clean"), (noisy, "noisy")] +
                          [(recon[("log", k)], f"k={k}") for k in show]):
        ax.imshow(lr.mmode(v), cmap="gray", vmin=0, vmax=1, aspect="auto")
        ax.set_title(t); ax.set_xlabel("frame"); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_mmode.png"), dpi=200)

    # ---- Figure: singular value spectrum --------------------------------
    fig, ax = plt.subplots(figsize=(4, 3))
    for dom in ("linear", "log"):
        sv = np.load(os.path.join(a.out, f"singular_values_{dom}.npy"))
        ax.semilogy(np.arange(1, len(sv) + 1), sv / sv[0], "o-", ms=3, label=dom)
    ax.set_xlabel("index i"); ax.set_ylabel(r"$\sigma_i/\sigma_1$"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_spectrum.png"), dpi=200)
    print("saved to", a.out)


if __name__ == "__main__":
    main()
