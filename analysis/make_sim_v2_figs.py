"""Paper / slide figures for the calibrated speckle simulation (results/sim_v2).

    python analysis/make_sim_v2_figs.py
Writes to results/sim_v2/:
  fig_paper_example.png    reference / speckle / k=1,3,5,10 (linear) + M-mode row (rep 0 of run_sim_v2, T=40)
  fig_paper_coherence.png  (a) PSNR gain vs myocardial lag-1 correlation, (b) speckle-index change at k=3
  fig_paper_rank.png       PSNR / SSIM / edge / motion vs rank (linear and log), mean over the 3 reps
  fig_paper_calib.png      CAMUS crop vs simulated crop at the same display scale
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage

import lowrank as lr
import speckle_sim as ss
import speckle_stats as st

OUT = "results/sim_v2"
P = dict(rho=0.88, p_blood=0.2, dr=75.0, fwhm_ax=2.1, fwhm_lat=1.6, fwhm_lat_deep=4.5, T=40)
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.linewidth": 0.6})


def case(seed=0):
    psf = dict(fwhm_ax_mm=P["fwhm_ax"], fwhm_lat_mm=P["fwhm_lat"], fwhm_lat_deep_mm=P["fwhm_lat_deep"])
    ph = ss.SpeckleLVPhantom(T=P["T"], seed=seed, dr_db=P["dr"], **psf)
    clean = ss.clean_render(ph)
    noisy, ref = ss.simulate(clean, seed=seed + 1000, temporal_rho=P["rho"], p_blood=P["p_blood"],
                             dr_db=P["dr"], return_reference=True, **psf)
    return ph, noisy, ref


def fig_example():
    ph, noisy, ref = case(0)
    U, s, Vt, meta = lr.svd_video(noisy, log_domain=False)
    ks = [1, 3, 5, 10]
    panels = [(ref, "reference"), (noisy, "speckled")] + [(lr.reconstruct(U, s, Vt, meta, k), f"$k={k}$") for k in ks]
    t0 = P["T"] // 2
    col = 128
    fig, ax = plt.subplots(2, len(panels), figsize=(7.16, 2.75), gridspec_kw=dict(height_ratios=[1, 0.62]))
    for j, (v, ttl) in enumerate(panels):
        ax[0, j].imshow(v[..., t0], cmap="gray", vmin=0, vmax=1, extent=[0, 76.8, 76.8, 0])
        ax[0, j].set_title(ttl, fontsize=9); ax[0, j].axis("off")
        if j == 0:
            ax[0, j].axvline(col * 0.3, color="#f2b134", lw=0.7)
        ax[1, j].imshow(v[:, col, :], cmap="gray", vmin=0, vmax=1, aspect="auto", extent=[0, P["T"], 76.8, 0])
        ax[1, j].set_xticks([0, 20, 40]); ax[1, j].tick_params(labelsize=7, length=2)
        ax[1, j].set_xlabel("frame", fontsize=8)
        if j == 0:
            ax[1, j].set_ylabel("depth (mm)", fontsize=8)
        else:
            ax[1, j].set_yticks([])
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.4)
    fig.savefig(f"{OUT}/fig_paper_example.png", dpi=300); plt.close(fig)


def fig_coherence():
    rs = pd.read_csv(f"{OUT}/rho_sweep.csv").groupby("rho").mean(numeric_only=True)
    tc = pd.read_csv(f"{OUT}/rho_tcorr_camus_estimator.csv").groupby("rho").mean(numeric_only=True)
    x = tc.loc[rs.index, "myo_lag1"].values
    rk = pd.read_csv(f"{OUT}/rank_sweep.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.16, 2.4))
    ax[0].plot(x, rs.psnr_best - rs.psnr_noisy, "o-", color="#1f3a5f", ms=4, label="best $k$")
    ax[0].plot(x, rs.dpsnr_k3, "s--", color="#c0504d", ms=4, label="$k=3$")
    ax[0].set_ylabel("PSNR gain (dB)")
    ax[1].plot(x, rs.dsi_k3, "s--", color="#c0504d", ms=4)
    ax[1].set_ylabel("speckle-index change at $k=3$ (%)")
    for a in ax:
        a.axvline(0.47, color="gray", ls=":", lw=1)
        a.set_xlabel("myocardial lag-1 speckle correlation")
        a.grid(alpha=0.3, lw=0.5)
    ylim = ax[0].get_ylim()
    ax[0].text(0.475, ylim[0] + 0.93 * (ylim[1] - ylim[0]), "CAMUS 0.47", fontsize=7, color="gray")
    ylim = ax[1].get_ylim()
    ax[1].text(0.475, ylim[0] + 0.07 * (ylim[1] - ylim[0]), "CAMUS 0.47", fontsize=7, color="gray")
    for q, xx, yy in zip(rs.index, x, rs.psnr_best - rs.psnr_noisy):
        if q in (0.0, 0.9, 1.0):
            ax[0].annotate(f"$\\rho$={q:g}", (xx, yy), textcoords="offset points",
                           xytext=(4, -11) if q == 0.0 else (3, 4), fontsize=7)
    ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title("(a)", fontsize=9, loc="left"); ax[1].set_title("(b)", fontsize=9, loc="left")
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/fig_paper_coherence.png", dpi=300); plt.close(fig)


def fig_rank():
    rk = pd.read_csv(f"{OUT}/rank_sweep.csv")
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.9))
    for key, ax, lab in zip(["psnr", "ssim", "edge", "motion"], axs,
                            ["PSNR (dB)", "SSIM", "endocardial edge ratio", "motion fidelity"]):
        for dom, stl, c in (("linear", "o-", "#1f3a5f"), ("log", "s--", "#c0504d")):
            m = rk[rk.domain == dom].groupby("k")[key].mean()
            ax.plot(m.index, m.values, stl, ms=3, lw=1, color=c, label=dom)
        ax.axhline(rk[rk.domain == "noisy"][key].mean(), color="gray", ls=":", lw=1, label="speckled")
        ax.set_xscale("log"); ax.set_xlabel("rank $k$"); ax.set_title(lab, fontsize=8)
        ax.tick_params(labelsize=7); ax.grid(alpha=0.3, lw=0.5)
    axs[0].legend(fontsize=6, frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/fig_paper_rank.png", dpi=300); plt.close(fig)


def fig_calib():
    p = sorted(glob.glob(os.path.join(st.DB, "patient*")))[0]
    vid, ed, es, fr, sp = st.load_camus_gray(p)
    # 30 x 30 mm window centred on the septal myocardium, fully inside the sector
    myo = ndimage.binary_erosion(ed == 2, iterations=3)
    sector = ndimage.binary_erosion(vid[..., 0] > 0, iterations=60)
    ys, xs = np.nonzero(myo & sector)
    mid = np.abs(ys - np.median(ys)) < 10           # septum at mid depth
    i = np.argmin(np.where(mid, xs, 10 ** 6))
    h = int(round(15 / sp))
    cy, cx = ys[i], xs[i] + 10
    cam = vid[cy - h:cy + h, cx - h:cx + h, 0]
    ph, noisy, _ = case(0)
    sim = noisy[..., 0] * 255
    _, m0 = ph.masks(0, 3)
    ys, xs = np.nonzero(m0); i = np.argmin(xs)
    hs = int(round(15 / 0.3)); sy, sx = ys[i], xs[i] + 10
    sz = sim[sy - hs:sy + hs, sx - hs:sx + hs]
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.95))
    for a, im, s_, t in ((ax[0], cam, sp, "CAMUS (patient0001, ED)"), (ax[1], sz, 0.3, "simulation")):
        a.imshow(im, cmap="gray", vmin=0, vmax=255, extent=[0, im.shape[1] * s_, im.shape[0] * s_, 0],
                 interpolation="nearest")
        a.set_title(t, fontsize=8); a.tick_params(labelsize=6, length=2)
        a.set_xlabel("mm", fontsize=7)
    ax[0].set_ylabel("mm", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/fig_paper_calib.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    fig_example(); fig_coherence(); fig_rank(); fig_calib()
    print("saved")
