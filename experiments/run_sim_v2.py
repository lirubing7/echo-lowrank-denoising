"""
Experiment 1 (v2): physically based speckle simulation.
Part A: rank sweep (linear / log) at the calibrated temporal correlation.
Part B: sweep of speckle temporal correlation rho.
Part C: full cycle vs half cycle (ED->ES, like CAMUS).
Metrics are against the speckle-free reference.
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
import speckle_sim as ss

RANKS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30]


def edge_ratio(x, ref, cav):
    T = x.shape[-1]
    return float(np.mean([lr.edge_strength(x[..., t], cav[..., t], sigma=2.0) /
                          lr.edge_strength(ref[..., t], cav[..., t], sigma=2.0) for t in range(T)]))


def sweep(noisy, ref, cav, myo, domains=("linear", "log")):
    T = noisy.shape[-1]
    rows = []
    base = dict(domain="noisy", k=T, psnr=lr.psnr(ref, noisy), ssim=lr.ssim_video(ref, noisy),
                epi=float(np.mean([lr.edge_preservation_index(ref[..., t], noisy[..., t]) for t in range(T)])),
                motion=lr.temporal_diff_corr(ref, noisy), edge=edge_ratio(noisy, ref, cav),
                si_myo=float(np.mean([lr.speckle_index(noisy[..., t], myo[..., t]) for t in range(T)])),
                cnr=float(np.mean([lr.cnr(noisy[..., t], myo[..., t], cav[..., t]) for t in range(T)])))
    rows.append(base)
    recon = {}
    for dom in domains:
        U, s, Vt, meta = lr.svd_video(noisy, log_domain=(dom == "log"))
        for k in [k for k in RANKS if k < T]:
            x = lr.reconstruct(U, s, Vt, meta, k)
            recon[(dom, k)] = x
            rows.append(dict(domain=dom, k=k, psnr=lr.psnr(ref, x), ssim=lr.ssim_video(ref, x),
                             epi=float(np.mean([lr.edge_preservation_index(ref[..., t], x[..., t]) for t in range(T)])),
                             motion=lr.temporal_diff_corr(ref, x), edge=edge_ratio(x, ref, cav),
                             si_myo=float(np.mean([lr.speckle_index(x[..., t], myo[..., t]) for t in range(T)])),
                             cnr=float(np.mean([lr.cnr(x[..., t], myo[..., t], cav[..., t]) for t in range(T)]))))
    return rows, recon


def make_case(seed, T, half, rho, a):
    psf = dict(fwhm_ax_mm=a.fwhm_ax, fwhm_lat_mm=a.fwhm_lat, fwhm_lat_deep_mm=a.fwhm_lat_deep)
    ph = ss.SpeckleLVPhantom(T=T, half_cycle=half, seed=seed, dr_db=a.dr, **psf)
    clean = ss.clean_render(ph)
    noisy, ref = ss.simulate(clean, seed=seed + 1000, temporal_rho=rho, p_blood=a.p_blood,
                             dr_db=a.dr, return_reference=True, **psf)
    cav = np.stack([ph.masks(t, 3)[0] for t in range(T)], -1)
    myo = np.stack([ph.masks(t, 3)[1] for t in range(T)], -1)
    return ph, clean, noisy, ref, cav, myo


def dump(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/sim_v2")
    ap.add_argument("--rho", type=float, default=0.9)
    ap.add_argument("--fwhm_ax", type=float, default=1.3)
    ap.add_argument("--fwhm_lat", type=float, default=1.8)
    ap.add_argument("--fwhm_lat_deep", type=float, default=None)
    ap.add_argument("--p_blood", type=float, default=0.8)
    ap.add_argument("--dr", type=float, default=50.0)
    ap.add_argument("--T", type=int, default=40)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    allrows = []
    for rep in range(a.reps):
        ph, clean, noisy, ref, cav, myo = make_case(rep, a.T, False, a.rho, a)
        rows, recon = sweep(noisy, ref, cav, myo)
        for r in rows:
            r["rep"] = rep
        allrows += rows
        if rep == 0:
            stats = dict(
                log_std_db_myo=float(noisy[..., 0][myo[..., 0]].std() * a.dr),
                fwhm_ax_mm=ss.speckle_fwhm(noisy[..., 0], myo[..., 0], 0.3)[0],
                fwhm_lat_mm=ss.speckle_fwhm(noisy[..., 0], myo[..., 0], 0.3)[1],
                tcorr_myo_lag1=ss.temporal_corr(noisy, myo[..., 0] & myo[..., 1]),
                tcorr_blood_lag1=ss.temporal_corr(noisy, cav[..., 0] & cav[..., 1]))
            dump(os.path.join(a.out, "sim_speckle_stats.csv"), [stats])
            show = [1, 3, 5, 10]
            fig, ax = plt.subplots(2, len(show) + 2, figsize=(2.3 * (len(show) + 2), 5))
            t0 = a.T // 2
            panels = [(ref, "reference"), (noisy, "speckle")] + [(recon[("linear", k)], f"k={k}") for k in show]
            for j, (v, ttl) in enumerate(panels):
                ax[0, j].imshow(v[..., t0], cmap="gray", vmin=0, vmax=1); ax[0, j].set_title(ttl); ax[0, j].axis("off")
                ax[1, j].imshow(v[:, v.shape[1] // 2, :], cmap="gray", vmin=0, vmax=1, aspect="auto")
                ax[1, j].set_xlabel("frame"); ax[1, j].set_yticks([])
            fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_sim_v2_example.png"), dpi=200); plt.close(fig)
    dump(os.path.join(a.out, "rank_sweep.csv"), allrows)

    rho_rows = []
    for rho in [0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0]:
        for rep in range(a.reps):
            ph, clean, noisy, ref, cav, myo = make_case(100 + rep, a.T, False, rho, a)
            rows, _ = sweep(noisy, ref, cav, myo, domains=("linear",))
            base = rows[0]
            best = max(rows[1:], key=lambda r: r["psnr"])
            r3 = [r for r in rows if r["k"] == 3][0]
            rho_rows.append(dict(rho=rho, rep=rep,
                                 tcorr_myo=ss.temporal_corr(noisy, myo[..., 0] & myo[..., 1]),
                                 psnr_noisy=base["psnr"], psnr_best=best["psnr"], k_best=best["k"],
                                 dpsnr_k3=r3["psnr"] - base["psnr"],
                                 dsi_k3=(r3["si_myo"] - base["si_myo"]) / base["si_myo"] * 100,
                                 edge_k3=r3["edge"], motion_k3=r3["motion"]))
    dump(os.path.join(a.out, "rho_sweep.csv"), rho_rows)

    hc_rows = []
    for half, T in ((False, a.T), (True, 20)):
        for rep in range(a.reps):
            ph, clean, noisy, ref, cav, myo = make_case(200 + rep, T, half, a.rho, a)
            rows, _ = sweep(noisy, ref, cav, myo, domains=("linear",))
            base = rows[0]
            for r in rows[1:]:
                hc_rows.append(dict(cycle="half" if half else "full", T=T, rep=rep, k=r["k"],
                                    dpsnr=r["psnr"] - base["psnr"],
                                    dsi=(r["si_myo"] - base["si_myo"]) / base["si_myo"] * 100,
                                    edge=r["edge"], motion=r["motion"]))
    dump(os.path.join(a.out, "cycle_length.csv"), hc_rows)

    fig, axs = plt.subplots(1, 4, figsize=(15, 3.3))
    for key, ax, lab in zip(["psnr", "ssim", "edge", "motion"], axs,
                            ["PSNR vs reference (dB)", "SSIM", "Endocardial edge vs reference", "Motion fidelity"]):
        for dom, st in (("linear", "o-"), ("log", "s-")):
            ks = sorted({r["k"] for r in allrows if r["domain"] == dom})
            mu = [np.mean([r[key] for r in allrows if r["domain"] == dom and r["k"] == k]) for k in ks]
            ax.plot(ks, mu, st, ms=4, label=dom)
        ax.axhline(np.mean([r[key] for r in allrows if r["domain"] == "noisy"]), color="gray", ls="--", lw=1, label="speckled")
        ax.set_xscale("log"); ax.set_xlabel("rank k"); ax.set_title(lab, fontsize=10)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_sim_v2_rank.png"), dpi=200); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
    rhos = sorted({r["rho"] for r in rho_rows})
    m = lambda key: [np.mean([r[key] for r in rho_rows if r["rho"] == q]) for q in rhos]
    axs[0].plot(rhos, np.array(m("psnr_best")) - np.array(m("psnr_noisy")), "o-", label="best k")
    axs[0].plot(rhos, m("dpsnr_k3"), "s-", label="k=3"); axs[0].set_ylabel("PSNR gain (dB)"); axs[0].legend()
    axs[1].plot(rhos, m("dsi_k3"), "o-"); axs[1].set_ylabel("speckle index change at k=3 (%)")
    axs[2].plot(rhos, m("k_best"), "o-"); axs[2].set_ylabel("best k (PSNR)")
    for ax in axs:
        ax.set_xlabel("speckle temporal coherence rho")
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_sim_v2_rho.png"), dpi=200); plt.close(fig)
    print("saved to", a.out)


if __name__ == "__main__":
    main()
