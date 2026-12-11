"""Calibration of speckle_sim.simulate against the CAMUS speckle statistics.

The simulated videos are measured with exactly the functions used on CAMUS in speckle_stats.py
(acf_fwhm with HP_ACF, tcorr with HP_T and lags 1-3, local_first_order with 11x11 windows),
on display gray 0-255 (sim gray [0,1] * 255), pixel 0.3 mm.

  ROIs (sim):  myo/cav = ph.masks(t, 3)
    FWHM overall:      myocardium at frame 0
    FWHM vs depth:     shallow / deep thirds of the myocardium's row extent (CAMUS: 33.3 / 66.7 percentiles
                       of the ED myocardium rows); in each bin all non-cavity pixels (r > r_in + 3)
                       (also the myocardium-only version, *_myo columns)
    temporal:          pixels inside the myocardium (cavity) mask in every frame
    local std:         11x11 windows inside the frame-0 myocardium

    python experiments/calib_sim_v2.py measure A L0 L1 DR RHO PB [seeds...]       (prints + appends to calibration.csv)
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import csv
import os
import sys
import time

import numpy as np

import speckle_sim as ss
import speckle_stats as st

OUT = "results/sim_v2_calib"
PX = 0.3
T = 30

CAMUS_KEYS = dict(fwhm_ax="fwhm_axial_mm", fwhm_lat="fwhm_lateral_mm",
                  fwhm_lat_shallow="fwhm_lateral_mm_shallow", fwhm_lat_deep="fwhm_lateral_mm_deep",
                  fwhm_ax_shallow="fwhm_axial_mm_shallow", fwhm_ax_deep="fwhm_axial_mm_deep",
                  myo_lag1="myo_tcorr_lag1", myo_lag2="myo_tcorr_lag2", myo_lag3="myo_tcorr_lag3",
                  blood_lag1="blood_tcorr_lag1", blood_lag2="blood_tcorr_lag2", blood_lag3="blood_tcorr_lag3",
                  myo_local_std="myo_local_gray_std", blood_local_std="blood_local_gray_std",
                  myo_gray_mean="myo_gray_mean", blood_gray_mean="blood_gray_mean")
STAT_KEYS = list(CAMUS_KEYS) + ["fwhm_lat_shallow_myo", "fwhm_lat_deep_myo", "depth_mm_shallow", "depth_mm_deep"]


def camus_targets():
    rows = list(csv.DictReader(open("results/speckle_stats/speckle_stats_summary.csv")))
    d = {r["measure"]: float(r["mean"]) for r in rows if r["source"] == "CAMUS"}
    return {k: d[v] for k, v in CAMUS_KEYS.items()}


def make(A, L0, L1, DR, RHO, PB, s):
    psf = dict(fwhm_ax_mm=A, fwhm_lat_mm=L0, fwhm_lat_deep_mm=L1)
    ph = ss.SpeckleLVPhantom(T=T, seed=s, dr_db=DR, **psf)
    clean = ss.clean_render(ph)
    noisy = ss.simulate(clean, seed=s + 1000, temporal_rho=RHO, p_blood=PB, dr_db=DR, **psf)
    return ph, clean, noisy


def measure_case(ph, noisy):
    vid = noisy * 255.0
    cav0, myo0 = ph.masks(0, 3)
    r = {}
    fa, fl, _ = st.acf_fwhm(vid[..., 0], myo0, st.HP_ACF)
    r["fwhm_ax"], r["fwhm_lat"] = fa * PX, fl * PX
    noncav = ~ph.masks(0, -3)[0]                        # r > r_in + 3
    rows_ = np.nonzero(myo0)[0]
    lo, hi = np.percentile(rows_, [33.3, 66.7])
    yy = np.arange(vid.shape[0])[:, None]
    for name, sel in (("shallow", yy < lo), ("deep", yy > hi)):
        m = noncav & sel
        fa_, fl_, _ = st.acf_fwhm(vid[..., 0], m, st.HP_ACF)
        r[f"fwhm_ax_{name}"], r[f"fwhm_lat_{name}"] = fa_ * PX, fl_ * PX
        r[f"depth_mm_{name}"] = float(np.mean(np.nonzero(m)[0])) * PX
        mm = myo0 & sel
        r[f"fwhm_lat_{name}_myo"] = st.acf_fwhm(vid[..., 0], mm, st.HP_ACF)[1] * PX if mm.sum() > 200 else np.nan
    myo_all = np.all([ph.masks(t, 3)[1] for t in range(ph.T)], 0)
    cav_all = np.all([ph.masks(t, 3)[0] for t in range(ph.T)], 0)
    for name, m in (("myo", myo_all), ("blood", cav_all)):
        for L, c in st.tcorr(vid, m, st.HP_T).items():
            r[f"{name}_lag{L}"] = c
    r["myo_local_std"] = st.local_first_order(vid[..., 0], myo0, "myo")["myo_local_gray_std"]
    r["blood_local_std"] = st.local_first_order(vid[..., 0], cav0, "blood")["blood_local_gray_std"]
    r["myo_gray_mean"] = float(vid[..., 0][myo0].mean())
    r["blood_gray_mean"] = float(vid[..., 0][cav0].mean())
    r["n_myo_tcorr_px"] = int(myo_all.sum())
    return r


def measure(A, L0, L1, DR, RHO, PB, seeds=(0, 1), stage="", log=True):
    t0 = time.time()
    per = [measure_case(*_mk(A, L0, L1, DR, RHO, PB, s)) for s in seeds]
    row = dict(stage=stage, A=A, L0=L0, L1=L1, DR=DR, RHO=RHO, PB=PB, n_seeds=len(seeds))
    for k in STAT_KEYS:
        row[k] = float(np.nanmean([p[k] for p in per]))
    for k in ("fwhm_ax", "fwhm_lat", "myo_lag1", "blood_lag1", "myo_local_std"):
        row[k + "_sd"] = float(np.nanstd([p[k] for p in per]))
    row["n_myo_tcorr_px"] = per[0]["n_myo_tcorr_px"]
    if log:
        os.makedirs(OUT, exist_ok=True)
        path = f"{OUT}/calibration.csv"
        new = not os.path.exists(path)
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
    print(f"[{stage}] A={A} L0={L0} L1={L1} DR={DR} RHO={RHO} PB={PB} ({time.time() - t0:.0f}s): "
          f"ax {row['fwhm_ax']:.2f} lat {row['fwhm_lat']:.2f} (sh {row['fwhm_lat_shallow']:.2f} / dp {row['fwhm_lat_deep']:.2f}; "
          f"myo-only {row['fwhm_lat_shallow_myo']:.2f}/{row['fwhm_lat_deep_myo']:.2f}) | "
          f"myo {row['myo_lag1']:.2f}/{row['myo_lag2']:.2f}/{row['myo_lag3']:.2f} "
          f"blood {row['blood_lag1']:.2f}/{row['blood_lag2']:.2f}/{row['blood_lag3']:.2f} | "
          f"std {row['myo_local_std']:.1f} (blood {row['blood_local_std']:.1f})", flush=True)
    return row


def _mk(A, L0, L1, DR, RHO, PB, s):
    ph, clean, noisy = make(A, L0, L1, DR, RHO, PB, s)
    return ph, noisy


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        v = [float(x) for x in sys.argv[2:8]]
        seeds = [int(x) for x in sys.argv[8:]] or [0, 1]
        measure(*v, seeds=seeds, stage="manual")


def final(A, L0, L1, DR, RHO, PB, seeds=(0, 1, 2)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tg = camus_targets()
    row = measure(A, L0, L1, DR, RHO, PB, seeds=seeds, stage="final")
    # CAMUS target row
    path = f"{OUT}/calibration.csv"
    fields = list(csv.DictReader(open(path)).fieldnames)
    t = {k: "" for k in fields}
    t.update(stage="CAMUS_target", **{k: v for k, v in tg.items()})
    rows_ = list(csv.DictReader(open(path)))
    rows_ = [r for r in rows_ if r["stage"] != "CAMUS_target"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader(); w.writerow(t); w.writerows(rows_)
    names = dict(fwhm_ax="axial FWHM (mm)", fwhm_lat="lateral FWHM (mm)",
                 fwhm_lat_shallow="lateral FWHM, shallow third (mm)", fwhm_lat_deep="lateral FWHM, deep third (mm)",
                 fwhm_ax_shallow="axial FWHM, shallow third (mm)", fwhm_ax_deep="axial FWHM, deep third (mm)",
                 myo_lag1="myo temporal corr lag 1", myo_lag2="myo temporal corr lag 2", myo_lag3="myo temporal corr lag 3",
                 blood_lag1="blood temporal corr lag 1", blood_lag2="blood temporal corr lag 2",
                 blood_lag3="blood temporal corr lag 3", myo_local_std="myo local 11x11 std (gray)",
                 blood_local_std="blood local 11x11 std (gray)", myo_gray_mean="myo gray mean (not a target)",
                 blood_gray_mean="blood gray mean (not a target)")
    lines = [f"Chosen parameters: fwhm_ax={A} mm, fwhm_lat={L0} mm (top) -> fwhm_lat_deep={L1} mm (bottom, 77 mm), "
             f"dr={DR} dB, rho={RHO}, p_blood={PB}",
             f"(T=30 full cycle, pixel 0.3 mm, seeds {list(seeds)}; measured with speckle_stats.py functions on gray 0-255)",
             "", f"{'statistic':40s} {'sim':>8s} {'CAMUS':>8s}"]
    for k in CAMUS_KEYS:
        lines.append(f"{names[k]:40s} {row[k]:8.3f} {tg[k]:8.3f}")
    lines += ["", f"depth of shallow / deep bins: sim {row['depth_mm_shallow']:.1f} / {row['depth_mm_deep']:.1f} mm "
              f"(CAMUS 34.6 / 95.1 mm; the sim image is only 77 mm deep, bins are the same fractions of the myocardium)",
              f"lateral FWHM myocardium-only bins: {row['fwhm_lat_shallow_myo']:.3f} / {row['fwhm_lat_deep_myo']:.3f} mm",
              f"seed sd: fwhm_ax {row['fwhm_ax_sd']:.3f}, fwhm_lat {row['fwhm_lat_sd']:.3f}, myo lag1 {row['myo_lag1_sd']:.3f}, "
              f"blood lag1 {row['blood_lag1_sd']:.3f}, myo local std {row['myo_local_std_sd']:.2f}"]
    open(f"{OUT}/calib_summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figure: CAMUS frame vs simulated frame, same display scale (gray 0-255, mm axes)
    import glob
    from scipy import ndimage
    p = sorted(glob.glob(os.path.join(st.DB, "patient*")))[0]
    vid, ed, es, fr, sp = st.load_camus_gray(p)
    cy, cx = ndimage.center_of_mass(ed == 1)
    h = int(round(77 / sp / 2))
    y0 = int(np.clip(cy - h, 0, vid.shape[0] - 2 * h)); x0 = int(np.clip(cx - h, 0, vid.shape[1] - 2 * h))
    cam = vid[y0:y0 + 2 * h, x0:x0 + 2 * h, 0]
    ph, noisy = _mk(A, L0, L1, DR, RHO, PB, seeds[0])
    sim = noisy[..., 0] * 255
    fig, ax = plt.subplots(2, 2, figsize=(9, 9))
    ax[0, 0].imshow(cam, cmap="gray", vmin=0, vmax=255, extent=[0, cam.shape[1] * sp, cam.shape[0] * sp, 0])
    ax[0, 0].set_title(f"CAMUS {os.path.basename(p)} 4CH ED (77 mm crop)", fontsize=10)
    ax[0, 1].imshow(sim, cmap="gray", vmin=0, vmax=255, extent=[0, 256 * PX, 256 * PX, 0])
    ax[0, 1].set_title("simulation v2, frame 0", fontsize=10)
    # 20 mm zoom on the septal / lateral myocardium
    myo = ed == 2
    ys, xs = np.nonzero(myo)
    i = np.argmin(xs); zy, zx = ys[i], xs[i]
    z = int(round(20 / sp / 2))
    cz = vid[max(zy - z, 0):zy + z, max(zx - z // 2, 0):zx + 3 * z // 2, 0]
    _, m0 = ph.masks(0, 3)
    ys, xs = np.nonzero(m0); i = np.argmin(xs); sy, sx = ys[i], xs[i]
    zs = int(round(20 / PX / 2))
    sz = sim[max(sy - zs, 0):sy + zs, max(sx - zs // 2, 0):sx + 3 * zs // 2]
    ax[1, 0].imshow(cz, cmap="gray", vmin=0, vmax=255, extent=[0, cz.shape[1] * sp, cz.shape[0] * sp, 0])
    ax[1, 0].set_title("CAMUS, 20 mm zoom (lateral wall)", fontsize=10)
    ax[1, 1].imshow(sz, cmap="gray", vmin=0, vmax=255, extent=[0, sz.shape[1] * PX, sz.shape[0] * PX, 0])
    ax[1, 1].set_title("simulation, 20 mm zoom (wall)", fontsize=10)
    for a_ in ax.ravel():
        a_.set_xlabel("mm"); a_.set_ylabel("depth (mm)")
    fig.suptitle(f"Same display scale (gray 0-255, mm). Sim: A={A}, L={L0}->{L1} mm, DR={DR} dB", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_calib_compare.png", dpi=170); plt.close(fig)
