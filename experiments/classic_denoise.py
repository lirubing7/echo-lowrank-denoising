"""Experiment C: classical per-frame despeckling filters vs low-rank, at matched speckle reduction.

    python experiments/classic_denoise.py camus --n 100 --out results/classic --workers 10
    python experiments/classic_denoise.py sim --out results/classic

Methods (each applied frame by frame to the displayed image in [0,1]; outside the sector set to 0):
  median  : scipy median filter, window 3 / 5 / 7 / 11 px (0.9 / 1.5 / 2.2 / 3.4 mm at 0.308 mm)
  srad    : speckle-reducing anisotropic diffusion (Yu & Acton 2002), dt = 0.25, 10 / 30 / 100 / 300 iterations,
            q0(t) = median of the local coefficient of variation inside the sector (automatic homogeneous-region
            estimate, recomputed every iteration)
  nlm     : skimage denoise_nl_means (patch 5, distance 6, fast mode), h = 0.15 / 0.3 / 0.6 / 1.2 x sigma,
            sigma = median 7x7 local std inside the sector per frame (speckle_sigma)
  bm3d    : bm3d package, sigma_psd = 0.5 / 1 / 1.5 / 2 x speckle_sigma (only if the package is installed)
CAMUS: native resolution, 4CH, same metrics as run_camus_v2 (camus_eval.Evaluator); low-rank comes from
results/camus500_4ch (same patients, same metric code).
Sim: calibrated sim_v2 phantom (rho 0.88, p_blood 0.2, DR 75, PSF 2.1 / 1.6->4.5 mm), T=40, reps 0-2 as in
run_sim_v2, PSNR / SSIM / edge / motion / SI vs the speckle-free reference, plus low-rank k=1..10.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

try:
    import bm3d as _bm3d  # noqa: E402
except ImportError:
    _bm3d = None


# ------------------------------------------------------------------ filters
def f_median(img, size, sector=None):
    return ndimage.median_filter(img, size=int(size))


def f_srad(img, iters, sector=None, dt=0.25, snapshots=None):
    """snapshots: list of iteration counts -> returns a list of images (one run for all settings)."""
    I = np.maximum(img.astype(float), 1e-4)
    supp = sector if sector is not None else np.ones_like(I, bool)
    sub = np.flatnonzero(supp.ravel())[::5]
    snaps = []
    n = int(max(snapshots)) if snapshots else int(iters)
    for it in range(1, n + 1):
        P = np.pad(I, 1, mode="edge")
        dN, dS = P[:-2, 1:-1] - I, P[2:, 1:-1] - I
        dW, dE = P[1:-1, :-2] - I, P[1:-1, 2:] - I
        g2 = (dN ** 2 + dS ** 2 + dW ** 2 + dE ** 2) / I ** 2
        lap = (dN + dS + dW + dE) / I
        q2 = (0.5 * g2 - (lap / 4) ** 2) / (1 + lap / 4) ** 2
        q2 = np.maximum(q2, 0)
        q02 = np.median(q2.ravel()[sub])
        c = 1.0 / (1.0 + (q2 - q02) / (q02 * (1 + q02) + 1e-12))
        c = np.clip(c, 0, 1)
        Pc = np.pad(c, 1, mode="edge")
        div = Pc[2:, 1:-1] * dS + c * dN + Pc[1:-1, 2:] * dE + c * dW
        I = I + dt / 4 * div
        if snapshots and it in snapshots:
            snaps.append(np.clip(I, 0, 1))
    return snaps if snapshots else np.clip(I, 0, 1)


def speckle_sigma(img, sector=None):
    """Speckle std estimate: median 7x7 local std inside the sector (the wavelet estimate of
    skimage.estimate_sigma sees only the finest scale and underestimates spatially correlated speckle)."""
    m = ndimage.uniform_filter(img, 7)
    sd = np.sqrt(np.maximum(ndimage.uniform_filter(img ** 2, 7) - m ** 2, 0))
    supp = sector if sector is not None else img > 0.02
    return float(np.median(sd[supp]))


def f_nlm(img, hfac, sector=None):
    from skimage.restoration import denoise_nl_means
    sig = speckle_sigma(img, sector)
    return denoise_nl_means(img, h=hfac * sig, sigma=sig, patch_size=5, patch_distance=6, fast_mode=True)


def f_bm3d(img, sfac, sector=None):
    sig = speckle_sigma(img, sector)
    return np.clip(_bm3d.bm3d(img, sigma_psd=sfac * sig), 0, 1)


METHODS = {"median": (f_median, [3, 5, 7, 11]),
           "srad": (f_srad, [10, 30, 100, 300]),
           "nlm": (f_nlm, [0.15, 0.3, 0.6, 1.2])}
if _bm3d is not None:
    METHODS["bm3d"] = (f_bm3d, [0.5, 1.0, 1.5, 2.0])


def apply_srad_all(vid, sector=None):
    """All SRAD settings in one diffusion run per frame -> {iters: video}."""
    its = METHODS["srad"][1]
    per = [f_srad(vid[..., t], None, sector, snapshots=its) for t in range(vid.shape[-1])]
    out = {}
    for j, it in enumerate(its):
        v = np.stack([p[j] for p in per], -1)
        out[it] = v * sector[..., None] if sector is not None else v
    return out


def apply(vid, method, p, sector=None):
    f = METHODS[method][0]
    out = np.stack([f(vid[..., t], p, sector) for t in range(vid.shape[-1])], -1)
    if sector is not None:
        out = out * sector[..., None]
    return np.clip(out, 0, 1)


# ------------------------------------------------------------------ CAMUS
A = None


def work_camus(pdir):
    import camus_eval as ce
    pid = os.path.basename(pdir)
    t0 = time.time()
    d = ce.load(pdir, "4CH", 1.0)
    ev = ce.Evaluator(d)
    rows = [dict(patient=pid, method="original", param=0, seconds=0, **ev(d["vid"]))]
    for meth, (_, params) in METHODS.items():
        t1 = time.time()
        if meth == "srad":
            xs = apply_srad_all(d["vid"], d["sector"])
        for p in params:
            if meth != "srad":
                t1 = time.time()
            x = xs[p] if meth == "srad" else apply(d["vid"], meth, p, d["sector"])
            sec = time.time() - t1
            rows.append(dict(patient=pid, method=meth, param=p, seconds=round(sec, 2), **ev(x)))
    print(pid, f"{time.time() - t0:.0f}s", flush=True)
    return rows


def run_camus(a):
    import camus_eval as ce
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "camus_metrics_per_patient.csv")
    done = {r["patient"] for r in csv.DictReader(open(path))} if os.path.exists(path) else set()
    pats = [p for p in ce.patients(a.n) if os.path.basename(p) not in done]
    print(len(pats), "patients; methods", list(METHODS), flush=True)
    with Pool(a.workers) as pool:
        for rows in pool.imap_unordered(work_camus, pats):
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                if new:
                    w.writeheader()
                w.writerows(rows)


# ------------------------------------------------------------------ sim
def work_sim(rep):
    import lowrank as lr
    import speckle_sim as ss
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from run_sim_v2 import edge_ratio
    psf = dict(fwhm_ax_mm=2.1, fwhm_lat_mm=1.6, fwhm_lat_deep_mm=4.5)
    T = 40
    ph = ss.SpeckleLVPhantom(T=T, seed=rep, dr_db=75.0, **psf)
    clean = ss.clean_render(ph)
    noisy, ref = ss.simulate(clean, seed=rep + 1000, temporal_rho=0.88, p_blood=0.2, dr_db=75.0,
                             return_reference=True, **psf)
    cav = np.stack([ph.masks(t, 3)[0] for t in range(T)], -1)
    myo = np.stack([ph.masks(t, 3)[1] for t in range(T)], -1)

    def met(x):
        return dict(psnr=lr.psnr(ref, x), ssim=lr.ssim_video(ref, x), edge=edge_ratio(x, ref, cav),
                    motion=lr.temporal_diff_corr(ref, x),
                    epi=float(np.mean([lr.edge_preservation_index(ref[..., t], x[..., t]) for t in range(T)])),
                    si_myo=float(np.mean([lr.speckle_index(x[..., t], myo[..., t]) for t in range(T)])))
    rows = [dict(rep=rep, method="speckled", param=0, **met(noisy))]
    U, s, Vt, meta = lr.svd_video(noisy, log_domain=False)
    for k in (1, 2, 3, 4, 5, 6, 8, 10):
        rows.append(dict(rep=rep, method="lowrank", param=k, **met(lr.reconstruct(U, s, Vt, meta, k))))
    for meth, (_, params) in METHODS.items():
        xs = apply_srad_all(noisy) if meth == "srad" else None
        for p in params:
            x = xs[p] if meth == "srad" else apply(noisy, meth, p)
            rows.append(dict(rep=rep, method=meth, param=p, **met(x)))
    print("rep", rep, "done", flush=True)
    return rows


def run_sim(a):
    os.makedirs(a.out, exist_ok=True)
    with Pool(3) as pool:
        res = pool.map(work_sim, [0, 1, 2])
    rows = [r for rr in res for r in rr]
    with open(os.path.join(a.out, "sim_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["camus", "sim"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="results/classic")
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    print("bm3d available:", _bm3d is not None, flush=True)
    (run_camus if a.what == "camus" else run_sim)(a)
