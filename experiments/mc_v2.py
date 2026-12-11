"""Experiment D: improved motion-compensated (MC) low-rank denoising on CAMUS 4CH.

Variants (all "residual" MC: only the part removed by the truncation is warped back, so kept
pixels are not interpolated twice; see mc_lowrank.py):
  baseline   plain SVD (sector-free full image, linear), k = 1,2,3,4,5,6,8,10
  mc_old     each frame registered directly to ED (pyramidal Farneback), as results/camus_mc_10
  mc_acc     (3) frame-to-frame flows t-1 -> t accumulated to ED, plus Gaussian flow smoothing
  mc_v2      (1)+(2)+(3): accumulated flow; flow smoothed only over tissue (normalised masked smoothing,
             tissue = sector minus LV cavity and left atrium (dilated 1 mm) from the per-frame CAMUS
             half_sequence_gt labels); forward-backward consistency check (|fwd + bwd o fwd| < tau);
             the MC result is used only where the pixel is tissue at ED and at frame t and consistent,
             blended (smoothed weight) with the plain SVD result elsewhere ("fall back to no MC")
  mc_v2_ed   ablation: as mc_v2 but registering each frame directly to ED
  demons     (4) SimpleITK diffeomorphic demons registration to ED + residual MC, if SimpleITK is installed
Half resolution (0.616 mm) as results/camus_mc_10. Metrics: camus_eval.Evaluator (physical units).

Pre-registered success criterion (fixed before running, see results/phase2_log.md):
  at k = 3, mc_v2's endocardial edge loss is significantly smaller (paired Wilcoxon, two-sided p < 0.05,
  median difference favouring MC) than plain low-rank at MATCHED speckle reduction, AND mc_v2's EPI is not
  lower (mean difference >= 0 or p >= 0.05 with mean >= baseline - 0.01).
  Matched speckle reduction: per patient, the baseline metric is interpolated over k (1..10) at the MC
  result's relative change of the LOCAL speckle index (primary); myocardial SI matching is secondary.

    python experiments/mc_v2.py tune --n 20      # parameter tuning on patients 1-20
    python experiments/mc_v2.py run --n 100 --smooth S --tau T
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

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage, stats  # noqa: E402

import camus_eval as ce  # noqa: E402
import lowrank as lr  # noqa: E402

cv2.setNumThreads(1)
try:
    import SimpleITK as sitk  # noqa: E402
except ImportError:
    sitk = None

OUT = "results/camus_mc_v2"
KS_BASE = [1, 2, 3, 4, 5, 6, 8, 10]
KS_MC = [2, 3, 5]
FLOW = dict(pyr_scale=0.5, levels=4, winsize=25, iterations=5, poly_n=7, poly_sigma=1.5,
            flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN)
FLOW_FF = dict(FLOW, winsize=15, levels=3)       # frame-to-frame: small displacements
PRESMOOTH = 2.0


def to8(img):
    return (np.clip(ndimage.gaussian_filter(img, PRESMOOTH), 0, 1) * 255).astype(np.uint8)


def remap(img, flow, order_nearest=False):
    H, W = img.shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(img.astype(np.float32), (gx + flow[..., 0]).astype(np.float32),
                     (gy + flow[..., 1]).astype(np.float32),
                     cv2.INTER_NEAREST if order_nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE).astype(np.float64)


def compose(a, b):
    """(a then b): x -> x + a(x) + b(x + a(x))."""
    return a + np.stack([remap(b[..., 0], a), remap(b[..., 1], a)], -1)


def smooth_flow(f, sigma, mask=None):
    if sigma <= 0:
        return f
    if mask is None:
        return np.stack([ndimage.gaussian_filter(f[..., i], sigma) for i in range(2)], -1)
    m = mask.astype(float)
    den = ndimage.gaussian_filter(m, sigma) + 1e-6
    return np.stack([ndimage.gaussian_filter(f[..., i] * m, sigma) / den for i in range(2)], -1)


def flows_direct(vid, sigma=0.0, masks=None):
    T = vid.shape[-1]
    ref = to8(vid[..., 0])
    fwd, bwd = [], []
    for t in range(T):
        cur = to8(vid[..., t])
        f = cv2.calcOpticalFlowFarneback(ref, cur, None, **FLOW)
        b = cv2.calcOpticalFlowFarneback(cur, ref, None, **FLOW)
        fwd.append(smooth_flow(f, sigma, None if masks is None else masks[0]))
        bwd.append(smooth_flow(b, sigma, None if masks is None else masks[t]))
    return fwd, bwd


def flows_acc(vid, sigma=0.0, masks=None):
    """fwd[t]: ED coords -> frame t coords; bwd[t]: frame t coords -> ED coords, by chaining
    frame-to-frame flows."""
    T = vid.shape[-1]
    H, W = vid.shape[:2]
    v8 = [to8(vid[..., t]) for t in range(T)]
    fwd, bwd = [np.zeros((H, W, 2))], [np.zeros((H, W, 2))]
    for t in range(1, T):
        g = cv2.calcOpticalFlowFarneback(v8[t - 1], v8[t], None, **FLOW_FF)     # t-1 coords -> t
        h = cv2.calcOpticalFlowFarneback(v8[t], v8[t - 1], None, **FLOW_FF)     # t coords -> t-1
        g = smooth_flow(g, sigma, None if masks is None else masks[t - 1])
        h = smooth_flow(h, sigma, None if masks is None else masks[t])
        fwd.append(compose(fwd[-1], g))
        bwd.append(compose(h, bwd[-1]))
    return fwd, bwd


def flows_demons(vid, iters=50, sd=2.0):
    T = vid.shape[-1]
    H, W = vid.shape[:2]
    fix = sitk.GetImageFromArray(ndimage.gaussian_filter(vid[..., 0], PRESMOOTH).astype(np.float32))
    fwd, bwd = [], []
    for t in range(T):
        mov = sitk.GetImageFromArray(ndimage.gaussian_filter(vid[..., t], PRESMOOTH).astype(np.float32))
        out = []
        for a, b in ((fix, mov), (mov, fix)):
            dm = sitk.FastSymmetricForcesDemonsRegistrationFilter()
            dm.SetNumberOfIterations(iters); dm.SetStandardDeviations(sd)
            df = dm.Execute(a, b)
            out.append(sitk.GetArrayFromImage(df).astype(np.float64))   # (H, W, 2) in (x, y)
        fwd.append(out[0]); bwd.append(out[1])
    return fwd, bwd


def tissue_masks(seq_gt, sector, px_mm, margin_mm=1.0):
    """Tissue = sector minus LV cavity and LA. margin_mm > 0: cavity/LA dilated (endocardium excluded);
    margin_mm < 0: cavity/LA eroded, i.e. a band of |margin| mm inside the cavity next to the endocardium
    is kept so that MC acts on the endocardial border itself."""
    r = max(1, int(round(abs(margin_mm) / px_mm)))
    op = ndimage.binary_dilation if margin_mm > 0 else ndimage.binary_erosion
    return [sector & ~op((seq_gt[..., t] == 1) | (seq_gt[..., t] == 3), iterations=r)
            for t in range(seq_gt.shape[-1])]


def mc_residual(vid, fwd, bwd, ks, base=None, weights=None):
    T = vid.shape[-1]
    A = np.stack([remap(vid[..., t], fwd[t]) for t in range(T)], -1)
    U, s, Vt, meta = lr.svd_video(A, False)
    out = {}
    for k in ks:
        R = A - lr.reconstruct(U, s, Vt, meta, k)
        x = np.clip(vid - np.stack([remap(R[..., t], bwd[t]) for t in range(T)], -1), 0, 1)
        if weights is not None:
            x = weights * x + (1 - weights) * base[k]
        out[k] = x
    return out, A


def reliability(fwd, bwd, masks, tau, sigma=2.0):
    """Weight in frame-t coordinates: tissue at ED (pulled to t) and at t, and forward-backward
    consistent; smoothed. Returns stack (H, W, T) and the fraction of reliable sector pixels."""
    T = len(fwd)
    ws, fr = [], []
    for t in range(T):
        # consistency in ED coords: x -> x+fwd(x) -> + bwd(x+fwd(x)) should return to x
        err = np.linalg.norm(compose(fwd[t], bwd[t]), axis=-1)
        ok_ed = (err < tau) & masks[0]
        ok_t = remap(ok_ed.astype(float), bwd[t], True) > 0.5       # pull ED-coords mask into frame t
        w = (ok_t & masks[t]).astype(float)
        ws.append(np.clip(ndimage.gaussian_filter(w, sigma), 0, 1))
        fr.append(float(w[masks[t]].mean()) if masks[t].any() else np.nan)
    return np.stack(ws, -1), float(np.nanmean(fr))


def ncc(a, b, m):
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


P = dict(smooth=2.0, tau=1.0, margin=1.0)
VARIANTS = ["mc_old", "mc_acc", "mc_v2", "mc_v2_ed"] + (["demons"] if sitk is not None else [])


def work(args):
    pdir, prm, variants = args
    pid = os.path.basename(pdir)
    t0 = time.time()
    d = ce.load(pdir, "4CH", 0.5, with_seq_gt=True)
    vid, T = d["vid"], d["vid"].shape[-1]
    ev = ce.Evaluator(d)
    rows = [dict(patient=pid, method="original", k=T, smooth=prm["smooth"], tau=prm["tau"], margin=prm.get("margin", 1.0),
                 reliable=np.nan, ncc_after=np.nan, **ev(vid))]
    U, s, Vt, meta = lr.svd_video(vid, False)
    base = {k: lr.reconstruct(U, s, Vt, meta, k) for k in KS_BASE if k < T}
    for k, x in base.items():
        rows.append(dict(patient=pid, method="baseline", k=k, smooth=prm["smooth"], tau=prm["tau"],
                         margin=prm.get("margin", 1.0), reliable=np.nan, ncc_after=np.nan, **ev(x)))
    masks = tissue_masks(d["seq_gt"], d["sector"], d["px_mm"], prm.get("margin", 1.0))
    ks = [k for k in KS_MC if k < T]
    for v in variants:
        w, rel = None, np.nan
        if v == "mc_old":
            fwd, bwd = flows_direct(vid)
        elif v == "mc_acc":
            fwd, bwd = flows_acc(vid, prm["smooth"])
        elif v == "mc_v2":
            fwd, bwd = flows_acc(vid, prm["smooth"], masks)
            w, rel = reliability(fwd, bwd, masks, prm["tau"])
        elif v == "mc_v2_ed":
            fwd, bwd = flows_direct(vid, prm["smooth"], masks)
            w, rel = reliability(fwd, bwd, masks, prm["tau"])
        elif v == "demons":
            fwd, bwd = flows_demons(vid)
            w, rel = reliability(fwd, bwd, masks, prm["tau"])
        rec, A = mc_residual(vid, fwd, bwd, ks, base, w)
        nc = float(np.mean([ncc(A[..., 0], A[..., t], masks[0]) for t in range(1, T)]))
        for k in ks:
            rows.append(dict(patient=pid, method=v, k=k, smooth=prm["smooth"], tau=prm["tau"],
                             margin=prm.get("margin", 1.0), reliable=rel, ncc_after=nc, **ev(rec[k])))
    nb = float(np.mean([ncc(vid[..., 0], vid[..., t], masks[0]) for t in range(1, T)]))
    for r in rows:
        r["ncc_before"] = nb
    print(pid, f"{time.time() - t0:.0f}s", flush=True)
    return rows


def run(pats, prm, variants, path, workers):
    done = set()
    if os.path.exists(path):
        done = {(r["patient"], float(r["smooth"]), float(r["tau"]), float(r.get("margin") or 1.0))
                for r in csv.DictReader(open(path))}
    todo = [(p, prm, variants) for p in pats
            if (os.path.basename(p), float(prm["smooth"]), float(prm["tau"]), float(prm.get("margin", 1.0)))
            not in done]
    with Pool(workers) as pool:
        for rows in pool.imap_unordered(work, todo):
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                if new:
                    wr.writeheader()
                wr.writerows(rows)


# ------------------------------------------------------------------ analysis
def analyse(path, out_prefix, smooth=None, tau=None, margin=None):
    import pandas as pd
    m = pd.read_csv(path)
    if "margin" not in m:
        m["margin"] = 1.0
    m["margin"] = m["margin"].fillna(1.0)
    if smooth is not None:
        m = m[(m.smooth == smooth) & (m.tau == tau)]
    if margin is not None:
        m = m[m.margin == margin]
    orig = m[m.method == "original"].set_index("patient")
    m = m[m.method != "original"].copy()
    for c in ("si_myo", "local_si", "edge_endo", "cnr"):
        m["d_" + c] = 100 * (m[c].values / orig.loc[m.patient, c].values - 1)
    keys = ["d_edge_endo", "epi_wall", "d_cnr", "lv_profile_corr", "flow_corr", "motion_fid", "d_si_myo",
            "d_local_si"]
    base = m[m.method == "baseline"]
    res = []
    for meth in [v for v in m.method.unique() if v != "baseline"]:
        for k in sorted(m[m.method == meth].k.unique()):
            mc = m[(m.method == meth) & (m.k == k)].set_index("patient")
            for match in ("d_local_si", "d_si_myo"):
                for key in keys:
                    a_, b_ = [], []
                    for p, r in mc.iterrows():
                        bp = base[base.patient == p].sort_values(match)
                        if len(bp) < 2 or np.isnan(r[key]):
                            continue
                        a_.append(r[key]); b_.append(float(np.interp(r[match], bp[match], bp[key])))
                    a_, b_ = np.array(a_), np.array(b_)
                    bk = base[base.k == k].set_index("patient").loc[mc.index, key]
                    res.append(dict(method=meth, k=int(k), matched_on=match, metric=key, n=len(a_),
                                    mc_mean=a_.mean(), base_matched_mean=b_.mean(),
                                    median_diff=float(np.median(a_ - b_)),
                                    p_wilcoxon=float(stats.wilcoxon(a_, b_).pvalue) if len(a_) > 5 else np.nan,
                                    base_same_k_mean=float(bk.mean()),
                                    p_same_k=float(stats.wilcoxon(mc[key].values, bk.values).pvalue)))
    res = pd.DataFrame(res)
    res.to_csv(out_prefix + "_matched.csv", index=False)
    summ = m.groupby(["method", "k"])[keys + ["reliable", "ncc_after", "ncc_before"]].mean().reset_index()
    summ.to_csv(out_prefix + "_summary.csv", index=False)
    return res, summ


def criterion(res, meth="mc_v2", k=3):
    r = res[(res.method == meth) & (res.k == k) & (res.matched_on == "d_local_si")].set_index("metric")
    e, p = r.loc["d_edge_endo"], r.loc["epi_wall"]
    edge_ok = (e.p_wilcoxon < 0.05) and (e.median_diff > 0)          # d_edge less negative = smaller loss
    epi_ok = (p.mc_mean >= p.base_matched_mean) or (p.p_wilcoxon >= 0.05 and p.mc_mean >= p.base_matched_mean - 0.01)
    return dict(method=meth, k=k, edge_mc=e.mc_mean, edge_base_matched=e.base_matched_mean,
                edge_median_diff=e.median_diff, edge_p=e.p_wilcoxon, epi_mc=p.mc_mean,
                epi_base_matched=p.base_matched_mean, epi_p=p.p_wilcoxon, edge_ok=edge_ok, epi_ok=epi_ok,
                success=bool(edge_ok and epi_ok))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tune", "tune2", "run", "analyse"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--smooth", type=float, default=2.0)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    print("SimpleITK available:", sitk is not None, "variants:", VARIANTS, flush=True)
    pats = ce.patients(a.n)
    if a.what == "tune2":
        path = os.path.join(OUT, "tune2_metrics.csv")
        for mg in (-2.0, -4.0):
            run(pats, dict(smooth=2.0, tau=2.0, margin=mg), ["mc_v2", "mc_v2_ed"], path, a.workers)
            res, summ = analyse(path, os.path.join(OUT, f"tune2_margin{mg}"), 2.0, 2.0, mg)
            for meth in ("mc_v2", "mc_v2_ed"):
                print("margin", mg, criterion(res, meth), flush=True)
    if a.what == "tune":
        path = os.path.join(OUT, "tune_metrics.csv")
        for sm, tau in [(2.0, 1.0), (0.0, 1.0), (4.0, 1.0), (2.0, 0.5), (2.0, 2.0)]:
            vs = VARIANTS if (sm, tau) == (2.0, 1.0) else ["mc_acc", "mc_v2"]
            run(pats, dict(smooth=sm, tau=tau), vs, path, a.workers)
            res, summ = analyse(path, os.path.join(OUT, f"tune_s{sm}_t{tau}"), sm, tau)
            for meth in summ.method.unique():
                if meth != "baseline":
                    print(sm, tau, criterion(res, meth), flush=True)
    elif a.what == "run":
        path = os.path.join(OUT, "metrics_per_patient.csv")
        run(pats, dict(smooth=a.smooth, tau=a.tau, margin=a.margin), VARIANTS, path, a.workers)
    if a.what in ("run", "analyse"):
        path = os.path.join(OUT, "metrics_per_patient.csv")
        res, summ = analyse(path, os.path.join(OUT, "main"))
        import pandas as pd
        crit = pd.DataFrame([criterion(res, v, k) for v in res.method.unique() for k in (3,)])
        crit.to_csv(os.path.join(OUT, "criterion.csv"), index=False)
        print(crit.to_string())


if __name__ == "__main__":
    main()
