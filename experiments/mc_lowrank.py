"""Motion-compensated (MC) low-rank denoising on CAMUS, compared with plain SVD.

Each frame is registered to the ED frame (frame 0, after the ED/ES fix in
lowrank.load_camus) with pyramidal Farneback optical flow, the aligned stack is
truncated with SVD, and the result is mapped back to every frame:

  (a) MC-direct:   out_t = unwarp_t(A_k[t])
  (b) MC-residual: out_t = I_t - unwarp_t(A[t] - A_k[t])   (only the removed part
                   is warped back, so kept pixels are not interpolated twice)

Controls: interpolation only (warp + unwarp, no truncation), registration
quality (NCC to the reference before/after warping) and rank compactness.

    python experiments/mc_lowrank.py                 # 100 patients + sensitivity on 20
    python experiments/mc_lowrank.py --n 3 --no-sens # quick test
Outputs in results/camus_mc/.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import csv
import glob
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, stats

import lowrank as lr
import run_camus

DB = os.path.join(os.environ.get("CAMUS_ROOT", "../data/CAMUS_public/CAMUS_public"), "database_nifti")
OUT = "results/camus_mc"
KS = [1, 2, 3, 5, 10]
METHODS = ["baseline", "mc_direct", "mc_residual"]
FLOW = dict(pyr_scale=0.5, levels=4, winsize=25, iterations=5, poly_n=7, poly_sigma=1.5,
            flags=cv2.OPTFLOW_FARNEBACK_GAUSSIAN)
PRESMOOTH = 2.0          # Gaussian sigma (px) applied only for flow estimation
METRICS = ["cnr", "si_myo", "edge_endo", "epi_wall", "lv_profile_corr", "flow_corr", "residual"]
REL = ["cnr", "si_myo", "edge_endo"]


def to8(img):
    return (np.clip(ndimage.gaussian_filter(img, PRESMOOTH), 0, 1) * 255).astype(np.uint8)


def flows(vid, params):
    """fwd[t]: ref->t flow (sample frame t at x + fwd to get it in ref coords);
    bwd[t]: t->ref flow (sample ref-space image at x + bwd to get it in frame-t coords)."""
    T = vid.shape[-1]
    ref = to8(vid[..., 0])
    fwd, bwd = [], []
    for t in range(T):
        cur = to8(vid[..., t])
        fwd.append(cv2.calcOpticalFlowFarneback(ref, cur, None, **params))
        bwd.append(cv2.calcOpticalFlowFarneback(cur, ref, None, **params))
    return fwd, bwd


def remap(img, flow):
    H, W = img.shape
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(img.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64)


def warp_stack(vid, fl):
    return np.stack([remap(vid[..., t], fl[t]) for t in range(vid.shape[-1])], -1)


def ncc(a, b, m):
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def energy(s, k, centred=False):
    e = s ** 2
    return float(e[:k].sum() / e.sum())


def centred_energy(vid, k):
    X = lr.casorati(vid)
    X = X - X.mean(1, keepdims=True)
    s = np.linalg.svd(X, compute_uv=False)
    return float((s[:k] ** 2).sum() / (s ** 2).sum())


def load(p):
    vid, ed, es = lr.load_camus(p)
    vid = ndimage.zoom(vid, (0.5, 0.5, 1), order=1)
    return vid, ndimage.zoom(ed, 0.5, order=0), ndimage.zoom(es, 0.5, order=0)


def mc_recons(vid, params, ks, timing=None):
    """Returns dict k -> (direct, residual) and the aligned stack / registration info."""
    t0 = time.perf_counter()
    fwd, bwd = flows(vid, params)
    t1 = time.perf_counter()
    A = warp_stack(vid, fwd)
    U, s, Vt, meta = lr.svd_video(A, False)
    t2 = time.perf_counter()
    out = {}
    for k in ks:
        Ak = lr.reconstruct(U, s, Vt, meta, k) if k < vid.shape[-1] else A
        direct = np.clip(warp_stack(Ak, bwd), 0, 1)
        resid = np.clip(vid - warp_stack(A - Ak, bwd), 0, 1)
        out[k] = (direct, resid)
    t3 = time.perf_counter()
    if timing is not None:
        nk = max(len(ks), 1)
        timing.update(flow_s=t1 - t0, warp_svd_s=t2 - t1, unwarp_recon_per_k_s=(t3 - t2) / nk)
    return out, A, s


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--no-sens", action="store_true")
    ap.add_argument("--n-sens", type=int, default=20)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    pats = sorted(glob.glob(os.path.join(DB, "patient*")))[: a.n]

    rows, reg, times = [], [], []
    example = None
    for i, p in enumerate(pats):
        pid = os.path.basename(p)
        vid, ed, es = load(p)
        T = vid.shape[-1]
        ks = [k for k in KS if k < T]
        base = run_camus.evaluate(vid, vid, ed, es)
        rows.append(dict(patient=pid, method="original", k=T, T=T, **base))

        # baseline
        t0 = time.perf_counter()
        U, s0, Vt, meta = lr.svd_video(vid, False)
        rec_b = {k: lr.reconstruct(U, s0, Vt, meta, k) for k in ks}
        tb = (time.perf_counter() - t0)
        # motion-compensated
        tm = {}
        rec_m, A, s1 = mc_recons(vid, FLOW, ks + [T], tm)
        for k in ks:
            for name, x in (("baseline", rec_b[k]), ("mc_direct", rec_m[k][0]), ("mc_residual", rec_m[k][1])):
                rows.append(dict(patient=pid, method=name, k=k, T=T, **run_camus.evaluate(vid, x, ed, es)))
        # interpolation-only control (warp + unwarp, no truncation)
        rows.append(dict(patient=pid, method="interp_only", k=T, T=T, **run_camus.evaluate(vid, rec_m[T][0], ed, es)))

        # registration quality
        sector = vid.mean(-1) > 0.02
        sector = ndimage.binary_erosion(sector, iterations=3)
        n_before = np.mean([ncc(vid[..., 0], vid[..., t], sector) for t in range(1, T)])
        n_after = np.mean([ncc(A[..., 0], A[..., t], sector) for t in range(1, T)])
        r = dict(patient=pid, T=T, ncc_before=n_before, ncc_after=n_after)
        for k in (1, 3, 5):
            r[f"energy{k}_before"] = energy(s0, k); r[f"energy{k}_after"] = energy(s1, k)
            r[f"cenergy{k}_before"] = centred_energy(vid, k); r[f"cenergy{k}_after"] = centred_energy(A, k)
        reg.append(r)
        times.append(dict(patient=pid, T=T, baseline_all_k_s=tb, mc_flow_s=tm["flow_s"],
                          mc_warp_svd_s=tm["warp_svd_s"], mc_unwarp_per_k_s=tm["unwarp_recon_per_k_s"],
                          baseline_one_k_s=tb / len(ks),
                          mc_one_k_s=tm["flow_s"] + tm["warp_svd_s"] + tm["unwarp_recon_per_k_s"]))
        if example is None:
            example = (pid, vid, ed, rec_b[3], rec_m[3][0], rec_m[3][1])
        print(f"[{i + 1}/{len(pats)}] {pid} T={T} NCC {n_before:.3f}->{n_after:.3f} "
              f"E1 {energy(s0, 1):.4f}->{energy(s1, 1):.4f}  flow {tm['flow_s']:.2f}s", flush=True)

    dump("metrics_per_patient_mc.csv", rows)
    dump("registration_mc.csv", reg)
    dump("runtime_mc.csv", times)
    summary, tests = analyse(rows)
    dump("summary_mc.csv", summary)
    dump("tests_mc.csv", tests)
    fig_metrics(rows)
    fig_example(*example)
    report(rows, reg, times, summary, tests)
    matched_si(rows)
    if not a.no_sens:
        sensitivity(pats[: a.n_sens])


def dump(name, rr):
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)


def per_patient(rows):
    """(method, k) -> {patient: dict of metrics incl. d_<rel> in %}."""
    orig = {r["patient"]: r for r in rows if r["method"] == "original"}
    out = {}
    for r in rows:
        if r["method"] == "original":
            continue
        k = "T" if r["method"] == "interp_only" else int(r["k"])
        d = {m: float(r[m]) for m in METRICS}
        for m in REL:
            o = float(orig[r["patient"]][m])
            d["d_" + m] = 100 * (float(r[m]) - o) / o
        out.setdefault((r["method"], k), {})[r["patient"]] = d
    return out


def analyse(rows):
    pp = per_patient(rows)
    summary = []
    for (meth, k), dd in sorted(pp.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        for m in METRICS + ["d_" + x for x in REL]:
            v = np.array([d[m] for d in dd.values()])
            summary.append(dict(method=meth, k=k, metric=m, n=len(v), mean=np.nanmean(v), std=np.nanstd(v),
                                se=np.nanstd(v) / np.sqrt(np.sum(~np.isnan(v))), median=np.nanmedian(v)))
    orig = [r for r in rows if r["method"] == "original"]
    for m in METRICS:
        v = np.array([float(r[m]) for r in orig])
        summary.append(dict(method="original", k="", metric=m, n=len(v), mean=np.nanmean(v), std=np.nanstd(v),
                            se=np.nanstd(v) / np.sqrt(len(v)), median=np.nanmedian(v)))
    tests = []
    for k in (3, 5):
        for a_, b_ in (("baseline", "mc_direct"), ("baseline", "mc_residual"), ("mc_direct", "mc_residual")):
            A, B = pp[(a_, k)], pp[(b_, k)]
            pts = sorted(set(A) & set(B))
            for m in ["d_cnr", "d_si_myo", "d_edge_endo", "epi_wall", "lv_profile_corr", "flow_corr", "residual"]:
                x = np.array([A[p][m] for p in pts]); y = np.array([B[p][m] for p in pts])
                ok = ~(np.isnan(x) | np.isnan(y))
                tests.append(dict(k=k, a=a_, b=b_, metric=m, n=int(ok.sum()), mean_a=x[ok].mean(), mean_b=y[ok].mean(),
                                  median_diff=np.median(y[ok] - x[ok]),
                                  frac_b_greater=float(np.mean(y[ok] > x[ok])),
                                  p_wilcoxon=stats.wilcoxon(x[ok], y[ok]).pvalue))
    return summary, tests


def fig_metrics(rows):
    pp = per_patient(rows)
    keys = [("d_cnr", "\u0394 CNR [%]"), ("d_si_myo", "\u0394 speckle index (myo) [%]"),
            ("d_edge_endo", "\u0394 endocardial edge strength [%]"), ("epi_wall", "Edge preservation (EPI)"),
            ("lv_profile_corr", "LV motion corr."), ("flow_corr", "Optical-flow corr.")]
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
    for (m, lab), ax in zip(keys, axs.ravel()):
        for meth, st in zip(METHODS, ("o-", "s-", "^-")):
            mu, se = [], []
            for k in KS:
                v = np.array([d[m] for d in pp[(meth, k)].values()])
                v = v[~np.isnan(v)]
                mu.append(v.mean()); se.append(v.std() / np.sqrt(len(v)))
            ax.errorbar(KS, mu, yerr=se, fmt=st, ms=4, capsize=2, label=meth.replace("_", "-"))
        v = np.array([d[m] for d in pp[("interp_only", "T")].values()])
        ax.axhline(np.nanmean(v), color="gray", ls=":", lw=1, label="interp. only (k=T)")
        if m.startswith("d_"):
            ax.axhline(0, color="k", lw=0.6)
        ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS)
        ax.set_xlabel("rank k"); ax.set_title(lab, fontsize=10)
    axs[0, 0].legend(fontsize=8)
    n = len({r["patient"] for r in rows})
    fig.suptitle(f"CAMUS ({n} patients, linear domain): mean \u00b1 SE", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_mc_metrics.png"), dpi=200)
    plt.close(fig)


def fig_example(pid, vid, ed, b, d, r):
    col = int(np.mean(np.nonzero(ed == 1)[1]))
    t = vid.shape[-1] - 1        # ES frame: furthest from the reference
    vids = [(vid, "original"), (b, "baseline k=3"), (d, "MC-direct k=3"), (r, "MC-residual k=3")]
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.5))
    for j, (v, ttl) in enumerate(vids):
        axs[0, j].imshow(v[..., t], cmap="gray", vmin=0, vmax=1); axs[0, j].set_title(ttl, fontsize=10)
        axs[0, j].axvline(col, color="y", lw=0.6); axs[0, j].axis("off")
        axs[1, j].imshow(lr.mmode(v, col), cmap="gray", vmin=0, vmax=1, aspect="auto")
        axs[1, j].set_xlabel("frame"); axs[1, j].set_yticks([])
    axs[1, 0].set_ylabel("M-mode (yellow line)")
    fig.suptitle(f"{pid}, ES frame (last frame; reference = ED)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_mc_example.png"), dpi=200)
    plt.close(fig)


def report(rows, reg, times, summary, tests):
    S = {(s["method"], str(s["k"]), s["metric"]): s for s in summary}
    print("\nregistration (mean +- sd over patients):")
    for key in ["ncc_before", "ncc_after"] + [f"{c}energy{k}_{w}" for c in ("", "c") for k in (1, 3, 5)
                                               for w in ("before", "after")]:
        v = np.array([r[key] for r in reg]); print(f"  {key:18s} {v.mean():.4f} +- {v.std():.4f}")
    v = [r["ncc_after"] - r["ncc_before"] for r in reg]
    print(f"  NCC after > before in {np.mean(np.array(v) > 0) * 100:.0f}% of patients, "
          f"Wilcoxon p={stats.wilcoxon([r['ncc_before'] for r in reg], [r['ncc_after'] for r in reg]).pvalue:.3g}")
    print("\ninterpolation only (warp+unwarp, k=T) vs original:")
    print("  " + "  ".join(f"{m} {S[('interp_only', 'T', m)]['mean']:+.2f}%" for m in ("d_cnr", "d_si_myo", "d_edge_endo"))
          + f"  EPI {S[('interp_only', 'T', 'epi_wall')]['mean']:.3f}  LV {S[('interp_only', 'T', 'lv_profile_corr')]['mean']:.3f}"
          + f"  flow {S[('interp_only', 'T', 'flow_corr')]['mean']:.3f}  resid {S[('interp_only', 'T', 'residual')]['mean']:.3f}")
    print("\nmeans (dCNR%, dSI%, dEdge%, EPI, LV, flow, resid):")
    for k in KS:
        for meth in METHODS:
            print(f"  k={k:2d} {meth:12s} " + "  ".join(
                f"{S[(meth, str(k), m)]['mean']:+7.2f}" if m.startswith("d_") else f"{S[(meth, str(k), m)]['mean']:.3f}"
                for m in ("d_cnr", "d_si_myo", "d_edge_endo", "epi_wall", "lv_profile_corr", "flow_corr", "residual")))
    print("\npaired Wilcoxon:")
    for t in tests:
        print(f"  k={t['k']} {t['a']:11s} vs {t['b']:11s} {t['metric']:16s} {t['mean_a']:+.3f} -> {t['mean_b']:+.3f}  "
              f"p={t['p_wilcoxon']:.3g}  (b>a in {t['frac_b_greater'] * 100:.0f}%)")
    print("\nruntime per patient (s, mean +- sd):")
    for key in ("baseline_one_k_s", "baseline_all_k_s", "mc_flow_s", "mc_warp_svd_s", "mc_unwarp_per_k_s", "mc_one_k_s"):
        v = np.array([r[key] for r in times]); print(f"  {key:20s} {v.mean():.3f} +- {v.std():.3f}")


def matched_si(rows):
    """Compare each MC result with the baseline at the SAME speckle reduction: per patient,
    the baseline metrics are linearly interpolated across k as a function of dSI."""
    pp = per_patient(rows)
    keys = ["d_edge_endo", "d_cnr", "epi_wall", "lv_profile_corr", "flow_corr"]
    out = []
    for meth in ("mc_direct", "mc_residual"):
        for k in KS:
            pairs = {m: [] for m in keys}
            for p, d in pp[(meth, k)].items():
                bk = sorted((b for b in KS if p in pp[("baseline", b)]), key=lambda b: pp[("baseline", b)][p]["d_si_myo"])
                x = [pp[("baseline", b)][p]["d_si_myo"] for b in bk]
                for m in keys:
                    y = [pp[("baseline", b)][p][m] for b in bk]
                    if np.isnan(d[m]) or np.any(np.isnan(y)):
                        continue
                    pairs[m].append((d[m], float(np.interp(d["d_si_myo"], x, y))))
            for m in keys:
                a_ = np.array([u for u, _ in pairs[m]]); b_ = np.array([v for _, v in pairs[m]])
                out.append(dict(method=meth, k=k, metric=m, n=len(a_), mc_mean=a_.mean(),
                                baseline_same_si_mean=b_.mean(), frac_mc_greater=float(np.mean(a_ > b_)),
                                p_wilcoxon=stats.wilcoxon(a_, b_).pvalue))
    dump("matched_si_mc.csv", out)
    print("\nequal speckle reduction (baseline interpolated across k at the MC method's dSI):")
    for r in out:
        print(f"  {r['method']:11s} k={r['k']:2d} {r['metric']:16s} MC {r['mc_mean']:+.3f}  baseline@sameSI "
              f"{r['baseline_same_si_mean']:+.3f}  p={r['p_wilcoxon']:.3g}  (MC>base {r['frac_mc_greater'] * 100:.0f}%)")


def sensitivity(pats):
    configs = [dict(winsize=w, levels=4) for w in (15, 25, 35)] + [dict(winsize=25, levels=l) for l in (3, 5)]
    out = []
    for p in pats:
        pid = os.path.basename(p)
        vid, ed, es = load(p)
        base = run_camus.evaluate(vid, vid, ed, es)
        U, s0, Vt, meta = lr.svd_video(vid, False)
        mb = run_camus.evaluate(vid, lr.reconstruct(U, s0, Vt, meta, 3), ed, es)
        out.append(dict(patient=pid, method="baseline", winsize="", levels="",
                        d_edge=100 * (mb["edge_endo"] - base["edge_endo"]) / base["edge_endo"],
                        lv_corr=mb["lv_profile_corr"], d_si=100 * (mb["si_myo"] - base["si_myo"]) / base["si_myo"]))
        for c in configs:
            prm = dict(FLOW, **c)
            rec, _, _ = mc_recons(vid, prm, [3])
            for name, x in (("mc_direct", rec[3][0]), ("mc_residual", rec[3][1])):
                m = run_camus.evaluate(vid, x, ed, es)
                out.append(dict(patient=pid, method=name, winsize=c["winsize"], levels=c["levels"],
                                d_edge=100 * (m["edge_endo"] - base["edge_endo"]) / base["edge_endo"],
                                lv_corr=m["lv_profile_corr"], d_si=100 * (m["si_myo"] - base["si_myo"]) / base["si_myo"]))
        print("  sensitivity", pid, flush=True)
    dump("sensitivity_mc_per_patient.csv", out)
    summ = []
    for meth, w, l in [("baseline", "", "")] + [(m, c["winsize"], c["levels"]) for m in ("mc_direct", "mc_residual")
                                                for c in configs]:
        rr = [r for r in out if r["method"] == meth and r["winsize"] == w and r["levels"] == l]
        summ.append(dict(method=meth, winsize=w, levels=l, n=len(rr), d_edge_mean=np.mean([r["d_edge"] for r in rr]),
                         d_edge_se=np.std([r["d_edge"] for r in rr]) / np.sqrt(len(rr)),
                         lv_corr_mean=np.nanmean([r["lv_corr"] for r in rr]),
                         d_si_mean=np.mean([r["d_si"] for r in rr])))
    dump("sensitivity_mc.csv", summ)
    print("\nsensitivity (k=3, %d patients):" % len(pats))
    for s in summ:
        print(f"  {s['method']:12s} win={s['winsize']!s:>3s} lev={s['levels']!s:>2s}  dEdge {s['d_edge_mean']:+.1f}"
              f"+-{s['d_edge_se']:.1f}%  dSI {s['d_si_mean']:+.1f}%  LV {s['lv_corr_mean']:.3f}")


if __name__ == "__main__":
    main()

