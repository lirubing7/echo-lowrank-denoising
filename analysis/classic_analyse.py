"""Analysis / figures for experiment C (results/classic).

    python analysis/classic_analyse.py
Low-rank reference curve on CAMUS: results/camus500_4ch (sector-only SVD, linear domain, native resolution,
same patients and the same metric code as the classical filters).
Outputs: camus_summary.csv, camus_matched.csv, fig_camus_tradeoff.png, sim_summary.csv, fig_sim_tradeoff.png
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

OUT = "results/classic"
LR = "results/camus500_4ch/metrics_per_patient.csv"
REL = ["cnr", "si_myo", "edge_endo", "local_si"]
KEYS = ["d_local_si", "d_si_myo", "d_edge_endo", "d_cnr", "epi_wall", "motion_fid", "lv_profile_corr", "flow_corr"]
COL = {"lowrank": "#1f3a5f", "median": "#c0504d", "srad": "#9bbb59", "nlm": "#8064a2", "bm3d": "#f79646"}


def rel(df, orig):
    for k in REL:
        df["d_" + k] = 100 * (df[k].values / orig.loc[df.patient, k].values - 1)
    return df


def camus():
    c = pd.read_csv(os.path.join(OUT, "camus_metrics_per_patient.csv"))
    pats = c.patient.unique()
    orig = c[c.method == "original"].set_index("patient")
    c = rel(c[c.method != "original"].copy(), orig)
    lr = pd.read_csv(LR)
    lr = lr[lr.patient.isin(pats)]
    lo = lr[lr["mode"] == "original"].set_index("patient")
    lr = lr[(lr["mode"] == "sector") & (lr.domain == "linear") & lr.k.isin([1, 2, 3, 5, 10]) & (lr.rule.isna()
                                                                                              | True)]
    lr = lr.drop_duplicates(["patient", "k"])
    lr = rel(lr.copy(), lo)
    lr = lr.assign(method="lowrank", param=lr.k)
    allm = pd.concat([lr[["patient", "method", "param"] + KEYS], c[["patient", "method", "param"] + KEYS]])
    summ = allm.groupby(["method", "param"])[KEYS].agg(["mean", "std", "median"])
    summ.to_csv(os.path.join(OUT, "camus_summary.csv"))
    # matched: per patient, low-rank metric interpolated over k at the filter's local-SI change
    rows = []
    for (meth, p), g in c.groupby(["method", "param"]):
        for key in [k for k in KEYS if k not in ("d_local_si",)]:
            a_, b_ = [], []
            for _, r in g.iterrows():
                q = lr[lr.patient == r.patient].sort_values("d_local_si")
                if len(q) < 2 or np.isnan(r[key]):
                    continue
                a_.append(r[key]); b_.append(float(np.interp(r.d_local_si, q.d_local_si, q[key])))
            a_, b_ = np.array(a_), np.array(b_)
            inside = float(np.mean([(lr[lr.patient == pp].d_local_si.min() <= v <= lr[lr.patient == pp].d_local_si.max())
                                    for pp, v in zip(g.patient, g.d_local_si)]))
            rows.append(dict(method=meth, param=p, metric=key, n=len(a_), d_local_si=g.d_local_si.mean(),
                             filter_mean=a_.mean(), lowrank_matched_mean=b_.mean(),
                             median_diff=float(np.median(a_ - b_)),
                             p_wilcoxon=float(stats.wilcoxon(a_, b_).pvalue),
                             frac_within_lowrank_range=inside))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "camus_matched.csv"), index=False)
    m = allm.groupby(["method", "param"])[KEYS].mean().reset_index()
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (y, lab) in zip(axs, [("d_edge_endo", "endocardial edge change (%)"), ("epi_wall", "EPI (vs original)"),
                                  ("motion_fid", "frame-difference corr."), ("flow_corr", "optical-flow corr.")]):
        for meth, g in m.groupby("method"):
            g = g.sort_values("d_local_si")
            ax.plot(g.d_local_si, g[y], "o-", color=COL.get(meth, "k"), ms=4, label=meth)
            for _, r in g.iterrows():
                ax.annotate(f"{r.param:g}", (r.d_local_si, r[y]), fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax.set_xlabel("local speckle index change (%)"); ax.set_ylabel(lab); ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle(f"CAMUS 4CH, native resolution, n = {len(pats)} (low-rank labels: k; filters: parameter)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_camus_tradeoff.png"), dpi=170); plt.close(fig)
    return summ


def sim():
    s = pd.read_csv(os.path.join(OUT, "sim_metrics.csv"))
    base = s[s.method == "speckled"].set_index("rep")
    s["d_si"] = 100 * (s.si_myo.values / base.loc[s.rep, "si_myo"].values - 1)
    m = s.groupby(["method", "param"])[["psnr", "ssim", "edge", "motion", "epi", "si_myo", "d_si"]].mean().reset_index()
    m.to_csv(os.path.join(OUT, "sim_summary.csv"), index=False)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (y, lab) in zip(axs, [("psnr", "PSNR vs reference (dB)"), ("ssim", "SSIM"), ("edge", "edge vs reference"),
                                  ("motion", "motion fidelity")]):
        for meth, g in m[m.method != "speckled"].groupby("method"):
            g = g.sort_values("d_si")
            ax.plot(g.d_si, g[y], "o-", color=COL.get(meth, "k"), ms=4, label=meth)
            for _, r in g.iterrows():
                ax.annotate(f"{r.param:g}", (r.d_si, r[y]), fontsize=6, xytext=(2, 2), textcoords="offset points")
        ax.axhline(m[m.method == "speckled"][y].iloc[0], color="gray", ls=":", lw=1)
        ax.set_xlabel("myocardial speckle index change (%)"); ax.set_ylabel(lab); ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle("Calibrated simulation (rho 0.88), 3 realisations, metrics vs the speckle-free reference")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_sim_tradeoff.png"), dpi=170); plt.close(fig)
    return m


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    if os.path.exists(os.path.join(OUT, "sim_metrics.csv")):
        print(sim().round(3).to_string())
    if os.path.exists(os.path.join(OUT, "camus_metrics_per_patient.csv")):
        camus()
        mt = pd.read_csv(os.path.join(OUT, "camus_matched.csv"))
        print(mt.round(3).to_string())
