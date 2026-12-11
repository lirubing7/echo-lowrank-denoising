"""Summaries of run_camus_v2.py output folders.

    python analysis/summarize_phase2.py results/camus_sector [--groups quality,split] [--figs]
Writes into the folder:
  summary_by_k.csv        mean / sd / median of every metric and of the per-patient relative change
                          vs the original (d_*: %), per mode, domain, k (and group)
  auto_rank_stats.csv     automatically selected rank, mean / sd / median / range, per mode, domain, rule
  auto_rule_metrics.csv   metrics at each rule's rank
  fig_metrics_vs_rank_<mode>.png, fig_tradeoff_<mode>.png (with --figs)
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ["cnr", "si_myo", "edge_endo", "local_si", "epi_wall", "lv_profile_corr", "motion_fid",
           "flow_corr", "residual"]
REL = ["cnr", "si_myo", "edge_endo", "local_si"]
RULES = ["energy95", "energy99", "gavish_donoho", "elbow"]


def load(d):
    m = pd.read_csv(os.path.join(d, "metrics_per_patient.csv"))
    info = pd.read_csv(os.path.join(d, "patient_info.csv"))
    orig = m[m["mode"] == "original"].set_index("patient")
    m = m[m["mode"] != "original"].copy()
    for k in REL:
        m["d_" + k] = 100 * (m[k].values / orig.loc[m.patient, k].values - 1)
    m = m.merge(info[["patient", "quality", "split", "T"]], on="patient")
    return m, orig.reset_index().merge(info[["patient", "quality", "split"]], on="patient"), info


def by_k(m, groups=()):
    cols = METRICS + ["d_" + k for k in REL]
    keys = ["mode", "domain"] + list(groups) + ["k"]
    g = m.groupby(keys)[cols]
    out = []
    for stat in ("mean", "std", "median", "count"):
        t = g.agg(stat)
        t.columns = [f"{c}_{stat}" for c in t.columns]
        out.append(t)
    return pd.concat(out, axis=1).reset_index()


def rule_metrics(m):
    rows = []
    for r in RULES:
        sel = m[m.rule.fillna("").str.contains(r)]
        g = sel.groupby(["mode", "domain"])[METRICS + ["d_" + k for k in REL] + ["k"]].mean()
        g["rule"] = r
        rows.append(g.reset_index())
    return pd.concat(rows)


def figs(m, orig, d, show_k=(1, 2, 3, 4, 5, 6, 8, 10, 15, 20)):
    labs = [("cnr", "CNR (myo vs cavity)"), ("si_myo", "Speckle index (myo)"), ("edge_endo", "Endocardial edge"),
            ("local_si", "Local speckle index"), ("epi_wall", "Edge preservation (EPI)"),
            ("lv_profile_corr", "LV motion corr."), ("motion_fid", "Frame-difference corr."),
            ("flow_corr", "Optical-flow corr."), ("residual", "Relative residual")]
    for mode in m["mode"].unique():
        mm = m[(m["mode"] == mode) & m.k.isin(show_k)]
        fig, axs = plt.subplots(3, 3, figsize=(12, 9))
        for (key, lab), ax in zip(labs, axs.ravel()):
            for dom, st in (("linear", "o-"), ("log", "s-")):
                g = mm[mm.domain == dom].groupby("k")[key]
                if not len(g):
                    continue
                ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().values, fmt=st, ms=4, capsize=2,
                            label=dom)
            ax.axhline(orig[key].mean(), color="gray", ls="--", lw=1, label="original")
            ax.set_xscale("log"); ax.set_xlabel("rank k"); ax.set_title(lab, fontsize=10)
        axs[0, 0].legend(fontsize=8)
        fig.suptitle(f"{os.path.basename(d)} ({mode} SVD, n={m.patient.nunique()}), mean $\\pm$ sd")
        fig.tight_layout(); fig.savefig(os.path.join(d, f"fig_metrics_vs_rank_{mode}.png"), dpi=170); plt.close(fig)
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        for dom, st in (("linear", "o-"), ("log", "s-")):
            g = mm[mm.domain == dom].groupby("k").mean(numeric_only=True)
            for a, yk, yl in ((ax[0], "d_edge_endo", "edge-strength change (%)"),
                              (ax[1], "epi_wall", "EPI")):
                a.plot(g.d_si_myo, g[yk], st, ms=4, label=dom)
                for k, x_, y_ in zip(g.index, g.d_si_myo, g[yk]):
                    a.annotate(str(k), (x_, y_), fontsize=7, xytext=(3, 3), textcoords="offset points")
                a.set_xlabel("speckle-index change (%)"); a.set_ylabel(yl)
        ax[0].legend(); fig.tight_layout()
        fig.savefig(os.path.join(d, f"fig_tradeoff_{mode}.png"), dpi=170); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--groups", default="")
    ap.add_argument("--figs", action="store_true")
    a = ap.parse_args()
    m, orig, info = load(a.dir)
    t = by_k(m)
    if a.groups:
        for gname in a.groups.split(","):
            t = pd.concat([t.assign(**{gname: "all"}), by_k(m, [gname])])
    t.to_csv(os.path.join(a.dir, "summary_by_k.csv"), index=False)
    ar = pd.read_csv(os.path.join(a.dir, "auto_ranks.csv"))
    st = ar.groupby(["mode", "domain"])[RULES].agg(["mean", "std", "median", "min", "max"])
    st.to_csv(os.path.join(a.dir, "auto_rank_stats.csv"))
    rule_metrics(m).to_csv(os.path.join(a.dir, "auto_rule_metrics.csv"), index=False)
    orig.describe().to_csv(os.path.join(a.dir, "original_stats.csv"))
    if a.figs:
        figs(m, orig, a.dir)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    base = t if "quality" not in t else t[(t.get("quality", "all") == "all")]
    show = base[base.k.isin([1, 2, 3, 5, 10])][["mode", "domain", "k", "d_cnr_mean", "d_si_myo_mean",
                                                "d_edge_endo_mean", "d_local_si_mean", "epi_wall_mean",
                                                "lv_profile_corr_mean", "motion_fid_mean", "flow_corr_mean"]]
    print(show.round(3).to_string(index=False))
    print(st.round(2).to_string())
    print(rule_metrics(m)[["mode", "domain", "rule", "k", "d_cnr", "d_si_myo", "d_edge_endo", "epi_wall",
                           "lv_profile_corr", "flow_corr"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
