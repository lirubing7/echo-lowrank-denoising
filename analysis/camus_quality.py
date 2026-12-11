"""CAMUS results stratified by image quality (Info_4CH.cfg 'ImageQuality').

Uses the main run (results/camus, patients 0001-0100) plus the extra Poor-quality
patients in results/camus_quality/extra_poor_*.csv (results/camus is not modified).

    python analysis/camus_quality.py
Writes results/camus_quality/summary_by_quality.csv, tests_by_quality.csv,
autoranks_by_quality.csv and fig_quality.png, and prints the paper numbers.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import csv
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

DATA = os.path.join(os.environ.get("CAMUS_ROOT", "../data/CAMUS_public/CAMUS_public"), "database_nifti")
OUT = "results/camus_quality"
GROUPS = ["Good", "Medium", "Poor"]
KS = [1, 3, 5, 10]
ABS = ["cnr", "si_myo", "edge_endo", "lv_profile_corr", "flow_corr"]
REL = ["cnr", "si_myo", "edge_endo"]


def quality(pid):
    t = open(os.path.join(DATA, pid, "Info_4CH.cfg")).read()
    return re.search(r"ImageQuality:\s*(\w+)", t).group(1)


def load(p):
    return list(csv.DictReader(open(p)))


rows = load("results/camus/metrics_per_patient.csv") + load(f"{OUT}/extra_poor_metrics_per_patient.csv")
auto = load("results/camus/auto_ranks.csv") + load(f"{OUT}/extra_poor_auto_ranks.csv")
extra = sorted({r["patient"] for r in load(f"{OUT}/extra_poor_metrics_per_patient.csv")})
pats = sorted({r["patient"] for r in rows})
q = {p: quality(p) for p in pats}

# per patient: original values and reconstructions
orig = {r["patient"]: r for r in rows if r["domain"] == "original"}
per = {}            # (patient, domain, k) -> dict of abs and relative values
for r in rows:
    if r["domain"] == "original":
        continue
    p, k = r["patient"], int(r["k"])
    if k not in KS:
        continue
    d = {m: float(r[m]) for m in ABS}
    for m in REL:
        o = float(orig[p][m])
        d["d_" + m] = 100 * (float(r[m]) - o) / o
    per[(p, r["domain"], k)] = d

summary = []
for g in GROUPS:
    gp = [p for p in pats if q[p] == g]
    for m in ABS:
        v = [float(orig[p][m]) for p in gp]
        summary.append(dict(quality=g, n=len(gp), domain="original", k="", metric=m,
                            mean=np.nanmean(v), std=np.nanstd(v), se=np.nanstd(v) / np.sqrt(len(v))))
    for dom in ("linear", "log"):
        for k in KS:
            vals = [per[(p, dom, k)] for p in gp if (p, dom, k) in per]
            for m in ABS + ["d_" + x for x in REL]:
                v = np.array([x[m] for x in vals])
                summary.append(dict(quality=g, n=len(v), domain=dom, k=k, metric=m,
                                    mean=np.nanmean(v), std=np.nanstd(v), se=np.nanstd(v) / np.sqrt(len(v))))
with open(f"{OUT}/summary_by_quality.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)


def S(g, dom, k, m):
    return next(s for s in summary if s["quality"] == g and s["domain"] == dom and str(s["k"]) == str(k) and s["metric"] == m)


print("patients:", len(pats), {g: sum(q[p] == g for p in pats) for g in GROUPS},
      "| first 100:", {g: sum(q[p] == g for p in pats if p <= "patient0100") for g in GROUPS})
print("extra Poor patients:", ",".join(extra))
print("\noriginal:", {g: {m: round(S(g, 'original', '', m)['mean'], 3) for m in ABS} for g in GROUPS})
for dom in ("linear", "log"):
    for k in KS:
        print(f"{dom:6s} k={k:2d} " + " | ".join(
            f"{g}: dCNR {S(g, dom, k, 'd_cnr')['mean']:+.1f}±{S(g, dom, k, 'd_cnr')['std']:.1f}% "
            f"dSI {S(g, dom, k, 'd_si_myo')['mean']:+.1f}±{S(g, dom, k, 'd_si_myo')['std']:.1f}% "
            f"dEdge {S(g, dom, k, 'd_edge_endo')['mean']:+.1f}% LV {S(g, dom, k, 'lv_profile_corr')['mean']:.3f} "
            f"flow {S(g, dom, k, 'flow_corr')['mean']:.2f}" for g in GROUPS))

# tests on per-patient values
tests = []
for dom in ("linear", "log"):
    for k in (3, 5):
        for m in ["d_cnr", "d_si_myo", "d_edge_endo", "lv_profile_corr", "flow_corr"]:
            gv = {g: [per[(p, dom, k)][m] for p in pats if q[p] == g and (p, dom, k) in per] for g in GROUPS}
            gv = {g: [x for x in v if not np.isnan(x)] for g, v in gv.items()}
            mw = stats.mannwhitneyu(gv["Good"], gv["Poor"], alternative="two-sided").pvalue
            kw = stats.kruskal(*[gv[g] for g in GROUPS]).pvalue
            tests.append(dict(domain=dom, k=k, metric=m, p_mannwhitney_good_vs_poor=mw, p_kruskal_3groups=kw,
                              median_good=np.median(gv["Good"]), median_medium=np.median(gv["Medium"]),
                              median_poor=np.median(gv["Poor"])))
with open(f"{OUT}/tests_by_quality.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(tests[0])); w.writeheader(); w.writerows(tests)
print("\ntests (Good vs Poor Mann-Whitney / Kruskal-Wallis 3 groups):")
for t in tests:
    print(f"  {t['domain']:6s} k={t['k']} {t['metric']:16s} MW p={t['p_mannwhitney_good_vs_poor']:.3g}  "
          f"KW p={t['p_kruskal_3groups']:.3g}   medians G/M/P {t['median_good']:.3f}/{t['median_medium']:.3f}/{t['median_poor']:.3f}")

# auto ranks
ar = []
for g in GROUPS:
    for dom in ("linear", "log"):
        a = [r for r in auto if r["domain"] == dom and q[r["patient"]] == g]
        for m in ("gavish_donoho", "elbow", "energy95", "energy99"):
            v = [int(r[m]) for r in a]
            ar.append(dict(quality=g, domain=dom, rule=m, n=len(v), mean=np.mean(v), std=np.std(v)))
with open(f"{OUT}/autoranks_by_quality.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(ar[0])); w.writeheader(); w.writerows(ar)
print("\nauto ranks:")
for r in ar:
    if r["rule"] in ("gavish_donoho", "elbow"):
        print(f"  {r['quality']:6s} {r['domain']:6s} {r['rule']:13s} {r['mean']:.2f}±{r['std']:.2f}")
for rule in ("gavish_donoho", "elbow"):
    gv = {g: [int(r[rule]) for r in auto if r["domain"] == "linear" and q[r["patient"]] == g] for g in GROUPS}
    print(f"  KW p ({rule}, linear) = {stats.kruskal(*gv.values()).pvalue:.3g}")

# figure: dSI% and dCNR% vs k (linear), mean +- SE per group
fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, (m, lab) in zip(axs, [("d_si_myo", "\u0394 speckle index (myo) [%]"), ("d_cnr", "\u0394 CNR [%]"),
                              ("d_edge_endo", "\u0394 endocardial edge strength [%]")]):
    for g, st in zip(GROUPS, ("o-", "s-", "^-")):
        mu = [S(g, "linear", k, m)["mean"] for k in KS]
        se = [S(g, "linear", k, m)["se"] for k in KS]
        ax.errorbar(KS, mu, yerr=se, fmt=st, ms=4, capsize=2, label=f"{g} (n={S(g, 'linear', 3, m)['n']})")
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels(KS)
    ax.set_xlabel("rank k (linear domain)"); ax.set_ylabel(lab, fontsize=9)
axs[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_quality.png", dpi=200)
print("saved", OUT)
