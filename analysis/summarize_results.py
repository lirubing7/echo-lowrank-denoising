"""Print the key numbers from results/camus and results/dicom (used for the write-up).

    python analysis/summarize_results.py
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import csv
import os
from collections import Counter

import numpy as np


def load(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def f(x):
    try:
        return float(x)
    except ValueError:
        return np.nan


def table(rows, metrics, id_key):
    orig = [r for r in rows if r["domain"] == "original"]
    print(f"  n = {len(orig)} {id_key}s; T = {np.mean([int(r['T']) for r in orig]):.1f} "
          f"(min {min(int(r['T']) for r in orig)}, max {max(int(r['T']) for r in orig)})")
    print("  " + "domain   k   " + "  ".join(f"{m:>15s}" for m in metrics))
    print("  original     " + "  ".join(f"{np.nanmean([f(r[m]) for r in orig]):15.3f}" for m in metrics))
    for dom in ("linear", "log"):
        for k in ("1", "3", "5", "10"):
            rr = [r for r in rows if r["domain"] == dom and r["k"] == k]
            if rr:
                print(f"  {dom:7s} {k:>3s}  " + "  ".join(
                    f"{np.nanmean([f(r[m]) for r in rr]):8.3f}±{np.nanstd([f(r[m]) for r in rr]):5.3f}"
                    for m in metrics) + f"   (n={len(rr)})")


def auto(rows):
    for dom in ("linear", "log"):
        a = [r for r in rows if r["domain"] == dom]
        print(f"  {dom:7s} " + "  ".join(
            f"{m}={np.mean([int(r[m]) for r in a]):.2f}±{np.std([int(r[m]) for r in a]):.2f}"
            for m in ("energy95", "energy99", "gavish_donoho", "elbow")))


print("== CAMUS ==")
table(load("results/camus/metrics_per_patient.csv"),
      ["cnr", "si_myo", "edge_endo", "epi_wall", "lv_profile_corr", "flow_corr", "residual"], "patient")
auto(load("results/camus/auto_ranks.csv"))

inv = load("results/dicom_inventory.csv")
if inv:
    print("== DICOM inventory ==", dict(Counter(r["category"] for r in inv)),
          "meta repaired:", sum(int(r["meta_repaired"]) for r in inv))
for sub in ("dicom", "dicom4d"):
    rows = load(f"results/{sub}/metrics_per_file.csv")
    if not rows:
        continue
    print(f"== {sub} ==")
    for cat in sorted({r["category"] for r in rows}):
        print(f" category {cat}:")
        table([r for r in rows if r["category"] == cat],
              ["si_local", "epi", "profile_corr", "flow_corr", "residual"], "file")
    print(" auto ranks (philips3d):")
    auto([r for r in load(f"results/{sub}/auto_ranks.csv") if r["category"] == "philips3d"])
    sk = load(f"results/{sub}/skipped.csv")
    print(" skipped/failed:", dict(Counter(r["reason"] for r in sk)))
