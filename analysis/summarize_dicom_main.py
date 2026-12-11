"""Main-paper DICOM numbers: philips3d patient recordings only, excluding the GE
screen-capture cine (ge_test_subject) and the two 276-frame iq_*.dcm acquisitions.
Writes results/dicom/summary_main.csv and prints the paper numbers plus the
slice-wise (apical 2D SVD) vs volumetric (3D+t SVD) comparison on the dicom4d files.

    python analysis/summarize_dicom_main.py
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import csv

import numpy as np

METRICS = ["si_local", "epi", "profile_corr", "flow_corr", "residual"]
AUTO = ["energy95", "energy99", "gavish_donoho", "elbow"]


def keep(r):
    return r["category"] == "philips3d" and not r["file"].lower().startswith("iq_")


rows = [r for r in csv.DictReader(open("results/dicom/metrics_per_file.csv")) if keep(r)]
auto = [r for r in csv.DictReader(open("results/dicom/auto_ranks.csv")) if keep(r)]
orig = [r for r in rows if r["domain"] == "original"]
files = sorted({r["file"] for r in orig})
T = [int(r["T"]) for r in orig]
print(f"N = {len(files)} files, T mean {np.mean(T):.1f} (min {min(T)}, max {max(T)})")

summ = []
for m in METRICS:
    v = [float(r[m]) for r in orig]
    summ.append(dict(metric=m, domain="original", k="", n=len(v), mean=np.mean(v), std=np.std(v)))
    for dom in ("linear", "log"):
        for k in sorted({int(r["k"]) for r in rows if r["domain"] == dom}):
            v = [float(r[m]) for r in rows if r["domain"] == dom and int(r["k"]) == k]
            summ.append(dict(metric=m, domain=dom, k=k, n=len(v), mean=np.mean(v), std=np.std(v)))
for dom in ("linear", "log"):
    a = [r for r in auto if r["domain"] == dom]
    for m in AUTO:
        v = [int(r[m]) for r in a]
        summ.append(dict(metric="autorank_" + m, domain=dom, k="", n=len(v), mean=np.mean(v), std=np.std(v)))
with open("results/dicom/summary_main.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)


def get(m, dom, k=""):
    return next(s for s in summ if s["metric"] == m and s["domain"] == dom and str(s["k"]) == str(k))


si0 = get("si_local", "original")["mean"]
print(f"original: " + "  ".join(f"{m}={get(m, 'original')['mean']:.3f}" for m in METRICS))
for dom in ("linear", "log"):
    for k in (1, 3, 5, 10):
        s = {m: get(m, dom, k) for m in METRICS}
        print(f"{dom:6s} k={k:2d} n={s['si_local']['n']:3d}  " +
              "  ".join(f"{m}={s[m]['mean']:.3f}±{s[m]['std']:.3f}" for m in METRICS) +
              f"   SI drop={100 * (s['si_local']['mean'] / si0 - 1):+.1f}%")
for dom in ("linear", "log"):
    print(f"autorank {dom}: " + "  ".join(
        f"{m}={get('autorank_' + m, dom)['mean']:.2f}±{get('autorank_' + m, dom)['std']:.2f}" for m in AUTO))

# slice-wise vs volumetric on exactly the dicom4d files
vol = list(csv.DictReader(open("results/dicom4d/metrics_per_file.csv")))
vfiles = sorted({r["file"] for r in vol})
sl = [r for r in csv.DictReader(open("results/dicom/metrics_per_file.csv")) if r["file"] in vfiles]
print("\nslice-wise vs volumetric, files:", vfiles, f"(slice-wise rows found for {len({r['file'] for r in sl})})")
for dom in ("linear", "log"):
    for k in ("3", "5", "10"):
        out = []
        for name, src in (("vol", vol), ("slice", sl)):
            rr = [r for r in src if r["domain"] == dom and r["k"] == k]
            out.append(f"{name}: " + " ".join(f"{m}={np.mean([float(r[m]) for r in rr]):.3f}"
                                             for m in ("si_local", "epi", "flow_corr", "profile_corr", "residual")))
        print(f"{dom:6s} k={k:>2s}  " + "  |  ".join(out))
