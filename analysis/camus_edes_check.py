"""Impact of reversed half sequences (ED = last frame, ES = frame 1 in Info_4CH.cfg)
on the CAMUS metrics. run_camus.evaluate assumes ED at frame 0 and ES at the last
frame; for reversed patients we re-evaluate with the masks swapped and compare the
100-patient means with results/camus (which is left untouched).

    python analysis/camus_edes_check.py
Writes results/camus_data/metrics_per_patient_edes_fixed.csv and edes_impact.csv.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import csv
import os

import numpy as np
from scipy import ndimage

import lowrank as lr
import run_camus

DB = os.path.join(os.environ.get("CAMUS_ROOT", "../data/CAMUS_public/CAMUS_public"), "database_nifti")
OUT = "results/camus_data"
RANKS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]
METRICS = ["cnr", "si_myo", "edge_endo", "epi_wall", "lv_profile_corr", "flow_corr", "residual"]

ov = {r["id"]: r for r in csv.DictReader(open(f"{OUT}/camus_overview.csv"))}
old = list(csv.DictReader(open("results/camus/metrics_per_patient.csv")))
rev = sorted({r["patient"] for r in old if ov[r["patient"]]["ed_4ch"] != "1"})
print("reversed patients in the main 100:", len(rev), rev)

new_rows = [r for r in old if r["patient"] not in rev]
for p in rev:
    vid, ed, es = lr.load_camus(os.path.join(DB, p))
    vid = ndimage.zoom(vid, (0.5, 0.5, 1), order=1)
    ed = ndimage.zoom(ed, 0.5, order=0); es = ndimage.zoom(es, 0.5, order=0)
    T = vid.shape[-1]
    # frame 0 is ES and the last frame is ED -> pass the masks swapped
    new_rows.append(dict(patient=p, domain="original", k=T, T=T, **run_camus.evaluate(vid, vid, es, ed)))
    for log in (False, True):
        U, s, Vt, meta = lr.svd_video(vid, log)
        for k in [k for k in RANKS if k < T]:
            x = lr.reconstruct(U, s, Vt, meta, k)
            new_rows.append(dict(patient=p, domain="log" if log else "linear", k=k, T=T,
                                 **run_camus.evaluate(vid, x, es, ed)))
    print("  re-evaluated", p, flush=True)
with open(f"{OUT}/metrics_per_patient_edes_fixed.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(old[0])); w.writeheader(); w.writerows(new_rows)


def means(rows, dom, k):
    rr = [r for r in rows if r["domain"] == dom and (dom == "original" or r["k"] == str(k))]
    return {m: np.nanmean([float(r[m]) for r in rr]) for m in METRICS}


def rel(rows, dom, k, m):
    o = {r["patient"]: float(r[m]) for r in rows if r["domain"] == "original"}
    return np.mean([100 * (float(r[m]) - o[r["patient"]]) / o[r["patient"]]
                    for r in rows if r["domain"] == dom and r["k"] == str(k)])


imp = []
print("\n               paper (results/camus)            ->  with ED/ES fixed")
for dom, k in [("original", ""), ("linear", 1), ("linear", 3), ("linear", 5), ("linear", 10),
               ("log", 1), ("log", 3), ("log", 5), ("log", 10)]:
    a, b = means(old, dom, k), means(new_rows, dom, k)
    print(f"{dom:8s} {str(k):>2s}  " + "  ".join(f"{m}={a[m]:.3f}->{b[m]:.3f}" for m in ("cnr", "si_myo", "edge_endo")))
    for m in METRICS:
        imp.append(dict(domain=dom, k=k, metric=m, paper=a[m], fixed=b[m], diff=b[m] - a[m]))
for k in (1, 3, 5):
    print(f"relative change linear k={k}: " + "  ".join(
        f"d{m} {rel(old, 'linear', k, m):+.1f}% -> {rel(new_rows, 'linear', k, m):+.1f}%"
        for m in ("cnr", "si_myo", "edge_endo")))
with open(f"{OUT}/edes_impact.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(imp[0])); w.writeheader(); w.writerows(imp)
