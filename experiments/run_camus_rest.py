"""CAMUS patients outside fold 0 (400), same evaluation as dl/evaluate.py --data camus and
dl/region_oracle.py in one pass, so every method is computed only once. One CSV per patient: a restart skips
finished patients. At the end it merges with the existing fold-0 results into results/camus500_all.

    python experiments/run_camus_rest.py --root ..\\data\\CAMUS_public\\CAMUS_public\\database_nifti
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse, csv, gc, os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
from scipy import ndimage
import data as D
import lowrank as lr
from evaluate import dump

REST, ORAC, ALL = "results/sim2real_hybrid_camus_rest", "results/region_oracle_rest", "results/camus500_all"
F0, F0_ORAC = "results/sim2real_hybrid/camus_f0/metrics.csv", "results/region_oracle/metrics.csv"
NET, EDGE, HYB = "sim-supervised", "sim-supervised + LR3 edge fusion", "sim-supervised + hybrid (edge + motion)"
SELF, REG = "sim-selfsup", "region oracle (labels + valve band)"
ORDER = ["original", "LR linear k=2", "LR linear k=3", "LR linear k=5", NET, SELF, EDGE, HYB, REG]
KEYS = {"cnr": 1, "si_myo": -1, "edge_endo": 1, "epi_wall": 1, "lv_profile_corr": 1, "flow_corr": 1, "residual": 0}


def process(p, models):
    import run_camus
    from infer import denoise
    from postprocess import edge_fusion, motion_adaptive
    from region_oracle import region_fuse, region_maps
    vid, ed, es = D.load_camus_video(p, scale=1.0)
    sp = D.camus_spacing(p)
    U, s, Vt, meta = lr.svd_video(vid, log_domain=False)
    m = {"original": vid}
    for k in (2, 3, 5):
        m[f"LR linear k={k}"] = lr.reconstruct(U, s, Vt, meta, k)
    L3 = m["LR linear k=3"]
    m[NET] = denoise(*models["sup"], vid, spacing_mm=sp, target_mm=0.3)
    m[SELF] = denoise(*models["selfsup"], vid, spacing_mm=sp, target_mm=0.3)
    m[EDGE] = edge_fusion(m[NET], L3)[0]
    m[HYB] = motion_adaptive(m[EDGE], vid, L3)[0]
    if ed is not None:
        masks = region_maps(ed, es, vid.shape[-1], float(np.mean(sp)))
        cur = ndimage.gaussian_filter(vid, (1, 1, 0))
        m[REG] = region_fuse(dict(valve=cur, blood=m[NET], myo=L3, rest=m[HYB]), masks)
    pid = os.path.basename(p)
    return [dict(patient=pid, method=k, **run_camus.evaluate(vid, x, ed, es)) for k, x in m.items()]


def read(f):
    return list(csv.DictReader(open(f, newline="")))


def stats(rows):
    out = []
    for m in ORDER:
        rr = [r for r in rows if r["method"] == m]
        if rr:
            s = dict(method=m, n=len(rr))
            for k in KEYS:
                v = np.array([float(r[k]) for r in rr])
                s[k + "_mean"], s[k + "_std"] = np.nanmean(v), np.nanstd(v, ddof=1)
            out.append(s)
    return out


def wins(rows, a, b):
    d = {}
    for r in rows:
        d.setdefault(r["patient"], {})[r["method"]] = r
    out = dict(comparison=f"{a} better than {b}")
    for k, sg in KEYS.items():
        if sg:
            v = [sg * (float(x[a][k]) - float(x[b][k])) for x in d.values() if a in x and b in x]
            v = [x for x in v if np.isfinite(x)]
            out[k] = f"{sum(x > 0 for x in v)}/{len(v)}"
    return out


def merge():
    pp = os.path.join(REST, "per_patient")
    rest = [r for f in sorted(os.listdir(pp)) if f.endswith(".csv") for r in read(os.path.join(pp, f))]
    dump(os.path.join(REST, "metrics.csv"), [r for r in rest if r["method"] != REG])
    dump(os.path.join(REST, "summary.csv"), stats([r for r in rest if r["method"] != REG]))
    os.makedirs(ORAC, exist_ok=True); os.makedirs(ALL, exist_ok=True)
    name = {NET: "network", HYB: "hybrid (edge + motion)"}
    orac = [r for r in rest if r["method"] in ("original", "LR linear k=2", "LR linear k=3", NET, HYB, REG)]
    dump(os.path.join(ORAC, "metrics.csv"), [dict(r, method=name.get(r["method"], r["method"])) for r in orac])
    dump(os.path.join(ORAC, "summary.csv"),
         [dict(r, method=name.get(r["method"], r["method"])) for r in stats(orac)])
    f0 = [r for r in read(F0) if r["method"] in ORDER] + [r for r in read(F0_ORAC) if r["method"] == REG]
    # the speckle simulator was calibrated on statistics of patient0001-0100
    calib = lambda r: int(r["patient"][-4:]) <= 100
    rows = [dict(fold0=1, calibration=int(calib(r)), **r) for r in f0] + \
           [dict(fold0=0, calibration=int(calib(r)), **r) for r in rest]
    rows.sort(key=lambda r: (r["patient"], ORDER.index(r["method"])))
    dump(os.path.join(ALL, "per_patient.csv"), rows)
    dump(os.path.join(ALL, "summary.csv"), stats(rows))
    cmp = []
    for lab, sel in (("all", rows), ("fold 0", [r for r in rows if r["fold0"]]),
                     ("other folds", [r for r in rows if not r["fold0"]]),
                     ("without calibration patients", [r for r in rows if not r["calibration"]]),
                     ("without the 20 fold-0 calibration patients",
                      [r for r in rows if not (r["calibration"] and r["fold0"])])):
        cmp += [dict(subset=lab, **s) for s in stats(sel)]
    dump(os.path.join(ALL, "summary_by_subset.csv"), cmp)
    dump(os.path.join(ALL, "wins.csv"), [wins(rows, HYB, b) for b in ("LR linear k=2", "LR linear k=3", "LR linear k=5", NET, REG)])
    print("merged", len({r["patient"] for r in rows}), "patients", flush=True)


def wait_for(pid):
    import subprocess
    while str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout:
        time.sleep(20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--wait_pid", type=int, default=0)
    ap.add_argument("--sup", default="runs/sim2real/sup/model.pt")
    ap.add_argument("--selfsup", default="runs/sim2real/selfsup/model.pt")
    ap.add_argument("--check", default="", help="fold-0 patient: compare with the existing results and stop")
    a = ap.parse_args()
    if a.wait_pid:
        print("waiting for process", a.wait_pid, flush=True); wait_for(a.wait_pid)
    from infer import load_model
    models = dict(sup=load_model(a.sup), selfsup=load_model(a.selfsup))
    print("device", models["sup"][2], flush=True)
    if a.check:
        t = time.time(); new = process(os.path.join(a.root, a.check), models); print(f"{time.time() - t:.0f}s")
        old = {r["method"]: r for r in read(F0) + [x for x in read(F0_ORAC) if x["method"] == REG] if r["patient"] == a.check}
        print("max abs difference", max(abs(float(old[r["method"]][k]) - r[k]) for r in new for k in KEYS)); return
    test0 = {os.path.basename(p) for p in D.camus_split(a.root, 0)[1]}
    todo = [p for p in D.camus_split(a.root, 0)[0] if os.path.basename(p) not in test0]
    pp = os.path.join(REST, "per_patient"); os.makedirs(pp, exist_ok=True)
    failed, t0 = [], time.time()
    for i, p in enumerate(todo):
        pid = os.path.basename(p); f = os.path.join(pp, pid + ".csv")
        if os.path.exists(f):
            continue
        try:
            dump(f + ".tmp", process(p, models)); os.replace(f + ".tmp", f)
            print(f"[{i + 1}/{len(todo)}] {pid} total {time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            failed.append(pid); print(f"[{i + 1}/{len(todo)}] FAILED {pid}: {e}", flush=True); traceback.print_exc()
        gc.collect()
        if models["sup"][2] == "cuda":
            import torch; torch.cuda.empty_cache()
    merge()
    print(f"DONE failed={failed} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
