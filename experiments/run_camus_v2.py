"""Phase-2 CAMUS rank sweep (experiments A and B).

    python experiments/run_camus_v2.py --view 4CH --n 100 --scale 0.5 --modes full,sector --out results/camus_sector
    python experiments/run_camus_v2.py --view 4CH --scale 1 --modes sector --out results/camus500_4ch   (all 500)

For each patient, SVD mode (full image / sector only) and domain (linear / log) it records the four
automatic ranks and the metrics (camus_eval.Evaluator, physical-unit definitions) at the fixed ranks
and at every automatically selected rank. Rows are appended as patients finish (resumable: patients
already in metrics_per_patient.csv are skipped).
Output: metrics_per_patient.csv, auto_ranks.csv, patient_info.csv
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import csv
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

import camus_eval as ce  # noqa: E402

A = None


def work(pdir):
    t0 = time.time()
    pid = os.path.basename(pdir)
    try:
        d = ce.load(pdir, A.view, A.scale)
    except Exception as e:  # noqa: BLE001
        return pid, None, None, dict(patient=pid, error=repr(e))
    vid = d["vid"]
    H, W, T = vid.shape
    inf = dict(patient=pid, view=A.view, T=T, split=ce.split_of(pid), **ce.info(pdir, A.view),
               n_sector=int(d["sector"].sum()), px_mm=d["px_mm"])
    ev = ce.Evaluator(d, flow=not A.no_flow)
    rows = [dict(patient=pid, mode="original", domain="original", k=T, rule="", **ev(vid))]
    autos = []
    fixed = [int(k) for k in A.ranks.split(",")]
    for mode in A.modes.split(","):
        sec = d["sector"] if mode == "sector" else None
        m = int(sec.sum()) if sec is not None else H * W
        for dom in A.domains.split(","):
            U, s, Vt, meta = ce.svd(vid, dom == "log", sec)
            ar = ce.auto_ranks(s, m, T)
            autos.append(dict(patient=pid, mode=mode, domain=dom, T=T, **ar))
            ks = sorted({k for k in fixed if k < T} | {min(v, T) for v in ar.values()})
            for k in ks:
                rule = "+".join([r for r, v in ar.items() if min(v, T) == k])
                rows.append(dict(patient=pid, mode=mode, domain=dom, k=k, rule=rule,
                                 **ev(ce.recon(U, s, Vt, meta, k))))
    inf["seconds"] = round(time.time() - t0, 1)
    return pid, rows, autos, inf


def append(path, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def main():
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="4CH")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--modes", default="full,sector")
    ap.add_argument("--domains", default="linear,log")
    ap.add_argument("--ranks", default="1,2,3,4,5,6,8,10,15,20")
    ap.add_argument("--no_flow", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    os.makedirs(A.out, exist_ok=True)
    mp = os.path.join(A.out, "metrics_per_patient.csv")
    done = set()
    if os.path.exists(mp):
        done = {r["patient"] for r in csv.DictReader(open(mp))}
    pats = [p for p in ce.patients(A.n) if os.path.basename(p) not in done]
    print(f"{len(pats)} patients to do ({len(done)} done)", flush=True)
    t0 = time.time()
    with Pool(A.workers, initializer=_init, initargs=(A,)) as pool:
        for i, (pid, rows, autos, inf) in enumerate(pool.imap_unordered(work, pats), 1):
            if rows is None:
                append(os.path.join(A.out, "errors.csv"), [inf])
                print("ERROR", pid, inf["error"], flush=True)
                continue
            append(os.path.join(A.out, "auto_ranks.csv"), autos)
            append(os.path.join(A.out, "patient_info.csv"), [inf])
            append(mp, rows)
            el = time.time() - t0
            print(f"[{i}/{len(pats)}] {pid} T={inf['T']} {inf['seconds']}s  elapsed {el / 60:.1f} min, "
                  f"eta {el / i * (len(pats) - i) / 60:.0f} min", flush=True)
    print("done", A.out, flush=True)


def _init(a):
    global A
    A = a


if __name__ == "__main__":
    main()
