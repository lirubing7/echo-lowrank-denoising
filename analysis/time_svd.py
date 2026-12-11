"""Wall-clock time of the denoiser alone (SVD + rank-k reconstruction, both domains)
per 2D cine loop, on a few CAMUS patients and 3D-echo mid slices.

    python analysis/time_svd.py
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import glob
import os
import time

import numpy as np
from scipy import ndimage

import lowrank as lr

CAMUS = os.path.join(os.environ.get("CAMUS_ROOT", "../data/CAMUS_public/CAMUS_public"), "database_nifti")
DCM = os.environ.get("ECHO_DICOM_ROOT", "../data/dicom")


def bench(v, reps=3):
    out = {}
    for log in (False, True):
        ts = []
        for _ in range(reps):
            t = time.perf_counter()
            U, s, Vt, meta = lr.svd_video(v, log)
            lr.reconstruct(U, s, Vt, meta, 5)
            ts.append(time.perf_counter() - t)
        out["log" if log else "linear"] = min(ts)
    return out


for p in sorted(glob.glob(os.path.join(CAMUS, "patient*")))[:3]:
    v, _, _ = lr.load_camus(p)
    for sc in (0.5, 1.0):
        vv = ndimage.zoom(v, (sc, sc, 1), order=1) if sc != 1 else v
        print(f"CAMUS {os.path.basename(p)} scale {sc} shape {vv.shape}:",
              {k: f"{t:.3f}s" for k, t in bench(vv).items()})
for f in ("002A.dcm", "p023a.dcm", "p008a.dcm"):
    v, _ = lr.load_philips3d_dicom(os.path.join(DCM, f), "apical")
    print(f"3D slice {f} shape {v.shape}:", {k: f"{t:.3f}s" for k, t in bench(v).items()})
