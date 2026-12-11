"""
Step 0: how correlated is speckle between frames? Decides the neighbour offsets.

    python experiments/check_speckle_corr.py --camus <CAMUS>/database_nifti --dicom 002A.dcm

Prints the correlation of the low-rank residual (k=5) between frames t and t+lag.
Use the smallest lag whose correlation is below ~0.2 as the inner offset (--offsets).
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
import lowrank as lr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camus")
    ap.add_argument("--dicom")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    if a.camus:
        res = []
        for p in sorted(glob.glob(os.path.join(a.camus, "patient*")))[: a.n]:
            try:
                v, _, _ = D.load_camus_video(p)
            except FileNotFoundError:
                continue
            res.append(D.speckle_temporal_corr(v))
        lags = sorted(set().union(*res))
        print("CAMUS  " + "  ".join(f"lag{d}={np.mean([r[d] for r in res if d in r]):.3f}" for d in lags))
    if a.dicom:
        v, _ = lr.load_philips3d_dicom(a.dicom, mode="apical")
        r = D.speckle_temporal_corr(v.astype(np.float64))
        print("DICOM  " + "  ".join(f"lag{d}={c:.3f}" for d, c in r.items()))
    clean = lr.synthetic_phantom(T=40)
    r = D.speckle_temporal_corr(D.default_speckle(clean, 0))
    print("old synthetic speckle  " + "  ".join(f"lag{d}={c:.3f}" for d, c in r.items()))


if __name__ == "__main__":
    main()
