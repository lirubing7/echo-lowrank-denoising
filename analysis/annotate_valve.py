"""
Click the mitral valve on a few frames of a DICOM cine (about 10 minutes).

    python analysis/annotate_valve.py --dicom "<recording>.dcm"

For each of the 8 frames shown (spread over one cardiac cycle), click in this order:
    1. septal (left in the image) mitral annulus point
    2. lateral (right in the image) mitral annulus point
    3. tip of the anterior leaflet   (optional: press Enter to skip if you cannot see it)
    4. tip of the posterior leaflet  (optional: press Enter to skip)
Right-click removes the last point, Enter goes to the next frame.
Saves results/annotations/<file>_valve.csv with columns frame, point, row, col (pixels of the
apical cine as returned by lowrank.load_philips3d_dicom(mode="apical")).
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
import lowrank as lr  # noqa: E402

NAMES = ["annulus_septal", "annulus_lateral", "leaflet_anterior_tip", "leaflet_posterior_tip"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dicom", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default="results/annotations")
    ap.add_argument("--frames", default="",
                    help="comma-separated frame numbers to (re)annotate, e.g. 0,3; the other frames already "
                         "in the CSV are kept (a backup _backup.csv is written first)")
    a = ap.parse_args()
    vid, _ = lr.load_philips3d_dicom(a.dicom, "apical")
    dz, dx = D.dicom_spacing(a.dicom)
    T = vid.shape[-1]
    frames = np.unique(np.linspace(0, T - 1, a.n).round().astype(int))
    os.makedirs(a.out, exist_ok=True)
    tag = os.path.splitext(os.path.basename(a.dicom))[0].replace(" ", "_")
    path = os.path.join(a.out, f"{tag}_valve.csv")
    rows = []
    if a.frames:
        frames = [int(x) for x in a.frames.split(",")]
        if os.path.exists(path):
            import shutil
            shutil.copy(path, path.replace(".csv", "_backup.csv"))
            with open(path, newline="") as f:
                rows = [r for r in csv.DictReader(f) if int(r["frame"]) not in frames]
    for i, t in enumerate(frames):
        fig, ax = plt.subplots(figsize=(8, 8 * vid.shape[0] * dz / (vid.shape[1] * dx)))
        ax.imshow(vid[..., t], cmap="gray", vmin=0, vmax=1, aspect=dz / dx)
        ax.set_title(f"frame {t} ({i + 1}/{len(frames)}): click septal annulus, lateral annulus, "
                     f"[anterior tip], [posterior tip]; Enter = next", fontsize=9)
        pts = plt.ginput(n=4, timeout=0, show_clicks=True)
        plt.close(fig)
        for name, (c, r) in zip(NAMES, pts):
            rows.append(dict(frame=int(t), point=name, row=round(r, 2), col=round(c, 2)))
        print(f"frame {t}: {len(pts)} points")
        rows.sort(key=lambda r: (int(r["frame"]), NAMES.index(r["point"])))
        with open(path, "w", newline="") as f:                 # save after every frame
            w = csv.DictWriter(f, fieldnames=["frame", "point", "row", "col"])
            w.writeheader(); w.writerows(rows)
    print("saved", path)


if __name__ == "__main__":
    main()
