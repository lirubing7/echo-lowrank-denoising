"""Compact, undistorted layout of paper_figs.py's comparison figure for the 2-column ICIP page."""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
import lowrank as lr, data as D
from infer import load_model
from paper_figs import methods

ap = argparse.ArgumentParser()
for k in ("model", "dicom", "camus"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--patient", default="patient0006"); ap.add_argument("--out", default="paper/figs")
ap.add_argument("--dicom_col", type=int, default=120)
a = ap.parse_args()
net, cfg, dev = load_model(a.model)
vid = lr.load_philips3d_dicom(a.dicom, "apical")[0].astype(float)
dz, dx = D.dicom_spacing(a.dicom)
p = os.path.join(a.camus, a.patient)
cv, ed, es = D.load_camus_video(p, scale=1.0)
ccol = int(np.mean(np.nonzero(ed == 1)[1]))
sets = [(methods(net, cfg, dev, cv, D.camus_spacing(p)), 0, ccol, D.camus_spacing(p)),
        (methods(net, cfg, dev, vid, (dz, dx)), vid.shape[-1] // 2, a.dicom_col, (dz, dx))]
W, AR = 7.0, 0.74                                  # AR = height / width of every image panel
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
w = W * 0.97 / 4
hi, hm = w * AR, 0.46
fig, axs = plt.subplots(4, 4, figsize=(W, 2 * hi + 2 * hm + 0.42),
                        gridspec_kw=dict(height_ratios=[hi, hm, hi, hm]))
for s, (m, t, col, (sr, sc)) in enumerate(sets):
    o = m["Original"]
    rows, cols = np.nonzero(o.mean(-1) > 0.02)
    if s == 0:                                     # whole sector, centred
        r0, r1 = rows.min(), rows.max() + 1
        half = (r1 - r0) * sr / AR / sc / 2
        mid = (cols.min() + cols.max()) / 2
        c0, c1 = mid - half, mid + half
    else:                                          # LV base and valve
        c0, c1 = 40, 190
        r1 = 200; r0 = r1 - (c1 - c0) * sc * AR / sr
    for j, (k, v) in enumerate(m.items()):
        ax = axs[2 * s, j]
        ax.imshow(v[..., t], cmap="gray", vmin=0, vmax=1, aspect=sr / sc)
        ax.set_facecolor("k"); ax.set_xlim(c0, c1); ax.set_ylim(r1, r0)
        ax.axvline(col, color="w", lw=0.5, ls="--")
        mr0, mr1 = (r0, r1) if s else (r0 + 0.15 * (r1 - r0), r1)
        axs[2 * s + 1, j].imshow(v[int(mr0):int(mr1), col, :], cmap="gray", vmin=0, vmax=1, aspect="auto")
        if s == 0:
            ax.set_title(k.replace("Hybrid B", "Hybrid"), fontsize=10)
for i, lab in enumerate(("CAMUS", "M-mode", "3D echo", "M-mode")):
    axs[i, 0].set_ylabel(lab, fontsize=9)
for ax in axs.ravel():
    ax.set_xticks([]); ax.set_yticks([])
fig.subplots_adjust(left=0.03, right=0.999, bottom=0.004, top=0.952, wspace=0.015, hspace=0.04)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(a.out, f"fig_compare_icip.{ext}"), dpi=300)
print(fig.get_size_inches())
