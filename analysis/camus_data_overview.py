"""CAMUS dataset overview and representativeness of the subsets used in the paper.

    python analysis/camus_data_overview.py
Writes results/camus_data/camus_overview.csv, downsampling_check.csv and
fig_camus_overview.png, and prints all numbers. Read-only on the data folder.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import csv
import glob
import os
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage, stats

import lowrank as lr

ROOT = os.environ.get("CAMUS_ROOT", "../data/CAMUS_public/CAMUS_public")
DB = os.path.join(ROOT, "database_nifti")
OUT = "results/camus_data"
EXTRA_POOR = ("patient0107,patient0113,patient0120,patient0122,patient0138,patient0154,"
              "patient0157,patient0158,patient0165,patient0174,patient0181,patient0184").split(",")
os.makedirs(OUT, exist_ok=True)


def cfg(path):
    out = {}
    for line in open(path):
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


# ------------------------------------------------------------------ 1. inventory
pats = sorted(os.path.basename(p) for p in glob.glob(os.path.join(DB, "patient*")))
split = {}
for s in ("training", "validation", "testing"):
    for p in open(os.path.join(ROOT, "database_split", f"subgroup_{s}.txt")).read().split():
        split[p] = s
keys4, keys2, files = Counter(), Counter(), Counter()
rows = []
for p in pats:
    c4, c2 = cfg(os.path.join(DB, p, "Info_4CH.cfg")), cfg(os.path.join(DB, p, "Info_2CH.cfg"))
    keys4.update(c4.keys()); keys2.update(c2.keys())
    files.update(re.sub(r"patient\d+_", "", f) for f in os.listdir(os.path.join(DB, p)))
    h4 = nib.load(os.path.join(DB, p, f"{p}_4CH_half_sequence.nii.gz")).header
    h2 = nib.load(os.path.join(DB, p, f"{p}_2CH_half_sequence.nii.gz")).header
    sh, zo = h4.get_data_shape(), h4.get_zooms()
    rows.append(dict(
        id=p, split=split.get(p, ""), quality_4ch=c4["ImageQuality"], quality_2ch=c2["ImageQuality"],
        sex=c4["Sex"], age=int(c4["Age"]), ef=float(c4["EF"]), frame_rate_4ch=float(c4["FrameRate"]),
        nbframe_4ch=int(c4["NbFrame"]), ed_4ch=int(c4["ED"]), es_4ch=int(c4["ES"]),
        nbframe_2ch=int(c2["NbFrame"]), ed_2ch=int(c2["ED"]), es_2ch=int(c2["ES"]),
        nifti_T_4ch=sh[2], nifti_T_2ch=h2.get_data_shape()[2],
        shape_4ch=f"{sh[0]}x{sh[1]}x{sh[2]}", width_px=sh[0], depth_px=sh[1],
        spacing_mm=f"{zo[0]:.3f}x{zo[1]:.3f}", dx=float(zo[0]), dy=float(zo[1]),
        in_main_100=int(p <= "patient0100"), in_extra_poor=int(p in EXTRA_POOR),
        same_patient_fields_2ch=int(all(c4[k] == c2[k] for k in ("Sex", "Age", "EF")))))
with open(f"{OUT}/camus_overview.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

print(f"patients: {len(pats)}")
print("cfg keys 4CH:", dict(keys4)); print("cfg keys 2CH:", dict(keys2))
print("files per patient:", {k: v for k, v in sorted(files.items())})
print("Sex/Age/EF identical in 4CH and 2CH cfg:", sum(r["same_patient_fields_2ch"] for r in rows), "/", len(rows))
gt = np.asarray(nib.load(os.path.join(DB, "patient0001", "patient0001_4CH_half_sequence_gt.nii.gz")).dataobj)
print("label values in gt:", np.unique(gt).tolist())
vid = np.asarray(nib.load(os.path.join(DB, "patient0001", "patient0001_4CH_half_sequence.nii.gz")).dataobj)
print("image dtype/range (patient0001):", vid.dtype, float(vid.min()), float(vid.max()),
      "integer-valued:", bool(np.all(vid == np.round(vid))))

W = np.array([r["width_px"] for r in rows]); D = np.array([r["depth_px"] for r in rows])
dx = np.array([r["dx"] for r in rows]); dy = np.array([r["dy"] for r in rows])
print(f"4CH image size (NIfTI x by y): width {W.min()}-{W.max()} (median {np.median(W):.0f}), "
      f"depth {D.min()}-{D.max()} (median {np.median(D):.0f})")
print(f"pixel spacing: dx {dx.min():.3f}-{dx.max():.3f} mm (median {np.median(dx):.3f}), "
      f"dy {dy.min():.3f}-{dy.max():.3f}, isotropic in {np.mean(np.isclose(dx, dy)) * 100:.0f}% ; "
      f"field of view depth {np.min(D * dy):.0f}-{np.max(D * dy):.0f} mm")
print("split of patients 0001-0100:", dict(Counter(r["split"] for r in rows if r["in_main_100"])),
      "| extra Poor:", dict(Counter(r["split"] for r in rows if r["in_extra_poor"])))


# ------------------------------------------------------------- 2. descriptives
def describe(name, rr):
    q = Counter(r["quality_4ch"] for r in rr); s = Counter(r["sex"] for r in rr)
    age = np.array([r["age"] for r in rr]); ef = np.array([r["ef"] for r in rr])
    nf = np.array([r["nbframe_4ch"] for r in rr]); fr = np.array([r["frame_rate_4ch"] for r in rr])
    n = len(rr)
    print(f"{name:22s} n={n:3d} | quality G/M/P {q['Good']}/{q['Medium']}/{q['Poor']} "
          f"({100 * q['Good'] / n:.0f}/{100 * q['Medium'] / n:.0f}/{100 * q['Poor'] / n:.0f}%) | "
          f"sex F/M {s['F']}/{s['M']} | age {age.mean():.1f}±{age.std():.1f} ({age.min()}-{age.max()}) | "
          f"EF {ef.mean():.1f}±{ef.std():.1f}, EF<45% {100 * np.mean(ef < 45):.0f}% | "
          f"frames {nf.mean():.1f} ({nf.min()}-{nf.max()}) | frame rate {np.median(fr):.1f} Hz median")


first = [r for r in rows if r["in_main_100"]]
rest = [r for r in rows if not r["in_main_100"]]
poor25 = [r for r in rows if r["quality_4ch"] == "Poor" and (r["in_main_100"] or r["in_extra_poor"])]
print()
for name, rr in [("all 500", rows), ("main 100 (0001-0100)", first), ("remaining 400", rest),
                 ("Poor used (25)", poor25), ("all Poor (47)", [r for r in rows if r["quality_4ch"] == "Poor"])]:
    describe(name, rr)
print("\nfirst 100 vs remaining 400:")
for key in ("quality_4ch", "sex"):
    cats = sorted({r[key] for r in rows})
    tab = [[sum(r[key] == c for r in grp) for c in cats] for grp in (first, rest)]
    chi = stats.chi2_contingency(tab)
    print(f"  {key}: chi-square p = {chi.pvalue:.3g}  (table {tab}, categories {cats})")
for key in ("age", "ef", "nbframe_4ch", "frame_rate_4ch", "width_px", "depth_px", "dx"):
    a, b = [r[key] for r in first], [r[key] for r in rest]
    print(f"  {key}: Mann-Whitney p = {stats.mannwhitneyu(a, b).pvalue:.3g}  "
          f"(median {np.median(a):.3g} vs {np.median(b):.3g})")
efc = [[sum(r["ef"] < 45 for r in g), sum(r["ef"] >= 45 for r in g)] for g in (first, rest)]
print(f"  EF<45%: chi-square p = {stats.chi2_contingency(efc).pvalue:.3g}")
print("  4CH vs 2CH quality agreement:", f"{np.mean([r['quality_4ch'] == r['quality_2ch'] for r in rows]) * 100:.0f}%")

# ------------------------------------------------------------- 3. ED / ES
for v in ("4ch", "2ch"):
    ed1 = sum(r[f"ed_{v}"] == 1 for r in rows)
    eslast = sum(r[f"es_{v}"] == r[f"nbframe_{v}"] for r in rows)
    tmatch = sum(r[f"nifti_T_{v}"] == r[f"nbframe_{v}"] for r in rows)
    print(f"{v.upper()}: ED == frame 1 in {ed1}/500; ES == last frame (NbFrame) in {eslast}/500; "
          f"NIfTI T == NbFrame in {tmatch}/500")
    odd = [(r["id"], r[f"ed_{v}"], r[f"es_{v}"], r[f"nbframe_{v}"]) for r in rows
           if r[f"ed_{v}"] != 1 or r[f"es_{v}"] != r[f"nbframe_{v}"]]
    if odd:
        print("   exceptions:", odd[:10])


# ----------------------------------------------- 4. downsampling and speckle size
def acf_fwhm(img, mask, hp_sigma):
    """FWHM (pixels) of the normalised spatial autocorrelation of the high-passed
    image inside `mask`, along rows (vertical) and columns (horizontal)."""
    x = img - ndimage.gaussian_filter(img, hp_sigma)
    m = mask.astype(float)
    x = (x - x[mask].mean()) * m
    F = lambda a: np.fft.rfft2(a, s=(2 * a.shape[0], 2 * a.shape[1]))
    num = np.fft.irfft2(F(x) * np.conj(F(x)))
    den = np.fft.irfft2(F(m) * np.conj(F(m)))
    r = num / np.maximum(den, 1) / (num[0, 0] / den[0, 0])
    out = []
    for prof in (r[:20, 0], r[0, :20]):
        i = int(np.argmax(prof < 0.5))
        lag = i - 1 + (prof[i - 1] - 0.5) / (prof[i - 1] - prof[i])   # linear interpolation
        out.append(2 * lag)
    return out


import run_camus  # noqa: E402  (reuse the exact evaluation of the paper)

check = []
for p in pats[:10]:
    vid, ed, es = lr.load_camus(os.path.join(DB, p))
    sp = float(nib.load(os.path.join(DB, p, f"{p}_4CH_half_sequence.nii.gz")).header.get_zooms()[0])
    res = dict(id=p, spacing_native_mm=sp, spacing_half_mm=2 * sp)
    for scale in (1.0, 0.5):
        v, e, s = vid, ed, es
        if scale != 1:
            v = ndimage.zoom(vid, (scale, scale, 1), order=1)
            e = ndimage.zoom(ed, scale, order=0); s = ndimage.zoom(es, scale, order=0)
        myo = ndimage.binary_erosion(e == 2, iterations=1)
        fv, fh = acf_fwhm(v[..., 0], myo, hp_sigma=6 * scale)
        tag = "native" if scale == 1 else "half"
        res[f"fwhm_vert_px_{tag}"], res[f"fwhm_horiz_px_{tag}"] = fv, fh
        res[f"fwhm_vert_mm_{tag}"], res[f"fwhm_horiz_mm_{tag}"] = fv * sp / scale, fh * sp / scale
        U, sv, Vt, meta = lr.svd_video(v, False)
        base = run_camus.evaluate(v, v, e, s)
        x3 = lr.reconstruct(U, sv, Vt, meta, 3)
        m3 = run_camus.evaluate(v, x3, e, s)
        res[f"si_orig_{tag}"] = base["si_myo"]
        res[f"dSI_k3_{tag}"] = 100 * (m3["si_myo"] - base["si_myo"]) / base["si_myo"]
        res[f"dCNR_k3_{tag}"] = 100 * (m3["cnr"] - base["cnr"]) / base["cnr"]
        res[f"dEdge_k3_{tag}"] = 100 * (m3["edge_endo"] - base["edge_endo"]) / base["edge_endo"]
        res[f"lv_corr_k3_{tag}"] = m3["lv_profile_corr"]
    check.append(res)
    print(f"{p}: speckle FWHM native {res['fwhm_vert_px_native']:.1f}x{res['fwhm_horiz_px_native']:.1f} px "
          f"({res['fwhm_vert_mm_native']:.2f}x{res['fwhm_horiz_mm_native']:.2f} mm), half-res "
          f"{res['fwhm_vert_px_half']:.1f}x{res['fwhm_horiz_px_half']:.1f} px "
          f"({res['fwhm_vert_mm_half']:.2f}x{res['fwhm_horiz_mm_half']:.2f} mm) | SI orig {res['si_orig_native']:.3f}/"
          f"{res['si_orig_half']:.3f}, dSI k3 {res['dSI_k3_native']:+.1f}/{res['dSI_k3_half']:+.1f}%, dCNR "
          f"{res['dCNR_k3_native']:+.1f}/{res['dCNR_k3_half']:+.1f}%, dEdge {res['dEdge_k3_native']:+.1f}/"
          f"{res['dEdge_k3_half']:+.1f}%, LV {res['lv_corr_k3_native']:.3f}/{res['lv_corr_k3_half']:.3f}")
with open(f"{OUT}/downsampling_check.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(check[0])); w.writeheader(); w.writerows(check)
print("mean over 10 (native / half):")
for k in ("fwhm_vert_mm", "fwhm_horiz_mm", "fwhm_vert_px", "fwhm_horiz_px", "si_orig", "dSI_k3", "dCNR_k3",
          "dEdge_k3", "lv_corr_k3"):
    a = np.array([c[f"{k}_native"] for c in check]); b = np.array([c[f"{k}_half"] for c in check])
    print(f"  {k:14s} {a.mean():7.3f}±{a.std():.3f}  /  {b.mean():7.3f}±{b.std():.3f}   "
          f"Wilcoxon p={stats.wilcoxon(a, b).pvalue:.3g}")

# ------------------------------------------------------------------ 5. figure
fig, axs = plt.subplots(2, 3, figsize=(12, 6.5))
for ax, key, lab, bins in [(axs[0, 0], "ef", "EF [%]", np.arange(5, 85, 5)),
                           (axs[0, 1], "age", "age [years]", np.arange(15, 100, 5)),
                           (axs[0, 2], "nbframe_4ch", "frames in 4CH half sequence", np.arange(4, 46, 2))]:
    ax.hist([r[key] for r in rest], bins=bins, density=True, alpha=0.5, label="patients 101-500")
    ax.hist([r[key] for r in first], bins=bins, density=True, histtype="step", lw=2, label="patients 1-100")
    ax.set_xlabel(lab); ax.set_ylabel("density")
axs[0, 0].axvline(45, color="gray", ls="--", lw=1)
axs[0, 0].legend(fontsize=8)
cats = ["Good", "Medium", "Poor"]
xx = np.arange(3)
for off, (name, rr) in zip((-0.27, 0, 0.27), [("all 500", rows), ("patients 1-100", first), ("Poor used", poor25)]):
    if name == "Poor used":
        continue
    axs[1, 0].bar(xx + off / 1.5 * 1.5, [100 * sum(r["quality_4ch"] == c for r in rr) / len(rr) for c in cats],
                  width=0.25, label=name)
axs[1, 0].set_xticks(xx); axs[1, 0].set_xticklabels(cats); axs[1, 0].set_ylabel("% of patients (4CH quality)")
axs[1, 0].legend(fontsize=8)
for off, (name, rr) in zip((-0.15, 0.15), [("all 500", rows), ("patients 1-100", first)]):
    axs[1, 1].bar(np.arange(2) + off, [100 * sum(r["sex"] == s for r in rr) / len(rr) for s in ("F", "M")],
                  width=0.3, label=name)
axs[1, 1].set_xticks([0, 1]); axs[1, 1].set_xticklabels(["F", "M"]); axs[1, 1].set_ylabel("% of patients")
axs[1, 1].legend(fontsize=8)
axs[1, 2].scatter([r["width_px"] * r["dx"] for r in rest], [r["depth_px"] * r["dy"] for r in rest], s=6,
                  alpha=0.4, label="patients 101-500")
axs[1, 2].scatter([r["width_px"] * r["dx"] for r in first], [r["depth_px"] * r["dy"] for r in first], s=8,
                  label="patients 1-100")
axs[1, 2].set_xlabel("image width [mm]"); axs[1, 2].set_ylabel("image depth [mm]"); axs[1, 2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_camus_overview.png", dpi=200)
print("saved", OUT)
