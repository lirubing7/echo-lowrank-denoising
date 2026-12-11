"""Statistics of real echo speckle, to be matched by a physically based simulation,
and the same measures on the current synthetic phantom.

Sources
  CAMUS 4CH, patients 0001-0100, native resolution (0.308 mm), ED/ES order fixed.
  3D echo (Philips QLAB), first 15 of the 103 recordings used in the paper, mid long-axis slice.
  Phantom: lowrank.synthetic_phantom() + add_speckle(looks=1), as in run_synthetic.py.

Per source/patient
  1. ROIs: CAMUS myocardium (label 2, eroded 2 px) and LV cavity (label 1, eroded 3 px) at ED and ES;
     3D echo: automatically chosen 15x15 px tissue patches (bright, low gradient) and blood patches (dark).
  2. First-order: gray mean/std (0-255, log-compressed B-mode); std in dB for an assumed dynamic range
     DR = 50 / 60 dB (std_dB = std_gray * DR / 255; fully developed speckle: 5.57 dB); the DR that would make
     the myocardium fully developed (DR_eff = 5.57 * 255 / std_gray); de-compressed envelope
     R = 10^(gray * DR / 255 / 20) -> Nakagami m (moment estimate, m = 1 Rayleigh) and envelope SNR
     mean/std (Rayleigh 1.91).
  3. Speckle size: normalised autocovariance of the high-passed image (Gaussian sigma = 6 px removed) in the
     myocardium at ED; FWHM along rows (~axial) and columns (~lateral) in px and mm; shallow vs deep third.
  4. Temporal: correlation of the high-passed pattern (sigma = 4 px) at the same pixels for frame lags 1-3, in
     the region that is myocardium (or cavity) at both ED and ES; lags also in ms from the frame rate.

    python speckle_stats.py
Outputs in results/speckle_stats/.
"""
import csv
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy import ndimage

import lowrank as lr

DB = os.path.join(os.environ.get("CAMUS_ROOT", "../data/CAMUS_public/CAMUS_public"), "database_nifti")
DCM = os.environ.get("ECHO_DICOM_ROOT", "../data/dicom")
OUT = "results/speckle_stats"
DRS = (50, 60)
SD_DB_RAYLEIGH = 5.57
HP_ACF, HP_T = 6, 4
LAGS = (1, 2, 3)
ACF_HALF = 15                       # half-size of the stored 2D ACF map


# ------------------------------------------------------------------ helpers
def local_first_order(img, mask, prefix, w=11, store=None):
    """First-order statistics inside w x w windows fully inside mask (removes the slowly varying
    tissue brightness that inflates whole-ROI statistics); medians over windows."""
    full = ndimage.binary_erosion(mask, structure=np.ones((w, w)))
    ys, xs = np.nonzero(full)
    if len(ys) == 0:
        return {}
    sel = np.arange(0, len(ys), max(1, len(ys) // 200))          # up to ~200 windows
    sd, mm = {dr: [] for dr in DRS}, {dr: [] for dr in DRS}
    sg = []
    h = w // 2
    for i in sel:
        g = img[ys[i] - h:ys[i] + h + 1, xs[i] - h:xs[i] + h + 1].ravel().astype(float)
        sg.append(g.std())
        for dr in DRS:
            inten = 10 ** (g * dr / 255 / 10)
            mm[dr].append(inten.mean() ** 2 / inten.var())
            env = np.sqrt(inten); sd[dr].append(env.mean() / env.std())
            if store is not None and g.min() > 0:
                store.setdefault(dr, []).append(env / np.sqrt(inten.mean()))
    r = {f"{prefix}_local_gray_std": float(np.median(sg)),
         f"{prefix}_local_DR_eff": SD_DB_RAYLEIGH * 255 / float(np.median(sg)),
         f"{prefix}_n_windows": len(sel)}
    for dr in DRS:
        r[f"{prefix}_local_std_dB_DR{dr}"] = float(np.median(sg)) * dr / 255
        r[f"{prefix}_local_nakagami_m_DR{dr}"] = float(np.median(mm[dr]))
        r[f"{prefix}_local_env_snr_DR{dr}"] = float(np.median(sd[dr]))
    return r


def first_order(g, prefix):
    """g: gray values (0-255) in a region."""
    r = {f"{prefix}_gray_mean": g.mean(), f"{prefix}_gray_std": g.std()}
    for dr in DRS:
        r[f"{prefix}_std_dB_DR{dr}"] = g.std() * dr / 255
        env = 10 ** (g * dr / 255 / 20)
        i = env ** 2
        r[f"{prefix}_nakagami_m_DR{dr}"] = i.mean() ** 2 / i.var()
        r[f"{prefix}_env_snr_DR{dr}"] = env.mean() / env.std()
    r[f"{prefix}_DR_eff"] = SD_DB_RAYLEIGH * 255 / g.std()
    return r


def acf_map(img, mask, hp):
    """Normalised autocovariance of the high-passed image inside mask (masked FFT estimate)."""
    x = img - ndimage.gaussian_filter(img, hp)
    m = mask.astype(float)
    x = (x - x[mask].mean()) * m
    F = lambda a: np.fft.fft2(a, s=(2 * a.shape[0], 2 * a.shape[1]))
    num = np.real(np.fft.ifft2(F(x) * np.conj(F(x))))
    den = np.real(np.fft.ifft2(F(m) * np.conj(F(m))))
    r = num / np.maximum(den, 1)
    r = r / r[0, 0]
    r = np.fft.fftshift(r)
    c = np.array(r.shape) // 2
    return r[c[0] - ACF_HALF:c[0] + ACF_HALF + 1, c[1] - ACF_HALF:c[1] + ACF_HALF + 1]


def fwhm(prof):
    """prof starts at lag 0 (=1)."""
    i = int(np.argmax(prof < 0.5))
    if i == 0:
        return np.nan
    return 2 * (i - 1 + (prof[i - 1] - 0.5) / (prof[i - 1] - prof[i]))


def acf_fwhm(img, mask, hp):
    a = acf_map(img, mask, hp)
    c = ACF_HALF
    return fwhm(a[c:, c]), fwhm(a[c, c:]), a


def tcorr(vid, mask, hp, lags=LAGS):
    hpv = np.stack([vid[..., t] - ndimage.gaussian_filter(vid[..., t], hp) for t in range(vid.shape[-1])], -1)
    out = {}
    for L in lags:
        cs = [np.corrcoef(hpv[..., t][mask], hpv[..., t + L][mask])[0, 1] for t in range(vid.shape[-1] - L)]
        out[L] = float(np.mean(cs)) if cs else np.nan
    return out


# ------------------------------------------------------------------ CAMUS
def load_camus_gray(pdir):
    pid = os.path.basename(pdir)
    rd = lambda s: np.asarray(nib.load(os.path.join(pdir, f"{pid}_4CH_{s}.nii.gz")).dataobj)
    vid = np.transpose(rd("half_sequence"), (1, 0, 2)).astype(np.float64)
    ed = np.transpose(rd("ED_gt"), (1, 0)).astype(int)
    es = np.transpose(rd("ES_gt"), (1, 0)).astype(int)
    if lr.camus_is_reversed(pdir, "4CH", vid.shape[-1]):
        vid = vid[..., ::-1].copy()
    cfg = open(os.path.join(pdir, "Info_4CH.cfg")).read()
    fr = float(re.search(r"FrameRate:\s*([\d.]+)", cfg).group(1))
    sp = float(nib.load(os.path.join(pdir, f"{pid}_4CH_half_sequence.nii.gz")).header.get_zooms()[0])
    return vid, ed, es, fr, sp


def camus_patient(pdir, acc):
    vid, ed, es, fr, sp = load_camus_gray(pdir)
    T = vid.shape[-1]
    r = dict(source="CAMUS", id=os.path.basename(pdir), frame_rate_hz=fr, spacing_mm=sp, T=T)
    myo_ed = ndimage.binary_erosion(ed == 2, iterations=2); myo_es = ndimage.binary_erosion(es == 2, iterations=2)
    cav_ed = ndimage.binary_erosion(ed == 1, iterations=3); cav_es = ndimage.binary_erosion(es == 1, iterations=3)
    g_myo = np.concatenate([vid[..., 0][myo_ed], vid[..., -1][myo_es]])
    g_cav = np.concatenate([vid[..., 0][cav_ed], vid[..., -1][cav_es]])
    r.update(first_order(g_myo, "myo")); r.update(first_order(g_cav, "blood"))
    r.update(local_first_order(vid[..., 0], ed == 2, "myo", store=acc["local_env"]))
    r.update(local_first_order(vid[..., 0], ed == 1, "blood"))
    acc["env_myo"].append(g_myo)
    # speckle size at ED in the myocardium, whole ROI and shallow / deep thirds of its depth extent
    fa, fl, a = acf_fwhm(vid[..., 0], myo_ed, HP_ACF)
    acc["acf"].append(a)
    r.update(fwhm_axial_px=fa, fwhm_lateral_px=fl, fwhm_axial_mm=fa * sp, fwhm_lateral_mm=fl * sp)
    rows_ = np.nonzero(myo_ed)[0]
    lo, hi = np.percentile(rows_, [33.3, 66.7])
    yy = np.arange(vid.shape[0])[:, None]
    for name, sel in (("shallow", yy < lo), ("deep", yy > hi)):
        m = myo_ed & sel
        if m.sum() > 200:
            fa_, fl_, _ = acf_fwhm(vid[..., 0], m, HP_ACF)
            r[f"fwhm_axial_mm_{name}"], r[f"fwhm_lateral_mm_{name}"] = fa_ * sp, fl_ * sp
            r[f"depth_mm_{name}"] = float(np.mean(np.nonzero(m)[0])) * sp
    # temporal correlation where the label is the same at ED and ES
    myo_both = ndimage.binary_erosion((ed == 2) & (es == 2), iterations=1)
    cav_both = ndimage.binary_erosion((ed == 1) & (es == 1), iterations=3)
    for name, m in (("myo", myo_both), ("blood", cav_both)):
        if m.sum() > 50:
            for L, c in tcorr(vid, m, HP_T).items():
                r[f"{name}_tcorr_lag{L}"] = c
    for L in LAGS:
        r[f"lag{L}_ms"] = 1000 * L / fr
    return r


# ------------------------------------------------------------------ 3D echo
def pick_patches(img, sector, kind, n=20, w=15):
    m = ndimage.uniform_filter(img, w)
    g = ndimage.uniform_filter(ndimage.gaussian_gradient_magnitude(img, 2), w)
    ok = ndimage.binary_erosion(sector, iterations=w)
    vals = m[ok]
    if kind == "tissue":
        score = np.where(ok & (m > np.median(vals)), g, np.inf)
    else:
        score = np.where(ok & (m < np.percentile(vals, 15)), m, np.inf)
    taken = np.zeros_like(sector)
    out = np.zeros_like(sector)
    for idx in np.argsort(score, axis=None):
        if not np.isfinite(score.flat[idx]) or out.sum() >= n * w * w:
            break
        y, x = np.unravel_index(idx, img.shape)
        y0, x0 = y - w // 2, x - w // 2
        if taken[max(y0 - 2, 0):y0 + w + 2, max(x0 - 2, 0):x0 + w + 2].any():
            continue
        out[y0:y0 + w, x0:x0 + w] = True
        taken[y0:y0 + w, x0:x0 + w] = True
    return out


def dicom_recording(path, ft, acc):
    v, ft2 = lr.load_philips3d_dicom(path, "apical")
    ft = ft if np.isfinite(ft) else ft2
    vid = v.astype(np.float64) * 255
    sector = lr.sector_mask(v)
    mean_img = vid.mean(-1)
    tis = pick_patches(mean_img, sector, "tissue")
    bld = pick_patches(mean_img, sector, "blood")
    r = dict(source="3D", id=os.path.basename(path), T=vid.shape[-1],
             frame_rate_hz=1000 / ft if np.isfinite(ft) and ft > 0 else np.nan)
    r.update(first_order(vid[..., 0][tis], "myo")); r.update(first_order(vid[..., 0][bld], "blood"))
    r.update(local_first_order(vid[..., 0], ndimage.binary_dilation(tis, iterations=1), "myo"))
    acc["env_3d"].append(vid[..., 0][tis])
    fa, fl, a = acf_fwhm(vid[..., 0], tis, HP_ACF)
    r.update(fwhm_axial_px=fa, fwhm_lateral_px=fl)
    for name, m in (("myo", tis), ("blood", bld)):
        for L, c in tcorr(vid, m, HP_T).items():
            r[f"{name}_tcorr_lag{L}"] = c
    for L in LAGS:
        r[f"lag{L}_ms"] = L * ft if np.isfinite(ft) else np.nan
    return r


# ------------------------------------------------------------------ phantom
def phantom():
    clean = lr.synthetic_phantom(T=40)
    noisy = lr.add_speckle(clean, looks=1.0, seed=0)
    vid = noisy * 255
    myo = ndimage.binary_erosion(np.abs(clean[..., 0] - 0.75) < 0.05, iterations=2)
    cav = ndimage.binary_erosion(clean[..., 0] < 0.1, iterations=3)
    r = dict(source="phantom", id="phantom", T=40)
    g = vid[..., 0][myo]
    r.update(myo_gray_mean=g.mean(), myo_gray_std=g.std(), myo_SI_linear=g.std() / g.mean())
    i = g.astype(float)          # the phantom is linear (not log-compressed): treat the value as intensity
    r["myo_nakagami_m_as_intensity"] = i.mean() ** 2 / i.var()
    env = np.sqrt(i)
    r["myo_env_snr_as_intensity"] = env.mean() / env.std()
    r["myo_nakagami_m_as_envelope"] = (g ** 2).mean() ** 2 / (g ** 2).var()
    r["myo_env_snr_as_envelope"] = g.mean() / g.std()
    r["myo_frac_clipped"] = float(np.mean(g >= 254.99))
    r["myo_effective_looks_linear"] = (g.mean() / g.std()) ** 2
    r.update(local_first_order(vid[..., 0], myo, "myo_linear_as_gray"))
    fa, fl, a = acf_fwhm(vid[..., 0], myo, HP_ACF)
    r.update(fwhm_axial_px=fa, fwhm_lateral_px=fl)
    # temporal: pixels that are myocardium (or cavity) in EVERY frame, so no moving edge enters the ROI
    myo_all = ndimage.binary_erosion(np.all(np.abs(clean - 0.75) < 0.05, axis=-1), iterations=1)
    cav_all = ndimage.binary_erosion(np.all(clean < 0.1, axis=-1), iterations=1)
    r["myo_tcorr_npix"], r["blood_tcorr_npix"] = int(myo_all.sum()), int(cav_all.sum())
    for name, m in (("myo", myo_all), ("blood", cav_all)):
        for L, c in tcorr(vid, m, HP_T).items():
            r[f"{name}_tcorr_lag{L}"] = c
    return r, a, g


# ------------------------------------------------------------------ main
def summarise(rows, src):
    rr = [r for r in rows if r["source"] == src]
    keys = [k for k in rr[0] if k not in ("source", "id")]
    keys = sorted({k for r in rr for k in r} - {"source", "id"})
    out = []
    for k in keys:
        v = np.array([r.get(k, np.nan) for r in rr], float)
        out.append(dict(source=src, measure=k, n=int(np.sum(~np.isnan(v))), mean=np.nanmean(v), std=np.nanstd(v),
                        median=np.nanmedian(v)))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    acc = dict(env_myo=[], acf=[], env_3d=[], local_env={})
    rows = []
    for i, p in enumerate(sorted(glob.glob(os.path.join(DB, "patient*")))[:100]):
        rows.append(camus_patient(p, acc))
        if (i + 1) % 10 == 0:
            print("CAMUS", i + 1, flush=True)
    used = [r for r in csv.DictReader(open("results/dicom/metrics_per_file.csv")) if r["domain"] == "original"
            and r["category"] == "philips3d"]
    acc3 = dict(env_myo=[], acf=[], env_3d=[])
    for r in used[:15]:
        rows.append(dicom_recording(os.path.join(DCM, r["file"]), float(r["frame_time"] or "nan"), acc3))
        print("3D", r["file"], flush=True)
    ph, ph_acf, ph_g = phantom()
    rows.append(ph)

    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(f"{OUT}/speckle_stats_per_patient.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    summ = summarise(rows, "CAMUS") + summarise(rows, "3D") + summarise(rows, "phantom")
    with open(f"{OUT}/speckle_stats_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0])); w.writeheader(); w.writerows(summ)
    for src in ("CAMUS", "3D", "phantom"):
        print(f"\n{src}:")
        for s in summ:
            if s["source"] == src:
                print(f"  {s['measure']:28s} {s['mean']:9.3f} +- {s['std']:.3f}  (median {s['median']:.3f}, n={s['n']})")

    # ---------------- figure
    fig, axs = plt.subplots(2, 3, figsize=(14, 8.5))
    # (a) envelope histograms: 11x11 windows in the CAMUS myocardium, each normalised by its rms
    from scipy.special import gamma as G
    for ax, dr in zip(axs[0, :2], DRS):
        e = np.concatenate(acc["local_env"][dr])
        ax.hist(e, bins=100, range=(0, 3), density=True, alpha=0.6, label="CAMUS myocardium (11x11 windows)")
        x = np.linspace(0.001, 3, 300)
        ax.plot(x, 2 * x * np.exp(-x ** 2), "k--", lw=1.5, label="Rayleigh (m = 1)")
        m = np.nanmedian([r.get(f"myo_local_nakagami_m_DR{dr}", np.nan) for r in rows if r["source"] == "CAMUS"])
        ax.plot(x, 2 * m ** m / G(m) * x ** (2 * m - 1) * np.exp(-m * x ** 2), "r-", lw=1.5,
                label=f"Nakagami m = {m:.2f} (median)")
        ax.set_title(f"De-compressed envelope, assumed DR = {dr} dB", fontsize=11)
        ax.set_xlabel("envelope / local rms"); ax.legend(fontsize=8)    # (b) ACF maps
    a_c = np.mean(acc["acf"], 0)
    ax = axs[0, 2]
    im = ax.imshow(a_c, cmap="viridis", vmin=-0.2, vmax=1,
                   extent=[-ACF_HALF - .5, ACF_HALF + .5, ACF_HALF + .5, -ACF_HALF - .5])
    ax.contour(np.arange(-ACF_HALF, ACF_HALF + 1), np.arange(-ACF_HALF, ACF_HALF + 1), a_c, levels=[0.5], colors="w")
    ax.contour(np.arange(-ACF_HALF, ACF_HALF + 1), np.arange(-ACF_HALF, ACF_HALF + 1), ph_acf, levels=[0.5],
               colors="r", linestyles="--")
    ax.set_title("Speckle autocovariance (myocardium), px\nwhite: CAMUS 0.5 contour, red dashed: phantom", fontsize=10)
    ax.set_xlabel("lateral lag (columns)"); ax.set_ylabel("axial lag (rows)")
    plt.colorbar(im, ax=ax, fraction=0.046)
    # (c) temporal correlation vs lag
    ax = axs[1, 0]
    for src, st in (("CAMUS", "o-"), ("3D", "s-"), ("phantom", "^-")):
        rr = [r for r in rows if r["source"] == src]
        for reg, col in ((("myo", "C3"),) if src == "phantom" else (("myo", "C3"), ("blood", "C0"))):
            mu = [np.nanmean([r.get(f"{reg}_tcorr_lag{L}", np.nan) for r in rr]) for L in LAGS]
            sd = [np.nanstd([r.get(f"{reg}_tcorr_lag{L}", np.nan) for r in rr]) for L in LAGS]
            ax.errorbar(LAGS, mu, yerr=sd, fmt=st, color=col, ms=5, capsize=2,
                        alpha=1 if src == "CAMUS" else 0.6,
                        label=f"{src} {'tissue' if reg == 'myo' else 'blood'}")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(LAGS); ax.set_xlabel("frame lag"); ax.set_ylabel("correlation of high-passed pattern")
    ax.set_title("Frame-to-frame speckle correlation (same pixels)", fontsize=11); ax.legend(fontsize=7, ncol=2)
    # (d) gray histograms: CAMUS myo vs phantom myo
    ax = axs[1, 1]
    ax.hist(np.concatenate(acc["env_myo"]), bins=64, range=(0, 255), density=True, alpha=0.6, label="CAMUS myocardium")
    ax.hist(np.concatenate(acc3["env_3d"]), bins=64, range=(0, 255), density=True, alpha=0.5, label="3D echo tissue")
    ax.hist(ph_g, bins=64, range=(0, 255), density=True, histtype="step", lw=2, color="k", label="phantom myocardium")
    ax.set_xlabel("gray level (0-255)"); ax.set_title("Gray-level histograms", fontsize=11); ax.legend(fontsize=8)
    # (e) speckle size vs depth
    ax = axs[1, 2]
    rr = [r for r in rows if r["source"] == "CAMUS"]
    for k, lab, c in (("axial", "axial (rows)", "C1"), ("lateral", "lateral (columns)", "C2")):
        for d, mk in (("shallow", "o"), ("deep", "s")):
            ax.scatter([r.get(f"depth_mm_{d}", np.nan) for r in rr], [r.get(f"fwhm_{k}_mm_{d}", np.nan) for r in rr],
                       s=10, marker=mk, color=c, alpha=0.6, label=f"{lab}, {d} third")
    ax.set_xlabel("depth (mm)"); ax.set_ylabel("speckle FWHM (mm)")
    ax.set_title("CAMUS speckle size vs depth (myocardium, ED)", fontsize=11); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_speckle_stats.png", dpi=170)
    print("saved", OUT)


if __name__ == "__main__":
    main()

