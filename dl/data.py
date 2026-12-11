"""
Data utilities for LR-TBSN (low-rank guided temporal blind-spot network).

For every frame t of a cine (H, W, T) we build
    inputs  = [y_{t+o} for o in offsets] + [L_t]      (C = len(offsets) + 1 channels)
    target  = y_t                                     (noisy frame itself -> self-supervised)
    clean_t = x_t                                     (only for synthetic data, optional)
where L_t is the leave-one-out low-rank prior: the rank-k projection of y_t onto the
spatial subspace spanned by all OTHER frames. Only k/(H*W) of y_t's noise leaks into L_t.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import glob
import importlib
import os
import sys

import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lowrank as lr  # noqa: E402

EPS = 1e-3


# --------------------------------------------------------------------------
# Domain transform (log or linear), with per-video normalisation
# --------------------------------------------------------------------------
def to_domain(video, domain):
    return np.log(video + EPS) if domain == "log" else video.astype(np.float64)


def from_domain(z, domain):
    return np.exp(z) - EPS if domain == "log" else z


# --------------------------------------------------------------------------
# Leave-one-out low-rank prior
# --------------------------------------------------------------------------
def loo_prior(z, k):
    """z: (H, W, T) video in the working domain. Returns L (H, W, T).

    L[..., t] = U_k^{(-t)} U_k^{(-t)T} z_t, with U_k^{(-t)} the top-k left singular
    vectors of the Casorati matrix without column t. Computed through the T x T Gram
    matrix, so it costs T small eigen-decompositions instead of T big SVDs.
    """
    H, W, T = z.shape
    X = z.reshape(-1, T)
    G = X.T @ X
    L = np.empty_like(X)
    for t in range(T):
        keep = np.r_[0:t, t + 1:T]
        w, V = np.linalg.eigh(G[np.ix_(keep, keep)])         # ascending
        kk = min(k, len(keep))
        w, V = w[-kk:], V[:, -kk:]
        coef = V @ ((V.T @ G[keep, t]) / np.maximum(w, 1e-12))  # weights on the other frames
        L[:, t] = X[:, keep] @ coef
    return L.reshape(H, W, T)


def full_lowrank(z, k):
    """Ordinary rank-k reconstruction (the baseline) in the working domain."""
    U, s, Vt = np.linalg.svd(z.reshape(-1, z.shape[-1]), full_matrices=False)
    return ((U[:, :k] * s[:k]) @ Vt[:k]).reshape(z.shape)


# --------------------------------------------------------------------------
# Window construction
# --------------------------------------------------------------------------
def reflect_index(i, T):
    """Mirror an out-of-range frame index back into [0, T)."""
    if T == 1:
        return 0
    period = 2 * (T - 1)
    i = i % period
    return i if i < T else period - i


def build_samples(noisy, k, offsets, domain="log", clean=None, use_prior=True):
    """One video -> dict of arrays: inp (T, C, H, W), tgt (T, 1, H, W), prior, clean,
    plus normalisation stats (mu, sd) to undo it."""
    z = to_domain(noisy, domain)
    mu, sd = float(z.mean()), float(z.std() + 1e-6)
    zn = (z - mu) / sd
    T = z.shape[-1]
    L = loo_prior(zn, k) if use_prior else np.zeros_like(zn)
    chans = []
    for t in range(T):
        c = [zn[..., reflect_index(t + o, T)] for o in offsets]
        c.append(L[..., t])
        chans.append(np.stack(c, 0))
    out = dict(inp=np.stack(chans, 0).astype(np.float32),
               tgt=np.moveaxis(zn, -1, 0)[:, None].astype(np.float32),
               prior=np.moveaxis(L, -1, 0)[:, None].astype(np.float32),
               mu=mu, sd=sd)
    if clean is not None:
        zc = (to_domain(clean, domain) - mu) / sd
        out["clean"] = np.moveaxis(zc, -1, 0)[:, None].astype(np.float32)
    return out


# --------------------------------------------------------------------------
# Simulation hooks (switch to the new realistic speckle simulator here)
# --------------------------------------------------------------------------
def load_fn(spec):
    """'module:function' -> callable. Module is searched in the echo_lowrank folder."""
    mod, fn = spec.split(":")
    return getattr(importlib.import_module(mod), fn)


def default_speckle(clean, seed=0):
    return lr.add_speckle(clean, looks=1.0, seed=seed)


def random_phantom(rng, H=128, W=128, T=40):
    """Random variant of lowrank.synthetic_phantom (size, wall, shape, phase, levels)."""
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx = H * rng.uniform(0.42, 0.58), W * rng.uniform(0.42, 0.58)
    r0, dr = rng.uniform(0.17, 0.25), rng.uniform(0.04, 0.09)
    w0, dw = rng.uniform(0.06, 0.10), rng.uniform(0.01, 0.04)
    ry = rng.uniform(1.3, 1.9)
    bg, myo, cav = rng.uniform(0.25, 0.45), rng.uniform(0.6, 0.85), rng.uniform(0.02, 0.1)
    cycles, ph0 = rng.uniform(0.7, 1.5), rng.uniform(0, 2 * np.pi)
    vid = np.zeros((H, W, T))
    for t in range(T):
        phase = 0.5 * (1 - np.cos(2 * np.pi * cycles * t / T + ph0))
        r_in = H * (r0 - dr * phase)
        r_out = r_in + H * (w0 + dw * phase)
        r = np.sqrt(((yy - cy) / ry) ** 2 + (xx - cx) ** 2)
        img = np.full((H, W), bg)
        img[r < r_out] = myo
        img[r < r_in] = cav
        vid[..., t] = ndimage.gaussian_filter(img, 1.0)
    return vid


# --------------------------------------------------------------------------
# Real data loaders -> list of noisy videos (H, W, T) in [0, 1]
# --------------------------------------------------------------------------
def camus_split(root, fold=0, n_folds=5, view="4CH"):
    pats = sorted(glob.glob(os.path.join(root, "patient*")))
    test = [p for i, p in enumerate(pats) if i % n_folds == fold]
    train = [p for i, p in enumerate(pats) if i % n_folds != fold]
    return train, test


def load_camus_video(p, view="4CH", scale=0.5):
    vid, ed, es = lr.load_camus(p, view)
    if scale != 1:
        vid = ndimage.zoom(vid, (scale, scale, 1), order=1)
        ed = None if ed is None else ndimage.zoom(ed, scale, order=0)
        es = None if es is None else ndimage.zoom(es, scale, order=0)
    return vid, ed, es


def dicom_train_slices(path, scale=0.5, step=4, exclude=6):
    """Long-axis 2D cines from a 3D+t Philips volume, skipping the mid slice
    (which is kept for testing, as in run_dicom.py --mode apical)."""
    vol, _ = lr.load_philips3d_dicom(path, mode="volume", scale=1.0)   # (Z, Y, X, T)
    Y = vol.shape[1]
    vids = []
    for y in range(0, Y, step):
        if abs(y - Y // 2) <= exclude:
            continue
        v = vol[:, y, :, :]                                            # (Z, X, T)
        if v.mean() < 0.02:                                            # outside the sector
            continue
        if scale != 1:
            v = ndimage.zoom(v, (scale, scale, 1), order=1)
        vids.append(v.astype(np.float64))
    return vids


# --------------------------------------------------------------------------
# Pixel spacing (sim-to-real: the simulator is calibrated at 0.3 mm pixels)
# --------------------------------------------------------------------------
def camus_spacing(patient_dir, view="4CH"):
    """(row_mm, col_mm) of a CAMUS half sequence, from the NIfTI header."""
    import nibabel as nib
    pid = os.path.basename(os.path.normpath(patient_dir))
    f = glob.glob(os.path.join(patient_dir, f"{pid}_{view}_half_sequence.nii*"))[0]
    z = nib.load(f).header.get_zooms()
    return float(z[1]), float(z[0])            # load_camus transposes (x, y) -> (row, col)


def dicom_spacing(path, mode="apical"):
    """(row_mm, col_mm) of the 2D cine that load_philips3d_dicom(mode) returns.
    Philips 3D export: rows = depth Z (private tag 3001,1003), columns = X or Y
    (Physical Delta X / Y). Units are cm."""
    import pydicom
    d = pydicom.dcmread(path, stop_before_pixels=True)
    dz = float(d[0x3001, 0x1003].value) * 10
    reg = d.SequenceOfUltrasoundRegions[0] if "SequenceOfUltrasoundRegions" in d else d
    dx, dy = float(reg.PhysicalDeltaX) * 10, float(reg.PhysicalDeltaY) * 10
    return (dz, dx) if mode == "apical" else (dz, dy) if mode == "apical2" else (dy, dx)


def resample(video, factors, shape=None):
    """Zoom the two spatial axes by `factors` (or to exactly `shape`)."""
    if shape is not None:
        factors = (shape[0] / video.shape[0], shape[1] / video.shape[1])
    out = ndimage.zoom(video, (factors[0], factors[1], 1), order=1)
    if shape is not None:
        out = out[: shape[0], : shape[1]]
        if out.shape[:2] != tuple(shape):
            out = np.pad(out, ((0, shape[0] - out.shape[0]), (0, shape[1] - out.shape[1]), (0, 0)), mode="edge")
    return out


def sector_fan(H, W, rng):
    """Random ultrasound fan (apex near the top centre) as a soft 0/1 mask (H, W)."""
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    ay, ax = rng.uniform(-0.15, 0.0) * H, W / 2 + rng.uniform(-0.05, 0.05) * W
    half = np.deg2rad(rng.uniform(30, 45))
    ang = np.arctan2(xx - ax, yy - ay)
    r = np.hypot(yy - ay, xx - ax)
    m = (np.abs(ang) < half) & (r < rng.uniform(0.95, 1.3) * H)
    return ndimage.gaussian_filter(m.astype(float), 1.0)


def augment_display(noisy, ref, rng):
    """Sim-to-real augmentation on the display image, applied to noisy and reference alike
    unless noted:
      - random gamma (display / compression curve; real blood pools are darker),
      - random gain,
      - black outside a random ultrasound fan (real images are mostly black outside the sector),
      - slight blur of the noisy video only (real displays are smoother than log-Rayleigh)."""
    g = float(np.exp(rng.uniform(np.log(0.8), np.log(2.5))))
    gain = rng.uniform(0.5, 1.0)
    noisy, ref = gain * np.clip(noisy, 0, 1) ** g, gain * np.clip(ref, 0, 1) ** g
    if rng.random() < 0.8:
        fan = sector_fan(noisy.shape[0], noisy.shape[1], rng)[..., None]
        noisy, ref = noisy * fan, ref * fan
    sig = rng.uniform(0, 0.8)
    if sig > 0.1:
        noisy = ndimage.gaussian_filter(noisy, (sig, sig, 0))
    return noisy, ref


def speckle_temporal_corr(video, sigma=1.0, lags=(1, 2, 3, 4, 6), domain="log"):
    """Correlation of the fine-scale (speckle-grain) component between frames t and
    t+lag inside the sector. The fine-scale component is z - GaussianBlur_sigma(z) in
    the spatial plane. (The residual after a global low-rank fit is not used here: the
    projection makes it negatively correlated by construction.)
    Use the smallest lag with correlation below ~0.2 as the inner neighbour offset."""
    z = to_domain(video, domain)
    R = z - ndimage.gaussian_filter(z, (sigma, sigma, 0))
    m = lr.sector_mask(video)
    if m.sum() < 100:
        m = np.ones(video.shape[:2], bool)
    out = {}
    for d in lags:
        if d >= video.shape[-1]:
            break
        a, b = R[m, :-d].ravel(), R[m, d:].ravel()
        a, b = a - a.mean(), b - b.mean()
        out[d] = float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1e-12))
    return out
