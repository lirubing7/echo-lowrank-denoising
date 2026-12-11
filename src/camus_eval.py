"""Shared CAMUS loading / SVD / evaluation for the phase-2 experiments.

Resolution-independent metric definitions (physical units):
  EDGE_SIGMA_MM = 0.6   Gaussian-gradient sigma for the endocardial edge strength
                        (= 1 px at the old 0.616 mm grid, ~1.95 px at native 0.308 mm)
  LSI_WIN_MM    = 4.0   window of the local speckle index (13 px native, 7 px at 0.616 mm)
  EPI_BAND_MM   = 3.0   dilation of the myocardial wall band for EPI (5 px at 0.616 mm)
Sector mask: pixels that are non-zero in ANY frame of the raw CAMUS sequence (the CAMUS background
outside the fan is exactly 0; the region is one connected component without holes).
"""
import glob
import os
import re

import numpy as np
from scipy import ndimage

import lowrank as lr

DB = os.path.join(os.environ.get("CAMUS_ROOT", "../data/CAMUS_public/CAMUS_public"), "database_nifti")
SPLIT = os.path.join(os.environ.get("CAMUS_ROOT", "../data/CAMUS_public/CAMUS_public"), "database_split")
NATIVE_MM = 0.308
EDGE_SIGMA_MM = 0.6
LSI_WIN_MM = 4.0
EPI_BAND_MM = 3.0
EPS = lr.EPS


def patients(n=None):
    p = sorted(glob.glob(os.path.join(DB, "patient*")))
    return p if n is None else p[:n]


def info(pdir, view):
    txt = open(os.path.join(pdir, f"Info_{view}.cfg")).read()
    g = lambda k: re.search(rf"^{k}:\s*(.+)$", txt, re.M).group(1).strip()
    return dict(quality=g("ImageQuality"), ef=float(g("EF")), frame_rate=float(g("FrameRate")),
                sex=g("Sex"), age=float(g("Age")))


_split = None


def split_of(pid):
    global _split
    if _split is None:
        _split = {}
        for name, f in (("train", "subgroup_training.txt"), ("val", "subgroup_validation.txt"),
                        ("test", "subgroup_testing.txt")):
            for line in open(os.path.join(SPLIT, f)):
                if line.strip():
                    _split[line.strip()] = name
    return _split.get(pid, "")


def load(pdir, view="4CH", scale=1.0, with_seq_gt=False):
    """Post-fix loader (lr.load_camus: frame 0 = ED). Returns dict(vid, ed, es, sector, px_mm[, seq_gt])."""
    vid, ed, es = lr.load_camus(pdir, view)
    sector = (vid > 0).any(-1)
    seq = None
    if with_seq_gt:
        import nibabel as nib
        pid = os.path.basename(pdir)
        g = np.asarray(nib.load(os.path.join(pdir, f"{pid}_{view}_half_sequence_gt.nii.gz")).dataobj)
        seq = np.transpose(g, (1, 0, 2)).astype(int)
        if lr.camus_is_reversed(pdir, view, seq.shape[-1]):
            seq = seq[..., ::-1].copy()
    if scale != 1:
        vid = ndimage.zoom(vid, (scale, scale, 1), order=1)
        ed = ndimage.zoom(ed, scale, order=0)
        es = ndimage.zoom(es, scale, order=0)
        sector = ndimage.zoom(sector.astype(np.uint8), scale, order=0).astype(bool)
        if seq is not None:
            seq = ndimage.zoom(seq, (scale, scale, 1), order=0)
        vid = vid * sector[..., None]
    return dict(vid=vid, ed=ed, es=es, sector=sector, px_mm=NATIVE_MM / scale, seq_gt=seq)


# ------------------------------------------------------------------ SVD (full image or sector only)
def svd(vid, log_domain, sector=None):
    X = vid[sector] if sector is not None else vid.reshape(-1, vid.shape[-1])
    if log_domain:
        X = np.log(X + EPS)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return U, s, Vt, dict(shape=vid.shape, log_domain=log_domain, sector=sector)


def recon(U, s, Vt, meta, k):
    Xk = (U[:, :k] * s[:k]) @ Vt[:k]
    if meta["log_domain"]:
        Xk = np.exp(Xk) - EPS
    Xk = np.clip(Xk, 0, 1)
    if meta["sector"] is None:
        return Xk.reshape(meta["shape"])
    out = np.zeros(meta["shape"])
    out[meta["sector"]] = Xk
    return out


def auto_ranks(s, m, n):
    return dict(energy95=lr.rank_energy(s, .95), energy99=lr.rank_energy(s, .99),
                gavish_donoho=lr.rank_gavish_donoho(s, m, n), elbow=lr.rank_elbow(s))


# ------------------------------------------------------------------ metrics (physical units)
def _odd(n):
    n = int(round(n))
    return n + 1 - n % 2


def local_si(img, sector, px_mm):
    w = _odd(LSI_WIN_MM / px_mm)
    m = ndimage.uniform_filter(img, w)
    m2 = ndimage.uniform_filter(img ** 2, w)
    sd = np.sqrt(np.maximum(m2 - m ** 2, 0))
    supp = ndimage.binary_erosion(sector, iterations=w) & (m > 0.05)
    return float((sd / (m + 1e-3))[supp].mean())


def flow_curve(vid):
    return lr.flow_magnitude(vid)


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1e-12))


class Evaluator:
    """Metrics of a reconstruction x against the original sequence (preservation) and on the
    ED/ES annotations (no-reference). The original's flow curve is cached."""

    def __init__(self, d, flow=True):
        self.d = d
        self.orig = d["vid"]
        px = d["px_mm"]
        self.sig = EDGE_SIGMA_MM / px
        ed, es = d["ed"], d["es"]
        wall = (ed == 2) | (es == 2)
        self.band = ndimage.binary_dilation(wall, iterations=max(1, int(round(EPI_BAND_MM / px))))
        self.lvband = (ed == 1) ^ (es == 1)
        self.flow = flow
        self.f0 = flow_curve(self.orig) if flow else None
        self.T = self.orig.shape[-1]

    def __call__(self, x):
        d = self.d
        m = {}
        for gt, t in ((d["ed"], 0), (d["es"], -1)):
            cav, myo = gt == 1, gt == 2
            m.setdefault("cnr", []).append(lr.cnr(x[..., t], myo, cav))
            m.setdefault("si_myo", []).append(lr.speckle_index(x[..., t], myo))
            m.setdefault("edge_endo", []).append(lr.edge_strength(x[..., t], cav, sigma=self.sig))
            m.setdefault("local_si", []).append(local_si(x[..., t], d["sector"], d["px_mm"]))
        m = {k: float(np.mean(v)) for k, v in m.items()}
        m["epi_wall"] = float(np.mean([lr.edge_preservation_index(self.orig[..., t], x[..., t], self.band)
                                       for t in range(self.T)]))
        m["lv_profile_corr"] = lr.motion_preservation(self.orig, x, self.lvband)
        m["motion_fid"] = lr.temporal_diff_corr(self.orig * d["sector"][..., None], x * d["sector"][..., None])
        m["flow_corr"] = corr(self.f0, flow_curve(x)) if self.flow else np.nan
        m["residual"] = lr.relative_residual(self.orig, x)
        return m
