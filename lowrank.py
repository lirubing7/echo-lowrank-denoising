"""
Low-rank (truncated SVD) denoising of echocardiographic cine sequences.

Core idea
---------
A cine sequence V with shape (H, W, T) is reshaped into a Casorati matrix
X with shape (H*W, T): each column is one frame. Because consecutive frames
are highly correlated, most of the energy lives in a few singular vectors.
Keeping only the top-k singular values gives a rank-k reconstruction that
suppresses frame-to-frame-uncorrelated speckle.

Speckle is (approximately) multiplicative, so we optionally work in the log
domain: log(V) = log(signal) + log(noise) turns it into additive noise.
"""
import numpy as np
from scipy import ndimage


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_camus(patient_dir, view="4CH"):
    """Load one CAMUS patient (NIfTI release).

    Expects files like
        patient0001_4CH_half_sequence.nii.gz
        patient0001_4CH_ED_gt.nii.gz, patient0001_4CH_ES_gt.nii.gz
    Returns (video[H,W,T] float in [0,1], gt_ED[H,W], gt_ES[H,W]).
    gt labels: 1 = LV cavity, 2 = myocardium, 3 = left atrium.
    The returned half sequence runs from ED (first frame) to ES (last frame);
    sequences stored in the reverse order are flipped (see camus_is_reversed).
    """
    import glob
    import os
    import nibabel as nib

    pid = os.path.basename(os.path.normpath(patient_dir))

    def _read(suffix):
        f = glob.glob(os.path.join(patient_dir, f"{pid}_{view}_{suffix}.nii*"))
        if not f:
            return None
        return np.asarray(nib.load(f[0]).get_fdata())

    vid = _read("half_sequence")
    if vid is None:
        raise FileNotFoundError(f"no {view} half_sequence in {patient_dir}")
    ed, es = _read("ED_gt"), _read("ES_gt")
    # NIfTI stores (x, y[, t]); transpose to (row, col[, t]) for display.
    vid = np.transpose(vid, (1, 0, 2))
    ed = None if ed is None else np.transpose(ed, (1, 0)).astype(int)
    es = None if es is None else np.transpose(es, (1, 0)).astype(int)
    vid = vid.astype(np.float64)
    vid = (vid - vid.min()) / (vid.max() - vid.min() + 1e-12)
    # In a few CAMUS sequences (19/500 for 4CH) the half sequence runs ES -> ED.
    # Reorder so that frame 0 is always ED and the last frame ES (the low-rank
    # model is invariant to frame order; the evaluation assumes this order).
    if camus_is_reversed(patient_dir, view, vid.shape[-1]):
        vid = vid[..., ::-1].copy()
    return vid, ed, es


def camus_is_reversed(patient_dir, view, T):
    """True if the CAMUS half sequence starts at ES (ED = last frame).

    Uses the ED/ES frame indices (1-based) in Info_<view>.cfg; if the file is
    missing, falls back to the LV-cavity area in half_sequence_gt (larger at ED).
    """
    import glob
    import os
    import re

    cfg = os.path.join(patient_dir, f"Info_{view}.cfg")
    if os.path.exists(cfg):
        txt = open(cfg).read()
        ed = int(re.search(r"^ED:\s*(\d+)", txt, re.M).group(1))
        es = int(re.search(r"^ES:\s*(\d+)", txt, re.M).group(1))
        if (ed, es) == (1, T):
            return False
        if (ed, es) == (T, 1):
            return True
        raise ValueError(f"{patient_dir}: ED={ed}, ES={es} are not the end frames of T={T}")
    import nibabel as nib
    pid = os.path.basename(os.path.normpath(patient_dir))
    f = glob.glob(os.path.join(patient_dir, f"{pid}_{view}_half_sequence_gt.nii*"))
    if not f:
        return False
    g = np.asarray(nib.load(f[0]).dataobj)
    return (g[..., 0] == 1).sum() < (g[..., -1] == 1).sum()


def load_avi(path):
    """Load a grayscale video (e.g. EchoNet-Dynamic .avi) as (H,W,T) in [0,1]."""
    import cv2

    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.stack(frames, axis=-1).astype(np.float64) / 255.0


def _scan_meta(fh):
    """Walk the (0002,xxxx) file-meta group element by element (explicit VR little
    endian), which works even if its values were zeroed. Returns
    (offset just past the group, TransferSyntaxUID bytes)."""
    import struct

    vrs = {b"AE", b"AS", b"AT", b"CS", b"DA", b"DS", b"DT", b"FL", b"FD", b"IS", b"LO",
           b"LT", b"OB", b"OD", b"OF", b"OL", b"OW", b"PN", b"SH", b"SL", b"SQ", b"SS",
           b"ST", b"TM", b"UC", b"UI", b"UL", b"UN", b"UR", b"US", b"UT"}
    fh.seek(132)
    ts = b""
    while True:
        pos = fh.tell()
        hdr = fh.read(8)
        if len(hdr) == 8 and hdr[:2] == b"\x00\x00":
            # zeroed value whose length was also zeroed: resync on the next tag with a valid VR
            fh.seek(pos)
            buf = fh.read(4096)
            j = next((i for i in range(len(buf) - 6)
                      if buf[i:i + 2] != b"\x00\x00" and buf[i + 4:i + 6] in vrs), None)
            if j is None:
                return pos, ts
            fh.seek(pos + j)
            continue
        if len(hdr) < 8 or struct.unpack("<H", hdr[:2])[0] != 0x0002:
            return pos, ts
        vr = hdr[4:6]
        if vr in (b"OB", b"OW", b"OF", b"SQ", b"UT", b"UN"):
            n = struct.unpack("<I", fh.read(4))[0]
        else:
            n = struct.unpack("<H", hdr[6:8])[0]
        val = fh.read(n)
        if struct.unpack("<H", hdr[2:4])[0] == 0x0010:
            ts = val


def read_dicom(path, stop_before_pixels=False, defer_size=None):
    """pydicom.dcmread that also handles files whose file-meta group was zeroed
    by anonymisation (the case for most QLAB exports in our dataset): if the
    TransferSyntaxUID is blank/zero, read the main dataset starting after the meta
    group (pydicom then guesses the syntax). Returns (dataset, repaired: bool)."""
    import pydicom

    with open(path, "rb") as fh:
        is_part10 = fh.read(132)[128:132] == b"DICM"
        off, ts = _scan_meta(fh) if is_part10 else (0, b"x")
    if not is_part10 or ts.strip(b"\x00 "):
        d = pydicom.dcmread(path, stop_before_pixels=stop_before_pixels, force=True,
                            defer_size=defer_size)
        return d, False
    import struct
    from pydicom.filereader import read_dataset

    with open(path, "rb") as fh:
        fh.seek(off)
        d = read_dataset(fh, is_implicit_VR=False, is_little_endian=True,
                         stop_when=lambda tag, vr, length: tag == (0x7FE0, 0x0010))
        if not stop_before_pixels:
            hdr = fh.read(12)                     # (7FE0,0010) OB/OW 00 00 <len:4>
            if len(hdr) == 12 and hdr[:4] == b"\xe0\x7f\x10\x00":
                n = struct.unpack("<I", hdr[8:12])[0]
                d.PixelData = fh.read(n)
    return d, True


PHANTOM_KEYS = ("cube", "cylinder", "heartmodel")


def dicom_category(path, d):
    """philips3d / cine2d / still / phantom / other, from a header-only dataset."""
    import os

    if any(k in os.path.basename(path).lower() for k in PHANTOM_KEYS):
        return "phantom"
    if d is None or "Rows" not in d:
        return "other"
    if (0x3001, 0x1001) in d:
        return "philips3d"
    try:
        nf = int(float(getattr(d, "NumberOfFrames", 1) or 1))
    except (TypeError, ValueError):
        nf = 1
    return "cine2d" if nf > 1 else "still"


def _frame_time(d):
    try:
        return float(d.FrameTime)
    except (AttributeError, TypeError, ValueError):   # missing or zeroed by anonymisation
        pass
    try:
        return 1000.0 / float(d.CineRate)
    except (AttributeError, TypeError, ValueError, ZeroDivisionError):
        return float("nan")


def load_cine2d_dicom(path, scale=1.0):
    """Load a multi-frame 2D echo DICOM (any vendor) as (H,W,T) float32 in [0,1].
    Colour (RGB / YBR_*) frames are converted to luminance. Returns (video, frame_time_ms)."""
    d, _ = read_dicom(path)
    a = d.pixel_array          # (T,H,W) or (T,H,W,3); pydicom>=3 returns YBR_* as RGB
    pi = str(getattr(d, "PhotometricInterpretation", "MONOCHROME2"))
    if int(getattr(d, "SamplesPerPixel", 1)) == 3:
        a = a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114   # luminance
    if a.ndim == 2:
        a = a[None]
    a = a.astype(np.float32)
    if pi == "MONOCHROME1":
        a = a.max() - a
    a = (a - a.min()) / (a.max() - a.min() + 1e-12)
    v = np.moveaxis(a, 0, -1)
    if scale != 1:
        v = ndimage.zoom(v, (scale, scale, 1), order=1)
    return v, _frame_time(d)


def load_dicom_auto(path, mode="apical", scale=1.0):
    """Detect the format and load. Returns (video, frame_time_ms, category);
    raises ValueError for files that cannot be used (stills, phantoms, other)."""
    d, _ = read_dicom(path, stop_before_pixels=True)
    cat = dicom_category(path, d)
    if cat == "philips3d":
        v, ft = load_philips3d_dicom(path, mode, scale)
        return v, ft, cat
    if cat == "cine2d":
        if mode == "volume":
            raise ValueError("cine2d file has no volume")
        v, ft = load_cine2d_dicom(path, scale)
        return v, ft, cat
    raise ValueError(f"category={cat}")


def load_philips3d_dicom(path, mode="apical", scale=1.0):
    """Load a Philips QLAB 3D(+t) echo DICOM export.

    PixelData is stored as T x Z x Y x X (uint8); NumberOfFrames = T and the
    private tag (3001,1001) gives the number of slices Z.
    mode="apical"  -> 2D cine through the middle of the volume (long-axis view), (H,W,T)
    mode="apical2" -> the orthogonal long-axis slice, (H,W,T)
    mode="short"   -> mid short-axis slice, (H,W,T)
    mode="volume"  -> full 3D+t volume, (Z,Y,X,T)
    Also returns frame_time in ms.
    """
    d, _ = read_dicom(path)
    T, Y, X = int(d.NumberOfFrames), int(d.Rows), int(d.Columns)
    Z = int(d[0x3001, 0x1001].value)
    ft = _frame_time(d)
    a = np.frombuffer(d.PixelData, np.uint8)[: T * Z * Y * X].reshape(T, Z, Y, X)
    if mode == "apical":
        v = a[:, :, Y // 2, :]            # (T, Z, X): depth runs down
    elif mode == "apical2":
        v = a[:, :, :, X // 2]            # (T, Z, Y)
    elif mode == "short":
        v = a[:, Z // 2, :, :]            # (T, Y, X)
    elif mode == "volume":
        v = a
    else:
        raise ValueError(mode)
    v = np.moveaxis(v, 0, -1).astype(np.float32) / 255.0   # slice first, then float
    del a, d
    if scale != 1:
        v = ndimage.zoom(v, [scale] * (v.ndim - 1) + [1], order=1)
    return v, ft


# --------------------------------------------------------------------------
# Low-rank reconstruction
# --------------------------------------------------------------------------
EPS = 1e-3


def casorati(video):
    """(..., T) -> (n_pixels_or_voxels, T); works for 2D+t and 3D+t."""
    return video.reshape(-1, video.shape[-1])


def svd_video(video, log_domain=True):
    """SVD of the Casorati matrix. Returns (U, s, Vt, meta)."""
    X = casorati(video)
    if log_domain:
        X = np.log(X + EPS)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return U, s, Vt, dict(shape=video.shape, log_domain=log_domain)


def reconstruct(U, s, Vt, meta, k):
    """Rank-k reconstruction back to (H,W,T) in the original intensity domain."""
    Xk = (U[:, :k] * s[:k]) @ Vt[:k]
    if meta["log_domain"]:
        Xk = np.exp(Xk) - EPS
    return np.clip(Xk, 0, 1).reshape(meta["shape"])


# --------------------------------------------------------------------------
# Automatic rank selection
# --------------------------------------------------------------------------
def rank_energy(s, frac=0.95):
    """Smallest k whose cumulative energy sum(s_i^2) reaches frac."""
    e = np.cumsum(s ** 2) / np.sum(s ** 2)
    return int(np.searchsorted(e, frac) + 1)


def rank_gavish_donoho(s, m, n):
    """Optimal hard threshold for unknown noise level (Gavish & Donoho, 2014)."""
    beta = min(m, n) / max(m, n)
    omega = 0.56 * beta ** 3 - 0.95 * beta ** 2 + 1.82 * beta + 1.43
    tau = omega * np.median(s)
    return max(1, int(np.sum(s > tau)))


def rank_elbow(s):
    """Elbow of the log singular-value curve (max distance to the chord)."""
    y = np.log(s + 1e-12)
    x = np.arange(len(y))
    p1, p2 = np.array([0, y[0]]), np.array([x[-1], y[-1]])
    v, q = p2 - p1, np.stack([x, y], 1) - p1
    d = np.abs(v[0] * q[:, 1] - v[1] * q[:, 0]) / np.linalg.norm(v)
    return int(np.argmax(d) + 1)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def psnr(ref, x):
    mse = np.mean((ref - x) ** 2)
    return 10 * np.log10(1.0 / (mse + 1e-12))


def ssim_video(ref, x):
    from skimage.metrics import structural_similarity

    return float(np.mean([structural_similarity(ref[..., t], x[..., t], data_range=1.0)
                          for t in range(ref.shape[-1])]))


def cnr(img, mask_a, mask_b):
    """Contrast-to-noise ratio between two regions (e.g. myocardium vs LV cavity)."""
    a, b = img[mask_a], img[mask_b]
    return float(abs(a.mean() - b.mean()) / np.sqrt(a.var() + b.var() + 1e-12))


def enl(img, mask):
    """Equivalent number of looks in a homogeneous region: mean^2 / var (higher = smoother)."""
    v = img[mask]
    return float(v.mean() ** 2 / (v.var() + 1e-12))


def speckle_index(img, mask):
    """std/mean in a region (lower = less speckle)."""
    v = img[mask]
    return float(v.std() / (v.mean() + 1e-12))


def local_speckle_index(img, support=None, size=7):
    """Mean over the image of local std/local mean in size x size windows
    (Dutt-style speckle index; lower = less speckle). Needs no ROI labels."""
    m = ndimage.uniform_filter(img, size)
    m2 = ndimage.uniform_filter(img ** 2, size)
    sd = np.sqrt(np.maximum(m2 - m ** 2, 0))
    si = sd / (m + 1e-3)
    if support is None:
        support = m > 0.05
    return float(si[support].mean())


def sector_mask(video, thr=0.02):
    """Pixels inside the ultrasound sector (non-zero in the temporal mean)."""
    return ndimage.binary_erosion(video.mean(-1) > thr, iterations=3)


def boundary(mask):
    return mask & ~ndimage.binary_erosion(mask)


def edge_strength(img, mask, sigma=1.0):
    """Mean gradient magnitude on the boundary of `mask` (e.g. endocardium)."""
    g = ndimage.gaussian_gradient_magnitude(img, sigma)
    b = ndimage.binary_dilation(boundary(mask), iterations=1)
    return float(g[b].mean())


def edge_preservation_index(ref, x, mask=None):
    """Sattar et al. beta: correlation of Laplacian-filtered images (1 = perfect)."""
    lr, lx = ndimage.laplace(ref), ndimage.laplace(x)
    if mask is not None:
        lr, lx = lr[mask], lx[mask]
    lr, lx = lr - lr.mean(), lx - lx.mean()
    return float(np.sum(lr * lx) / np.sqrt(np.sum(lr ** 2) * np.sum(lx ** 2) + 1e-12))


def temporal_profile(video, mask=None):
    """Mean intensity per frame inside mask (e.g. LV cavity) -> motion signal."""
    if mask is None:
        return video.reshape(-1, video.shape[-1]).mean(0)
    return video[mask].mean(0)


def motion_preservation(ref, x, mask=None):
    """Pearson correlation of temporal profiles (1 = motion signal preserved)."""
    a, b = temporal_profile(ref, mask), temporal_profile(x, mask)
    a, b = a - a.mean(), b - b.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a ** 2) * np.sum(b ** 2) + 1e-12))


def temporal_diff_corr(ref, x):
    """Correlation between frame-difference videos of ref and x.
    Measures whether the frame-to-frame changes (i.e. motion) are kept."""
    a, b = np.diff(ref, axis=-1).ravel(), np.diff(x, axis=-1).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a ** 2) * np.sum(b ** 2) + 1e-12))


def mmode(video, col=None):
    """Anatomical M-mode: one image column over time -> (H, T) image."""
    if col is None:
        col = video.shape[1] // 2
    return video[:, col, :]


def flow_magnitude(video):
    """Mean Farneback optical-flow magnitude between consecutive frames."""
    import cv2

    v8 = (np.clip(video, 0, 1) * 255).astype(np.uint8)
    mags = []
    for t in range(v8.shape[-1] - 1):
        f = cv2.calcOpticalFlowFarneback(v8[..., t], v8[..., t + 1], None,
                                         0.5, 3, 15, 3, 5, 1.2, 0)
        mags.append(np.linalg.norm(f, axis=-1).mean())
    return np.array(mags)


def flow_preservation(ref, x):
    """Correlation of per-frame optical-flow magnitude curves."""
    a, b = flow_magnitude(ref), flow_magnitude(x)
    a, b = a - a.mean(), b - b.mean()
    return float(np.sum(a * b) / np.sqrt(np.sum(a ** 2) * np.sum(b ** 2) + 1e-12))


def relative_residual(ref, x):
    return float(np.linalg.norm(ref - x) / np.linalg.norm(ref))


# --------------------------------------------------------------------------
# Synthetic phantom with known ground truth
# --------------------------------------------------------------------------
def synthetic_phantom(H=128, W=128, T=40, seed=0):
    """Beating LV-like phantom: bright myocardial ring around a dark cavity
    in mid-grey tissue, with periodic contraction. Returns clean video (H,W,T)."""
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx = H * 0.5, W * 0.5
    vid = np.zeros((H, W, T))
    for t in range(T):
        phase = 0.5 * (1 - np.cos(2 * np.pi * t / T))      # 0 -> 1 -> 0
        r_in = H * (0.22 - 0.07 * phase)                    # cavity shrinks
        r_out = r_in + H * (0.08 + 0.03 * phase)            # wall thickens
        ry = 1.6                                            # elongated LV
        r = np.sqrt(((yy - cy) / ry) ** 2 + (xx - cx) ** 2)
        img = np.full((H, W), 0.35)
        img[r < r_out] = 0.75
        img[r < r_in] = 0.05
        vid[..., t] = ndimage.gaussian_filter(img, 1.0)
    return vid


def add_speckle(clean, looks=1.0, corr_sigma=1.0, seed=0):
    """Multiplicative, spatially correlated speckle (gamma-distributed intensity,
    unit mean). looks=1 is fully developed speckle."""
    rng = np.random.default_rng(seed)
    n = rng.gamma(looks, 1.0 / looks, size=clean.shape)
    if corr_sigma > 0:
        n = ndimage.gaussian_filter(n, sigma=(corr_sigma, corr_sigma, 0))
        n = n / n.mean()
    return np.clip(clean * n, 0, 1)


def lv_masks_from_phantom(H=128, W=128, T=40):
    """Cavity and myocardium masks of the phantom at each frame (H,W,T) bool."""
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx = H * 0.5, W * 0.5
    cav = np.zeros((H, W, T), bool)
    myo = np.zeros((H, W, T), bool)
    for t in range(T):
        phase = 0.5 * (1 - np.cos(2 * np.pi * t / T))
        r_in = H * (0.22 - 0.07 * phase)
        r_out = r_in + H * (0.08 + 0.03 * phase)
        r = np.sqrt(((yy - cy) / 1.6) ** 2 + (xx - cx) ** 2)
        cav[..., t] = r < r_in - 2
        myo[..., t] = (r > r_in + 2) & (r < r_out - 2)
    return cav, myo
