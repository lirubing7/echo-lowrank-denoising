"""
Hybrid low-rank + network output: edge-adaptive fusion.

The network removes speckle best in flat regions (cavity, myocardium interior) but
over-smooths walls and valves. The rank-k low-rank reconstruction keeps those
structures. The network's own gradient map decides, per pixel, which one to trust:
    w   = max(ramp(|grad(net)|), ramp(net brightness)); 30th..90th percentile in the sector
    out = (1 - w) * net + w * LR_k
Flat regions -> network, edges -> low-rank.
"""
import numpy as np
from scipy import ndimage


def _grad2d(v, sigma):
    """Gradient magnitude in the image plane only (no time derivative)."""
    gy = ndimage.gaussian_filter(v, (sigma, sigma, 0), order=(1, 0, 0))
    gx = ndimage.gaussian_filter(v, (sigma, sigma, 0), order=(0, 1, 0))
    return np.hypot(gy, gx)


def _ramp(x, sector, lo, hi):
    q = np.percentile(x[np.broadcast_to(sector[..., None], x.shape)], [100 * lo, 100 * hi])
    return np.clip((x - q[0]) / (q[1] - q[0] + 1e-12), 0, 1)


def edge_fusion(net_out, detail, sector=None, lo=0.3, hi=0.9, sigma=1.0, smooth=2.0, bright=True):
    """w = max(ramp(|grad net|), ramp(brightness of net)) -> edges and bright tissue
    (myocardium, valves) take the low-rank result, the dark blood pool keeps the network.
    (An earlier version computed the gradient with a zero-sigma time axis, which scipy
    treats as 'no derivative', so its weight was dominated by brightness; bright=True
    reproduces that behaviour explicitly.)"""
    if sector is None:
        sector = net_out.mean(-1) > 0.02
    w = _ramp(_grad2d(net_out, sigma), sector, lo, hi)
    if bright:
        w = np.maximum(w, _ramp(ndimage.gaussian_filter(net_out, (sigma, sigma, 0)), sector, lo, hi))
    w = ndimage.gaussian_filter(w, (smooth, smooth, 0))
    return np.clip((1 - w) * net_out + w * detail, 0, 1), w


def motion_adaptive(fused, original, lowrank, sector=None, lo=0.5, hi=0.95, smooth=3.0, sigma_cur=1.0):
    """Where the low-rank model cannot follow the motion (fast valves, apex), the
    residual |original - LR_k| stays large over a neighbourhood. There we lean on the
    CURRENT frame (lightly smoothed) instead of temporally pooled estimates:
        m   = ramp(local mean of |original - LR_k|; lo..hi percentile)
        out = (1 - m) * fused + m * Gaussian_sigma_cur(original_t)
    """
    r = ndimage.gaussian_filter(np.abs(original - lowrank), (smooth, smooth, 0))
    if sector is None:
        sector = original.mean(-1) > 0.02
    q = np.percentile(r[np.broadcast_to(sector[..., None], r.shape)], [100 * lo, 100 * hi])
    m = np.clip((r - q[0]) / (q[1] - q[0] + 1e-12), 0, 1)
    cur = ndimage.gaussian_filter(original, (sigma_cur, sigma_cur, 0))
    return np.clip((1 - m) * fused + m * cur, 0, 1), m
