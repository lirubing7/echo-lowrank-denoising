"""Load a trained LR-TBSN and denoise a whole cine (H, W, T) in [0, 1]."""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402
from model import LRTBSN  # noqa: E402


def load_model(path, dev=None):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=dev)
    cfg = ck["cfg"]
    net = LRTBSN(len(cfg["offsets"].split(",")) + 1, base=cfg["base"],
                 residual=not cfg["direct"]).to(dev)
    net.load_state_dict(ck["state"])
    net.eval()
    return net, cfg, dev


@torch.no_grad()
def denoise(net, cfg, dev, video, bias_correct=True, return_prior=False,
            spacing_mm=None, target_mm=None):
    """spacing_mm=(row_mm, col_mm) and target_mm: resample to the pixel size the model was
    trained at (0.3 mm for speckle_sim), denoise, and resample back to the input grid."""
    if spacing_mm is not None and target_mm:
        f = (spacing_mm[0] / target_mm, spacing_mm[1] / target_mm)
        if max(abs(f[0] - 1), abs(f[1] - 1)) > 0.05:
            big = D.resample(video, f)
            y = denoise(net, cfg, dev, big, bias_correct, False)
            return D.resample(y, None, shape=video.shape[:2])
    offs = [int(o) for o in cfg["offsets"].split(",")]
    s = D.build_samples(video, cfg["k"], offs, cfg["domain"], use_prior=not cfg["no_prior"])
    out = []
    for t in range(len(s["inp"])):
        x = torch.from_numpy(s["inp"][t:t + 1]).to(dev)
        out.append(net(x)[0, 0].cpu().numpy())
    z = np.stack(out, -1) * s["sd"] + s["mu"]
    y = np.clip(D.from_domain(z, cfg["domain"]), 0, 1)
    if bias_correct:
        # A noisy target gives the noise mean (L2) or median (L1) in the working domain,
        # which can be offset from the clean signal. Match the input's mean to remove it.
        y = np.clip(y * video.mean() / (y.mean() + 1e-12), 0, 1)
    # keep the original outside the ultrasound sector (the network never needs to touch it)
    sec = video.mean(-1) > 0.02
    if sec.mean() < 0.95:
        y = np.where(sec[..., None], y, video)
    if return_prior:
        p = np.clip(D.from_domain(np.moveaxis(s["prior"][:, 0], 0, -1) * s["sd"] + s["mu"],
                                  cfg["domain"]), 0, 1)
        return y, p
    return y
