"""Side-by-side denoising videos for the README (GIF + MP4).

    python analysis/make_demo.py --model runs/sim2real/sup/model.pt --sim
    python analysis/make_demo.py --model runs/sim2real/sup/model.pt --camus <CAMUS>/database_nifti --patients patient0006
    python analysis/make_demo.py --model runs/sim2real/sup/model.pt --dicom my_loop.dcm --name my_loop

Panels: original | low-rank (k=3) | network | hybrid (edge + motion fusion).
CAMUS half sequences (ED -> ES) are played forwards and backwards so that the loop is smooth.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "dl"))
import cv2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
import data as D  # noqa: E402
import lowrank as lr  # noqa: E402
from infer import denoise, load_model  # noqa: E402
from postprocess import edge_fusion, motion_adaptive  # noqa: E402


def methods(net, vid, spacing=None):
    y = denoise(*net, vid, spacing_mm=spacing, target_mm=0.3 if spacing else None)
    U, s, Vt, meta = lr.svd_video(vid, log_domain=False)
    L3 = lr.reconstruct(U, s, Vt, meta, 3)
    hyb = motion_adaptive(edge_fusion(y, L3)[0], vid, L3)[0]
    return {"Original": vid, "Low-rank (k=3)": L3, "Network": y, "Hybrid": hyb}


def frames(meth, spacing, height, pingpong):
    """List of H x W uint8 frames, panels with square pixels cropped to the ultrasound sector."""
    vid = next(iter(meth.values()))
    r, c = np.nonzero(vid.mean(-1) > 0.02)
    r0, r1, c0, c1 = r.min(), r.max() + 1, c.min(), c.max() + 1
    sr, sc = spacing or (1.0, 1.0)
    w = int(round(height * (c1 - c0) * sc / ((r1 - r0) * sr)))
    T = vid.shape[-1]
    order = list(range(T)) + (list(range(T - 2, 0, -1)) if pingpong else [])
    pad, hdr = 6, 30
    W, H = len(meth) * (w + pad) + pad, height + hdr + pad
    out = []
    for t in order:
        can = np.zeros((H + H % 2, W + W % 2), np.uint8)
        for j, (name, v) in enumerate(meth.items()):
            x = pad + j * (w + pad)
            a = (np.clip(v[r0:r1, c0:c1, t], 0, 1) * 255).astype(np.uint8)
            can[hdr:hdr + height, x:x + w] = cv2.resize(
                a, (w, height), interpolation=cv2.INTER_AREA if a.shape[0] > height else cv2.INTER_CUBIC)
            cv2.putText(can, name, (x + 4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 1, cv2.LINE_AA)
        out.append(can)
    return out


def write(fr, stem, fps, repeat=4, gif_width=1000):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    h, w = fr[0].shape
    raw = lambda n: b"".join(f.tobytes() for f in fr) * n
    src = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    subprocess.run(src + ["-c:v", "libx264", "-crf", "20", "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags",
                          "+faststart", "-map_metadata", "-1", stem + ".mp4"], input=raw(repeat), check=True)
    vf = (f"scale={min(gif_width, w)}:-2:flags=lanczos,split[a][b];"
          "[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
    subprocess.run(src + ["-vf", vf, "-loop", "0", stem + ".gif"], input=raw(1), check=True)
    for e in (".mp4", ".gif"):
        print(stem + e, f"{os.path.getsize(stem + e) / 1e6:.2f} MB", f"{len(fr)} frames", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", default="media")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--camus", default="")
    ap.add_argument("--patients", nargs="*", default=["patient0006"])
    ap.add_argument("--dicom", default="")
    ap.add_argument("--name", default="dicom")
    ap.add_argument("--height", type=int, default=300)
    ap.add_argument("--fps", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    net = load_model(a.model)
    if a.sim:                              # same held-out simulated loop as dl/evaluate.py
        import speckle_sim as ss
        raw, _ = ss.phantom(np.random.default_rng(0), return_obj=True)
        noisy, clean = ss.simulate(raw, seed=0, return_reference=True)
        m = methods(net, noisy)
        m["Original"] = noisy
        m = {("Simulated speckle" if k == "Original" else k): v for k, v in m.items() if k != "Hybrid"}
        m["Ground truth"] = clean
        write(frames(m, None, a.height, False), os.path.join(a.out, "demo_simulation"), a.fps)
    if a.camus:
        for pid in a.patients:
            p = os.path.join(a.camus, pid)
            vid = D.load_camus_video(p, scale=1.0)[0]
            sp = D.camus_spacing(p)
            write(frames(methods(net, vid, sp), sp, a.height, True), os.path.join(a.out, f"demo_camus_{pid}"), a.fps)
    if a.dicom:
        vid = lr.load_philips3d_dicom(a.dicom, "apical")[0].astype(float)
        sp = D.dicom_spacing(a.dicom)
        write(frames(methods(net, vid, sp), sp, a.height, False), os.path.join(a.out, a.name), a.fps)


if __name__ == "__main__":
    main()
