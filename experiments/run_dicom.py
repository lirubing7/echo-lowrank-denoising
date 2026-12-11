"""
Experiment 3: our own echo DICOMs (Philips QLAB 3D+t exports and 2D cine loops).

    python experiments/run_dicom.py --data /folder/with/dcm --mode apical --out results/dicom
    python experiments/run_dicom.py --data /folder/with/dcm --mode volume --scale 0.5 --max-files 5 --out results/dicom4d

The folder is searched recursively and the format of every file is detected from its
header (see lowrank.dicom_category):
    philips3d -> 3D+t volume; mode apical/apical2/short takes a 2D+t slice, volume keeps it all
    cine2d    -> multi-frame 2D loop (any vendor), loaded as is (not for mode=volume)
    still / phantom / other -> skipped with the reason printed
Use --category to restrict to one format, --include-phantoms to keep the phantoms.

No manual labels exist, so only label-free metrics are used:
local speckle index (inside the sector), edge preservation index,
temporal-profile and optical-flow correlation, relative residual.
mode=volume does the SVD on the whole 3D+t volume (voxels x frames).
Files are processed one at a time to keep memory low.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse
import csv
import gc
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import lowrank as lr


def metrics2d(orig, x, sector):
    T = orig.shape[-1]
    return dict(
        si_local=float(np.mean([lr.local_speckle_index(x[..., t], sector) for t in range(T)])),
        epi=float(np.mean([lr.edge_preservation_index(orig[..., t], x[..., t], sector) for t in range(T)])),
        profile_corr=lr.motion_preservation(orig, x, sector),
        flow_corr=lr.flow_preservation(orig, x),
        residual=lr.relative_residual(orig, x),
    )


def find_files(root):
    out = []
    for dp, _, fns in os.walk(root):
        out += [os.path.join(dp, f) for f in sorted(fns)]
    return sorted(out)


def example_figures(o2, U, s, Vt, meta, slc, out):
    T = o2.shape[-1]
    show = [k for k in (1, 3, 5, 10) if k < T]
    recs = [(o2, "original")] + [(slc(lr.reconstruct(U, s, Vt, meta, k)), f"k={k}") for k in show]
    t_es = int(np.argmin([np.corrcoef(o2[..., 0].ravel(), o2[..., t].ravel())[0, 1] for t in range(T)]))
    fig, axs = plt.subplots(2, len(recs), figsize=(2.6 * len(recs), 5.5))
    for j, (v, ttl) in enumerate(recs):
        axs[0, j].imshow(v[..., t_es], cmap="gray", vmin=0, vmax=1); axs[0, j].set_title(ttl)
        axs[0, j].axis("off")
        axs[1, j].imshow(lr.mmode(v), cmap="gray", vmin=0, vmax=1, aspect="auto")
        axs[1, j].set_xlabel("frame"); axs[1, j].set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_example.png"), dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.semilogy(np.arange(1, len(s) + 1), s / s[0], "o-", ms=3)
    ax.set_xlabel("index i"); ax.set_ylabel(r"$\sigma_i/\sigma_1$")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_spectrum.png"), dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mode", default="apical", choices=["apical", "apical2", "short", "volume"])
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--category", default="all", choices=["all", "philips3d", "cine2d"])
    ap.add_argument("--include-phantoms", action="store_true")
    ap.add_argument("--max-files", type=int, default=0, help="stop after this many processed files (0 = all)")
    ap.add_argument("--max-pixels", type=int, default=400_000,
                    help="cine2d frames larger than this are downsampled to fit (speed)")
    ap.add_argument("--out", default="results/dicom")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = find_files(a.data)
    ranks = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]
    rows, auto_rows, skipped, failed = [], [], [], []
    n_done = 0
    for i, f in enumerate(files):
        name = os.path.relpath(f, a.data)
        try:
            hdr, _ = lr.read_dicom(f, stop_before_pixels=True)
            cat = lr.dicom_category(f, hdr)
        except Exception as e:  # noqa: BLE001
            cat, hdr = "other", None
        if cat == "phantom" and a.include_phantoms and hdr is not None and (0x3001, 0x1001) in hdr:
            cat = "philips3d"
        if cat not in ("philips3d", "cine2d"):
            print(f"[{i + 1}/{len(files)}] skip {name}: category={cat}"); skipped.append((name, cat)); continue
        if a.category != "all" and cat != a.category:
            print(f"[{i + 1}/{len(files)}] skip {name}: {cat} filtered out"); skipped.append((name, f"{cat} (filtered)")); continue
        if cat == "cine2d" and a.mode == "volume":
            print(f"[{i + 1}/{len(files)}] skip {name}: cine2d has no volume"); skipped.append((name, "cine2d in volume mode")); continue
        try:
            if cat == "philips3d":
                vid, ft = lr.load_philips3d_dicom(f, a.mode, a.scale)
            else:
                sc = a.scale
                H, W = int(hdr.Rows), int(hdr.Columns)
                if H * W * sc * sc > a.max_pixels:
                    sc = float(np.sqrt(a.max_pixels / (H * W)))
                vid, ft = lr.load_cine2d_dicom(f, sc)
            T = vid.shape[-1]
            if T < 3:
                raise ValueError(f"only {T} frames")
            # metrics are computed on the mid long-axis slice, also for mode=volume
            slc = (lambda v: v[:, v.shape[1] // 2]) if a.mode == "volume" else (lambda v: v)
            o2 = slc(vid)
            sector = lr.sector_mask(o2)
            info = dict(file=name, category=cat, T=T, H=o2.shape[0], W=o2.shape[1], frame_time=ft)
            rows.append(dict(info, domain="original", k=T, **metrics2d(o2, o2, sector)))
            for log_domain in (False, True):
                dom = "log" if log_domain else "linear"
                U, s, Vt, meta = lr.svd_video(vid, log_domain)
                auto_rows.append(dict(file=name, category=cat, domain=dom, T=T,
                                      energy95=lr.rank_energy(s, .95), energy99=lr.rank_energy(s, .99),
                                      gavish_donoho=lr.rank_gavish_donoho(s, U.shape[0], T),
                                      elbow=lr.rank_elbow(s)))
                for k in [k for k in ranks if k < T]:
                    x = slc(lr.reconstruct(U, s, Vt, meta, k))
                    rows.append(dict(info, domain=dom, k=k, **metrics2d(o2, x, sector)))
                if n_done == 0 and log_domain:
                    example_figures(o2, U, s, Vt, meta, slc, a.out)
                del U, s, Vt
            n_done += 1
            print(f"[{i + 1}/{len(files)}] {name}  {cat}  shape={vid.shape}  frame_time={ft} ms", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{i + 1}/{len(files)}] FAILED {name}: {type(e).__name__}: {e}", flush=True)
            failed.append((name, f"{type(e).__name__}: {e}"))
        finally:
            vid = o2 = None
            gc.collect()
        if a.max_files and n_done >= a.max_files:
            break

    def dump(fn, rr):
        if rr:
            with open(os.path.join(a.out, fn), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rr[0])); w.writeheader(); w.writerows(rr)
    dump("metrics_per_file.csv", rows)
    dump("auto_ranks.csv", auto_rows)
    dump("skipped.csv", [dict(file=n, reason=r) for n, r in skipped + failed])
    if not rows:
        print("no usable files"); return

    keys = [("si_local", "Local speckle index"), ("epi", "Edge preservation"),
            ("profile_corr", "Temporal profile corr."), ("flow_corr", "Optical-flow corr."),
            ("residual", "Relative residual")]
    summ = []
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.2))
    for key, lab in keys:
        for dom in ("linear", "log"):
            for k in sorted({r["k"] for r in rows if r["domain"] == dom}):
                v = [r[key] for r in rows if r["domain"] == dom and r["k"] == k]
                summ.append(dict(metric=key, domain=dom, k=k, n=len(v), mean=np.mean(v), std=np.std(v)))
        v = [r[key] for r in rows if r["domain"] == "original"]
        summ.append(dict(metric=key, domain="original", k="", n=len(v), mean=np.mean(v), std=np.std(v)))
    for (key, lab), ax in zip(keys[:4], axs):
        for dom, st in (("linear", "o-"), ("log", "s-")):
            ss = [r for r in summ if r["metric"] == key and r["domain"] == dom]
            ax.errorbar([r["k"] for r in ss], [r["mean"] for r in ss], yerr=[r["std"] for r in ss],
                        fmt=st, ms=4, capsize=2, label=dom)
        ax.axhline(np.mean([r[key] for r in rows if r["domain"] == "original"]), color="gray", ls="--", lw=1)
        ax.set_xscale("log"); ax.set_xlabel("rank k"); ax.set_title(lab, fontsize=10)
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_metrics_vs_rank.png"), dpi=200)
    dump("summary.csv", summ)
    print(f"processed {n_done}, skipped {len(skipped)}, failed {len(failed)}")
    for n, r in failed:
        print("  failed:", n, r)
    print("saved to", a.out)


if __name__ == "__main__":
    main()
