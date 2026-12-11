"""Run the 002A evaluation (dl/evaluate.py, DICOM path) on every Philips 3D recording in a folder.
One sub-folder per recording (metrics.csv + fig_compare.png); finished recordings are skipped on restart.

    python experiments/run_dicom_all.py --root "<dicom folder>" --out results/dicom_all
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import argparse, csv, gc, os, re, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np
import lowrank as lr
from evaluate import dump

KEYS = ("si_local", "epi", "profile_corr", "flow_corr")
NET, EDGE, HYB = "network", "edge fusion", "hybrid B"


def patient_of(tag):
    m = re.match(r"p(\d{3})", tag)
    return "p" + m[1] if m else tag


def spacing(h):
    """Same as data.dicom_spacing(mode='apical'), but on a header from lr.read_dicom, which also
    handles the files whose meta group was zeroed by anonymisation."""
    dz = float(h[0x3001, 0x1003].value) * 10
    reg = h.SequenceOfUltrasoundRegions[0] if "SequenceOfUltrasoundRegions" in h else h
    dx = float(reg.PhysicalDeltaX) * 10
    if not (0.05 < dz < 5 and 0.05 < dx < 5):
        raise ValueError(f"implausible pixel spacing {dz} x {dx} mm")
    return dz, dx


def inventory(root):
    ok, skip = [], []
    for fn in sorted(os.listdir(root)):
        try:
            h, _ = lr.read_dicom(os.path.join(root, fn), stop_before_pixels=True)
            cat = lr.dicom_category(os.path.join(root, fn), h)
            if cat != "philips3d":
                skip.append((fn, f"not a 3D patient recording ({cat})")); continue
            ok.append((fn, int(h.NumberOfFrames), spacing(h)))
        except Exception as e:  # noqa: BLE001
            skip.append((fn, f"{type(e).__name__}: {e}"))
    return ok, skip


def process(path, sp, models, out):
    import run_dicom
    from infer import denoise
    from postprocess import edge_fusion, motion_adaptive
    vid, _ = lr.load_philips3d_dicom(path, mode="apical", scale=1.0)
    vid = vid.astype(np.float64)
    T = vid.shape[-1]
    sector = lr.sector_mask(vid)
    U, s, Vt, meta = lr.svd_video(vid, log_domain=False)
    meth = {"original": vid}
    for k in (2, 3, 5):
        if k < T:
            meth[f"LR k={k}"] = lr.reconstruct(U, s, Vt, meta, k)
    y = denoise(*models["sup"], vid, spacing_mm=sp, target_mm=0.3)
    meth[NET] = y
    L3 = lr.reconstruct(U, s, Vt, meta, 3)
    meth[EDGE] = edge_fusion(y, L3)[0]
    meth[HYB] = motion_adaptive(meth[EDGE], vid, L3)[0]
    meth["network (self-sup.)"] = denoise(*models["selfsup"], vid, spacing_mm=sp, target_mm=0.3)
    rows = [dict(method=m, **run_dicom.metrics2d(vid, x, sector)) for m, x in meth.items()]
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    show = {k: meth[k] for k in ("original", "LR k=3", NET, HYB)}
    t, col = T // 2, vid.shape[1] // 2
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.6), gridspec_kw=dict(height_ratios=[2.2, 1]))
    for j, (k, v) in enumerate(show.items()):
        axs[0, j].imshow(v[..., t], cmap="gray", vmin=0, vmax=1, aspect=sp[0] / sp[1])
        axs[0, j].axvline(col, color="y", lw=0.5); axs[0, j].set_title(k)
        axs[1, j].imshow(v[:, col], cmap="gray", vmin=0, vmax=1, aspect="auto")
    for ax in axs.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{os.path.basename(path)}  frame {t}/{T}"); fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_compare.png"), dpi=130); plt.close(fig)
    dump(os.path.join(out, "metrics.csv"), rows)          # written last: marks the recording as done


def summarise_all(out, ok):
    rows = []
    for fn, T, sp in ok:
        tag = os.path.splitext(fn)[0].replace(" ", "_")
        f = os.path.join(out, tag, "metrics.csv")
        if os.path.exists(f):
            for r in csv.DictReader(open(f, newline="")):
                rows.append(dict(recording=tag, patient=patient_of(tag), T=T, row_mm=round(sp[0], 4),
                                 col_mm=round(sp[1], 4), **r))
    if not rows:
        return
    dump(os.path.join(out, "summary_per_patient.csv"), rows)
    recs = {}
    for r in rows:
        recs.setdefault(r["recording"], {})[r["method"]] = r
    summ = []
    for m in dict.fromkeys(r["method"] for r in rows):
        rr = [d[m] for d in recs.values() if m in d]
        s = dict(method=m, n_recordings=len(rr), n_patients=len({r["patient"] for r in rr}))
        for k in KEYS:
            v = np.array([float(r[k]) for r in rr])
            s[k + "_mean"], s[k + "_std"] = np.nanmean(v), np.nanstd(v, ddof=1) if len(v) > 1 else 0
            # patient-level mean: average the recordings of a patient first
            p = {}
            for r in rr:
                p.setdefault(r["patient"], []).append(float(r[k]))
            s[k + "_mean_by_patient"] = np.nanmean([np.nanmean(x) for x in p.values()])
        summ.append(s)
    for base in ("LR k=2", "LR k=3", "LR k=5"):
        s = dict(method=f"{HYB} better than {base} (recordings)")
        q = dict(method=f"{HYB} better than {base} (patients, mean of recordings)")
        for k in KEYS:
            sign = -1 if k == "si_local" else 1
            d = [(r[HYB]["patient"], sign * (float(r[HYB][k]) - float(r[base][k]))) for r in recs.values() if base in r]
            p = {}
            for a, b in d:
                p.setdefault(a, []).append(b)
            s[k + "_mean"] = f"{sum(b > 0 for _, b in d)}/{len(d)}"
            q[k + "_mean"] = f"{sum(np.mean(x) > 0 for x in p.values())}/{len(p)}"
        summ += [s, q]
    dump(os.path.join(out, "summary_mean_std.csv"), summ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", default="results/dicom_all")
    ap.add_argument("--sup", default="runs/sim2real/sup/model.pt")
    ap.add_argument("--selfsup", default="runs/sim2real/selfsup/model.pt")
    ap.add_argument("--only", default=""); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    ok, skip = inventory(a.root)
    print(f"{len(ok)} recordings, {len({patient_of(os.path.splitext(f)[0]) for f, _, _ in ok})} patients, "
          f"{sum(t for _, t, _ in ok)} frames; {len(skip)} files skipped", flush=True)
    for n, r in skip:
        print("  skip", n, "-", r, flush=True)
    if a.list:
        return
    from infer import load_model
    models = dict(sup=load_model(a.sup), selfsup=load_model(a.selfsup))
    print("device", models["sup"][2], flush=True)
    os.makedirs(a.out, exist_ok=True)
    failed, t0 = [], time.time()
    for i, (fn, T, sp) in enumerate(ok):
        if a.only and fn != a.only:
            continue
        out = os.path.join(a.out, os.path.splitext(fn)[0].replace(" ", "_"))
        if os.path.exists(os.path.join(out, "metrics.csv")):
            print(f"[{i + 1}/{len(ok)}] {fn} already done", flush=True); continue
        os.makedirs(out, exist_ok=True)
        t1 = time.time()
        try:
            process(os.path.join(a.root, fn), sp, models, out)
            print(f"[{i + 1}/{len(ok)}] {fn} T={T} {time.time() - t1:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
        except Exception as e:  # noqa: BLE001
            failed.append((fn, f"{type(e).__name__}: {e}"))
            print(f"[{i + 1}/{len(ok)}] FAILED {fn}: {failed[-1][1]}", flush=True); traceback.print_exc()
        gc.collect()
        if models["sup"][2] == "cuda":
            import torch; torch.cuda.empty_cache()
        if i % 10 == 9:
            summarise_all(a.out, ok)
    summarise_all(a.out, ok)
    dump(os.path.join(a.out, "skipped_failed.csv"),
         [dict(file=n, reason=r) for n, r in skip + failed] or [dict(file="", reason="none")])
    print(f"DONE failed={len(failed)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
