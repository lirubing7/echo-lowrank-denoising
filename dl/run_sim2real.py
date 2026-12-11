"""
Sim-to-real pipeline in one command:
  1. train LR-TBSN with clean targets on the calibrated simulator (speckle_sim.py, 0.3 mm pixels)
  2. evaluate on a held-out simulated video (ground truth available)
  3. evaluate on CAMUS (test patients of one fold) and on DICOM cines, resampled to 0.3 mm
     before denoising and back afterwards; compared with the low-rank baseline

    python dl/run_sim2real.py --camus ..\\data\\CAMUS_public\\CAMUS_public\\database_nifti ^
        --dicom "<recording>.dcm" --out runs/sim2real

Add --selfsup to also train the self-supervised variant for comparison.
Skip steps with --skip_train (reuses runs/<out>/sup/model.pt).
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run(args):
    cmd = [sys.executable, os.path.join(HERE, args[0])] + args[1:]
    print("\n>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camus", default="")
    ap.add_argument("--dicom", nargs="*", default=[])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out", default="runs/sim2real")
    ap.add_argument("--results", default="results/sim2real")
    ap.add_argument("--n_videos", default="64")
    ap.add_argument("--steps", default="6000")
    ap.add_argument("--bs", default="16")
    ap.add_argument("--k", default="2")
    ap.add_argument("--offsets", default="-2,-1,0,1,2", help="supervised: frame t itself may be an input")
    ap.add_argument("--selfsup", action="store_true")
    ap.add_argument("--skip_train", action="store_true")
    a = ap.parse_args()

    sim = ["--sim", "speckle_sim:simulate", "--phantom", "speckle_sim:phantom"]
    common = ["--data", "synthetic", *sim, "--n_videos", a.n_videos, "--steps", a.steps,
              "--bs", a.bs, "--k", a.k]
    models, names = [os.path.join(a.out, "sup", "model.pt")], ["sim-supervised"]
    if not a.skip_train:
        run(["train.py", *common, "--supervised", "--aug", f"--offsets={a.offsets}",
             "--out", os.path.join(a.out, "sup")])
    if a.selfsup:
        if not a.skip_train:
            run(["train.py", *common, "--offsets=-4,-3,3,4", "--out", os.path.join(a.out, "selfsup")])
        models.append(os.path.join(a.out, "selfsup", "model.pt")); names.append("sim-selfsup")

    run(["evaluate.py", "--data", "synthetic", *sim, "--models", *models, "--names", *names,
         "--out", os.path.join(a.results, "synthetic")])
    if a.camus:
        run(["evaluate.py", "--data", "camus", "--root", a.camus, "--fold", str(a.fold), "--scale", "1",
             "--target_mm", "0.3", "--models", *models, "--names", *names,
             "--out", os.path.join(a.results, f"camus_f{a.fold}")])
    for f in a.dicom:
        tag = os.path.splitext(os.path.basename(f))[0].replace(" ", "_")
        run(["evaluate.py", "--data", "dicom", "--root", f, "--target_mm", "0.3",
             "--models", *models, "--names", *names, "--out", os.path.join(a.results, f"dicom_{tag}")])
    print("\nall results in", a.results)


if __name__ == "__main__":
    main()
