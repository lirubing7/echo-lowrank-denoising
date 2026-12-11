# Low-rank and deep-learning speckle reduction for echocardiography

Denoising of cardiac ultrasound cine loops. A truncated SVD removes speckle without any training but
blurs fast motion such as the valves. We train a small residual U-Net, guided by a low-rank prior, on
**simulated** speckle calibrated to real data, apply it to real loops without fine-tuning, and fuse the
result with the low-rank reconstruction (at edges) and the current frame (where motion is fast).

Contents: [Results](#results) · [Method](#method) · [Repository layout](#repository-layout) · [Getting started](#getting-started) · [Reproducing the experiments](#reproducing-the-experiments) · [Data](#data)

## Results

**Real 2D echo (CAMUS, apical four-chamber).** Left to right: original, low-rank (k=3), network, hybrid.

![CAMUS patient0006](media/demo_camus_patient0006.gif)

**Mitral valve of the same loop, enlarged** (yellow box). Left to right: original, low-rank (k=3), network, hybrid.

![Mitral valve zoom, CAMUS patient0006](media/hybrid_valve_zoom_camus_patient0006.gif)

![CAMUS patient0011](media/demo_camus_patient0011.gif)

**Simulated loop with ground truth.** Left to right: simulated speckle, low-rank (k=3), network, ground truth.

![Simulation](media/demo_simulation.gif)

Full-quality MP4: [patient0006](media/demo_camus_patient0006.mp4) ·
[patient0011](media/demo_camus_patient0011.mp4) · [simulation](media/demo_simulation.mp4)

### CAMUS, 500 patients (mean)

| Method | CNR ↑ | Myocardial speckle index ↓ | Edge preservation ↑ | LV intensity-curve corr. ↑ | Optical-flow corr. ↑ |
|---|---|---|---|---|---|
| Original | 0.800 | 0.398 | 1.000 | 1.000 | 1.000 |
| Low-rank, k=3 | 0.846 | 0.383 | 0.765 | 0.966 | 0.549 |
| Low-rank, k=5 | 0.829 | 0.390 | **0.810** | **0.991** | 0.596 |
| Network | **1.011** | **0.346** | 0.643 | 0.939 | 0.587 |
| **Hybrid** | 0.882 | 0.384 | 0.802 | 0.990 | **0.828** |

Edge, curve and flow metrics are measured against the original, so the original scores 1 by construction;
bold marks the best denoised result. Patients 1–100 were also used to calibrate the simulator.
Full tables: [`results/camus500`](results/camus500).

### Simulation (one test loop, ground truth known)

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Noisy input | 22.4 | 0.372 |
| Low-rank, k=2 (best rank) | 29.3 | 0.720 |
| Network | **41.0** | **0.979** |
| Hybrid | 27.3 | 0.716 |

The hybrid trades PSNR for fidelity to real motion: it puts detail from the current frame, speckle
included, back where things move fast.

## Method

![Pipeline](media/pipeline_hybrid.png)

## Repository layout

```
src/            shared library code
  lowrank.py      SVD denoising, automatic rank selection, data loading, all metrics
  speckle_sim.py  physically based speckle simulator (calibrated to CAMUS)
  speckle_stats.py, camus_eval.py   speckle statistics and CAMUS evaluation helpers
dl/             the network
  model.py        residual U-Net (output = low-rank prior + learned correction)
  data.py         low-rank prior, neighbouring-frame inputs, CAMUS / DICOM loading
  train.py, infer.py, evaluate.py   training, inference, comparison with low-rank
  postprocess.py  edge and motion fusion (the hybrid)
  run_sim2real.py train on simulation and test on real data, in one command
experiments/    one script per experiment, writes to results/
analysis/       summaries, paper figures and the videos on this page (make_demo.py)
media/          GIFs, MP4s and figures shown here
results/        summary tables (CAMUS 500 patients, simulation)
```

Run every script from the repository root, for example `python experiments/run_synthetic.py`.
Each script adds `src/`, `dl/` and `experiments/` to the import path itself, so nothing needs installing
apart from the requirements.

## Getting started

```bash
pip install -r requirements.txt     # for a GPU, install torch from pytorch.org first

# low-rank denoising of a synthetic phantom: no data needed, a few seconds
python experiments/run_synthetic.py --out results/synthetic
```

Train the network on simulated speckle (about 30 minutes on a laptop GPU), then make the videos:

```bash
python dl/train.py --data synthetic --sim speckle_sim:simulate --phantom speckle_sim:phantom \
    --supervised --aug --k 2 --offsets=-2,-1,0,1,2 --out runs/sim2real/sup
python analysis/make_demo.py --model runs/sim2real/sup/model.pt --sim
python analysis/make_demo.py --model runs/sim2real/sup/model.pt --camus <CAMUS>/database_nifti --patients patient0006
```

`make_demo.py --dicom loop.dcm` does the same for a Philips 3D echo export.

## Reproducing the experiments

`<CAMUS>` is the folder that contains `database_nifti`. Scripts without a `--data` option read it from
the `CAMUS_ROOT` environment variable (default `../data/CAMUS_public/CAMUS_public`).

| Step | Command |
|---|---|
| Low-rank on simulation | `python experiments/run_sim_v2.py` |
| Low-rank on CAMUS | `python experiments/run_camus.py --data <CAMUS>/database_nifti --n 50 --out results/camus` |
| Low-rank, all 500 patients, rank sweep | `python experiments/run_camus_v2.py --view 4CH --scale 1 --modes sector --out results/camus500_4ch` |
| Low-rank on 3D echo DICOM | `python experiments/run_dicom.py --data <dicom folder> --mode apical --out results/dicom` |
| Motion-compensated low-rank | `python experiments/mc_v2.py tune --n 20`, then `run --n 100 --smooth S --tau T` |
| Classical filters (median, SRAD, NLM, BM3D) | `python experiments/classic_denoise.py camus --n 100 --out results/classic` |
| Simulator calibration (one parameter set) | `python experiments/calib_sim_v2.py measure A L0 L1 DR RHO PB` |
| Network: train on simulation, test on real data | `python dl/run_sim2real.py --camus <CAMUS>/database_nifti --selfsup` |
| Network and hybrid, all 500 CAMUS patients | `python experiments/run_camus_rest.py --root <CAMUS>/database_nifti` |
| Network and hybrid, all 3D echo recordings | `python experiments/run_dicom_all.py --root <dicom folder>` |
| Upper bound with expert labels | `python experiments/region_oracle.py --root <CAMUS>/database_nifti --model runs/sim2real/sup/model.pt` |

Useful options of `dl/train.py`: `--k` rank of the low-rank prior, `--offsets` neighbouring frames used as
input, `--supervised` clean targets (simulation only; without it training is self-supervised),
`--no_prior` and `--direct` ablations, `--steps`, `--bs`, `--patch`.

## Data

No dataset or model weights are included.
[CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/) is free for non-commercial research after
registration. The CAMUS-derived videos and images here are shared under the dataset's licence,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/):

> S. Leclerc, E. Smistad, J. Pedrosa, A. Ostvik, et al. "Deep Learning for Segmentation using an Open
> Large-Scale Dataset in 2D Echocardiography." *IEEE Transactions on Medical Imaging*, 38(9):2198–2210,
> 2019. doi: 10.1109/TMI.2019.2900516
