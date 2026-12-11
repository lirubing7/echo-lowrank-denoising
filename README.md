# Low-rank and deep-learning speckle reduction for echocardiography

Denoising of cardiac ultrasound cine loops. A truncated SVD removes speckle without any training but
blurs fast motion such as the valves. We train a small residual U-Net, guided by a low-rank prior, on
**simulated** speckle calibrated to real data, apply it to real loops without fine-tuning, and fuse the
result with the low-rank reconstruction (at edges) and the current frame (where motion is fast).

## Results

**Real 2D echo (CAMUS, apical four-chamber).** Left to right: original, low-rank (k=3), network, hybrid.

![CAMUS patient0006](media/demo_camus_patient0006.gif)

![CAMUS patient0011](media/demo_camus_patient0011.gif)

**Mitral valve enlarged** (yellow box). Left to right: original, low-rank (k=3), network, hybrid.

![Mitral valve zoom, CAMUS patient0006](media/hybrid_valve_zoom_camus_patient0006.gif)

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

## Install

```bash
pip install -r requirements.txt
```

For a GPU, install `torch` with the command from [pytorch.org](https://pytorch.org) first.

## Usage

```bash
# low-rank only, on the built-in synthetic phantom (no data needed, seconds)
python run_synthetic.py --out results/synthetic

# train the network on simulated speckle (a GPU is recommended)
python dl/train.py --data synthetic --sim speckle_sim:simulate --phantom speckle_sim:phantom \
    --supervised --aug --k 2 --offsets=-2,-1,0,1,2 --out runs/sim2real/sup

# make the videos above
python make_demo.py --model runs/sim2real/sup/model.pt --sim
python make_demo.py --model runs/sim2real/sup/model.pt --camus <CAMUS>/database_nifti --patients patient0006

# low-rank experiment on CAMUS
python run_camus.py --data <CAMUS>/database_nifti --n 50 --out results/camus
```

Some analysis scripts find CAMUS through the `CAMUS_ROOT` environment variable (the folder that contains
`database_nifti`). More options for the network are in [`dl/README.md`](dl/README.md) (Chinese).

## Code

| File | What it does |
|---|---|
| `lowrank.py` | SVD denoising, automatic rank selection, data loading, all metrics |
| `speckle_sim.py`, `calib_sim_v2.py` | speckle simulator and its calibration to CAMUS |
| `dl/model.py`, `dl/train.py`, `dl/infer.py` | the residual U-Net: definition, training, inference |
| `dl/postprocess.py` | edge and motion fusion (the hybrid) |
| `mc_lowrank.py`, `mc_v2.py` | motion-compensated low-rank |
| `classic_denoise.py` | classical filters for comparison |
| `run_*.py`, `camus_*.py`, `summarize_*.py` | experiments and analysis |
| `make_demo.py` | the GIF and MP4 videos on this page |

## Data

No dataset or model weights are included.
[CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/) is free for non-commercial research after
registration. The CAMUS-derived videos and images here are shared under the dataset's licence,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/):

> S. Leclerc, E. Smistad, J. Pedrosa, A. Ostvik, et al. "Deep Learning for Segmentation using an Open
> Large-Scale Dataset in 2D Echocardiography." *IEEE Transactions on Medical Imaging*, 38(9):2198–2210,
> 2019. doi: 10.1109/TMI.2019.2900516
