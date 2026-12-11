"""Myocardial / blood temporal correlation of the run_sim_v2 rho-sweep cases (seeds 100-102, T=40,
calibrated PSF/DR/p_blood) measured with the CAMUS estimator (speckle_stats.tcorr, lags 1-3, pixels that
are myocardium / cavity in every frame), so the rho axis can be compared with CAMUS (myo lag-1 0.47).
Also the calibrated rho=0.88 at T=40.  Output: results/sim_v2/rho_tcorr_camus_estimator.csv"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path[:0] = [_os.path.join(_ROOT, d) for d in ("src", "dl", "experiments")]
import csv
import numpy as np
import calib_sim_v2 as c

rows = []
for rho in [0.0, 0.5, 0.8, 0.88, 0.9, 0.95, 0.99, 1.0]:
    for s in (100, 101, 102):
        ph, clean, noisy = None, None, None
        import speckle_sim as ss
        psf = dict(fwhm_ax_mm=2.1, fwhm_lat_mm=1.6, fwhm_lat_deep_mm=4.5)
        ph = ss.SpeckleLVPhantom(T=40, seed=s, dr_db=75, **psf)
        noisy = ss.simulate(ss.clean_render(ph), seed=s + 1000, temporal_rho=rho, p_blood=0.2, dr_db=75, **psf)
        r = c.measure_case(ph, noisy)
        rows.append(dict(rho=rho, seed=s, **{k: r[k] for k in ("myo_lag1", "myo_lag2", "myo_lag3",
                                                               "blood_lag1", "blood_lag2", "blood_lag3")},
                         tcorr_myo_runsim=ss.temporal_corr(noisy, ph.masks(0, 3)[1] & ph.masks(1, 3)[1])))
    m = {k: np.mean([r[k] for r in rows if r["rho"] == rho]) for k in rows[-1] if k not in ("rho", "seed")}
    print(rho, {k: round(v, 3) for k, v in m.items()}, flush=True)
with open("results/sim_v2/rho_tcorr_camus_estimator.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
