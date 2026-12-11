"""
Physically based speckle simulation for a beating LV phantom.

Real speckle: interference of many sub-resolution scatterers seen through the
system PSF (anisotropic grain, lateral grain widening with depth); the displayed
B-mode image is the log-compressed ENVELOPE; scatterers move with tissue, so
myocardial speckle is partly correlated frame to frame (blood decorrelates fast).

Model (2D baseband linear convolution model):
  1. Lagrangian point scatterers, complex Gaussian amplitudes, >=10 per
     resolution cell, RMS amplitude = echogenicity.
  2. Each frame scatterers move with the tissue; tissue amplitudes follow AR(1)
     with coefficient rho (out-of-plane motion); blood redrawn w.p. p_blood.
  3. Complex image = sum_j a_j exp(i*2k*z_j) delta(x - x_j) convolved with a
     separable Gaussian PSF (sigma_ax along depth, sigma_lat across, sigma_lat
     growing linearly with depth).
  4. Envelope -> log compression with dynamic range DR (dB).
  5. Clean reference = speckle-free incoherent image (echogenicity power
     convolved with |PSF|^2), same mapping, shifted by -2.51 dB (mean of
     log-Rayleigh) so speckle is zero-mean in the display domain.
Image axes: rows = depth (axial), columns = lateral.
"""
import numpy as np
from scipy import ndimage

C_SOUND = 1540.0  # m/s


def lateral_sigma_rows(H, fwhm_lat_mm, fwhm_lat_deep_mm, px_mm):
    """Per-row lateral PSF sigma (px), linear from top to bottom row."""
    if fwhm_lat_deep_mm is None:
        fwhm_lat_deep_mm = fwhm_lat_mm
    return np.linspace(fwhm_lat_mm, fwhm_lat_deep_mm, H) / 2.355 / px_mm


def blur_depth_var(img, s_ax, s_lat_rows):
    """Separable Gaussian blur: sigma s_ax along rows (depth), row-dependent
    sigma along columns. Works on real or complex arrays."""
    if np.iscomplexobj(img):
        return blur_depth_var(img.real, s_ax, s_lat_rows) + 1j * blur_depth_var(img.imag, s_ax, s_lat_rows)
    out = ndimage.gaussian_filter1d(img, s_ax, axis=0)
    q = np.round(np.asarray(s_lat_rows) / 0.05) * 0.05
    res = np.empty_like(out)
    for sv in np.unique(q):
        rows = q == sv
        res[rows] = ndimage.gaussian_filter1d(out[rows], sv, axis=1)
    return res


class SpeckleLVPhantom:
    def __init__(self, H=256, W=256, T=40, px_mm=0.3, f0_mhz=3.0,
                 fwhm_ax_mm=1.3, fwhm_lat_mm=1.8, density_per_cell=15,
                 fwhm_lat_deep_mm=None, echo_myo=1.0, echo_tissue=0.45, echo_blood=0.03,
                 rho=0.9, p_blood=0.8, dr_db=50.0, n_cycles=1.0,
                 half_cycle=False, r_in_frac=0.22, wall_frac=0.08,
                 contraction=0.07, thickening=0.03, ry=1.6, center_jitter=(0.0, 0.0),
                 seed=0):
        self.H, self.W, self.T, self.px = H, W, T, px_mm
        self.k = 2 * np.pi * f0_mhz * 1e6 / C_SOUND / 1e3        # rad / mm
        self.s_ax = fwhm_ax_mm / 2.355 / px_mm                  # px
        self.s_lat = fwhm_lat_mm / 2.355 / px_mm
        self.s_lat_rows = lateral_sigma_rows(H, fwhm_lat_mm, fwhm_lat_deep_mm, px_mm)
        self.echo = dict(myo=echo_myo, tissue=echo_tissue, blood=echo_blood)
        self.rho, self.p_blood, self.dr = rho, p_blood, dr_db
        self.n_cycles, self.half = n_cycles, half_cycle
        self.rng = np.random.default_rng(seed)
        cell = (2.355 * self.s_ax) * (2.355 * self.s_lat)       # px^2
        self.n_scat = int(density_per_cell * (H + 60) * (W + 60) / cell)
        self.cy, self.cx, self.ry = H * (0.5 + center_jitter[0]), W * (0.5 + center_jitter[1]), ry
        self.geo = dict(r_in=r_in_frac, wall=wall_frac, contr=contraction, thick=thickening)

    def phase(self, t):
        if self.half:   # ED -> ES only, like CAMUS half sequences
            return t / max(self.T - 1, 1)
        return 0.5 * (1 - np.cos(2 * np.pi * self.n_cycles * t / self.T))

    def radii(self, t):
        ph = self.phase(t)
        g = self.geo
        r_in = self.H * (g["r_in"] - g["contr"] * ph)
        r_out = r_in + self.H * (g["wall"] + g["thick"] * ph)
        return r_in, r_out

    def _elliptic(self, y, x):
        return np.sqrt(((y - self.cy) / self.ry) ** 2 + (x - self.cx) ** 2), \
            np.arctan2((y - self.cy) / self.ry, x - self.cx)

    def _map_radius(self, r0, t):
        """Lagrangian radius at time t of a material point with ED radius r0."""
        ri0, ro0 = self.radii(0)
        ri, ro = self.radii(t)
        r = np.empty_like(r0)
        myo = (r0 >= ri0) & (r0 <= ro0)
        r[myo] = ri + (r0[myo] - ri0) * (ro - ri) / (ro0 - ri0)
        out = r0 > ro0
        L = self.H * 0.15
        r[out] = r0[out] + (ro - ro0) * np.exp(-(r0[out] - ro0) / L)
        cav = r0 < ri0
        r[cav] = r0[cav] * ri / ri0
        return r

    def _new_amp(self, n):
        return (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n)) / np.sqrt(2)

    def _psf_conv(self, field):
        return blur_depth_var(field, self.s_ax, self.s_lat_rows)

    def _splat(self, y, x, w):
        H, W = self.H, self.W
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = y - y0, x - x0
        img = np.zeros((H, W), complex)
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                yy, xx = y0 + dy, x0 + dx
                ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                np.add.at(img, (yy[ok], xx[ok]), (w * wy * wx)[ok])
        return img

    def _echo_map(self, t):
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(float)
        r, _ = self._elliptic(yy, xx)
        ri, ro = self.radii(t)
        e = np.full((self.H, self.W), self.echo["tissue"])
        e[r < ro] = self.echo["myo"]
        e[r < ri] = self.echo["blood"]
        return e

    def masks(self, t, margin=2):
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(float)
        r, _ = self._elliptic(yy, xx)
        ri, ro = self.radii(t)
        return (r < ri - margin), (r > ri + margin) & (r < ro - margin)

    def simulate(self):
        H, W, T = self.H, self.W, self.T
        n = self.n_scat
        M = 30
        y = self.rng.uniform(-M, H + M, n)
        x = self.rng.uniform(-M, W + M, n)
        r0, th = self._elliptic(y, x)
        ri0, ro0 = self.radii(0)
        cls = np.where(r0 < ri0, 0, np.where(r0 <= ro0, 1, 2))
        amp = self._new_amp(n)
        sd = np.array([self.echo["blood"], self.echo["myo"], self.echo["tissue"]])[cls]
        env = np.zeros((H, W, T))
        clean_pow = np.zeros((H, W, T))
        for t in range(T):
            if t > 0:
                tis = cls > 0
                amp[tis] = self.rho * amp[tis] + np.sqrt(1 - self.rho ** 2) * self._new_amp(tis.sum())
                bl = (cls == 0) & (self.rng.random(n) < self.p_blood)
                amp[bl] = self._new_amp(bl.sum())
            r = self._map_radius(r0, t)
            yt = self.cy + self.ry * r * np.sin(th)
            xt = self.cx + r * np.cos(th)
            w = sd * amp * np.exp(1j * 2 * self.k * (yt * self.px))
            field = self._psf_conv(self._splat(yt, xt, w))
            env[..., t] = np.abs(field)
            e2 = self._echo_map(t) ** 2
            dens = self.n_scat / ((H + 60) * (W + 60))
            psf_energy = 1.0 / (4 * np.pi * self.s_ax * self.s_lat_rows)[:, None]
            clean_pow[..., t] = blur_depth_var(e2, self.s_ax / np.sqrt(2), self.s_lat_rows / np.sqrt(2)) * dens * psf_energy
        ref_db = 20 * np.log10(np.percentile(env[..., 0], 99.5))
        to_gray = lambda db: np.clip((db - ref_db + self.dr) / self.dr, 0, 1)
        noisy = to_gray(20 * np.log10(env + 1e-12))
        clean = to_gray(10 * np.log10(clean_pow + 1e-24) - 2.51)
        return noisy, clean, env


def envelope_snr(env, mask):
    v = env[mask]
    return float(v.mean() / v.std())


def log_std_db(env, mask):
    return float(np.std(20 * np.log10(env[mask] + 1e-12)))


def speckle_fwhm(img, mask, px_mm, max_lag=15):
    """FWHM (mm) of the normalised autocovariance along rows (axial) and columns (lateral)."""
    ys, xs = np.nonzero(mask)
    sub = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(float)
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    sub = np.where(m, sub - sub[m].mean(), 0.0)
    F = np.fft.fft2(sub, s=(2 * sub.shape[0], 2 * sub.shape[1]))
    ac = np.real(np.fft.ifft2(F * np.conj(F)))
    ac /= ac[0, 0]

    def fwhm(profile):
        below = np.nonzero(profile[:max_lag] < 0.5)[0]
        if len(below) == 0:
            return np.nan
        i = below[0]
        f = (profile[i - 1] - 0.5) / (profile[i - 1] - profile[i])
        return 2 * (i - 1 + f) * px_mm
    return fwhm(ac[:, 0]), fwhm(ac[0, :])


def temporal_corr(video, mask, lag=1, hp_sigma=4):
    """Mean frame-to-frame correlation of the high-passed signal inside mask."""
    hp = video - ndimage.gaussian_filter(video, (hp_sigma, hp_sigma, 0))
    cs = []
    for t in range(video.shape[-1] - lag):
        a, b = hp[..., t][mask], hp[..., t + lag][mask]
        a, b = a - a.mean(), b - b.mean()
        cs.append(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1e-12))
    return float(np.mean(cs))


def clean_render(ph, headroom_db=10.0):
    """Speckle-free display image of a SpeckleLVPhantom (brightest tissue headroom_db below white)."""
    H, W, T = ph.H, ph.W, ph.T
    out = np.zeros((H, W, T))
    for t in range(T):
        P = blur_depth_var(ph._echo_map(t) ** 2, ph.s_ax / np.sqrt(2), ph.s_lat_rows / np.sqrt(2))
        out[..., t] = np.clip(1 + (10 * np.log10(P + 1e-24) - headroom_db) / ph.dr, 0, 1)
    return out


def phantom(rng, H=256, W=256, T=None, half_cycle=False, return_obj=False):
    """Random-geometry beating-LV phantom -> clean[H,W,T] in [0,1] (speckle-free)."""
    if T is None:
        T = int(rng.integers(20, 61))
    kw = dict(
        H=H, W=W, T=T,
        r_in_frac=rng.uniform(0.17, 0.26), wall_frac=rng.uniform(0.05, 0.10),
        contraction=rng.uniform(0.03, 0.09), thickening=rng.uniform(0.01, 0.04),
        ry=rng.uniform(1.3, 1.9), center_jitter=tuple(rng.uniform(-0.05, 0.05, 2)),
        n_cycles=1.0 if half_cycle else rng.choice([1.0, 1.0, 1.5, 2.0]),
        half_cycle=half_cycle,
        echo_myo=1.0, echo_tissue=10 ** (-rng.uniform(4, 10) / 20),
        echo_blood=10 ** (-rng.uniform(20, 30) / 20),
        dr_db=75.0, fwhm_ax_mm=2.1, fwhm_lat_mm=1.6, fwhm_lat_deep_mm=4.5,   # calibrated (results/sim_v2_calib)
        seed=int(rng.integers(1 << 31)))
    ph = SpeckleLVPhantom(**kw)
    clean = clean_render(ph)
    return (clean, ph) if return_obj else clean


def simulate(clean, seed=0, temporal_rho=0.88, p_blood=0.2, dr_db=75.0, px_mm=0.3,
             f0_mhz=3.0, fwhm_ax_mm=2.1, fwhm_lat_mm=1.6, density_per_cell=15,
             blood_gray=None, return_reference=False, fwhm_lat_deep_mm=4.5):
    """Generic speckle simulation for ANY clean video clean[H,W,T] in [0,1]
    (read as gray = 1 + 20 log10(amplitude)/DR). Scatterers are advected by
    Farneback flow of the clean video; AR(1) amplitudes with temporal_rho; dark
    (gray < blood_gray) scatterers redrawn w.p. p_blood. Returns noisy (and the
    speckle-free reference if return_reference).
    Defaults are the values calibrated against CAMUS (results/sim_v2_calib): rho 0.88, p_blood 0.2,
    DR 75 dB, PSF FWHM 2.1 mm axial, 1.6 -> 4.5 mm lateral (top -> bottom).
    blood_gray=None: threshold at -32.5 dB amplitude, i.e. 1 - 32.5/dr_db (= 0.35 at
    DR 50, the former fixed default), so the blood class does not depend on DR."""
    import cv2
    if blood_gray is None:
        blood_gray = 1 - 32.5 / dr_db
    rng = np.random.default_rng(seed)
    H, W, T = clean.shape
    k = 2 * np.pi * f0_mhz * 1e6 / C_SOUND / 1e3
    s_ax, s_lat = fwhm_ax_mm / 2.355 / px_mm, fwhm_lat_mm / 2.355 / px_mm
    cell = (2.355 * s_ax) * (2.355 * s_lat)
    M = 20
    n = int(density_per_cell * (H + 2 * M) * (W + 2 * M) / cell)
    dens = n / ((H + 2 * M) * (W + 2 * M))
    s_lat_rows = lateral_sigma_rows(H, fwhm_lat_mm, fwhm_lat_deep_mm, px_mm)
    psf_energy = (1.0 / (4 * np.pi * s_ax * s_lat_rows))[:, None]
    y = rng.uniform(-M, H + M, n)
    x = rng.uniform(-M, W + M, n)
    new = lambda m: (rng.standard_normal(m) + 1j * rng.standard_normal(m)) / np.sqrt(2)
    a = new(n)
    amp_map = lambda t: 10 ** ((np.clip(clean[..., t], 0, 1) - 1) * dr_db / 20)

    def sample(img, yy, xx):
        return ndimage.map_coordinates(img, [np.clip(yy, 0, H - 1), np.clip(xx, 0, W - 1)],
                                       order=1, mode="nearest")

    noisy = np.zeros_like(clean, dtype=float)
    ref = np.zeros_like(clean, dtype=float)
    c8 = (np.clip(clean, 0, 1) * 255).astype(np.uint8)
    for t in range(T):
        if t > 0:
            flow = cv2.calcOpticalFlowFarneback(c8[..., t - 1], c8[..., t], None,
                                                0.5, 4, 21, 5, 7, 1.5, 0)
            x = x + sample(flow[..., 0], y, x)
            y = y + sample(flow[..., 1], y, x)
            g = sample(clean[..., t], y, x)
            blood = g < blood_gray
            a = temporal_rho * a + np.sqrt(1 - temporal_rho ** 2) * new(n)
            redraw = blood & (rng.random(n) < p_blood)
            a[redraw] = new(redraw.sum())
            out = (y < -M) | (y > H + M) | (x < -M) | (x > W + M)
            y[out], x[out] = rng.uniform(-M, H + M, out.sum()), rng.uniform(-M, W + M, out.sum())
            a[out] = new(out.sum())
        A = amp_map(t)
        w = sample(A, y, x) * a * np.exp(1j * 2 * k * y * px_mm)
        img = np.zeros((H, W), complex)
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = y - y0, x - x0
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                yy, xx = y0 + dy, x0 + dx
                ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                np.add.at(img, (yy[ok], xx[ok]), (w * wy * wx)[ok])
        f = blur_depth_var(img, s_ax, s_lat_rows)
        env = np.abs(f) / np.sqrt(dens * psf_energy)
        noisy[..., t] = np.clip(1 + (20 * np.log10(env + 1e-12) + 2.51) / dr_db, 0, 1)
        if return_reference:
            P = blur_depth_var(A ** 2, s_ax / np.sqrt(2), s_lat_rows / np.sqrt(2))
            ref[..., t] = np.clip(1 + 10 * np.log10(P + 1e-24) / dr_db, 0, 1)
    return (noisy, ref) if return_reference else noisy
