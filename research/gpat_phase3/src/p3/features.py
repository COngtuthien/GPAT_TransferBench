"""Per-image frequency features (P3.02/P3.03/P3.04/P3.05 population features). Definitions: protocol_v1.yaml."""
from __future__ import annotations

import numpy as np

EPS = 1e-12
QLEVELS = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)
BANDS = ('LL', 'LH', 'HL', 'HH')
BASES = ('haar', 'db2', 'db4', 'sym4', 'coif1')
N_RADIAL = 32
N_ORIENT = 8
SIZE = 256
FEATURE_VERSION = 'p3-features-v1'


# --------------------------------------------------------------------------------------------- generic statistics
def _kurt(v, axis=-1):
    m = v.mean(axis=axis, keepdims=True)
    d = v - m
    m2 = (d * d).mean(axis=axis)
    m4 = (d ** 4).mean(axis=axis)
    with np.errstate(divide='ignore', invalid='ignore'):
        k = m4 / (m2 * m2) - 3.0
    return np.where(np.sqrt(m2) > EPS, k, np.nan)


def _skew(v, axis=-1):
    m = v.mean(axis=axis, keepdims=True)
    d = v - m
    m2 = (d * d).mean(axis=axis)
    m3 = (d ** 3).mean(axis=axis)
    with np.errstate(divide='ignore', invalid='ignore'):
        s = m3 / m2 ** 1.5
    return np.where(np.sqrt(m2) > EPS, s, np.nan)


def pooled_stats(v, prefix, out):
    """v [N, ...] float64 -> pooled stats over all non-batch elements."""
    f = v.reshape(v.shape[0], -1)
    a = np.abs(f)
    out[prefix + 'energy_sum'] = (f * f).sum(1)
    out[prefix + 'mean'] = f.mean(1)
    out[prefix + 'std'] = f.std(1)
    out[prefix + 'mean_abs'] = a.mean(1)
    out[prefix + 'rms'] = np.sqrt((f * f).mean(1))
    out[prefix + 'median_abs'] = np.median(a, axis=1)
    qs = np.quantile(f, QLEVELS, axis=1)
    for q, val in zip(QLEVELS, qs):
        out[f'{prefix}q{int(round(q * 100)):02d}'] = val
    out[prefix + 'q99_abs'] = np.quantile(a, 0.99, axis=1)
    out[prefix + 'kurtosis'] = _kurt(f)


def channel_stats(v, prefix, out, energy='sum'):
    """v [N, 3, h, w] -> per channel energy, std, mean_abs, kurtosis, q99_abs."""
    f = v.reshape(v.shape[0], v.shape[1], -1)
    a = np.abs(f)
    for c, name in enumerate('RGB'):
        e = (f[:, c] ** 2).sum(1) if energy == 'sum' else (f[:, c] ** 2).mean(1)
        out[f'{prefix}{name}_energy'] = e
        out[f'{prefix}{name}_std'] = f[:, c].std(1)
        out[f'{prefix}{name}_mean_abs'] = a[:, c].mean(1)
        out[f'{prefix}{name}_kurtosis'] = _kurt(f[:, c])
        out[f'{prefix}{name}_q99_abs'] = np.quantile(a[:, c], 0.99, axis=1)


# --------------------------------------------------------------------------------------------- Fourier geometry
class FourierGeometry:
    def __init__(self, n=SIZE):
        fy = np.fft.fftfreq(n)[:, None]
        fx = np.fft.fftfreq(n)[None, :]
        r = np.sqrt(fx * fx + fy * fy)
        self.r = r
        nondc = r > 0
        self.nondc = nondc.ravel()
        idx = np.full(r.shape, -1, dtype=np.int64)
        inner = nondc & (r <= 0.5)
        idx[inner] = np.ceil(r[inner] * 2 * N_RADIAL).astype(np.int64) - 1
        idx[r > 0.5] = N_RADIAL                       # corner bin
        self.ridx = idx.ravel()
        self.counts = np.bincount(self.ridx[self.ridx >= 0], minlength=N_RADIAL + 1)
        theta = np.mod(np.arctan2(np.broadcast_to(fy, r.shape), np.broadcast_to(fx, r.shape)), np.pi)
        oidx = np.minimum(np.floor(theta / (np.pi / N_ORIENT)).astype(np.int64), N_ORIENT - 1)
        oidx[~inner] = -1
        self.oidx = oidx.ravel()
        rf = r.ravel()
        self.sorted_nondc = np.argsort(rf[self.nondc], kind='stable')
        self.r_nondc_sorted = rf[self.nondc][self.sorted_nondc]
        self.r_nondc = rf[self.nondc]
        self.centres = (np.arange(N_RADIAL) + 0.5) / (2 * N_RADIAL)
        self.slope_bins = np.where((self.centres >= 1 / 32) & (self.centres <= 0.5))[0]
        w = np.hanning(n)
        self.hann = np.outer(w, w)
        self.hann_norm = float((self.hann ** 2).mean())
        self.r_onehot = np.zeros((n * n, N_RADIAL + 1))
        sel = self.ridx >= 0
        self.r_onehot[np.where(sel)[0], self.ridx[sel]] = 1.0
        self.o_onehot = np.zeros((n * n, N_ORIENT))
        sel = self.oidx >= 0
        self.o_onehot[np.where(sel)[0], self.oidx[sel]] = 1.0


GEOM = None


def geom():
    global GEOM
    if GEOM is None:
        GEOM = FourierGeometry()
    return GEOM


def fourier_features(xc, out, arrays, prefix='fft_', window=False):
    """xc [N, 3, 256, 256] CENTERED float64."""
    g = geom()
    n = xc.shape[0]
    if window:
        xc = xc * g.hann
    F = np.fft.fft2(xc, axes=(-2, -1))
    P = (F.real ** 2 + F.imag ** 2) / (SIZE * SIZE)
    if window:
        P = P / g.hann_norm
    P = P.mean(1).reshape(n, -1)
    Pn = P[:, g.nondc]
    tot = Pn.sum(1) + EPS
    sums = P @ g.r_onehot                             # [N, 33] radial bin sums (32 bins + corner)
    frac = sums / tot[:, None]
    dens = sums[:, :N_RADIAL] / g.counts[:N_RADIAL]
    out[prefix + 'total_power'] = tot
    for name, (lo, hi) in {'B1': (0, 4), 'B2': (4, 8), 'B3': (8, 16), 'B4': (16, 32)}.items():
        out[f'{prefix}{name}_frac'] = frac[:, lo:hi].sum(1)
    out[prefix + 'corner_frac'] = frac[:, N_RADIAL]
    out[prefix + 'centroid'] = (Pn * g.r_nondc).sum(1) / tot
    cs = np.cumsum(Pn[:, g.sorted_nondc], axis=1) / tot[:, None]
    for lvl in (0.85, 0.95):
        out[f'{prefix}rolloff{int(lvl * 100)}'] = g.r_nondc_sorted[np.argmax(cs >= lvl, axis=1)]
    p = Pn / tot[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        ent = -(np.where(p > 0, p * np.log(p), 0.0)).sum(1) / np.log(Pn.shape[1])
    out[prefix + 'entropy'] = ent
    lx = np.log10(g.centres[g.slope_bins])
    ly = np.log10(dens[:, g.slope_bins] + EPS)
    lxc = lx - lx.mean()
    out[prefix + 'slope'] = (ly - ly.mean(1, keepdims=True)) @ lxc / (lxc @ lxc)
    osum = P @ g.o_onehot
    ofrac = osum / (osum.sum(1, keepdims=True) + EPS)
    for k in range(N_ORIENT):
        out[f'{prefix}orient{k}_frac'] = ofrac[:, k]
    out[prefix + 'anisotropy'] = (ofrac.max(1) - ofrac.min(1)) / (ofrac.sum(1) + EPS)
    arrays[prefix + 'radial_frac'] = frac[:, :N_RADIAL].astype(np.float32)
    arrays[prefix + 'radial_density'] = dens.astype(np.float32)
    arrays[prefix + 'orient_frac'] = ofrac.astype(np.float32)


# --------------------------------------------------------------------------------------------- main entry
def image_features(u8, prod):
    """u8 [N, 256, 256, 3] uint8 -> (scalar feature dict of [N] arrays, array dict)."""
    import ptwt
    import pywt
    import torch
    wavelet, highpass, spectral = prod['wavelet'], prod['highpass'], prod['spectral']
    out, arrays = {}, {}
    x32 = torch.from_numpy(np.ascontiguousarray(u8)).permute(0, 3, 1, 2).to(torch.float32) / 127.5 - 1.0
    x = x32.double().numpy()
    n = x.shape[0]
    mean_c = x.mean(axis=(2, 3), keepdims=True)
    xc = x - mean_c
    # R0 RGB basics
    f = x.reshape(n, 3, -1)
    for c, name in enumerate('RGB'):
        out[f'rgb_{name}_mean'] = f[:, c].mean(1)
        out[f'rgb_{name}_std'] = f[:, c].std(1)
        out[f'rgb_{name}_skew'] = _skew(f[:, c])
        out[f'rgb_{name}_kurtosis'] = _kurt(f[:, c])
        q = np.quantile(f[:, c], [0.01, 0.99], axis=1)
        out[f'rgb_{name}_q99_minus_q01'] = q[1] - q[0]
    out['luma_mean'] = (0.299 * f[:, 0] + 0.587 * f[:, 1] + 0.114 * f[:, 2]).mean(1)
    out['orig_energy_sum'] = (x * x).reshape(n, -1).sum(1)
    out['centered_energy_sum'] = (xc * xc).reshape(n, -1).sum(1)
    out['frac_pixels_abs_gt_0.9'] = (np.abs(x) > 0.9).reshape(n, -1).mean(1)
    out['frac_pixels_saturated'] = ((u8 == 0) | (u8 == 255)).reshape(n, -1).mean(1)
    # Haar (production) on ORIG and CENTERED
    with torch.no_grad():
        bands_o = [t.double().numpy() for t in wavelet.dwt(x32)]
        ll_c = wavelet.dwt(x32 - x32.mean(dim=(2, 3), keepdim=True))[0].double().numpy()
        hp = highpass.highpass(x32).double().numpy()
        s_rad = spectral.s_radial(x32).mean(1).numpy()
        s_ori = spectral.s_orient(x32).mean(1).numpy()
    for b, v in zip(BANDS, bands_o):
        pooled_stats(v, f'haar_{b}_', out)
        channel_stats(v, f'haar_{b}_', out)
    pooled_stats(ll_c, 'haar_LLc_', out)
    out['LL_std_centered'] = out['haar_LLc_std']
    e = {b: out[f'haar_{b}_energy_sum'] for b in BANDS}
    e_hf = e['LH'] + e['HL'] + e['HH']
    out['E_HF'] = e_hf
    out['log_E_HF'] = np.log10(e_hf + EPS)
    out['E_TOTAL_orig'] = e['LL'] + e_hf
    out['E_TOTAL_centered'] = out['haar_LLc_energy_sum'] + e_hf
    out['HF_ratio_orig'] = e_hf / (out['E_TOTAL_orig'] + EPS)
    out['HF_ratio_centered'] = e_hf / (out['E_TOTAL_centered'] + EPS)
    out['LL_ratio_orig'] = e['LL'] / (out['E_TOTAL_orig'] + EPS)
    out['DC_share_of_LL_orig'] = (mean_c ** 2).reshape(n, 3).sum(1) * (SIZE * SIZE) / (e['LL'] + EPS)   # DC energy = H*W*m^2 per channel (Parseval)
    out['LH_over_LHplusHL'] = e['LH'] / (e['LH'] + e['HL'] + EPS)
    out['HH_over_HF'] = e['HH'] / (e_hf + EPS)
    out['LHHL_over_HF'] = (e['LH'] + e['HL']) / (e_hf + EPS)
    for b in BANDS[1:]:
        out[f'{b}_over_HF'] = e[b] / (e_hf + EPS)
    out['haar_parseval_orig_rel_err'] = (out['E_TOTAL_orig'] - out['orig_energy_sum']) / out['orig_energy_sum']
    # high-pass
    pooled_stats(hp, 'hp_', out)
    channel_stats(hp, 'hp_', out, energy='mean')
    out['hp_energy_mean_square'] = (hp * hp).reshape(n, -1).mean(1)
    out['hp_energy_fraction'] = out['hp_energy_mean_square'] / ((xc * xc).reshape(n, -1).mean(1) + EPS)
    # Fourier
    fourier_features(xc, out, arrays, 'fft_', window=False)
    fourier_features(xc, out, arrays, 'fftw_', window=True)
    arrays['prod_s_radial'] = s_rad.astype(np.float32)
    arrays['prod_s_orient'] = s_ori.astype(np.float32)
    # wavelet bases: controlled periodization (float64) and production-compatible reflect (ptwt fp32)
    xc_t = torch.from_numpy(xc.astype(np.float32))
    tot_c = (xc * xc).reshape(n, -1).sum(1) + EPS
    for basis in BASES:
        coeffs = pywt.wavedec2(xc, basis, mode='periodization', level=3, axes=(-2, -1))
        ea = (coeffs[0] ** 2).reshape(n, -1).sum(1)
        total = ea.copy()
        lev = {}
        for j, det in enumerate(coeffs[1:]):          # coeffs[1] = level 3 ... coeffs[3] = level 1
            level = 3 - j
            el = [(d ** 2).reshape(n, -1).sum(1) for d in det]
            lev[level] = el
            total = total + sum(el)
        out[f'wb_{basis}_A3_frac'] = ea / (total + EPS)
        for level in (1, 2, 3):
            out[f'wb_{basis}_D{level}_frac'] = sum(lev[level]) / (total + EPS)
        for o, name in enumerate(('H', 'V', 'D')):
            out[f'wb_{basis}_D1{name}_frac'] = lev[1][o] / (total + EPS)
        out[f'wb_{basis}_period_parseval_rel_err'] = (total - tot_c) / tot_c
        with torch.no_grad():
            cr = ptwt.wavedec2(xc_t, pywt.Wavelet(basis), level=1, mode='reflect', axes=(-2, -1))
        e_app = (cr[0].double() ** 2).reshape(n, -1).sum(1).numpy()
        e_det = sum((t.double() ** 2).reshape(n, -1).sum(1).numpy() for t in cr[1])
        out[f'wb_{basis}_reflect_coef_energy_ratio'] = (e_app + e_det) / tot_c
        out[f'wb_{basis}_reflect_D1_frac'] = e_det / (e_app + e_det + EPS)
    return out, arrays


def probe_matrix(df, rep):
    """Representation R0..R8 feature matrix (protocol probes.representations) from the image feature table."""
    def ch(prefix, stats):
        cols = []
        for c in 'RGB':
            for s in stats:
                cols.append(f'{prefix}{c}_{s}')
        return cols
    band5 = ['energy', 'std', 'mean_abs', 'kurtosis', 'q99_abs']
    if rep == 'R0':
        cols = ch('rgb_', ['mean', 'std', 'skew', 'kurtosis', 'q99_minus_q01'])
    elif rep in ('R1', 'R2', 'R3', 'R4'):
        cols = ch(f'haar_{BANDS[int(rep[1]) - 1]}_', band5)
    elif rep == 'R5':
        cols = sum((ch(f'haar_{b}_', band5) for b in ('LH', 'HL', 'HH')), [])
    elif rep == 'R6':
        cols = sum((ch(f'haar_{b}_', band5) for b in BANDS), [])
    elif rep == 'R8':
        cols = ch('hp_', band5)
    elif rep == 'R7':
        return None
    else:
        raise KeyError(rep)
    m = df[cols].to_numpy(dtype=np.float64).copy()
    for j, c in enumerate(cols):
        if c.endswith('_energy'):
            m[:, j] = np.log10(m[:, j] + EPS)
    return m, cols
