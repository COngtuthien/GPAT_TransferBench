"""P3.08 controlled residual library (generic signal-processing fixtures; not attack-optimised)."""
from __future__ import annotations

import numpy as np

H = W = 256
PERIODS = (2, 4, 8, 16, 32)
NOISE_SEEDS = (42, 1337, 2026)
MAGNITUDES = (0.01, 0.03, 0.10, 0.30)


def _grid():
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing='ij')
    return yy, xx


def _gauss_filter_wrap(img, sigma):
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    g = np.exp(-2 * (np.pi ** 2) * (sigma ** 2) * (fx ** 2 + fy ** 2))
    return np.real(np.fft.ifft2(np.fft.fft2(img) * g))


def _rgb(p):
    return np.broadcast_to(p, (3, H, W)).copy()


def library():
    """Unit-RMS residual shapes [3, H, W] with metadata. Magnitude scaling is applied by the caller."""
    yy, xx = _grid()
    cy, cx = (H - 1) / 2, (W - 1) / 2
    d2 = (yy - cy) ** 2 + (xx - cx) ** 2
    items = []

    def add(name, family, arr, **meta):
        arr = np.asarray(arr, np.float64)
        rms = np.sqrt((arr ** 2).mean())
        items.append({'residual_id': name, 'family': family, 'shape': arr / rms, **meta})

    add('constant_offset', 'constant_offset', _rgb(np.ones((H, W))), scale='DC', orientation='none')
    add('color_cast', 'color_cast', np.stack([np.full((H, W), v) for v in (1.0, -0.5, -0.5)]), scale='DC', orientation='none')
    add('linear_gradient_h', 'linear_gradient', _rgb(2 * xx / (W - 1) - 1), scale='global', orientation='along_x')
    add('linear_gradient_v', 'linear_gradient', _rgb(2 * yy / (H - 1) - 1), scale='global', orientation='along_y')
    add('gaussian_blob_lowfreq', 'gaussian_blob_lowfreq', _rgb(np.exp(-d2 / (2 * 64.0 ** 2))), scale='sigma64', orientation='isotropic')
    for p in PERIODS:
        add(f'oscillation_h_P{p}', 'oscillation_h', _rgb(np.cos(2 * np.pi * yy / p)), scale=f'P{p}', orientation='horizontal_stripes', period=p)
        add(f'oscillation_v_P{p}', 'oscillation_v', _rgb(np.cos(2 * np.pi * xx / p)), scale=f'P{p}', orientation='vertical_stripes', period=p)
        add(f'oscillation_diag_P{p}', 'oscillation_diag', _rgb(np.cos(2 * np.pi * (xx + yy) / p)), scale=f'P{p}', orientation='diagonal', period=p)
    add('checkerboard', 'checkerboard', _rgb((-1.0) ** (xx + yy)), scale='P2', orientation='diagonal_nyquist', period=2)
    gab = np.exp(-d2 / (2 * 16.0 ** 2)) * np.cos(2 * np.pi * xx / 4)
    add('gabor_local', 'gabor_local', _rgb(gab - gab.mean()), scale='sigma16_P4', orientation='vertical_stripes')
    g4 = np.exp(-d2 / (2 * 4.0 ** 2)) / (2 * np.pi * 16)
    g8 = np.exp(-d2 / (2 * 8.0 ** 2)) / (2 * np.pi * 64)
    add('dog_local', 'dog_local', _rgb(g4 - g8), scale='sigma4_8', orientation='isotropic')
    add('beat_pattern', 'beat_pattern', _rgb(np.cos(2 * np.pi * xx / 3.7) * np.cos(2 * np.pi * yy / 4.3)), scale='P3.7xP4.3', orientation='mixed')
    gh = 2 * xx / (W - 1) - 1
    ch = (-1.0) ** (xx + yy)
    add('mixed_gradient_checker', 'mixed_gradient_checker', _rgb(0.5 * gh / np.sqrt((gh ** 2).mean()) + 0.5 * ch), scale='global+P2', orientation='mixed')
    for s in NOISE_SEEDS:
        rng = np.random.default_rng(s)
        wn = rng.normal(0, 1, (3, H, W))
        add(f'white_noise_s{s}', 'white_noise', wn, scale='white', orientation='isotropic', seed=s)
        lp = np.stack([_gauss_filter_wrap(c, 2.0) for c in wn])
        add(f'lowpass_noise_s{s}', 'lowpass_noise', lp, scale='sigma2_lowpass', orientation='isotropic', seed=s)
        add(f'highpass_noise_s{s}', 'highpass_noise', wn - lp, scale='sigma2_highpass', orientation='isotropic', seed=s)
        fy = np.fft.fftfreq(H)[:, None]
        fx = np.fft.fftfreq(W)[None, :]
        rad = np.sqrt(fx ** 2 + fy ** 2)
        amp = np.where(rad > 0, 1.0 / np.maximum(rad, 1e-12), 0.0)
        pk = np.stack([np.real(np.fft.ifft2(np.fft.fft2(c) * amp)) for c in wn])
        add(f'pink_noise_s{s}', 'pink_noise', pk, scale='1/f', orientation='isotropic', seed=s)
    return items


def haar_coeffs(r):
    """Orthonormal Haar (reference formulas) of [..., H, W] -> (A, R, C, D)."""
    from .haar_ref import forward
    return forward(r)


def constrained_approx(r, gamma, alpha, sll=0.05):
    """Exact L2 projection of residual r onto the closure of the gamma/alpha reachable set (orthonormal Haar)."""
    from .haar_ref import forward, inverse
    A, R, C, D = forward(r)
    bl = gamma * sll
    Ah = np.clip(A, -bl, bl)
    Rh, Ch, Dh = (np.clip(t, -alpha, alpha) for t in (R, C, D))
    rhat = inverse(Ah, Rh, Ch, Dh)
    e_ll = ((A - Ah) ** 2).sum()
    e_hf = sum(((t - th) ** 2).sum() for t, th in ((R, Rh), (C, Ch), (D, Dh)))
    e_min_formula = (np.maximum(np.abs(A) - bl, 0) ** 2).sum() + sum((np.maximum(np.abs(t) - alpha, 0) ** 2).sum() for t in (R, C, D))
    return rhat, {'E_LL_err': e_ll, 'E_HF_budget_err': e_hf, 'E_min_formula': e_min_formula,
                  'E_r_LL': (A ** 2).sum(), 'E_r_HF': sum((t ** 2).sum() for t in (R, C, D)),
                  'frac_hf_coeffs_clipped': float(np.mean(np.concatenate([(np.abs(t) > alpha).ravel() for t in (R, C, D)])))}
