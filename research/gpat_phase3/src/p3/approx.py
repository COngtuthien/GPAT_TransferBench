"""P3.08 artifact approximation + P3.09 gamma / HF-budget sensitivity (orthonormal Haar, exact box projection)."""
from __future__ import annotations

import itertools
import math

import numpy as np

from . import haar_ref
from .residuals import MAGNITUDES, constrained_approx, library

SLL = 0.05
MAIN_GAMMAS = (0.0, 0.02, 0.05, 0.10)
MAIN_ALPHAS = (0.02, 0.05, 0.10, 0.15)
EXT_ALPHAS = (0.25, 0.50, 1.00)
EXT_GAMMAS = (0.5, 1.0)
N_PIX = 3 * 256 * 256


def configs():
    out = []
    for g, a in itertools.product(MAIN_GAMMAS, MAIN_ALPHAS):
        out.append({'gamma': g, 'alpha': a, 'grid': 'MAIN_FROZEN_VALUES'})
    for g, a in itertools.product(MAIN_GAMMAS + EXT_GAMMAS, EXT_ALPHAS):
        out.append({'gamma': g, 'alpha': a, 'grid': 'EXPLORATORY_EXTENSION_NOT_A_PRODUCTION_VALUE'})
    for g, a in itertools.product(EXT_GAMMAS, MAIN_ALPHAS):
        out.append({'gamma': g, 'alpha': a, 'grid': 'EXPLORATORY_EXTENSION_NOT_A_PRODUCTION_VALUE'})
    return out


def theoretical_bounds(gamma, alpha):
    return {'linf_bound': (gamma * SLL + 3 * alpha) / 2, 'rmse_bound': math.sqrt((gamma * SLL) ** 2 + 3 * alpha ** 2) / 2,
            'block_mean_drift_bound': gamma * SLL / 2, 'block_mean_drift_bound_lsb': gamma * SLL / 2 * 127.5}


def coefficient_domain(log=lambda *a, **k: None):
    """Background-independent constrained approximation for every residual x magnitude x config."""
    rows = []
    lib = library()
    for item in lib:
        for m in MAGNITUDES:
            r = item['shape'] * m
            er = (r ** 2).sum()
            A = haar_ref.forward(r)[0]
            for cfg in configs():
                rhat, parts = constrained_approx(r, cfg['gamma'], cfg['alpha'])
                diff = rhat - r
                se = (diff ** 2).sum()
                rows.append({'residual_id': item['residual_id'], 'family': item['family'], 'magnitude_rms': m,
                             'scale': item.get('scale'), 'orientation': item.get('orientation'),
                             **cfg, **theoretical_bounds(cfg['gamma'], cfg['alpha']),
                             'E_r': er, 'LL_energy_fraction_of_r': parts['E_r_LL'] / er,
                             'squared_error': se, 'E_min_formula': parts['E_min_formula'],
                             'formula_abs_diff': abs(se - parts['E_min_formula']),
                             'relative_squared_error': se / er, 'residual_rmse': math.sqrt(se / N_PIX),
                             'max_pixel_deviation': float(np.abs(diff).max()),
                             'retained_energy_fraction': (rhat ** 2).sum() / er,
                             'LL_error': parts['E_LL_err'], 'HF_budget_error': parts['E_HF_budget_err'],
                             'frac_hf_coeffs_clipped': parts['frac_hf_coeffs_clipped'],
                             'rhat_linf': float(np.abs(rhat).max()), 'rhat_rmse': math.sqrt((rhat ** 2).mean()),
                             'rhat_block_mean_drift_max': float(np.abs(haar_ref.block_means(rhat)).max()),
                             'rhat_LL_abs_max': float(np.abs(haar_ref.forward(rhat)[0]).max()),
                             'r_LL_abs_max': float(np.abs(A).max())})
        log('residual_done', residual=item['residual_id'])
    return rows, lib


def teacher_uint8_np(x):
    """clip(round_half_even(255 * (x + 1) / 2), 0, 255) in float64 (= methods.gpat.teacher_preprocess.teacher_uint8)."""
    return np.clip(np.round((x + 1.0) * 0.5 * 255.0), 0.0, 255.0)


def stage_metrics(xs, xt, xnat, r_star, ll_t, bm_t):
    """Reference (slow) implementation kept for the equivalence test; see stage_metrics_fast."""
    B = xs.shape[0]
    real = xs - xt
    err = real - r_star
    er = (r_star ** 2).sum()
    ll_s = haar_ref.forward(xs)[0]
    dll = ll_s - ll_t
    bm = haar_ref.block_means(xs) - bm_t
    rmse_t = np.sqrt((real ** 2).reshape(B, -1).mean(1))
    with np.errstate(divide='ignore'):
        psnr = np.where(rmse_t > 0, 20 * np.log10(2.0 / np.maximum(rmse_t, 1e-300)), np.inf)
    dn = xs - xnat
    with np.errstate(divide='ignore', invalid='ignore'):
        rel = np.where(er > 0, (err ** 2).reshape(B, -1).sum(1) / er, np.nan)
    return {'rel_err_vs_r_star': rel,
            'LL_coef_err_max': np.abs(dll).reshape(B, -1).max(1),
            'LL_coef_err_rms': np.sqrt((dll ** 2).reshape(B, -1).mean(1)),
            'LL_rel_err': np.sqrt((dll ** 2).reshape(B, -1).sum(1) / (ll_t ** 2).reshape(B, -1).sum(1)),
            'block_mean_drift_max': np.abs(bm).reshape(B, -1).max(1),
            'block_mean_drift_mean_abs': np.abs(bm).reshape(B, -1).mean(1),
            'pixel_rmse_vs_target': rmse_t, 'psnr_vs_target_db': psnr,
            'max_pixel_vs_target': np.abs(real).reshape(B, -1).max(1),
            'pixel_rmse_vs_native': np.sqrt((dn ** 2).reshape(B, -1).mean(1)),
            'max_pixel_vs_native': np.abs(dn).reshape(B, -1).max(1),
            'frac_modified_vs_native': (dn != 0).reshape(B, -1).mean(1),
            'out_of_range_frac': ((xs < -1) | (xs > 1)).reshape(B, -1).mean(1)}


def stage_metrics_fast(D, rhat, r_star, ll_t_norm2, oor, frac_mod):
    """Same metrics from D = x_stage - x_t (orthonormal Haar: LL(D) = 2 * blockmean(D)); rhat = native residual."""
    B = D.shape[0]
    bm = haar_ref.block_means(D)
    abm = np.abs(bm).reshape(B, -1)
    err = D - r_star
    er = (r_star ** 2).sum()
    msq = (D * D).reshape(B, -1).mean(1)
    rmse_t = np.sqrt(msq)
    with np.errstate(divide='ignore', invalid='ignore'):
        psnr = np.where(rmse_t > 0, 20 * np.log10(2.0 / np.maximum(rmse_t, 1e-300)), np.inf)
        rel = np.where(er > 0, (err * err).reshape(B, -1).sum(1) / er, np.nan)
    dn = D - rhat
    bm2 = (bm * bm).reshape(B, -1)
    return {'rel_err_vs_r_star': rel, 'LL_coef_err_max': 2 * abm.max(1), 'LL_coef_err_rms': 2 * np.sqrt(bm2.mean(1)),
            'LL_rel_err': np.sqrt(4 * bm2.sum(1) / ll_t_norm2), 'block_mean_drift_max': abm.max(1),
            'block_mean_drift_mean_abs': abm.mean(1), 'pixel_rmse_vs_target': rmse_t, 'psnr_vs_target_db': psnr,
            'max_pixel_vs_target': np.abs(D).reshape(B, -1).max(1),
            'pixel_rmse_vs_native': np.sqrt((dn * dn).reshape(B, -1).mean(1)), 'max_pixel_vs_native': np.abs(dn).reshape(B, -1).max(1),
            'frac_modified_vs_native': frac_mod, 'out_of_range_frac': oor}


def background_stage(X, rhat, r_star, ll_t_norm2=None):
    """All export stages for one (residual, config) on background batch X [B,3,256,256] float64 in [-1, 1]."""
    B = X.shape[0]
    if ll_t_norm2 is None:
        ll_t_norm2 = 4 * (haar_ref.block_means(X) ** 2).reshape(B, -1).sum(1)
    native = X + rhat
    oor_n = ((native < -1) | (native > 1)).reshape(B, -1).mean(1)
    out = {'native_float': stage_metrics_fast(np.broadcast_to(rhat, X.shape), rhat, r_star, ll_t_norm2, oor_n, np.zeros(B))}
    clipped = np.clip(native, -1.0, 1.0)
    out['clipped'] = stage_metrics_fast(clipped - X, rhat, r_star, ll_t_norm2, np.zeros(B), oor_n.copy())
    out['clipped']['frac_clipped'] = oor_n.copy()
    dec = teacher_uint8_np(native) / 127.5 - 1.0
    out['uint8_decoded'] = stage_metrics_fast(dec - X, rhat, r_star, ll_t_norm2, np.zeros(B), (dec != native).reshape(B, -1).mean(1))
    return out
