"""P3.05 wavelet basis comparison and P3.06 decomposition level analysis (exploratory; production Haar unchanged)."""
from __future__ import annotations

import math
import time

import numpy as np

BASES = ('haar', 'db2', 'db4', 'sym4', 'coif1')
LEVELS = (1, 2, 3)
N = 256


def properties():
    import pywt
    rows = []
    for b in BASES:
        w = pywt.Wavelet(b)
        for level in LEVELS:
            for mode in ('periodization', 'reflect'):
                n = N
                shapes = []
                count = 0
                for _ in range(level):
                    n = pywt.dwt_coeff_len(n, w.dec_len, mode)
                    shapes.append(n)
                    count += 3 * n * n
                count += n * n
                rows.append({'basis': b, 'family': w.family_name, 'filter_length': w.dec_len, 'orthogonal': w.orthogonal,
                             'biorthogonal': w.biorthogonal, 'symmetry': w.symmetry,
                             'vanishing_moments_psi': w.vanishing_moments_psi, 'vanishing_moments_phi': w.vanishing_moments_phi,
                             'level': level, 'mode': mode, 'detail_sizes_per_level': 'x'.join(str(s) for s in shapes),
                             'final_approx_size': n, 'coef_count_per_channel': count,
                             'redundancy_ratio': count / (N * N),
                             'coef_bytes_fp32_per_rgb_image': 4 * 3 * count})
    return rows


def _wavedec(x, b, level, mode='periodization'):
    import pywt
    return pywt.wavedec2(x, b, mode=mode, level=level, axes=(-2, -1))


def _waverec(c, b, mode='periodization'):
    import pywt
    return pywt.waverec2(c, b, mode=mode, axes=(-2, -1))


def reconstruction_and_runtime(X, threads=8):
    """X [B,3,256,256] float64 backgrounds. ptwt reflect fp32 (production-compatible) + pywt float64 modes."""
    import ptwt
    import pywt
    import torch
    torch.set_num_threads(threads)
    rows = []
    xt = torch.from_numpy(X.astype(np.float32))
    e_img = (X ** 2).reshape(len(X), -1).sum(1)
    for b in BASES:
        w = pywt.Wavelet(b)
        for level in LEVELS:
            rec_t = []
            for rep in range(5):
                t0 = time.perf_counter()
                c = ptwt.wavedec2(xt, w, level=level, mode='reflect', axes=(-2, -1))
                t1 = time.perf_counter()
                r = ptwt.waverec2(c, w, axes=(-2, -1))
                t2 = time.perf_counter()
                rec_t.append((t1 - t0, t2 - t1))
            r = r[..., :N, :N].double().numpy()
            e_coef = sum((t.double() ** 2).reshape(len(X), -1).sum(1).numpy() if isinstance(t, torch.Tensor) else
                         sum((u.double() ** 2).reshape(len(X), -1).sum(1).numpy() for u in t) for t in c)
            row = {'basis': b, 'level': level, 'ptwt_reflect_fp32_recon_max_abs': float(np.abs(r - X).max()),
                   'ptwt_reflect_fp32_recon_rmse': float(np.sqrt(((r - X) ** 2).mean())),
                   'ptwt_reflect_coef_energy_ratio_mean': float((e_coef / e_img).mean()),
                   'ptwt_reflect_coef_energy_ratio_min': float((e_coef / e_img).min()),
                   'ptwt_reflect_coef_energy_ratio_max': float((e_coef / e_img).max()),
                   'runtime_fwd_ms_per_image_median': 1000 * float(np.median([a for a, _ in rec_t])) / len(X),
                   'runtime_inv_ms_per_image_median': 1000 * float(np.median([bb for _, bb in rec_t])) / len(X),
                   'runtime_threads': threads, 'runtime_batch': len(X)}
            for mode in ('periodization', 'reflect', 'zero'):
                c = _wavedec(X, b, level, mode)
                rr = _waverec(c, b, mode)[..., :N, :N]
                ec = (c[0] ** 2).reshape(len(X), -1).sum(1) + sum(sum((d ** 2).reshape(len(X), -1).sum(1) for d in det) for det in c[1:])
                row[f'pywt_{mode}_f64_recon_max_abs'] = float(np.abs(rr - X).max())
                row[f'pywt_{mode}_coef_energy_ratio_mean'] = float((ec / e_img).mean())
            rows.append(row)
    return rows


def level_energies(x, b, level, mode='periodization'):
    c = _wavedec(x, b, level, mode)
    B = x.shape[0]
    out = {'A': (c[0] ** 2).reshape(B, -1).sum(1)}
    for j, det in enumerate(c[1:]):
        lv = level - j
        for o, name in enumerate('HVD'):
            out[f'D{lv}{name}'] = (det[o] ** 2).reshape(B, -1).sum(1)
    return out


def shift_sensitivity(X):
    """Controlled circular shifts (periodization) and production-compatible crop shifts (ptwt reflect)."""
    import ptwt
    import pywt
    import torch
    rows = []
    Xc = X - X.mean(axis=(2, 3), keepdims=True)
    shifts = {'dx1': (0, 1), 'dy1': (1, 0), 'dxy1': (1, 1)}
    for b in BASES:
        base = level_energies(Xc, b, 3)
        for sname, (sy, sx) in shifts.items():
            sh = level_energies(np.roll(Xc, (sy, sx), axis=(2, 3)), b, 3)
            for lv in LEVELS:
                e0 = sum(base[f'D{lv}{o}'] for o in 'HVD')
                e1 = sum(sh[f'D{lv}{o}'] for o in 'HVD')
                rel = np.abs(e1 - e0) / (e0 + 1e-12)
                orient = {o: np.abs(sh[f'D{lv}{o}'] - base[f'D{lv}{o}']) / (base[f'D{lv}{o}'] + 1e-12) for o in 'HVD'}
                rows.append({'basis': b, 'level': lv, 'shift': sname, 'mode': 'periodization_circular_controlled',
                             'rel_change_detail_energy_mean': float(rel.mean()), 'rel_change_detail_energy_sd': float(rel.std(ddof=1)),
                             'rel_change_detail_energy_p95': float(np.quantile(rel, 0.95)),
                             **{f'rel_change_{o}_mean': float(v.mean()) for o, v in orient.items()}})
        w = pywt.Wavelet(b)
        crop0 = torch.from_numpy(Xc[:, :, 0:248, 0:248].astype(np.float32))
        c0 = ptwt.wavedec2(crop0, w, level=1, mode='reflect', axes=(-2, -1))
        e0 = sum((t.double() ** 2).reshape(len(X), -1).sum(1).numpy() for t in c0[1])
        for sname, (sy, sx) in shifts.items():
            crop = torch.from_numpy(Xc[:, :, sy:sy + 248, sx:sx + 248].astype(np.float32))
            c1 = ptwt.wavedec2(crop, w, level=1, mode='reflect', axes=(-2, -1))
            e1 = sum((t.double() ** 2).reshape(len(X), -1).sum(1).numpy() for t in c1[1])
            rel = np.abs(e1 - e0) / (e0 + 1e-12)
            rows.append({'basis': b, 'level': 1, 'shift': sname, 'mode': 'ptwt_reflect_crop248_production_compatible',
                         'rel_change_detail_energy_mean': float(rel.mean()), 'rel_change_detail_energy_sd': float(rel.std(ddof=1)),
                         'rel_change_detail_energy_p95': float(np.quantile(rel, 0.95))})
    return rows


def boundary_sensitivity(X):
    import pywt
    rows = []
    Xc = X - X.mean(axis=(2, 3), keepdims=True)
    for b in BASES:
        w = pywt.Wavelet(b)
        e = {}
        for mode in ('periodization', 'reflect', 'zero', 'symmetric'):
            c = _wavedec(Xc, b, 1, mode)
            e[mode] = sum((d ** 2).reshape(len(X), -1).sum(1) for d in c[1])
            if mode == 'reflect':
                m = int(math.ceil((w.dec_len - 1) / 2))
                dets = c[1]
                interior = sum((d[..., m:d.shape[-2] - m, m:d.shape[-1] - m] ** 2).reshape(len(X), -1).sum(1) for d in dets)
                frac_border = 1 - interior / (e[mode] + 1e-12)
                n_c = dets[0].shape[-1]
                geom_frac = 1 - ((n_c - 2 * m) / n_c) ** 2
        rows.append({'basis': b, 'boundary_margin_coeffs': m, 'detail_size_reflect': n_c,
                     'reflect_border_coeff_fraction_geometric': geom_frac,
                     'reflect_border_detail_energy_fraction_mean': float(frac_border.mean()),
                     **{f'D1_energy_rel_diff_{mode}_vs_periodization_mean': float((np.abs(e[mode] - e['periodization']) / e['periodization']).mean())
                        for mode in ('reflect', 'zero', 'symmetric')}})
    return rows


def synthesis_abs_sums(b, level, n=64):
    """Per-pixel sum over all detail coefficients of |synthesis atom| (periodization, n x n), and the same for
    2x2 block-mean-filtered atoms; translation invariance makes the maxima valid for 256 x 256."""
    import pywt
    zero = _wavedec(np.zeros((n, n)), b, level)
    abs_sum = np.zeros((n, n))
    blk_sum = np.zeros((n // 2, n // 2))
    count = 0
    for j in range(1, level + 1):
        for o in range(3):
            shape = zero[j][o].shape
            for idx in np.ndindex(shape):
                c = [zero[0]] + [tuple(np.zeros_like(d) for d in det) for det in zero[1:]]
                det = list(c[j])
                det[o] = np.zeros(shape)
                det[o][idx] = 1.0
                c[j] = tuple(det)
                atom = pywt.waverec2(c, b, mode='periodization')
                abs_sum += np.abs(atom)
                bm = (atom[0::2, 0::2] + atom[0::2, 1::2] + atom[1::2, 0::2] + atom[1::2, 1::2]) / 4
                blk_sum += np.abs(bm)
                count += 1
    return float(abs_sum.max()), float(blk_sum.max()), count


def projection_error_library(lib, alpha=0.15):
    """Unreachable energy with the final approximation locked (gamma = 0), per basis x level (periodization)."""
    rows = []
    for item in lib:
        r = item['shape']
        er = (r ** 2).sum()
        for b in BASES:
            prev = None
            for level in LEVELS:
                c = _wavedec(r, b, level)
                ea = (c[0] ** 2).sum()
                # box-constrained details (exact projection under orthonormal periodization)
                e_box = ea + sum(sum((np.maximum(np.abs(d) - alpha, 0) ** 2).sum() for d in det) for det in c[1:])
                rows.append({'residual_id': item['residual_id'], 'family': item['family'], 'basis': b, 'level': level,
                             'unreachable_fraction_unbounded': ea / er, 'rel_error_box_alpha0.15_unit_rms': e_box / er,
                             'monotone_vs_previous_level': (prev is None) or (ea / er <= prev + 1e-12)})
                prev = ea / er
    return rows


def haar_nesting_check(seed=42):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, (3, 256, 256))
    out = []
    for l1, l2 in ((1, 2), (2, 3), (1, 3)):
        c2 = _wavedec(x, 'haar', l2)
        p2 = _waverec([c2[0]] + [tuple(np.zeros_like(d) for d in det) for det in c2[1:]], 'haar')
        c1 = _wavedec(p2, 'haar', l1)
        p12 = _waverec([c1[0]] + [tuple(np.zeros_like(d) for d in det) for det in c1[1:]], 'haar')
        out.append({'check': f'P_A{l1}(P_A{l2} x) == P_A{l2} x', 'max_abs': float(np.abs(p12 - p2).max()),
                    'status': 'PASS' if np.abs(p12 - p2).max() < 1e-10 else 'FAIL'})
        # block-constancy of the locked component
        bs = 2 ** l2
        blk = p2.reshape(3, 256 // bs, bs, 256 // bs, bs)
        out.append({'check': f'P_A{l2} x constant on {bs}x{bs} blocks', 'max_abs': float(np.abs(blk - blk.mean(axis=(2, 4), keepdims=True)).max()),
                    'status': 'PASS' if np.abs(blk - blk.mean(axis=(2, 4), keepdims=True)).max() < 1e-10 else 'FAIL'})
    return out
