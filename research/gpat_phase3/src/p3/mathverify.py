"""P3.01 mathematical verification of the production Haar / composition operators (synthetic tensors only)."""
from __future__ import annotations

import math

import numpy as np

from . import haar_ref

SEEDS = (42, 1337, 2026)
SHAPE = (4, 3, 256, 256)
ALPHA = 0.15
SLL = 0.05
GAMMAS = (0.0, 0.02, 0.05, 0.10)


def fixtures(seed):
    rng = np.random.default_rng(seed)
    n, c, h, w = SHAPE
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    out = {}
    out['constant'] = np.stack([np.full((c, h, w), v) for v in rng.uniform(-1, 1, n)])
    out['uniform_random'] = rng.uniform(-1, 1, SHAPE)
    out['gaussian_random'] = np.clip(rng.normal(0, 0.5, SHAPE), -1, 1)
    per = [2, 3, 4, 8]
    out['horizontal_stripes'] = np.stack([np.broadcast_to(np.where((yy // max(p // 2, 1)) % 2 == 0, 1.0, -1.0) * 0.8, (c, h, w))
                                          for p in per])
    out['vertical_stripes'] = np.stack([np.broadcast_to(np.where((xx // max(p // 2, 1)) % 2 == 0, 1.0, -1.0) * 0.8, (c, h, w))
                                        for p in per])
    out['checkerboard'] = np.stack([np.broadcast_to(((-1.0) ** (yy + xx)) * a, (c, h, w)) for a in (1.0, 0.5, 0.25, 0.1)])
    out['smooth_gradient'] = np.stack([np.broadcast_to((ax * (xx / (w - 1)) + ay * (yy / (h - 1))) - (ax + ay) / 2, (c, h, w))
                                       for ax, ay in rng.uniform(-1, 1, (n, 2))])
    imp = np.zeros(SHAPE)
    pos = [(0, 0), (h - 1, w - 1), (0, w - 1), (h // 2 + 1, w // 2)]
    for i, (py, px) in enumerate(pos):
        imp[i, :, py, px] = 1.0 if i % 2 == 0 else -1.0
    out['impulse'] = imp
    be = rng.choice([-1.0, 1.0], SHAPE)
    be[1] = -1.0
    be[1, :, 0, :] = be[1, :, -1, :] = be[1, :, :, 0] = be[1, :, :, -1] = 1.0
    be[2] = 1.0
    be[3] = np.nextafter(np.float32(1.0), np.float32(0)) * be[3]
    out['boundary_extremes'] = be
    return {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in out.items()}


def band_mapping(prod):
    """Identify production LL/LH/HL/HH against the independent reference (A, R, C, D) incl. sign."""
    import torch
    rng = np.random.default_rng(42)
    x = rng.uniform(-1, 1, (2, 3, 16, 16))
    pb = [t.double().numpy() for t in prod['wavelet'].dwt(torch.from_numpy(x).float())]
    rb = haar_ref.forward(x.astype(np.float32).astype(np.float64))
    names = ('A', 'R', 'C', 'D')
    mapping = {}
    for pname, p in zip(('LL', 'LH', 'HL', 'HH'), pb):
        best = None
        for rname, r in zip(names, rb):
            for sgn in (1.0, -1.0):
                err = float(np.abs(p - sgn * r).max())
                if best is None or err < best[2]:
                    best = (rname, sgn, err)
        mapping[pname] = {'reference_band': best[0], 'sign': best[1], 'max_abs_err': best[2]}
    return mapping


def run(prod, log=lambda *a, **k: None):
    import torch
    wavelet, comp = prod['wavelet'], prod['composition']
    rows = []

    def add(check, fixture, seed, metric, value, bound, cmp, assumption='', note=''):
        if cmp == '<=':
            ok = value <= bound
        elif cmp == '<':
            ok = value < bound
        elif cmp == '==':
            ok = value == bound
        elif cmp == 'info':
            ok = True
        else:
            raise KeyError(cmp)
        rows.append({'check_id': check, 'fixture': fixture, 'seed': seed, 'metric': metric, 'value': float(value),
                     'bound_or_tolerance': float(bound) if bound is not None else np.nan, 'comparison': cmp,
                     'status': 'PASS' if ok else 'FAIL', 'assumption': assumption, 'note': note})
    mapping = band_mapping(prod)
    for b, m in mapping.items():
        add('M01_band_mapping', 'uniform_random_16px', 42, f'{b}_vs_ref_{m["reference_band"]}_sign{int(m["sign"])}_max_abs',
            m['max_abs_err'], 1e-6, '<', 'production fp32 vs reference float64 on fp32-representable input')
    # D11 reproduction (frozen recipe: uniform[-1,1], [100,3,256,256], cpu generator seed 42, fp32, max_abs < 1e-5)
    g = torch.Generator().manual_seed(42)
    xd = torch.rand((100, 3, 256, 256), generator=g) * 2 - 1
    rec = wavelet.idwt(*wavelet.dwt(xd))
    add('M02_D11_reproduction', 'uniform[-1,1] [100,3,256,256]', 42, 'max_abs_recon_err', float((rec - xd).abs().max()),
        1e-5, '<', 'A10 D11 frozen tolerance; generator recipe torch.rand*2-1 with torch.Generator().manual_seed(42)')
    del xd, rec
    for seed in SEEDS:
        fx = fixtures(seed)
        rng = np.random.default_rng(seed + 7)
        for name, x64 in fx.items():
            x = torch.from_numpy(x64).float()
            bands = wavelet.dwt(x)
            rec = wavelet.idwt(*bands).double().numpy()
            xr = x.double().numpy()
            err = rec - xr
            add('M03_reconstruction', name, seed, 'max_abs', np.abs(err).max(), 1e-5, '<', 'D11 tolerance applied to every fixture')
            add('M03_reconstruction', name, seed, 'mean_abs', np.abs(err).mean(), 1e-5, '<', 'D11 tolerance')
            add('M03_reconstruction', name, seed, 'rmse', np.sqrt((err ** 2).mean()), 1e-5, '<', 'D11 tolerance')
            # reference float64 reconstruction (exactness of the transform itself)
            rr = haar_ref.inverse(*haar_ref.forward(xr))
            add('M03_reconstruction_ref64', name, seed, 'max_abs', np.abs(rr - xr).max(), 1e-12, '<', 'float64 reference')
            # Parseval for the production fp32 transform
            e_img = (xr ** 2).sum()
            e_coef = sum((t.double() ** 2).sum().item() for t in bands)
            add('M04_parseval', name, seed, 'rel_err', abs(e_coef - e_img) / max(e_img, 1e-30), 1e-5, '<',
                'orthonormal Haar, even size: ||x||^2 = sum of coefficient energies')
            # composition with random logits, every gamma
            raw = torch.from_numpy(rng.normal(0, 2, (x.shape[0], 13, 128, 128))).float()
            for gamma in GAMMAS:
                out = comp.generate(raw, bands, x, scale_hf=ALPHA, gamma=gamma)
                xh = out['x_hat'].double().numpy()
                ll_exact = torch.equal(out['LL_syn'], bands[0]) if gamma == 0.0 else None
                if gamma == 0.0:
                    add('M05_LL_invariance_internal', name, seed, 'LL_syn_equals_LL_t_exact', float(ll_exact), 1.0, '==',
                        'gamma = 0: LL_t + 0 * delta_LL is exact in IEEE arithmetic for finite delta')
                    ll_re = wavelet.dwt(out['x_hat'])[0]
                    add('M05_LL_invariance_redwt', name, seed, 'max_abs_LL(redwt(x_hat)) - LL_t',
                        float((ll_re - bands[0]).abs().max()), 1e-5, '<', 'fp32 re-analysis; tolerance = D11')
                    # float64 reference of the same composition (exactness)
                    d = {k: v.double().numpy() for k, v in out.items() if k.startswith('delta_') or k == 'M'}
                    A, R, C, D = haar_ref.forward(xr)
                    pm = {mm['reference_band']: (b, mm['sign']) for b, mm in mapping.items()}
                    syn = {}
                    for rb, t in zip(('A', 'R', 'C', 'D'), (A, R, C, D)):
                        b, sgn = pm[rb]
                        if b == 'LL':
                            syn[rb] = t
                        else:
                            syn[rb] = t + sgn * d['M'] * d['delta_' + b]
                    x64h = haar_ref.inverse(syn['A'], syn['R'], syn['C'], syn['D'])
                    add('M05_LL_invariance_ref64', name, seed, 'max_abs_LL(ref(x_hat)) - LL_t',
                        float(np.abs(haar_ref.forward(x64h)[0] - A).max()), 1e-12, '<', 'float64 reference composition')
                    add('M10_prod_vs_ref64_xhat', name, seed, 'max_abs', float(np.abs(x64h - xh).max()), 1e-5, '<',
                        'production fp32 x_hat vs float64 reference composition')
                bm = haar_ref.block_means(xh) - haar_ref.block_means(xr)
                bound_mean = gamma * SLL / 2
                add('M06_block_mean_drift', name, seed, f'gamma={gamma} max_abs', np.abs(bm).max(), bound_mean + 1e-6, '<=',
                    'orthonormal Haar: detail atoms are zero-mean on each aligned 2x2 block; bound gamma*0.05/2 (+1e-6 fp32 slack)')
                add('M06_block_mean_drift', name, seed, f'gamma={gamma} mean_abs', np.abs(bm).mean(), bound_mean + 1e-6, '<=', '')
                r = xh - xr
                e_res = (r ** 2).sum()
                md = sum(((out['M'].double() * out['delta_' + b].double()) ** 2).sum().item() for b in ('LH', 'HL', 'HH'))
                md += (gamma ** 2) * (out['delta_LL'].double() ** 2).sum().item()
                add('M07_residual_energy', name, seed, f'gamma={gamma} rel_err', abs(e_res - md) / max(md, 1e-30), 1e-4, '<',
                    '||x_hat - x_t||^2 = gamma^2||dLL||^2 + sum ||M dXX||^2 (orthonormal); fp32 tolerance 1e-4 relative')
                linf_b = (gamma * SLL + 3 * ALPHA) / 2
                rmse_b = math.sqrt((gamma * SLL) ** 2 + 3 * ALPHA ** 2) / 2
                add('M08_bounds_random', name, seed, f'gamma={gamma} linf', np.abs(r).max(), linf_b + 1e-6, '<=', 'random logits')
                add('M08_bounds_random', name, seed, f'gamma={gamma} rmse', np.sqrt((r ** 2).mean()), rmse_b + 1e-6, '<=', 'random logits')
    # saturated stress cases approaching the bounds
    x = torch.from_numpy(fixtures(42)['uniform_random']).float()
    bands = wavelet.dwt(x)
    for gamma in GAMMAS:
        for mode in ('all_positive', 'random_sign'):
            rng = np.random.default_rng(1337)
            raw = np.full((x.shape[0], 13, 128, 128), 20.0)
            if mode == 'random_sign':
                raw[:, :12] *= rng.choice([-1.0, 1.0], (x.shape[0], 12, 128, 128))
            raw = torch.from_numpy(raw).float()
            out = comp.generate(raw, bands, x, scale_hf=ALPHA, gamma=gamma)
            r = (out['x_hat'].double() - x.double()).numpy()
            linf_b = (gamma * SLL + 3 * ALPHA) / 2
            rmse_b = math.sqrt((gamma * SLL) ** 2 + 3 * ALPHA ** 2) / 2
            add('M09_bounds_stress', mode, 1337, f'gamma={gamma} linf', np.abs(r).max(), linf_b + 1e-6, '<=',
                'saturated logits (tanh(20) = sigmoid(20) = 1 in fp32): bound attained', note=f'bound {linf_b:.10f}')
            add('M09_bounds_stress', mode, 1337, f'gamma={gamma} linf_attainment_ratio', np.abs(r).max() / linf_b, 1.0, 'info', '')
            add('M09_bounds_stress', mode, 1337, f'gamma={gamma} rmse', np.sqrt((r ** 2).mean()), rmse_b + 1e-6, '<=', '',
                note=f'bound {rmse_b:.10f}')
            add('M09_bounds_stress', mode, 1337, f'gamma={gamma} rmse_attainment_ratio', np.sqrt((r ** 2).mean()) / rmse_b, 1.0, 'info', '')
            bm = haar_ref.block_means(out['x_hat'].double().numpy()) - haar_ref.block_means(x.double().numpy())
            add('M09_bounds_stress', mode, 1337, f'gamma={gamma} block_mean_drift_max', np.abs(bm).max(), gamma * SLL / 2 + 1e-6, '<=',
                '', note=f'bound {gamma * SLL / 2:.6f} (8-bit {gamma * SLL / 2 * 127.5:.5f} LSB)')
    rows.extend(autograd_checks(prod))
    rows.extend(highpass_checks(prod))
    return rows, mapping


def autograd_checks(prod):
    import torch
    wavelet, comp = prod['wavelet'], prod['composition']
    rows = []
    rng = np.random.default_rng(2026)
    x = torch.from_numpy(rng.uniform(-1, 1, (2, 3, 256, 256))).float().requires_grad_(True)
    y = torch.from_numpy(rng.uniform(-1, 1, (2, 3, 256, 256))).float()
    raw0 = torch.from_numpy(rng.normal(0, 1, (2, 13, 128, 128))).float()
    v = torch.from_numpy(rng.normal(0, 1, raw0.shape)).float()
    for gamma in GAMMAS:
        raw = raw0.clone().requires_grad_(True)
        out = comp.generate(raw, wavelet.dwt(x), x, scale_hf=ALPHA, gamma=gamma)
        loss = ((out['x_hat'] - y) ** 2).mean()
        gr, gx = torch.autograd.grad(loss, (raw, x))
        ll = gr[:, 0:3].abs().max().item()
        hf = gr[:, 3:12].abs().max().item()
        mk = gr[:, 12:13].abs().max().item()

        def row(metric, value, bound, cmp, assumption=''):
            ok = {'==': value == bound, '>': value > bound, '<': value < bound, 'info': True}[cmp]
            rows.append({'check_id': 'M11_autograd', 'fixture': 'uniform_random_2x3x256', 'seed': 2026, 'metric': f'gamma={gamma} {metric}',
                         'value': float(value), 'bound_or_tolerance': float(bound), 'comparison': cmp,
                         'status': 'PASS' if ok else 'FAIL', 'assumption': assumption, 'note': ''})
        row('all_grads_finite', float(torch.isfinite(gr).all() and torch.isfinite(gx).all()), 1.0, '==')
        if gamma == 0.0:
            row('max_abs_grad_LL_logits', ll, 0.0, '==', 'gamma = 0: LL branch contributes exactly zero reconstruction gradient')
        else:
            row('max_abs_grad_LL_logits', ll, 0.0, '>', 'gamma > 0: LL branch reachable')
        row('max_abs_grad_HF_logits', hf, 0.0, '>')
        row('max_abs_grad_mask_logits', mk, 0.0, '>')
        row('max_abs_grad_input', gx.abs().max().item(), 0.0, '>')
        eps = 1e-3
        with torch.no_grad():
            lp = ((comp.generate(raw0 + eps * v, wavelet.dwt(x), x, scale_hf=ALPHA, gamma=gamma)['x_hat'] - y) ** 2).double().mean()
            lm = ((comp.generate(raw0 - eps * v, wavelet.dwt(x), x, scale_hf=ALPHA, gamma=gamma)['x_hat'] - y) ** 2).double().mean()
        fd = (lp - lm).item() / (2 * eps)
        an = (gr.double() * v.double()).sum().item()
        row('directional_derivative_rel_err', abs(fd - an) / max(abs(an), 1e-12), 1e-2, '<', 'central finite difference eps 1e-3 in fp32 forward')
        # full composition boundary incl. artifact map A
        raw = raw0.clone().requires_grad_(True)
        out = comp.generate(raw, wavelet.dwt(x), x, scale_hf=ALPHA, gamma=gamma)
        g2 = torch.autograd.grad(out['A'].mean() + out['x_hat'].mean(), raw)[0]
        row('artifact_map_grads_finite', float(torch.isfinite(g2).all()), 1.0, '==')
        if gamma == 0.0:
            row('artifact_map_max_abs_grad_LL_logits', g2[:, 0:3].abs().max().item(), 0.0, '==',
                'A uses gamma*|delta_LL|: zero at gamma = 0')
    return rows


def highpass_checks(prod):
    import cv2
    import torch
    rows = []
    hp = prod['highpass'].highpass
    tp = prod['teacher_preprocess']
    rng = np.random.default_rng(42)
    x = rng.uniform(-1, 1, (2, 3, 64, 64)).astype(np.float32)
    ours = hp(torch.from_numpy(x)).numpy()
    k1 = np.asarray(tp.gaussian_kernel_1d(), dtype=np.float64)
    kc = cv2.getGaussianKernel(9, 1.5).ravel()
    for border, name in ((cv2.BORDER_REFLECT_101, 'BORDER_REFLECT_101'), (cv2.BORDER_REFLECT, 'BORDER_REFLECT (symmetric)'),
                         (cv2.BORDER_REPLICATE, 'BORDER_REPLICATE')):
        ref = np.stack([np.stack([x[n, c] - cv2.GaussianBlur(x[n, c], (9, 9), 1.5, borderType=border) for c in range(3)])
                        for n in range(2)])
        d = float(np.abs(ours - ref).max())
        d_int = float(np.abs(ours[..., 8:-8, 8:-8] - ref[..., 8:-8, 8:-8]).max())
        rows.append({'check_id': 'M12_highpass_padding', 'fixture': 'uniform_random_64px', 'seed': 42, 'metric': f'max_abs_vs_cv2_{name}',
                     'value': d, 'bound_or_tolerance': 1e-5 if 'REFLECT_101' in name else np.nan,
                     'comparison': '<' if 'REFLECT_101' in name else 'info',
                     'status': ('PASS' if d < 1e-5 else 'FAIL') if 'REFLECT_101' in name else 'PASS',
                     'assumption': 'production HP must equal cv2 reflect-101 Gaussian 9x9 sigma 1.5', 'note': f'interior max_abs {d_int:.2e}'})
    rows.append({'check_id': 'M12_highpass_kernel', 'fixture': '-', 'seed': -1, 'metric': 'max_abs_kernel_vs_cv2_getGaussianKernel',
                 'value': float(np.abs(k1 - kc).max()), 'bound_or_tolerance': 1e-7, 'comparison': '<',
                 'status': 'PASS' if np.abs(k1 - kc).max() < 1e-7 else 'FAIL', 'assumption': '', 'note': ''})
    return rows
