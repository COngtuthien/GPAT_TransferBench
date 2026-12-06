"""P3.10 numerical precision and export audit (no GPAT bank generation; synthetic + TRAIN live backgrounds)."""
from __future__ import annotations

import io
import math

import numpy as np

from . import haar_ref
from .approx import stage_metrics, teacher_uint8_np

ALPHA = 0.15
SLL = 0.05


def _torch_haar(x):
    """Reference Haar formulas in torch at the tensor's own dtype (exploratory low-precision stress)."""
    a, b, c, d = x[..., 0::2, 0::2], x[..., 0::2, 1::2], x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return (a + b + c + d) / 2, (a + b - c - d) / 2, (a - b + c - d) / 2, (a - b - c + d) / 2


def _torch_ihaar(A, R, C, D):
    import torch
    out = torch.empty(A.shape[:-2] + (A.shape[-2] * 2, A.shape[-1] * 2), dtype=A.dtype)
    out[..., 0::2, 0::2] = (A + R + C + D) / 2
    out[..., 0::2, 1::2] = (A + R - C - D) / 2
    out[..., 1::2, 0::2] = (A - R + C - D) / 2
    out[..., 1::2, 1::2] = (A - R - C + D) / 2
    return out


def precision(prod, X, gpu_ok=False, log=lambda *a, **k: None):
    """X [B,3,256,256] float64 backgrounds in [-1,1]."""
    import ptwt
    import pywt
    import torch
    wavelet, comp = prod['wavelet'], prod['composition']
    rows = []
    rng = np.random.default_rng(42)
    syn = rng.uniform(-1, 1, (8, 3, 256, 256))
    for src, data in (('synthetic_uniform', syn), ('train_live_backgrounds', X)):
        x64 = torch.from_numpy(data)
        x32 = x64.float()
        B = x32.shape[0]
        raw = torch.from_numpy(rng.normal(0, 2, (B, 13, 128, 128))).float()
        # float64 reference: ptwt on double input (same filters), production path forces fp32
        c64 = ptwt.wavedec2(x64, pywt.Wavelet('haar'), level=1, mode='reflect', axes=(-2, -1))
        r64 = ptwt.waverec2(c64, pywt.Wavelet('haar'), axes=(-2, -1))
        b32 = wavelet.dwt(x32)
        r32 = wavelet.idwt(*b32)
        e_img = (x64 ** 2).sum().item()
        for name, rec, coefs in (('float64_reference_ptwt', r64, [c64[0], *c64[1]]), ('float32_production', r32, list(b32))):
            e_c = sum((t.double() ** 2).sum().item() for t in coefs)
            rows.append({'source': src, 'precision': name, 'metric': 'recon_max_abs', 'value': (rec.double() - x64).abs().max().item()})
            rows.append({'source': src, 'precision': name, 'metric': 'recon_rmse', 'value': ((rec.double() - x64) ** 2).mean().sqrt().item()})
            rows.append({'source': src, 'precision': name, 'metric': 'energy_rel_err', 'value': abs(e_c - e_img) / e_img})
        rows.append({'source': src, 'precision': 'float32_vs_float64', 'metric': 'LL_coef_max_abs_diff',
                     'value': (b32[0].double() - c64[0]).abs().max().item()})
        for gamma in (0.0, 0.10):
            out = comp.generate(raw, b32, x32, scale_hf=ALPHA, gamma=gamma)
            out2 = comp.generate(raw, b32, x32, scale_hf=ALPHA, gamma=gamma)
            rows.append({'source': src, 'precision': 'float32_production', 'metric': f'gamma={gamma} repeat_bitwise_equal',
                         'value': float(torch.equal(out['x_hat'], out2['x_hat']))})
            ll_re = wavelet.dwt(out['x_hat'])[0]
            rows.append({'source': src, 'precision': 'float32_production', 'metric': f'gamma={gamma} LL_redwt_max_abs_err_vs_target',
                         'value': (ll_re.double() - (b32[0].double() + gamma * out['delta_LL'].double())).abs().max().item()})
            # float64 reference composition
            d = {k: out[k].double() for k in ('delta_LL', 'delta_LH', 'delta_HL', 'delta_HH', 'M')}
            syn64 = [c64[0] + gamma * d['delta_LL']] + [t + d['M'] * d['delta_' + bn] for t, bn in zip(c64[1], ('LH', 'HL', 'HH'))]
            xh64 = ptwt.waverec2([syn64[0], tuple(syn64[1:])], pywt.Wavelet('haar'), axes=(-2, -1))
            rows.append({'source': src, 'precision': 'float32_vs_float64', 'metric': f'gamma={gamma} x_hat_max_abs_diff',
                         'value': (out['x_hat'].double() - xh64).abs().max().item()})
            rr = raw.clone().requires_grad_(True)
            g = torch.autograd.grad((comp.generate(rr, b32, x32, scale_hf=ALPHA, gamma=gamma)['x_hat'] ** 2).mean(), rr)[0]
            rows.append({'source': src, 'precision': 'float32_production', 'metric': f'gamma={gamma} grads_finite',
                         'value': float(torch.isfinite(g).all().item())})
        # autocast boundary (CPU bfloat16): production must stay fp32 and bit-identical
        with torch.autocast('cpu', dtype=torch.bfloat16):
            b_ac = wavelet.dwt(x32)
            out_ac = comp.generate(raw, b_ac, x32, scale_hf=ALPHA, gamma=0.0)
        out_ref = comp.generate(raw, b32, x32, scale_hf=ALPHA, gamma=0.0)
        rows.append({'source': src, 'precision': 'autocast_cpu_bfloat16_boundary', 'metric': 'x_hat_dtype_is_float32',
                     'value': float(out_ac['x_hat'].dtype == torch.float32)})
        rows.append({'source': src, 'precision': 'autocast_cpu_bfloat16_boundary', 'metric': 'x_hat_bitwise_equal_to_no_autocast',
                     'value': float(torch.equal(out_ac['x_hat'], out_ref['x_hat']))})
        # exploratory low precision stress (NOT the production precision policy)
        for dt in (torch.float16, torch.bfloat16):
            xl = x64.to(dt)
            A, R, C, D = _torch_haar(xl)
            rec = _torch_ihaar(A, R, C, D)
            rows.append({'source': src, 'precision': f'EXPLORATORY_STRESS_{str(dt).split(".")[-1]}', 'metric': 'recon_max_abs_vs_float64_input',
                         'value': (rec.double() - x64).abs().max().item()})
            e_c = sum((t.double() ** 2).sum().item() for t in (A, R, C, D))
            rows.append({'source': src, 'precision': f'EXPLORATORY_STRESS_{str(dt).split(".")[-1]}', 'metric': 'energy_rel_err',
                         'value': abs(e_c - e_img) / e_img})
            dl = torch.from_numpy(rng.uniform(-ALPHA, ALPHA, R.shape)).to(dt)
            xh = _torch_ihaar(A, R + dl, C + dl, D + dl)
            A2 = _torch_haar(xh)[0]
            rows.append({'source': src, 'precision': f'EXPLORATORY_STRESS_{str(dt).split(".")[-1]}', 'metric': 'LL_redwt_max_abs_err',
                         'value': (A2.double() - A.double()).abs().max().item()})
        if gpu_ok and torch.cuda.is_available():
            xg = x32.cuda()
            rawg = raw.cuda().requires_grad_(True)
            with torch.autocast('cuda', dtype=torch.float16):
                bg = wavelet.dwt(xg)
                og = comp.generate(rawg, bg, xg, scale_hf=ALPHA, gamma=0.0)
                loss = (og['x_hat'] ** 2).mean() + og['A'].mean()
            gg = torch.autograd.grad(loss, rawg)[0]
            rows.append({'source': src, 'precision': 'autocast_cuda_float16_boundary', 'metric': 'x_hat_dtype_is_float32',
                         'value': float(og['x_hat'].dtype == torch.float32)})
            rows.append({'source': src, 'precision': 'autocast_cuda_float16_boundary', 'metric': 'x_hat_max_abs_diff_vs_cpu_fp32',
                         'value': (og['x_hat'].detach().cpu().double() - out_ref['x_hat'].double()).abs().max().item()})
            rows.append({'source': src, 'precision': 'autocast_cuda_float16_boundary', 'metric': 'LL_syn_equals_LL_t_exact',
                         'value': float(torch.equal(og['LL_syn'], bg[0]))})
            rows.append({'source': src, 'precision': 'autocast_cuda_float16_boundary', 'metric': 'grads_finite',
                         'value': float(torch.isfinite(gg).all().item())})
            rows.append({'source': src, 'precision': 'autocast_cuda_float16_boundary', 'metric': 'LL_logit_grad_max_abs_gamma0',
                         'value': gg[:, 0:3].abs().max().item()})
            del xg, rawg, og, gg, bg
            torch.cuda.empty_cache()
        log('precision_source_done', source=src)
    return rows


def project_block_mean_box(x, m, iters=60):
    """Exact Euclidean projection of each aligned 2x2 block of x onto {mean = m} intersect [-1, 1]^4.
    z = clip(x - lam, -1, 1) with lam found by bisection (mean is monotone in lam). NOT a GPAT component."""
    blocks = np.stack([x[..., 0::2, 0::2], x[..., 0::2, 1::2], x[..., 1::2, 0::2], x[..., 1::2, 1::2]], axis=-1)
    lo = np.full(m.shape, -4.0)
    hi = np.full(m.shape, 4.0)
    for _ in range(iters):
        mid = (lo + hi) / 2
        mean = np.clip(blocks - mid[..., None], -1, 1).mean(-1)
        too_high = mean > m
        lo = np.where(too_high, mid, lo)
        hi = np.where(too_high, hi, mid)
    z = np.clip(blocks - ((lo + hi) / 2)[..., None], -1, 1)
    out = np.empty_like(x)
    out[..., 0::2, 0::2], out[..., 0::2, 1::2], out[..., 1::2, 0::2], out[..., 1::2, 1::2] = (z[..., k] for k in range(4))
    return out


def png_roundtrip_equal(u8_chw):
    from PIL import Image
    arr = np.ascontiguousarray(np.transpose(u8_chw.astype(np.uint8), (1, 2, 0)))
    buf = io.BytesIO()
    Image.fromarray(arr, 'RGB').save(buf, format='PNG', compress_level=3)
    back = np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert('RGB'))
    return bool(np.array_equal(back, arr))


def worst_case_residual(seed, alpha=ALPHA, gamma=0.0, shape=(3, 256, 256)):
    """Saturated random-sign details (|M * delta| = alpha everywhere), LL residual gamma * 0.05 * sign."""
    rng = np.random.default_rng(seed)
    h = (shape[0], shape[1] // 2, shape[2] // 2)
    R, C, D = (alpha * rng.choice([-1.0, 1.0], h) for _ in range(3))
    A = gamma * SLL * rng.choice([-1.0, 1.0], h)
    return haar_ref.inverse(A, R, C, D)


def export_one(X, ll_t_norm2, bm_t, rhat):
    """All export stages of one residual on backgrounds X; metrics from D = x_stage - x_t (orthonormal identities)."""
    from .approx import stage_metrics_fast
    B = X.shape[0]
    native = X + rhat
    oor = ((native < -1) | (native > 1)).reshape(B, -1).mean(1)
    clipped = np.clip(native, -1, 1)
    u8 = teacher_uint8_np(native)
    dec = u8 / 127.5 - 1.0
    proj = project_block_mean_box(native, bm_t)
    proj_u8 = teacher_uint8_np(proj) / 127.5 - 1.0
    png_ok = [png_roundtrip_equal(u8[k]) for k in range(min(2, B))]

    def det_energy(xs):
        return (xs * xs).reshape(B, -1).sum(1) - 4 * (haar_ref.block_means(xs) ** 2).reshape(B, -1).sum(1)
    e_nat = det_energy(native)
    out = {}
    for stage, xs in (('native_float', None), ('clipped', clipped), ('uint8_png_decoded', dec),
                      ('REFERENCE_block_projection_float', proj), ('REFERENCE_block_projection_uint8', proj_u8)):
        if xs is None:
            m = stage_metrics_fast(np.broadcast_to(rhat, X.shape), rhat, rhat, ll_t_norm2, oor, np.zeros(B))
            m['detail_energy_rel_change_vs_native'] = np.zeros(B)
        else:
            m = stage_metrics_fast(xs - X, rhat, rhat, ll_t_norm2, np.zeros(B), (xs != native).reshape(B, -1).mean(1))
            m['detail_energy_rel_change_vs_native'] = (det_energy(xs) - e_nat) / (e_nat + 1e-30)
        m['frac_clipped_vs_native'] = np.zeros(B) if xs is None else oor
        out[stage] = m
    return out, png_ok


def export_pipeline(X, bg_meta, residuals, configs, log=lambda *a, **k: None, workers=8):
    """Per background x residual x config: native / clipped / uint8 / PNG-decoded metrics + projection reference."""
    import multiprocessing as mp
    _G['X'] = X
    _G['bm_t'] = haar_ref.block_means(X)
    _G['ll2'] = 4 * (_G['bm_t'] ** 2).reshape(len(X), -1).sum(1)
    _G['res'] = residuals
    tasks = [(rname, cfg) for rname in residuals for cfg in configs]
    rows, png = [], []
    frac = [float((np.abs(X[i]) > 0.9).mean()) for i in range(len(X))]
    with mp.get_context('fork').Pool(workers) as pool:
        for k, (rname, cfg, res, ok) in enumerate(pool.imap_unordered(_export_task, tasks)):
            png += ok
            for stage, m in res.items():
                for i in range(len(X)):
                    rows.append({'residual': rname, 'gamma': cfg['gamma'], 'alpha': cfg['alpha'], 'stage': stage,
                                 'background_sample_id': bg_meta[i]['sample_id'], 'dataset': bg_meta[i]['dataset'],
                                 'bg_frac_abs_gt_0.9': frac[i], **{kk: float(vv[i]) for kk, vv in m.items()}})
            if k % 20 == 0:
                log('export_progress', done=k + 1, of=len(tasks))
    return rows, {'png_roundtrip_checks': len(png), 'png_roundtrip_all_lossless': bool(all(png))}


_G = {}


def _export_task(task):
    rname, cfg = task
    rhat = _G['res'][rname](cfg)
    res, ok = export_one(_G['X'], _G['ll2'], _G['bm_t'], rhat)
    return rname, cfg, res, ok
