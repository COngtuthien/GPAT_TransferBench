#!/usr/bin/env python
"""POST-HOC diagnostic (written AFTER the frozen P3.05/P3.06 shift results were seen).

Why: the frozen "controlled circular shift" test applies np.roll to non-periodic face crops. Every roll moves the
artificial wrap seam (column 255 adjacent to column 0) relative to the wavelet's sampling grid; for short filters the seam
falls inside a coefficient's support only in one of the two phases, so the measured change is dominated by the seam.
This script re-measures the same shifts on the same 96 TRAIN live backgrounds, excluding every detail coefficient whose
support can touch the image border or the seam (margin = filter length, in coefficient units, on all four sides).

The frozen T16 result is NOT replaced; this is reported separately and labelled POST_HOC_DIAGNOSTIC_AFTER_RESULTS.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p3 import common as C  # noqa: E402
from p3 import firewall as FW  # noqa: E402

BASES = ('haar', 'db2', 'db4', 'sym4', 'coif1')
LABEL = 'POST_HOC_DIAGNOSTIC_AFTER_RESULTS'


def interior_detail_energy(x, b, level, margin):
    import pywt
    c = pywt.wavedec2(x, b, mode='periodization', level=level, axes=(-2, -1))
    out = {}
    for j, det in enumerate(c[1:]):
        lv = level - j
        e = 0
        for d in det:
            m = margin
            e = e + (d[:, :, m:-m, m:-m] ** 2).reshape(len(x), -1).sum(1)
        out[lv] = e
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--face-root', required=True)
    a = ap.parse_args()
    run = Path(a.run_root)
    log = C.Log(run / 'logs/phase3_log.jsonl', 'posthoc_shift_seam')
    t = C.Timer()
    allow = pd.read_parquet(run / 'manifests/TRAIN_ALLOWLIST.parquet')
    bg = pd.read_csv(run / 'manifests/backgrounds.csv')
    part = run / 'logs/access_parts/posthoc_shift_seam.jsonl'
    rd = FW.TrainImageReader(allow, a.face_root, part)
    X = np.stack([rd.read_uint8(s) for s in bg.sample_id]).transpose(0, 3, 1, 2).astype(np.float64) / 127.5 - 1.0
    Xc = X - X.mean(axis=(2, 3), keepdims=True)
    import pywt
    rows = []
    shifts = {'dx1': (0, 1), 'dy1': (1, 0), 'dxy1': (1, 1)}
    for b in BASES:
        L = pywt.Wavelet(b).dec_len
        base = interior_detail_energy(Xc, b, 3, L)
        for sname, (sy, sx) in shifts.items():
            sh = interior_detail_energy(np.roll(Xc, (sy, sx), axis=(2, 3)), b, 3, L)
            for lv in (1, 2, 3):
                rel = np.abs(sh[lv] - base[lv]) / (base[lv] + 1e-12)
                rows.append({'basis': b, 'level': lv, 'shift': sname, 'mode': 'periodization_circular_interior_only', 'margin_coeffs': L,
                             'rel_change_detail_energy_mean': float(rel.mean()), 'rel_change_detail_energy_sd': float(rel.std(ddof=1)),
                             'rel_change_detail_energy_p95': float(np.quantile(rel, 0.95)), 'n_backgrounds': len(X), 'label': LABEL})
    df = pd.DataFrame(rows)
    C.atomic_write_df(run / 'wavelet/POSTHOC_shift_interior_only.csv', df)
    # merge this script's access records into the audit log once
    marker = run / 'logs/.posthoc_access_merged'
    if not marker.exists():
        n = FW.merge_access_logs([part], run / 'audit/DATA_ACCESS_LOG.jsonl')
        marker.write_text(str(n))
    C.mark_stage(run, 'posthoc_shift_seam', 'POST_HOC', 'COMPLETED', label=LABEL, **t.elapsed())
    log('done', rows=len(df), **t.elapsed())
    print(df.pivot_table(index='basis', columns=['level', 'shift'], values='rel_change_detail_energy_mean').round(4).to_string())


if __name__ == '__main__':
    main()
