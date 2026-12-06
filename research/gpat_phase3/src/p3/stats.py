"""Cluster-aware statistics (protocol_v1.yaml: statistics)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def cliffs_delta(x, y):
    """P(X > Y) - P(X < Y); x = spoof/attack values, y = live values."""
    x = np.asarray(x, float)
    y = np.sort(np.asarray(y, float))
    if len(x) == 0 or len(y) == 0:
        return np.nan
    lt_y = np.searchsorted(y, x, side='left')       # number of y strictly below each x
    le_y = np.searchsorted(y, x, side='right')
    gt = lt_y.sum()
    lt = (len(y) - le_y).sum()
    return (gt - lt) / (len(x) * len(y))


def hedges_g(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    nx, ny = len(x), len(y)
    if nx < 2 or ny < 2:
        return np.nan
    sp = np.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    if sp <= 0:
        return np.nan
    j = 1 - 3 / (4 * (nx + ny) - 9)
    return j * (x.mean() - y.mean()) / sp


def describe(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {k: np.nan for k in ('mean', 'std', 'median', 'q25', 'q75', 'iqr', 'p05', 'p95', 'min', 'max')} | {'n': 0}
    q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {'n': int(len(v)), 'mean': float(v.mean()), 'std': float(v.std(ddof=1)) if len(v) > 1 else np.nan,
            'median': float(q[2]), 'q25': float(q[1]), 'q75': float(q[3]), 'iqr': float(q[3] - q[1]),
            'p05': float(q[0]), 'p95': float(q[4]), 'min': float(v.min()), 'max': float(v.max())}


class ClusterBootstrap:
    """Resample allocation groups with replacement, stratified by the group's class composition."""

    def __init__(self, groups, is_case, B=2000, seed=42):
        groups = np.asarray(groups)
        is_case = np.asarray(is_case, bool)
        self.ug, inv = np.unique(groups, return_inverse=True)
        self.members = [np.where(inv == g)[0] for g in range(len(self.ug))]
        comp = []
        for m in self.members:
            c = is_case[m]
            comp.append('both' if c.any() and (~c).any() else ('case' if c.all() else 'ctrl'))
        self.comp = np.array(comp)
        self.strata = {s: np.where(self.comp == s)[0] for s in ('both', 'case', 'ctrl') if (self.comp == s).any()}
        self.is_case = is_case
        self.B = B
        rng = np.random.default_rng(seed)
        self.draws = []
        for _ in range(B):
            sel = np.concatenate([rng.choice(ix, size=len(ix), replace=True) for ix in self.strata.values()])
            self.draws.append(np.concatenate([self.members[g] for g in sel]))

    def ci(self, values, stat=cliffs_delta, level=0.95):
        values = np.asarray(values, float)
        reps = np.empty(self.B)
        for b, ix in enumerate(self.draws):
            v, c = values[ix], self.is_case[ix]
            reps[b] = stat(v[c], v[~c])
        reps = reps[np.isfinite(reps)]
        a = (1 - level) / 2
        if len(reps) < 10:
            return np.nan, np.nan, reps
        return float(np.quantile(reps, a)), float(np.quantile(reps, 1 - a)), reps


def group_test(values, groups, is_case, min_groups=5):
    """Group-level two-sided test (protocol statistics.test). Returns dict with test name, p, support."""
    from scipy import stats as ss
    d = pd.DataFrame({'v': np.asarray(values, float), 'g': np.asarray(groups), 'c': np.asarray(is_case, bool)})
    d = d[np.isfinite(d.v)]
    gm = d.groupby(['g', 'c']).v.mean().unstack('c')
    n_case = int(gm[True].notna().sum()) if True in gm else 0
    n_ctrl = int(gm[False].notna().sum()) if False in gm else 0
    res = {'n_groups_case': n_case, 'n_groups_ctrl': n_ctrl}
    if n_case < min_groups or n_ctrl < min_groups:
        return res | {'test': 'INSUFFICIENT_SUPPORT', 'p': np.nan, 'stat': np.nan}
    both = gm.dropna()
    n_groups = len(gm)
    if len(both) >= 0.8 * n_groups and len(both) >= min_groups:
        diff = both[True] - both[False]
        if np.allclose(diff, 0):
            return res | {'test': 'wilcoxon_signed_rank_paired_groups', 'p': 1.0, 'stat': 0.0, 'n_pairs': len(both)}
        r = ss.wilcoxon(both[True], both[False], alternative='two-sided')
        return res | {'test': 'wilcoxon_signed_rank_paired_groups', 'p': float(r.pvalue), 'stat': float(r.statistic),
                      'n_pairs': int(len(both))}
    r = ss.mannwhitneyu(gm[True].dropna(), gm[False].dropna(), alternative='two-sided')
    return res | {'test': 'mann_whitney_u_group_means', 'p': float(r.pvalue), 'stat': float(r.statistic)}


def bh_fdr(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def video_level(df, feature_cols, keys=('dataset', 'video_id')):
    """Mean of frame features per video; carries label/group metadata (first value, verified constant)."""
    meta = ['allocation_group_id', 'label_binary', 'attack_macro', 'attack_raw', 'content_group_id', 'subject_id_global']
    meta = [m for m in meta if m in df.columns]
    g = df.groupby(list(keys), sort=True)
    nun = g[meta].nunique(dropna=False)
    if (nun > 1).any().any():
        raise ValueError('video metadata not constant within a video')
    v = g[feature_cols].mean()
    m = g[meta].first()
    v['n_frames'] = g.size()
    return pd.concat([m, v], axis=1).reset_index()
