"""P3.02 / P3.03 aggregation and statistics on the image-feature table (video = primary unit)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .stats import ClusterBootstrap, bh_fdr, cliffs_delta, describe, group_test, hedges_g

DATASETS = ('casia_fasd', 'msu_mfsd', 'siwmv2')
PRIMARY = ['HF_ratio_centered', 'HF_ratio_orig', 'log_E_HF', 'LH_over_LHplusHL', 'HH_over_HF', 'fft_centroid', 'fft_rolloff85',
           'fft_B4_frac', 'fft_slope', 'fft_entropy', 'hp_rms', 'hp_kurtosis', 'LL_std_centered']
HAAR_DESC = ['haar_LL_energy_sum', 'haar_LH_energy_sum', 'haar_HL_energy_sum', 'haar_HH_energy_sum', 'E_HF', 'E_TOTAL_orig',
             'E_TOTAL_centered', 'HF_ratio_orig', 'HF_ratio_centered', 'LL_ratio_orig', 'DC_share_of_LL_orig', 'LH_over_LHplusHL',
             'HH_over_HF', 'LHHL_over_HF', 'LH_over_HF', 'HL_over_HF',
             'haar_LL_std', 'haar_LH_std', 'haar_HL_std', 'haar_HH_std', 'haar_LL_mean_abs', 'haar_LH_mean_abs', 'haar_HL_mean_abs',
             'haar_HH_mean_abs', 'haar_LH_rms', 'haar_HL_rms', 'haar_HH_rms', 'haar_LH_median_abs', 'haar_HL_median_abs',
             'haar_HH_median_abs', 'haar_LH_q99_abs', 'haar_HL_q99_abs', 'haar_HH_q99_abs',
             'haar_LL_kurtosis', 'haar_LH_kurtosis', 'haar_HL_kurtosis', 'haar_HH_kurtosis', 'haar_LLc_std', 'haar_LLc_kurtosis']
FFT_DESC = ['fft_centroid', 'fft_rolloff85', 'fft_rolloff95', 'fft_B1_frac', 'fft_B2_frac', 'fft_B3_frac', 'fft_B4_frac',
            'fft_corner_frac', 'fft_entropy', 'fft_slope', 'fft_anisotropy'] + [f'fft_orient{k}_frac' for k in range(8)] + \
           ['fftw_centroid', 'fftw_rolloff85', 'fftw_B4_frac', 'fftw_entropy', 'fftw_slope', 'fftw_anisotropy']
HP_DESC = ['hp_energy_mean_square', 'hp_energy_fraction', 'hp_std', 'hp_mean_abs', 'hp_rms', 'hp_median_abs', 'hp_q99_abs', 'hp_kurtosis']


def attach_derived(meta):
    """Exploratory acquisition covariates derived from frozen labels/ids (documented, no new labels)."""
    m = meta.copy()
    q = pd.Series('NA', index=m.index)
    cas = m.dataset == 'casia_fasd'
    raw = m.attack_raw.fillna('(none)').astype(str)
    # CASIA protocol codes: 1/3/5/7 normal, 2/4/6/8 low, HR_* high quality; live codes per attack_map_v1 comments
    q[cas & raw.isin(['3', '5', '7'])] = 'normal'
    q[cas & raw.isin(['4', '6', '8'])] = 'low'
    q[cas & raw.str.startswith('HR_')] = 'high'
    vid = m.video_id.astype(str)
    # video suffix code: '.../sNNvK' -> K, '.../HR_k' -> HR_k; verified against attack_raw on spoof rows (consistency recorded)
    code = vid.str.extract(r'(HR_\d+|v\d+)$')[0].str.replace(r'^v', '', regex=True)
    m['casia_video_code'] = np.where(cas, code, None)
    live = cas & (m.label_binary == 0)
    q[live & (code == '1')] = 'normal'
    q[live & (code == '2')] = 'low'
    q[live & (code == 'HR_1')] = 'high'
    q[live & ~code.isin(['1', '2', 'HR_1'])] = 'UNRESOLVED_LIVE'
    m['casia_quality'] = q
    cam = pd.Series('NA', index=m.index)
    msu = m.dataset == 'msu_mfsd'
    cam[msu & vid.str.contains('android')] = 'android'
    cam[msu & vid.str.contains('laptop')] = 'laptop'
    m['msu_camera'] = cam
    return m


def dataset_label_describe(v, cols, by=('dataset', 'label_binary')):
    rows = []
    for keys, g in v.groupby(list(by)):
        keys = keys if isinstance(keys, tuple) else (keys,)
        for c in cols:
            d = describe(g[c].values)
            rows.append({**dict(zip(by, keys)), 'feature': c, 'n_videos': d['n'], 'n_groups': g.allocation_group_id.nunique(), **d})
    # pooled
    for lab, g in v.groupby('label_binary'):
        for c in cols:
            d = describe(g[c].values)
            per_ds = [describe(gg[c].values)['mean'] for _, gg in g.groupby('dataset')]
            rows.append({'dataset': 'POOLED_video_weighted', 'label_binary': lab, 'feature': c, 'n_videos': d['n'],
                         'n_groups': g.allocation_group_id.nunique(), **d})
            rows.append({'dataset': 'POOLED_dataset_balanced', 'label_binary': lab, 'feature': c, 'n_videos': d['n'],
                         'n_groups': g.allocation_group_id.nunique(), 'mean': float(np.mean(per_ds)), 'n': d['n']})
    return pd.DataFrame(rows)


def compare(v, case_mask, ctrl_mask, features, family, label, B=2000, seed=42, min_groups=5, extra=None):
    """Cliff's delta (case vs control), cluster-bootstrap CI, Hedges g, group-level test."""
    sub = v[case_mask | ctrl_mask]
    is_case = case_mask[case_mask | ctrl_mask].values
    groups = sub.allocation_group_id.values
    n_case_g = sub[is_case].allocation_group_id.nunique()
    n_ctrl_g = sub[~is_case].allocation_group_id.nunique()
    boot = ClusterBootstrap(groups, is_case, B=B, seed=seed) if min(n_case_g, n_ctrl_g) >= min_groups else None
    rows = []
    for f in features:
        vals = sub[f].values.astype(float)
        d = cliffs_delta(vals[is_case], vals[~is_case])
        g = hedges_g(vals[is_case], vals[~is_case])
        lo, hi = (boot.ci(vals)[:2] if boot is not None else (np.nan, np.nan))
        t = group_test(vals, groups, is_case, min_groups=min_groups)
        rows.append({'family': family, 'comparison': label, 'feature': f, 'n_videos_case': int(is_case.sum()),
                     'n_videos_ctrl': int((~is_case).sum()), 'n_groups_case': n_case_g, 'n_groups_ctrl': n_ctrl_g,
                     'median_case': float(np.nanmedian(vals[is_case])), 'median_ctrl': float(np.nanmedian(vals[~is_case])),
                     'cliffs_delta': d, 'ci_low': lo, 'ci_high': hi, 'hedges_g': g, 'test': t['test'], 'p_value': t['p'],
                     'support': 'INSUFFICIENT_SUPPORT' if boot is None else 'OK', **(extra or {})})
    return rows


def family_fdr(df):
    df = df.copy()
    df['q_bh'] = np.nan
    for fam, idx in df.groupby('family').groups.items():
        df.loc[idx, 'q_bh'] = bh_fdr(df.loc[idx, 'p_value'].values)
    df['significant_q05'] = df['q_bh'] < 0.05
    df['ci_excludes_0'] = (df['ci_low'] > 0) | (df['ci_high'] < 0)
    return df


def live_vs_spoof(v, features, B=2000, seed=42):
    rows = []
    for ds in DATASETS:
        d = v.dataset == ds
        rows += compare(v, d & (v.label_binary == 1), d & (v.label_binary == 0), features, 'F-P302', f'{ds}:spoof_vs_live', B, seed,
                        extra={'dataset': ds})
    return rows


def pooled_balanced(v, features, B=2000, seed=42):
    """Dataset-balanced mean of per-dataset Cliff's deltas; CI by dataset-stratified cluster bootstrap."""
    rng = np.random.default_rng(seed)
    per = {}
    for ds in DATASETS:
        s = v[v.dataset == ds]
        per[ds] = s
    out = []
    boots = {ds: ClusterBootstrap(per[ds].allocation_group_id.values, (per[ds].label_binary == 1).values, B=B, seed=seed + i)
             for i, ds in enumerate(DATASETS)}
    for f in features:
        ds_d = []
        reps = []
        for ds in DATASETS:
            s = per[ds]
            c = (s.label_binary == 1).values
            ds_d.append(cliffs_delta(s[f].values[c], s[f].values[~c]))
            reps.append(boots[ds].ci(s[f].values)[2])
        n = min(len(r) for r in reps)
        pooled_reps = np.mean([r[:n] for r in reps], axis=0)
        signs = [np.sign(x) for x in ds_d]
        out.append({'feature': f, 'pooled_balanced_delta': float(np.mean(ds_d)), 'ci_low': float(np.quantile(pooled_reps, 0.025)),
                    'ci_high': float(np.quantile(pooled_reps, 0.975)),
                    **{f'delta_{ds}': x for ds, x in zip(DATASETS, ds_d)},
                    'sign_consistent_all_3': bool(len(set(signs)) == 1), 'range_of_dataset_deltas': float(max(ds_d) - min(ds_d))})
    del rng
    return pd.DataFrame(out)


def attack_comparisons(v, features, key, family, B=2000, seed=42):
    rows = []
    for ds in DATASETS:
        d = v.dataset == ds
        live = d & (v.label_binary == 0)
        for att in sorted(v[d & (v.label_binary == 1)][key].dropna().unique()):
            case = d & (v.label_binary == 1) & (v[key] == att)
            rows += compare(v, case, live, features, family, f'{ds}:{att}_vs_live', B, seed, extra={'dataset': ds, key: att})
    return rows


def confound_comparisons(v, features, B=2000, seed=42):
    """Acquisition covariate effects within live videos (camera / capture quality), exploratory."""
    rows = []
    cas = v[(v.dataset == 'casia_fasd')]
    for lvl_a, lvl_b in (('low', 'normal'), ('high', 'normal')):
        for lab in (0, 1):
            s = cas[cas.label_binary == lab]
            rows += compare(s, s.casia_quality == lvl_a, s.casia_quality == lvl_b, features, 'F-CONFOUND',
                            f'casia_fasd:quality_{lvl_a}_vs_{lvl_b}:label{lab}', B, seed, extra={'dataset': 'casia_fasd'})
    msu = v[v.dataset == 'msu_mfsd']
    for lab in (0, 1):
        s = msu[msu.label_binary == lab]
        rows += compare(s, s.msu_camera == 'android', s.msu_camera == 'laptop', features, 'F-CONFOUND',
                        f'msu_mfsd:camera_android_vs_laptop:label{lab}', B, seed, extra={'dataset': 'msu_mfsd'})
    return rows


def covariate_correlations(v, features, covariates=('luma_mean', 'rgb_G_std', 'frac_pixels_saturated')):
    from scipy.stats import spearmanr
    rows = []
    for ds in DATASETS + ('ALL',):
        s = v if ds == 'ALL' else v[v.dataset == ds]
        for lab in (0, 1, 'both'):
            ss = s if lab == 'both' else s[s.label_binary == lab]
            for c in covariates:
                for f in features:
                    ok = np.isfinite(ss[f]) & np.isfinite(ss[c])
                    rho = spearmanr(ss[f][ok], ss[c][ok]).statistic if ok.sum() > 3 else np.nan
                    rows.append({'dataset': ds, 'label': lab, 'covariate': c, 'feature': f, 'spearman_rho': float(rho), 'n_videos': int(ok.sum())})
    return pd.DataFrame(rows)


def representation_correlations(v):
    from scipy.stats import spearmanr
    cols = ['log_E_HF', 'HF_ratio_centered', 'HF_ratio_orig', 'hp_energy_fraction', 'hp_rms', 'fft_B4_frac', 'fft_centroid', 'fft_slope',
            'wb_haar_D1_frac', 'wb_db4_D1_frac']
    rows = []
    for ds in DATASETS + ('ALL',):
        s = v if ds == 'ALL' else v[v.dataset == ds]
        m = spearmanr(s[cols].values).statistic
        for i, a in enumerate(cols):
            for j, b in enumerate(cols):
                if j > i:
                    rows.append({'dataset': ds, 'feature_a': a, 'feature_b': b, 'spearman_rho': float(m[i, j])})
    return pd.DataFrame(rows)


def radial_profiles(v_arrays, meta_v, B=500, seed=42):
    """Mean radial fraction per bin per dataset x class with cluster-bootstrap 95% bands (video level)."""
    rows = []
    for ds in DATASETS:
        for lab in (0, 1):
            msk = ((meta_v.dataset == ds) & (meta_v.label_binary == lab)).values
            arr = v_arrays[msk]
            groups = meta_v.allocation_group_id.values[msk]
            ug, inv = np.unique(groups, return_inverse=True)
            members = [np.where(inv == g)[0] for g in range(len(ug))]
            rng = np.random.default_rng(seed)
            reps = np.empty((B, arr.shape[1]))
            for b in range(B):
                ix = np.concatenate([members[g] for g in rng.integers(0, len(ug), len(ug))])
                reps[b] = arr[ix].mean(0)
            lo, hi = np.quantile(reps, [0.025, 0.975], axis=0)
            mean = arr.mean(0)
            for k in range(arr.shape[1]):
                rows.append({'dataset': ds, 'label_binary': lab, 'bin': k, 'mean': float(mean[k]), 'ci_low': float(lo[k]),
                             'ci_high': float(hi[k]), 'n_videos': int(msk.sum()), 'n_groups': len(ug)})
    return pd.DataFrame(rows)
