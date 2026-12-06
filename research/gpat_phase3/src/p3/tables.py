"""Build machine-readable tables T01-T23 from run outputs (T24-T26 are written by the report builder)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import common as C
from .analysis import DATASETS, PRIMARY, compare, family_fdr


def _r(run, p):
    p = Path(run) / p
    return pd.read_parquet(p) if p.suffix == '.parquet' else pd.read_csv(p)


def t01_inventory(run, repo):
    import pyarrow.parquet as pq
    al = pd.read_parquet(Path(run) / 'manifests/TRAIN_ALLOWLIST.parquet')
    feat_fail = _r(run, 'frequency/feature_failures.csv')
    feat = pd.read_parquet(Path(run) / 'frequency/image_features.parquet', columns=['sample_id'])
    # M2 exclusions of TRAIN videos (rows of TRAIN videos only, filtered read)
    tv = sorted(al.video_id.unique())
    acc = pq.read_table(Path(repo) / 'manifests/m2_sample_accounting.parquet', columns=['sample_id', 'dataset', 'video_id', 'final_status', 'failure_reason'],
                        filters=[('video_id', 'in', tv)]).to_pandas()
    acc = acc[acc.video_id.isin(set(tv))]
    rows = []
    for ds in list(DATASETS) + ['ALL']:
        a = al if ds == 'ALL' else al[al.dataset == ds]
        ac = acc if ds == 'ALL' else acc[acc.dataset == ds]
        vids = a.drop_duplicates(['dataset', 'video_id'])
        subj_verified = a[a.subject_id_status == 'RECOVERED'].subject_id_global.nunique()
        ff = feat_fail[feat_fail.sample_id.isin(a.sample_id)] if len(feat_fail) else feat_fail
        rows.append({'dataset': ds, 'eligible_frames': len(a), 'canonical_videos': len(vids),
                     'verified_subjects': subj_verified if ds != 'siwmv2' else 'NOT_AVAILABLE (subject_id MISSING_NOT_IN_LOCAL_METADATA)',
                     'content_groups': a.content_group_id.nunique() if ds in ('siwmv2', 'ALL') else 'N/A (subject-grouped)',
                     'allocation_groups': a.allocation_group_id.nunique(), 'grouping_unit': {'casia_fasd': 'verified subject', 'msu_mfsd': 'verified subject',
                                                                                            'siwmv2': 'exact-content group (NOT subject)', 'ALL': 'mixed'}[ds],
                     'live_frames': int((a.label_binary == 0).sum()), 'spoof_frames': int((a.label_binary == 1).sum()),
                     'live_videos': int((vids.label_binary == 0).sum()), 'spoof_videos': int((vids.label_binary == 1).sum()),
                     'frames_per_video_min': int(a.groupby(['dataset', 'video_id']).size().min()),
                     'frames_per_video_max': int(a.groupby(['dataset', 'video_id']).size().max()),
                     'frames_analysed': int(feat.sample_id.isin(a.sample_id).sum()),
                     'missing_files': int(ff.error.str.contains('FileNotFound').sum()) if len(ff) else 0,
                     'invalid_dimensions': int(ff.error.str.contains('shape').sum()) if len(ff) else 0,
                     'decode_or_integrity_failures': int(len(ff)), 'duplicate_sample_ids': int(a.sample_id.duplicated().sum()),
                     'm2_excluded_frames_of_train_videos': int((ac.final_status != 'COMPLETE').sum()),
                     'm2_exclusion_reasons': ';'.join(f'{k}:{v}' for k, v in ac[ac.final_status != 'COMPLETE'].failure_reason.value_counts().items()) or 'none'})
    return pd.DataFrame(rows)


def t02_distribution(run):
    al = pd.read_parquet(Path(run) / 'manifests/TRAIN_ALLOWLIST.parquet')
    al = al.assign(attack_raw=al.attack_raw.fillna('(live)'))
    g = al.groupby(['dataset', 'attack_macro', 'attack_raw'])
    out = pd.DataFrame({'frames': g.size(), 'videos': g.video_id.nunique(), 'groups': g.allocation_group_id.nunique()}).reset_index()
    out['support'] = np.where(out.groups >= 5, 'OK', 'INSUFFICIENT_SUPPORT(<5 groups)')
    return out


def effects_all(run):
    fr = Path(run) / 'frequency'
    parts = [pd.read_csv(fr / f) for f in ('effects_P302_raw.csv', 'effects_P303_macro_raw.csv', 'effects_P303_rawtype_raw.csv',
                                           'effects_confound_raw.csv')]
    basis = pd.read_csv(Path(run) / 'wavelet' / 'basis_effects_raw.csv') if (Path(run) / 'wavelet' / 'basis_effects_raw.csv').exists() else None
    if basis is not None:
        parts.append(basis)
    return family_fdr(pd.concat(parts, ignore_index=True))


def basis_effects(run, B=2000):
    v = pd.read_parquet(Path(run) / 'frequency/video_features.parquet')
    feats = [f'wb_{b}_{k}_frac' for b in ('haar', 'db2', 'db4', 'sym4', 'coif1') for k in ('D1', 'D2', 'D3', 'A3')]
    rows = []
    for ds in DATASETS:
        d = v.dataset == ds
        rows += compare(v, d & (v.label_binary == 1), d & (v.label_binary == 0), feats, 'F-P305-BASIS', f'{ds}:spoof_vs_live', B, 42,
                        extra={'dataset': ds})
    df = pd.DataFrame(rows)
    C.atomic_write_df(Path(run) / 'wavelet' / 'basis_effects_raw.csv', df)
    return df


def build(run, repo):
    run = Path(run)
    T = {}
    T['T01_TRAIN_inventory'] = t01_inventory(run, repo)
    T['T02_dataset_and_attack_distribution'] = t02_distribution(run)
    T['T03_mathematical_verification'] = _r(run, 'mathematical/P3_01_checks.csv')
    T['T04_wavelet_energy_statistics'] = _r(run, 'frequency/T04_wavelet_energy_statistics.csv')
    T['T05_datasetwise_frequency_statistics'] = _r(run, 'frequency/T05_datasetwise_frequency_statistics.csv')
    if not (run / 'wavelet' / 'basis_effects_raw.csv').exists():
        basis_effects(run)
    eff = effects_all(run)
    desc = _r(run, 'frequency/attackwise_descriptives.csv')
    T['T06_attackwise_frequency_statistics'] = pd.concat([
        desc[desc.level == 'attack_macro'].assign(record='descriptive'),
        eff[eff.family == 'F-P303-MACRO'].assign(record='effect_vs_within_dataset_live')], ignore_index=True)
    T['T07_raw_attack_statistics'] = pd.concat([
        desc[desc.level == 'attack_raw'].assign(record='descriptive'),
        eff[eff.family == 'F-P303-RAW'].assign(record='effect_vs_within_dataset_live')], ignore_index=True)
    prof = pd.concat([_r(run, f'frequency/profile_{n}.csv') for n in ('fft_radial_frac', 'fftw_radial_frac', 'fft_radial_density',
                                                                       'fft_orient_frac', 'prod_s_orient')], ignore_index=True)
    edges = {k: (k / 64, (k + 1) / 64) for k in range(32)}
    prof['bin_low_cyc_per_px'] = [edges[b][0] if a != 'fft_orient_frac' and a != 'prod_s_orient' else np.nan for a, b in zip(prof.array, prof.bin)]
    prof['bin_high_cyc_per_px'] = [edges[b][1] if a != 'fft_orient_frac' and a != 'prod_s_orient' else np.nan for a, b in zip(prof.array, prof.bin)]
    T['T08_radial_spectral_statistics'] = prof
    T['T09_highpass_statistics'] = _r(run, 'frequency/T09_highpass_statistics.csv')
    T['T10_subband_probe_results'] = _r(run, 'probes/T10_subband_probe_results.csv')
    T['T11_probe_fold_details'] = _r(run, 'probes/T11_probe_fold_details.csv')
    cd = _r(run, 'probes/T12_probe_cross_domain_raw.csv')
    g = cd.groupby(['model', 'rep', 'variant', 'direction'])
    t12 = g.agg(auc_mean=('auc', 'mean'), auc_sd=('auc', 'std'), eer_mean=('eer', 'mean'), acer_mean=('acer', 'mean'),
                balanced_accuracy_mean=('balanced_accuracy', 'mean'), video_auc_mean=('video_auc', 'mean'),
                train_auc_mean=('train_auc', 'mean'), n_seeds=('seed', 'nunique'), n_fit=('n_fit', 'first'), n_test=('n_test', 'first')).reset_index()
    ds = _r(run, 'probes/dataset_identity_probe_raw.csv').groupby(['rep', 'variant']).agg(
        auc_mean=('macro_auc_ovr', 'mean'), auc_sd=('macro_auc_ovr', 'std'), balanced_accuracy_mean=('balanced_accuracy', 'mean'),
        n_seeds=('seed', 'nunique')).reset_index().assign(model='lr', direction='DATASET_IDENTITY_3class_groupCV')
    T['T12_probe_cross_domain_results'] = pd.concat([t12, ds], ignore_index=True)
    T['T13_wavelet_basis_properties'] = _r(run, 'wavelet/T13_basis_properties.csv')
    rec = _r(run, 'wavelet/reconstruction_runtime.csv')
    bnd = _r(run, 'wavelet/boundary_sensitivity.csv')
    syn = _r(run, 'wavelet/synthesis_gains.csv')
    v = pd.read_parquet(run / 'frequency/video_features.parquet')
    bp = _r(run, 'probes/basis_energy_probe.csv').groupby('basis').agg(basis_probe_auc_mean=('auc_mean', 'mean'), basis_probe_auc_sd_over_seeds=('auc_mean', 'std')).reset_index()
    pop = []
    for b in ('haar', 'db2', 'db4', 'sym4', 'coif1'):
        r = {'basis': b}
        for k in ('D1', 'D2', 'D3', 'A3'):
            for lab in (0, 1):
                r[f'{k}_frac_median_label{lab}'] = float(v[v.label_binary == lab][f'wb_{b}_{k}_frac'].median())
        r['reflect_coef_energy_ratio_median'] = float(v[f'wb_{b}_reflect_coef_energy_ratio'].median())
        r['reflect_coef_energy_ratio_max_abs_dev'] = float((v[f'wb_{b}_reflect_coef_energy_ratio'] - 1).abs().max())
        pop.append(r)
    t14 = rec[rec.level == 1].merge(bnd, on='basis').merge(syn[syn.level == 1].drop(columns='level'), on='basis').merge(pd.DataFrame(pop), on='basis').merge(bp, on='basis')
    beff = eff[eff.family == 'F-P305-BASIS']
    for b in ('haar', 'db2', 'db4', 'sym4', 'coif1'):
        for ds_ in DATASETS:
            x = beff[(beff.feature == f'wb_{b}_D1_frac') & (beff.dataset == ds_)]
            t14.loc[t14.basis == b, f'cliffs_delta_D1_frac_{ds_}'] = float(x.cliffs_delta.iloc[0]) if len(x) else np.nan
    mba = _r(run, 'wavelet/matched_budget_approximation.csv')
    m1 = mba[mba.level == 1].groupby(['basis', 'budget']).relative_squared_error.mean().unstack('budget').add_prefix('lib_mean_rel_err_L1_').reset_index()
    T['T14_wavelet_basis_comparison'] = t14.merge(m1, on='basis')
    props = _r(run, 'wavelet/T13_basis_properties.csv')
    pe = _r(run, 'wavelet/projection_error_library.csv')
    pe_m = pe.groupby(['basis', 'level']).agg(lib_mean_unreachable_fraction=('unreachable_fraction_unbounded', 'mean'),
                                               lib_median_unreachable_fraction=('unreachable_fraction_unbounded', 'median'),
                                               lib_mean_rel_err_box_alpha015=('rel_error_box_alpha0.15_unit_rms', 'mean'),
                                               monotone_all=('monotone_vs_previous_level', 'all')).reset_index()
    sh = _r(run, 'wavelet/T16_shift_sensitivity.csv')
    shc = sh[sh['mode'] == 'periodization_circular_controlled'].groupby(['basis', 'level']).rel_change_detail_energy_mean.mean().rename('shift_rel_change_mean_over_shifts').reset_index()
    pp = props[props['mode'] == 'periodization'][['basis', 'level', 'final_approx_size', 'detail_sizes_per_level', 'coef_count_per_channel', 'redundancy_ratio']]
    pr = props[props['mode'] == 'reflect'][['basis', 'level', 'coef_count_per_channel', 'redundancy_ratio']].rename(columns={'coef_count_per_channel': 'coef_count_reflect', 'redundancy_ratio': 'redundancy_reflect'})
    energy = []
    for b in ('haar', 'db2', 'db4', 'sym4', 'coif1'):
        for lv in (1, 2, 3):
            det = sum(v[f'wb_{b}_D{k}_frac'] for k in range(1, lv + 1))
            energy.append({'basis': b, 'level': lv, 'editable_detail_energy_frac_median_live': float(det[v.label_binary == 0].median()),
                           'editable_detail_energy_frac_median_spoof': float(det[v.label_binary == 1].median())})
    t15 = pp.merge(pr, on=['basis', 'level']).merge(rec, on=['basis', 'level']).merge(syn, on=['basis', 'level']).merge(pe_m, on=['basis', 'level']).merge(shc, on=['basis', 'level']).merge(pd.DataFrame(energy), on=['basis', 'level'])
    T['T15_decomposition_level_comparison'] = t15
    T['T16_shift_sensitivity'] = sh
    T['T17_ground_truth_residual_library'] = _r(run, 'approximation/T17_ground_truth_residual_library.csv')
    cdm = pd.read_parquet(run / 'approximation/coefficient_domain.parquet')
    bg = pd.read_parquet(run / 'approximation/background_stages.parquet')
    bgs = bg.groupby(['residual_id', 'magnitude_rms', 'gamma', 'alpha', 'stage']).agg(
        rel_err_vs_r_star_mean=('rel_err_vs_r_star', 'mean'), rel_err_vs_r_star_max=('rel_err_vs_r_star', 'max'),
        out_of_range_frac_mean=('out_of_range_frac', 'mean'), block_mean_drift_max=('block_mean_drift_max', 'max'),
        block_mean_drift_mean_abs=('block_mean_drift_mean_abs', 'mean'), psnr_mean_db=('psnr_vs_target_db', 'mean'),
        n_backgrounds=('bg_index', 'nunique')).reset_index()
    wide = bgs.pivot_table(index=['residual_id', 'magnitude_rms', 'gamma', 'alpha'], columns='stage',
                           values=['rel_err_vs_r_star_mean', 'out_of_range_frac_mean', 'block_mean_drift_max', 'psnr_mean_db'])
    wide.columns = [f'bg_{a}__{b}' for a, b in wide.columns]
    wide = wide.reset_index()
    t18 = cdm[(cdm.gamma == 0.0) & (cdm.alpha == 0.15)].merge(wide, on=['residual_id', 'magnitude_rms', 'gamma', 'alpha'], how='left')
    T['T18_artifact_approximation_error'] = t18
    main = cdm[cdm.grid == 'MAIN_FROZEN_VALUES']

    def summarise(df, by):
        return df.groupby(by).agg(rel_err_mean=('relative_squared_error', 'mean'), rel_err_median=('relative_squared_error', 'median'),
                                  rel_err_max=('relative_squared_error', 'max'), retained_energy_mean=('retained_energy_fraction', 'mean'),
                                  LL_error_mean=('LL_error', 'mean'), HF_budget_error_mean=('HF_budget_error', 'mean'),
                                  rhat_block_mean_drift_max=('rhat_block_mean_drift_max', 'max'), rhat_linf_max=('rhat_linf', 'max'),
                                  linf_bound=('linf_bound', 'first'), rmse_bound=('rmse_bound', 'first'),
                                  block_mean_drift_bound=('block_mean_drift_bound', 'first'), n_residuals=('residual_id', 'nunique')).reset_index()
    g19 = cdm[(cdm.alpha == 0.15)]
    t19 = summarise(g19, ['gamma', 'magnitude_rms', 'family', 'grid'])
    t19all = summarise(g19, ['gamma', 'magnitude_rms', 'grid']).assign(family='ALL_LIBRARY')
    bgx = bg[(bg.alpha == 0.15) & (bg.grid == 'MAIN_FROZEN_VALUES')].groupby(['gamma', 'magnitude_rms', 'stage']).agg(
        bg_block_mean_drift_max=('block_mean_drift_max', 'max'), bg_block_mean_drift_mean=('block_mean_drift_mean_abs', 'mean'),
        bg_out_of_range_frac_mean=('out_of_range_frac', 'mean'), bg_rel_err_mean=('rel_err_vs_r_star', 'mean'),
        bg_psnr_mean_db=('psnr_vs_target_db', 'mean')).reset_index()
    bgx = bgx.pivot_table(index=['gamma', 'magnitude_rms'], columns='stage').reset_index()
    bgx.columns = ['__'.join(c).strip('_') if isinstance(c, tuple) else c for c in bgx.columns]
    T['T19_gamma_sensitivity'] = pd.concat([t19all, t19], ignore_index=True).merge(bgx, on=['gamma', 'magnitude_rms'], how='left')
    g20 = cdm[cdm.gamma == 0.0]
    t20 = pd.concat([summarise(g20, ['alpha', 'magnitude_rms', 'grid']).assign(family='ALL_LIBRARY'),
                     summarise(g20, ['alpha', 'magnitude_rms', 'family', 'grid'])], ignore_index=True)
    bga = bg[bg.gamma == 0.0].groupby(['alpha', 'magnitude_rms', 'stage']).agg(bg_out_of_range_frac_mean=('out_of_range_frac', 'mean'),
                                                                               bg_rel_err_mean=('rel_err_vs_r_star', 'mean'),
                                                                               bg_block_mean_drift_max=('block_mean_drift_max', 'max')).reset_index()
    bga = bga.pivot_table(index=['alpha', 'magnitude_rms'], columns='stage').reset_index()
    bga.columns = ['__'.join(c).strip('_') if isinstance(c, tuple) else c for c in bga.columns]
    T['T20_residual_budget_sensitivity'] = t20.merge(bga, on=['alpha', 'magnitude_rms'], how='left')
    T['T21_numerical_precision'] = _r(run, 'numerical/T21_numerical_precision.csv')
    ex = pd.read_parquet(run / 'numerical/export_stages.parquet')
    T['T22_export_LL_drift'] = ex.groupby(['residual', 'gamma', 'alpha', 'stage']).agg(
        n_backgrounds=('background_sample_id', 'nunique'), LL_coef_err_max=('LL_coef_err_max', 'max'), LL_coef_err_rms_mean=('LL_coef_err_rms', 'mean'),
        LL_rel_err_mean=('LL_rel_err', 'mean'), block_mean_drift_max=('block_mean_drift_max', 'max'),
        block_mean_drift_mean_abs=('block_mean_drift_mean_abs', 'mean'), pixel_rmse_vs_native_mean=('pixel_rmse_vs_native', 'mean'),
        max_pixel_vs_native=('max_pixel_vs_native', 'max'), detail_energy_rel_change_mean=('detail_energy_rel_change_vs_native', 'mean'),
        frac_modified_vs_native_mean=('frac_modified_vs_native', 'mean'), frac_clipped_mean=('frac_clipped_vs_native', 'mean'),
        out_of_range_frac_mean=('out_of_range_frac', 'mean')).reset_index().assign(
        block_mean_drift_max_lsb=lambda d: d.block_mean_drift_max * 127.5, bound_gamma_drift_normalized=lambda d: d.gamma * 0.05 / 2)
    T['T23_statistical_effect_sizes'] = eff
    return T


DICTIONARY = {
    'T01_TRAIN_inventory': ('Eligible TRAIN population per dataset (allowlist + measured decode/integrity)', 'dataset', 'counts', 'P3-A'),
    'T02_dataset_and_attack_distribution': ('Frames/videos/groups per dataset x attack_macro x attack_raw', 'dataset x attack', 'counts', 'P3-A'),
    'T03_mathematical_verification': ('Every P3.01 check: value vs frozen tolerance/derived bound, PASS/FAIL', 'synthetic fixture', 'normalized units [-1,1] unless stated', 'P3.01'),
    'T04_wavelet_energy_statistics': ('Haar subband energies/ratios/coefficient stats, video-level descriptives', 'video (mean of frames) -> dataset x label; pooled video-weighted and dataset-balanced', 'energy = sum of squared normalized coefficients', 'P3.02'),
    'T05_datasetwise_frequency_statistics': ('Primary + Fourier features, video-level descriptives', 'video -> dataset x label', 'cycles/pixel for radii', 'P3.02'),
    'T06_attackwise_frequency_statistics': ('Attack-macro descriptives and Cliff delta vs within-dataset live (cluster bootstrap CI, BH q)', 'video; groups = allocation groups', 'delta in [-1,1], positive = attack larger', 'P3.03'),
    'T07_raw_attack_statistics': ('Raw attack type descriptives and effects vs within-dataset live', 'video', 'as T06', 'P3.03'),
    'T08_radial_spectral_statistics': ('Mean radial / orientation spectral profiles with 95% cluster-bootstrap bands', 'video -> dataset x label', 'power fraction (dimensionless) or density', 'P3.02'),
    'T09_highpass_statistics': ('High-pass (production HP) statistics, video-level descriptives', 'video -> dataset x label', 'normalized units', 'P3.02'),
    'T10_subband_probe_results': ('Probe summary: mean/sd over folds x seeds; OOF AUC seed 42 with group-bootstrap CI', 'frame-level scores; video AUC by mean score', 'AUC higher = more separable; EER/ACER lower', 'P3.04'),
    'T11_probe_fold_details': ('Every fold of every probe', 'fold', 'as T10', 'P3.04'),
    'T12_probe_cross_domain_results': ('LODO, single-source transfer and dataset-identity probes', 'frame scores', 'AUC', 'P3.04'),
    'T13_wavelet_basis_properties': ('Basis filter properties and coefficient geometry per level/mode', 'basis x level x mode', 'counts', 'P3.05'),
    'T14_wavelet_basis_comparison': ('Level-1 basis comparison: reconstruction, runtime, energy ratio, boundary, synthesis gains, effects, probe AUC, approximation', 'basis', 'mixed (see column names)', 'P3.05'),
    'T15_decomposition_level_comparison': ('Basis x level matrix', 'basis x level', 'mixed', 'P3.06'),
    'T16_shift_sensitivity': ('Relative detail-energy change under 1-px shifts', 'basis x level x shift x mode; mean over 96 backgrounds', 'dimensionless', 'P3.05/P3.06'),
    'T17_ground_truth_residual_library': ('Controlled residual library and its Haar energy split', 'residual (unit RMS)', 'fractions', 'P3.08'),
    'T18_artifact_approximation_error': ('Constrained approximation at gamma=0, alpha=0.15 (coefficient + background stages)', 'residual x magnitude', 'squared error in normalized units^2; rel = / ||r||^2', 'P3.08'),
    'T19_gamma_sensitivity': ('gamma sweep at alpha=0.15 (frozen values + labelled extension)', 'family / library x magnitude x gamma', 'as T18', 'P3.09'),
    'T20_residual_budget_sensitivity': ('alpha sweep at gamma=0 (frozen curriculum values + labelled extension)', 'family / library x magnitude x alpha', 'as T18', 'P3.09'),
    'T21_numerical_precision': ('Precision paths: fp64 reference, fp32 production, autocast boundaries, exploratory fp16/bf16 stress', 'source x precision x metric', 'normalized units', 'P3.10'),
    'T22_export_LL_drift': ('Export stages (native, clipped, uint8/PNG, reference projection) vs target LL', 'residual x config x stage; over backgrounds', 'normalized units; *_lsb in 8-bit levels', 'P3.10'),
    'T23_statistical_effect_sizes': ('All declared comparison families with BH-FDR q', 'video; group-level tests', 'Cliff delta, Hedges g, p, q', 'P3.02/03/05'),
    'T24_research_hypothesis_evidence': ('RQ1-RQ13 answers with evidence class and pointers', 'research question', 'text', 'report'),
    'T25_experiment_completion_registry': ('Honest execution status per experiment', 'experiment', 'status', 'registry'),
    'T26_limitations_and_blockers': ('Limitations, blockers and deviations', 'item', 'text', 'report'),
}


def dictionary_rows(tables):
    rows = []
    for name, df in tables.items():
        meaning, agg, units, src = DICTIONARY[name]
        for c in df.columns:
            direction = ''
            lc = c.lower()
            if 'auc' in lc or 'balanced_accuracy' in lc or 'f1' in lc:
                direction = 'higher = better separation'
            elif any(k in lc for k in ('eer', 'acer', 'apcer', 'bpcer', 'err', 'drift', 'error')):
                direction = 'lower = better / smaller deviation'
            elif 'cliffs_delta' in lc or 'hedges' in lc:
                direction = 'sign: positive = case (spoof/attack) larger'
            rows.append({'table': name, 'table_meaning': meaning, 'aggregation_level': agg, 'units': units, 'source_experiment': src,
                         'column': c, 'dtype': str(df[c].dtype), 'metric_direction': direction,
                         'missing_value_semantics': 'NaN/empty = not computable (e.g. INSUFFICIENT_SUPPORT, undefined kurtosis); BLOCKED/N/A strings are explicit statuses',
                         'statistical_interpretation': 'exploratory TRAIN-only association; not causal; see report Ch.14' if src.startswith('P3.0') else ''})
    return pd.DataFrame(rows)


def write(tables, out_dir, xlsx_path):
    out_dir = Path(out_dir)
    hashes = {}
    for name, df in tables.items():
        p = out_dir / f'{name}.csv'
        C.atomic_write_df(p, df)
        hashes[name] = C.sha256_file(p)
    dic = dictionary_rows(tables)
    C.atomic_write_df(out_dir / 'TABLE_DICTIONARY.csv', dic)
    import openpyxl  # noqa: F401
    tmp = Path(str(xlsx_path) + '.tmp.xlsx')
    with pd.ExcelWriter(tmp, engine='openpyxl') as xw:
        pd.DataFrame([{'table': k, 'meaning': DICTIONARY[k][0], 'source_experiment': DICTIONARY[k][3], 'rows': len(v), 'csv_sha256': hashes.get(k, '')}
                      for k, v in tables.items()]).to_excel(xw, sheet_name='INDEX', index=False)
        for name, df in tables.items():
            d = df.copy()
            if len(d) > 1_000_000:
                d = d.head(1_000_000)
            d.to_excel(xw, sheet_name=name[:31], index=False)
        dic.to_excel(xw, sheet_name='DICTIONARY', index=False)
    tmp.replace(xlsx_path)
    return hashes
