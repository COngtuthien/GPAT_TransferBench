#!/usr/bin/env python
"""Independent scientific audit of a GPAT Phase 3A/B run root.

Deliberately imports NOTHING from the research package (p3): every check re-derives its evidence from the run's
files, the frozen manifests and the repository. It never trusts the runner's completion flags alone.

Modes: --mode host  (run root + host repo clone + manifests; writes the audit files)
       --mode local (synced copy on the workstation: protected files vs git HEAD + evidence hash re-verification)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

PROTECTED_GLOBS = ['methods/gpat/*.py', 'configs/frozen/*.yaml', 'configs/methods/*.yaml', 'configs/amendments/gpat_*.yaml',
                   'manifests/*.parquet', 'manifests/*.json', 'frozen_config_snapshot/**/*']
REQUIRED_TABLES = [f'T{i:02d}' for i in range(1, 27)]
REQUIRED_FIGURES = [f'F{i:02d}' for i in range(1, 24)]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class Audit:
    def __init__(self):
        self.results = []

    def check(self, cid, title, ok, evidence, severity='CRITICAL'):
        self.results.append({'id': cid, 'title': title, 'status': 'PASS' if ok else 'FAIL', 'severity': severity, 'evidence': evidence})
        print(f'{cid} {"PASS" if ok else "FAIL"} {title}: {str(evidence)[:200]}', flush=True)
        return ok


def cliffs(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    # independent O(n*m) chunked implementation (different algorithm from the research package)
    gt = lt = 0
    for i in range(0, len(x), 256):
        d = x[i:i + 256, None] - y[None, :]
        gt += (d > 0).sum()
        lt += (d < 0).sum()
    return (gt - lt) / (len(x) * len(y))


def auc(y, s):
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, float)
    pos, neg = s[y], s[~y]
    # Mann-Whitney via sorting with tie averaging (independent of the research package's scipy rankdata path)
    order = np.argsort(np.concatenate([pos, neg]), kind='mergesort')
    allv = np.concatenate([pos, neg])[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def historical_listing(runtime_root):
    """path, size, mtime_ns of every file under the historical runtime roots (runs/, qualification/); no content read."""
    import os
    rows = []
    for top in ('runs', 'qualification'):
        base = Path(runtime_root) / top
        for dp, dn, fn in os.walk(base):
            dn.sort()
            for f in sorted(fn):
                p = Path(dp) / f
                try:
                    st = p.lstat()
                except FileNotFoundError:
                    continue
                rows.append(f'{p.relative_to(runtime_root).as_posix()}\t{st.st_size}\t{st.st_mtime_ns}')
    return rows


def host_audit(run, repo, A, runtime_root=None):
    run, repo = Path(run), Path(repo)
    # A01/A02 protected production + frozen configs unchanged (vs preflight snapshot and vs expected boundary hashes)
    before = json.loads((run / 'audit/PROTECTED_FILES_BEFORE.json').read_text())
    after = {}
    for g in PROTECTED_GLOBS:
        for p in sorted(repo.glob(g)):
            if p.is_file():
                after[p.relative_to(repo).as_posix()] = sha(p)
    changed = sorted(k for k in set(before['sha256']) | set(after) if before['sha256'].get(k) != after.get(k))
    git_porcelain = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'], capture_output=True, text=True).stdout.strip()
    git_head = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    ba = {'repo_root': str(repo), 'before_utc': before['utc'], 'before_git': before['git'], 'after_git_head': git_head,
          'after_git_porcelain': git_porcelain, 'n_files': len(after), 'changed': changed,
          'files': {k: {'before': before['sha256'].get(k), 'after': after.get(k)} for k in sorted(set(before['sha256']) | set(after))}}
    (run / 'audit/PROTECTED_FILES_BEFORE_AFTER.json').write_text(json.dumps(ba, indent=2, sort_keys=True) + '\n')
    A.check('A01', 'Protected production/frozen/manifest files unchanged during the run', not changed and git_porcelain == '',
            {'n_files': len(after), 'changed': changed, 'git_porcelain': git_porcelain})
    exp = json.loads((run.parent.parent / 'code/configs/expected_production_hashes.json').read_text()) if (run.parent.parent / 'code/configs/expected_production_hashes.json').exists() else None
    if exp is None:
        exp = json.loads(Path(__file__).resolve().parents[1].joinpath('configs/expected_production_hashes.json').read_text())
    mism = {f: (h, sha(repo / f)) for f, h in exp['files'].items() if sha(repo / f) != h}
    frozen = {p: after.get(p) for p in after if p.startswith(('configs/frozen/', 'configs/methods/gpat', 'methods/gpat/'))}
    A.check('A02', 'Production GPAT modules identical to the pre-TEST boundary 1af2c32 blobs; frozen configs untouched',
            not mism and not [c for c in changed if c.startswith(('configs/', 'methods/'))],
            {'mismatches': mism, 'n_frozen_files_checked': len(frozen)})
    # A03 historical outputs: research outputs live only under the isolated root; run root contains no symlink escapes
    escapes = [str(p) for p in run.rglob('*') if p.is_symlink()]
    A.check('A03', 'Run root isolated (no symlinks; outside the production run roots)', not escapes and 'student20261_gpat_phase3' in str(run),
            {'symlinks': escapes[:5], 'run_root': str(run)})
    if runtime_root:
        bf = run / 'audit/HISTORICAL_OUTPUTS_STAT_BEFORE.tsv'
        now = historical_listing(runtime_root)
        (run / 'audit/HISTORICAL_OUTPUTS_STAT_AFTER.tsv').write_text('\n'.join(now) + '\n')
        before_rows = bf.read_text().splitlines() if bf.exists() else None
        diff = sorted(set(before_rows) ^ set(now)) if before_rows is not None else ['NO_BEFORE_SNAPSHOT']
        A.check('A03b', 'Historical runtime outputs (runs/, qualification/) unchanged: identical path/size/mtime listing before vs after',
                before_rows is not None and not diff, {'n_files': len(now), 'differences': diff[:10]})
    # A04/A05 data access
    import pyarrow.parquet as pq
    train = pq.read_table(repo / 'manifests/split_v1.parquet', columns=['sample_id', 'split', 'allocation_group_id', 'video_id'],
                          filters=[('split', '==', 'TRAIN')]).to_pandas()
    allow = pd.read_parquet(run / 'manifests/TRAIN_ALLOWLIST.parquet')
    asha = (run / 'audit/TRAIN_ALLOWLIST_SHA256.txt').read_text().split()[0]
    A.check('A05', 'Allowlist is a subset of split_v1 TRAIN, hash matches the recorded value', set(allow.sample_id) <= set(train.sample_id)
            and asha == sha(run / 'manifests/TRAIN_ALLOWLIST.parquet') and (allow.split == 'TRAIN').all(),
            {'allowlist_rows': len(allow), 'train_rows': len(train), 'is_full_train': set(allow.sample_id) == set(train.sample_id)})
    reads, rejects, bad = 0, [], []
    al = set(allow.sample_id)
    with open(run / 'audit/DATA_ACCESS_LOG.jsonl') as f:
        for line in f:
            r = json.loads(line)
            if r['event'] == 'READ':
                reads += 1
                if r['sample_id'] not in al:
                    bad.append(r['sample_id'])
            else:
                rejects.append(r)
    feat = pd.read_parquet(run / 'frequency/image_features.parquet', columns=['sample_id', 'dataset', 'video_id', 'allocation_group_id'])
    bg = pd.read_csv(run / 'manifests/backgrounds.csv')
    bg_ok = set(bg.sample_id) <= set(allow[allow.label_binary == 0].sample_id)
    A.check('A04', 'Every logged image access is an allowlisted TRAIN sample; no rejected access in the real run; features/backgrounds within allowlist',
            not bad and not rejects and set(feat.sample_id) <= al and bg_ok and reads >= len(feat),
            {'reads': reads, 'non_allowlisted_reads': len(bad), 'rejections': len(rejects), 'feature_rows': len(feat),
             'backgrounds_live_train': bg_ok})
    fw = json.loads((run / 'audit/FIREWALL_VALIDATION.json').read_text())
    A.check('A04b', 'Firewall negative tests (synthetic fixtures) all behave as specified', fw['all_pass'] and len(fw['cases']) >= 10,
            {'cases': len(fw['cases'])})
    # A06 folds
    fa = pd.read_parquet(run / 'probes/fold_assignments.parquet')
    issues = []
    for (sc, sd), g in fa.groupby(['scope', 'seed']):
        n_f = g.groupby('allocation_group_id').fold.nunique()
        if (n_f > 1).any():
            issues.append((sc, sd, 'group in >1 fold'))
        if (g.fold < 0).any():
            issues.append((sc, sd, 'unassigned'))
    lab = allow.set_index('sample_id').label_binary
    for (sc, sd, fo), g in fa.groupby(['scope', 'seed', 'fold']):
        if lab.loc[g.sample_id].nunique() != 2:
            issues.append((sc, sd, fo, 'single-class fold'))
    A.check('A06', 'Diagnostic CV folds: every allocation group in exactly one fold; both classes in every held-out fold', not issues,
            {'issues': issues[:10], 'n_scope_seed': fa.groupby(['scope', 'seed']).ngroups})
    # A09 aggregates match underlying records (independent recomputation)
    imgf = pd.read_parquet(run / 'frequency/image_features.parquet', columns=['dataset', 'video_id', 'label_binary', 'HF_ratio_centered', 'fft_centroid', 'hp_rms'])
    vid = pd.read_parquet(run / 'frequency/video_features.parquet')
    m = imgf.groupby(['dataset', 'video_id'])[['HF_ratio_centered', 'fft_centroid', 'hp_rms']].mean().reset_index().merge(
        vid[['dataset', 'video_id', 'HF_ratio_centered', 'fft_centroid', 'hp_rms']], on=['dataset', 'video_id'], suffixes=('_re', ''))
    agg_err = max(float((m[f + '_re'] - m[f]).abs().max()) for f in ('HF_ratio_centered', 'fft_centroid', 'hp_rms'))
    t5 = pd.read_csv(run / 'tables/T05_datasetwise_frequency_statistics.csv')
    t5err = 0.0
    for ds in vid.dataset.unique():
        for lb in (0, 1):
            x = vid[(vid.dataset == ds) & (vid.label_binary == lb)].HF_ratio_centered
            row = t5[(t5.dataset == ds) & (t5.label_binary == lb) & (t5.feature == 'HF_ratio_centered')].iloc[0]
            t5err = max(t5err, abs(row['mean'] - x.mean()), abs(row['median'] - x.median()))
    t23 = pd.read_csv(run / 'tables/T23_statistical_effect_sizes.csv')
    derr = 0.0
    for ds in vid.dataset.unique():
        for f in ('HF_ratio_centered', 'fft_centroid', 'hp_rms'):
            s = vid[vid.dataset == ds]
            d = cliffs(s[s.label_binary == 1][f], s[s.label_binary == 0][f])
            row = t23[(t23.family == 'F-P302') & (t23.dataset == ds) & (t23.feature == f)].iloc[0]
            derr = max(derr, abs(d - row.cliffs_delta))
    t10 = pd.read_csv(run / 'tables/T10_subband_probe_results.csv')
    t11 = pd.read_csv(run / 'tables/T11_probe_fold_details.csv')
    re10 = t11.groupby(['model', 'rep', 'variant', 'scope']).auc.mean().reset_index().merge(t10[['model', 'rep', 'variant', 'scope', 'auc_mean']])
    aerr = float((re10.auc - re10.auc_mean).abs().max())
    cd = pd.read_parquet(run / 'approximation/coefficient_domain.parquet')
    t19 = pd.read_csv(run / 'tables/T19_gamma_sensitivity.csv')
    x = t19[(t19.family == 'ALL_LIBRARY') & (t19.gamma == 0.0) & (t19.magnitude_rms == 0.1)].rel_err_mean.iloc[0]
    y = cd[(cd.gamma == 0.0) & (cd.alpha == 0.15) & (cd.magnitude_rms == 0.1)].relative_squared_error.mean()
    ferr = float((cd.squared_error - cd.E_min_formula).abs().max() / max(cd.squared_error.abs().max(), 1e-30))
    A.check('A09', 'Aggregates match underlying records (video means, T05, Cliff deltas re-derived, T10 from T11, T19 from coefficients, E_min formula)',
            agg_err < 1e-10 and t5err < 1e-10 and derr < 1e-10 and aerr < 1e-10 and abs(x - y) < 1e-12 and ferr < 1e-9,
            {'video_mean_err': agg_err, 'T05_err': t5err, 'cliffs_delta_err': derr, 'T10_vs_T11_err': aerr, 'T19_err': abs(x - y), 'E_min_rel_err': ferr})
    # OOF AUC re-derivation is not possible without stored scores; the fold-level AUCs are re-aggregated above.
    return {'allow': allow, 'feat': feat}


RESTRICTED_PREFIXES = ('figures/F02', 'figures/data/F02', 'logs/access_parts/')


def restricted(rel):
    return rel.startswith(RESTRICTED_PREFIXES)


def common_audit(run, A, mode):
    run = Path(run)
    # A07/A08 table schemas and finiteness
    dic = pd.read_csv(run / 'tables/TABLE_DICTIONARY.csv')
    problems = []
    present = sorted(p.stem for p in (run / 'tables').glob('T*.csv'))
    for t in REQUIRED_TABLES:
        cands = [p for p in present if p.startswith(t + '_')]
        if len(cands) != 1:
            problems.append(f'{t}: {len(cands)} files')
            continue
        df = pd.read_csv(run / 'tables' / f'{cands[0]}.csv')
        if df.empty:
            problems.append(f'{t}: empty')
        dcols = set(dic[dic.table == cands[0]].column)
        if dcols and dcols != set(df.columns):
            problems.append(f'{t}: dictionary/column mismatch')
        num = df.select_dtypes(include=[np.number])
        inf = int(np.isinf(num.to_numpy(dtype=float)).sum()) if not num.empty else 0
        if inf and t not in ('T19', 'T20', 'T22', 'T18'):     # psnr may be +inf for zero perturbation (documented)
            problems.append(f'{t}: {inf} inf values')
    A.check('A07', 'All 26 required tables present, non-empty, dictionary-consistent', not problems, {'problems': problems})
    # A08 finiteness of required metrics: NaN allowed only where an explicit status column explains it
    t10 = pd.read_csv(run / 'tables/T10_subband_probe_results.csv')
    t3 = pd.read_csv(run / 'tables/T03_mathematical_verification.csv')
    t23 = pd.read_csv(run / 'tables/T23_statistical_effect_sizes.csv')
    nan_eff = t23[t23.cliffs_delta.isna()]
    unexplained = t23[t23.ci_low.isna() & (t23.support == 'OK')]
    A.check('A08', 'Required metrics finite or explicitly unavailable', np.isfinite(t10.auc_mean).all() and np.isfinite(t3.value).all()
            and nan_eff.empty and unexplained.empty,
            {'t10_nonfinite_auc': int((~np.isfinite(t10.auc_mean)).sum()), 't23_nan_delta': len(nan_eff),
             't23_insufficient_support_rows': int((t23.support != 'OK').sum()), 'unexplained_nan_ci': len(unexplained)})
    # A10 figures vs data
    reg = json.loads((run / 'figures/FIGURE_REGISTRY.json').read_text())['figures']
    fprob = []
    ids = {e['figure'][:3]: e for e in reg}
    for f in REQUIRED_FIGURES:
        e = ids.get(f)
        if e is None:
            fprob.append(f'{f}: missing from registry')
            continue
        if e['status'] != 'AVAILABLE':
            fprob.append(f'{f}: {e["status"]}')
            continue
        for k in ('png', 'pdf'):
            if not (run / 'figures' / e[k]).exists() and not (mode == 'local' and e.get('contains_face_imagery')):
                fprob.append(f'{f}: {k} missing')
        if mode == 'local' and restricted('figures/' + e['data_csv']) and not (run / 'figures' / e['data_csv']).exists():
            continue
        if sha(run / 'figures' / e['data_csv']) != e['data_sha256']:
            fprob.append(f'{f}: plotting data hash mismatch')
    f11 = pd.read_csv(run / 'figures/data/F11_subband_probe_AUC.csv')
    m = f11.merge(t10, on=['model', 'rep', 'variant', 'scope'], suffixes=('_fig', ''))
    if (m.auc_mean_fig - m.auc_mean).abs().max() > 1e-12:
        fprob.append('F11 data differs from T10')
    f22 = pd.read_csv(run / 'figures/data/F21_float_vs_clipping_vs_uint8.csv')
    t22 = pd.read_csv(run / 'tables/T22_export_LL_drift.csv')
    if len(f22) != len(t22) or (f22.block_mean_drift_max - t22.block_mean_drift_max).abs().max() > 1e-15:
        fprob.append('F21 data differs from T22')
    A.check('A10', 'All 23 figures registered with PNG+PDF; plotting data hashes match; spot checks vs tables', not fprob, {'problems': fprob})
    # A11 bounds vs assumptions
    bad = t3[t3.status != 'PASS']
    stress = t3[t3.check_id == 'M09_bounds_stress']
    bound_ok = True
    for _, r in stress[stress.metric.str.endswith(' linf')].iterrows():
        g = float(re.search(r'gamma=([0-9.]+)', r.metric).group(1))
        bound_ok &= r.value <= (g * 0.05 + 3 * 0.15) / 2 + 1e-6
    for _, r in stress[stress.metric.str.endswith(' rmse')].iterrows():
        g = float(re.search(r'gamma=([0-9.]+)', r.metric).group(1))
        bound_ok &= r.value <= math.sqrt((g * 0.05) ** 2 + 3 * 0.15 ** 2) / 2 + 1e-6
    t14 = pd.read_csv(run / 'tables/T14_wavelet_basis_comparison.csv').set_index('basis')
    haar_gain = abs(t14.loc['haar', 'linf_gain_sum_abs_atoms'] - 1.5) < 1e-9
    others_distinct = all(abs(t14.loc[b, 'linf_gain_sum_abs_atoms'] - 1.5) > 1e-3 for b in ('db2', 'db4', 'sym4', 'coif1'))
    t15 = pd.read_csv(run / 'tables/T15_decomposition_level_comparison.csv')
    mono = bool(t15.monotone_all.all())
    A.check('A11', 'Bounds re-verified against assumptions: all T03 checks PASS, stress values within closed-form bounds; Haar bound (1.5 alpha) '
            'not transferred to other bases; nesting monotonicity', bad.empty and bound_ok and haar_gain and others_distinct and mono,
            {'t03_failures': bad[['check_id', 'metric', 'value']].to_dict('records')[:10], 'haar_linf_gain_is_1.5': haar_gain,
             'non_haar_gains_differ': others_distinct, 'level_monotone': mono})
    # A12 experiment registry honesty
    reg = json.loads((run / 'audit/EXPERIMENT_REGISTRY.json').read_text())
    required_outputs = {'P3.01': ['mathematical/P3_01_checks.csv'], 'P3.02': ['frequency/video_features.parquet', 'tables/T05_datasetwise_frequency_statistics.csv'],
                        'P3.03': ['frequency/effects_P303_macro_raw.csv'], 'P3.04': ['probes/T10_subband_probe_results.csv'],
                        'P3.05': ['wavelet/T13_basis_properties.csv'], 'P3.06': ['wavelet/projection_error_library.csv'],
                        'P3.08': ['approximation/coefficient_domain.parquet'], 'P3.09': ['tables/T19_gamma_sensitivity.csv'],
                        'P3.10': ['numerical/export_stages.parquet'], 'P3-A': ['manifests/TRAIN_ALLOWLIST.parquet']}
    rprob = []
    for e in reg['experiments']:
        if e['status'] == 'COMPLETED':
            for o in required_outputs.get(e['id'], []):
                if not (run / o).exists() or (run / o).stat().st_size == 0:
                    rprob.append(f'{e["id"]}: {o} missing')
        elif not e.get('reason'):
            rprob.append(f'{e["id"]}: non-completed without reason')
    stages = {p.stem: json.loads(p.read_text())['status'] for p in (run / 'logs/stages').glob('*.json')}
    for e in reg['experiments']:
        for st in e.get('stages', []):
            if e['status'] == 'COMPLETED' and stages.get(st) != 'COMPLETED':
                rprob.append(f'{e["id"]}: stage {st} is {stages.get(st)}')
    A.check('A12', 'Every mandatory experiment has an honest status backed by its outputs and stage records', not rprob, {'problems': rprob, 'stages': stages})
    # A13 conclusions match evidence: recompute every claim
    claims = json.loads((run / 'reports/claims.json').read_text())
    cprob = []
    report = (run / 'reports/GPAT_PHASE3_COMPLETE_REPORT.md').read_text()
    for c in claims:
        df = pd.read_csv(run / c['table']) if c['table'].endswith('.csv') else pd.read_parquet(run / c['table'])
        sel = df
        for k, v in c['where'].items():
            sel = sel[sel[k].astype(str) == str(v)]
        if c.get('agg') == 'mean':
            val = float(sel[c['column']].mean())
        elif c.get('agg') == 'max':
            val = float(sel[c['column']].max())
        elif c.get('agg') == 'min':
            val = float(sel[c['column']].min())
        elif c.get('agg') == 'sum':
            val = float(sel[c['column']].sum())
        elif c.get('agg') == 'count':
            val = float(len(sel))
        else:
            if len(sel) != 1:
                cprob.append(f'{c["id"]}: selector matched {len(sel)} rows')
                continue
            val = float(sel[c['column']].iloc[0])
        if not np.isclose(val, c['value'], rtol=1e-9, atol=1e-12, equal_nan=True):
            cprob.append(f'{c["id"]}: claim {c["value"]} vs recomputed {val}')
        if c['text'] not in report:
            cprob.append(f'{c["id"]}: claim text not found in report')
    A.check('A13', 'Every quantitative claim in the report re-derives from its source table', not cprob and len(claims) >= 30,
            {'n_claims': len(claims), 'problems': cprob[:10]})
    # A14 no fabricated results: evidence hash chain + every table row count > 0 + tables derive from run files
    ev = (run / 'audit/EVIDENCE_SHA256.txt').read_text().splitlines()
    eprob = []
    n_restricted_absent = 0
    for line in ev:
        h, p = line.split('  ', 1)
        if p.startswith('audit/PHASE3_INDEPENDENT_AUDIT') or p == 'audit/EVIDENCE_SHA256.txt':
            continue
        if not (run / p).exists():
            if mode == 'local' and restricted(p):
                n_restricted_absent += 1
                continue
            eprob.append(p)
        elif sha(run / p) != h:
            eprob.append(p)
    A.check('A14', 'Evidence hash manifest re-verifies (no post-hoc edits); results trace to run outputs', not eprob and len(ev) > 50,
            {'n_entries': len(ev), 'mismatch': eprob[:10], 'restricted_not_synced_by_policy': n_restricted_absent})
    # A15 no exploratory finding represented as approved change
    texts = {p.name: p.read_text() for p in (run / 'reports').glob('*.md')}
    bad_phr = []
    pat = re.compile(r'(we (adopt|approve|recommend replacing)|is hereby (approved|adopted)|new production (gamma|alpha|wavelet)|replace (the )?production haar)', re.I)
    for n, t in texts.items():
        for mm in pat.finditer(t):
            bad_phr.append((n, mm.group(0)))
    dm = (run / 'reports/GPAT_PHASE3_DECISION_MATRIX.md').read_text()
    recs = set(re.findall(r'\b(KEEP_FOR_FROZEN_REFERENCE|INVESTIGATE_FURTHER|CANDIDATE_FOR_SEPARATE_EXTENSION|INSUFFICIENT_EVIDENCE)\b', dm))
    A.check('A15', 'No exploratory finding presented as an approved frozen-design change; decision matrix uses only the allowed vocabulary',
            not bad_phr and bool(recs) and 'POST_TEST_EXPLORATORY_TRAIN_ONLY' in texts.get('GPAT_PHASE3_COMPLETE_REPORT.md', ''),
            {'forbidden_phrases': bad_phr, 'recommendation_values_used': sorted(recs)})


def write_evidence(run):
    run = Path(run)
    lines = []
    for p in sorted(run.rglob('*')):
        if p.is_file() and 'access_parts' not in p.parts and not p.name.startswith('.'):
            rel = p.relative_to(run).as_posix()
            if rel.startswith('audit/PHASE3_INDEPENDENT_AUDIT') or rel in ('audit/EVIDENCE_SHA256.txt', 'audit/SYNC_SHA256.txt'):
                continue
            lines.append(f'{sha(p)}  {rel}')
    (run / 'audit/EVIDENCE_SHA256.txt').write_text('\n'.join(lines) + '\n')
    return len(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--repo-root', required=True)
    ap.add_argument('--mode', choices=['host', 'local'], required=True)
    ap.add_argument('--write-evidence', action='store_true', help='(re)write EVIDENCE_SHA256.txt before checking (host, final build only)')
    ap.add_argument('--runtime-root', default=None)
    ap.add_argument('--snapshot-historical', default=None, help='only write the historical listing to this path and exit')
    a = ap.parse_args()
    if a.snapshot_historical:
        rows = historical_listing(a.runtime_root)
        Path(a.snapshot_historical).write_text('\n'.join(rows) + '\n')
        print('snapshot', len(rows))
        return
    run = Path(a.run_root)
    A = Audit()
    if a.mode == 'host':
        host_audit(run, a.repo_root, A, a.runtime_root)
    if a.write_evidence:     # after host_audit, which writes PROTECTED_FILES_BEFORE_AFTER / HISTORICAL_OUTPUTS_STAT_AFTER
        write_evidence(run)
    if a.mode != 'host':
        repo = Path(a.repo_root)
        diff = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--', 'methods/gpat', 'configs/frozen', 'configs/methods',
                               'configs/amendments', 'manifests', 'frozen_config_snapshot'], capture_output=True, text=True).stdout.strip()
        A.check('L01', 'Local workstation: protected production/frozen paths have no uncommitted modification', diff == '', {'porcelain': diff})
        exp = json.loads((repo / 'research/gpat_phase3/configs/expected_production_hashes.json').read_text())
        mism = {f: h for f, h in exp['files'].items() if sha(repo / f) != h}
        A.check('L02', 'Local production GPAT modules equal the recorded boundary hashes', not mism, {'mismatch': mism})
    common_audit(run, A, a.mode)
    n_fail = sum(r['status'] == 'FAIL' for r in A.results)
    out = {'mode': a.mode, 'run_root': str(run), 'n_checks': len(A.results), 'n_fail': n_fail, 'overall': 'PASS' if n_fail == 0 else 'FAIL',
           'checks': A.results, 'auditor': 'scripts/independent_audit.py (imports no research-package module)', 'auditor_sha256': sha(__file__)}
    suffix = '' if a.mode == 'host' else '_LOCAL'
    (run / f'audit/PHASE3_INDEPENDENT_AUDIT{suffix}.json').write_text(json.dumps(out, indent=2, default=str) + '\n')
    md = [f'# GPAT Phase 3A/B independent audit ({a.mode})', '', f'Overall: **{out["overall"]}** ({len(A.results) - n_fail}/{len(A.results)} checks pass)', '',
          '| ID | Check | Status | Evidence |', '|---|---|---|---|']
    for r in A.results:
        md.append(f'| {r["id"]} | {r["title"]} | {r["status"]} | {json.dumps(r["evidence"], default=str)[:300].replace("|", "/")} |')
    (run / f'audit/PHASE3_INDEPENDENT_AUDIT{suffix}.md').write_text('\n'.join(md) + '\n')
    print(out['overall'], f'{len(A.results) - n_fail}/{len(A.results)}')
    raise SystemExit(0 if n_fail == 0 else 1)


if __name__ == '__main__':
    main()
