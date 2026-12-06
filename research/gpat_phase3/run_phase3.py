#!/usr/bin/env python
"""GPAT Phase 3A/B research runner (POST_TEST_EXPLORATORY_TRAIN_ONLY).

Stages (in order): preflight allowlist firewall math features freq attack probes wavelets approx numerical
Each stage is resumable: a completed stage (logs/stages/<stage>.json with the same protocol hash) is skipped unless
--force-stage names it. A run root is created once and never overwritten; a protocol-hash mismatch is refused.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'src'))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p3 import common as C  # noqa: E402
from p3 import firewall as FW  # noqa: E402

STAGES = ['preflight', 'allowlist', 'firewall', 'math', 'features', 'freq', 'attack', 'probes', 'wavelets', 'approx', 'numerical']
SUBDIRS = ['protocol', 'environment', 'manifests', 'mathematical', 'frequency', 'wavelet', 'probes', 'approximation', 'numerical',
           'tables', 'figures', 'logs', 'audit', 'reports']


# ------------------------------------------------------------------------------------------------------------ context
class Ctx:
    def __init__(self, a):
        self.a = a
        self.repo = Path(a.repo_root).resolve()
        self.face_root = Path(a.face_root).resolve()
        self.run = Path(a.run_root).resolve()
        self.protocol_path = HERE / 'configs' / 'protocol_v1.yaml'
        self.protocol = C.load_yaml(self.protocol_path)
        self.psha = C.sha256_file(self.protocol_path)
        self.expected_prod = json.loads((HERE / 'configs' / 'expected_production_hashes.json').read_text())
        self._prod = None
        self._allow = None

    def d(self, sub):
        p = self.run / sub
        p.mkdir(parents=True, exist_ok=True)
        return p

    def log(self, stage):
        return C.Log(self.run / 'logs' / 'phase3_log.jsonl', stage)

    @property
    def prod(self):
        if self._prod is None:
            self._prod, self.prod_info = __import__('p3.prod', fromlist=['x']).import_production(self.repo, self.expected_prod['files'])
        return self._prod

    @property
    def allow(self):
        if self._allow is None:
            self._allow = pd.read_parquet(self.run / 'manifests' / 'TRAIN_ALLOWLIST.parquet')
        return self._allow

    def reader(self, tag='main'):
        return FW.TrainImageReader(self.allow, self.face_root, self.run / 'logs' / 'access_parts' / f'{tag}_{os.getpid()}.jsonl')


def init_run(ctx):
    run = ctx.run
    if run.exists() and (run / 'protocol' / 'PROTOCOL_FREEZE.json').exists():
        fr = json.loads((run / 'protocol' / 'PROTOCOL_FREEZE.json').read_text())
        if fr['protocol_sha256'] != ctx.psha:
            raise SystemExit(f'run root {run} was frozen with protocol {fr["protocol_sha256"]}; refusing to reuse with {ctx.psha}')
        return
    if run.exists() and any(run.iterdir()):
        raise SystemExit(f'run root {run} exists without a protocol freeze; refusing to overwrite')
    for s in SUBDIRS:
        (run / s).mkdir(parents=True, exist_ok=True)
    shutil.copy2(ctx.protocol_path, run / 'protocol' / 'protocol_v1.yaml')
    code = {p.relative_to(HERE).as_posix(): C.sha256_file(p) for p in sorted(HERE.rglob('*.py')) if '__pycache__' not in p.parts}
    C.atomic_write_json(run / 'protocol' / 'PROTOCOL_FREEZE.json', {
        'protocol_id': ctx.protocol['protocol_id'], 'protocol_sha256': ctx.psha, 'frozen_utc': C.utc_now(),
        'label': C.LABEL, 'frozen_before_real_data_outcomes': True, 'code_sha256_at_freeze': code,
        'smoke_limit_per_dataset': ctx.a.smoke})


# ------------------------------------------------------------------------------------------------------------ stages
def st_preflight(ctx):
    from p3 import prod as P
    log = ctx.log('preflight')
    env = {'python': sys.version, 'executable': sys.executable, 'platform': platform.platform(), 'node': platform.node(),
           'cpu_count': os.cpu_count(), 'utc': C.utc_now()}
    import torch
    env['torch'] = torch.__version__
    env['torch_threads'] = torch.get_num_threads()
    env['cuda_available'] = torch.cuda.is_available()
    if torch.cuda.is_available():
        env['cuda_device'] = torch.cuda.get_device_name(0)
    for mod in ('numpy', 'scipy', 'sklearn', 'pandas', 'pyarrow', 'matplotlib', 'PIL', 'cv2', 'pywt', 'ptwt', 'yaml', 'openpyxl'):
        try:
            m = __import__(mod)
            env[f'pkg_{mod}'] = getattr(m, '__version__', 'unknown')
        except Exception as e:  # recorded, not fatal here
            env[f'pkg_{mod}'] = f'MISSING: {e}'
    try:
        import importlib.metadata as im
        env['pkg_ptwt'] = im.version('ptwt')
    except Exception:
        pass
    env['pip_freeze'] = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout.splitlines()
    env['nvidia_smi'] = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total,utilization.gpu', '--format=csv,noheader'],
                                       capture_output=True, text=True).stdout.strip()
    env['nvidia_compute_apps'] = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader'],
                                                capture_output=True, text=True).stdout.strip()
    env['free_disk_run_root_bytes'] = shutil.disk_usage(ctx.run).free
    env['meminfo_total_kb'] = int(open('/proc/meminfo').read().split()[1])
    C.atomic_write_json(ctx.d('environment') / 'ENVIRONMENT_RECORD.json', env)
    ctx.prod  # import + identity check
    C.atomic_write_json(ctx.d('environment') / 'PRODUCTION_IMPORT.json', {**ctx.prod_info, 'expected': ctx.expected_prod})
    before = P.protected_hashes(ctx.repo)
    C.atomic_write_json(ctx.d('audit') / 'PROTECTED_FILES_BEFORE.json', {'repo_root': str(ctx.repo), 'git': P.git_state(ctx.repo),
                                                                        'utc': C.utc_now(), 'sha256': before})
    log('done', n_protected=len(before), gpu=env['nvidia_smi'])


def st_allowlist(ctx):
    log = ctx.log('allowlist')
    df = FW.build_allowlist(ctx.repo)
    if ctx.a.smoke:
        keep = []
        for ds, g in df.groupby('dataset'):
            vids = sorted(g.video_id.unique(), key=lambda v: C.stable_rank('GPAT-P3|smoke|', v))
            live = [v for v in vids if g[g.video_id == v].label_binary.iloc[0] == 0][:ctx.a.smoke]
            spoof = [v for v in vids if g[g.video_id == v].label_binary.iloc[0] == 1][:ctx.a.smoke]
            keep += live + spoof
        df = df[df.video_id.isin(keep)].reset_index(drop=True)
    info = FW.write_allowlist(df, ctx.d('manifests'))
    C.atomic_write_text(ctx.d('audit') / 'TRAIN_ALLOWLIST_SHA256.txt',
                        f'{info["file_sha256"]}  manifests/TRAIN_ALLOWLIST.parquet\nidentity_digest {info["identity_digest"]}\nrows {info["rows"]}\n')
    split_sha = C.sha256_file(ctx.repo / 'manifests/split_v1.parquet')
    policy = {'label': C.LABEL, 'allowed_partition': 'TRAIN', 'forbidden_partitions': ['VAL', 'TEST'],
              'split_manifest': 'manifests/split_v1.parquet', 'split_manifest_sha256': split_sha,
              'accounting_manifest_sha256': C.sha256_file(ctx.repo / 'manifests/m2_sample_accounting.parquet'),
              'inventory_manifest_sha256': C.sha256_file(ctx.repo / 'manifests/inventory.parquet'),
              'read_method': 'pyarrow.parquet.read_table(filters=[(split == TRAIN)]) then filters=[(sample_id in allowlist)]',
              'face_root': str(ctx.face_root), 'path_rule': '<face_root>/<dataset>/<sample_id>.png constructed from allowlist only',
              'checks': ctx.protocol['firewall']['identity_checks'], 'face_root_enumeration': 'FORBIDDEN (never performed by the runner)',
              'forbidden_reads': ctx.protocol['firewall']['forbidden_reads'], 'allowlist': info,
              'smoke_limit_per_dataset': ctx.a.smoke, 'utc': C.utc_now()}
    C.atomic_write_json(ctx.d('audit') / 'DATA_ACCESS_POLICY.json', policy)
    log('done', rows=info['rows'])


def st_firewall(ctx):
    """Negative tests on synthetic fixture paths only (no real non-TRAIN file is ever opened)."""
    import tempfile
    from PIL import Image
    log = ctx.log('firewall')
    tmp = Path(tempfile.mkdtemp(prefix='p3fw_', dir=ctx.d('logs')))
    root = tmp / 'faces_256'
    (root / 'casia_fasd').mkdir(parents=True)
    (root / 'msu_mfsd').mkdir(parents=True)
    rng = np.random.default_rng(42)
    sids = [C.sha256_text(f'synthetic-{i}') for i in range(6)]
    for i, s in enumerate(sids[:4]):
        Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(root / 'casia_fasd' / f'{s}.png')
    Image.fromarray(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)).save(root / 'casia_fasd' / f'{sids[3]}.png')   # bad shape
    Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(root / 'msu_mfsd' / f'{sids[4]}.png')       # not allowlisted
    outside = tmp / 'outside.png'
    Image.fromarray(rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)).save(outside)
    os.symlink(outside, root / 'casia_fasd' / f'{sids[5]}.png')                                                       # symlink escape
    allow = pd.DataFrame([{'sample_id': s, 'dataset': 'casia_fasd', 'video_id': f'v{i}', 'frame_index': 0, 'subject_id_global': 'x',
                           'subject_id_status': 'SYNTH', 'content_group_id': None, 'allocation_group_id': f'g{i}', 'label_binary': 0,
                           'attack_macro': 'live', 'attack_raw': None, 'split': 'TRAIN', 'm2_status': 'COMPLETE',
                           'face_png_sha256': C.sha256_file(root / 'casia_fasd' / f'{s}.png') if (root / 'casia_fasd' / f'{s}.png').exists() else 'x',
                           'face_rel_path': f'casia_fasd/{s}.png'} for i, s in enumerate(sids[:4] + [sids[5]])])
    allow.loc[1, 'face_png_sha256'] = '0' * 64                                     # sha mismatch fixture
    rd = FW.TrainImageReader(allow, root, ctx.d('logs') / 'firewall_selftest_access.jsonl')
    cases = []

    def expect(name, fn, should_pass):
        try:
            fn()
            ok = should_pass
            outcome = 'ACCEPTED'
        except FW.FirewallViolation as e:
            ok = not should_pass
            outcome = f'REJECTED: {e}'
        except FileNotFoundError as e:
            ok = not should_pass
            outcome = f'REJECTED_NOT_FOUND: {e}'
        cases.append({'case': name, 'expected': 'ACCEPT' if should_pass else 'REJECT', 'outcome': outcome, 'status': 'PASS' if ok else 'FAIL'})
    expect('allowlisted_valid', lambda: rd.read_uint8(sids[0]), True)
    expect('sha256_mismatch', lambda: rd.read_uint8(sids[1]), False)
    expect('bad_shape', lambda: rd.read_uint8(sids[3]), False)
    expect('not_in_allowlist', lambda: rd.read_uint8(sids[4]), False)
    expect('symlink_escape_outside_root', lambda: rd.read_uint8(sids[5]), False)
    expect('unknown_sample_id', lambda: rd.read_uint8('not-a-sample'), False)
    expect('path_outside_root', lambda: FW.check_external_path(tmp / 'outside.png', allow, root), False)
    expect('path_dotdot_escape', lambda: FW.check_external_path(root / 'casia_fasd' / '..' / '..' / 'outside.png', allow, root), False)
    expect('path_wrong_dataset_dir', lambda: FW.check_external_path(root / 'msu_mfsd' / f'{sids[0]}.png', allow, root), False)
    expect('path_not_allowlisted', lambda: FW.check_external_path(root / 'msu_mfsd' / f'{sids[4]}.png', allow, root), False)
    a2 = allow.copy()
    a2.loc[0, 'split'] = 'TEST'
    expect('split_contract_violation', lambda: FW.check_external_path(root / 'casia_fasd' / f'{sids[0]}.png', a2, root), False)
    expect('path_allowlisted_ok', lambda: FW.check_external_path(root / 'casia_fasd' / f'{sids[0]}.png', allow, root), True)
    # real allowlist invariants (metadata only)
    al = ctx.allow
    inv = {'all_rows_TRAIN': bool((al.split == 'TRAIN').all()), 'all_COMPLETE': bool((al.m2_status == 'COMPLETE').all()),
           'unique_sample_ids': bool(al.sample_id.is_unique),
           'rel_path_rule': bool((al.face_rel_path == al.dataset + '/' + al.sample_id + '.png').all())}
    shutil.rmtree(tmp)
    res = {'cases': cases, 'allowlist_invariants': inv, 'all_pass': all(c['status'] == 'PASS' for c in cases) and all(inv.values()),
           'note': 'synthetic fixture paths only; no real VAL/TEST file was opened', 'utc': C.utc_now()}
    C.atomic_write_json(ctx.d('audit') / 'FIREWALL_VALIDATION.json', res)
    if not res['all_pass']:
        raise RuntimeError('firewall validation failed')
    log('done', cases=len(cases))


def st_math(ctx):
    from p3 import mathverify
    log = ctx.log('math')
    t = C.Timer()
    rows, mapping = mathverify.run(ctx.prod, log)
    df = pd.DataFrame(rows)
    C.atomic_write_df(ctx.d('mathematical') / 'P3_01_checks.csv', df)
    C.atomic_write_json(ctx.d('mathematical') / 'P3_01_summary.json', {
        'band_mapping': mapping, 'n_checks': len(df), 'n_fail': int((df.status == 'FAIL').sum()),
        'failed': df[df.status == 'FAIL'].to_dict('records'), **t.elapsed()})
    log('done', n=len(df), fail=int((df.status == 'FAIL').sum()))


# ---------------------------------------------------------------------------------------------- features (parallel)
_W = {}


def _winit(repo, face_root, allow_path, log_dir, expected):
    os.environ['OMP_NUM_THREADS'] = '1'
    import torch
    torch.set_num_threads(1)
    from p3.prod import import_production
    _W['prod'], _ = import_production(repo, expected)
    al = pd.read_parquet(allow_path)
    _W['reader'] = FW.TrainImageReader(al, face_root, Path(log_dir) / f'features_{os.getpid()}.jsonl')


def _wrun(sids):
    from p3.features import image_features
    imgs, ok, fails = [], [], []
    for s in sids:
        try:
            imgs.append(_W['reader'].read_uint8(s))
            ok.append(s)
        except Exception as e:  # recorded per sample
            fails.append({'sample_id': s, 'error': f'{type(e).__name__}: {e}'})
    if not imgs:
        return ok, None, None, fails
    feats, arrays = image_features(np.stack(imgs), _W['prod'])
    for k, v in feats.items():
        if np.isinf(np.asarray(v, float)).any():
            raise FloatingPointError(f'{k}: Inf feature')
    return ok, feats, arrays, fails


def st_features(ctx):
    from p3 import features as F
    log = ctx.log('features')
    out = ctx.d('frequency')
    al = ctx.allow
    cache_key = {'feature_version': F.FEATURE_VERSION, 'allowlist_sha256': C.sha256_file(ctx.run / 'manifests/TRAIN_ALLOWLIST.parquet'),
                 'prod_sha256': ctx.expected_prod['files'], 'features_py_sha256': C.sha256_file(HERE / 'src/p3/features.py')}
    ck = out / 'FEATURE_CACHE_KEY.json'
    if ck.exists() and json.loads(ck.read_text()) == C.sanitize(cache_key) and (out / 'image_features.parquet').exists():
        log('cache_hit')
        return
    sids = al.sample_id.tolist()
    chunks = [sids[i:i + 32] for i in range(0, len(sids), 32)]
    t = C.Timer()
    parts, arrs, fails, done = [], {}, [], []
    ctxmp = mp.get_context('fork')
    with ctxmp.Pool(ctx.a.workers, initializer=_winit,
                    initargs=(str(ctx.repo), str(ctx.face_root), str(ctx.run / 'manifests/TRAIN_ALLOWLIST.parquet'),
                              str(ctx.d('logs') / 'access_parts'), ctx.expected_prod['files'])) as pool:
        for i, (ok, feats, arrays, fl) in enumerate(pool.imap(_wrun, chunks)):
            fails += fl
            if feats is not None:
                d = pd.DataFrame(feats)
                d.insert(0, 'sample_id', ok)
                parts.append(d)
                for k, v in arrays.items():
                    arrs.setdefault(k, []).append(v)
                done += ok
            if i % 50 == 0:
                log('progress', chunks=i + 1, of=len(chunks), images=len(done), failures=len(fails), **t.elapsed())
    feat = pd.concat(parts, ignore_index=True)
    feat = al.merge(feat, on='sample_id', how='inner', validate='one_to_one')
    order = feat.sample_id.tolist()
    arrays = {k: np.concatenate(v) for k, v in arrs.items()}
    idx = {s: i for i, s in enumerate(done)}
    perm = np.array([idx[s] for s in order])
    arrays = {k: v[perm] for k, v in arrays.items()}
    nonfinite = {c: int((~np.isfinite(feat[c].astype(float))).sum()) for c in feat.columns if feat[c].dtype.kind == 'f'}
    C.atomic_write_df(out / 'image_features.parquet', feat)
    C.atomic_save_npz(out / 'image_arrays.npz', sample_id=np.array(order), **arrays)
    C.atomic_write_df(out / 'feature_failures.csv', pd.DataFrame(fails, columns=['sample_id', 'error']))
    C.atomic_write_json(out / 'features_run.json', {'n_allowlist': len(al), 'n_ok': len(feat), 'n_fail': len(fails),
                                                    'nonfinite_counts': {k: v for k, v in nonfinite.items() if v},
                                                    'workers': ctx.a.workers, **t.elapsed()})
    C.atomic_write_json(ck, cache_key)
    log('done', n_ok=len(feat), n_fail=len(fails), **t.elapsed())


# ---------------------------------------------------------------------------------------------- P3.02 / P3.03
def _video_tables(ctx):
    from p3 import analysis as A
    from p3.stats import video_level
    feat = pd.read_parquet(ctx.run / 'frequency/image_features.parquet')
    num = [c for c in feat.columns if feat[c].dtype.kind in 'fi' and c not in ('frame_index', 'label_binary')]
    v = video_level(feat, num)
    v = A.attach_derived(v)
    return feat, v


def st_freq(ctx):
    from p3 import analysis as A
    log = ctx.log('freq')
    out = ctx.d('frequency')
    t = C.Timer()
    feat, v = _video_tables(ctx)
    C.atomic_write_df(out / 'video_features.parquet', v)
    # CASIA suffix-code consistency (derived covariate provenance)
    cas = v[(v.dataset == 'casia_fasd') & (v.label_binary == 1)]
    cons = float((cas.casia_video_code.astype(str) == cas.attack_raw.astype(str)).mean()) if len(cas) else np.nan
    C.atomic_write_df(out / 'T04_wavelet_energy_statistics.csv', A.dataset_label_describe(v, A.HAAR_DESC))
    C.atomic_write_df(out / 'T05_datasetwise_frequency_statistics.csv', A.dataset_label_describe(v, A.PRIMARY + A.FFT_DESC))
    C.atomic_write_df(out / 'T09_highpass_statistics.csv', A.dataset_label_describe(v, A.HP_DESC))
    eff = pd.DataFrame(A.live_vs_spoof(v, A.PRIMARY, B=2000, seed=42))
    conf = pd.DataFrame(A.confound_comparisons(v, A.PRIMARY, B=2000, seed=42))
    C.atomic_write_df(out / 'effects_P302_raw.csv', eff)
    C.atomic_write_df(out / 'effects_confound_raw.csv', conf)
    # Monte-Carlo stability of the bootstrap CI (seeds 1337, 2026)
    stab = []
    for s in (1337, 2026):
        e2 = pd.DataFrame(A.live_vs_spoof(v, A.PRIMARY, B=2000, seed=s))
        stab.append({'seed': s, 'max_abs_ci_low_diff': float((e2.ci_low - eff.ci_low).abs().max()),
                     'max_abs_ci_high_diff': float((e2.ci_high - eff.ci_high).abs().max())})
    C.atomic_write_json(out / 'bootstrap_mc_stability.json', {'reference_seed': 42, 'comparisons': stab})
    pooled = A.pooled_balanced(v, A.PRIMARY, B=2000, seed=42)
    C.atomic_write_df(out / 'pooled_balanced_effects.csv', pooled)
    C.atomic_write_df(out / 'covariate_correlations.csv', A.covariate_correlations(v, A.PRIMARY))
    C.atomic_write_df(out / 'representation_correlations.csv', A.representation_correlations(v))
    arr = np.load(ctx.run / 'frequency/image_arrays.npz')
    sid = arr['sample_id']
    assert list(sid) == feat.sample_id.tolist()
    vid_key = feat.dataset + '|' + feat.video_id
    vv = v.dataset + '|' + v.video_id
    codes = pd.Categorical(vid_key, categories=vv)
    for name in ('fft_radial_frac', 'fftw_radial_frac', 'fft_orient_frac', 'fft_radial_density', 'prod_s_orient'):
        a = arr[name].astype(np.float64)
        sums = np.zeros((len(vv), a.shape[1]))
        np.add.at(sums, codes.codes, a)
        cnt = np.bincount(codes.codes, minlength=len(vv))[:, None]
        va = sums / cnt
        prof = A.radial_profiles(va, v, B=500, seed=42)
        prof.insert(0, 'array', name)
        C.atomic_write_df(out / f'profile_{name}.csv', prof)
    C.atomic_write_json(out / 'P3_02_summary.json', {'n_images': len(feat), 'n_videos': len(v), 'casia_suffix_code_consistency_spoof': cons,
                                                    'casia_live_quality_counts': v[(v.dataset == 'casia_fasd') & (v.label_binary == 0)].casia_quality.value_counts().to_dict(),
                                                    'msu_camera_counts': v[v.dataset == 'msu_mfsd'].msu_camera.value_counts().to_dict(), **t.elapsed()})
    log('done', videos=len(v), **t.elapsed())


def st_attack(ctx):
    from p3 import analysis as A
    log = ctx.log('attack')
    out = ctx.d('frequency')
    t = C.Timer()
    v = pd.read_parquet(out / 'video_features.parquet')
    macro = pd.DataFrame(A.attack_comparisons(v, A.PRIMARY, 'attack_macro', 'F-P303-MACRO'))
    raw = pd.DataFrame(A.attack_comparisons(v, A.PRIMARY, 'attack_raw', 'F-P303-RAW'))
    C.atomic_write_df(out / 'effects_P303_macro_raw.csv', macro)
    C.atomic_write_df(out / 'effects_P303_rawtype_raw.csv', raw)
    rows = []
    for key in ('attack_macro', 'attack_raw'):
        sub = v.copy()
        sub[key] = sub[key].fillna('live' if key == 'attack_macro' else '(live)')
        for (ds, att), g in sub.groupby(['dataset', key]):
            for f in A.PRIMARY + ['haar_LH_energy_sum', 'haar_HL_energy_sum', 'haar_HH_energy_sum', 'haar_LL_energy_sum', 'E_HF']:
                d = __import__('p3.stats', fromlist=['x']).describe(g[f].values)
                rows.append({'level': key, 'dataset': ds, 'attack': att, 'feature': f, 'n_videos': d['n'],
                             'n_groups': g.allocation_group_id.nunique(), **d,
                             'support': 'OK' if g.allocation_group_id.nunique() >= 5 else 'INSUFFICIENT_SUPPORT'})
    C.atomic_write_df(out / 'attackwise_descriptives.csv', pd.DataFrame(rows))
    log('done', **t.elapsed())


# ---------------------------------------------------------------------------------------------- P3.04 probes
def _probe_task(task):
    """Reads fork-inherited globals (_W) to avoid pickling feature matrices."""
    import warnings
    warnings.filterwarnings('ignore')
    from p3 import probes as PR
    kind, rep, variant, scope, seed = task
    msk = _W['scopes'][scope]
    pca = 15 if variant == 'pca15' else None
    oof, fold_id, folds_df, k, folds = PR.cv_probe(_W['reps'][rep][msk], _W['y'][msk], _W['g'][msk], _W['vids'][msk], _W['dss'][msk],
                                                   kind, seed, pca)
    return {'key': task, 'oof': oof, 'fold_id': fold_id, 'folds': folds_df, 'k': k}


def _transfer_task(task):
    import warnings
    warnings.filterwarnings('ignore')
    from p3 import probes as PR
    kind, rep, variant, direction, seed, src, dst = task
    dss = _W['dss']
    tr = dss != dst if src == 'OTHERS' else dss == src
    te = dss == dst
    X, y = _W['reps'][rep], _W['y']
    r = PR.transfer_probe(X[tr], y[tr], X[te], y[te], _W['vids'][te], kind, seed, 15 if variant == 'pca15' else None)
    return {'model': kind, 'rep': rep, 'variant': variant, 'direction': direction, 'seed': seed, **r}


def _dsid_task(task):
    import warnings
    warnings.filterwarnings('ignore')
    from p3 import probes as PR
    rep, seed = task
    return {'rep': rep, 'variant': 'full', 'seed': seed, **PR.dataset_identity_probe(_W['reps'][rep], _W['codes'], _W['g'], seed)}


def st_probes(ctx):
    from p3 import features as F
    from p3 import probes as PR
    log = ctx.log('probes')
    out = ctx.d('probes')
    t = C.Timer()
    feat = pd.read_parquet(ctx.run / 'frequency/image_features.parquet')
    arr = np.load(ctx.run / 'frequency/image_arrays.npz')
    assert list(arr['sample_id']) == feat.sample_id.tolist()
    reps = {}
    dims = []
    for r in ['R0', 'R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8']:
        if r == 'R7':
            m = np.log10(arr['fft_radial_frac'].astype(np.float64) + 1e-12)
            cols = [f'fft_radial_bin{k}' for k in range(m.shape[1])]
        else:
            m, cols = F.probe_matrix(feat, r)
        reps[r] = m
        dims.append({'rep': r, 'name': ctx.protocol['probes']['representations'][r]['name'], 'dim': m.shape[1],
                     'n_nan': int(np.isnan(m).sum()), 'columns': ';'.join(cols)})
    C.atomic_write_df(out / 'representation_dimensions.csv', pd.DataFrame(dims))
    y = feat.label_binary.values.astype(int)
    g = feat.allocation_group_id.values
    vids = (feat.dataset + '|' + feat.video_id).values
    dss = feat.dataset.values
    variants = [(r, 'full') for r in reps] + [(r, 'pca15') for r in reps if reps[r].shape[1] > 15]
    scopes = {'pooled_3_datasets': np.ones(len(y), bool), **{f'within_{d}': dss == d for d in ('casia_fasd', 'msu_mfsd', 'siwmv2')}}
    names = ('casia_fasd', 'msu_mfsd', 'siwmv2')
    _W.update({'reps': reps, 'y': y, 'g': g, 'vids': vids, 'dss': dss, 'scopes': scopes,
               'codes': pd.Categorical(dss, categories=list(names)).codes})
    tasks = [(kind, rep, var, sc, seed) for kind in ('lr', 'mlp') for rep, var in variants for sc in scopes for seed in ctx.protocol['seeds']]
    log('cv_tasks', n=len(tasks))
    fold_rows, oofs = [], {}
    with mp.get_context('fork').Pool(ctx.a.workers) as pool:
        for i, res in enumerate(pool.imap_unordered(_probe_task, tasks)):
            kind, rep, var, sc, seed = res['key']
            fd = res['folds']
            fd.insert(0, 'n_splits_used', res['k'])
            for k_, v_ in zip(('model', 'rep', 'variant', 'scope', 'seed'), res['key']):
                fd.insert(0, k_, v_)
            fold_rows.append(fd)
            oofs[res['key']] = (res['oof'], res['fold_id'])
            if i % 40 == 0:
                log('cv_progress', done=i + 1, of=len(tasks), **t.elapsed())
    folds = pd.concat(fold_rows, ignore_index=True)
    C.atomic_write_df(out / 'T11_probe_fold_details.csv', folds)
    # fold assignments for the independent audit (one per scope x seed; identical across reps/models by construction)
    fa = []
    for sc, msk in scopes.items():
        for seed in ctx.protocol['seeds']:
            _, fid = oofs[('lr', 'R0', 'full', sc, seed)]
            fa.append(pd.DataFrame({'scope': sc, 'seed': seed, 'sample_id': feat.sample_id.values[msk], 'allocation_group_id': g[msk],
                                    'fold': fid}))
            for key, (o, f2) in oofs.items():
                if key[3] == sc and key[4] == seed and not np.array_equal(f2, fid):
                    raise RuntimeError(f'fold assignment differs across probes for {key}')
    C.atomic_write_df(out / 'fold_assignments.parquet', pd.concat(fa, ignore_index=True))
    # summaries
    summ = []
    agg = folds.groupby(['model', 'rep', 'variant', 'scope'])
    metrics = ['auc', 'eer', 'acer', 'balanced_accuracy', 'macro_f1', 'video_auc', 'video_eer', 'apcer', 'bpcer', 'train_auc']
    for key, gdf in agg:
        r = dict(zip(['model', 'rep', 'variant', 'scope'], key))
        for m_ in metrics:
            r[f'{m_}_mean'] = float(gdf[m_].mean())
            r[f'{m_}_sd'] = float(gdf[m_].std(ddof=1))
        r['n_fold_evaluations'] = len(gdf)
        r['n_splits_used'] = ';'.join(str(x) for x in sorted(gdf.n_splits_used.unique()))
        if key[3] == 'pooled_3_datasets':
            for ds in ('casia_fasd', 'msu_mfsd', 'siwmv2'):
                r[f'auc_{ds}_mean'] = float(gdf[f'auc_{ds}'].mean())
        msk = scopes[key[3]]
        o, _ = oofs[(key[0], key[1], key[2], key[3], 42)]
        r['oof_auc_seed42'] = PR.roc_auc(y[msk], o)
        if key[0] == 'lr':
            lo, hi = PR.bootstrap_auc_ci(y[msk], o, g[msk], B=1000, seed=42)
            r['oof_auc_seed42_ci_low'], r['oof_auc_seed42_ci_high'] = lo, hi
        r['dim'] = reps[key[1]].shape[1] if key[2] == 'full' else 15
        r['n_samples'] = int(msk.sum())
        r['n_groups'] = int(len(set(g[msk])))
        summ.append(r)
    C.atomic_write_df(out / 'T10_subband_probe_results.csv', pd.DataFrame(summ))
    # cross-domain (LODO + single source) and dataset-identity probes
    tasks = []
    for kind in ('lr', 'mlp'):
        for rep, var in variants:
            for seed in ctx.protocol['seeds']:
                for held in names:
                    tasks.append((kind, rep, var, f'LODO:train_others->test_{held}', seed, 'OTHERS', held))
                for src in names:
                    for dst in names:
                        if src != dst:
                            tasks.append((kind, rep, var, f'SINGLE:{src}->{dst}', seed, src, dst))
    with mp.get_context('fork').Pool(ctx.a.workers) as pool:
        tr_rows = list(pool.imap_unordered(_transfer_task, tasks))
    log('transfer_done', n=len(tr_rows), **t.elapsed())
    ds_tasks = [(rep, seed) for rep in reps for seed in ctx.protocol['seeds']]
    with mp.get_context('fork').Pool(ctx.a.workers) as pool:
        ds_rows = list(pool.imap_unordered(_dsid_task, ds_tasks))
    C.atomic_write_df(out / 'T12_probe_cross_domain_raw.csv', pd.DataFrame(tr_rows))
    C.atomic_write_df(out / 'dataset_identity_probe_raw.csv', pd.DataFrame(ds_rows))
    # basis-energy probes (P3.05 detail-band representation; dimension 6 per basis)
    brow = []
    names = ('casia_fasd', 'msu_mfsd', 'siwmv2')
    for b in F.BASES:
        cols = [f'wb_{b}_D1H_frac', f'wb_{b}_D1V_frac', f'wb_{b}_D1D_frac', f'wb_{b}_D2_frac', f'wb_{b}_D3_frac', f'wb_{b}_A3_frac']
        X = np.log10(feat[cols].to_numpy(float) + 1e-12)
        for seed in ctx.protocol['seeds']:
            o, fid, fd, k, _ = PR.cv_probe(X, y, g, vids, dss, 'lr', seed)
            brow.append({'basis': b, 'seed': seed, 'dim': 6, 'auc_mean': fd.auc.mean(), 'auc_sd': fd.auc.std(ddof=1), 'oof_auc': PR.roc_auc(y, o),
                         **{f'auc_{ds}_mean': fd[f'auc_{ds}'].mean() for ds in names}})
    C.atomic_write_df(out / 'basis_energy_probe.csv', pd.DataFrame(brow))
    log('done', **t.elapsed())


# ---------------------------------------------------------------------------------------------- backgrounds
def backgrounds(ctx):
    al = ctx.allow
    p = ctx.run / 'manifests' / 'backgrounds.csv'
    if not p.exists():
        rows = []
        for ds, g in al[al.label_binary == 0].groupby('dataset'):
            vids = sorted(g.video_id.unique(), key=lambda v: C.stable_rank('GPAT-P3|bg|', v))[:ctx.protocol['samples']['backgrounds']['per_dataset']]
            for v in vids:
                fr = g[g.video_id == v]
                s = min(fr.sample_id, key=lambda x: C.stable_rank('GPAT-P3|bgframe|', x))
                rows.append({'dataset': ds, 'video_id': v, 'sample_id': s})
        C.atomic_write_df(p, pd.DataFrame(rows))
    bg = pd.read_csv(p)
    rd = ctx.reader('backgrounds')
    X = np.stack([rd.read_uint8(s) for s in bg.sample_id]).transpose(0, 3, 1, 2).astype(np.float64) / 127.5 - 1.0
    return X, bg.to_dict('records')


def st_wavelets(ctx):
    from p3 import residuals as RS
    from p3 import wavelets as WV
    log = ctx.log('wavelets')
    out = ctx.d('wavelet')
    t = C.Timer()
    X, meta = backgrounds(ctx)
    C.atomic_write_df(out / 'T13_basis_properties.csv', pd.DataFrame(WV.properties()))
    C.atomic_write_df(out / 'reconstruction_runtime.csv', pd.DataFrame(WV.reconstruction_and_runtime(X[:32], threads=8)))
    log('recon_done', **t.elapsed())
    C.atomic_write_df(out / 'T16_shift_sensitivity.csv', pd.DataFrame(WV.shift_sensitivity(X)))
    C.atomic_write_df(out / 'boundary_sensitivity.csv', pd.DataFrame(WV.boundary_sensitivity(X)))
    log('shift_boundary_done', **t.elapsed())
    syn = []
    for b in WV.BASES:
        for lv in WV.LEVELS:
            linf, blk, cnt = WV.synthesis_abs_sums(b, lv, n=64)
            syn.append({'basis': b, 'level': lv, 'linf_gain_sum_abs_atoms': linf, 'linf_bound_at_alpha0.15': 0.15 * linf,
                        'alpha_matching_haar_L1_linf_0.225': 0.225 / linf, 'block2x2_mean_drift_gain': blk,
                        'block2x2_mean_drift_bound_at_alpha0.15': 0.15 * blk, 'rmse_bound_at_alpha0.15': 0.15 * np.sqrt(1 - 4.0 ** -lv),
                        'n_detail_atoms_64px': cnt})
    C.atomic_write_df(out / 'synthesis_gains.csv', pd.DataFrame(syn))
    lib = RS.library()
    C.atomic_write_df(out / 'projection_error_library.csv', pd.DataFrame(WV.projection_error_library(lib)))
    C.atomic_write_json(out / 'haar_nesting.json', WV.haar_nesting_check())
    # L_inf-matched approximation errors (alpha_b,L = 0.225 / gain)
    rows = []
    sg = {(r['basis'], r['level']): r['alpha_matching_haar_L1_linf_0.225'] for r in syn}
    for item in lib:
        r = item['shape'] * 0.10
        er = (r ** 2).sum()
        for b in WV.BASES:
            for lv in WV.LEVELS:
                c = WV._wavedec(r, b, lv)
                ea = (c[0] ** 2).sum()
                for budget, alpha in (('equal_alpha_0.15', 0.15), ('linf_matched_0.225', sg[(b, lv)])):
                    e = ea + sum(sum((np.maximum(np.abs(d) - alpha, 0) ** 2).sum() for d in det) for det in c[1:])
                    rows.append({'residual_id': item['residual_id'], 'family': item['family'], 'magnitude_rms': 0.10, 'basis': b, 'level': lv,
                                 'budget': budget, 'alpha': alpha, 'relative_squared_error': e / er, 'unreachable_fraction': ea / er})
    C.atomic_write_df(out / 'matched_budget_approximation.csv', pd.DataFrame(rows))
    log('done', **t.elapsed())


def _approx_bg_task(args):
    from p3 import approx as AP
    from p3.residuals import constrained_approx
    item, m, cfgs = args
    X = _W['X']
    r = item['shape'] * m
    out = []
    for cfg in cfgs:
        rhat, _ = constrained_approx(r, cfg['gamma'], cfg['alpha'])
        res = AP.background_stage(X, rhat, r, _W['ll2'])
        for stage, mets in res.items():
            for i in range(X.shape[0]):
                out.append({'residual_id': item['residual_id'], 'family': item['family'], 'magnitude_rms': m, 'gamma': cfg['gamma'],
                            'alpha': cfg['alpha'], 'grid': cfg['grid'], 'stage': stage, 'bg_index': i,
                            **{k: float(v[i]) for k, v in mets.items()}})
    return out


def st_approx(ctx):
    from p3 import approx as AP
    from p3 import residuals as RS
    log = ctx.log('approx')
    out = ctx.d('approximation')
    t = C.Timer()
    rows, lib = AP.coefficient_domain(log)
    cd = pd.DataFrame(rows)
    C.atomic_write_df(out / 'coefficient_domain.parquet', cd)
    librows = []
    for item in lib:
        A, R, Cc, D = RS.haar_coeffs(item['shape'])
        e = {k: float((v ** 2).sum()) for k, v in zip(('LL', 'LH_R', 'HL_C', 'HH_D'), (A, R, Cc, D))}
        tot = sum(e.values())
        librows.append({k: v for k, v in item.items() if k != 'shape'} | {f'E_{k}_frac': v / tot for k, v in e.items()} |
                       {'unit_rms': float(np.sqrt((item['shape'] ** 2).mean())), 'max_abs_unit': float(np.abs(item['shape']).max()),
                        'max_abs_detail_coef_unit': float(max(np.abs(R).max(), np.abs(Cc).max(), np.abs(D).max())),
                        'max_abs_LL_coef_unit': float(np.abs(A).max())})
    C.atomic_write_df(out / 'T17_ground_truth_residual_library.csv', pd.DataFrame(librows))
    # background stages (main frozen grid + extension for alpha only at gamma 0), parallel over residual x magnitude
    X, meta = backgrounds(ctx)
    C.atomic_write_df(out / 'backgrounds_used.csv', pd.DataFrame(meta))
    _W['X'] = X
    _W['ll2'] = 4 * (__import__('p3.haar_ref', fromlist=['x']).block_means(X) ** 2).reshape(len(X), -1).sum(1)
    cfgs = [c for c in AP.configs() if c['grid'] == 'MAIN_FROZEN_VALUES' or (c['gamma'] == 0.0)]
    tasks = [(item, m, cfgs) for item in lib for m in RS.MAGNITUDES]
    allrows = []
    with mp.get_context('fork').Pool(min(ctx.a.workers, 8)) as pool:
        for i, part in enumerate(pool.imap_unordered(_approx_bg_task, tasks)):
            allrows += part
            if i % 20 == 0:
                log('bg_progress', done=i + 1, of=len(tasks), **t.elapsed())
    bgdf = pd.DataFrame(allrows)
    C.atomic_write_df(out / 'background_stages.parquet', bgdf)
    log('done', n_coef=len(cd), n_bg=len(bgdf), **t.elapsed())


def st_numerical(ctx):
    import torch
    from p3 import approx as AP
    from p3 import export_audit as EX
    from p3.residuals import constrained_approx, library
    log = ctx.log('numerical')
    out = ctx.d('numerical')
    t = C.Timer()
    X, meta = backgrounds(ctx)
    gpu_ok = False
    gpu_note = 'not requested'
    if ctx.a.gpu_ok and torch.cuda.is_available():
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
        gpu_ok = apps == ''
        gpu_note = 'GPU idle; used for the CUDA fp16 autocast boundary check only' if gpu_ok else f'GPU busy ({apps}); CUDA check skipped'
    prec = pd.DataFrame(EX.precision(ctx.prod, X, gpu_ok=gpu_ok, log=log))
    C.atomic_write_df(out / 'T21_numerical_precision.csv', prec)
    lib = {it['residual_id']: it for it in library()}

    def lib_res(rid, m):
        def f(cfg):
            return constrained_approx(lib[rid]['shape'] * m, cfg['gamma'], cfg['alpha'])[0]
        return f
    residuals = {f'worst_case_random_sign_s{s}': (lambda s: (lambda cfg: EX.worst_case_residual(s, cfg['alpha'], cfg['gamma'])))(s)
                 for s in (42, 1337, 2026)}
    for rid in ('white_noise_s42', 'checkerboard', 'oscillation_v_P4', 'gaussian_blob_lowfreq', 'pink_noise_s42', 'constant_offset'):
        residuals[f'{rid}_rms0.10'] = lib_res(rid, 0.10)
    cfgs = [{'gamma': g, 'alpha': a} for g in AP.MAIN_GAMMAS for a in AP.MAIN_ALPHAS]
    rows, png = EX.export_pipeline(X, meta, residuals, cfgs, log=log, workers=min(ctx.a.workers, 8))
    C.atomic_write_df(out / 'export_stages.parquet', pd.DataFrame(rows))
    C.atomic_write_json(out / 'P3_10_summary.json', {'gpu_used': gpu_ok, 'gpu_note': gpu_note, **png, **t.elapsed()})
    log('done', **t.elapsed())


STAGE_FN = {'preflight': st_preflight, 'allowlist': st_allowlist, 'firewall': st_firewall, 'math': st_math, 'features': st_features,
            'freq': st_freq, 'attack': st_attack, 'probes': st_probes, 'wavelets': st_wavelets, 'approx': st_approx,
            'numerical': st_numerical}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo-root', required=True, help='read-only repository clone (production modules + manifests)')
    ap.add_argument('--face-root', required=True, help='canonical faces_256 root (never enumerated)')
    ap.add_argument('--run-root', required=True, help='isolated output root for this run (created once)')
    ap.add_argument('--stages', default='all')
    ap.add_argument('--force-stage', default='')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--smoke', type=int, default=0, help='limit to N live + N spoof videos per dataset (smoke run)')
    ap.add_argument('--gpu-ok', action='store_true', help='allow the CUDA autocast boundary check if the GPU is idle')
    a = ap.parse_args()
    ctx = Ctx(a)
    init_run(ctx)
    stages = STAGES if a.stages == 'all' else a.stages.split(',')
    force = set(a.force_stage.split(',')) - {''}
    for s in stages:
        if s not in STAGE_FN:
            raise SystemExit(f'unknown stage {s}')
        if C.stage_is_done(ctx.run, s, ctx.psha) and s not in force:
            ctx.log(s)('skip_completed')
            continue
        t = C.Timer()
        try:
            STAGE_FN[s](ctx)
        except Exception as e:
            C.mark_stage(ctx.run, s, ctx.psha, 'FAILED', error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc(), **t.elapsed())
            ctx.log(s)('FAILED', error=str(e)[:500])
            raise
        C.mark_stage(ctx.run, s, ctx.psha, 'COMPLETED', **t.elapsed())
    # merge access logs
    parts = sorted((ctx.run / 'logs' / 'access_parts').glob('*.jsonl')) if (ctx.run / 'logs' / 'access_parts').exists() else []
    if parts:
        merged = ctx.run / 'audit' / 'DATA_ACCESS_LOG.jsonl'
        if merged.exists():
            merged.unlink()
        n = FW.merge_access_logs(parts, merged)
        ctx.log('main')('access_log_merged', records=n)


if __name__ == '__main__':
    main()
