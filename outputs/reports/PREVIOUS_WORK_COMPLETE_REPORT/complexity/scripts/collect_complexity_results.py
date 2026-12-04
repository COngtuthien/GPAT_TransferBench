"""Assemble the machine-readable complexity registry from the raw host profiling records.

Reads complexity/logs/raw/*.json (produced by profile_model_complexity.py through run_profiling_host.sh), the host
command lines, committed method configurations and the frozen-source table. Writes the single source of truth used
by the HTML, DOCX and Excel reports:
  complexity_results.json / complexity_results.csv     one row per method component (exact integers + display units)
  complexity_operator_coverage.csv                     executed operators per component with rule category
  complexity_model_registry.json                       model identities, checkpoint verification, 24 detector runs
  complexity_source_provenance.json                    raw-record, script, clone, source and config identities
No model is constructed here and nothing outside complexity/ is written.
"""
import csv
import hashlib
import json
import subprocess
from collections import OrderedDict
from pathlib import Path

import yaml

CX = Path(__file__).resolve().parents[1]
OUT = CX.parent
ROOT = OUT.parents[2]
RAW = CX / 'logs/raw'
HOST = CX / 'logs/host'
BASE = 'bec9331b68eb204983f6d2b7b81257cd6ae5d741'
MB, MIB = 1_000_000, 1_048_576
ORDER = ('E00', 'E01', 'E02', 'E03', 'E04', 'E05', 'E06c', 'E06b')
CONFIGS = {'E01': 'configs/methods/e01_fas_aug.yaml', 'E02': 'configs/methods/e02_freqsub.yaml',
           'E03': 'configs/methods/e03_stdn.yaml', 'E04': 'configs/methods/e04_physics_std.yaml',
           'E05': 'configs/methods/e05_pcgan.yaml', 'E06b': 'configs/methods/e06b_dsdg_native.yaml',
           'E06c': 'configs/methods/e06c_dsdg_bin_idfree.yaml', 'SHARED': 'configs/frozen/downstream_resnet18.yaml'}
RAWFILES = OrderedDict([('E03', 'e03.json'), ('E04', 'e04.json'), ('E05', 'e05.json'), ('E06c', 'dsdg_E06c.json'),
                        ('E06b', 'dsdg_E06b.json'), ('SHARED', 'detector.json')])
COMMANDS = {'e03.json': 'e03', 'e04.json': 'e04', 'e05.json': 'e05', 'dsdg_E06b.json': 'dsdg_E06b',
            'dsdg_E06c.json': 'dsdg_E06c', 'detector.json': 'detector', 'fixtures_torch.json': 'fixtures_torch',
            'fixtures_tf.json': 'fixtures_tf'}
# Repository files read by the profiler that are not model definitions: the profiler calls only
# learned_bank.verify_checkpoint and learned_bank.verify_pinned_sources (identity checks); construction never uses them.
IDENTITY_TOOLING = {
    'methods/common/learned_bank.py': 'additive E04 bank extension (commits 92ef74c, ce16e3a) after the E03/E05/E06 '
    'execution clones; the execution clone commit is an ancestor of bec9331 and the clone blob is the version that '
    'produced the banks; no model-construction code is read from this file',
    'methods/common/learned_bank_sources.json': 'pinned upstream source table (identity tooling)',
}
DSDG_NOT_OPTIMIZED = {
    'dsdg_attack_classifier': 'Not in the generator optimizer (methods/dsdg/training_graph.py build_optimizer: Adam over '
                              'netE_nir, netE_vis and netG only); used in the loss but never updated: 0 trainable.',
    'dsdg_identity_network': 'Frozen pretrained LightCNN-29v2 (eval mode, not in the generator optimizer): 0 trainable.',
}
LABELS = {
    'stdn_generator_network': 'Generator network (Gen ops for s, b, C, T)',
    'stdn_generation_forward': 'Generation forward (Gen + trace warp + synthesis)',
    'physstd_generator_network': 'Generator network (frequency input, encoder-decoder, P, low-pass B/C)',
    'physstd_generation_forward': 'Generation forward (generator + 5 warps + physical synthesis)',
    'pcgan_encoder': 'Encoder E (one forward)',
    'pcgan_generator': 'Generator G (one forward)',
    'pcgan_generation_forward': 'Generation forward (2 x E + G)',
    'dsdg_decoder_generation_forward': 'Generation forward (Decoder_s, whole network)',
    'resnet18_detector': 'ResNet-18 detector (one 224 x 224 frame)',
    'stdn_discriminator_d1': 'Discriminator Disc/d1 (256 x 256)', 'stdn_discriminator_d2': 'Discriminator Disc/d2 '
    '(160 x 160)', 'stdn_discriminator_d3': 'Discriminator Disc/d3 (40 x 40)',
    'physstd_discriminator_D1': 'Discriminator D1 (resize to 32)', 'physstd_discriminator_D2': 'Discriminator D2 '
    '(resize to 96)', 'physstd_discriminator_D3': 'Discriminator D3 (256)', 'physstd_discriminator_D4':
    'Discriminator D4 (256, synthesis branch)',
    'pcgan_image_discriminator': 'Image discriminator (ImageD)', 'pcgan_patch_discriminator':
    'Patch co-occurrence discriminator (PatchD)',
    'dsdg_encoder_spoof': 'Encoder_s (netE_nir, spoof)', 'dsdg_encoder_live': 'Encoder (netE_vis, live)',
    'dsdg_attack_classifier': 'Attack classifier (netCls)', 'dsdg_identity_network':
    'LightCNN-29v2 identity network (netIP, frozen)',
}


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def canon(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def git_blob_sha256(commit, rel):
    data = subprocess.run(['git', 'show', f'{commit}:{rel}'], cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout
    return hashlib.sha256(data).hexdigest()


def units(row):
    p = row['params_total']
    row['fp32_bytes'] = None if p is None else 4 * p
    row['fp16_bytes'] = None if p is None else 2 * p
    for key, src, div in [('params_M', 'params_total', 1e6), ('trainable_M', 'params_trainable', 1e6),
                          ('macs_G', 'macs', 1e9), ('flops_G', 'flops', 1e9), ('fp32_MB', 'fp32_bytes', MB),
                          ('fp16_MB', 'fp16_bytes', MB), ('fp32_MiB', 'fp32_bytes', MIB)]:
        row[key] = None if row[src] is None else row[src] / div
    return row


def crosscheck(comp):
    p, cc = comp.get('profile'), comp.get('crosscheck') or {}
    if not p:
        return OrderedDict(status='NOT_PROFILED')
    out = OrderedDict()
    fir = sum(v['macs'] for k, v in p['by_operator'].items() if k.startswith('custom.upfirdn2d'))
    if 'flop_counter_mode' in cc:
        out['flop_counter_mode_flops'] = cc['flop_counter_mode']['total']
        out['expected_2x_aten_contraction_macs'] = 2 * (p['macs'] - fir)
        out['flop_counter_agrees'] = out['flop_counter_mode_flops'] == out['expected_2x_aten_contraction_macs']
    if 'module_hooks' in cc:
        out['module_hook_macs'] = sum(cc['module_hooks'].values())
        out['module_hooks_agree'] = out['module_hook_macs'] == p['macs']
    if 'tf_profiler' in cc:
        prof = cc['tf_profiler']['per_op_type']
        agree = OrderedDict()
        for t in ('Conv2D', 'Conv2DBackpropInput', 'MatMul', 'BiasAdd', 'AvgPool', 'Mean'):
            ours = p['by_operator'].get('tf.' + t, {}).get('flops', 0)
            if t in prof or ours:
                agree[t] = OrderedDict(tf_profiler=prof.get(t, 0), gpat_cpx_1=ours, equal=prof.get(t, 0) == ours)
        out['tf_profiler_registered_types'] = agree
        out['tf_profiler_agrees_on_contractions'] = all(v['equal'] for k, v in agree.items()
                                                        if k in ('Conv2D', 'Conv2DBackpropInput', 'MatMul'))
        diff = OrderedDict()
        for t, v in prof.items():
            ours = p['by_operator'].get('tf.' + t, {}).get('flops', 0)
            if v != ours:
                diff[t] = OrderedDict(tf_profiler=v, gpat_cpx_1=ours, difference=v - ours)
        out['tf_profiler_differences'] = diff
        const = p.get('input_independent_constant_subgraph') or {}
        out['tf_difference_explanation'] = (
            'TF profiler counts registered types over the whole pruned graph, including integer shape arithmetic and '
            'input-independent coordinate grids (%d FLOPs of float constant-subgraph work excluded here); it has no '
            'statistics for FusedBatchNorm, activations or ResizeBilinear.' % const.get('flops_excluded', 0))
    ok = [v for k, v in out.items() if k in ('flop_counter_agrees', 'module_hooks_agree',
                                             'tf_profiler_agrees_on_contractions')]
    out['status'] = ('RULES_ONLY_NO_SECOND_PATH' if not ok else 'AGREE' if all(ok) else 'DISAGREE')
    return out


def row_from_component(method, names, tracks, raw_name, raw, comp, command):
    p, pa = comp.get('profile'), comp['params']
    row = OrderedDict([
        ('method_id', method), ('method_name', names.get(method, 'Shared downstream detector')),
        ('track', tracks.get(method, 'ALL (24 detector runs)')), ('component_id', comp['component_id']),
        ('component', LABELS.get(comp['component_id'], comp['component_id'])), ('role', comp['role']),
        ('description', comp['description']), ('framework', comp['framework']), ('device', comp.get('device')),
        ('entry_point', comp.get('entry_point')), ('source_commit', raw['repo_head']),
        ('input_shapes', json.dumps([i['shape'] for i in comp.get('inputs') or []])),
        ('input_names', json.dumps([i['name'] for i in comp.get('inputs') or []])),
        ('input_dtype', 'float32'), ('input_layout', json.dumps(sorted({i['layout'] for i in comp.get('inputs')
                                                                          or []}))),
        ('batch_size', comp.get('batch_size', 1)), ('mode', comp.get('mode')),
        ('params_total', pa['total']), ('params_trainable', pa['trainable']),
        ('params_non_trainable', pa['non_trainable'] if 'non_trainable' in pa else pa['total'] - pa['trainable']),
        ('params_unique_storage', pa.get('unique_storage', pa['total'])),
        ('params_reached_by_forward', pa.get('parameters_reached_by_generation_forward', pa['total'])),
        ('buffers_numel', pa.get('buffers_numel')), ('buffers_bytes', pa.get('buffers_bytes')),
        ('actual_param_dtype', 'float32'), ('actual_param_bytes', pa.get('actual_parameter_bytes', 4 * pa['total'])),
        ('macs', p['macs'] if p else None), ('flops', p['flops'] if p else None),
        ('flops_contraction', p['flops_contraction_2xmacs'] if p else None),
        ('flops_bias', p['flops_bias_and_fused_epilogue'] if p else None),
        ('flops_other', p['flops_non_contraction'] if p else None),
        ('rng_elements', p['rng_elements'] if p else None),
        ('coverage_status', p['coverage_status'] if p else 'NOT_PROFILED_TRAINING_ONLY'),
        ('na_reason', comp.get('not_profiled_reason', '')),
        ('counted_operator_types', len(p['by_operator']) if p else None),
        ('executed_operator_invocations', p['executed_operator_invocations'] if p else None),
        ('unsupported_operators', json.dumps(list(p['unsupported'])) if p else '[]'),
        ('profiler', ('GPAT-CPX-1 TF1 static graph walk; tf.compat.v1.profiler cross-check' if comp['framework'] ==
                      'tensorflow' else 'GPAT-CPX-1 TorchDispatchMode recorder; FlopCounterMode and module-hook '
                      'cross-checks')),
        ('framework_version', raw['environment'].get('torch') or raw['environment'].get('tensorflow')),
        ('evidence', 'complexity/logs/raw/' + raw_name), ('evidence_sha256', sha(RAW / raw_name)),
        ('execution_command', command),
    ])
    if p and 'stages' in p:
        row['stages'] = json.dumps(p['stages'])
    if p:
        row['flops_by_category'] = json.dumps({k: v['flops'] for k, v in p['by_category'].items() if v['flops']})
    xc = crosscheck(comp)
    row['crosscheck_status'] = xc['status']
    if comp.get('batch_scaling'):
        b = comp['batch_scaling']
        row['batch_scaling'] = json.dumps({k: v for k, v in b.items() if not k[0].isdigit()})
    return units(row), xc


def non_neural_rows(names, tracks):
    e01 = yaml.safe_load((ROOT / CONFIGS['E01']).read_text())
    ops = e01['generation']['operator_set']
    common = OrderedDict([('framework', 'numpy / PIL / OpenCV (CPU)'), ('device', 'cpu'), ('input_dtype', 'uint8'),
                          ('batch_size', 1), ('params_total', 0), ('params_trainable', 0),
                          ('params_non_trainable', 0), ('params_unique_storage', 0), ('params_reached_by_forward', 0),
                          ('buffers_numel', 0), ('buffers_bytes', 0), ('actual_param_dtype', 'none'),
                          ('actual_param_bytes', 0), ('macs', None), ('flops', None), ('flops_contraction', None),
                          ('flops_bias', None), ('flops_other', None), ('rng_elements', None),
                          ('coverage_status', 'NOT_APPLICABLE_NON_NEURAL'), ('counted_operator_types', None),
                          ('executed_operator_invocations', None), ('unsupported_operators', '[]'),
                          ('profiler', 'source inspection (no tensor profiler applies)'), ('crosscheck_status',
                                                                                          'NOT_APPLICABLE')])
    rows = []
    r = OrderedDict([('method_id', 'E00'), ('method_name', names['E00']), ('track', tracks['E00']),
                     ('component_id', 'no_generator'), ('component', 'No generator (real TRAIN only)'),
                     ('role', 'no_generator'), ('description', 'Real-only control: no generator, bank or synthetic '
                                                               'augmentation.')])
    r.update({k: None for k in common})
    r.update(coverage_status='NOT_APPLICABLE_NO_GENERATOR', na_reason='NOT_APPLICABLE_NO_GENERATOR: E00 trains the '
             'detector on real TRAIN data only; generator parameters, MACs, FLOPs and size do not exist.',
             crosscheck_status='NOT_APPLICABLE', profiler='not applicable')
    rows.append(r)
    r = OrderedDict([('method_id', 'E01'), ('method_name', names['E01']), ('track', tracks['E01']),
                     ('component_id', 'fas_aug_pipeline'), ('component', 'Non-learned augmentation pipeline (8 '
                                                                         'operators)'),
                     ('role', 'non_neural_pipeline'),
                     ('description', 'One deterministic FAS-Aug operator per pair, chosen round-robin from: ' +
                      ', '.join(ops) + '. Colour-profile transforms, texture blending with %d asset images, '
                      'halftoning, moire, motion blur and down/up-sampling in PIL, ImageCms, OpenCV and numpy.'
                      % sum(e01['asset_enumeration']['asset_counts'].values()))])
    r.update(common)
    r.update(input_shapes=json.dumps([[256, 256, 3], [256, 256, 3]]), input_names=json.dumps(
        ['target live RGB uint8', 'source spoof RGB uint8']), input_layout=json.dumps(['HWC']),
        entry_point='methods.fas_aug.e01.E01Generator / OfficialFASAugBackend (pinned FAS-Aug 0da1dd79)',
        na_reason='NOT_APPLICABLE_NON_NEURAL: no learned parameters; the eight operators run in heterogeneous CPU '
        'libraries (LittleCMS colour transforms, OpenCV filters, PIL resampling, numpy) for which no audited '
        'arithmetic-count convention exists. Compute is not zero.', mode='deterministic per-pair operator')
    rows.append(r)
    r = OrderedDict([('method_id', 'E02'), ('method_name', names['E02']), ('track', tracks['E02']),
                     ('component_id', 'freqsub_pipeline'), ('component', 'Non-learned FFT amplitude substitution'),
                     ('role', 'non_neural_pipeline'),
                     ('description', 'Per channel: fft2 of target and source (float64), fftshift, amplitude '
                      'substitution inside selected 16 x 16 blocks and their conjugates, target phase kept, '
                      'ifftshift, ifft2, real part, clip and rint. 9 two-dimensional 256 x 256 complex FFTs per '
                      'image (3 channels x 2 forward + 1 inverse).')])
    r.update(common)
    r.update(input_shapes=json.dumps([[256, 256, 3], [256, 256, 3]]), input_names=json.dumps(
        ['target live RGB uint8', 'source spoof RGB uint8']), input_layout=json.dumps(['HWC']),
        framework='numpy (pocketfft, float64, CPU)', entry_point='methods.freq_sub.e02.substitute',
        na_reason='NOT_APPLICABLE_NON_NEURAL: no learned parameters. The arithmetic of numpy pocketfft depends on its '
        'mixed-radix factorisation and is not established implementation-faithfully, so no total is given; the '
        'transforms are O(N log N) per 256 x 256 channel. Compute is not zero.', mode='deterministic per-pair')
    rows.append(r)
    return [units(x) for x in rows]


def fmt(v, scale, digits=3):
    return 'N/A' if v is None else f'{v / scale:,.{digits}f}'


def write_analysis(results, registry):
    """COMPLEXITY_ANALYSIS.md: a readable summary generated from the registry (no hand-typed numbers)."""
    lines = ['# Previous-work hardware-independent complexity analysis', '',
             'Status: **%s** under convention GPAT-CPX-1 ([protocol](complexity_protocol.yaml)). Independent '
             'validation: [audit/COMPLEXITY_INDEPENDENT_AUDIT.md](audit/COMPLEXITY_INDEPENDENT_AUDIT.md). The report '
             'chapter is Chapter 21 of the [HTML](../Previous_Work_Complete_Report.html) and '
             '[DOCX](../Previous_Work_Complete_Report.docx) compendium (tables T35-T41, figures F32-F36).'
             % results['status'], '',
             'Scope: parameters, MACs, FLOPs and standardised weight size only. No training, no scientific image '
             'generation, no face image, bank, VAL or TEST access, no inference on data, no latency, throughput, '
             'utilisation, memory or energy measurement. Synthetic tensors at batch size 1; checkpoints opened '
             'read-only for identity.', '',
             '| Method | Component | Params (M) | Trainable (M) | MACs (G) | FLOPs (G) | FP32 (MB) | FP16 (MB) | '
             'Coverage |', '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for r in results['rows']:
        lines.append('| %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
            'Detector' if r['method_id'] == 'SHARED' else r['method_id'], r['component'],
            fmt(r['params_total'], 1e6), fmt(r['params_trainable'], 1e6), fmt(r['macs'], 1e9),
            fmt(r['flops'], 1e9), fmt(r['fp32_bytes'], 1e6), fmt(r['fp16_bytes'], 1e6), r['coverage_status']))
    lines += ['', 'N/A is never zero compute. ' + ' '.join(r['na_reason'] for r in results['rows'] if r['na_reason']),
              '', '## Training-only modules (never part of generation cost)', '',
              '| Method | Component | Params | Trainable | MACs | FLOPs | Coverage |', '|---|---|---:|---:|---:|---:|---|']
    for r in results['training_only_rows']:
        lines.append('| %s | %s | %s | %s | %s | %s | %s |' % (
            r['method_id'], r['component'], fmt(r['params_total'], 1, 0), fmt(r['params_trainable'], 1, 0),
            fmt(r['macs'], 1, 0), fmt(r['flops'], 1, 0), r['coverage_status']))
    dc = registry['detector_checkpoints']
    lines += ['', '## Identity', '',
              '- Detector: %d selected M10 checkpoints; file and state SHA256 match M10: %s; strict load into the '
              'profiled ResNet-18: %s; one architecture (%s parameter elements).' % (
                  dc['count'], dc['all_file_sha256_match_m10'] and dc['all_state_sha256_match_m10'],
                  dc['all_strict_load_into_profiled_architecture'], dc['distinct_parameter_elements'][0]),
              '- Generators: three seeds each for E03, E04, E05, E06b and E06c verified against the closure '
              'registries ([model registry](complexity_model_registry.json)).',
              '- E06b and E06c share the generation architecture: %s.' %
              registry['architecture_identity']['E06b_vs_E06c']['same_generation_architecture'],
              '', '## Files', '',
              '- `complexity_results.json` / `.csv`: the registry (exact integers plus display units).',
              '- `complexity_operator_coverage.csv`: every executed operator type per component.',
              '- `complexity_model_registry.json`, `complexity_source_provenance.json`: identities and provenance.',
              '- `logs/raw/*.json`: raw profiler records; `logs/host/`: exact host commands and logs.',
              '- `scripts/`: profiler, host runner, collector and independent validator.', '',
              '## Rebuild', '',
              'Profiling (GPU host, frozen environments): `scripts/run_profiling_host.sh <work_dir>`. Then, from the '
              'repository root:', '',
              '    python outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/complexity/scripts/collect_complexity_results.py',
              '    python outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/complexity/scripts/validate_complexity_results.py',
              '']
    (CX / 'COMPLEXITY_ANALYSIS.md').write_text('\n'.join(lines))


def main():
    report = json.loads((OUT / 'data/report_data.json').read_text())
    names = {m['method']: m['name'] for m in report['methods']}
    tracks = {m['method']: m['track'] for m in report['methods']}
    commands = {k: (HOST / (v + '.command')).read_text().strip() for k, v in COMMANDS.items()}
    raws = {f.name: json.loads(f.read_text()) for f in sorted(RAW.glob('*.json'))}
    script_sha = sha(CX / 'scripts/profile_model_complexity.py')
    assert all(r['script_sha256'] == script_sha for r in raws.values()), 'raw records come from another profiler'
    rows, xcs = non_neural_rows(names, tracks), OrderedDict()
    training_rows = []
    for method, raw_name in RAWFILES.items():
        raw = raws[raw_name]
        for comp in raw['components']:
            row, xc = row_from_component(method, names, tracks, raw_name, raw, comp, commands[raw_name])
            xcs[method + ':' + comp['component_id']] = xc
            (training_rows if comp['role'].startswith('training_only') else rows).append(row)
    # Trainable = updated by the method's own training (protocol). PyTorch modules constructed for profiling have
    # requires_grad=True, so DSDG modules outside the frozen Adam parameter set are set to 0 trainable here.
    for r in training_rows:
        if r['component_id'] in DSDG_NOT_OPTIMIZED:
            r['params_trainable'], r['params_non_trainable'] = 0, r['params_total']
            r['na_reason'] = DSDG_NOT_OPTIMIZED[r['component_id']]
            units(r)
    # E05 generation forward = encoder (shared weights, run twice) + generator: compose its storage from the parts
    parts = {r['component_id']: r for r in rows if r['method_id'] == 'E05'}
    composite = parts['pcgan_generation_forward']
    for field in ('buffers_numel', 'buffers_bytes', 'actual_param_bytes'):
        composite[field] = parts['pcgan_encoder'][field] + parts['pcgan_generator'][field]
    key = lambda r: ((list(ORDER) + ['SHARED']).index(r['method_id']), r['component_id'])
    order_rows = [r for m in list(ORDER) + ['SHARED'] for r in rows if r['method_id'] == m]
    training_rows.sort(key=key)
    # identity, sources and configs
    clone_commit = {m: raws[f]['repo_head'] for m, f in RAWFILES.items()}
    sources = OrderedDict()
    for method, raw_name in RAWFILES.items():
        raw = raws[raw_name]
        files = OrderedDict()
        for rel, digest in raw['source_files'].items():
            files[rel] = OrderedDict(sha256=digest,
                                     equals_clone_commit_blob=git_blob_sha256(raw['repo_head'], rel) == digest,
                                     equals_snapshot_bec9331=git_blob_sha256(BASE, rel) == digest,
                                     role=('identity_tooling' if rel in IDENTITY_TOOLING else 'model_definition'))
            if not files[rel]['equals_snapshot_bec9331']:
                files[rel]['snapshot_difference'] = IDENTITY_TOOLING.get(rel, 'UNEXPLAINED')
        pinned = raw.get('pinned_source') or {}
        table = json.loads(subprocess.run(['git', 'show', f'{BASE}:methods/common/learned_bank_sources.json'],
                                          cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout)['families']
        family = {'E03': 'STDN', 'E05': 'PCGAN', 'E06b': 'DSDG', 'E06c': 'DSDG'}.get(method)
        pinned_files = pinned.get('files', {})
        upstream = OrderedDict()
        if family:
            for rel, digest in table[family]['files'].items():
                upstream[rel] = OrderedDict(committed_sha256=digest, verified_on_host=pinned_files.get(rel) == digest)
        cfg = CONFIGS[method]
        config = OrderedDict(path=cfg, sha256=git_blob_sha256(raw['repo_head'], cfg),
                             equals_snapshot_bec9331=git_blob_sha256(raw['repo_head'], cfg) ==
                             git_blob_sha256(BASE, cfg))
        model_files = OrderedDict((k, v['sha256']) for k, v in files.items())
        model_files.update(OrderedDict(('upstream/' + k, v['committed_sha256']) for k, v in upstream.items()))
        if method == 'E04':
            model_files.update(OrderedDict(('frozen/' + k, v) for k, v in raw['frozen_sources'].items())
                               if isinstance(raw.get('frozen_sources'), dict) else {})
        if method == 'SHARED':
            model_files['torchvision'] = raw['environment']['torchvision']
            model_files['imagenet_weights_sha256'] = raw['imagenet_weights_sha256']
        ancestor = subprocess.run(['git', 'merge-base', '--is-ancestor', raw['repo_head'], BASE], cwd=ROOT).returncode
        sources[method] = OrderedDict(execution_clone_commit=raw['repo_head'],
                                      execution_clone_is_ancestor_of_snapshot=ancestor == 0, repo_files=files,
                                      pinned_upstream_files=upstream, config=config,
                                      model_source_sha256=canon(model_files), model_config_sha256=config['sha256'],
                                      environment=raw['environment'], raw_record=OrderedDict(
                                          path='complexity/logs/raw/' + raw_name, sha256=sha(RAW / raw_name),
                                          script_sha256=raw['script_sha256'], convention=raw['convention']),
                                      execution_command=commands[raw_name])
    for r in order_rows + training_rows:
        s = sources.get(r['method_id'])
        r['model_source_sha256'] = s['model_source_sha256'] if s else None
        r['model_config_sha256'] = (s['model_config_sha256'] if s else
                                    git_blob_sha256(BASE, CONFIGS[r['method_id']]) if r['method_id'] in CONFIGS else None)
        if r['method_id'] in ('E01', 'E02'):
            r['source_commit'] = BASE
            r['evidence'] = CONFIGS[r['method_id']] + '; ' + r['entry_point']
            r['evidence_sha256'] = git_blob_sha256(BASE, CONFIGS[r['method_id']])
    # checkpoint identity
    ident = OrderedDict()
    for method, raw_name in RAWFILES.items():
        if method == 'SHARED':
            continue
        ident[method] = raws[raw_name]['checkpoint_identity']
    det = raws['detector.json']['detector_checkpoints']
    ckpt_ref = {m: sorted({(x['checkpoint_size_bytes']) for x in v}) for m, v in ident.items()}
    ckpt_ref['SHARED'] = sorted({x['file_size_bytes'] for x in det})
    for r in order_rows + training_rows:
        r['checkpoint_file_bytes_reference'] = json.dumps(ckpt_ref.get(r['method_id'], []))
    # method summary: one generation-forward row per experiment variant plus the shared detector
    summary = []
    for m in ORDER:
        g = next((r for r in order_rows if r['method_id'] == m and r['role'] in ('generation_forward',
                                                                                  'non_neural_pipeline',
                                                                                  'no_generator')), None)
        summary.append(OrderedDict((k, g[k]) for k in ('method_id', 'method_name', 'track', 'component_id',
                                                        'params_total', 'macs', 'flops', 'fp32_bytes',
                                                        'coverage_status', 'na_reason')))
    detector_row = next(r for r in order_rows if r['method_id'] == 'SHARED')
    fixtures = {k: raws[k] for k in ('fixtures_torch.json', 'fixtures_tf.json')}
    e05 = raws['e05.json']
    validations = OrderedDict([
        ('fixtures_torch_all_pass', fixtures['fixtures_torch.json']['all_pass']),
        ('fixtures_tf_all_pass', fixtures['fixtures_tf.json']['all_pass']),
        ('fir_rule_validation', e05['fir_rule_validation']),
        ('fused_bias_act_rule_validation', e05['fused_bias_act_rule_validation']),
        ('crosschecks', xcs),
    ])
    results = OrderedDict([
        ('schema', 'gpat_complexity_results_v1'), ('convention', 'GPAT-CPX-1'),
        ('protocol', OrderedDict(path='complexity/complexity_protocol.yaml', sha256=sha(CX / 'complexity_protocol.yaml'))),
        ('status', 'PROFILED' if all(r['coverage_status'] in ('FULL_FORWARD', 'NOT_APPLICABLE_NO_GENERATOR',
                                                               'NOT_APPLICABLE_NON_NEURAL') for r in order_rows)
         else 'PARTIAL'),
        ('units', OrderedDict(params_M='1e6 parameters', macs_G='1e9 MACs', flops_G='1e9 FLOPs',
                              fp32_MB='1e6 bytes', fp16_MB='1e6 bytes', fp32_MiB='1,048,576 bytes')),
        ('rows', order_rows), ('training_only_rows', training_rows), ('method_summary', summary),
        ('detector', OrderedDict((k, detector_row[k]) for k in ('params_total', 'macs', 'flops', 'fp32_bytes',
                                                                'fp16_bytes', 'coverage_status'))),
        ('validations', validations),
        ('raw_records', OrderedDict((k, sha(RAW / k)) for k in sorted(raws))),
    ])
    (CX / 'complexity_results.json').write_text(json.dumps(results, indent=1, ensure_ascii=False) + '\n')
    fields = list(dict.fromkeys(k for r in order_rows + training_rows for k in r))
    with (CX / 'complexity_results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in order_rows + training_rows:
            w.writerow({k: ('' if r.get(k) is None else r.get(k)) for k in fields})
    cov = []
    for method, raw_name in RAWFILES.items():
        for comp in raws[raw_name]['components']:
            p = comp.get('profile')
            if not p:
                continue
            for op, v in p['by_operator'].items():
                cov.append(OrderedDict([('method_id', method), ('component_id', comp['component_id']),
                                        ('operator', op), ('category', v['category']),
                                        ('invocations', v['invocations']), ('macs', v['macs']), ('flops', v['flops']),
                                        ('counted', v['category'] != 'UNSUPPORTED'),
                                        ('example_modules', '; '.join(v['modules'][:3]))]))
    with (CX / 'complexity_operator_coverage.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(cov[0]))
        w.writeheader()
        w.writerows(cov)
    registry = OrderedDict([
        ('schema', 'gpat_complexity_model_registry_v1'),
        ('methods', OrderedDict((m, OrderedDict(name=names[m], track=tracks[m], components=[
            r['component_id'] for r in order_rows + training_rows if r['method_id'] == m],
            execution_clone_commit=clone_commit.get(m), model_source_sha256=sources.get(m, {}).get(
                'model_source_sha256'), model_config_sha256=(sources[m]['model_config_sha256'] if m in sources else
                                                             git_blob_sha256(BASE, CONFIGS[m]) if m in CONFIGS else
                                                             None))) for m in ORDER)),
        ('architecture_identity', OrderedDict([
            ('E06b_vs_E06c', OrderedDict(
                same_generation_architecture=raws['dsdg_E06b.json']['components'][0]['params'] ==
                raws['dsdg_E06c.json']['components'][0]['params'],
                generation_macs_equal=raws['dsdg_E06b.json']['components'][0]['profile']['macs'] ==
                raws['dsdg_E06c.json']['components'][0]['profile']['macs'],
                difference='Decoder_s(hdim=128) and its latent input are identical; the variants differ in training '
                           'pairing and supervision (attack classifier with 2 vs 1 outputs, identity pair loss weight). '
                           'Established from the constructed modules and the strict checkpoint loads, not from file '
                           'sizes.')),
        ])),
        ('generator_checkpoints', ident),
        ('detector_checkpoints', OrderedDict([
            ('runs', det), ('count', len(det)),
            ('all_file_sha256_match_m10', all(x['file_sha256_matches_m10'] for x in det)),
            ('all_state_sha256_match_m10', all(x['state_sha256_matches_m10'] for x in det)),
            ('all_strict_load_into_profiled_architecture', all(x['strict_load_ok'] and x['shapes_and_dtypes_equal']
                                                               for x in det)),
            ('distinct_parameter_elements', sorted({x['parameter_elements'] for x in det})),
            ('distinct_head_shapes', sorted({tuple(x['fc_weight_shape']) for x in det})),
            ('profiled_once_reason', 'All 24 selected checkpoints share one architecture and head; complexity is a '
                                     'property of the architecture, so one profile covers every run.'),
        ])),
    ])
    (CX / 'complexity_model_registry.json').write_text(json.dumps(registry, indent=1, ensure_ascii=False) + '\n')
    prov = OrderedDict([
        ('schema', 'gpat_complexity_source_provenance_v1'), ('report_snapshot_commit', BASE),
        ('profiler', OrderedDict(path='complexity/scripts/profile_model_complexity.py', sha256=script_sha)),
        ('host_runner', OrderedDict(path='complexity/scripts/run_profiling_host.sh',
                                    sha256=sha(CX / 'scripts/run_profiling_host.sh'))),
        ('host', 'GPU host of the frozen runs (RTX 3090 present; CPU used except E05); host-side work directory '
                 'complexity_profiling_20261205_final'),
        ('raw_records', OrderedDict((k, OrderedDict(sha256=sha(RAW / k), command=commands[k],
                                                     environment=raws[k]['environment'],
                                                     repo_head=raws[k]['repo_head'])) for k in sorted(raws))),
        ('methods', sources),
        ('non_neural_sources', OrderedDict((m, OrderedDict(config=CONFIGS[m], config_sha256=git_blob_sha256(BASE,
                                                                                                          CONFIGS[m]),
                                                            implementation={'E01': ['methods/fas_aug/e01.py',
                                                                                    'methods/fas_aug/official.py'],
                                                                            'E02': ['methods/freq_sub/e02.py']}[m],
                                                            implementation_sha256={
                                                                rel: git_blob_sha256(BASE, rel) for rel in
                                                                {'E01': ['methods/fas_aug/e01.py',
                                                                         'methods/fas_aug/official.py'],
                                                                 'E02': ['methods/freq_sub/e02.py']}[m]}))
                                           for m in ('E01', 'E02'))),
    ])
    (CX / 'complexity_source_provenance.json').write_text(json.dumps(prov, indent=1, ensure_ascii=False) + '\n')
    write_analysis(results, registry)
    print(json.dumps({'rows': len(order_rows), 'training_only_rows': len(training_rows), 'status': results['status'],
                      'crosschecks': {k: v['status'] for k, v in xcs.items()}}, indent=1))


if __name__ == '__main__':
    main()
