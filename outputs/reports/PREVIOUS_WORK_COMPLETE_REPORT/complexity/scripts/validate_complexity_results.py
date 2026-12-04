"""Independent validation of the complexity registry (no model construction, no framework import).

Recomputes the reported numbers by routes that do not share code with the profiler:
  * closed-form architecture derivations (ResNet-18 detector, DSDG Decoder_s) typed from the layer definitions;
  * per-invocation recomputation of every logged contraction from its recorded shapes;
  * parameter constants frozen in the training code, checkpoint state and checkpoint-index element counts;
  * weight-size arithmetic in bytes, MB (10^6) and MiB (2^20);
  * batch-scaling, fixture, FIR-rule and cross-check evidence;
  * model and source identity, data-access counters and scientific-artifact integrity.
Writes complexity/audit/COMPLEXITY_VALIDATION.json and complexity/audit/COMPLEXITY_INDEPENDENT_AUDIT.md.
"""
import csv
import hashlib
import importlib.util
import json
import math
import re
import subprocess
from pathlib import Path

import yaml

CX = Path(__file__).resolve().parents[1]
OUT = CX.parent
ROOT = OUT.parents[2]
BASE = 'bec9331b68eb204983f6d2b7b81257cd6ae5d741'
CHECKS = []


def check(name, ok, detail=''):
    CHECKS.append({'check': name, 'pass': bool(ok), 'detail': detail})
    if not ok:
        print('FAIL', name, detail)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def git_show(commit, rel):
    return subprocess.run(['git', 'show', f'{commit}:{rel}'], cwd=ROOT, check=True, stdout=subprocess.PIPE).stdout


# ------------------------------------------------------------------ closed-form architecture derivations
def resnet18_closed_form():
    macs, params = 0, 0
    macs += 112 * 112 * 64 * 3 * 49              # stem 7x7/2
    params += 64 * 3 * 49 + 2 * 64               # stem conv + BN
    cin, size = 64, 56
    for stage, cout in enumerate([64, 128, 256, 512]):
        for block in range(2):
            stride = 2 if (stage > 0 and block == 0) else 1
            out = size // stride
            macs += out * out * cout * cin * 9 + out * out * cout * cout * 9
            params += cout * cin * 9 + cout * cout * 9 + 4 * cout
            if stride == 2:
                macs += out * out * cout * cin
                params += cout * cin + 2 * cout
            cin, size = cout, out
    macs += 512 * 1                               # fc 512 -> 1
    params += 512 + 1
    return macs, params


def decoder_s_closed_form(hdim=128):
    macs = 3 * hdim * 8192
    params = 3 * hdim * 8192 + 8192               # fc with bias
    blocks = [(512, 512, 4), (512, 512, 8), (512, 512, 16), (512, 256, 32), (256, 128, 64), (128, 64, 128),
              (64, 64, 128)]
    for cin, cout, size in blocks:                # 3x3 convs without bias, 1x1 expansion iff channels change
        p = cin * cout * 9 + cout * cout * 9 + (cin * cout if cin != cout else 0)
        params += p
        macs += p * size * size
    params += 64 * 6 * 25 + 6                     # output conv 5x5 with bias
    macs += 64 * 6 * 25 * 256 * 256
    return macs, params


def recompute_contraction(entry, framework):
    op, s = entry['op'], entry['shape']
    if framework == 'tensorflow':
        if op == 'tf.Conv2D':
            return math.prod(s['output']) * s['filter'][0] * s['filter'][1] * s['filter'][2]
        if op == 'tf.Conv2DBackpropInput':
            return math.prod(s['input']) * s['filter'][0] * s['filter'][1] * s['filter'][2]
        if op in ('tf.MatMul', 'tf.BatchMatMul', 'tf.BatchMatMulV2'):
            return math.prod(s['output']) * s['a'][-1]
    else:
        if op.startswith('custom.upfirdn2d'):
            kh, kw = s['kernel']
            ux, uy = s['up']
            return math.prod(s['output']) * (kh // uy) * (kw // ux)
        if 'weight' in s:
            k = math.prod(s['weight'][2:])
            if s['transposed']:
                return math.prod(s['input']) * s['weight'][1] * k
            return math.prod(s['output']) * s['weight'][1] * k
        if 'a' in s:
            return math.prod(s['output']) * s['a'][-1]
    raise ValueError(op)


def main():
    res = json.loads((CX / 'complexity_results.json').read_text())
    reg = json.loads((CX / 'complexity_model_registry.json').read_text())
    prov = json.loads((CX / 'complexity_source_provenance.json').read_text())
    protocol = yaml.safe_load((CX / 'complexity_protocol.yaml').read_text())
    raws = {p.name: json.loads(p.read_text()) for p in sorted((CX / 'logs/raw').glob('*.json'))}
    rows = {(r['method_id'], r['component_id']): r for r in res['rows'] + res['training_only_rows']}

    # ---- protocol and profiler rule tables agree
    spec = importlib.util.spec_from_file_location('cpx', CX / 'scripts/profile_model_complexity.py')
    cpx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cpx)                      # stdlib-only module body; no framework import
    rules = protocol['metrics']['flops']['rules_per_output_element']
    check('protocol convention id equals profiler', protocol['convention_id'] == cpx.CONVENTION == res['convention'])
    check('protocol: 1 MAC = 2 FLOPs', protocol['metrics']['flops']['one_mac_equals_flops'] == 2)
    check('protocol bilinear rule equals profiler (7)', rules['bilinear_interpolation'] == 7)
    check('protocol element-wise coefficient equals profiler tables',
          rules['elementwise_arithmetic'] == cpx.ELEMENTWISE['add'] == cpx.ELEMENTWISE_TF['Add'] == 1
          and rules['lerp_addcmul_addcdiv'] == cpx.ELEMENTWISE['lerp'] == cpx.ELEMENTWISE['addcmul'] == 2
          and rules['clip_by_value_tf'] == cpx.ELEMENTWISE_TF['ClipByValue'] == 2
          and rules['squared_difference_tf'] == cpx.ELEMENTWISE_TF['SquaredDifference'] == 2)
    check('protocol hash recorded in results', res['protocol']['sha256'] == sha(CX / 'complexity_protocol.yaml'))
    check('normalisation rule: inference 4n + 2C', cpx.norm_rule(100, 4, 4, False, True, False)['flops'] == 408)
    check('normalisation rule: statistics 8n + 4G (affine)', cpx.norm_rule(100, 4, 4, True, True, False)['flops']
          == 816)

    # ---- raw records and scripts
    script = sha(CX / 'scripts/profile_model_complexity.py')
    check('every raw record produced by the committed profiler', all(r['script_sha256'] == script
                                                                    for r in raws.values()))
    check('raw record hashes equal the registry', all(sha(CX / 'logs/raw' / k) == v for k, v in
                                                       res['raw_records'].items()) and len(raws) == 8)
    listing = dict(line.split()[::-1] for line in (CX / 'logs/raw_sha256.txt').read_text().splitlines())
    check('raw record hashes equal the host listing', all(sha(CX / 'logs/raw' / k) ==
                                                          listing[next(p for p in listing if p.endswith('/' + k))]
                                                          for k in raws))
    check('no data access in any profiling process', all(r['data_access'] == {
        'face_images': 0, 'bank_rows': 0, 'val_records': 0, 'test_records': 0, 'checkpoint_writes': 0,
        'inputs': 'synthetic tensors only'} for r in raws.values()))
    check('training guards installed in every PyTorch process', all(
        r.get('training_guards', {}).get('installed') for r in raws.values() if r['environment'].get('torch')))
    check('CPU profiling except E05', all(r['environment']['CUDA_VISIBLE_DEVICES'] in ('', None)
                                          for k, r in raws.items() if k != 'e05.json')
          and raws['e05.json']['environment']['CUDA_VISIBLE_DEVICES'] == '0')

    # ---- closed-form derivations
    m, p = resnet18_closed_form()
    det = rows[('SHARED', 'resnet18_detector')]
    check('ResNet-18 MACs equal the closed form', det['macs'] == m, f'{det["macs"]} vs {m}')
    check('ResNet-18 parameters equal the closed form', det['params_total'] == p == 11_177_025, f'{p}')
    check('ResNet-18 parameters equal torchvision 11,689,512 - 513,000 + 513', p == 11_689_512 - 513_000 + 513)
    check('ResNet-18 contraction FLOPs = 2 x MACs', det['flops_contraction'] == 2 * m)
    m, p = decoder_s_closed_form()
    for method in ('E06b', 'E06c'):
        r = rows[(method, 'dsdg_decoder_generation_forward')]
        check(f'{method} Decoder_s MACs equal the closed form', r['macs'] == m, f'{r["macs"]} vs {m}')
        check(f'{method} Decoder_s parameters equal the closed form', r['params_total'] == p, f'{p}')
    adapter = git_show(BASE, 'methods/dsdg/bank_adapter.py').decode()
    netg = re.search(r'NETG_PARAMETERS = \((\d[\d_]*), (\d+)\)', adapter)
    check('DSDG parameters equal the frozen NETG_PARAMETERS constant', int(netg.group(1).replace('_', '')) ==
          rows[('E06b', 'dsdg_decoder_generation_forward')]['params_total'])
    runner = git_show(BASE, 'methods/pcgan/training_runner.py').decode()
    counts = {k: int(v) for k, v in re.findall(r'(\w+)=(\d+)', re.search(r'COUNTS = dict\(([^)]*)\)',
                                                                          runner).group(1))}
    for cid, key in [('pcgan_encoder', 'Encoder'), ('pcgan_generator', 'Generator'),
                     ('pcgan_image_discriminator', 'ImageD'), ('pcgan_patch_discriminator', 'PatchD')]:
        check(f'E05 {key} parameters equal the frozen training COUNTS', rows[('E05', cid)]['params_total']
              == counts[key], f'{rows[("E05", cid)]["params_total"]} vs {counts[key]}')

    graph = git_show(BASE, 'methods/dsdg/training_graph.py').decode()
    optimized = re.search(r'def build_optimizer\(torch, ([^)]*)\):.*?torch\.optim\.Adam\((.*?)lr=lr\)', graph, re.S)
    members = set(re.findall(r'list\((\w+)\.parameters\(\)\)', optimized.group(2)))
    check('DSDG optimizer parameter set is netE_nir, netE_vis, netG (bec9331)', members == {'netE_nir', 'netE_vis',
                                                                                           'netG'}, str(members))
    for method in ('E06b', 'E06c'):
        trainable = {cid: rows[(method, cid)]['params_trainable'] for cid in (
            'dsdg_encoder_spoof', 'dsdg_encoder_live', 'dsdg_decoder_generation_forward', 'dsdg_attack_classifier',
            'dsdg_identity_network')}
        check(f'{method} trainable parameters follow the optimizer set (netCls and netIP 0)',
              trainable['dsdg_attack_classifier'] == trainable['dsdg_identity_network'] == 0 and all(
                  trainable[c] == rows[(method, c)]['params_total'] for c in ('dsdg_encoder_spoof', 'dsdg_encoder_live',
                                                                              'dsdg_decoder_generation_forward')))
    runner_groups = re.search(r"for group, components in \[\('G', \(([^)]*)\)\), \('D', \(([^)]*)\)\)\]", runner)
    check('E05 optimizer groups cover all four modules (all parameters trainable)',
          set(re.findall(r"'(\w+)'", runner_groups.group(1) + runner_groups.group(2))) == set(counts) and all(
              rows[('E05', c)]['params_trainable'] == rows[('E05', c)]['params_total'] for c in (
                  'pcgan_encoder', 'pcgan_generator', 'pcgan_image_discriminator', 'pcgan_patch_discriminator')))

    # ---- per-invocation recomputation and FLOPs decomposition
    n_entries = 0
    for name, raw in raws.items():
        for comp in raw.get('components', []):
            prof = comp.get('profile')
            if not prof:
                continue
            fw = comp['framework']
            total = sum(recompute_contraction(e, fw) for e in prof['contraction_log'])
            n_entries += len(prof['contraction_log'])
            check(f'{name}:{comp["component_id"]} MACs recomputed from logged shapes', total == prof['macs'],
                  f'{total} vs {prof["macs"]}')
            check(f'{name}:{comp["component_id"]} FLOPs = 2 MACs + bias + other',
                  prof['flops'] == 2 * prof['macs'] + prof['flops_bias_and_fused_epilogue'] +
                  prof['flops_non_contraction'] == sum(v['flops'] for v in prof['by_category'].values()))
            check(f'{name}:{comp["component_id"]} no unsupported operator', not prof['unsupported'] and
                  prof['coverage_status'] == 'FULL_FORWARD')
    e = rows[('E05', 'pcgan_encoder')]
    g = rows[('E05', 'pcgan_generator')]
    f = rows[('E05', 'pcgan_generation_forward')]
    check('E05 generation MACs = 2 x encoder + generator', f['macs'] == 2 * e['macs'] + g['macs'])
    check('E05 generation FLOPs = 2 x encoder + generator', f['flops'] == 2 * e['flops'] + g['flops'])
    check('E05 generation parameters = encoder + generator', f['params_total'] == e['params_total'] +
          g['params_total'])
    check('E05 generation buffers and bytes = encoder + generator (encoder counted once)',
          f['buffers_numel'] == e['buffers_numel'] + g['buffers_numel'] == 52 and
          f['actual_param_bytes'] == 4 * f['params_total'])
    for method, net, fwd in [('E03', 'stdn_generator_network', 'stdn_generation_forward'),
                             ('E04', 'physstd_generator_network', 'physstd_generation_forward')]:
        a, b = rows[(method, net)], rows[(method, fwd)]
        stages = json.loads(b['stages'])
        check(f'{method} network MACs = generation-forward MACs (synthesis has no contraction)', a['macs'] ==
              b['macs'])
        check(f'{method} generation forward = network stage + synthesis stage',
              sum(s['flops'] for s in stages.values()) == b['flops'] and
              next(s['flops'] for k, s in stages.items() if k.startswith('generator')) == a['flops'])

    # ---- parameter accounting paths and checkpoints
    for name, raw in raws.items():
        for comp in raw.get('components', []):
            pa = comp['params']
            if 'path1_equals_path2' in pa:
                check(f'{name}:{comp["component_id"]} named_parameters = state_dict parameter entries',
                      pa['path1_equals_path2'] and pa['shared_aliases'] == 0 and pa['unique_storage'] == pa['total'])
    for row in reg['generator_checkpoints']['E05']:
        for key, cid in [('Encoder', 'pcgan_encoder'), ('Generator', 'pcgan_generator'),
                         ('ImageD', 'pcgan_image_discriminator'), ('PatchD', 'pcgan_patch_discriminator')]:
            r = rows[('E05', cid)]
            check(f'E05 seed {row["seed"]} {key}: checkpoint = params + persistent buffers + same keys',
                  row[key + '_state_elements'] == r['params_total'] + r['buffers_numel'] and
                  row[key + '_keys_shapes_equal'] and row[key + '_all_finite'])
    check('E05 strict load of all four modules', all(raws['e05.json']['strict_load_seed42'].values()))
    for method in ('E06b', 'E06c'):
        for row in reg['generator_checkpoints'][method]:
            check(f'{method} seed {row["seed"]} checkpoint strict load and element count',
                  row['strict_load_ok'] and row['keys_shapes_equal'] and row['all_finite'] and
                  row['state_elements'] == rows[(method, 'dsdg_decoder_generation_forward')]['params_total'])
    for method, gen, discs in [('E03', 'stdn_generation_forward', ['stdn_discriminator_d1', 'stdn_discriminator_d2',
                                                                  'stdn_discriminator_d3']),
                               ('E04', 'physstd_generation_forward', ['physstd_discriminator_D%d' % i
                                                                      for i in range(1, 5)])]:
        for row in reg['generator_checkpoints'][method]:
            cov = row['coverage']
            check(f'{method} seed {row["seed"]} checkpoint covers every graph variable',
                  cov.get('graph_variables_covered', cov.get('restored_variables')) ==
                  raws[method.lower() + '.json']['graph_structure']['global_variables'])
            check(f'{method} seed {row["seed"]} index generator parameters = profiled parameters',
                  row['index_generator_param_elements'] == rows[(method, gen)]['params_total'])
            check(f'{method} seed {row["seed"]} index discriminator parameters = profiled discriminators',
                  row['index_discriminator_param_elements'] == sum(rows[(method, d)]['params_total'] for d in discs))
    dc = reg['detector_checkpoints']
    check('24 detector checkpoints: file SHA256, state SHA256, strict load, one architecture',
          dc['count'] == 24 and dc['all_file_sha256_match_m10'] and dc['all_state_sha256_match_m10'] and
          dc['all_strict_load_into_profiled_architecture'] and dc['distinct_parameter_elements'] ==
          [det['params_total']] and dc['distinct_head_shapes'] == [[1, 512]])
    closure = json.loads((ROOT / 'outputs/audit/M10_TRAIN_VAL_MATRIX_CLOSURE.json').read_text())
    check('detector identity rows are the 24 M10 runs', sorted((r['method_id'], r['seed']) for r in dc['runs']) ==
          sorted((r['group'], r['seed']) for r in closure['runs']) and
          all(r['file_sha256'] == next(c['checkpoint_file_sha256'] for c in closure['runs']
                                       if c['group'] == r['method_id'] and c['seed'] == r['seed']) for r in dc['runs']))
    expected_ckpt = {}
    for method in ('E03', 'E04', 'E05', 'E06b', 'E06c'):
        with (ROOT / f'outputs/audit/{method.upper()}_THREE_SEED_FINAL_CHECKPOINTS.csv').open() as fh:
            expected_ckpt[method] = list(csv.DictReader(fh))
    for method, rr in reg['generator_checkpoints'].items():
        check(f'{method}: three seeds verified', sorted(r['seed'] for r in rr) == [42, 1337, 2026])
        if method in ('E05', 'E06b', 'E06c'):
            for r in rr:
                exp = next(x for x in expected_ckpt[method] if int(x['seed']) == r['seed'])
                digest = exp.get('final_checkpoint_sha256') or exp.get('final_netG_sha256')
                check(f'{method} seed {r["seed"]} checkpoint SHA256 equals the closure registry',
                      r['checkpoint_sha256'] == digest)

    # ---- weight size, units and rounding
    for r in res['rows'] + res['training_only_rows']:
        if r['params_total'] is None:
            check(f'{r["method_id"]}:{r["component_id"]} N/A row carries a reason', r['na_reason'].startswith(
                'NOT_APPLICABLE'))
            continue
        P = r['params_total']
        check(f'{r["method_id"]}:{r["component_id"]} weight bytes and units',
              r['fp32_bytes'] == 4 * P and r['fp16_bytes'] == 2 * P and r['actual_param_bytes'] == 4 * P and
              math.isclose(r['fp32_MB'], 4 * P / 1e6, rel_tol=0, abs_tol=1e-12) and
              math.isclose(r['fp32_MiB'], 4 * P / 1048576, rel_tol=0, abs_tol=1e-12) and
              (P == 0 or r['fp32_MB'] > r['fp32_MiB']) and
              math.isclose(r['params_M'], P / 1e6, rel_tol=0, abs_tol=1e-12) and
              (r['macs'] is None or math.isclose(r['macs_G'], r['macs'] / 1e9, rel_tol=0, abs_tol=1e-12)))
    for method in ('E01', 'E02'):
        r = rows[(method, {'E01': 'fas_aug_pipeline', 'E02': 'freqsub_pipeline'}[method])]
        check(f'{method} non-neural: 0 parameters, MACs/FLOPs N/A (never 0)', r['params_total'] == 0 and
              r['macs'] is None and r['flops'] is None and r['coverage_status'] == 'NOT_APPLICABLE_NON_NEURAL' and
              'not zero' in r['na_reason'])
    r = rows[('E00', 'no_generator')]
    check('E00 has no generator values', r['params_total'] is None and r['macs'] is None and
          r['coverage_status'] == 'NOT_APPLICABLE_NO_GENERATOR')

    # ---- batch scaling, fixtures, rule validation, cross-checks
    for name, cid in [('detector.json', 'resnet18_detector'), ('e05.json', 'pcgan_encoder'),
                      ('dsdg_E06b.json', 'dsdg_decoder_generation_forward'),
                      ('dsdg_E06c.json', 'dsdg_decoder_generation_forward')]:
        comp = next(c for c in raws[name]['components'] if c['component_id'] == cid)
        b = comp['batch_scaling']
        check(f'{name}:{cid} MACs linear and FLOPs affine in batch', b['macs_linear_in_batch'] and
              b['flops_affine_in_batch'] and b['1']['macs'] == comp['profile']['macs'])
        if 'production_batch_profile' in comp:
            pb = comp['production_batch_profile']
            check(f'{name} production batch 100 = 100 x batch 1', pb['macs'] == 100 * comp['profile']['macs'] and
                  pb['flops'] == 100 * comp['profile']['flops'])
    ft, ftf = raws['fixtures_torch.json'], raws['fixtures_tf.json']
    check('PyTorch rule fixtures pass (conv, grouped, depthwise, transposed, linear, norms, pools, interpolation)',
          ft['all_pass'] and len(ft['cases']) >= 18)
    check('PyTorch fixtures: FlopCounterMode = 2 x MACs', all(c['flop_counter_equals_2xmacs'] for c in ft['cases']))
    check('PyTorch fixtures: batch and resolution scaling', ft['resolution_scaling']['ratio_is_4'] and
          next(c for c in ft['cases'] if c['case'] == 'conv3x3_bias_n2_h32')['macs'] ==
          2 * next(c for c in ft['cases'] if c['case'] == 'conv3x3_bias_n1_h32')['macs'])
    check('unsupported operators are detected, not hidden', ft['unsupported_operator_detection']['coverage_status']
          == 'PARTIAL_SUPPORTED_OPS' and ft['unsupported_operator_detection']['unsupported'])
    check('TF rule fixtures pass', ftf['all_pass'] and len(ftf['cases']) >= 6 and all(c['pass'] for c in
                                                                                     ftf['cases']))
    tfc = {c['case']: c for c in ftf['cases']}
    check('TF profiler Conv2D/Conv2DBackpropInput/MatMul = 2 x MACs on fixtures',
          tfc['conv3x3_same']['tf_profiler']['Conv2D'] == 2 * tfc['conv3x3_same']['macs'] and
          tfc['conv2d_transpose_s2']['tf_profiler']['Conv2DBackpropInput'] == 2 * tfc['conv2d_transpose_s2']['macs']
          and tfc['matmul']['tf_profiler']['MatMul'] == 2 * tfc['matmul']['macs'])
    fir = raws['e05.json']['fir_rule_validation']
    check('FIR rule: custom CUDA upfirdn2d equals native reference numerically', all(
        x['max_abs_difference_custom_vs_native'] < 1e-5 for x in fir))
    check('FIR rule identities hold on every fixture', all(
        x['rule_equals_output_x_taps_over_up2'] and x['native_equals_dense_full_resolution'] and
        x['output_size_equals_ceil_full_over_down'] for x in fir))
    fba = raws['e05.json']['fused_bias_act_rule_validation']
    check('fused_bias_act rule equals the native formula count', fba['equal'] and fba['max_abs_difference'] < 1e-5)
    xc = res['validations']['crosschecks']
    check('every profiled generation, detector and PyTorch auxiliary component agrees with its second path',
          all(v['status'] == 'AGREE' for k, v in xc.items() if not k.split(':')[1].startswith(
              ('stdn_discriminator', 'physstd_discriminator', 'pcgan_patch'))))
    for k, v in xc.items():
        if 'tf_profiler_differences' in v:
            const = next(c['profile']['input_independent_constant_subgraph'] for c in
                         raws[k.split(':')[0].lower() + '.json']['components'] if c['component_id'] == k.split(':')[1])
            extra = sum(d['difference'] for d in v['tf_profiler_differences'].values())
            check(f'{k} TF profiler differences are confined to Mul and reconcile with excluded constant/integer work',
                  set(v['tf_profiler_differences']) <= {'Mul'} and extra >= const['flops_excluded'] and
                  extra - const['flops_excluded'] <= 2 * 65536 + 64)

    # ---- identity of sources and configuration
    for method, s in prov['methods'].items():
        files = s['repo_files'].values()
        check(f'{method} every profiled repository file equals its execution-clone commit blob',
              all(f['equals_clone_commit_blob'] for f in files) and s['execution_clone_is_ancestor_of_snapshot'])
        check(f'{method} model-definition files identical in the execution clone and snapshot bec9331',
              all(f['equals_snapshot_bec9331'] for f in files if f['role'] == 'model_definition') and
              any(f['role'] == 'model_definition' for f in files))
        check(f'{method} every snapshot difference is identity tooling with a recorded reason',
              all(f['role'] == 'identity_tooling' and f['snapshot_difference'] != 'UNEXPLAINED'
                  for f in files if not f['equals_snapshot_bec9331']))
        check(f'{method} configuration identical to snapshot bec9331', s['config']['equals_snapshot_bec9331'])
        check(f'{method} pinned upstream files verified on host', all(
            f['verified_on_host'] for f in s['pinned_upstream_files'].values()))
    check('E06b and E06c share the generation architecture', reg['architecture_identity']['E06b_vs_E06c'][
        'same_generation_architecture'] and reg['architecture_identity']['E06b_vs_E06c']['generation_macs_equal'])

    # ---- registry formats agree
    with (CX / 'complexity_results.csv').open() as fh:
        csv_rows = list(csv.DictReader(fh))
    check('CSV and JSON registry rows agree', len(csv_rows) == len(rows) and all(
        str(rows[(c['method_id'], c['component_id'])][k] if rows[(c['method_id'], c['component_id'])][k] is not None
            else '') == c[k] for c in csv_rows for k in ('params_total', 'macs', 'flops', 'fp32_bytes',
                                                         'coverage_status')))

    # ---- scientific artifacts unchanged
    changed = subprocess.run(['git', 'diff', '--name-only', BASE, '--', 'outputs/audit', 'configs', 'methods',
                              'gpatbench', 'manifests', 'third_party', 'docs'], cwd=ROOT, check=True, text=True,
                             stdout=subprocess.PIPE).stdout.split()
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'outputs/audit', 'configs', 'methods',
                            'gpatbench', 'manifests'], cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE).stdout
    check('M10/M11/M12 evidence, configs and code unchanged since bec9331', not changed and not dirty,
          ', '.join(changed[:5]))
    m11 = json.loads((ROOT / 'outputs/audit/M11_TEST/M11_TEST_EVALUATION_CLOSURE.json').read_text())
    check('M11 closure status unchanged', m11['status'] == 'M11_PREVIOUS_WORK_TEST_EVALUATION_COMPLETED_AND_AUDITED')

    passed = sum(c['pass'] for c in CHECKS)
    out = {'schema': 'gpat_complexity_validation_v1', 'status': 'PASS' if passed == len(CHECKS) else 'FAIL',
           'checks_total': len(CHECKS), 'checks_passed': passed, 'contraction_invocations_recomputed': n_entries,
           'closed_form': {'resnet18_macs': resnet18_closed_form()[0], 'resnet18_params': resnet18_closed_form()[1],
                           'decoder_s_macs': decoder_s_closed_form()[0], 'decoder_s_params': decoder_s_closed_form()[1]},
           'checks': CHECKS}
    (CX / 'audit/COMPLEXITY_VALIDATION.json').write_text(json.dumps(out, indent=1) + '\n')
    lines = ['# Complexity independent audit', '', f'**{out["status"]}** — {passed}/{len(CHECKS)} checks; '
             f'{n_entries:,} logged contraction invocations recomputed from their shapes.', '',
             'The validator imports no deep-learning framework and constructs no model. It recomputes the registry '
             'by routes independent of the profiler: closed-form layer derivations (ResNet-18: '
             f'{out["closed_form"]["resnet18_macs"]:,} MACs, {out["closed_form"]["resnet18_params"]:,} parameters; '
             f'DSDG Decoder_s: {out["closed_form"]["decoder_s_macs"]:,} MACs, '
             f'{out["closed_form"]["decoder_s_params"]:,} parameters), per-invocation recomputation, the parameter '
             'constants frozen in the training code, checkpoint state and checkpoint-index element counts, weight-size '
             'arithmetic, batch scaling, fixture and FIR-rule evidence, source identity and data-access counters.', '',
             '| Check | Result | Detail |', '|---|---|---|']
    lines += [f'| {c["check"]} | {"PASS" if c["pass"] else "FAIL"} | {c["detail"]} |' for c in CHECKS]
    (CX / 'audit/COMPLEXITY_INDEPENDENT_AUDIT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: out[k] for k in ('status', 'checks_total', 'checks_passed',
                                          'contraction_invocations_recomputed')}))
    if out['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
