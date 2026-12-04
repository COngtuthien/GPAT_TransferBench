"""Report tables T35-T41 from the machine-readable complexity registry (complexity/complexity_results.json).

Called by collect_verified_results.py after the T24 source registry is final, so the frozen-evidence registry and
tables T01-T34 stay unchanged. Complexity files are not frozen bec9331 evidence: they are recorded with their SHA256 in
source_provenance.json under 'complexity_sources' and never added to the bec9331 source registry.
"""
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
ROOT = OUT.parents[2]
CX = OUT / 'complexity'
REL = 'outputs/reports/PREVIOUS_WORK_COMPLETE_REPORT/complexity/'
NA = 'N/A'
COVERAGE = {'FULL_FORWARD': 'Full forward', 'NOT_APPLICABLE_NO_GENERATOR': 'N/A: no generator',
            'NOT_APPLICABLE_NON_NEURAL': 'N/A: non-neural', 'NOT_PROFILED_TRAINING_ONLY': 'Not profiled',
            'PARTIAL_SUPPORTED_OPS': 'Partial (supported ops)'}
SHORT = {'no_generator': 'No generator', 'fas_aug_pipeline': 'Augmentation pipeline (8 operators)',
         'freqsub_pipeline': 'FFT amplitude substitution', 'stdn_generator_network': 'Generator network',
         'stdn_generation_forward': 'Generation forward', 'physstd_generator_network': 'Generator network',
         'physstd_generation_forward': 'Generation forward', 'pcgan_encoder': 'Encoder E',
         'pcgan_generator': 'Generator G', 'pcgan_generation_forward': 'Generation forward (2E + G)',
         'dsdg_decoder_generation_forward': 'Generation forward (Decoder_s)', 'resnet18_detector':
         'ResNet-18 detector'}
HEADERS = {'component': 'Component', 'params_M': 'Parameters (M)', 'trainable_M': 'Trainable (M)',
           'macs_G': 'MACs (G)', 'flops_G': 'FLOPs (G)', 'fp32_MB': 'FP32 weights (MB)', 'fp16_MB': 'FP16 weights (MB)',
           'coverage': 'Coverage', 'params_total': 'Parameters', 'params_trainable': 'Trainable', 'buffers':
           'Buffer elements', 'macs': 'MACs', 'flops': 'FLOPs', 'fp32_MiB': 'FP32 weights (MiB)',
           'contraction_MF': 'Contractions', 'bias_MF': 'Bias', 'normalization_MF': 'Normalisation',
           'activation_MF': 'Activation', 'elementwise_MF': 'Element-wise', 'resampling_MF': 'Resampling, pooling',
           'reduction_MF': 'Reduction', 'total_MF': 'Total MFLOPs', 'framework': 'Framework',
           'operator_types': 'Operator types', 'invocations': 'Operator calls', 'unsupported': 'Unsupported',
           'second_path': 'Independent path', 'agreement': 'Agreement', 'artifact': 'Artifact',
           'seeds_verified': 'Checkpoints verified', 'generator_params': 'Parameters',
           'fp32_weight_MB': 'FP32 weights (MB)', 'checkpoint_file_MB': 'Checkpoint file (MB)',
           'checkpoint_contents': 'Checkpoint contents', 'classification': 'Classification',
           'parameters': 'Parameters', 'reason': 'Reason'}
CATEGORIES = [('contraction', 'Contractions (2 x MACs)'), ('bias', 'Bias'), ('normalization', 'Normalisation'),
              ('activation', 'Activation'), ('elementwise', 'Element-wise'), ('resampling', 'Resampling and pooling'),
              ('reduction', 'Reduction')]
CONTRACTION = ('convolution', 'conv_transpose', 'matmul', 'fir_filter')
RESAMPLING = ('interpolation', 'pooling')


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def size_range(sizes):
    lo, hi = '%.3f' % (min(sizes) / 1e6), '%.3f' % (max(sizes) / 1e6)
    return lo if lo == hi else lo + '-' + hi


def num(v, scale=1):
    return NA if v is None else v if scale == 1 else v / scale


def method(r):
    return 'Detector' if r['method_id'] == 'SHARED' else r['method_id']


def comp(r):
    return SHORT.get(r['component_id'], r['component'])


def load():
    return json.loads((CX / 'complexity_results.json').read_text())


def add_complexity_tables(table, TABLES):
    res = load()
    reg = json.loads((CX / 'complexity_model_registry.json').read_text())
    rows, training = res['rows'], res['training_only_rows']
    results, registry, protocol = (REL + 'complexity_results.json', REL + 'complexity_model_registry.json',
                                   REL + 'complexity_protocol.yaml')
    coverage_csv, provenance = REL + 'complexity_operator_coverage.csv', REL + 'complexity_source_provenance.json'
    main = [dict(method=method(r), component=comp(r), params_M=num(r['params_total'], 1e6),
                 trainable_M=num(r['params_trainable'], 1e6), macs_G=num(r['macs'], 1e9), flops_G=num(r['flops'], 1e9),
                 fp32_MB=num(r['fp32_bytes'], 1e6), fp16_MB=num(r['fp16_bytes'], 1e6),
                 coverage=COVERAGE[r['coverage_status']]) for r in rows]
    table(35, 'Hardware-independent complexity comparison', main, [results, protocol],
          info='One forward pass at batch size 1 under convention GPAT-CPX-1. 1 MB = 1,000,000 bytes. N/A is not zero: '
               'E00 has no generator, and E01/E02 are non-neural CPU pipelines whose compute is not counted. Rows of '
               'one method are separate boundaries and are never added together.')
    exact = [dict(method=method(r), component=comp(r), params_total=num(r['params_total']),
                  params_trainable=num(r['params_trainable']), buffers=num(r['buffers_numel']),
                  macs=num(r['macs']), flops=num(r['flops']), fp32_bytes=num(r['fp32_bytes']),
                  fp32_MiB=num(r['fp32_bytes'], 1048576), rng_draws=num(r['rng_elements']),
                  input_shapes=r.get('input_shapes') or NA) for r in rows]
    table(36, 'Exact complexity integers and binary sizes', exact, [results],
          ['method', 'component', 'params_total', 'params_trainable', 'buffers', 'macs', 'flops', 'fp32_MiB'],
          'Exact integers from the registry. Buffers (normalisation statistics, FIR kernels) are not parameters. '
          'MiB = 1,048,576 bytes. The export adds FP32 bytes, random draws and input shapes.')
    aux = [dict(method=method(r), component=comp(r), params_total=num(r['params_total']),
                params_trainable=num(r['params_trainable']), macs=num(r['macs']), flops=num(r['flops']),
                fp32_MB=num(r['fp32_bytes'], 1e6), input=r.get('input_shapes') or NA,
                coverage=COVERAGE[r['coverage_status']], note=r['na_reason'] or '') for r in training]
    table(37, 'Training-only discriminators and auxiliary networks', aux, [results],
          ['method', 'component', 'params_total', 'params_trainable', 'macs', 'flops', 'fp32_MB', 'coverage'],
          'Used only during generator training; never part of the generation cost. Trainable means updated by the '
          'frozen training optimizer: the DSDG identity network (frozen, pretrained) and attack classifier are outside '
          'it (0 trainable). PCGAN PatchD is not profiled because its input is a random set of crops; its '
          'parameters come from the constructed module and the checkpoints.')
    decomposition = []
    for r in rows:
        if not r.get('flops_by_category'):
            continue
        c = json.loads(r['flops_by_category'])
        out = dict(method=method(r), component=comp(r))
        assert sum(c.get(k, 0) for k in CONTRACTION) == r['flops_contraction'] + r['flops_bias']
        groups = {'contraction': r['flops_contraction'], 'bias': r['flops_bias'] + c.get('bias', 0),
                  'resampling': sum(c.get(k, 0) for k in RESAMPLING)}
        for key, _ in CATEGORIES:
            out[key + '_MF'] = groups.get(key, c.get(key, 0)) / 1e6
        out['total_MF'] = r['flops'] / 1e6
        out['contraction_share'] = groups['contraction'] / r['flops']
        assert sum(groups.get(k, c.get(k, 0)) for k, _ in CATEGORIES) == r['flops'], r['component_id']
        decomposition.append(out)
    table(38, 'FLOPs decomposition by operator category', decomposition, [results, coverage_csv],
          ['method', 'component', 'contraction_MF', 'bias_MF', 'normalization_MF', 'activation_MF', 'elementwise_MF',
           'resampling_MF', 'reduction_MF', 'total_MF'],
          'MFLOPs (millions of FLOPs) per category; categories sum exactly to the total. Contractions are exactly 2 x MACs (convolution, '
          'transposed convolution, matrix products, FIR filtering); Bias holds bias additions inside or after them. '
          'The PCGAN fused bias-activation kernel is counted under Activation.', percent=['contraction_share'])
    xc = res['validations']['crosschecks']
    check = []
    for r in rows + training:
        if r['coverage_status'] in ('NOT_APPLICABLE_NO_GENERATOR', 'NOT_APPLICABLE_NON_NEURAL'):
            continue
        v = xc.get(r['method_id'] + ':' + r['component_id'], {})
        second = ('FlopCounter + hooks' if 'flop_counter_agrees' in v else 'TF profiler (contractions)'
                  if 'tf_profiler_agrees_on_contractions' in v else NA)
        check.append(dict(method=method(r), component=comp(r), framework={'torch': 'PyTorch', 'tensorflow':
                                                                           'TensorFlow 1'}[r['framework']],
                          operator_types=num(r['counted_operator_types']),
                          invocations=num(r['executed_operator_invocations']),
                          unsupported=len(json.loads(r['unsupported_operators'])) if r['macs'] is not None else NA,
                          coverage=COVERAGE[r['coverage_status']], second_path=second,
                          agreement={'AGREE': 'Agree', 'RULES_ONLY_NO_SECOND_PATH': 'Rules only',
                                     'NOT_PROFILED': NA}.get(r['crosscheck_status'], r['crosscheck_status'])))
    table(39, 'Operator coverage and independent cross-checks', check, [results, coverage_csv],
          info='Operator types and invocations recorded inside the forward boundary. Agreement compares contraction '
               'counts with an independent counting path. TF discriminators are checked by recomputing every '
               'logged contraction from its shapes (Rules only).')
    ident = []
    for m, runs in reg['generator_checkpoints'].items():
        gen = next(r for r in rows if r['method_id'] == m and r['role'] == 'generation_forward')
        size = sorted({x['checkpoint_size_bytes'] for x in runs})
        ident.append(dict(method=m, artifact='Generator checkpoint (%s)' % ('TF1 bundle' if m in ('E03', 'E04')
                                                                         else 'PyTorch'),
                          seeds_verified=len(runs), generator_params=gen['params_total'],
                          fp32_weight_MB=gen['fp32_bytes'] / 1e6,
                          checkpoint_file_MB=size_range(size),
                          checkpoint_contents=CONTENTS[m]))
    dc = reg['detector_checkpoints']
    det = next(r for r in rows if r['method_id'] == 'SHARED')
    ident.append(dict(method='Detector', artifact='Selected M10 detector checkpoints', seeds_verified=dc['count'],
                      generator_params=det['params_total'], fp32_weight_MB=det['fp32_bytes'] / 1e6,
                      checkpoint_file_MB=size_range([x['file_size_bytes'] for x in dc['runs']]),
                      checkpoint_contents=CONTENTS['Detector']))
    table(40, 'Checkpoint identity and file size versus weight size', ident, [registry, results],
          info='Checkpoint files are reference values only and are not weight sizes. The parameter column is the '
               'generation network (detector for the last row).')
    na = [dict(method=method(r), component=comp(r), classification=COVERAGE[r['coverage_status']],
               parameters=num(r['params_total']), reason=r['na_reason'].split(': ', 1)[1],
               description=r['description']) for r in rows if r['coverage_status'].startswith('NOT_APPLICABLE')]
    table(41, 'Not-applicable and non-neural classifications', na, [results, provenance],
          ['method', 'classification', 'parameters', 'reason'],
          'MACs and FLOPs are not applicable. They are not zero.')
    for key in ('T36', 'T37', 'T38', 'T39', 'T40'):
        TABLES[key]['thousands'] = [c for c in TABLES[key]['columns'] if c.endswith('_MF') or c in (
            'params_total', 'params_trainable', 'buffers', 'macs', 'flops', 'fp32_bytes', 'generator_params',
            'seeds_verified', 'invocations')]
    for key in ('T35', 'T36', 'T37', 'T38', 'T39', 'T40', 'T41'):
        TABLES[key]['complexity'] = True
    sources = [results, registry, protocol, coverage_csv, provenance, REL + 'complexity_results.csv',
               REL + 'audit/COMPLEXITY_VALIDATION.json']
    return {p: {'sha256': sha(ROOT / p), 'origin': 'complexity profiling (this report revision; not bec9331 evidence)'}
            for p in sources}


CONTENTS = {
    'E03': 'Generator, three discriminators, 170 EMA shadows, other training variables (747 in total)',
    'E04': 'Generator, four discriminators, 288 optimizer slots (500 variables)',
    'E05': 'Encoder, generator, ImageD, PatchD (+ buffers)',
    'E06b': 'Decoder_s state dict only',
    'E06c': 'Decoder_s state dict only',
    'Detector': 'ResNet-18 state, BN statistics and run metadata',
}
