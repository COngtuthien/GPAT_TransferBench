"""Hardware-independent complexity profiler for the GPAT-TransferBench v1.0 previous-work models.

Post-hoc architecture analysis only. Every forward pass uses synthetic tensors (seeded normal or uniform values) with
the frozen input shapes. No face image, bank row, VAL or TEST record is read; no checkpoint is written; no optimizer
exists. Checkpoints are opened read-only for identity verification (SHA256, key/shape coverage, strict load into a
fresh instance), never for prediction.

Counting convention GPAT-CPX-1 (complexity_protocol.yaml is the normative text):
  MACs   fused multiply-accumulate operations of tensor contractions: convolution (incl. grouped, depthwise and
         transposed), matrix products, and fixed-kernel FIR filtering (upfirdn2d). Bias additions are not MACs.
  FLOPs  all floating-point arithmetic of the declared forward boundary: 2 x MACs + bias additions + element-wise
         arithmetic, activations, normalization, pooling, interpolation and reductions, by the per-operator rules
         below. Data movement, indexing, dtype casts, integer index arithmetic and random-number generation are
         0 FLOPs (RNG draws are reported separately). Transcendental functions count 1 FLOP per element.
A component is FULL_FORWARD only when every executed operator inside its boundary has a rule; otherwise it is
PARTIAL_SUPPORTED_OPS and the unsupported operators are listed.

Python 3.8 compatible (the TF1 environment); PyTorch and TensorFlow are imported only by their own targets.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import OrderedDict, defaultdict

CONVENTION = 'GPAT-CPX-1'
SCRIPT_VERSION = '1.0.0'


def prod(xs):
    out = 1
    for x in xs:
        out *= int(x)
    return out


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def git_head(path):
    try:
        return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def file_identity(root, rels):
    return OrderedDict((rel, sha256_file(os.path.join(root, rel))) for rel in rels)


# =============================================================================================== shared rule table
# Element-wise operators: FLOPs per output element (applied only when the operator works on floating-point values).
ELEMENTWISE = {
    'add': 1, 'sub': 1, 'rsub': 1, 'mul': 1, 'div': 1, 'true_divide': 1, 'neg': 1, 'reciprocal': 1, 'pow': 1,
    'sqrt': 1, 'rsqrt': 1, 'exp': 1, 'log': 1, 'sigmoid': 1, 'tanh': 1, 'relu': 1, 'leaky_relu': 1, 'hardtanh': 1,
    'elu': 1, 'gelu': 1, 'silu': 1, 'abs': 1, 'maximum': 1, 'minimum': 1, 'clamp': 1, 'clamp_min': 1,
    'clamp_max': 1, 'clip': 1, 'floor': 1, 'ceil': 1, 'round': 1, 'trunc': 1, 'sign': 1, 'square': 1, 'erf': 1,
    'sin': 1, 'cos': 1, 'threshold': 1, 'eq': 1, 'ne': 1, 'gt': 1, 'lt': 1, 'ge': 1, 'le': 1, 'fmod': 1,
    'remainder': 1, 'softplus': 1, 'hardsigmoid': 1, 'lerp': 2, 'addcmul': 2, 'addcdiv': 2,
}
# Operators that move, view, select, allocate, cast or index data: 0 FLOPs by declaration.
ZERO_TORCH = {
    'view', '_unsafe_view', 'reshape', '_reshape_alias', 'permute', 'transpose', 't', 'expand', 'expand_as',
    'contiguous', 'clone', 'copy', '_to_copy', 'to', 'cat', 'stack', 'slice', 'select', 'index_select', 'gather',
    'index', 'split', 'split_with_sizes', 'unbind', 'chunk', 'squeeze', 'unsqueeze', 'flatten', 'unflatten',
    'narrow', 'as_strided', 'detach', 'alias', 'lift_fresh', 'lift_fresh_copy', 'empty', 'empty_like', 'new_empty',
    'new_empty_strided', 'empty_strided', 'zeros', 'zeros_like', 'ones', 'ones_like', 'full', 'full_like', 'fill',
    'zero', 'new_zeros', 'new_ones', 'new_full', 'scalar_tensor', 'arange', 'constant_pad_nd', 'reflection_pad2d',
    'replication_pad2d', 'flip', 'roll', 'repeat', 'where', 'masked_fill', 'slice_scatter', 'select_scatter',
    '_local_scalar_dense', 'upsample_nearest2d', '_upsample_nearest_exact2d', 'upsample_nearest1d',
    'upsample_nearest3d', 'pixel_shuffle', 'set', 'resize', 'unfold', 'col2im', 'im2col', 'sym_size', 'sym_stride',
    'sym_numel', 'sym_storage_offset', 'is_same_size', '_has_compatible_shallow_copy_type', 'dim', 'size',
    'dropout', 'native_dropout', 'feature_dropout',        # eval mode: identity
    '_record_function_enter', '_record_function_enter_new', '_record_function_exit',   # profiler annotations
}
RNG_TORCH = {'normal', 'randn', 'randn_like', 'rand', 'rand_like', 'uniform', 'bernoulli', 'random', 'randint'}
CONV_TORCH = {'convolution', '_convolution', 'convolution_overrideable', 'conv2d', 'conv1d', 'conv3d',
              'conv_transpose2d', 'mkldnn_convolution', 'cudnn_convolution', 'cudnn_convolution_transpose'}
BN_TORCH = {'native_batch_norm', '_native_batch_norm_legit', '_native_batch_norm_legit_no_training',
            '_native_batch_norm_legit_functional', 'cudnn_batch_norm', 'miopen_batch_norm', 'batch_norm'}


def zero(category='data_movement'):
    return {'category': category, 'macs': 0, 'flops': 0}


def norm_rule(n, channels, groups, stats, affine, running_update):
    """Normalization y = gamma (x - mu) / sqrt(var + eps) + beta, counted by its defining formula.
    stats: mean (1/element) + variance (3/element: subtract, square, accumulate) + 4 per group (two divisions,
    eps addition, rsqrt). Inference: 2 per channel (eps addition, rsqrt). Normalize 2/element (subtract, multiply);
    affine 2/element (multiply, add). Running-statistics update 6 per channel when it executes."""
    flops = 2 * n + (2 * n if affine else 0)
    if stats:
        flops += 4 * n + 4 * groups
    else:
        flops += 2 * channels
    if running_update:
        flops += 6 * channels
    return {'category': 'normalization', 'macs': 0, 'flops': flops}


# =============================================================================================== PyTorch engine
def torch_engine():
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    def is_tensor(x):
        return isinstance(x, torch.Tensor)

    def tensors(obj):
        return [x for x in tree_flatten(obj)[0] if is_tensor(x)]

    def first(obj):
        t = tensors(obj)
        return t[0] if t else None

    def floating(*xs):
        return any(is_tensor(x) and (x.is_floating_point() or x.is_complex()) for x in xs)

    def conv_macs(inp, weight, out, transposed):
        k = prod(weight.shape[2:])
        if transposed:   # weight [Cin, Cout/g, k...]; every input element meets Cout/g * k taps
            return inp.numel() * int(weight.shape[1]) * k
        return out.numel() * int(weight.shape[1]) * k     # weight [Cout, Cin/g, k...]

    def rule(name, func, args, kwargs, out):
        base = name[:-1] if name.endswith('_') and not name.endswith('__') else name
        o = first(out)
        if base in CONV_TORCH:
            inp, weight = args[0], args[1]
            if base in ('convolution', '_convolution', 'convolution_overrideable'):
                bias, transposed = args[2], bool(args[6])
            elif base == 'cudnn_convolution_transpose' or base == 'conv_transpose2d':
                bias, transposed = (args[2] if base == 'conv_transpose2d' and len(args) > 2 else None), True
            elif base == 'mkldnn_convolution':
                bias, transposed = args[2], False
            else:
                bias = args[2] if len(args) > 2 and is_tensor(args[2]) else None
                transposed = False
            macs = conv_macs(inp, weight, o, transposed)
            flops = 2 * macs + (o.numel() if is_tensor(bias) else 0)
            return {'category': 'conv_transpose' if transposed else 'convolution', 'macs': macs, 'flops': flops,
                    'shape': {'input': list(inp.shape), 'weight': list(weight.shape), 'output': list(o.shape),
                              'bias': is_tensor(bias), 'transposed': transposed,
                              'groups': int(args[8]) if base in ('convolution', '_convolution') else None}}
        if base in ('mm', 'addmm', 'bmm', 'baddbmm', '_addmm_activation'):
            a, b = (args[1], args[2]) if base in ('addmm', 'baddbmm', '_addmm_activation') else (args[0], args[1])
            k = int(a.shape[-1])
            macs = o.numel() * k
            flops = 2 * macs + (o.numel() if base in ('addmm', 'baddbmm') else 0) + \
                (2 * o.numel() if base == '_addmm_activation' else 0)
            return {'category': 'matmul', 'macs': macs, 'flops': flops,
                    'shape': {'a': list(a.shape), 'b': list(b.shape), 'output': list(o.shape),
                              'bias': base in ('addmm', 'baddbmm', '_addmm_activation')}}
        if base in BN_TORCH:
            x = args[0]
            if base == '_native_batch_norm_legit_no_training':
                weight, running, training = args[1], args[3], False
            elif base == '_native_batch_norm_legit' and len(args) == 6:      # no_stats overload
                weight, running, training = args[1], None, True
            else:
                weight, running, training = args[1], args[3], bool(args[5])
            c = int(x.shape[1])
            stats = training or not is_tensor(running)
            return norm_rule(x.numel(), c, c, stats, is_tensor(weight), training and is_tensor(running))
        if base == 'native_layer_norm':
            x, shape, weight = args[0], args[1], args[2]
            g = x.numel() // prod(shape)
            return norm_rule(x.numel(), g, g, True, is_tensor(weight), False)
        if base == 'native_group_norm':
            x, weight, n, c, groups = args[0], args[1], args[3], args[4], args[6]
            return norm_rule(x.numel(), int(c), int(n) * int(groups), True, is_tensor(weight), False)
        if base in ('max_pool2d_with_indices', 'max_pool2d'):
            k = args[1] if isinstance(args[1], (list, tuple)) else [args[1], args[1]]
            k = list(k) * (2 if len(k) == 1 else 1)
            return {'category': 'pooling', 'macs': 0, 'flops': o.numel() * (prod(k) - 1)}
        if base == 'avg_pool2d':
            k = args[1] if isinstance(args[1], (list, tuple)) else [args[1], args[1]]
            k = list(k) * (2 if len(k) == 1 else 1)
            return {'category': 'pooling', 'macs': 0, 'flops': o.numel() * prod(k)}
        if base in ('_adaptive_avg_pool2d', 'adaptive_avg_pool2d'):
            x = args[0]
            if x.shape[-1] % o.shape[-1] or x.shape[-2] % o.shape[-2]:
                return None
            return {'category': 'pooling', 'macs': 0, 'flops': x.numel()}
        if base in ('max', 'min') and len(tensors(args)) == 2:          # element-wise max/min of two tensors
            return {'category': 'elementwise', 'macs': 0, 'flops': o.numel()}
        if base in ('sum', 'amax', 'amin', 'max', 'min', 'mean', 'prod', 'var', 'std', 'var_mean', 'std_mean',
                    'linalg_vector_norm', 'norm') and len(tensors(args)) == 1 and \
                (base not in ('max', 'min') or len(args) > 1):
            x = args[0]
            if not floating(x):
                return zero('integer')
            n_in, n_out = x.numel(), o.numel()
            flops = {'sum': n_in - n_out, 'amax': n_in - n_out, 'amin': n_in - n_out, 'max': n_in - n_out,
                     'min': n_in - n_out, 'prod': n_in - n_out, 'mean': n_in, 'var': 3 * n_in, 'std': 3 * n_in + n_out,
                     'var_mean': 3 * n_in, 'std_mean': 3 * n_in + n_out, 'linalg_vector_norm': 2 * n_in,
                     'norm': 2 * n_in}[base]
            return {'category': 'reduction', 'macs': 0, 'flops': flops}
        if base == 'upsample_bilinear2d':
            return {'category': 'interpolation', 'macs': 0, 'flops': 7 * o.numel()}
        if base in RNG_TORCH:
            return {'category': 'rng', 'macs': 0, 'flops': 0, 'rng_elements': o.numel()}
        if base in ZERO_TORCH:
            return zero()
        if base in ELEMENTWISE:
            if o is None:
                return None
            if not floating(*tensors(args)) and not floating(o):
                return zero('integer')
            return {'category': 'activation' if base in ('relu', 'leaky_relu', 'sigmoid', 'tanh', 'hardtanh', 'elu',
                                                         'gelu', 'silu', 'softplus', 'hardsigmoid', 'threshold')
                    else 'elementwise', 'macs': 0, 'flops': ELEMENTWISE[base] * o.numel()}
        return None

    class ModuleStack(object):
        def __init__(self):
            self.stack, self.names, self.handles = [], {}, []

        def name_modules(self, roots):
            for prefix, root in roots.items():
                for n, m in root.named_modules():
                    self.names.setdefault(id(m), prefix + ('.' + n if n else ''))

        def __enter__(self):
            from torch.nn.modules.module import register_module_forward_pre_hook, register_module_forward_hook

            def pre(mod, inp):
                self.stack.append(self.names.get(id(mod), type(mod).__name__))

            def post(mod, inp, out):
                if self.stack:
                    self.stack.pop()
            self.handles = [register_module_forward_pre_hook(pre), register_module_forward_hook(post)]
            return self

        def __exit__(self, *exc):
            for h in self.handles:
                h.remove()

        def current(self):
            return self.stack[-1] if self.stack else '<top>'

    class Recorder(TorchDispatchMode):
        def __init__(self, stack):
            super().__init__()
            self.stack, self.records = stack, []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            name = func.overloadpacket.__name__
            try:
                r = rule(name, func, args, kwargs, out)
            except Exception as exc:            # never hide a rule failure: it becomes an unsupported operator
                r = None
                name = name + ' [rule error: %s]' % type(exc).__name__
            rec = {'op': 'aten.' + name, 'overload': str(func), 'module': self.stack.current()}
            if r is None:
                rec.update({'category': 'UNSUPPORTED', 'macs': 0, 'flops': 0,
                            'out_shape': list(first(out).shape) if first(out) is not None else None})
            else:
                rec.update(r)
            self.records.append(rec)
            return out

    guards = {'optimizer_constructions': 0, 'optimizer_steps': 0, 'backward_passes': 0, 'torch_saves': 0}

    def forbid(name):
        def forbidden(*a, **k):
            guards[name] += 1
            raise RuntimeError('complexity profiling forbids ' + name)
        return forbidden
    torch.optim.Optimizer.__init__ = forbid('optimizer_constructions')
    torch.optim.Optimizer.step = forbid('optimizer_steps')
    torch.Tensor.backward = forbid('backward_passes')
    torch.autograd.backward = forbid('backward_passes')
    torch.save = forbid('torch_saves')
    return {'torch': torch, 'Recorder': Recorder, 'ModuleStack': ModuleStack, 'rule': rule, 'guards': guards}


class CustomOpRecorder(object):
    """Wraps a compiled extension module (pybind functions are invisible to the dispatcher) and records each call
    with the GPAT-CPX-1 rule for that kernel. The original function is called unchanged."""

    def __init__(self, real, records, stack, rules):
        self._real, self._records, self._stack, self._rules = real, records, stack, rules

    def __getattr__(self, name):
        target = getattr(self._real, name)
        if name not in self._rules:
            return target
        rule = self._rules[name]

        def wrapped(*args):
            out = target(*args)
            rec = {'op': 'custom.' + name, 'overload': 'custom.' + name, 'module': self._stack.current()}
            rec.update(rule(args, out))
            self._records.append(rec)
            return out
        return wrapped


def fused_bias_act_rule(args, out):
    """fused_bias_act(input, bias, refer, act, grad, alpha, scale): forward (grad=0, act=3 leaky ReLU) computes
    (input + bias) -> leaky ReLU -> * scale: 1 FLOP per element per stage (bias addition only if bias is non-empty)."""
    inp, bias, act, grad = args[0], args[1], int(args[3]), int(args[4])
    if grad != 0 or act != 3:
        return {'category': 'UNSUPPORTED', 'macs': 0, 'flops': 0, 'note': 'act=%d grad=%d' % (act, grad)}
    n = out.numel()
    return {'category': 'activation', 'macs': 0, 'flops': n * (3 if bias.numel() else 2),
            'shape': {'input': list(inp.shape), 'bias_numel': int(bias.numel())}}


def upfirdn2d_rule(args, out):
    """upfirdn2d(input [N*C,H,W,1], kernel [kh,kw], up_x, up_y, down_x, down_y, pad...): FIR correlation of the
    zero-inserted, padded input with a fixed kernel, evaluated at the retained (down-sampled) outputs. MACs per
    output = taps that meet non-inserted samples = kh*kw/(up_x*up_y) (exact when kh % up_y == kw % up_x == 0:
    any window of k consecutive positions holds exactly k/up non-inserted positions); padded taps count as in a
    zero-padded convolution."""
    inp, kernel = args[0], args[1]
    up_x, up_y, down_x, down_y = int(args[2]), int(args[3]), int(args[4]), int(args[5])
    kh, kw = int(kernel.shape[0]), int(kernel.shape[1])
    if kh % up_y or kw % up_x:
        return {'category': 'UNSUPPORTED', 'macs': 0, 'flops': 0, 'note': 'kernel not divisible by up factor'}
    macs = out.numel() * (kh // up_y) * (kw // up_x)
    return {'category': 'fir_filter', 'macs': macs, 'flops': 2 * macs,
            'shape': {'input': list(inp.shape), 'kernel': [kh, kw], 'up': [up_x, up_y], 'down': [down_x, down_y],
                      'output': list(out.shape), 'dense_taps_per_output': kh * kw}}


def summarize(records):
    by_cat = defaultdict(lambda: {'invocations': 0, 'macs': 0, 'flops': 0})
    by_op = defaultdict(lambda: {'invocations': 0, 'macs': 0, 'flops': 0, 'category': None, 'modules': set()})
    unsupported = defaultdict(lambda: {'invocations': 0, 'modules': set(), 'example_out_shape': None})
    rng = 0
    for r in records:
        c = by_cat[r['category']]
        c['invocations'] += 1
        c['macs'] += r['macs']
        c['flops'] += r['flops']
        o = by_op[r['op']]
        o['invocations'] += 1
        o['macs'] += r['macs']
        o['flops'] += r['flops']
        o['category'] = r['category']
        if len(o['modules']) < 6:
            o['modules'].add(r['module'])
        rng += r.get('rng_elements', 0)
        if r['category'] == 'UNSUPPORTED':
            u = unsupported[r['op']]
            u['invocations'] += 1
            u['modules'].add(r['module'])
            u['example_out_shape'] = r.get('out_shape')
    macs = sum(r['macs'] for r in records)
    flops = sum(r['flops'] for r in records)
    contraction = sum(r['macs'] for r in records if r['category'] in ('convolution', 'conv_transpose', 'matmul',
                                                                       'fir_filter'))
    assert contraction == macs
    bias = 0
    for r in records:
        if r['category'] in ('convolution', 'conv_transpose', 'matmul', 'fir_filter'):
            bias += r['flops'] - 2 * r['macs']
    return {
        'macs': macs, 'flops': flops, 'flops_contraction_2xmacs': 2 * macs, 'flops_bias_and_fused_epilogue': bias,
        'flops_non_contraction': flops - 2 * macs - bias, 'rng_elements': rng, 'executed_operator_invocations':
        len(records), 'by_category': OrderedDict(sorted((k, dict(v)) for k, v in by_cat.items())),
        'by_operator': OrderedDict(sorted((k, dict(v, modules=sorted(v['modules']))) for k, v in by_op.items())),
        'unsupported': OrderedDict(sorted((k, dict(v, modules=sorted(v['modules']))) for k, v in
                                          unsupported.items())),
        'coverage_status': 'FULL_FORWARD' if not unsupported else 'PARTIAL_SUPPORTED_OPS',
    }


def contraction_log(records):
    keep = []
    for r in records:
        if r['category'] in ('convolution', 'conv_transpose', 'matmul', 'fir_filter'):
            keep.append({'op': r['op'], 'module': r['module'], 'macs': r['macs'], 'flops': r['flops'],
                         'shape': r.get('shape')})
    return keep


# ------------------------------------------------------------------------------------------------ PyTorch helpers
def torch_params(torch, module, checkpoint_state=None):
    """Two independent parameter accounts: (1) named_parameters() with storage de-duplication; (2) state_dict()
    entries classified against named_buffers(). Optional (3): element count of a checkpoint state."""
    seen_obj, seen_storage = set(), set()
    total = trainable = 0
    unique_storage_elems = 0
    dtypes = defaultdict(int)
    actual_bytes = 0
    for name, p in module.named_parameters():
        if id(p) in seen_obj:
            continue
        seen_obj.add(id(p))
        total += p.numel()
        trainable += p.numel() if p.requires_grad else 0
        dtypes[str(p.dtype)] += p.numel()
        actual_bytes += p.numel() * p.element_size()
        key = (p.device.type, p.untyped_storage().data_ptr(), p.storage_offset(), tuple(p.shape))
        if key not in seen_storage:
            seen_storage.add(key)
            unique_storage_elems += p.numel()
    all_names = [n for n, _ in module.named_parameters(remove_duplicate=False)]
    buffers = OrderedDict()
    persistent = set(module.state_dict().keys())
    for name, b in module.named_buffers():
        buffers[name] = {'numel': b.numel(), 'dtype': str(b.dtype), 'bytes': b.numel() * b.element_size(),
                         'persistent': name in persistent}
    sd = module.state_dict(keep_vars=True)
    param_names = {n for n, _ in module.named_parameters(remove_duplicate=False)}
    sd_param, sd_buf, sd_ptrs = 0, 0, set()
    for k, v in sd.items():
        ptr = (v.device.type, v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape))
        if ptr in sd_ptrs:
            continue
        sd_ptrs.add(ptr)
        if k in param_names:
            sd_param += v.numel()
        else:
            sd_buf += v.numel()
    out = OrderedDict([
        ('total', total), ('trainable', trainable), ('non_trainable', total - trainable),
        ('unique_storage', unique_storage_elems), ('parameter_tensors', len(seen_obj)),
        ('parameter_names_including_aliases', len(all_names)), ('shared_aliases', len(all_names) - len(seen_obj)),
        ('dtypes', dict(dtypes)), ('actual_parameter_bytes', actual_bytes),
        ('buffers_numel', sum(b['numel'] for b in buffers.values())),
        ('buffers_bytes', sum(b['bytes'] for b in buffers.values())),
        ('persistent_buffers_numel', sum(b['numel'] for b in buffers.values() if b['persistent'])),
        ('buffers', buffers),
        ('path2_state_dict_parameter_elements', sd_param), ('path2_state_dict_buffer_elements', sd_buf),
        ('path1_equals_path2', sd_param == total),
    ])
    if checkpoint_state is not None:
        n = sum(int(v.numel()) for v in checkpoint_state.values() if hasattr(v, 'numel'))
        out['path3_checkpoint_state_elements'] = n
        out['path3_equals_params_plus_persistent_buffers'] = (n == total + out['persistent_buffers_numel'])
    return out


def module_hook_macs(torch, roots, call):
    """Independent path C: MACs from module hyper-parameters and observed output shapes, for nn.Conv*/nn.Linear and
    the StyleGAN2 layer classes (EqualConv2d, EqualLinear, ModulatedConv2d, Blur, Upsample, Downsample)."""
    nn = torch.nn
    totals = defaultdict(int)
    handles = []

    def first_t(x):
        if isinstance(x, torch.Tensor):
            return x
        if isinstance(x, (list, tuple)):
            for y in x:
                t = first_t(y)
                if t is not None:
                    return t
        return None

    def hook(mod, inp, out):
        x, o = first_t(inp), first_t(out)
        cls = type(mod).__name__
        if isinstance(mod, nn.ConvTranspose2d):
            totals['nn.ConvTranspose2d'] += x.numel() * (mod.out_channels // mod.groups) * prod(mod.kernel_size)
        elif isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            totals['nn.Conv'] += o.numel() * (mod.in_channels // mod.groups) * prod(mod.kernel_size)
        elif isinstance(mod, nn.Linear):
            totals['nn.Linear'] += o.numel() * mod.in_features
        elif cls == 'EqualConv2d':
            w = mod.weight
            totals['EqualConv2d'] += o.numel() * int(w.shape[1]) * int(w.shape[2]) * int(w.shape[3])
        elif cls == 'EqualLinear':
            totals['EqualLinear'] += o.numel() * int(mod.weight.shape[1])
        elif cls == 'ModulatedConv2d':
            k = mod.kernel_size * mod.kernel_size
            if mod.upsample:     # transposed convolution before the blur: every input element meets out_channel*k
                totals['ModulatedConv2d'] += x.numel() * mod.out_channel * k
            else:
                totals['ModulatedConv2d'] += o.numel() * mod.in_channel * k
        elif cls in ('Blur', 'Upsample', 'Downsample') and hasattr(mod, 'kernel'):
            kh, kw = (int(s) for s in mod.kernel.shape)
            up = getattr(mod, 'factor', 1) if cls == 'Upsample' else 1
            totals['FIR.' + cls] += o.numel() * kh * kw // (up * up)
    for root in roots:
        for m in root.modules():
            handles.append(m.register_forward_hook(hook))
    try:
        with torch.no_grad():
            call()
    finally:
        for h in handles:
            h.remove()
    return dict(totals)


def flop_counter_total(torch, call):
    """Independent path B: torch.utils.flop_counter.FlopCounterMode (PyTorch's built-in counter; contraction
    operators only, 2 FLOPs per MAC, bias excluded)."""
    from torch.utils.flop_counter import FlopCounterMode
    mode = FlopCounterMode(display=False)
    with torch.no_grad(), mode:
        call()
    per_op = {str(k): int(v) for k, v in mode.get_flop_counts().get('Global', {}).items()}
    return {'total': int(mode.get_total_flops()), 'per_operator': per_op}


def torch_profile(eng, roots, call, extra_wrap=None):
    torch = eng['torch']
    stack = eng['ModuleStack']()
    stack.name_modules(roots)
    rec = eng['Recorder'](stack)
    restore = extra_wrap(rec.records, stack) if extra_wrap else None
    try:
        with torch.no_grad(), stack, rec:
            out = call()
    finally:
        if restore:
            restore()
    s = summarize(rec.records)
    s['contraction_log'] = contraction_log(rec.records)
    outs = out if isinstance(out, (list, tuple)) else [out]
    s['outputs'] = [{'shape': list(o.shape), 'dtype': str(o.dtype)} for o in outs if isinstance(o, torch.Tensor)]
    return s


def env_record():
    rec = OrderedDict([('python', sys.version.split()[0]), ('executable', sys.executable),
                       ('platform', platform.platform()), ('machine', platform.machine()),
                       ('processor_count', os.cpu_count()),
                       ('CUDA_VISIBLE_DEVICES', os.environ.get('CUDA_VISIBLE_DEVICES'))])
    for mod in ('torch', 'torchvision', 'tensorflow', 'numpy'):
        if mod in sys.modules:
            rec[mod] = getattr(sys.modules[mod], '__version__', None)
    return rec


def component(method_id, component_id, role, description, **kw):
    d = OrderedDict([('method_id', method_id), ('component_id', component_id), ('role', role),
                     ('description', description)])
    d.update(kw)
    return d


def scaling_check(eng, roots, make_call, ns=(1, 2), wrap=None):
    """Batch scaling: MACs must be exactly linear in N. FLOPs must be affine, f(N) = a N + b, where b collects
    per-call work that does not depend on the batch (per-channel normalisation constants, weight scaling and
    weight modulation in StyleGAN2 layers)."""
    res = OrderedDict()
    for n in ns:
        s = torch_profile(eng, roots, make_call(n), wrap)
        res[str(n)] = {'macs': s['macs'], 'flops': s['flops']}
    m1, f1 = res[str(ns[0])]['macs'], res[str(ns[0])]['flops']
    res['macs_linear_in_batch'] = all(res[str(n)]['macs'] == n * m1 for n in ns)
    a = res[str(ns[1])]['flops'] - f1
    b = f1 - a
    res['flops_per_additional_sample'] = a
    res['flops_batch_independent_term'] = b
    res['flops_affine_in_batch'] = all(res[str(n)]['flops'] == a * n + b for n in ns)
    return res


# =============================================================================================== targets: PyTorch
def target_detector(args):
    """Downstream ResNet-18 through the frozen entry point gpatbench.downstream.resnet_runner.build_model, plus
    read-only identity verification of the 24 selected M10 checkpoints."""
    sys.path.insert(0, args.repo)
    eng = torch_engine()
    torch = eng['torch']
    torch.set_grad_enabled(False)
    from gpatbench.downstream import resnet_runner as R
    weights = os.path.expanduser('~/.cache/torch/hub/checkpoints/' + R.WEIGHTS_FILE)
    model = R.build_model(weights, 0).eval()
    params = torch_params(torch, model)
    torch.manual_seed(20261204)
    x1 = torch.randn(1, 3, 224, 224)
    prof = torch_profile(eng, {'detector': model}, lambda: model(x1))
    flc = flop_counter_total(torch, lambda: model(x1))
    hook = module_hook_macs(torch, [model], lambda: model(x1))
    xs = {n: torch.randn(n, 3, 224, 224) for n in (1, 2, 4)}
    scaling = scaling_check(eng, {'detector': model}, lambda n: (lambda: model(xs[n])), (1, 2, 4))
    # architecture identity of the 24 frozen checkpoints (no forward, no data)
    closure = json.load(open(args.closure))
    fresh = model.state_dict()
    rows = []
    for r in sorted(closure['runs'], key=lambda r: (r['group'], r['seed'])):
        path = r['checkpoint_path']
        file_sha = sha256_file(path)
        state = torch.load(path, map_location='cpu', weights_only=True)
        state_sha = R.state_sha256(state)
        keys_equal = list(state.keys()) == list(fresh.keys())
        shapes_equal = keys_equal and all(tuple(state[k].shape) == tuple(fresh[k].shape) and
                                          state[k].dtype == fresh[k].dtype for k in fresh)
        probe = R.build_model(weights, 0)
        missing, unexpected = probe.load_state_dict(state, strict=True)
        rows.append(OrderedDict([
            ('method_id', r['group']), ('seed', r['seed']), ('run_id', r['run_id']), ('checkpoint_path', path),
            ('file_sha256', file_sha), ('file_sha256_matches_m10', file_sha == r['checkpoint_file_sha256']),
            ('state_sha256', state_sha), ('state_sha256_matches_m10', state_sha == r['checkpoint_state_sha256']),
            ('file_size_bytes', os.path.getsize(path)), ('state_keys', len(state)),
            ('keys_equal_fresh_architecture', keys_equal), ('shapes_and_dtypes_equal', shapes_equal),
            ('strict_load_ok', not missing and not unexpected),
            ('fc_weight_shape', list(state['fc.weight'].shape)), ('fc_bias_shape', list(state['fc.bias'].shape)),
            ('state_elements', int(sum(v.numel() for v in state.values()))),
            ('parameter_elements', int(sum(state[k].numel() for k, _ in probe.named_parameters()))),
        ]))
        del state, probe
    comp = component('SHARED', 'resnet18_detector', 'downstream_detector',
                     'torchvision ResNet-18 (IMAGENET1K_V1 initialisation) with fc -> Linear(512, 1), eval mode',
                     framework='torch', entry_point='gpatbench.downstream.resnet_runner.build_model',
                     inputs=[{'name': 'image', 'shape': [1, 3, 224, 224], 'dtype': 'float32', 'layout': 'NCHW'}],
                     batch_size=1, mode='eval (inference), torch.no_grad', boundary_included=[
                         'stem conv/BN/ReLU/max-pool', 'four residual stages (8 BasicBlocks)', 'global average pool',
                         'fc 512 -> 1 logit'],
                     boundary_excluded=['image decoding and bicubic resize', 'ImageNet normalisation',
                                        'sigmoid on the logit (applied by the evaluator)', 'video-level averaging'],
                     params=params, profile=prof, crosscheck={'flop_counter_mode': flc, 'module_hooks': hook},
                     batch_scaling=scaling)
    return {'components': [comp], 'detector_checkpoints': rows,
            'source_files': file_identity(args.repo, ['gpatbench/downstream/resnet_runner.py',
                                                      'gpatbench/downstream/science_runner.py',
                                                      'configs/frozen/downstream_resnet18.yaml']),
            'imagenet_weights_sha256': sha256_file(weights)}


def pcgan_wrap(act_module, up_module):
    def wrap(records, stack):
        real_act, real_up = act_module.fused, up_module.upfirdn2d_op
        act_module.fused = CustomOpRecorder(real_act, records, stack, {'fused_bias_act': fused_bias_act_rule})
        up_module.upfirdn2d_op = CustomOpRecorder(real_up, records, stack, {'upfirdn2d': upfirdn2d_rule})

        def restore():
            act_module.fused, up_module.upfirdn2d_op = real_act, real_up
        return restore
    return wrap


def target_e05(args):
    """E05 PCGAN: the qualified CUDA runtime (custom fused_bias_act / upfirdn2d kernels cannot run on CPU),
    the unchanged bank adapter mix() path, synthetic tensors. The GPU executes kernels; no timing is measured."""
    os.chdir(args.repo)
    sys.path.insert(0, args.repo)
    eng = torch_engine()
    torch = eng['torch']
    from methods.common import learned_bank as lb
    from methods.pcgan import bank_adapter as BA
    from methods.pcgan import production_io as pio
    from methods.pcgan.production_runner import build_models
    import importlib
    precision = BA.configure_precision(torch)
    models, _crop, runtime = build_models(pio.build_root(args.runtime_root))
    act = importlib.import_module('models.networks.stylegan2_op.fused_act')
    up = importlib.import_module('models.networks.stylegan2_op.upfirdn2d')
    dev = torch.device('cuda')
    E, G, D, PD = (models[k].to(dev).eval() for k in ('Encoder', 'Generator', 'ImageD', 'PatchD'))
    counts = {k: torch_params(torch, m) for k, m in [('Encoder', E), ('Generator', G), ('ImageD', D),
                                                      ('PatchD', PD)]}
    # checkpoint identity (3 seeds): hash, weights_only load, strict load into the freshly built modules
    ident = []
    for seed in (42, 1337, 2026):
        run_root = os.path.join(args.runtime_root, 'runs/m6/E05/seed_%d' % seed)
        ck = lb.verify_checkpoint('E05', seed, run_root)
        state = BA.load_checkpoint_state(torch, ck['files']['pth']['path'], 'cpu')
        row = OrderedDict([('method_id', 'E05'), ('seed', seed), ('run_id', ck['run_id']),
                           ('checkpoint_sha256', ck['files']['pth']['sha256']),
                           ('checkpoint_size_bytes', ck['files']['pth']['size']),
                           ('format', state['format']), ('iteration', state['benchmark_iteration'])])
        for name, m in [('Encoder', E), ('Generator', G), ('ImageD', D), ('PatchD', PD)]:
            sd = state['models'][name]
            fresh = m.state_dict()
            row[name + '_keys_shapes_equal'] = (list(sd) == list(fresh) and
                                               all(tuple(sd[k].shape) == tuple(fresh[k].shape) for k in fresh))
            row[name + '_state_elements'] = int(sum(v.numel() for v in sd.values()))
            row[name + '_all_finite'] = bool(all(torch.isfinite(v).all().item() for v in sd.values()
                                                 if v.is_floating_point()))
        ident.append(row)
        del state
    # identity probe: strict load of seed-42 states into separate copies (the profiled modules keep fresh weights)
    import copy
    state = BA.load_checkpoint_state(torch, os.path.join(args.runtime_root,
                                                         'runs/m6/E05/seed_42/checkpoints/iteration_4000.pth'), 'cpu')
    strict = {}
    for name, m in [('Encoder', E), ('Generator', G), ('ImageD', D), ('PatchD', PD)]:
        probe = copy.deepcopy(m)
        res = probe.load_state_dict(state['models'][name], strict=True)
        strict[name] = not res.missing_keys and not res.unexpected_keys
        del probe
    del state
    adapter = BA.PCGANBankAdapter(torch, 0, E, G, None, dev, is_fixture=True, checkpoint_identity_sha256='n/a',
                                  contract_sha256='n/a', config_sha256='n/a', identity_extra={})
    torch.manual_seed(20261204)
    x_src = torch.rand(1, 3, 256, 256, device=dev) * 2 - 1      # canonical_input range [-1, 1]
    x_tgt = torch.rand(1, 3, 256, 256, device=dev) * 2 - 1
    wrap = pcgan_wrap(act, up)
    roots = {'Encoder': E, 'Generator': G}
    with torch.no_grad():
        sp, gl = E(x_src)
    p_enc = torch_profile(eng, roots, lambda: E(x_src), wrap)
    p_gen = torch_profile(eng, roots, lambda: G(sp, gl), wrap)
    p_mix = torch_profile(eng, roots, lambda: adapter.mix(x_src, x_tgt, 12345), wrap)
    p_d = torch_profile(eng, {'ImageD': D}, lambda: D(x_src), wrap)
    cc = {}
    for name, call, rts in [('encoder', lambda: E(x_src), [E]), ('generator', lambda: G(sp, gl), [G]),
                            ('generation_forward', lambda: adapter.mix(x_src, x_tgt, 12345), [E, G]),
                            ('image_discriminator', lambda: D(x_src), [D])]:
        cc[name] = {'flop_counter_mode': flop_counter_total(torch, call), 'module_hooks': module_hook_macs(torch, rts,
                                                                                                          call)}
    xs = {n: torch.rand(n, 3, 256, 256, device=dev) * 2 - 1 for n in (1, 2, 4)}
    scal_e = scaling_check(eng, roots, lambda n: (lambda: E(xs[n])), (1, 2, 4), wrap)
    # FIR rule validation: custom CUDA upfirdn2d vs the native reference (aten conv2d on the zero-inserted input)
    fir = []
    for (c, h, kern, upf, down, pad) in [(4, 16, [1, 3, 3, 1], 2, 1, (2, 1)), (4, 16, [1, 3, 3, 1], 1, 1, (2, 1)),
                                        (4, 16, [1, 3, 3, 1], 1, 2, (1, 1)), (4, 16, [1, 3, 3, 1], 1, 2, (2, 1)),
                                        (3, 8, [1, 2, 1], 1, 1, (1, 1))]:
        k1 = torch.tensor(kern, dtype=torch.float32)
        k2 = (k1[None, :] * k1[:, None])
        k2 = (k2 / k2.sum()).to(dev)
        x = torch.randn(1, c, h, h, device=dev)
        recs = []
        stack = eng['ModuleStack']()
        real_op = up.upfirdn2d_op
        up.upfirdn2d_op = CustomOpRecorder(real_op, recs, stack, {'upfirdn2d': upfirdn2d_rule})
        try:
            with torch.no_grad():
                y_custom = up.upfirdn2d(x, k2, up=upf, down=down, pad=pad)
        finally:
            up.upfirdn2d_op = real_op
        call = lambda: up.upfirdn2d_native(x, k2, upf, upf, down, down, pad[0], pad[1], pad[0], pad[1])
        native = torch_profile(eng, {}, call)
        with torch.no_grad():
            y_native = call()
        conv_native = sum(r['macs'] for r in native['contraction_log'] if r['op'].startswith('aten.conv'))
        kt = len(kern)
        h_full = h * upf + pad[0] + pad[1] - kt + 1           # native: dense correlation before ::down slicing
        fir.append(OrderedDict([
            ('channels', c), ('size', h), ('kernel_taps', kt), ('up', upf), ('down', down), ('pad', list(pad)),
            ('custom_rule_macs', recs[0]['macs']), ('native_conv2d_macs', conv_native),
            ('output_shape', list(y_custom.shape)),
            ('max_abs_difference_custom_vs_native', float((y_custom - y_native).abs().max().item())),
            ('rule_equals_output_x_taps_over_up2', recs[0]['macs'] == y_custom.numel() * kt * kt // (upf * upf)),
            ('native_equals_dense_full_resolution', conv_native == c * h_full * h_full * kt * kt),
            ('output_size_equals_ceil_full_over_down', y_custom.shape[-1] == -(-h_full // down)),
            ('rule_over_native', recs[0]['macs'] / conv_native),
        ]))
    # fused_bias_act rule validation: custom kernel vs the native formula leaky_relu(x + b) * scale
    x = torch.randn(1, 8, 16, 16, device=dev)
    b = torch.randn(8, device=dev)
    recs = []
    stack = eng['ModuleStack']()
    real_fused = act.fused
    act.fused = CustomOpRecorder(real_fused, recs, stack, {'fused_bias_act': fused_bias_act_rule})
    try:
        with torch.no_grad():
            y_custom = act.fused_leaky_relu(x, b)
    finally:
        act.fused = real_fused
    native = torch_profile(eng, {}, lambda: torch.nn.functional.leaky_relu(x + b.view(1, -1, 1, 1), 0.2) * 2 ** 0.5)
    fba = {'custom_rule_flops': recs[0]['flops'], 'native_formula_flops': native['flops'],
           'equal': recs[0]['flops'] == native['flops'],
           'max_abs_difference': float((y_custom - torch.nn.functional.leaky_relu(
               x + b.view(1, -1, 1, 1), 0.2) * 2 ** 0.5).abs().max().item())}
    inputs = [{'name': 'x_src (source spoof, canonical_input)', 'shape': [1, 3, 256, 256], 'dtype': 'float32',
               'layout': 'NCHW', 'range': '[-1, 1]'},
              {'name': 'x_tgt (target live, canonical_input)', 'shape': [1, 3, 256, 256], 'dtype': 'float32',
               'layout': 'NCHW', 'range': '[-1, 1]'}]
    common = dict(framework='torch', device='cuda (custom kernels required; no timing)', batch_size=1,
                  mode='eval (inference), torch.no_grad, FP32, TF32 off')
    comps = [
        component('E05', 'pcgan_encoder', 'generation_network',
                  'StyleGAN2ResnetEncoder: one forward E(x) -> (spatial code, global code)',
                  entry_point='methods.pcgan.production_runner.build_models -> Encoder', inputs=inputs[:1],
                  params=counts['Encoder'], profile=p_enc, crosscheck=cc['encoder'], batch_scaling=scal_e, **common),
        component('E05', 'pcgan_generator', 'generation_network',
                  'StyleGAN2ResnetGenerator: one forward G(spatial code, global code) with NoiseInjection',
                  entry_point='methods.pcgan.production_runner.build_models -> Generator',
                  inputs=[{'name': 'spatial_code', 'shape': list(sp.shape), 'dtype': 'float32', 'layout': 'NCHW'},
                          {'name': 'global_code', 'shape': list(gl.shape), 'dtype': 'float32', 'layout': 'NC'}],
                  params=counts['Generator'], profile=p_gen, crosscheck=cc['generator'], **common),
        component('E05', 'pcgan_generation_forward', 'generation_forward',
                  'One synthetic image: E(x_src), E(x_tgt), torch.manual_seed(pair_seed), G(sp_src, gl_tgt) '
                  '(PCGANBankAdapter.mix, unchanged)', entry_point='methods.pcgan.bank_adapter.PCGANBankAdapter.mix',
                  inputs=inputs, params=OrderedDict([
                      ('total', counts['Encoder']['total'] + counts['Generator']['total']),
                      ('trainable', counts['Encoder']['trainable'] + counts['Generator']['trainable']),
                      ('note', 'Encoder + Generator (the encoder runs twice per image with shared weights)')]),
                  profile=p_mix, crosscheck=cc['generation_forward'],
                  boundary_included=['Encoder forward on the source spoof', 'Encoder forward on the target live',
                                     'per-pair seeding (RNG)', 'Generator forward incl. NoiseInjection'],
                  boundary_excluded=['PNG decode and canonical_input normalisation',
                                     'util.tensor2im uint8 conversion and PNG encoding'], **common),
        component('E05', 'pcgan_image_discriminator', 'training_only_discriminator',
                  'StyleGAN2Discriminator (ImageD), one forward on one 256x256 image',
                  entry_point='methods.pcgan.production_runner.build_models -> ImageD', inputs=inputs[:1],
                  params=counts['ImageD'], profile=p_d, crosscheck=cc['image_discriminator'], **common),
        component('E05', 'pcgan_patch_discriminator', 'training_only_discriminator',
                  'StyleGAN2PatchDiscriminator (PatchD); parameters only',
                  entry_point='methods.pcgan.production_runner.build_models -> PatchD', params=counts['PatchD'],
                  profile=None, not_profiled_reason='Training-only co-occurrence discriminator. Its input is a set of '
                  'randomly scaled crops drawn per step, so no single canonical forward shape exists.', **common),
    ]
    return {'components': comps, 'checkpoint_identity': ident, 'strict_load_seed42': strict,
            'fir_rule_validation': fir, 'fused_bias_act_rule_validation': fba, 'precision': precision,
            'runtime_build_closure_files': len(runtime.get('build_closure', {}).get('generated_files_sha256', {})),
            'source_files': file_identity(args.repo, ['methods/pcgan/bank_adapter.py',
                                                      'methods/pcgan/production_runner.py',
                                                      'methods/pcgan/training_qualification.py',
                                                      'methods/common/learned_bank.py',
                                                      'methods/common/learned_bank_sources.json',
                                                      'environments/e05.compatibility_patch_manifest.json']),
            'pinned_source': lb.verify_pinned_sources('PCGAN')}


def target_dsdg(args):
    """E06b / E06c DSDG: the official Decoder_s generation network through the pinned FaceX-Zoo source, CPU."""
    os.chdir(args.repo)
    sys.path.insert(0, args.repo)
    eng = torch_engine()
    torch = eng['torch']
    from methods.common import learned_bank as lb
    from methods.common.upstream import upstream_modules
    from methods.dsdg import bank_adapter as BA
    det = BA.configure_determinism(torch, gpu=False)
    method = args.method
    src = BA.verify_source_files()
    out = {'components': [], 'pinned_source': src, 'determinism': det}
    with upstream_modules(BA.source_root(), BA.UPSTREAM_MODULES + ('networks.light_cnn',), BA.UPSTREAM_ROOTS) as mods:
        networks = mods['networks']
        netG = torch.nn.DataParallel(networks.Decoder_s(hdim=BA.HDIM)).eval()
        enc_s = networks.Encoder_s(hdim=BA.HDIM).eval()
        enc = networks.Encoder(hdim=BA.HDIM).eval()
        cls = networks.Cls(hdim=BA.HDIM, attack_type=BA.ATTACK_TYPE[method]).eval()
        ip = networks.network_29layers_v2(networks.resblock, [1, 2, 3, 4], False).eval()
        p_g = torch_params(torch, netG)
        assert (p_g['total'], p_g['parameter_tensors']) == BA.NETG_PARAMETERS, p_g['total']
        adapter = BA.DSDGBankAdapter(torch, method, 0, netG, torch.device('cpu'), is_fixture=True,
                                     checkpoint_identity_sha256='n/a', contract_sha256='n/a', config_sha256='n/a',
                                     identity_extra={})
        z = adapter.latent_batch(torch.Generator().manual_seed(20261204))      # [100, 384], official order
        prof = torch_profile(eng, {'netG': netG}, lambda: netG(z[:1]))
        p100 = torch_profile(eng, {'netG': netG}, lambda: netG(z))
        scal = scaling_check(eng, {'netG': netG}, lambda n: (lambda: netG(z[:n])), (1, 2, 4))
        flc = flop_counter_total(torch, lambda: netG(z[:1]))
        hook = module_hook_macs(torch, [netG], lambda: netG(z[:1]))
        torch.manual_seed(20261204)
        img = torch.rand(1, 3, 256, 256)
        gray = torch.rand(1, 1, 128, 128)
        aux = []
        for cid, mod, desc, call, shape in [
                ('dsdg_encoder_spoof', enc_s, 'Encoder_s (netE_nir): spoof image -> identity and attack latents',
                 lambda: enc_s(img), [1, 3, 256, 256]),
                ('dsdg_encoder_live', enc, 'Encoder (netE_vis): live image -> identity latent',
                 lambda: enc(img), [1, 3, 256, 256]),
                ('dsdg_attack_classifier', cls, 'Cls (netCls): attack latent -> %d attack logits'
                 % BA.ATTACK_TYPE[method], lambda: cls(torch.rand(1, BA.HDIM)), [1, BA.HDIM]),
                ('dsdg_identity_network', ip, 'LightCNN-29v2 (netIP): frozen pretrained identity features on '
                 '128x128 grayscale', lambda: ip(gray), [1, 1, 128, 128])]:
            p = torch_profile(eng, {cid: mod}, call)
            aux.append(component(method, cid, 'training_only_auxiliary', desc, framework='torch', device='cpu',
                                 entry_point='networks.define_G / define_IP (pinned FaceX-Zoo DSDG source)',
                                 inputs=[{'name': 'x', 'shape': shape, 'dtype': 'float32',
                                          'layout': 'NCHW' if len(shape) == 4 else 'NC'}],
                                 batch_size=1, mode='eval (inference), torch.no_grad',
                                 params=torch_params(torch, mod), profile=p,
                                 crosscheck={'flop_counter_mode': flop_counter_total(torch, call),
                                             'module_hooks': module_hook_macs(torch, [mod], call)},
                                 trained_in_generator_training=cid != 'dsdg_identity_network'))
        # checkpoint identity (3 seeds): hash first, then a CPU unpickle of the official payload
        ident = []
        for seed in (42, 1337, 2026):
            run_root = os.path.join(args.runtime_root, 'runs/m6/%s/seed_%d' % (method, seed))
            ck = lb.verify_checkpoint(method, seed, run_root)
            obj = torch.load(ck['files']['pth']['path'], map_location='cpu', weights_only=False)
            sd = obj['model'].state_dict()
            fresh = netG.state_dict()
            probe = torch.nn.DataParallel(networks.Decoder_s(hdim=BA.HDIM))
            res = probe.load_state_dict(sd, strict=True)
            ident.append(OrderedDict([
                ('method_id', method), ('seed', seed), ('run_id', ck['run_id']),
                ('checkpoint_sha256', ck['files']['pth']['sha256']),
                ('checkpoint_size_bytes', ck['files']['pth']['size']), ('epoch', obj.get('epoch')),
                ('pickled_class', type(obj['model'].module).__name__),
                ('keys_shapes_equal', list(sd) == list(fresh) and all(tuple(sd[k].shape) == tuple(fresh[k].shape)
                                                                      for k in fresh)),
                ('strict_load_ok', not res.missing_keys and not res.unexpected_keys),
                ('state_elements', int(sum(v.numel() for v in sd.values()))),
                ('all_finite', bool(all(torch.isfinite(v).all().item() for v in sd.values()
                                        if v.is_floating_point())))]))
            del obj, probe
    gen = component(method, 'dsdg_decoder_generation_forward', 'generation_forward',
                    'Decoder_s(hdim=128) under DataParallel: z = cat(noise_s, noise, noise) -> 6-channel '
                    '256x256 sigmoid output (spoof channels 0:3 retained, live channels 3:6 computed and discarded)',
                    framework='torch', device='cpu', entry_point='networks.define_G -> netG (generated.py:40-54)',
                    inputs=[{'name': 'z', 'shape': [1, 3 * BA.HDIM], 'dtype': 'float32', 'layout': 'NC',
                             'composition': 'cat(noise_s [128], noise [128], noise [128]) from torch.randn'}],
                    batch_size=1, production_batch_size=100, mode='eval (inference), torch.no_grad, FP32',
                    params=p_g, profile=prof, crosscheck={'flop_counter_mode': flc, 'module_hooks': hook},
                    batch_scaling=scal, production_batch_profile={'macs': p100['macs'], 'flops': p100['flops'],
                                                                  'per_sample_macs': p100['macs'] / 100.0,
                                                                  'per_sample_flops': p100['flops'] / 100.0},
                    boundary_included=['fc 384 -> 8192 + ReLU', 'seven residual blocks with InstanceNorm',
                                       'six nearest up-samplings', 'output conv 64 -> 6', 'sigmoid'],
                    boundary_excluded=['latent sampling (2 x 128 normal draws per image; RNG)',
                                       'uint8 conversion and PNG encoding'],
                    generation_network_is_whole_forward=True)
    out['components'] = [gen] + aux
    out['checkpoint_identity'] = ident
    out['source_files'] = file_identity(args.repo, ['methods/dsdg/bank_adapter.py', 'methods/common/learned_bank.py',
                                                    'methods/common/learned_bank_sources.json',
                                                    'methods/dsdg/training_graph.py'])
    return out


# =============================================================================================== TensorFlow engine
ZERO_TF = {'Const', 'Identity', 'IdentityN', 'Placeholder', 'PlaceholderWithDefault', 'VariableV2', 'Variable',
           'VarHandleOp', 'ReadVariableOp', 'Reshape', 'ConcatV2', 'Concat', 'Pack', 'Unpack', 'StridedSlice',
           'Slice', 'GatherNd', 'GatherV2', 'Gather', 'Tile', 'ExpandDims', 'Squeeze', 'Transpose', 'Shape', 'ShapeN',
           'Size', 'Rank', 'Range', 'Fill', 'ZerosLike', 'OnesLike', 'Cast', 'Pad', 'PadV2', 'MirrorPad', 'Split',
           'SplitV', 'BroadcastTo', 'BroadcastArgs', 'NoOp', 'StopGradient', 'Snapshot', 'ResizeNearestNeighbor',
           'Select', 'SelectV2'}
ELEMENTWISE_TF = {'Add': 1, 'AddV2': 1, 'Sub': 1, 'Mul': 1, 'RealDiv': 1, 'Div': 1, 'DivNoNan': 1, 'Maximum': 1,
                  'Minimum': 1, 'Neg': 1, 'Square': 1, 'Sqrt': 1, 'Rsqrt': 1, 'Exp': 1, 'Log': 1, 'Sigmoid': 1,
                  'Tanh': 1, 'Relu': 1, 'Relu6': 1, 'LeakyRelu': 1, 'Elu': 1, 'Floor': 1, 'Ceil': 1, 'Round': 1,
                  'Abs': 1, 'Pow': 1, 'Reciprocal': 1, 'Sign': 1, 'Greater': 1, 'Less': 1, 'GreaterEqual': 1,
                  'LessEqual': 1, 'Equal': 1, 'NotEqual': 1, 'FloorDiv': 1, 'FloorMod': 1, 'SquaredDifference': 2,
                  'ClipByValue': 2}
ACT_TF = {'Sigmoid', 'Tanh', 'Relu', 'Relu6', 'LeakyRelu', 'Elu'}


def tf_shape(t):
    s = t.shape
    if s.dims is None:
        return None
    l = s.as_list()
    return None if any(d is None for d in l) else l


def tf_rule(op):
    t = op.type
    outs = [tf_shape(o) for o in op.outputs]
    o = outs[0] if outs else None
    floating = any(x.dtype.is_floating for x in list(op.outputs) + list(op.inputs))
    if t in ZERO_TF:
        return zero()
    if o is None:
        return None
    n = prod(o)
    if t == 'Conv2D':
        if op.get_attr('data_format') != b'NHWC':
            return None
        f = tf_shape(op.inputs[1])
        x = tf_shape(op.inputs[0])
        if f[2] != x[3]:
            return None
        macs = n * f[0] * f[1] * f[2]
        return {'category': 'convolution', 'macs': macs, 'flops': 2 * macs,
                'shape': {'input': x, 'filter': f, 'output': o}}
    if t == 'Conv2DBackpropInput':      # conv2d_transpose(x, w[kh, kw, out_c, in_c])
        f = tf_shape(op.inputs[1])
        x = tf_shape(op.inputs[2])
        macs = prod(x) * f[0] * f[1] * f[2]
        return {'category': 'conv_transpose', 'macs': macs, 'flops': 2 * macs,
                'shape': {'input': x, 'filter': f, 'output': o}}
    if t in ('MatMul', 'BatchMatMul', 'BatchMatMulV2'):
        a = tf_shape(op.inputs[0])
        adj = op.get_attr('transpose_a') if t == 'MatMul' else op.get_attr('adj_x')
        k = a[-2] if adj else a[-1]
        macs = n * k
        return {'category': 'matmul', 'macs': macs, 'flops': 2 * macs,
                'shape': {'a': a, 'b': tf_shape(op.inputs[1]), 'output': o}}
    if t == 'BiasAdd':
        return {'category': 'bias', 'macs': 0, 'flops': n}
    if t.startswith('FusedBatchNorm'):
        x = tf_shape(op.inputs[0])
        c = x[-1] if op.get_attr('data_format') == b'NHWC' else x[1]
        training = bool(op.get_attr('is_training'))
        return norm_rule(prod(x), c, c, training, True, False)
    if t == 'AddN':
        return {'category': 'elementwise', 'macs': 0, 'flops': (len(op.inputs) - 1) * n}
    if t in ('Mean', 'Sum', 'Max', 'Min', 'Prod'):
        x = tf_shape(op.inputs[0])
        if not floating:
            return zero('integer')
        nin = prod(x)
        return {'category': 'reduction', 'macs': 0, 'flops': nin if t == 'Mean' else nin - n}
    if t == 'ResizeBilinear':
        return {'category': 'interpolation', 'macs': 0, 'flops': 7 * n}
    if t in ('AvgPool', 'MaxPool'):
        k = op.get_attr('ksize')
        kk = prod(k[1:3]) if op.get_attr('data_format') == b'NHWC' else prod(k[2:4])
        return {'category': 'pooling', 'macs': 0, 'flops': n * (kk if t == 'AvgPool' else kk - 1)}
    if t in ELEMENTWISE_TF:
        if not floating:
            return zero('integer')
        return {'category': 'activation' if t in ACT_TF else 'elementwise', 'macs': 0,
                'flops': ELEMENTWISE_TF[t] * n}
    return None


def tf_reachable(fetch_ops):
    seen, stack = OrderedDict(), list(fetch_ops)
    while stack:
        op = stack.pop()
        if op.name in seen:
            continue
        seen[op.name] = op
        stack.extend(x.op for x in op.inputs)
        stack.extend(op.control_inputs)
    return seen


def tf_input_dependent(ops):
    """Ops whose value depends on a placeholder or a variable. The rest are input-independent constant
    subgraphs (e.g. warp coordinate grids) that TF's constant folding evaluates once; they are excluded from the
    per-image count and reported separately."""
    dep = {}

    def visit(op):
        if op.name in dep:
            return dep[op.name]
        if op.type in ('Placeholder', 'PlaceholderWithDefault', 'VariableV2', 'VarHandleOp', 'Variable'):
            dep[op.name] = True
            return True
        dep[op.name] = False
        r = any(visit(x.op) for x in op.inputs) or any(visit(c) for c in op.control_inputs)
        dep[op.name] = r
        return r
    for op in ops.values():
        visit(op)
    return dep


def tf_profile(tf, fetches, stage_of=None):
    ops = tf_reachable([f.op for f in fetches])
    dep = tf_input_dependent(ops)
    records, const_records = [], []
    for name, op in ops.items():
        r = tf_rule(op)
        rec = {'op': 'tf.' + op.type, 'overload': op.type, 'module': stage_of(op) if stage_of else op.name.split('/')[0],
               'name': op.name}
        if r is None:
            rec.update({'category': 'UNSUPPORTED', 'macs': 0, 'flops': 0,
                        'out_shape': tf_shape(op.outputs[0]) if op.outputs else None})
        else:
            rec.update(r)
        (records if dep[name] else const_records).append(rec)
    s = summarize(records)
    s['contraction_log'] = contraction_log(records)
    s['stages'] = OrderedDict()
    for r in records:
        st = s['stages'].setdefault(r['module'], {'macs': 0, 'flops': 0, 'ops': 0})
        st['macs'] += r['macs']
        st['flops'] += r['flops']
        st['ops'] += 1
    cs = summarize(const_records) if const_records else None
    s['input_independent_constant_subgraph'] = None if cs is None else {
        'ops': len(const_records), 'flops_excluded': cs['flops'], 'macs_excluded': cs['macs'],
        'operator_types': sorted({r['overload'] for r in const_records}),
        'unsupported': list(cs['unsupported'])}
    s['outputs'] = [{'shape': tf_shape(f), 'dtype': f.dtype.name} for f in fetches]
    s['reachable_ops'] = len(ops)
    return s, ops


def tf_profiler_crosscheck(tf, graph, fetch_names):
    """Independent path B for TF: tf.compat.v1.profiler float_operation statistics on the pruned sub-graph."""
    from tensorflow.python.framework import graph_util
    gd = graph_util.extract_sub_graph(graph.as_graph_def(add_shapes=True), fetch_names)
    g2 = tf.Graph()
    with g2.as_default():
        tf.import_graph_def(gd, name='')
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        opts['output'] = 'none'
        res = tf.compat.v1.profiler.profile(graph=g2, cmd='op', options=opts)
    per = {}
    stack = list(res.children)
    while stack:              # the op view nests children; take each node's own float_ops
        ch = stack.pop()
        if int(ch.float_ops):
            per[ch.name] = per.get(ch.name, 0) + int(ch.float_ops)
        stack.extend(ch.children)
    assert sum(per.values()) == int(res.total_float_ops), (per, res.total_float_ops)
    return {'total_float_ops': int(res.total_float_ops), 'per_op_type': per,
            'note': 'TF registers float-op statistics only for some operator types (e.g. Conv2D, MatMul, BiasAdd, '
                    'Add, Mul, AvgPool); unregistered types are absent, so this is a per-type comparison, '
                    'not a total.'}


def tf_variables_params(tf, variables, trainable_names, reachable):
    total = trainable = moving = 0
    moving_names = []
    rows = []
    for v in variables:
        n = prod(v.shape.as_list())
        name = v.op.name
        is_moving = name.endswith(('/moving_mean', '/moving_variance'))
        rows.append((name, v.shape.as_list(), v.dtype.base_dtype.name, is_moving, name in trainable_names,
                     name in reachable))
        if is_moving:
            moving += n
            moving_names.append(name)
            continue
        total += n
        trainable += n if name in trainable_names else 0
    used = sum(prod(s) for (name, s, d, mv, tr, rc) in rows if not mv and rc)
    used_buffers = sum(prod(s) for (name, s, d, mv, tr, rc) in rows if mv and rc)
    return OrderedDict([
        ('total', total), ('trainable', trainable), ('non_trainable', total - trainable), ('unique_storage', total),
        ('parameter_tensors', sum(1 for r in rows if not r[3])), ('shared_aliases', 0),
        ('dtypes', {'float32': total} if all(r[2] == 'float32' for r in rows) else 'mixed'),
        ('actual_parameter_bytes', 4 * total if all(r[2] == 'float32' for r in rows) else None),
        ('buffers_numel', moving), ('buffers_bytes', 4 * moving), ('persistent_buffers_numel', moving),
        ('buffers', {'BN moving statistics': {'tensors': len(moving_names), 'numel': moving, 'dtype': 'float32'}}),
        ('parameters_reached_by_generation_forward', used), ('buffers_reached_by_generation_forward', used_buffers),
        ('variables', [{'name': r[0], 'shape': r[1], 'dtype': r[2], 'moving_statistic': r[3], 'trainable': r[4],
                        'reached': r[5]} for r in rows]),
    ])


def checkpoint_index(tf, prefix):
    return OrderedDict((k, list(s)) for k, s in tf.train.list_variables(prefix))


def tf_engine_setup():
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import tensorflow as tf
    if hasattr(tf, 'compat') and hasattr(tf.compat, 'v1'):
        tf.compat.v1.disable_eager_execution() if hasattr(tf.compat.v1, 'disable_eager_execution') else None
    return tf


def created_ops(tf, fn):
    g = tf.get_default_graph()
    before = {o.name for o in g.get_operations()}
    result = fn()
    after = {o.name for o in g.get_operations()}
    return result, after - before


def target_e03(args):
    """E03 STDN: STDNGraph from the unchanged bank adapter (pinned c79f1f8 source, training_nn=False, batch 1)."""
    os.chdir(args.repo)
    sys.path.insert(0, args.repo)
    tf = tf_engine_setup()
    from methods.common import learned_bank as lb
    from methods.stdn import bank_adapter as BA
    src = BA.verify_synthesis_lines()
    root = src['root']
    model, warp = BA._import_official(root)
    gen_ops = set()
    real_gen = model.Gen

    def recording_gen(*a, **k):
        res, made = created_ops(tf, lambda: real_gen(*a, **k))
        gen_ops.update(made)
        return res
    model.Gen = recording_gen
    try:
        graph = BA.STDNGraph(tf, root)
    finally:
        model.Gen = real_gen
    g = tf.get_default_graph()
    stage = lambda op: 'generator_network (model.Gen)' if op.name in gen_ops else 'trace_synthesis (recon, trace, warp)'
    prof_synth, reach = tf_profile(tf, [graph.synth1], stage)
    # generator network alone: the Gen outputs that the synthesis consumes (s, b, C, T)
    used_outputs = sorted({x.name for op in reach.values() if op.name not in gen_ops
                           for x in op.inputs if x.op.name in gen_ops})
    gen_fetch = [g.get_tensor_by_name(n) for n in used_outputs]
    prof_gen, reach_gen = tf_profile(tf, gen_fetch, stage)
    # complete Gen network (all five outputs M, s, b, C, T)
    cross = tf_profiler_crosscheck(tf, g, [graph.synth1.op.name])
    cross_gen = tf_profiler_crosscheck(tf, g, [t.op.name for t in gen_fetch])
    reached_vars = {op.name for op in reach.values() if op.type in ('VariableV2', 'VarHandleOp')}
    # trainable set during generator training: the same Gen built with training_nn=True in a separate graph
    with tf.Graph().as_default():
        x = tf.placeholder(tf.float32, [1, 256, 256, 3])
        real_gen(x, training_nn=True, scope='STDN')
        train_trainable = {v.op.name for v in tf.trainable_variables()}
        train_all = {v.op.name for v in tf.global_variables()}
    params = tf_variables_params(tf, graph.variables, train_trainable, reached_vars)
    # discriminators (training only), each Disc_s at its training scale
    disc = []
    for scope, size in [('Disc/d1', 256), ('Disc/d2', 160), ('Disc/d3', 40)]:
        with tf.Graph().as_default():
            x = tf.placeholder(tf.float32, [1, size, size, 3], name='disc_input')
            outs = model.Disc_s(x, training_nn=False, scope=scope)
            outs = list(outs) if isinstance(outs, (list, tuple)) else [outs]
            p, rr = tf_profile(tf, outs)
            with tf.Graph().as_default():
                x2 = tf.placeholder(tf.float32, [1, size, size, 3])
                model.Disc_s(x2, training_nn=True, scope=scope)
                tr = {v.op.name for v in tf.trainable_variables()}
            vs = tf.global_variables()
            pp = tf_variables_params(tf, vs, tr, {op.name for op in rr.values()})
            disc.append(component('E03', 'stdn_discriminator_' + scope.split('/')[-1], 'training_only_discriminator',
                                  'Disc_s (%s) on one %dx%d image (training-only, multi-scale GAN)' % (scope, size,
                                                                                                         size),
                                  framework='tensorflow', device='cpu', entry_point='model.model.Disc_s (pinned)',
                                  inputs=[{'name': 'image', 'shape': [1, size, size, 3], 'dtype': 'float32',
                                           'layout': 'NHWC'}], batch_size=1, mode='training_nn=False graph',
                                  params=pp, profile=p))
    # checkpoint identity (3 seeds): approved file hashes + index coverage of every graph variable
    ident = []
    for seed in (42, 1337, 2026):
        run_root = os.path.join(args.runtime_root, 'runs/m6/E03/seed_%d' % seed)
        ck = lb.verify_checkpoint('E03', seed, run_root)
        prefix = os.path.join(run_root, 'checkpoints', 'ckpt-50')
        cov = graph.checkpoint_coverage(prefix)
        idx = checkpoint_index(tf, prefix)
        ident.append(OrderedDict([
            ('method_id', 'E03'), ('seed', seed), ('run_id', ck['run_id']),
            ('checkpoint_sha256', {k: v['sha256'] for k, v in ck['files'].items()}),
            ('checkpoint_size_bytes', sum(v['size'] for v in ck['files'].values())), ('coverage', cov),
            ('index_generator_param_elements', sum(prod(s) for k, s in idx.items() if k.startswith('STDN/') and
                                                   'ExponentialMovingAverage' not in k and 'moving_' not in k and
                                                   'Adam' not in k)),
            ('index_discriminator_param_elements', sum(prod(s) for k, s in idx.items() if k.startswith('Disc/') and
                                                       'ExponentialMovingAverage' not in k and 'moving_' not in k
                                                       and 'Adam' not in k)),
        ]))
    common = dict(framework='tensorflow', device='cpu (graph construction and static shapes; no session run)',
                  batch_size=1, mode='training_nn=False inference graph (BN moving statistics)')
    inputs = [{'name': 'img (source spoof / 255)', 'shape': [1, 256, 256, 3], 'dtype': 'float32', 'layout': 'NHWC'},
              {'name': 'img_live (target live / 255)', 'shape': [1, 256, 256, 3], 'dtype': 'float32',
               'layout': 'NHWC'},
              {'name': 'reg (offset map from landmarks)', 'shape': [1, 256, 256, 3], 'dtype': 'float32',
               'layout': 'NHWC'}]
    comps = [
        component('E03', 'stdn_generator_network', 'generation_network',
                  'STDN Gen (pinned c79f1f8): the ops of model.Gen needed for the spoof-trace outputs s, b, C, T',
                  entry_point='methods.stdn.bank_adapter.STDNGraph -> model.Gen(training_nn=False)', inputs=inputs[:1],
                  params=params, profile=prof_gen, crosscheck={'tf_profiler': cross_gen}, fetched_outputs=used_outputs,
                  **common),
        component('E03', 'stdn_generation_forward', 'generation_forward',
                  'One synthetic spoof: Gen -> recon1 = (1-s) img - b - resize(C) - T; trace = img - recon1; '
                  'warping(trace, reg); synth1 = img_live + trace_warp', entry_point='methods.stdn.bank_adapter.'
                  'STDNGraph.synth1', inputs=inputs, params=params, profile=prof_synth,
                  crosscheck={'tf_profiler': cross},
                  boundary_included=['Gen network ops reached by s, b, C, T', 'bilinear resize of C',
                                     'trace reconstruction', 'landmark-offset warping (gather + bilinear)',
                                     'addition to the live image'],
                  boundary_excluded=['generate_offset_map: host-side matplotlib triangulation + linear '
                                     'interpolation of the landmark offsets (numpy, outside the graph)',
                                     'PIL decoding and /255 scaling', 'clip to [0,1], x255 and uint8 cast (pixels)',
                                     'PNG encoding', 'unreached Gen ops (the esr map M)'], **common),
    ] + disc
    return {'components': comps, 'checkpoint_identity': ident, 'graph_structure': graph.structure,
            'training_graph_variables': {'trainable': len(train_trainable), 'global': len(train_all)},
            'pinned_source': src, 'source_files': file_identity(args.repo, [
                'methods/stdn/bank_adapter.py', 'methods/common/learned_bank.py',
                'methods/common/learned_bank_sources.json'])}


def target_e04(args):
    """E04 Physics-STD CONTROLLED_ADAPTATION: E04InferenceGraph from the unchanged bank adapter (batch 1)."""
    os.chdir(args.repo)
    sys.path.insert(0, args.repo)
    tf = tf_engine_setup()
    from methods.common import learned_bank as lb
    from methods.physics_std import bank_adapter as BA
    from methods.physics_std import network
    frozen = BA.verify_frozen_sources()
    gen_ops = set()
    real = network.generator

    def recording(*a, **k):
        res, made = created_ops(tf, lambda: real(*a, **k))
        gen_ops.update(made)
        return res
    network.generator = recording
    try:
        graph = BA.E04InferenceGraph(tf)
    finally:
        network.generator = real
    g = tf.get_default_graph()

    def stage(op):
        if op.name in gen_ops:
            return 'generator_network (network.generator)'
        return 'trace_transfer (warp + synthesis)'
    prof, reach = tf_profile(tf, [graph.synth], stage)
    used = sorted({x.name for op in reach.values() if op.name not in gen_ops for x in op.inputs
                   if x.op.name in gen_ops})
    gen_fetch = [g.get_tensor_by_name(n) for n in used]
    prof_gen, _ = tf_profile(tf, gen_fetch, stage)
    cross = tf_profiler_crosscheck(tf, g, [graph.synth.op.name])
    cross_gen = tf_profiler_crosscheck(tf, g, [t.op.name for t in gen_fetch])
    reached = {op.name for op in reach.values() if op.type in ('VariableV2', 'VarHandleOp')}
    with tf.Graph().as_default():
        x = tf.placeholder(tf.float32, [8, 256, 256, 3])
        network.generator(tf, x, network.Layers(tf))
        tr = {v.op.name for v in tf.trainable_variables()}
    params = tf_variables_params(tf, graph.variables, tr, reached)
    disc = []
    for index, size in [(1, 32), (2, 96), (3, 256), (4, 256)]:
        with tf.Graph().as_default():
            x = tf.placeholder(tf.float32, [1, 256, 256, 3], name='disc_input')
            out = network.discriminator(tf, x, BA.InferenceLayers(tf), index, size)
            p, rr = tf_profile(tf, [out])
            with tf.Graph().as_default():
                x2 = tf.placeholder(tf.float32, [1, 256, 256, 3])
                network.discriminator(tf, x2, network.Layers(tf), index, size)
                trd = {v.op.name for v in tf.trainable_variables()}
            pp = tf_variables_params(tf, tf.global_variables(), trd, {op.name for op in rr.values()})
            disc.append(component('E04', 'physstd_discriminator_D%d' % index, 'training_only_discriminator',
                                  'network.discriminator D%d (internal bilinear resize to %d) on one 256x256 image'
                                  % (index, size), framework='tensorflow', device='cpu',
                                  entry_point='methods.physics_std.network.discriminator',
                                  inputs=[{'name': 'image', 'shape': [1, 256, 256, 3], 'dtype': 'float32',
                                           'layout': 'NHWC'}], batch_size=1,
                                  mode='InferenceLayers (BN moving statistics) graph', params=pp, profile=p))
    ident = []
    for seed in (42, 1337, 2026):
        run_root = os.path.join(args.runtime_root, 'runs/m6/E04/seed_%d' % seed)
        ck = lb.verify_checkpoint('E04', seed, run_root)
        prefix = os.path.join(run_root, 'checkpoints', 'iteration_150000')
        cov = graph.checkpoint_coverage(prefix)
        idx = checkpoint_index(tf, prefix)
        ident.append(OrderedDict([
            ('method_id', 'E04'), ('seed', seed), ('run_id', ck['run_id']),
            ('checkpoint_sha256', {k: v['sha256'] for k, v in ck['files'].items()}),
            ('checkpoint_size_bytes', sum(v['size'] for v in ck['files'].values())), ('coverage', cov),
            ('index_generator_param_elements', sum(prod(s) for k, s in idx.items() if k.startswith('G/') and
                                                   'Adam' not in k and 'moving_' not in k)),
            ('index_discriminator_param_elements', sum(prod(s) for k, s in idx.items() if k.startswith('D/') and
                                                       'Adam' not in k and 'moving_' not in k)),
        ]))
    common = dict(framework='tensorflow', device='cpu (graph construction and static shapes; no session run)',
                  batch_size=1, mode='InferenceLayers: batch normalisation with moving statistics (E04-Q1)')
    inputs = [{'name': 'source (source spoof / 255)', 'shape': [1, 256, 256, 3], 'dtype': 'float32',
               'layout': 'NHWC'},
              {'name': 'live (target live / 255)', 'shape': [1, 256, 256, 3], 'dtype': 'float32', 'layout': 'NHWC'},
              {'name': 'offsets (dense Q140 sampling offsets)', 'shape': [1, 256, 256, 2], 'dtype': 'float32',
               'layout': 'NHWC'}]
    comps = [
        component('E04', 'physstd_generator_network', 'generation_network',
                  'network.generator ops needed by the synthesis (frequency input, encoder-decoder, sigmoid P, '
                  'low-pass B and C); the depth branch and reconstruction are built but never executed',
                  entry_point='methods.physics_std.bank_adapter.E04InferenceGraph -> network.generator',
                  inputs=inputs[:1], params=params, profile=prof_gen, crosscheck={'tf_profiler': cross_gen},
                  fetched_outputs=used, **common),
        component('E04', 'physstd_generation_forward', 'generation_forward',
                  'One synthetic spoof: generator -> warp B_low, C_low, T, P and the source with the dense offsets '
                  '-> (1-wP)(live + wB + wC + wT) + wP wSource',
                  entry_point='methods.physics_std.bank_adapter.E04InferenceGraph.synth', inputs=inputs,
                  params=params, profile=prof, crosscheck={'tf_profiler': cross},
                  boundary_included=['frequency decomposition (bilinear low-pass bands)', 'encoder-decoder network',
                                     'P sigmoid and B/C low-pass', 'five bilinear warps (CPU gather)',
                                     'physical synthesis composition'],
                  boundary_excluded=['dense_offsets: host-side SciPy LinearNDInterpolator over the Q140 '
                                     'correspondences (outside the graph)', 'PNG decoding and /255 scaling',
                                     'np.clip, x255 and uint8 conversion', 'PNG encoding',
                                     'unreached ops: depth branch, reconstruction'], **common),
    ] + disc
    return {'components': comps, 'checkpoint_identity': ident, 'graph_structure': graph.structure,
            'frozen_sources': frozen, 'source_files': file_identity(args.repo, [
                'methods/physics_std/bank_adapter.py', 'methods/physics_std/network.py',
                'methods/physics_std/trace_transfer.py', 'methods/physics_std/training_graph.py',
                'methods/common/learned_bank.py'])}


# =============================================================================================== validation fixtures
def target_fixtures_torch(args):
    """Synthetic-fixture validation of the PyTorch rules against hand-derived counts and FlopCounterMode."""
    eng = torch_engine()
    torch = eng['torch']
    nn = torch.nn
    torch.manual_seed(0)
    cases = []

    def case(name, mod, x, expected_macs, expected_flops):
        mod = mod.eval()
        p = torch_profile(eng, {name: mod}, lambda: mod(x))
        f = flop_counter_total(torch, lambda: mod(x))
        cases.append(OrderedDict([('case', name), ('input', list(x.shape)), ('macs', p['macs']),
                                  ('expected_macs', expected_macs), ('flops', p['flops']),
                                  ('expected_flops', expected_flops), ('flop_counter_mode', f['total']),
                                  ('flop_counter_equals_2xmacs', f['total'] == 2 * p['macs']),
                                  ('pass', p['macs'] == expected_macs and p['flops'] == expected_flops),
                                  ('coverage', p['coverage_status'])]))
    # convolution: H_out W_out C_out (C_in/g) K_h K_w (+ bias)
    for n, h in [(1, 32), (2, 32), (1, 64)]:
        macs = n * 16 * h * h * 8 * 9
        case('conv3x3_bias_n%d_h%d' % (n, h), nn.Conv2d(8, 16, 3, 1, 1), torch.randn(n, 8, h, h), macs,
             2 * macs + n * 16 * h * h)
    macs = 1 * 16 * 16 * 16 * (8 // 4) * 9
    case('grouped_conv_g4_stride2', nn.Conv2d(8, 16, 3, 2, 1, groups=4, bias=False), torch.randn(1, 8, 32, 32), macs,
         2 * macs)
    macs = 1 * 8 * 32 * 32 * 1 * 9
    case('depthwise_conv', nn.Conv2d(8, 8, 3, 1, 1, groups=8, bias=False), torch.randn(1, 8, 32, 32), macs, 2 * macs)
    macs = 1 * 8 * 16 * 16 * 4 * 16      # transposed: input elements x C_out x K
    case('conv_transpose_4x4_s2', nn.ConvTranspose2d(8, 4, 4, 2, 1, bias=False), torch.randn(1, 8, 16, 16), macs,
         2 * macs)
    case('linear_bias', nn.Linear(384, 8192), torch.randn(1, 384), 384 * 8192, 2 * 384 * 8192 + 8192)
    case('linear_bias_n4', nn.Linear(384, 8192), torch.randn(4, 384), 4 * 384 * 8192, 4 * (2 * 384 * 8192 + 8192))
    n = 1 * 16 * 32 * 32
    case('batchnorm_eval', nn.BatchNorm2d(16).eval(), torch.randn(1, 16, 32, 32), 0, 4 * n + 2 * 16)
    case('instancenorm_no_affine', nn.InstanceNorm2d(16, eps=1e-3), torch.randn(1, 16, 32, 32), 0, 6 * n + 4 * 16)
    case('relu', nn.ReLU(), torch.randn(1, 16, 32, 32), 0, n)
    case('leaky_relu', nn.LeakyReLU(0.2), torch.randn(1, 16, 32, 32), 0, n)
    case('sigmoid', nn.Sigmoid(), torch.randn(1, 16, 32, 32), 0, n)
    case('maxpool3x3_s2', nn.MaxPool2d(3, 2, 1), torch.randn(1, 16, 32, 32), 0, 16 * 16 * 16 * 8)
    case('avgpool2', nn.AvgPool2d(2), torch.randn(1, 16, 32, 32), 0, 16 * 16 * 16 * 4)
    case('adaptive_avgpool_1x1', nn.AdaptiveAvgPool2d((1, 1)), torch.randn(1, 16, 32, 32), 0, n)
    case('upsample_nearest', nn.Upsample(scale_factor=2, mode='nearest'), torch.randn(1, 16, 32, 32), 0, 0)
    case('upsample_bilinear', nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
         torch.randn(1, 16, 32, 32), 0, 7 * 4 * n)

    class Mix(nn.Module):
        def forward(self, x):
            return (x * 2 + 1).clamp(0, 1).sum(dim=1)
    case('elementwise_chain_and_sum', Mix(), torch.randn(1, 16, 32, 32), 0, 3 * n + (n - 32 * 32))
    # resolution scaling: conv MACs scale with H_out W_out
    a = torch_profile(eng, {}, lambda: nn.Conv2d(8, 16, 3, 1, 1)(torch.randn(1, 8, 32, 32)))['macs']
    b = torch_profile(eng, {}, lambda: nn.Conv2d(8, 16, 3, 1, 1)(torch.randn(1, 8, 64, 64)))['macs']
    unsupported = torch_profile(eng, {}, lambda: torch.fft.rfft2(torch.randn(1, 3, 32, 32)))
    return {'cases': cases, 'resolution_scaling': {'h32': a, 'h64': b, 'ratio_is_4': b == 4 * a},
            'unsupported_operator_detection': {'probe': 'torch.fft.rfft2 (no GPAT-CPX-1 rule)',
                                               'coverage_status': unsupported['coverage_status'],
                                               'unsupported': list(unsupported['unsupported'])},
            'all_pass': all(c['pass'] and c['coverage'] == 'FULL_FORWARD' for c in cases) and b == 4 * a and
            unsupported['coverage_status'] == 'PARTIAL_SUPPORTED_OPS'}


def target_fixtures_tf(args):
    """Synthetic-fixture validation of the TF rules and the TF profiler cross-check."""
    tf = tf_engine_setup()
    cases = []

    def run(name, build, expected_macs, expected_flops, profiler_key=None):
        with tf.Graph().as_default() as g:
            x, y = build()
            p, _ = tf_profile(tf, [y])
            cross = tf_profiler_crosscheck(tf, g, [y.op.name])
        cases.append(OrderedDict([('case', name), ('macs', p['macs']), ('expected_macs', expected_macs),
                                  ('flops', p['flops']), ('expected_flops', expected_flops),
                                  ('tf_profiler', cross['per_op_type']),
                                  ('pass', p['macs'] == expected_macs and p['flops'] == expected_flops),
                                  ('coverage', p['coverage_status'])]))

    def conv():
        x = tf.placeholder(tf.float32, [1, 32, 32, 8])
        w = tf.Variable(tf.zeros([3, 3, 8, 16]))
        return x, tf.nn.conv2d(x, w, [1, 1, 1, 1], 'SAME')
    run('conv3x3_same', conv, 32 * 32 * 16 * 8 * 9, 2 * 32 * 32 * 16 * 8 * 9)

    def conv_s2_bias_bn_lrelu():
        x = tf.placeholder(tf.float32, [1, 32, 32, 8])
        w = tf.Variable(tf.zeros([3, 3, 8, 16]))
        b = tf.Variable(tf.zeros([16]))
        y = tf.nn.bias_add(tf.nn.conv2d(x, w, [1, 2, 2, 1], 'SAME'), b)
        y = tf.layers.batch_normalization(y, training=False, fused=True)
        return x, tf.nn.leaky_relu(y, 0.2)
    n = 16 * 16 * 16
    run('conv_s2_bias_bn_inference_lrelu', conv_s2_bias_bn_lrelu, n * 8 * 9, 2 * n * 8 * 9 + n + 4 * n + 2 * 16 + n)

    def deconv():
        x = tf.placeholder(tf.float32, [1, 16, 16, 8])
        w = tf.Variable(tf.zeros([3, 3, 4, 8]))
        return x, tf.nn.conv2d_transpose(x, w, [1, 32, 32, 4], [1, 2, 2, 1], 'SAME')
    run('conv2d_transpose_s2', deconv, 16 * 16 * 8 * 9 * 4, 2 * 16 * 16 * 8 * 9 * 4)

    def mm():
        x = tf.placeholder(tf.float32, [4, 384])
        w = tf.Variable(tf.zeros([384, 64]))
        return x, tf.matmul(x, w)
    run('matmul', mm, 4 * 384 * 64, 2 * 4 * 384 * 64)

    def resize_pool():
        x = tf.placeholder(tf.float32, [1, 32, 32, 3])
        y = tf.image.resize_bilinear(x, [64, 64])
        return x, tf.nn.avg_pool(y, [1, 2, 2, 1], [1, 2, 2, 1], 'SAME')
    run('resize_bilinear_avgpool', resize_pool, 0, 7 * 64 * 64 * 3 + 32 * 32 * 3 * 4)

    def ew():
        x = tf.placeholder(tf.float32, [1, 8, 8, 3])
        return x, tf.clip_by_value(tf.sigmoid(x) * 2 - 1, 0.0, 1.0)
    run('sigmoid_mul_sub_clip', ew, 0, 3 * 192 + 2 * 192)
    return {'cases': cases, 'all_pass': all(c['pass'] and c['coverage'] == 'FULL_FORWARD' for c in cases)}


TARGETS = {'detector': target_detector, 'e05': target_e05, 'dsdg': target_dsdg, 'e03': target_e03,
           'e04': target_e04, 'fixtures_torch': target_fixtures_torch, 'fixtures_tf': target_fixtures_tf}


def default(o):
    if isinstance(o, set):
        return sorted(o)
    if isinstance(o, bytes):
        return o.decode()
    return str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('target', choices=sorted(TARGETS))
    ap.add_argument('--repo', default=None, help='frozen execution clone (read-only)')
    ap.add_argument('--runtime-root', default=None)
    ap.add_argument('--closure', default=None, help='M10 closure JSON (detector checkpoint identities)')
    ap.add_argument('--method', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit('refusing to overwrite ' + args.out)
    t0 = time.time()
    result = TARGETS[args.target](args)
    record = OrderedDict([
        ('schema', 'gpat_complexity_raw_v1'), ('convention', CONVENTION), ('script_version', SCRIPT_VERSION),
        ('script_sha256', sha256_file(os.path.abspath(__file__))), ('target', args.target),
        ('method', args.method), ('repo', args.repo), ('repo_head', git_head(args.repo) if args.repo else None),
        ('argv', sys.argv), ('environment', env_record()),
        ('data_access', {'face_images': 0, 'bank_rows': 0, 'val_records': 0, 'test_records': 0,
                         'checkpoint_writes': 0, 'inputs': 'synthetic tensors only'}),
        ('wall_seconds_not_a_metric', round(time.time() - t0, 3)),
    ])
    record.update(result)
    torch_mod = sys.modules.get('torch')
    if torch_mod is not None:
        record['training_guards'] = {'installed': True, 'note': 'optimizer construction/step, backward and torch.save '
                                     'raise in this process', 'triggered': 0}
    with open(args.out, 'x') as f:
        json.dump(record, f, indent=1, default=default)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
