"""Read-only access to GPAT production modules (no modification, verified identity and side effects)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .common import sha256_file

PROD_FILES = ['methods/gpat/wavelet.py', 'methods/gpat/composition.py', 'methods/gpat/highpass.py',
              'methods/gpat/spectral.py', 'methods/gpat/teacher_preprocess.py', 'methods/gpat/runtime_contract.py',
              'methods/gpat/generator.py', 'methods/gpat/naf_source.py', 'methods/gpat/losses.py',
              'methods/gpat/runner_data.py', 'methods/gpat/__init__.py', 'methods/__init__.py',
              'methods/common/learned.py']

PROTECTED_GLOBS = ['methods/gpat/*.py', 'configs/frozen/*.yaml', 'configs/methods/*.yaml', 'configs/amendments/gpat_*.yaml',
                   'manifests/*.parquet', 'manifests/*.json', 'frozen_config_snapshot/**/*']


def protected_hashes(repo_root):
    repo_root = Path(repo_root)
    out = {}
    for g in PROTECTED_GLOBS:
        for p in sorted(repo_root.glob(g)):
            if p.is_file():
                out[p.relative_to(repo_root).as_posix()] = sha256_file(p)
    return out


def git_state(repo_root):
    def run(*a):
        return subprocess.run(['git', '-C', str(repo_root), *a], capture_output=True, text=True).stdout.strip()
    return {'head': run('rev-parse', 'HEAD'), 'branch': run('branch', '--show-current'),
            'porcelain': run('status', '--porcelain', '--untracked-files=no')}


def import_production(repo_root, expected: dict | None = None):
    """Import the production GPAT modules read-only from repo_root; verify file hashes; return the modules."""
    repo_root = Path(repo_root).resolve()
    hashes = {f: sha256_file(repo_root / f) for f in PROD_FILES}
    if expected:
        bad = {f: (hashes.get(f), h) for f, h in expected.items() if hashes.get(f) != h}
        if bad:
            raise RuntimeError(f'production file identity mismatch: {bad}')
    before = set(sys.modules)
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    import methods.gpat.wavelet as wavelet
    import methods.gpat.composition as composition
    import methods.gpat.highpass as highpass
    import methods.gpat.spectral as spectral
    import methods.gpat.teacher_preprocess as teacher_preprocess
    new_modules = sorted(m for m in set(sys.modules) - before if m.startswith('methods'))
    for name, mod in [('wavelet', wavelet), ('composition', composition), ('highpass', highpass),
                      ('spectral', spectral), ('teacher_preprocess', teacher_preprocess)]:
        if not Path(mod.__file__).resolve().is_relative_to(repo_root):
            raise RuntimeError(f'{name} imported from outside the verified repository: {mod.__file__}')
    return {'wavelet': wavelet, 'composition': composition, 'highpass': highpass, 'spectral': spectral,
            'teacher_preprocess': teacher_preprocess}, {'file_sha256': hashes, 'new_modules': new_modules,
                                                        'repo_root': str(repo_root)}
