"""Shared utilities for the GPAT Phase 3A/B research package (POST_TEST_EXPLORATORY_TRAIN_ONLY).

Atomic writes, hashing, structured logging, finite checks and stage bookkeeping. No GPAT production code is
modified or written by anything in this package.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

LABEL = 'POST_TEST_EXPLORATORY_TRAIN_ONLY'


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode('utf-8'))


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    raise TypeError(f'not JSON serializable: {type(o)}')


def sanitize(o):
    """Replace non-finite floats with the string 'NaN'/'Inf' so JSON stays strict (allow_nan=False)."""
    if isinstance(o, dict):
        return {str(k): sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, (float, np.floating)):
        v = float(o)
        if math.isnan(v):
            return 'NaN'
        if math.isinf(v):
            return 'Inf' if v > 0 else '-Inf'
        return v
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return sanitize(o.tolist())
    return o


def canonical_json(o) -> str:
    return json.dumps(sanitize(o), sort_keys=True, separators=(',', ':'), allow_nan=False, default=_json_default)


def atomic_write_bytes(path, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_write_text(path, text: str):
    atomic_write_bytes(path, text.encode('utf-8'))


def atomic_write_json(path, obj, indent=2):
    atomic_write_text(path, json.dumps(sanitize(obj), indent=indent, sort_keys=True, allow_nan=False,
                                       default=_json_default) + '\n')


def atomic_write_df(path, df, index=False):
    """CSV (default) or parquet by suffix; atomic."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', dir=str(path.parent))
    os.close(fd)
    try:
        if path.suffix == '.parquet':
            df.to_parquet(tmp, index=index)
        else:
            df.to_csv(tmp, index=index, lineterminator='\n')
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.npz', dir=str(path.parent))
    os.close(fd)
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class Log:
    """Structured JSONL log + concise console echo."""

    def __init__(self, path, stage='-'):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stage = stage

    def __call__(self, event, **kw):
        rec = {'ts': utc_now(), 'stage': self.stage, 'event': event, **kw}
        with open(self.path, 'a') as f:
            f.write(canonical_json(rec) + '\n')
        extra = ' '.join(f'{k}={v}' for k, v in kw.items() if not isinstance(v, (dict, list)))[:300]
        print(f'[{rec["ts"][11:19]}] {self.stage} {event} {extra}', file=sys.stderr, flush=True)


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.c0 = time.process_time()

    def elapsed(self):
        return {'wall_s': time.perf_counter() - self.t0, 'cpu_s': time.process_time() - self.c0}


def require_finite(name, arr):
    a = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        bad = int((~np.isfinite(a)).sum())
        raise FloatingPointError(f'{name}: {bad} non-finite values')
    return a


def stable_rank(prefix: str, key: str) -> str:
    return sha256_text(prefix + key)


def load_yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


class StageDone(Exception):
    pass


def stage_record_path(run_root, stage):
    return Path(run_root) / 'logs' / 'stages' / f'{stage}.json'


def stage_is_done(run_root, stage, config_hash):
    p = stage_record_path(run_root, stage)
    if not p.exists():
        return False
    rec = json.loads(p.read_text())
    return rec.get('status') == 'COMPLETED' and rec.get('protocol_sha256') == config_hash


def mark_stage(run_root, stage, config_hash, status, **extra):
    atomic_write_json(stage_record_path(run_root, stage),
                      {'stage': stage, 'status': status, 'protocol_sha256': config_hash, 'finished_utc': utc_now(), **extra})
