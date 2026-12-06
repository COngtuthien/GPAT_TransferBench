"""TRAIN-only data-access firewall for GPAT Phase 3A/B.

* The allowlist is built from manifests/split_v1.parquet with an Arrow row filter split == 'TRAIN'; non-TRAIN rows
  are discarded inside the Arrow scan and are never converted to Python objects, logged or analysed.
* The M2 accounting and inventory tables are read with an Arrow filter sample_id IN <TRAIN allowlist>.
* An image path is never taken from outside: it is constructed as <face_root>/<dataset>/<sample_id>.png from an
  allowlist entry, resolved, required to lie inside the face root, and its bytes must hash to the recorded
  face_png_sha256 before decoding. Every access is logged (sample_id, dataset, video_id, group id).
* The face root is never enumerated.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np

from .common import atomic_write_df, canonical_json, sha256_bytes, sha256_file, utc_now

ALLOWED_PARTITION = 'TRAIN'
DATASETS = ('casia_fasd', 'msu_mfsd', 'siwmv2')
ALLOWLIST_COLUMNS = ['sample_id', 'dataset', 'video_id', 'frame_index', 'subject_id_global', 'subject_id_status',
                     'content_group_id', 'allocation_group_id', 'label_binary', 'attack_macro', 'attack_raw',
                     'split', 'm2_status', 'face_png_sha256', 'face_rel_path']


class FirewallViolation(PermissionError):
    """A requested data access is outside the TRAIN allowlist contract."""


def build_allowlist(repo_root):
    """TRAIN allowlist DataFrame from the frozen manifests (filtered Arrow scans only)."""
    import pyarrow.parquet as pq
    repo_root = Path(repo_root)
    split = pq.read_table(repo_root / 'manifests/split_v1.parquet',
                          filters=[('split', '==', ALLOWED_PARTITION)]).to_pandas()
    if set(split['split']) != {ALLOWED_PARTITION}:
        raise FirewallViolation('split filter returned a non-TRAIN row')
    ids = split['sample_id'].tolist()
    if len(ids) != len(set(ids)):
        raise FirewallViolation('duplicate sample ids in the TRAIN split rows')
    acc = pq.read_table(repo_root / 'manifests/m2_sample_accounting.parquet',
                        columns=['sample_id', 'dataset', 'video_id', 'face_png_path', 'face_png_sha256', 'frame_png_sha256', 'final_status'],
                        filters=[('sample_id', 'in', ids)]).to_pandas()
    inv = pq.read_table(repo_root / 'manifests/inventory.parquet', columns=['sample_id', 'subject_id_status'],
                        filters=[('sample_id', 'in', ids)]).to_pandas()
    if set(acc['sample_id']) - set(ids) or set(inv['sample_id']) - set(ids):
        raise FirewallViolation('filtered accounting/inventory returned a non-allowlisted row')
    df = split.merge(acc.rename(columns={'dataset': 'acc_dataset', 'video_id': 'acc_video_id'}), on='sample_id',
                     how='left', validate='one_to_one').merge(inv, on='sample_id', how='left', validate='one_to_one')
    problems = []
    if df['face_png_path'].isna().any():
        problems.append('missing accounting row')
    if (df['acc_dataset'] != df['dataset']).any() or (df['acc_video_id'] != df['video_id']).any():
        problems.append('accounting dataset/video mismatch')
    if (df['final_status'] != 'COMPLETE').any() or (df['m2_status'] != 'COMPLETE').any():
        problems.append('non-COMPLETE row')
    base = df['face_png_path'].map(lambda p: os.path.basename(p))
    parent = df['face_png_path'].map(lambda p: os.path.basename(os.path.dirname(p)))
    if (base != df['sample_id'] + '.png').any() or (parent != df['dataset']).any():
        problems.append('recorded face path does not follow <dataset>/<sample_id>.png')
    if (df['frame_png_sha256'] != df['sha256']).any():        # split_v1.sha256 = frame hash (original_frame_bytes / m2_canonical_frame_png)
        problems.append('split sha256 differs from accounting frame_png_sha256 (cross-manifest identity)')
    if df['face_png_sha256'].isna().any() or (df['face_png_sha256'].str.len() != 64).any():
        problems.append('missing face_png_sha256')
    if problems:
        raise FirewallViolation('; '.join(problems))
    df['face_rel_path'] = df['dataset'] + '/' + df['sample_id'] + '.png'
    df = df[ALLOWLIST_COLUMNS].sort_values(['dataset', 'video_id', 'frame_index', 'sample_id']).reset_index(drop=True)
    return df


def allowlist_digest(df) -> str:
    """Order-independent digest of the allowlist identity columns."""
    rows = sorted(canonical_json([r.sample_id, r.dataset, r.video_id, int(r.frame_index), r.allocation_group_id,
                                  int(r.label_binary), r.face_png_sha256]) for r in df.itertuples())
    return sha256_bytes('\n'.join(rows).encode())


class TrainImageReader:
    """The only image-reading entry point of the research package."""

    def __init__(self, allowlist_df, face_root, log_path, verify_sha=True):
        self.face_root = Path(face_root).resolve(strict=True)
        self.entries = {r.sample_id: r for r in allowlist_df.itertuples(index=False)}
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.verify_sha = verify_sha
        self.n_ok = 0
        self.n_rejected = 0

    def _log(self, rec):
        with open(self.log_path, 'a') as f:
            f.write(canonical_json({'ts': utc_now(), 'pid': os.getpid(), **rec}) + '\n')

    def resolve(self, sample_id):
        """Constructed, verified path for an allowlisted sample (no file content is read here)."""
        e = self.entries.get(sample_id)
        if e is None:
            self.n_rejected += 1
            self._log({'event': 'REJECT', 'reason': 'not_in_train_allowlist', 'sample_id': str(sample_id)[:80]})
            raise FirewallViolation(f'sample {sample_id!r} is not in the TRAIN allowlist')
        if e.split != ALLOWED_PARTITION:
            raise FirewallViolation('allowlist entry is not TRAIN')
        rel = Path(e.dataset) / (e.sample_id + '.png')
        if rel.as_posix() != e.face_rel_path:
            raise FirewallViolation('inconsistent sample identity in allowlist entry')
        path = (self.face_root / rel).resolve(strict=True)
        try:
            path.relative_to(self.face_root)
        except ValueError:
            self.n_rejected += 1
            self._log({'event': 'REJECT', 'reason': 'resolves_outside_face_root', 'sample_id': sample_id})
            raise FirewallViolation(f'{sample_id}: resolved path escapes the authorized face root')
        if path.name != e.sample_id + '.png' or path.parent.name != e.dataset:
            self.n_rejected += 1
            self._log({'event': 'REJECT', 'reason': 'identity_mismatch_after_resolve', 'sample_id': sample_id})
            raise FirewallViolation(f'{sample_id}: resolved path identity mismatch')
        return path, e

    def read_uint8(self, sample_id):
        from PIL import Image
        path, e = self.resolve(sample_id)
        data = path.read_bytes()
        digest = sha256_bytes(data)
        if self.verify_sha and digest != e.face_png_sha256:
            self.n_rejected += 1
            self._log({'event': 'REJECT', 'reason': 'sha256_mismatch', 'sample_id': sample_id})
            raise FirewallViolation(f'{sample_id}: file sha256 differs from the manifest')
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            arr = np.asarray(im.convert('RGB'), dtype=np.uint8)
            mode = im.mode
        if arr.shape != (256, 256, 3):
            self.n_rejected += 1
            self._log({'event': 'REJECT', 'reason': 'bad_shape', 'sample_id': sample_id, 'shape': list(arr.shape)})
            raise FirewallViolation(f'{sample_id}: decoded shape {arr.shape} violates the 256x256x3 contract')
        self.n_ok += 1
        self._log({'event': 'READ', 'sample_id': sample_id, 'dataset': e.dataset, 'video_id': e.video_id,
                   'allocation_group_id': e.allocation_group_id, 'sha256_ok': True, 'png_mode': mode})
        return arr


def check_external_path(path, allowlist_df, face_root):
    """Negative-test helper: decide whether an arbitrary path WOULD be admissible (never opens the file).

    Admissible only if it resolves inside the face root as <dataset>/<sample_id>.png for an allowlisted sample.
    """
    face_root = Path(face_root).resolve()
    p = Path(path)
    rp = p.resolve(strict=False)
    try:
        rel = rp.relative_to(face_root)
    except ValueError:
        raise FirewallViolation('outside_authorized_root')
    parts = rel.parts
    if len(parts) != 2 or not parts[1].endswith('.png'):
        raise FirewallViolation('not_a_canonical_face_path')
    dataset, sid = parts[0], parts[1][:-4]
    row = allowlist_df[allowlist_df['sample_id'] == sid]
    if row.empty:
        raise FirewallViolation('not_in_train_allowlist')
    if row.iloc[0]['dataset'] != dataset:
        raise FirewallViolation('inconsistent_sample_identity')
    if row.iloc[0]['split'] != ALLOWED_PARTITION:
        raise FirewallViolation('split_contract_violation')
    return True


def write_allowlist(df, out_dir):
    out_dir = Path(out_dir)
    p = out_dir / 'TRAIN_ALLOWLIST.parquet'
    atomic_write_df(p, df)
    return {'path': str(p), 'file_sha256': sha256_file(p), 'identity_digest': allowlist_digest(df), 'rows': len(df)}


def merge_access_logs(parts, out_path):
    """Concatenate per-worker access logs into one JSONL (sorted by ts, pid)."""
    recs = []
    for p in parts:
        with open(p) as f:
            recs.extend(json.loads(line) for line in f if line.strip())
    recs.sort(key=lambda r: (r['ts'], r.get('pid', 0), r.get('sample_id', '')))
    with open(out_path, 'a') as f:
        for r in recs:
            f.write(canonical_json(r) + '\n')
    return len(recs)
