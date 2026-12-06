#!/usr/bin/env python
"""Phase 3A/B closure (host side): inventory the ORIGINAL chronological execution records and copy the ones that live
outside the run root (launch/ and the SMOKE-r1 logs) into corrections/<ver>/closure/original_records/ byte-for-byte.

Imports nothing from the research package. Reads only log/record files (never images, never manifests rows).
Nothing here is reconstructed: every field is read from an existing file.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def mtime_utc(p):
    return dt.datetime.fromtimestamp(Path(p).stat().st_mtime, dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def jsonl_summary(p, ts_key='ts'):
    n = bad = ooo = 0
    first = last = prev = None
    events = {}
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        n += 1
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        t = r.get(ts_key) or r.get('utc') or r.get('time')
        if t:
            first = first or t
            if prev and t < prev:
                ooo += 1
            prev = t
            last = t if (last is None or t > last) else last
        k = (r.get('stage') or r.get('component') or '', r.get('event') or '')
        events[k] = events.get(k, 0) + 1
    return {'lines': n, 'unparseable_lines': bad, 'first_ts': first, 'last_ts': last, 'out_of_order_ts': ooo,
            'event_counts': {f'{a}:{b}': c for (a, b), c in sorted(events.items())}}


def entry(p, base, kind, copied_from=None, extra=None):
    p = Path(p)
    e = {'path': p.relative_to(base).as_posix(), 'kind': kind, 'sha256': sha(p), 'bytes': p.stat().st_size, 'mtime_utc': mtime_utc(p)}
    if copied_from:
        e['copied_from_host_path'] = str(copied_from)
        e['copy_byte_identical'] = sha(copied_from) == e['sha256']
    if extra:
        e.update(extra)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--phase-root', required=True, help='/media/ext_data/student20261_gpat_phase3')
    ap.add_argument('--doc-version', default='v1.1')
    a = ap.parse_args()
    run, root = Path(a.run_root), Path(a.phase_root)
    out = run / 'corrections' / a.doc_version / 'closure'
    orig = out / 'original_records'
    (orig / 'launch').mkdir(parents=True, exist_ok=True)
    (orig / 'smoke_r1_logs' / 'stages').mkdir(parents=True, exist_ok=True)
    recs, checks = [], {}

    # 1. launch records (outside the run root) -> byte copies with preserved mtimes
    for p in sorted((root / 'launch').iterdir()):
        if p.is_file() and not p.name.startswith(('report_test', 'pg')):
            dst = orig / 'launch' / p.name
            shutil.copy2(p, dst)
            extra = {}
            if p.suffix == '.exit':
                extra['exit_code'] = p.read_text().strip()
            if p.suffix in ('.start', '.end'):
                extra['value'] = p.read_text().strip()
            recs.append(entry(dst, run, 'launch_record', p, extra))
    # 2. smoke run logs (outside the run root)
    smoke = root / 'runs/SMOKE-r1/logs'
    for p in [smoke / 'phase3_log.jsonl', smoke / 'firewall_selftest_access.jsonl'] + sorted((smoke / 'stages').glob('*.json')):
        rel = p.relative_to(smoke)
        dst = orig / 'smoke_r1_logs' / rel
        shutil.copy2(p, dst)
        extra = jsonl_summary(dst) if dst.suffix == '.jsonl' else {'record': json.loads(dst.read_text())}
        recs.append(entry(dst, run, 'smoke_run_record', p, extra))
    # 3. in-place records of the full run (referenced, not copied; already covered by audit/EVIDENCE_SHA256.txt)
    log = run / 'logs/phase3_log.jsonl'
    recs.append(entry(log, run, 'full_run_event_log', extra=jsonl_summary(log)))
    stages = {}
    for p in sorted((run / 'logs/stages').glob('*.json')):
        r = json.loads(p.read_text())
        stages[p.stem] = r
        recs.append(entry(p, run, 'full_run_stage_record', extra={'record': r}))
    acc = run / 'audit/DATA_ACCESS_LOG.jsonl'
    s = jsonl_summary(acc)
    recs.append(entry(acc, run, 'data_access_log', extra={k: v for k, v in s.items() if k != 'event_counts'} |
                      {'event_counts': {k.split(':', 1)[1]: v for k, v in s['event_counts'].items()}}))
    for rel in ('protocol/PROTOCOL_FREEZE.json', 'environment/ENVIRONMENT_RECORD.json', 'audit/FIREWALL_VALIDATION.json',
                'audit/PROTECTED_FILES_BEFORE.json', 'logs/firewall_selftest_access.jsonl'):
        recs.append(entry(run / rel, run, 'timestamped_run_record'))

    # completeness checks (facts only)
    st = {r['path']: r for r in recs}
    lr = {Path(r['path']).name: r for r in recs if r['kind'] == 'launch_record'}
    full_log_text = (root / 'launch/full_r1.log').read_text()
    checks['full_run_start_end_exit_present'] = all(k in lr for k in ('full_r1.start', 'full_r1.end', 'full_r1.exit'))
    checks['full_run_exit_code'] = lr.get('full_r1.exit', {}).get('exit_code')
    checks['full_run_log_reaches_figures_done'] = 'figures_done' in full_log_text
    ev = st['logs/phase3_log.jsonl']['event_counts']
    done_stages = sorted({k.split(':')[0] for k in ev if k.endswith(':done')})
    checks['stage_records'] = {k: v.get('status') for k, v in stages.items()}
    checks['all_stage_records_completed'] = all(v.get('status') == 'COMPLETED' for v in stages.values())
    checks['stages_with_done_event_in_run_log'] = done_stages
    checks['stage_records_without_done_event'] = sorted(set(stages) - set(done_stages))
    checks['smoke_launches'] = {n: lr[n].get('exit_code') for n in lr if n.endswith('.exit') and n.startswith('smoke')}
    checks['smoke_attempt_logs_without_exit_file'] = sorted(n for n in lr if n.startswith('smoke_r1.attempt'))
    checks['all_copies_byte_identical'] = all(r.get('copy_byte_identical', True) for r in recs)
    checks['run_log_out_of_order_ts'] = st['logs/phase3_log.jsonl']['out_of_order_ts']
    checks['not_logged_by_any_host_record'] = [
        'independent_audit.py invocations (they write only their result files, no event log)',
        'rsync/scp transfers and git operations (local workstation; see session-transcript reconstruction)',
        'interactive inspection commands run over ssh (see session-transcript reconstruction)']
    manifest = {'label': 'POST_TEST_EXPLORATORY_TRAIN_ONLY', 'record_type': 'ORIGINAL_RECORDS_INVENTORY',
                'note': 'Inventory of records written DURING execution. Nothing here is reconstructed. Copies of records that live '
                        'outside the run root are byte-identical (copy_byte_identical) and keep their original mtimes.',
                'generated_utc': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ'),
                'records': recs, 'completeness_checks': checks}
    (out / 'ORIGINAL_RECORDS_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(checks, indent=1)[:3000])


if __name__ == '__main__':
    main()
