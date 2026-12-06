#!/usr/bin/env python
"""Phase 3A/B closure audit (documentation correction v1.1, records, environment lock, evidence, synchronisation).

Independent: imports NOTHING from the research package (p3). It never rewrites any v1.0 file; all outputs go to
corrections/<ver>/audit/.
  --mode host  : protected files, historical outputs, environment lock vs the live venv, then (optionally) writes the v1.1
                 evidence manifest, then all document checks.
  --mode local : protected paths vs git on the workstation, evidence and sync manifests re-verified, all document checks.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROTECTED_GLOBS = ['methods/gpat/*.py', 'configs/frozen/*.yaml', 'configs/methods/*.yaml', 'configs/amendments/gpat_*.yaml',
                   'manifests/*.parquet', 'manifests/*.json', 'frozen_config_snapshot/**/*']
RESTRICTED_PREFIXES = ('figures/F02', 'figures/data/F02', 'logs/access_parts/')
DOCS = ['GPAT_PHASE3_COMPLETE_REPORT', 'GPAT_PHASE3_EXECUTIVE_SUMMARY', 'GPAT_PHASE3_EXECUTIVE_SUMMARY_VI', 'GPAT_PHASE3_DECISION_MATRIX']
WORKING_Q_OLD = r'\bH[1-7]\s*\((frequency locality|HF locality|LL as identity|budget adequacy|gamma ablation meaning|Haar suitability|export safety|cross-domain stability)'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


class Audit:
    def __init__(self):
        self.results = []

    def check(self, cid, title, ok, evidence):
        self.results.append({'id': cid, 'title': title, 'status': 'PASS' if ok else 'FAIL', 'evidence': evidence})
        print(f'{cid} {"PASS" if ok else "FAIL"} {title}: {str(evidence)[:220]}', flush=True)


def verify_manifest(run, manifest, mode, skip=()):
    bad, absent_restricted, n = [], 0, 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        h, p = line.split('  ', 1)
        if p in skip:
            continue
        n += 1
        f = run / p
        if not f.exists():
            if mode == 'local' and p.startswith(RESTRICTED_PREFIXES):
                absent_restricted += 1
                continue
            bad.append(f'missing {p}')
        elif sha(f) != h:
            bad.append(f'hash {p}')
    return n, bad, absent_restricted


def evidence_files(run, out):
    rows = []
    closure_audit_dir = out.relative_to(run).as_posix() + '/audit/'
    for p in sorted(run.rglob('*')):
        if not p.is_file() or 'access_parts' in p.parts or p.name.startswith('.'):
            continue
        rel = p.relative_to(run).as_posix()
        if rel.startswith('audit/PHASE3_INDEPENDENT_AUDIT_LOCAL'):
            continue                                   # workstation-only result files
        if rel.startswith(closure_audit_dir) and (p.name.startswith(('PHASE3_CLOSURE_AUDIT', 'EVIDENCE_SHA256', 'SYNC_SHA256')) or '/attempts/' in rel):
            continue
        rows.append(f'{sha(p)}  {rel}')
    return rows


def historical_listing(runtime_root):
    import os
    rows = []
    for top in ('runs', 'qualification'):
        for dp, dn, fn in os.walk(Path(runtime_root) / top):
            dn.sort()
            for f in sorted(fn):
                p = Path(dp) / f
                try:
                    st = p.lstat()
                except FileNotFoundError:
                    continue
                rows.append(f'{p.relative_to(runtime_root).as_posix()}\t{st.st_size}\t{st.st_mtime_ns}')
    return rows


def read_xlsx_sheet(path, sheet):
    """Read one sheet; falls back to a stdlib (zip + XML) reader when openpyxl is not installed."""
    try:
        return pd.read_excel(path, sheet_name=sheet)
    except ImportError:
        import zipfile
        import xml.etree.ElementTree as ET
        ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
              'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
        z = zipfile.ZipFile(path)
        wb = ET.fromstring(z.read('xl/workbook.xml'))
        rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        rid = next(e.get('{%s}id' % ns['r']) for e in wb.find('m:sheets', ns) if e.get('name') == sheet)
        target = next(e.get('Target') for e in rels if e.get('Id') == rid).lstrip('/')
        target = target if target.startswith('xl/') else 'xl/' + target
        ss = [''.join(t.text or '' for t in si.iter('{%s}t' % ns['m'])) for si in ET.fromstring(z.read('xl/sharedStrings.xml'))] \
            if 'xl/sharedStrings.xml' in z.namelist() else []
        rows = []
        for row in ET.fromstring(z.read(target)).find('m:sheetData', ns):
            vals = {}
            for c in row:
                col = re.match(r'[A-Z]+', c.get('r')).group(0)
                v = c.find('m:v', ns)
                t = c.get('t')
                if t == 'inlineStr':
                    val = ''.join(x.text or '' for x in c.iter('{%s}t' % ns['m']))
                elif v is None:
                    val = None
                elif t == 's':
                    val = ss[int(v.text)]
                else:
                    val = v.text
                vals[col] = val
            rows.append(vals)
        cols = sorted({k for r in rows for k in r}, key=lambda k: (len(k), k))
        hdr = [rows[0].get(k) for k in cols]
        return pd.DataFrame([[r.get(k) for k in cols] for r in rows[1:]], columns=hdr)


def recompute_claim(run, c):
    df = pd.read_csv(run / c['table']) if c['table'].endswith('.csv') else pd.read_parquet(run / c['table'])
    sel = df
    for k, v in c['where'].items():
        sel = sel[sel[k].astype(str) == str(v)]
    agg = c.get('agg')
    if agg in ('mean', 'max', 'min', 'sum'):
        return float(getattr(sel[c['column']], agg)())
    if agg == 'count':
        return float(len(sel))
    if len(sel) != 1:
        return None
    return float(sel[c['column']].iloc[0])


def host_checks(run, out, repo, runtime_root, A):
    before = json.loads((run / 'audit/PROTECTED_FILES_BEFORE.json').read_text())
    now = {}
    for g in PROTECTED_GLOBS:
        for p in sorted(repo.glob(g)):
            if p.is_file():
                now[p.relative_to(repo).as_posix()] = sha(p)
    changed = sorted(k for k in set(before['sha256']) | set(now) if before['sha256'].get(k) != now.get(k))
    porcelain = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=no'], capture_output=True, text=True).stdout.strip()
    exp = json.loads((Path(__file__).resolve().parents[1] / 'configs/expected_production_hashes.json').read_text())
    mism = {f: h for f, h in exp['files'].items() if sha(repo / f) != h}
    (out / 'audit/PROTECTED_FILES_CLOSURE.json').write_text(json.dumps({'utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'n_files': len(now),
                                                                        'changed_vs_preflight': changed, 'git_porcelain': porcelain,
                                                                        'expected_hash_mismatch': mism, 'sha256': now}, indent=1) + '\n')
    A.check('K02', 'Protected production / frozen config / manifest files unchanged since preflight; GPAT modules equal the pre-TEST boundary hashes',
            not changed and not porcelain and not mism, {'n_files': len(now), 'changed': changed, 'git_porcelain': porcelain, 'mismatch': mism})
    rows = historical_listing(runtime_root)
    (out / 'audit/HISTORICAL_OUTPUTS_STAT_CLOSURE.tsv').write_text('\n'.join(rows) + '\n')
    bef = (run / 'audit/HISTORICAL_OUTPUTS_STAT_BEFORE.tsv').read_text().splitlines()
    diff = sorted(set(bef) ^ set(rows))
    A.check('K03', 'Historical runtime outputs (runs/, qualification/) unchanged since before the Phase 3 run (path/size/mtime)', not diff,
            {'n_files': len(rows), 'differences': diff[:10]})
    # K10 environment lock vs live venv
    lock = json.loads((out / 'audit/ENVIRONMENT_LOCK.json').read_text())
    pre = sorted(json.loads((run / 'environment/ENVIRONMENT_RECORD.json').read_text())['pip_freeze'])
    live = sorted(l for l in subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout.splitlines()
                  if l and not l.startswith('#'))
    nm = lambda l: re.split(r'==| @ ', l)[0].lower()  # noqa: E731
    pn, ln = {nm(l): l for l in pre}, {nm(l): l for l in live}
    delta = {'added': sorted(ln[k] for k in ln.keys() - pn.keys()), 'removed': sorted(pn[k] for k in pn.keys() - ln.keys()),
             'version_changed': sorted(f'{pn[k]} -> {ln[k]}' for k in pn.keys() & ln.keys() if pn[k] != ln[k])}
    v10 = json.loads((run / 'audit/ENVIRONMENT_LOCK.json').read_text())
    cfg = Path(sys.prefix) / 'pyvenv.cfg'
    sysp = 'include-system-site-packages = true' in cfg.read_text() if cfg.exists() else None
    ok = (lock.get('venv_pip_freeze_now') == live and lock.get('post_preflight_package_delta') == delta
          and v10['environment_at_preflight']['pip_freeze'] == json.loads((run / 'environment/ENVIRONMENT_RECORD.json').read_text())['pip_freeze']
          and lock.get('v1_0_lock_sha256') == sha(run / 'audit/ENVIRONMENT_LOCK.json') and lock.get('hermetic') == (not sysp)
          and lock.get('preflight_packages_unchanged') == (not delta['removed'] and not delta['version_changed']))
    A.check('K10', 'Environment lock verified: v1.0 lock = preflight record; v1.1 lock matches the live venv freeze, the recomputed '
            'post-preflight delta and the venv configuration (non-hermetic disclosed)', ok,
            {'live_packages': len(live), 'delta': delta, 'preflight_packages_unchanged': not delta['removed'] and not delta['version_changed'],
             'include_system_site_packages': sysp})
    # K11 host part: copies of original records byte-identical to the originals still on the host
    man = json.loads((out / 'closure/ORIGINAL_RECORDS_MANIFEST.json').read_text())
    cp = [r for r in man['records'] if r.get('copied_from_host_path')]
    bad = [r['path'] for r in cp if not Path(r['copied_from_host_path']).exists() or sha(r['copied_from_host_path']) != r['sha256']]
    A.check('K11h', 'Original records copied from outside the run root are byte-identical to the originals on the host', not bad and len(cp) > 10,
            {'n_copied': len(cp), 'mismatch': bad})


def local_checks(run, repo, A):
    diff = subprocess.run(['git', '-C', str(repo), 'status', '--porcelain', '--', 'methods/gpat', 'configs/frozen', 'configs/methods',
                           'configs/amendments', 'manifests', 'frozen_config_snapshot'], capture_output=True, text=True).stdout.strip()
    exp = json.loads((repo / 'research/gpat_phase3/configs/expected_production_hashes.json').read_text())
    mism = {f: h for f, h in exp['files'].items() if sha(repo / f) != h}
    A.check('K02', 'Workstation: protected paths unmodified in git; GPAT modules equal the pre-TEST boundary hashes', not diff and not mism,
            {'porcelain': diff, 'mismatch': mism})


def doc_checks(run, out, ver, repo, A, mode):
    sfx = f'_{ver}'
    # K01 v1.0 preserved
    n, bad, absent = verify_manifest(run, run / 'audit/EVIDENCE_SHA256.txt', mode)
    v10_docs = [f'reports/{d}.md' for d in DOCS] + ['reports/claims.json', 'tables/T24_research_hypothesis_evidence.csv',
                                                    'tables/T25_experiment_completion_registry.csv', 'audit/EXPERIMENT_REGISTRY.json']
    listed = {l.split('  ', 1)[1] for l in (run / 'audit/EVIDENCE_SHA256.txt').read_text().splitlines() if l}
    A.check('K01', 'v1.0 preserved: every v1.0 evidence entry (incl. v1.0 reports, T24-T26, registry, lock) still verifies byte-identical', not bad
            and all(d in listed for d in v10_docs), {'entries_verified': n, 'problems': bad[:10], 'restricted_not_synced_by_policy': absent})
    # K04 no data access during closure
    copies = {r['path'] for r in json.loads((out / 'closure/ORIGINAL_RECORDS_MANIFEST.json').read_text())['records'] if r.get('copied_from_host_path')}
    new_jsonl = [p.relative_to(run).as_posix() for p in out.rglob('*.jsonl') if p.relative_to(run).as_posix() not in copies]
    acc_ok = 'audit/DATA_ACCESS_LOG.jsonl' in listed and all(j.endswith('logs/build_log.jsonl') for j in new_jsonl)
    A.check('K04', 'No image/data access during closure: DATA_ACCESS_LOG.jsonl unchanged since v1.0 (verified in K01); the only new JSONL under '
            'corrections/ is the report build log (other JSONL there are byte copies of pre-existing records)',
            acc_ok and not [b for b in bad if 'DATA_ACCESS_LOG' in b], {'new_jsonl_under_corrections': new_jsonl})
    # K05 tables
    tdir = out / 'tables'
    dic = pd.read_csv(tdir / 'TABLE_DICTIONARY.csv')
    prob = []
    for t in ('T24', 'T25', 'T26'):
        c = list(tdir.glob(f'{t}_*.csv'))
        if len(c) != 1:
            prob.append(f'{t}: {len(c)} files')
            continue
        df = pd.read_csv(c[0])
        if df.empty or set(dic[dic.table == c[0].stem].column) != set(df.columns):
            prob.append(f'{t}: empty or dictionary mismatch')
    if dic.table.nunique() != 26:
        prob.append(f'dictionary lists {dic.table.nunique()} tables')
    idx = read_xlsx_sheet(out / f'reports/GPAT_PHASE3_VERIFIED_TABLES{sfx}.xlsx', 'INDEX')
    for _, r in idx.iterrows():
        if sha(run / r.csv_path) != r.csv_sha256:
            prob.append(f'xlsx index hash {r.table}')
    if len(idx) != 26:
        prob.append(f'xlsx index rows {len(idx)}')
    A.check('K05', 'v1.1 tables: T24-T26 present and dictionary-consistent; dictionary covers 26 tables; XLSX index hashes match the CSVs '
            '(T01-T23 unchanged, verified in K01)', not prob, {'problems': prob})
    # K06 registry
    reg = {e['id']: e for e in json.loads((out / 'audit/EXPERIMENT_REGISTRY.json').read_text())['experiments']}
    reg10 = {e['id']: e for e in json.loads((run / 'audit/EXPERIMENT_REGISTRY.json').read_text())['experiments']}
    stages = {p.stem: json.loads(p.read_text())['status'] for p in (run / 'logs/stages').glob('*.json')}
    rp = []
    for k in ('P3.07', 'P3.11'):
        if reg.get(k, {}).get('status') != 'DEFERRED_TO_PHASE3C' or not reg.get(k, {}).get('reason'):
            rp.append(f'{k}: {reg.get(k, {}).get("status")}')
    r8 = reg.get('P3.08-REAL', {})
    if r8.get('status') != 'UNSUPPORTED' or 'registered' not in r8.get('reason', '').lower():
        rp.append(f'P3.08-REAL: {r8.get("status")}')
    for k, e in reg10.items():
        if e['status'] == 'COMPLETED' and reg.get(k, {}).get('status') != 'COMPLETED':
            rp.append(f'{k}: completed in v1.0 but {reg.get(k, {}).get("status")} in v1.1')
        for st in e.get('stages', []):
            if e['status'] == 'COMPLETED' and stages.get(st) != 'COMPLETED':
                rp.append(f'{k}: stage {st} {stages.get(st)}')
    t25 = pd.read_csv(next(tdir.glob('T25_*.csv')))
    if dict(zip(t25.experiment, t25.status)) != {k: e['status'] for k, e in reg.items()}:
        rp.append('T25 differs from registry')
    A.check('K06', 'v1.1 registry: P3.07/P3.11 DEFERRED_TO_PHASE3C with reason; P3.08-REAL UNSUPPORTED (no registered ground truth); '
            'all v1.0-completed experiments still COMPLETED with COMPLETED stage records; T25 = registry', not rp,
            {'problems': rp, 'statuses': {k: e['status'] for k, e in reg.items()}})
    # K07 claims
    claims = json.loads((out / f'reports/claims{sfx}.json').read_text())
    rep = (out / f'reports/GPAT_PHASE3_COMPLETE_REPORT{sfx}.md').read_text()
    cp = []
    for c in claims:
        v = recompute_claim(run, c)
        if v is None or not np.isclose(v, c['value'], rtol=1e-9, atol=1e-12, equal_nan=True):
            cp.append(f'{c["id"]}: {c["value"]} vs {v}')
        if c['text'] not in rep:
            all_docs = ''.join((out / 'reports' / f'{d}{sfx}.md').read_text() for d in DOCS[1:])
            all_docs += (out / f'reports/CORRECTION_NOTICE{sfx}.md').read_text()
            all_docs += ''.join(p.read_text() for p in (out / 'tables').glob('T2[46]_*.csv'))
            if c['text'] not in all_docs:
                cp.append(f'{c["id"]}: text not in any v1.1 document')
    v10claims = {c['id']: c['value'] for c in json.loads((run / 'reports/claims.json').read_text())}
    changed_vals = [c['id'] for c in claims if c['id'] in v10claims and not np.isclose(c['value'], v10claims[c['id']], rtol=0, atol=0, equal_nan=True)]
    A.check('K07', 'Every v1.1 claim re-derives from its source table and appears in a v1.1 document; no claim value differs from v1.0',
            not cp and not changed_vals and len(claims) >= 30, {'n_claims': len(claims), 'problems': cp[:10], 'values_changed_vs_v1_0': changed_vals})
    # K08 terminology corrections
    texts = {d: (out / 'reports' / f'{d}{sfx}.md').read_text() for d in DOCS}
    t24 = pd.read_csv(next(tdir.glob('T24_*.csv'))).to_csv(index=False)
    t26 = pd.read_csv(next(tdir.glob('T26_*.csv'))).to_csv(index=False)
    corpus = {**texts, 'T24': t24, 'T26': t26}
    issues = []
    for n, t in corpus.items():
        for m in re.finditer(WORKING_Q_OLD, t):
            issues.append(f'C1 {n}: "{m.group(0)}"')
    spec = (repo / 'docs/spec/spec_extracted_text.txt').read_text()
    h1 = re.search(r'H1 — Target preservation: (.+?)\n', spec).group(1).strip()
    if h1.replace('“', '"').replace('”', '"') not in texts['GPAT_PHASE3_COMPLETE_REPORT'].replace('“', '"').replace('”', '"'):
        issues.append('C1: frozen H1 text not quoted in report')
    for n in ('GPAT_PHASE3_COMPLETE_REPORT',):
        for k in ('P3.07', 'P3.11'):
            if not re.search(re.escape(k) + r'[^\n]{0,120}DEFERRED_TO_PHASE3C|DEFERRED_TO_PHASE3C[^\n]{0,60}' + re.escape(k), texts[n]):
                issues.append(f'C2 {n}: {k} not marked DEFERRED_TO_PHASE3C')
        if not re.search(r'P3\.08-REAL[^\n]{0,80}(unsupported|UNSUPPORTED)', texts[n]):
            issues.append('C3: P3.08-REAL not stated as unsupported')
    lib = next(c['text'] for c in claims if c['id'] == 'lib_ll_mean')
    scope_re = re.compile(r'synthetic|designed|tổng hợp|thiết kế', re.I)
    energy_re = re.compile(r'unreachable|energy|share|loses|excludes|năng lượng', re.I)
    for n, t in corpus.items():
        for line in t.splitlines():
            if lib in line and energy_re.search(line) and not scope_re.search(line):
                issues.append(f'C4 {n}: unqualified "{line[:110]}"')
    idhf = next(c['text'] for c in claims if c['id'] == 'id_hf')
    leak_re = re.compile(r'summary|hand-crafted|tóm tắt|thống kê', re.I)
    for n, t in corpus.items():
        for line in t.splitlines():
            if idhf in line and not leak_re.search(line):
                issues.append(f'C5 {n}: unqualified "{line[:90]}"')
    for n in ('GPAT_PHASE3_COMPLETE_REPORT', 'GPAT_PHASE3_EXECUTIVE_SUMMARY', 'GPAT_PHASE3_DECISION_MATRIX'):
        if not re.search(r'not (equivalent to|evidence of|a measurement of) leakage|not equivalent to learned-encoder leakage|is not learned', texts[n]):
            issues.append(f'C5 {n}: no explicit summary-vs-encoder leakage statement')
    A.check('K08', 'Terminology corrections C1-C5 applied in every v1.1 document and T24/T26 (frozen H1 quoted; no working question labelled as H1-H7; '
            'P3.07/P3.11 deferred; P3.08-REAL unsupported; 62.7% scoped to the synthetic library; summary-feature leakage distinguished '
            'from encoder leakage)', not issues, {'issues': issues[:15]})
    # K09 vocabulary, labels, notice coverage
    allt = '\n'.join(texts.values())
    pat = re.compile(r'(we (adopt|approve|recommend replacing)|is hereby (approved|adopted)|new production (gamma|alpha|wavelet)|replace (the )?production haar)', re.I)
    bad_phr = [m.group(0) for m in pat.finditer(allt)]
    recs = set(re.findall(r'\b(KEEP_FOR_FROZEN_REFERENCE|INVESTIGATE_FURTHER|CANDIDATE_FOR_SEPARATE_EXTENSION|INSUFFICIENT_EVIDENCE)\b', texts['GPAT_PHASE3_DECISION_MATRIX']))
    dm10 = (run / 'reports/GPAT_PHASE3_DECISION_MATRIX.md').read_text()
    recs_rows = lambda t: re.findall(r'\| (KEEP_FOR_FROZEN_REFERENCE|INVESTIGATE_FURTHER|CANDIDATE_FOR_SEPARATE_EXTENSION|INSUFFICIENT_EVIDENCE) \|', t)  # noqa: E731
    notice = (out / f'reports/CORRECTION_NOTICE{sfx}.md').read_text()
    cov = [f'C{i}' for i in range(1, 9) if f'### C{i} ' not in notice]
    lab = [d for d, t in texts.items() if 'POST_TEST_EXPLORATORY_TRAIN_ONLY' not in t or 'v1.1' not in t]
    A.check('K09', 'No approved-change language; decision-matrix recommendations unchanged from v1.0 and in the allowed vocabulary; every v1.1 '
            'document carries POST_TEST_EXPLORATORY_TRAIN_ONLY and its version; correction notice covers C1-C8',
            not bad_phr and recs and recs_rows(texts['GPAT_PHASE3_DECISION_MATRIX']) == recs_rows(dm10) and not cov and not lab,
            {'forbidden': bad_phr, 'recommendations': recs_rows(texts['GPAT_PHASE3_DECISION_MATRIX']), 'notice_missing': cov, 'unlabelled': lab})
    # K11 records
    cl = out / 'closure'
    man = json.loads((cl / 'ORIGINAL_RECORDS_MANIFEST.json').read_text())
    rb = [r['path'] for r in man['records'] if not (run / r['path']).exists() or sha(run / r['path']) != r['sha256']]
    rows = pd.read_csv(cl / 'RETROSPECTIVE_COMMAND_LOG.csv')
    diary = json.loads((cl / 'DIARY_COMPLETENESS_AUDIT.json').read_text())
    chron = (cl / 'RETROSPECTIVE_EXECUTION_CHRONOLOGY.md').read_text()
    ok = (not rb and not rows.source.isna().any() and (rows.source.astype(str).str.len() > 0).all() and diary['label'] == 'RETROSPECTIVE_RECONSTRUCTION'
          and 'RETROSPECTIVE_RECONSTRUCTION' in chron and len(diary['per_required_file_status']) == 8
          and diary['diary_files_maintained_during_execution'] == 0 and man['completeness_checks']['all_copies_byte_identical']
          and man['completeness_checks']['all_stage_records_completed'])
    A.check('K11', 'Execution records: original-record manifest re-verifies; reconstruction labelled RETROSPECTIVE_RECONSTRUCTION with a source on '
            'every row; diary gap disclosed (0 of 8 maintained, names unknown, none fabricated)', ok,
            {'original_records': len(man['records']), 'manifest_mismatch': rb[:5], 'reconstruction_rows': len(rows),
             'supplementary_prompt_found': diary['supplementary_prompt_found'], 'diary_files_maintained': diary['diary_files_maintained_during_execution'],
             'completeness_checks': {k: man['completeness_checks'][k] for k in ('full_run_exit_code', 'all_stage_records_completed', 'smoke_launches')}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--repo-root', required=True)
    ap.add_argument('--mode', choices=['host', 'local'], required=True)
    ap.add_argument('--doc-version', default='v1.1')
    ap.add_argument('--runtime-root', default=None)
    ap.add_argument('--write-evidence', action='store_true')
    a = ap.parse_args()
    run, repo = Path(a.run_root), Path(a.repo_root)
    out = run / 'corrections' / a.doc_version
    A = Audit()
    if a.mode == 'host':
        host_checks(run, out, repo, a.runtime_root, A)
    else:
        local_checks(run, repo, A)
    ev = out / f'audit/EVIDENCE_SHA256_{a.doc_version}.txt'
    if a.write_evidence:
        ev.write_text('\n'.join(evidence_files(run, out)) + '\n')
    doc_checks(run, out, a.doc_version, repo, A, a.mode)
    n, bad, absent = verify_manifest(run, ev, a.mode)
    A.check('K12', f'Evidence manifest {a.doc_version} (whole run root incl. corrections) re-verifies', not bad and n > 200,
            {'entries': n, 'problems': bad[:10], 'restricted_not_synced_by_policy': absent})
    if a.mode == 'local':
        sm = out / f'audit/SYNC_SHA256_{a.doc_version}.txt'
        n2, bad2, _ = verify_manifest(run, sm, 'host')
        A.check('K13', 'Synchronisation manifest re-verifies on the workstation (every synced file byte-identical to the host)', not bad2 and n2 > 200,
                {'entries': n2, 'problems': bad2[:10]})
    nf = sum(r['status'] == 'FAIL' for r in A.results)
    res = {'mode': a.mode, 'doc_version': a.doc_version, 'run_root': str(run), 'n_checks': len(A.results), 'n_fail': nf,
           'overall': 'PASS' if nf == 0 else 'FAIL', 'checks': A.results, 'auditor_sha256': sha(__file__),
           'utc': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}
    s = '' if a.mode == 'host' else '_LOCAL'
    prev = out / f'audit/PHASE3_CLOSURE_AUDIT{s}.json'
    if prev.exists() and json.loads(prev.read_text()).get('overall') == 'FAIL':   # preserve failure evidence before overwriting
        (out / 'audit/attempts').mkdir(exist_ok=True)
        old = json.loads(prev.read_text())
        prev.rename(out / f'audit/attempts/PHASE3_CLOSURE_AUDIT{s}_FAIL_{old.get("utc", "unknown").replace(":", "")}.json')
    (out / f'audit/PHASE3_CLOSURE_AUDIT{s}.json').write_text(json.dumps(res, indent=2, default=str) + '\n')
    md = [f'# GPAT Phase 3A/B closure audit {a.doc_version} ({a.mode})', '', f'Overall: **{res["overall"]}** ({len(A.results) - nf}/{len(A.results)})', '',
          '| ID | Check | Status | Evidence |', '|---|---|---|---|']
    md += [f'| {r["id"]} | {r["title"]} | {r["status"]} | {json.dumps(r["evidence"], default=str)[:350].replace("|", "/")} |' for r in A.results]
    (out / f'audit/PHASE3_CLOSURE_AUDIT{s}.md').write_text('\n'.join(md) + '\n')
    print(res['overall'], f'{len(A.results) - nf}/{len(A.results)}')
    raise SystemExit(0 if nf == 0 else 1)


if __name__ == '__main__':
    main()
