#!/usr/bin/env python
"""Build the Phase 3A/B reports, T24-T26, claims, registry, environment lock and reproducibility record.

Every number in the prose is a token [[claim_id]] resolved from a declared table cell (report_src/claims.yaml), so the
independent auditor can re-derive each one. Unknown tokens abort the build.
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from p3 import common as C  # noqa: E402
from p3 import firewall as FW  # noqa: E402
from p3 import tables as TB  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
SRC = HERE / 'report_src'
TOKEN = re.compile(r'\[\[([A-Za-z0-9_.\-]+)\]\]')
REPORTS = {'report.md': 'GPAT_PHASE3_COMPLETE_REPORT.md', 'executive_summary.md': 'GPAT_PHASE3_EXECUTIVE_SUMMARY.md',
           'decision_matrix.md': 'GPAT_PHASE3_DECISION_MATRIX.md', 'executive_summary_vi.md': 'GPAT_PHASE3_EXECUTIVE_SUMMARY_VI.md'}


def load_table(run, rel):
    p = run / rel
    return pd.read_csv(p) if p.suffix == '.csv' else pd.read_parquet(p)


def resolve_claims(run, spec):
    out, cache = {}, {}
    for c in spec:
        df = cache.setdefault(c['table'], load_table(run, c['table']))
        sel = df
        for k, v in c.get('where', {}).items():
            sel = sel[sel[k].astype(str) == str(v)]
        agg = c.get('agg')
        if agg in ('mean', 'max', 'min', 'sum', 'count'):
            val = float(getattr(sel[c['column']], agg)()) if agg != 'count' else float(len(sel))
        else:
            if len(sel) != 1:
                raise SystemExit(f'claim {c["id"]}: selector matched {len(sel)} rows in {c["table"]} {c.get("where")}')
            val = float(sel[c['column']].iloc[0])
        scale = c.get('scale', 1.0)
        shown = val * scale
        text = c.get('fmt', '{:.3f}').format(shown)
        out[c['id']] = {'id': c['id'], 'table': c['table'], 'where': c.get('where', {}), 'column': c['column'], 'agg': agg,
                        'scale': scale, 'value': val, 'text': text}
    return out


def substitute(text, claims, used, doc):
    def rep(m):
        k = m.group(1)
        if k not in claims:
            raise SystemExit(f'{doc}: unknown claim token [[{k}]]')
        used.add(k)
        return claims[k]['text']
    return TOKEN.sub(rep, text)


def stage_records(run):
    return {p.stem: json.loads(p.read_text()) for p in sorted((run / 'logs/stages').glob('*.json'))}


EXPERIMENT_STAGES = {'P3-A': ['preflight', 'allowlist', 'firewall'], 'P3.01': ['math'], 'P3.02': ['features', 'freq'], 'P3.03': ['attack'],
                     'P3.04': ['probes'], 'P3.05': ['wavelets'], 'P3.06': ['wavelets'], 'P3.08': ['approx'], 'P3.09': ['approx'],
                     'P3.10': ['numerical']}
EXPERIMENT_OUTPUTS = {'P3-A': ['manifests/TRAIN_ALLOWLIST.parquet', 'audit/FIREWALL_VALIDATION.json'],
                      'P3.01': ['mathematical/P3_01_checks.csv'],
                      'P3.02': ['frequency/image_features.parquet', 'frequency/video_features.parquet', 'tables/T05_datasetwise_frequency_statistics.csv'],
                      'P3.03': ['frequency/effects_P303_macro_raw.csv', 'tables/T06_attackwise_frequency_statistics.csv'],
                      'P3.04': ['probes/T10_subband_probe_results.csv', 'probes/fold_assignments.parquet'],
                      'P3.05': ['wavelet/T13_basis_properties.csv', 'tables/T14_wavelet_basis_comparison.csv'],
                      'P3.06': ['wavelet/projection_error_library.csv', 'tables/T15_decomposition_level_comparison.csv'],
                      'P3.08': ['approximation/coefficient_domain.parquet', 'tables/T18_artifact_approximation_error.csv'],
                      'P3.09': ['tables/T19_gamma_sensitivity.csv', 'tables/T20_residual_budget_sensitivity.csv'],
                      'P3.10': ['numerical/export_stages.parquet', 'tables/T21_numerical_precision.csv', 'tables/T22_export_LL_drift.csv']}


def experiment_registry(run, protocol, extra, additional=None):
    st = stage_records(run)
    exps = []
    for eid, meta in protocol['experiments'].items():
        stages = EXPERIMENT_STAGES[eid]
        outs = EXPERIMENT_OUTPUTS[eid]
        missing = [o for o in outs if not (run / o).exists()]
        stat = [st.get(s, {}).get('status') for s in stages]
        status = 'COMPLETED' if all(s == 'COMPLETED' for s in stat) and not missing else 'PARTIAL' if any(s == 'COMPLETED' for s in stat) else 'BLOCKED'
        e = {'id': eid, 'title': meta['title'], 'mandatory': meta.get('mandatory', True), 'status': status, 'stages': stages,
             'stage_wall_s': {s: st.get(s, {}).get('wall_s') for s in stages}, 'outputs': outs, 'missing_outputs': missing,
             'protocol_sha256': {s: st.get(s, {}).get('protocol_sha256') for s in stages}}
        e.update(extra.get(eid, {}))
        if status != 'COMPLETED' and 'reason' not in e:
            e['reason'] = f'stage status {stat}, missing {missing}'
        exps.append(e)
    if additional is not None:      # v1.1+: declared in report_src/content.yaml (registry_additional)
        for e in additional:
            exps.append({**e, 'stages': [], 'outputs': []})
        return exps
    exps.append({'id': 'P3.07', 'title': '(not defined in the Phase 3A/B brief; numbering gap kept as given)', 'mandatory': False,
                 'status': 'NOT_APPLICABLE', 'reason': 'The owner brief numbers experiments P3.01-P3.06 and P3.08-P3.10; there is no P3.07.',
                 'stages': [], 'outputs': []})
    exps.append({'id': 'P3.08-REAL', 'title': 'Real paired spoof residual approximation (optional)', 'mandatory': False, 'status': 'NOT_APPLICABLE',
                 'reason': 'No verified pixel-aligned bona fide/spoof correspondence exists in TRAIN (spoof captures are re-acquisitions, '
                           'not registered to a live frame); a real residual cannot be defined without fabricating alignment.',
                 'stages': [], 'outputs': []})
    return exps


def environment_lock(run, repo_local):
    env = json.loads((run / 'environment/ENVIRONMENT_RECORD.json').read_text())
    env.pop('node', None)
    code = {p.relative_to(HERE).as_posix(): C.sha256_file(p) for p in sorted(HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts
            and p.suffix in ('.py', '.yaml', '.json', '.md') and 'report_src' not in p.parts}
    fr = json.loads((run / 'protocol/PROTOCOL_FREEZE.json').read_text())
    changed_after_freeze = sorted(k for k, v in fr['code_sha256_at_freeze'].items() if code.get(k) != v)
    added_after_freeze = sorted(k for k in code if k.endswith('.py') and k not in fr['code_sha256_at_freeze'])
    return {'label': C.LABEL, 'protocol_id': fr['protocol_id'], 'protocol_sha256': fr['protocol_sha256'], 'protocol_frozen_utc': fr['frozen_utc'],
            'environment_at_preflight': env, 'research_code_sha256_at_report_build': code,
            'code_changed_after_protocol_freeze': changed_after_freeze, 'code_added_after_protocol_freeze': added_after_freeze,
            'production_import': json.loads((run / 'environment/PRODUCTION_IMPORT.json').read_text())}


def write_tables_24_26(run, rq_rows, registry, limitations, out=None, sfx=''):
    out = out or run
    tdir = out / 'tables'
    tdir.mkdir(parents=True, exist_ok=True)
    t24 = pd.DataFrame(rq_rows)
    t25 = pd.DataFrame([{'experiment': e['id'], 'title': e['title'], 'mandatory': e['mandatory'], 'status': e['status'],
                         'stages': ';'.join(e['stages']), 'wall_s_total': sum(v or 0 for v in e.get('stage_wall_s', {}).values()),
                         'outputs': ';'.join(e['outputs']), 'reason_or_note': e.get('reason', e.get('note', ''))} for e in registry])
    t26 = pd.DataFrame(limitations)
    new = {'T24_research_hypothesis_evidence': t24, 'T25_experiment_completion_registry': t25, 'T26_limitations_and_blockers': t26}
    for k, v in new.items():
        C.atomic_write_df(tdir / f'{k}.csv', v)
    allt = {}
    for k in TB.DICTIONARY:
        allt[k] = pd.read_csv(tdir / f'{k}.csv') if (tdir / f'{k}.csv').exists() else pd.read_csv(run / 'tables' / f'{k}.csv')
    dic = TB.dictionary_rows(allt)
    C.atomic_write_df(tdir / 'TABLE_DICTIONARY.csv', dic)
    (out / 'reports').mkdir(parents=True, exist_ok=True)
    xlsx = out / f'reports/GPAT_PHASE3_VERIFIED_TABLES{sfx}.xlsx'
    tmp = Path(str(xlsx) + '.tmp.xlsx')
    with pd.ExcelWriter(tmp, engine='openpyxl') as xw:
        pd.DataFrame([{'table': k, 'meaning': TB.DICTIONARY[k][0], 'source_experiment': TB.DICTIONARY[k][3], 'rows': len(v),
                       'csv_sha256': C.sha256_file(tdir / f'{k}.csv' if (tdir / f'{k}.csv').exists() else run / 'tables' / f'{k}.csv'),
                       'csv_path': (tdir / f'{k}.csv' if (tdir / f'{k}.csv').exists() else run / 'tables' / f'{k}.csv').relative_to(run).as_posix(),
                       'status_label': C.LABEL} for k, v in allt.items()]).to_excel(xw, sheet_name='INDEX', index=False)
        for k, v in allt.items():
            v.head(1_000_000).to_excel(xw, sheet_name=k[:31], index=False)
        dic.to_excel(xw, sheet_name='DICTIONARY', index=False)
    tmp.replace(xlsx)


CSS = """@page{size:A4;margin:16mm}body{font-family:Georgia,'Times New Roman',serif;max-width:1050px;margin:2em auto;padding:0 1.2em;color:#1d1d1d;line-height:1.5}
h1,h2,h3,h4{font-family:'Helvetica Neue',Arial,sans-serif;color:#111}h2{border-bottom:1px solid #ccc;padding-bottom:.2em;margin-top:2.2em}
table{border-collapse:collapse;font-size:.82em;margin:1em 0;display:block;overflow-x:auto}th,td{border:1px solid #d0d0d0;padding:3px 6px;vertical-align:top}
th{background:#f2f2f2}code{background:#f5f5f5;padding:0 3px;font-size:.9em}pre{background:#f7f7f7;padding:.6em;overflow-x:auto;font-size:.85em}
img{max-width:100%;border:1px solid #eee}figure{margin:1.2em 0}figcaption{font-size:.85em;color:#444}
.label{display:inline-block;background:#fff3cd;border:1px solid #e0c97a;padding:2px 8px;font-family:Arial;font-size:.85em}"""


def md_to_html(md_text, run, title, embed=True):
    import pypandoc
    restricted = {e['png'] for e in json.loads((run / 'figures/FIGURE_REGISTRY.json').read_text())['figures']
                  if e.get('status') == 'AVAILABLE' and e.get('contains_face_imagery')}

    def img(m):
        alt, src = m.group(1), m.group(2)
        name = Path(src).name
        if name in restricted:
            return (f'*[{alt}: figure contains TRAIN face imagery; kept out of the portable HTML and out of git — '
                    f'see figures/{name} on the authorised research host]*')
        if embed and (run / 'figures' / name).exists():
            b64 = base64.b64encode((run / 'figures' / name).read_bytes()).decode()
            return f'![{alt}](data:image/png;base64,{b64})'
        return m.group(0)
    md2 = re.sub(r'!\[([^\]]*)\]\(([^)]+\.png)\)', img, md_text)
    body = pypandoc.convert_text(md2, 'html', format='gfm', extra_args=['--wrap=none'])
    return f'<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8"><title>{title}</title><style>{CSS}</style></head><body>\n{body}\n</body></html>\n'


def pip_freeze():
    r = subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True)
    return sorted(l for l in r.stdout.splitlines() if l and not l.startswith('#'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--repo-root', required=True)
    ap.add_argument('--docx', action='store_true')
    ap.add_argument('--pdf', action='store_true')
    ap.add_argument('--doc-version', default='v1.0',
                    help='v1.0 = original build into the run root; any later version writes ONLY under corrections/<version>/ '
                         '(v1.0 files are never rewritten)')
    a = ap.parse_args()
    run = Path(a.run_root)
    ver = a.doc_version
    legacy = ver == 'v1.0'
    out = run if legacy else run / 'corrections' / ver
    sfx = '' if legacy else f'_{ver}'
    for d in ('audit', 'reports', 'tables', 'logs'):
        (out / d).mkdir(parents=True, exist_ok=True)
    log = C.Log(run / 'logs/phase3_log.jsonl' if legacy else out / 'logs/build_log.jsonl', f'build_report_{ver}')
    protocol = yaml.safe_load((run / 'protocol/protocol_v1.yaml').read_text())
    content = yaml.safe_load((SRC / 'content.yaml').read_text())
    if legacy:
        # access logs written after the runner's merge (F02 representative reads) are appended once, idempotently
        merged_marker = run / 'logs/.figures_access_merged'
        part = run / 'logs/access_parts/figures_reps.jsonl'
        if part.exists() and not merged_marker.exists():
            n = FW.merge_access_logs([part], run / 'audit/DATA_ACCESS_LOG.jsonl')
            merged_marker.write_text(str(n))
            log('figures_access_merged', records=n)
    registry = experiment_registry(run, protocol, content.get('registry_notes', {}), None if legacy else content.get('registry_additional'))
    C.atomic_write_json(out / 'audit/EXPERIMENT_REGISTRY.json', {'label': C.LABEL, 'doc_version': ver, 'experiments': registry, 'generated_utc': C.utc_now()})
    if legacy:
        st = stage_records(run)
        C.atomic_write_df(run / 'audit/STAGE_TIMINGS.csv', pd.DataFrame([{'stage': k, 'status': v.get('status'), 'wall_s': v.get('wall_s'),
                                                                          'cpu_s': v.get('cpu_s'), 'finished_utc': v.get('finished_utc')} for k, v in st.items()]))
    claims = resolve_claims(run, yaml.safe_load((SRC / 'claims.yaml').read_text()))
    used = set()
    rq_rows = [{**{k: substitute(str(v), claims, used, 'T24') for k, v in r.items()}} for r in content['rq']]
    lim = [{k: substitute(str(v), claims, used, 'T26') for k, v in r.items()} for r in content['limitations']]
    write_tables_24_26(run, rq_rows, registry, lim, out, sfx)
    lock = environment_lock(run, a.repo_root)
    if not legacy:
        # environment-lock verification: the preflight freeze vs the live venv now
        pre = sorted(json.loads((run / 'environment/ENVIRONMENT_RECORD.json').read_text())['pip_freeze'])
        now = pip_freeze()
        name = lambda l: re.split(r'==| @ ', l)[0].lower()  # noqa: E731
        pre_n, now_n = {name(l): l for l in pre}, {name(l): l for l in now}
        lock['doc_version'] = ver
        lock['v1_0_lock_sha256'] = C.sha256_file(run / 'audit/ENVIRONMENT_LOCK.json')
        lock['venv_pip_freeze_now'] = now
        lock['post_preflight_package_delta'] = {
            'added': sorted(now_n[k] for k in now_n.keys() - pre_n.keys()),
            'removed': sorted(pre_n[k] for k in pre_n.keys() - now_n.keys()),
            'version_changed': sorted(f'{pre_n[k]} -> {now_n[k]}' for k in pre_n.keys() & now_n.keys() if pre_n[k] != now_n[k])}
        dlt = lock['post_preflight_package_delta']
        # every package present at preflight (i.e. everything the computed stages could import) is unchanged; only additions allowed
        lock['preflight_packages_unchanged'] = not dlt['removed'] and not dlt['version_changed']
        cfg = Path(sys.prefix) / 'pyvenv.cfg'
        lock['venv_config'] = dict(l.split(' = ', 1) for l in cfg.read_text().splitlines() if ' = ' in l) if cfg.exists() else None
        lock['hermetic'] = not (lock['venv_config'] or {}).get('include-system-site-packages', 'false').lower() == 'true'
        lock['verified_utc'] = C.utc_now()
    C.atomic_write_json(out / 'audit/ENVIRONMENT_LOCK.json', lock)
    (out / 'audit/REPRODUCIBILITY_COMMANDS.md').write_text((SRC / 'reproducibility.md').read_text().replace('{{RUN_ID}}', run.name)
                                                          .replace('{{PROTOCOL_SHA}}', lock['protocol_sha256']))
    names = {}
    docs = dict(REPORTS) if legacy else {**REPORTS, 'correction_notice.md': 'CORRECTION_NOTICE.md'}
    for src, dst in docs.items():
        txt = substitute((SRC / src).read_text(), claims, used, src)
        if not legacy:
            txt = txt.replace('](../figures/', '](../../../figures/')
        names[src] = dst.replace('.md', f'{sfx}.md')
        (out / 'reports' / names[src]).write_text(txt)
    unused = sorted(set(claims) - used)
    C.atomic_write_json(out / f'reports/claims{sfx}.json', [claims[k] for k in sorted(used)])
    base = out / 'reports' / names['report.md'].replace('.md', '')
    rep = (out / 'reports' / names['report.md']).read_text()
    html = Path(str(base) + '.html')
    html.write_text(md_to_html(rep, run, f'GPAT Phase 3A+3B Complete Report {ver}'))
    if a.docx:
        try:
            import pypandoc
            md_local = re.sub(r'\]\((?:\.\./)*figures/', '](' + str(run / 'figures') + '/', rep)
            restricted = [e['png'] for e in json.loads((run / 'figures/FIGURE_REGISTRY.json').read_text())['figures'] if e.get('contains_face_imagery')]
            for r_ in restricted:
                md_local = re.sub(r'!\[[^\]]*\]\([^)]*' + re.escape(r_) + r'\)', '*[face-imagery figure omitted from the portable document]*', md_local)
            pypandoc.convert_text(md_local, 'docx', format='gfm', outputfile=str(base) + '.docx')
            log('docx_done')
        except Exception as e:  # noqa: BLE001
            log('docx_failed', error=repr(e))
    if a.pdf:
        try:
            import weasyprint
            pdf = Path(str(base) + '.pdf')
            weasyprint.HTML(str(html)).write_pdf(str(pdf))
            from pypdf import PdfReader
            rd = PdfReader(str(pdf))
            txt = ''.join(pg.extract_text() or '' for pg in rd.pages)
            ok = 'Chapter 18' in txt and 'POST_TEST_EXPLORATORY_TRAIN_ONLY' in txt
            log('pdf_done', pages=len(rd.pages), text_check=ok)
            if not ok:
                pdf.unlink()
                log('pdf_removed_failed_validation')
        except Exception as e:  # noqa: BLE001
            log('pdf_failed', error=repr(e))
    log('report_done', claims=len(used), unused_claims=unused)
    print('claims used', len(used), 'unused', unused)


if __name__ == '__main__':
    main()
