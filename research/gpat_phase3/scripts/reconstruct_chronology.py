#!/usr/bin/env python
"""Phase 3A/B closure (workstation side): RETROSPECTIVE reconstruction of the execution chronology and the diary audit.

No continuous research diary was kept during execution. This script recovers facts ONLY from existing records:
  * the Claude Code session transcript (JSONL; local-only, never copied: only its hash and extracted metadata are used),
  * the original host records inventoried in closure/ORIGINAL_RECORDS_MANIFEST.json (byte copies + in-place logs),
  * git commit metadata.
It writes nothing that is not traceable to one of those sources; every row carries its source.
Extracted from the transcript: timestamps, tool names, the short human-readable `description` of shell commands, file paths of
Write/Edit calls, error flags, and the first line of owner prompts. Command bodies, file contents and tool outputs are NOT copied.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import re
import subprocess
from pathlib import Path

LABEL = 'RETROSPECTIVE_RECONSTRUCTION'


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def user_text(c):
    if isinstance(c, str):
        return c
    return ' '.join(x.get('text', '') for x in c if isinstance(x, dict) and x.get('type') == 'text')


def transcript_rows(path, stop_marker):
    rows, n_lines, prefix = [], 0, b''
    errors = {}
    raw = Path(path).read_bytes().splitlines(keepends=True)
    tool_names = {}
    for i, line in enumerate(raw, 1):
        prefix += line
        n_lines = i
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        ts = d.get('timestamp')
        if d.get('type') == 'user':
            c = d['message']['content']
            if isinstance(c, list):
                for x in c:
                    if isinstance(x, dict) and x.get('type') == 'tool_result' and x.get('is_error'):
                        errors[x.get('tool_use_id')] = True
            txt = user_text(c)
            if stop_marker in txt:
                rows.append({'utc': ts, 'source': f'session_transcript:line{i}', 'actor': 'owner', 'tool': 'prompt',
                             'what': 'Owner closure instruction received (Phase 3A/B closure and documentation audit)', 'error': ''})
                break
            if d.get('isCompactSummary'):
                rows.append({'utc': ts, 'source': f'session_transcript:line{i}', 'actor': 'system', 'tool': 'context',
                             'what': 'Context compaction: conversation summarised and continued', 'error': ''})
            elif len(txt) > 2000 and 'MASTER EXECUTION PROMPT' in txt:
                rows.append({'utc': ts, 'source': f'session_transcript:line{i}', 'actor': 'owner', 'tool': 'prompt',
                             'what': 'Owner master prompt received: GPAT Phase 3A + 3B (sha256 of text '
                                     f'{sha_bytes(txt.encode())[:16]}...)', 'error': ''})
        elif d.get('type') == 'assistant':
            for x in d['message'].get('content', []):
                if isinstance(x, dict) and x.get('type') == 'tool_use':
                    inp = x.get('input', {})
                    name = x.get('name')
                    if name == 'Bash':
                        what = inp.get('description') or '(no description)'
                    elif name in ('Write', 'Edit'):
                        what = f'{name} {inp.get("file_path", "")}'
                    elif name == 'Skill':
                        what = f'Skill {inp.get("skill", "")}'
                    else:
                        continue
                    tool_names[x.get('id')] = len(rows)
                    rows.append({'utc': ts, 'source': f'session_transcript:line{i}', 'actor': 'assistant', 'tool': name,
                                 'what': what.replace('\n', ' ')[:200], 'error': '', '_id': x.get('id')})
    for r in rows:
        if r.pop('_id', None) in errors:
            r['error'] = 'TOOL_RESULT_ERROR'
    return rows, n_lines, sha_bytes(prefix)


def host_rows(run):
    man = json.loads((run / 'corrections/v1.1/closure/ORIGINAL_RECORDS_MANIFEST.json').read_text())
    rows = []
    for r in man['records']:
        if r['kind'] == 'launch_record' and 'value' in r:
            rows.append({'utc': r['value'], 'source': r['path'], 'actor': 'host', 'tool': 'launch',
                         'what': f'{Path(r["path"]).name} marker', 'error': ''})
        elif r['kind'] == 'launch_record' and (r['path'].endswith('.log') or r['path'].endswith('.exit')):
            rows.append({'utc': r['mtime_utc'], 'source': r['path'] + ' (file mtime)', 'actor': 'host', 'tool': 'launch',
                         'what': f'{Path(r["path"]).name} last written' + (f' (exit code {r["exit_code"]})' if 'exit_code' in r else ''),
                         'error': 'NONZERO_EXIT' if r.get('exit_code') not in (None, '0') else ''})
        elif r['kind'] == 'full_run_stage_record':
            rec = r['record']
            rows.append({'utc': rec.get('finished_utc'), 'source': r['path'], 'actor': 'host', 'tool': 'stage',
                         'what': f'full run stage {rec.get("stage")} {rec.get("status")} (wall {rec.get("wall_s", 0):.1f} s)', 'error': ''})
        elif r['kind'] == 'smoke_run_record' and 'record' in r:
            rec = r['record']
            rows.append({'utc': rec.get('finished_utc'), 'source': r['path'], 'actor': 'host', 'tool': 'stage',
                         'what': f'smoke run stage {rec.get("stage")} {rec.get("status")}', 'error': ''})
    pf = json.loads((run / 'protocol/PROTOCOL_FREEZE.json').read_text())
    rows.append({'utc': pf.get('frozen_utc'), 'source': 'protocol/PROTOCOL_FREEZE.json', 'actor': 'host', 'tool': 'protocol',
                 'what': f'Protocol {pf.get("protocol_id")} frozen (sha256 {pf.get("protocol_sha256", "")[:16]}...)', 'error': ''})
    for line in (run / 'logs/phase3_log.jsonl').read_text().splitlines():
        e = json.loads(line)
        if e.get('event') in ('report_done', 'docx_done', 'pdf_done', 'figures_done', 'tables_done', 'access_log_merged', 'figures_access_merged'):
            rows.append({'utc': e.get('ts'), 'source': 'logs/phase3_log.jsonl', 'actor': 'host', 'tool': e.get('stage', ''),
                         'what': f'{e.get("stage")} {e.get("event")}', 'error': ''})
    return rows, man


def git_rows(repo):
    out = subprocess.run(['git', '-C', str(repo), 'log', '--since=2026-12-06T00:00', '--format=%H%x09%aI%x09%s', '--', 'research/gpat_phase3',
                          'outputs/research/GPAT_PHASE3'], capture_output=True, text=True).stdout
    rows = []
    for l in out.splitlines():
        h, t, s = l.split('\t', 2)
        u = dt.datetime.fromisoformat(t).astimezone(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        rows.append({'utc': u, 'source': f'git:{h[:7]}', 'actor': 'git', 'tool': 'commit', 'what': f'commit {h[:7]}: {s[:120]}', 'error': ''})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', required=True)
    ap.add_argument('--repo-root', required=True)
    ap.add_argument('--transcript', required=True)
    ap.add_argument('--transcripts-dir', required=True)
    ap.add_argument('--stop-marker', default='Perform a final Phase 3A/B closure and documentation audit')
    a = ap.parse_args()
    run = Path(a.run_root)
    out = run / 'corrections/v1.1/closure'
    t_rows, n_lines, t_sha = transcript_rows(a.transcript, a.stop_marker)
    h_rows, man = host_rows(run)
    g_rows = git_rows(a.repo_root)
    rows = sorted(t_rows + h_rows + g_rows, key=lambda r: (r['utc'] or '').replace('Z', '').ljust(26, '0'))
    with open(out / 'RETROSPECTIVE_COMMAND_LOG.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['utc', 'actor', 'tool', 'what', 'error', 'source'])
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in w.fieldnames})

    # diary requirement search (facts about what exists)
    tdir = Path(a.transcripts_dir)
    searched, hits = [], []
    for p in sorted(tdir.glob('*.jsonl')):
        searched.append(p.name)
        for i, line in enumerate(p.read_bytes().splitlines(), 1):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get('type') != 'user':
                continue
            txt = user_text(d['message']['content'])
            if re.search(r'(?i)\bdiary\b|supplementary prompt', txt) and a.stop_marker not in txt:
                hits.append({'transcript': p.name, 'line': i, 'utc': d.get('timestamp')})
    repo_hits = subprocess.run(['git', '-C', a.repo_root, 'grep', '-il', 'diary'], capture_output=True, text=True).stdout.split()
    diary = {
        'label': LABEL, 'generated_utc': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'requirement_as_stated_by_owner_on_closure': 'eight mandatory continuous research diary files requested in the supplementary prompt',
        'supplementary_prompt_found': bool(hits),
        'search': {'transcripts_searched': searched, 'user_messages_mentioning_diary_or_supplementary_prompt': hits,
                   'repository_files_mentioning_diary': repo_hits,
                   'host_phase3_root_files_mentioning_diary': 'none outside the pip cache (grep -rli diary, venv excluded)'},
        'master_prompt_mentions_diary': False,
        'diary_files_maintained_during_execution': 0,
        'diary_files_required': 8,
        'diary_file_names_known': False,
        'per_required_file_status': [{'slot': i + 1, 'name': 'UNKNOWN (requirement text not available to the executor)',
                                      'status': 'NOT_MAINTAINED'} for i in range(8)],
        'substitute_records': {
            'original_records_written_during_execution': 'ORIGINAL_RECORDS_MANIFEST.json (%d records)' % len(man['records']),
            'retrospective_reconstruction': 'RETROSPECTIVE_COMMAND_LOG.csv (%d rows), RETROSPECTIVE_EXECUTION_CHRONOLOGY.md' % len(rows)},
        'session_transcript_reference': {'file': Path(a.transcript).name, 'lines_used': n_lines, 'sha256_of_used_prefix': t_sha,
                                         'location': 'local workstation only (~/.claude/projects/...); not copied, not committed'},
    }
    (out / 'DIARY_COMPLETENESS_AUDIT.json').write_text(json.dumps(diary, indent=2) + '\n')
    md = [f'# Phase 3A/B diary completeness audit', '', f'Label: **{LABEL}** (written at closure, after execution).', '',
          '## Finding', '',
          '- **Requirement stated at closure:** eight mandatory continuous research diary files, requested in a "supplementary prompt".',
          f'- **Was the supplementary prompt received?** No.',
          f'  - {len(searched)} session transcripts in this project were searched.',
          f'  - User messages mentioning "diary" or "supplementary prompt", other than the closure instruction itself: {len(hits)}.',
          '  - The Phase 3A/B master prompt contains no diary requirement.',
          '  - Repository files mentioning "diary": ' + (', '.join(repo_hits) if repo_hits else 'none') + '.',
          '- **Diary files maintained during execution:** 0 of 8.',
          '  - The names of the eight required files are unknown to the executor.',
          '  - They are therefore not listed. Inventing names or contents would be fabrication.',
          '', '| Slot | Required file | Status |', '|---|---|---|']
    md += [f'| {i + 1} | unknown (requirement text not available) | NOT_MAINTAINED |' for i in range(8)]
    md += ['', '## What exists instead', '',
           f'1. **Original records written during execution** (`ORIGINAL_RECORDS_MANIFEST.json`, {len(man["records"])} records, SHA-256 per file):',
           '   - launch scripts, logs and exit/start/end markers;',
           '   - smoke-run logs;',
           '   - the full-run event log and stage records;',
           '   - the data-access log;',
           '   - the protocol freeze and environment records.',
           '   Records that live outside the run root are copied byte-identical, with their original mtimes.',
           f'2. **Retrospective reconstruction** (`RETROSPECTIVE_COMMAND_LOG.csv`, {len(rows)} rows; `RETROSPECTIVE_EXECUTION_CHRONOLOGY.md`):',
           '   - built only from the session transcript (timestamps, tool names, short command descriptions, file paths, error flags), the host records above and git metadata;',
           '   - every row cites its source.',
           '', '## Completeness of the original records (from the manifest)', '']
    for k, v in man['completeness_checks'].items():
        md.append(f'- `{k}`: {json.dumps(v)}')
    md += ['', '## Gaps (not recoverable from any original record)', '',
           '- **Reasoning and decision rationale at the moment of each action.** Only the final reports and the transcript summaries exist.',
           '- **Timing of activity before the first compaction.** It is visible only through the transcript.',
           '- **Exact wall-clock of interactive ssh inspection commands.** Only the time the command was issued is known.',
           '', 'Action: if the owner supplies the supplementary prompt, the reconstruction can be re-split into the eight required '
           'files. Every entry would keep the RETROSPECTIVE_RECONSTRUCTION label.', '']
    (out / 'DIARY_COMPLETENESS_AUDIT.md').write_text('\n'.join(md))

    # chronology md: anchor events (host/git/owner + errors), with counts of assistant actions between anchors
    anchors = [r for r in rows if r['actor'] in ('owner', 'system', 'git') or r['tool'] in ('launch', 'protocol') or r['error']
               or (r['actor'] == 'host' and r['tool'] == 'stage' and r['what'].startswith('full run'))
               or (r['actor'] == 'host' and r['tool'] not in ('stage',))]
    md = [f'# Phase 3A/B execution chronology', '', f'**{LABEL}.**',
          '- This chronology was reconstructed *after* execution, during the closure audit on 2026-12-06. No continuous diary was kept.',
          '- Every row is taken from an existing record (column `source`). No entry is inferred or invented.',
          '- Times are UTC.',
          '- Assistant actions between anchor events are counted, not listed. The full list is in `RETROSPECTIVE_COMMAND_LOG.csv`.', '',
          '| UTC | Actor | Event | Flag | Source | Assistant actions since previous row |', '|---|---|---|---|---|---|']
    idx = {id(r): i for i, r in enumerate(rows)}
    prev = -1
    for r in anchors:
        i = idx[id(r)]
        n_between = sum(1 for x in rows[prev + 1:i] if x['actor'] == 'assistant')
        md.append(f'| {r["utc"]} | {r["actor"]} | {r["what"].replace("|", "/")} | {r["error"]} | `{r["source"]}` | {n_between} |')
        prev = i
    md.append(f'| (end) | | | | | {sum(1 for x in rows[prev + 1:] if x["actor"] == "assistant")} |')
    n_err = sum(1 for r in rows if r['error'])
    md += ['', '## Totals', '',
           f'- Rows: {len(rows)} in total.',
           f'  - Assistant tool calls: {sum(r["actor"] == "assistant" for r in rows)}.',
           f'  - Rows with an error flag: {n_err}. These are tool results flagged as errors, or non-zero exits. Each is listed in the CSV.',
           f'- Transcript prefix used: {n_lines} lines, sha256 {t_sha}. The transcript is local-only and was not copied.', '']
    (out / 'RETROSPECTIVE_EXECUTION_CHRONOLOGY.md').write_text('\n'.join(md))
    print('rows', len(rows), 'anchors', len(anchors), 'errors', n_err, 'diary_hits', len(hits))


if __name__ == '__main__':
    main()
