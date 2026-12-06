# Phase 3A/B diary completeness audit

Label: **RETROSPECTIVE_RECONSTRUCTION** (written at closure, after execution).

## Finding

- **Requirement stated at closure:** eight mandatory continuous research diary files, requested in a "supplementary prompt".
- **Was the supplementary prompt received?** No.
  - 19 session transcripts in this project were searched.
  - User messages mentioning "diary" or "supplementary prompt", other than the closure instruction itself: 0.
  - The Phase 3A/B master prompt contains no diary requirement.
  - Repository files mentioning "diary": outputs/audit/E04_D9_BN_PROBE_A.json, outputs/audit/E04_D9_BN_PROBE_B.json, research/gpat_phase3/report_src/content.yaml, research/gpat_phase3/report_src/report.md.
- **Diary files maintained during execution:** 0 of 8.
  - The names of the eight required files are unknown to the executor.
  - They are therefore not listed. Inventing names or contents would be fabrication.

| Slot | Required file | Status |
|---|---|---|
| 1 | unknown (requirement text not available) | NOT_MAINTAINED |
| 2 | unknown (requirement text not available) | NOT_MAINTAINED |
| 3 | unknown (requirement text not available) | NOT_MAINTAINED |
| 4 | unknown (requirement text not available) | NOT_MAINTAINED |
| 5 | unknown (requirement text not available) | NOT_MAINTAINED |
| 6 | unknown (requirement text not available) | NOT_MAINTAINED |
| 7 | unknown (requirement text not available) | NOT_MAINTAINED |
| 8 | unknown (requirement text not available) | NOT_MAINTAINED |

## What exists instead

1. **Original records written during execution** (`ORIGINAL_RECORDS_MANIFEST.json`, 43 records, SHA-256 per file):
   - launch scripts, logs and exit/start/end markers;
   - smoke-run logs;
   - the full-run event log and stage records;
   - the data-access log;
   - the protocol freeze and environment records.
   Records that live outside the run root are copied byte-identical, with their original mtimes.
2. **Retrospective reconstruction** (`RETROSPECTIVE_COMMAND_LOG.csv`, 237 rows; `RETROSPECTIVE_EXECUTION_CHRONOLOGY.md`):
   - built only from the session transcript (timestamps, tool names, short command descriptions, file paths, error flags), the host records above and git metadata;
   - every row cites its source.

## Completeness of the original records (from the manifest)

- `full_run_start_end_exit_present`: true
- `full_run_exit_code`: "0"
- `full_run_log_reaches_figures_done`: true
- `stage_records`: {"allowlist": "COMPLETED", "approx": "COMPLETED", "attack": "COMPLETED", "features": "COMPLETED", "firewall": "COMPLETED", "freq": "COMPLETED", "math": "COMPLETED", "numerical": "COMPLETED", "posthoc_shift_seam": "COMPLETED", "preflight": "COMPLETED", "probes": "COMPLETED", "wavelets": "COMPLETED"}
- `all_stage_records_completed`: true
- `stages_with_done_event_in_run_log`: ["allowlist", "approx", "attack", "features", "firewall", "freq", "math", "numerical", "posthoc_shift_seam", "preflight", "probes", "wavelets"]
- `stage_records_without_done_event`: []
- `smoke_launches`: {"smoke_r1.exit": "0", "smoke_r1b.exit": "1"}
- `smoke_attempt_logs_without_exit_file`: ["smoke_r1.attempt0_yamlerror.log", "smoke_r1.attempt1_allowlist_check.log"]
- `all_copies_byte_identical`: true
- `run_log_out_of_order_ts`: 0
- `not_logged_by_any_host_record`: ["independent_audit.py invocations (they write only their result files, no event log)", "rsync/scp transfers and git operations (local workstation; see session-transcript reconstruction)", "interactive inspection commands run over ssh (see session-transcript reconstruction)"]

## Gaps (not recoverable from any original record)

- **Reasoning and decision rationale at the moment of each action.** Only the final reports and the transcript summaries exist.
- **Timing of activity before the first compaction.** It is visible only through the transcript.
- **Exact wall-clock of interactive ssh inspection commands.** Only the time the command was issued is known.

Action: if the owner supplies the supplementary prompt, the reconstruction can be re-split into the eight required files. Every entry would keep the RETROSPECTIVE_RECONSTRUCTION label.
