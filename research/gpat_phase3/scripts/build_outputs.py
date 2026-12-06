#!/usr/bin/env python
"""Build tables (T01-T23 + dictionary + XLSX) and figures (F01-F23) for a Phase 3 run root."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import pandas as pd  # noqa: E402

from p3 import common as C  # noqa: E402
from p3 import figures as FG  # noqa: E402
from p3 import firewall as FW  # noqa: E402
from p3 import tables as TB  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--run-root', required=True)
ap.add_argument('--repo-root', required=True)
ap.add_argument('--face-root', required=True)
ap.add_argument('--skip-tables', action='store_true')
a = ap.parse_args()
run = Path(a.run_root)
log = C.Log(run / 'logs' / 'phase3_log.jsonl', 'build_outputs')
if not a.skip_tables:
    T = TB.build(run, a.repo_root)
    h = TB.write(T, run / 'tables', run / 'reports' / 'GPAT_PHASE3_VERIFIED_TABLES.xlsx')
    log('tables_done', n=len(h))
allow = pd.read_parquet(run / 'manifests/TRAIN_ALLOWLIST.parquet')
rd = FW.TrainImageReader(allow, a.face_root, run / 'logs' / 'access_parts' / 'figures_reps.jsonl')
FG.representatives(run, rd, allow)
ents = FG.build(run)
log('figures_done', n=len(ents), unavailable=sum(e['status'] != 'AVAILABLE' for e in ents))
