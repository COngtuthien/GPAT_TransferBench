#!/bin/bash
set -o pipefail
R=/media/ext_data/student20261_gpat_phase3
RUN=$R/runs/P3AB-20261206-r1
REPO=/home/student20261/workdir/GPAT_TransferBench
FACES=/home/student20261/workdir/GPAT_TransferBench_runtime/data/processed/faces_256
PY=$R/venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=$R/venv_tmp
cd $R/code
date -u +%FT%TZ > $R/launch/full_r1.start
$PY run_phase3.py --repo-root $REPO --face-root $FACES --run-root $RUN --workers 16 --gpu-ok --stages preflight || exit 11
$PY scripts/independent_audit.py --run-root $RUN --repo-root $REPO --mode host --runtime-root /home/student20261/workdir/GPAT_TransferBench_runtime --snapshot-historical $RUN/audit/HISTORICAL_OUTPUTS_STAT_BEFORE.tsv || exit 12
$PY run_phase3.py --repo-root $REPO --face-root $FACES --run-root $RUN --workers 16 --gpu-ok || exit 13
$PY scripts/build_outputs.py --run-root $RUN --repo-root $REPO --face-root $FACES || exit 14
date -u +%FT%TZ > $R/launch/full_r1.end
