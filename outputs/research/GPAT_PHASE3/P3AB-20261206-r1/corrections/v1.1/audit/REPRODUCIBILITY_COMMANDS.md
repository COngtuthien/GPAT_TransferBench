# GPAT Phase 3A/B: reproducibility commands (run P3AB-20261206-r1)

Status label: **POST_TEST_EXPLORATORY_TRAIN_ONLY**. Protocol `GPAT-P3AB-PROTOCOL-v1`, sha256 `1e6c3b0be9c15c05624b91e55d07acacedacac9f7b5529d752e63c30975d6a8a`.

All commands are read-only with respect to the repository, manifests, frozen configs and historical outputs. They write only under the isolated research root `/media/ext_data/student20261_gpat_phase3`.

## 0. Environment (research host)

```bash
R=/media/ext_data/student20261_gpat_phase3
# isolated venv; no system-wide packages are modified; the CUDA wheel matches the host driver
python3.11 -m venv $R/venv
$R/venv/bin/pip install torch ptwt PyWavelets numpy scipy pandas pyarrow scikit-learn matplotlib opencv-python-headless pillow pyyaml openpyxl markdown pypandoc_binary
# exact versions: audit/ENVIRONMENT_LOCK.json -> environment_at_preflight.pip_freeze
```

## 1. Unit tests

```bash
cd $R/code && OMP_NUM_THREADS=1 $R/venv/bin/python -m pytest -q tests/test_p3.py
```

## 2. Smoke run (6 live + 6 spoof videos per dataset)

```bash
cd $R/code && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $R/venv/bin/python run_phase3.py \
  --repo-root /home/student20261/workdir/GPAT_TransferBench \
  --face-root /home/student20261/workdir/GPAT_TransferBench_runtime/data/processed/faces_256 \
  --run-root $R/runs/SMOKE-r1 --smoke 6 --workers 16 --gpu-ok
```

## 3. Full TRAIN run (exact launcher: `launch/full_r1.sh`)

```bash
RUN=$R/runs/P3AB-20261206-r1
REPO=/home/student20261/workdir/GPAT_TransferBench
FACES=/home/student20261/workdir/GPAT_TransferBench_runtime/data/processed/faces_256
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$R/venv/bin/python run_phase3.py --repo-root $REPO --face-root $FACES --run-root $RUN --workers 16 --gpu-ok --stages preflight
$R/venv/bin/python scripts/independent_audit.py --run-root $RUN --repo-root $REPO --mode host \
  --runtime-root /home/student20261/workdir/GPAT_TransferBench_runtime --snapshot-historical $RUN/audit/HISTORICAL_OUTPUTS_STAT_BEFORE.tsv
$R/venv/bin/python run_phase3.py --repo-root $REPO --face-root $FACES --run-root $RUN --workers 16 --gpu-ok
$R/venv/bin/python scripts/build_outputs.py --run-root $RUN --repo-root $REPO --face-root $FACES
$R/venv/bin/python scripts/build_report.py --run-root $RUN --repo-root $REPO --docx
$R/venv/bin/python scripts/independent_audit.py --run-root $RUN --repo-root $REPO --mode host \
  --runtime-root /home/student20261/workdir/GPAT_TransferBench_runtime --write-evidence
```

**Stage behaviour.**
- Stages are resumable. A stage whose record `logs/stages/<stage>.json` carries the current protocol sha256 is skipped.
- `--force-stage a,b` recomputes the named stages.
- A run root frozen under a different protocol hash is refused.

**Seeds.**
- Probe CV seeds: 42, 1337, 2026.
- Cluster bootstrap: B = 2000, seed 42; stability is checked with seeds 1337 and 2026.
- Residual library noise seeds: 42, 1337, 2026.
- Background selection: deterministic sha256 rank (protocol `deterministic_sample_rules`).

## 4. Workstation verification after synchronisation

```bash
cd ~/GPAT_TransferBench
python3 research/gpat_phase3/scripts/independent_audit.py --run-root outputs/research/GPAT_PHASE3/P3AB-20261206-r1 --repo-root . --mode local
( cd outputs/research/GPAT_PHASE3/P3AB-20261206-r1 && sha256sum -c SYNC_SHA256.txt )
```
