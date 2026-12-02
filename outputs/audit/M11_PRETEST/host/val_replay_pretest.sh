#!/bin/bash
cd ~/workdir/m11_qual/tree2
Q=~/workdir/m11_qual
date -u +%FT%TZ > $Q/val_replay_pretest.start
for S in 42 1337 2026; do for G in E00 E01 E02 E03 E04 E05 E06b E06c; do
  env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 ~/workdir/envs/gpat-m8-downstream/bin/python -B tools/run_m11_test_eval.py --mode val-replay --group $G --seed $S --runtime-root ~/workdir/GPAT_TransferBench_runtime --out-dir $Q/val_replay_pretest/$G/seed_$S
  echo "$G $S rc=$?" >> $Q/val_replay_pretest.rc
done; done
date -u +%FT%TZ > $Q/val_replay_pretest.end
X="env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= $HOME/workdir/envs/gpat-m8-downstream/bin/python -B"
(cd /tmp && $X -I - --replay-root $Q/val_replay_pretest --out $Q/pretest_compare.json < ~/workdir/m11_qual/tree2/tools/m11_val_replay_compare.py); echo "compare_rc=$?" >> $Q/pretest_post.rc
$X tools/m11_test_report.py --split VAL --runs-root $Q/val_replay_pretest --out $Q/pretest_report; echo "report_rc=$?" >> $Q/pretest_post.rc
$X tools/m11_test_output_auditor.py --split VAL --runs-root $Q/val_replay_pretest --report-dir $Q/pretest_report --out $Q/pretest_output_audit.json; echo "audit_rc=$?" >> $Q/pretest_post.rc
$X tools/m11_bank_recheck.py --manifest-only --out $Q/pretest_bank_manifest_recheck.json; echo "bank_rc=$?" >> $Q/pretest_post.rc
date -u +%FT%TZ > $Q/pretest_post.end
