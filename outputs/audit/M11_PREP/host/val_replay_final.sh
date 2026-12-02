#!/bin/bash
cd ~/workdir/m11_qual/tree
date -u +%FT%TZ > ~/workdir/m11_qual/val_replay_final.start
for S in 42 1337 2026; do for G in E00 E01 E02 E03 E04 E05 E06b E06c; do
  env -i HOME=$HOME PATH=/usr/bin:/bin LANG=C.UTF-8 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=0 ~/workdir/envs/gpat-m8-downstream/bin/python -B tools/run_m11_test_eval.py --mode val-replay --group $G --seed $S --runtime-root ~/workdir/GPAT_TransferBench_runtime --out-dir ~/workdir/m11_qual/val_replay_final/$G/seed_$S
  echo "$G $S rc=$?" >> ~/workdir/m11_qual/val_replay_final.rc
done; done
date -u +%FT%TZ > ~/workdir/m11_qual/val_replay_final.end
