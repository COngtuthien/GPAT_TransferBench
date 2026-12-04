#!/bin/bash
# Runs every complexity target on the GPU host, each in the frozen environment and execution clone that produced the
# scientific artifact. Synthetic tensors only; CPU everywhere except E05 (custom CUDA kernels). No timing is a metric.
# Usage: run_profiling_host.sh <work_dir>   (work_dir holds this script's copy, the profiler and the M10 closure JSON)
set -euo pipefail
W="$1"
OUT="$W/raw"
LOG="$W/logs"
mkdir -p "$OUT" "$LOG"
RT=/home/student20261/workdir/GPAT_TransferBench_runtime
CL=/home/student20261/workdir/m8_learned_banks/clones
P="$W/profile_model_complexity.py"
BASE=(env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1)
run() {  # name, command...
  local name="$1"; shift
  printf '%s\n' "$*" > "$LOG/$name.command"
  "$@" > "$LOG/$name.log" 2>&1
  echo "$name exit $?"
}
CPU=(CUDA_VISIBLE_DEVICES=)
run fixtures_torch "${BASE[@]}" "${CPU[@]}" /home/student20261/workdir/envs/gpat-m8-downstream/bin/python -B "$P" \
    fixtures_torch --out "$OUT/fixtures_torch.json"
run fixtures_tf "${BASE[@]}" "${CPU[@]}" TF_CPP_MIN_LOG_LEVEL=2 "$HOME/miniconda3/envs/gpat-m6-e03/bin/python" -B "$P" \
    fixtures_tf --out "$OUT/fixtures_tf.json"
run detector "${BASE[@]}" "${CPU[@]}" /home/student20261/workdir/envs/gpat-m8-downstream/bin/python -B "$P" detector \
    --repo /home/student20261/workdir/m10_launch/science_exec --closure "$W/M10_TRAIN_VAL_MATRIX_CLOSURE.json" \
    --out "$OUT/detector.json"
for M in E06b E06c; do
  C=$(ls -d "$CL"/prod_${M}_*)
  run dsdg_$M "${BASE[@]}" "${CPU[@]}" OMP_NUM_THREADS=8 "$HOME/miniconda3/envs/gpat-m6-e06c/bin/python" -B "$P" dsdg \
      --method $M --repo "$C" --runtime-root "$RT" --out "$OUT/dsdg_$M.json"
done
for T in e03 e04; do
  C=$(ls -d "$CL"/prod_${T^^}_*)
  run $T "${BASE[@]}" "${CPU[@]}" TF_CPP_MIN_LOG_LEVEL=2 "$HOME/miniconda3/envs/gpat-m6-e03/bin/python" -B "$P" $T \
      --repo "$C" --runtime-root "$RT" --out "$OUT/$T.json"
done
E="$HOME/miniconda3/envs/gpat-m6-e05"
C=$(ls -d "$CL"/prod_E05_*)
run e05 env -i HOME="$HOME" PATH="$E/bin:/usr/bin:/bin" LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
    CUDA_VISIBLE_DEVICES=0 CUDA_HOME="$E" TORCH_EXTENSIONS_DIR="$RT/builds/e05_pcgan/torch_extensions" \
    TORCH_CUDA_ARCH_LIST=8.6 NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 \
    "$E/bin/python" -B "$P" e05 --repo "$C" --runtime-root "$RT" --out "$OUT/e05.json"
sha256sum "$OUT"/*.json > "$W/raw_sha256.txt"
