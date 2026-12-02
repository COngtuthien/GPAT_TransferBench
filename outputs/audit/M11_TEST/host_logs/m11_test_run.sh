#!/bin/bash
# M11 previous-work TEST matrix (R9 active authority a273ace2..., exec clone at 1af2c32). One detector at a time,
# commands taken verbatim from the authority execution_plan.per_detector; stop on the first non-zero exit.
umask 077
X=$HOME/workdir/m11_test_exec
L=$HOME/workdir/m11_test_ledger.tsv
D=$HOME/workdir/m11_test_logs
cd $X
mapfile -t CMDS < <(python3 -c "import json;[print(c) for c in json.load(open(\"configs/amendments/m11_previous_work_test_evaluation_authority.yaml\"))[\"execution_plan\"][\"per_detector\"]]")
[ ${#CMDS[@]} -eq 24 ] || { echo "expected 24 commands" > $D/STOPPED; exit 9; }
date -u +%FT%TZ > $D/matrix.start
for C in "${CMDS[@]}"; do
  G=$(echo "$C" | sed -E "s/.*--group ([^ ]+).*/\1/"); S=$(echo "$C" | sed -E "s/.*--seed ([^ ]+).*/\1/")
  [ "$(git -C $X rev-parse HEAD)" = 1af2c32368a8e2cec23bcf8bfe8bed104197525a ] && [ -z "$(git -C $X status --porcelain --untracked-files=all)" ] || { echo "exec clone changed before $G $S" > $D/STOPPED; exit 8; }
  CMD="${C/<exec clone at the activation commit>/$X}"
  echo "$CMD" > $D/${G}_s${S}.command
  T0=$(date -u +%FT%TZ)
  bash -c "$CMD" > $D/${G}_s${S}.stdout 2> $D/${G}_s${S}.stderr
  RC=$?
  T1=$(date -u +%FT%TZ)
  SC=/media/ext_data/student20261_gpat_m11_test_eval/$G/seed_$S/scores.parquet
  SH=$( [ -f $SC ] && sha256sum $SC | cut -d" " -f1 || echo NONE )
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$T0" "$T1" "$G" "$S" "$RC" "$SH" >> $L
  if [ $RC -ne 0 ]; then echo "$G $S rc=$RC" > $D/STOPPED; exit $RC; fi
done
date -u +%FT%TZ > $D/matrix.end
