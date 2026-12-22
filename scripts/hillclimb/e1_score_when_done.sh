#!/usr/bin/env bash
# Waits for experiment 1 to finish, then writes its results table (CPU only, aggregates only).
# Usage: bash scripts/hillclimb/e1_score_when_done.sh
set -u
RUN=/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/E1_e4dw86nh
LOG=$RUN/e1_queue.log
OUT=experiments/hillclimb/results/E1
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M ET'; }
echo "[score] $(now) waiting for E1_ALL_DONE in $LOG"
while true; do
  if grep -q "E1_ALL_DONE" "$LOG"; then break; fi
  if grep -q "GPU_JOB_DONE rc=" "$LOG"; then
    echo "[score] $(now) the run ended without E1_ALL_DONE: $(grep 'GPU_JOB_DONE' "$LOG" | tail -1)"
    echo "E1_SCORE_SKIPPED"; exit 1
  fi
  sleep 300
done
echo "[score] $(now) run finished, scoring"
source /volume/DeepECG-Bench/.venv/bin/activate
python scripts/hillclimb/e1_score.py --run-dir "$RUN" --out "$OUT"
rc=$?
echo "[score] $(now) scorer exit code $rc"
if [ $rc -eq 0 ]; then echo "E1_SCORE_DONE"; else echo "E1_SCORE_FAILED"; fi
exit $rc
