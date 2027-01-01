#!/usr/bin/env bash
# Waits for both arms of the E3 screen, then writes one comparison table per arm against the E2 benchmark-format
# checkpoint and the published model (CPU only, aggregates only).
set -u
cd /volume/ECG_tokenizer
D=/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs
RUNS=$D/E3_screen
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M ET'; }
echo "[score] $(now) waiting for both arms"
while true; do
  done_n=0
  for arm in rare_outcomes more_steps; do
    log=$RUNS/${arm}.log
    if grep -q "E3_ARM_DONE" "$log" 2>/dev/null; then done_n=$((done_n + 1)); continue; fi
    if grep -q "GPU_JOB_DONE rc=" "$log" 2>/dev/null; then echo "[score] $(now) arm $arm ended without E3_ARM_DONE: $(grep 'GPU_JOB_DONE' "$log" | tail -1)"; echo "E3_SCORE_SKIPPED"; exit 1; fi
  done
  [ $done_n -eq 2 ] && break
  sleep 300
done
echo "[score] $(now) both arms finished, scoring"
source /volume/DeepECG-Bench/.venv/bin/activate
rc=0
for arm in rare_outcomes more_steps; do
  python scripts/hillclimb/e2_score.py --run published=$D/E1_e4dw86nh/eval --run e2_benchfmt=$D/E2_screen/benchfmt --run $arm=$RUNS/$arm \
    --test $arm --base e2_benchfmt --ref published --out experiments/hillclimb/results/E3/$arm \
    --title "E3 screen, arm $arm, against the E2 benchmark-format checkpoint and the published model" || rc=1
done
echo "[score] $(now) scorer exit code $rc"
if [ $rc -eq 0 ]; then echo "E3_SCORE_DONE"; else echo "E3_SCORE_FAILED"; fi
exit $rc
