#!/usr/bin/env bash
# Waits for both arms of the E2 screen, then writes the comparison table (CPU only, aggregates only).
set -u
cd /volume/ECG_tokenizer
RUNS=/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/E2_screen
PUB=/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/E1_e4dw86nh/eval
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M ET'; }
echo "[score] $(now) waiting for both arms"
while true; do
  done_n=0
  for arm in control benchfmt; do
    log=$RUNS/${arm}.log
    if grep -q "E2_ARM_DONE" "$log" 2>/dev/null; then done_n=$((done_n + 1)); continue; fi
    if grep -q "GPU_JOB_DONE rc=" "$log" 2>/dev/null; then echo "[score] $(now) arm $arm ended without E2_ARM_DONE: $(grep 'GPU_JOB_DONE' "$log" | tail -1)"; echo "E2_SCORE_SKIPPED"; exit 1; fi
  done
  [ $done_n -eq 2 ] && break
  sleep 300
done
echo "[score] $(now) both arms finished, scoring"
source /volume/DeepECG-Bench/.venv/bin/activate
python scripts/hillclimb/e2_score.py --run published=$PUB --run control=$RUNS/control --run benchfmt=$RUNS/benchfmt \
  --test benchfmt --base control --ref published --out experiments/hillclimb/results/E2
rc=$?
echo "[score] $(now) scorer exit code $rc"
if [ $rc -eq 0 ]; then echo "E2_SCORE_DONE"; else echo "E2_SCORE_FAILED"; fi
exit $rc
