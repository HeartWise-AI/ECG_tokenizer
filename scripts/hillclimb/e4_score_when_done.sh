#!/usr/bin/env bash
# Waits for the decoding of every cycle of the E4 chain, then writes one table per cycle against the checkpoint
# the cycle started from (CPU only, aggregates only). Usage: bash scripts/hillclimb/e4_score_when_done.sh 3 4
set -u
cd /volume/ECG_tokenizer
D=/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs
RUNS=$D/E4_chain
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M ET'; }
echo "[score] $(now) waiting for the decoding of cycles $*"
while true; do
  done_n=0
  for K in "$@"; do
    log=$RUNS/cycle${K}_readout.log
    if grep -q "E2_READOUT_DONE" "$log" 2>/dev/null; then done_n=$((done_n + 1)); continue; fi
    if grep -q "GPU_JOB_DONE rc=" "$log" 2>/dev/null; then echo "[score] $(now) decoding of cycle $K ended without E2_READOUT_DONE"; echo "E4_SCORE_SKIPPED"; exit 1; fi
  done
  if grep -q "E4_CHAIN_FAILED" "$RUNS/chain.log" 2>/dev/null; then echo "[score] $(now) the chain failed"; echo "E4_SCORE_SKIPPED"; exit 1; fi
  [ $done_n -eq $# ] && break
  sleep 300
done
echo "[score] $(now) every cycle is decoded, scoring"
source /volume/DeepECG-Bench/.venv/bin/activate
rc=0; base_name=more_steps; base_dir=$D/E3_screen/more_steps
for K in "$@"; do
  python scripts/hillclimb/e2_score.py --run published=$D/E1_e4dw86nh/eval --run rare_outcomes=$D/E3_screen/rare_outcomes --run $base_name=$base_dir --run cycle$K=$RUNS/cycle$K \
    --test cycle$K --base $base_name --ref published --out experiments/hillclimb/results/E4/cycle$K \
    --title "E4 chain, cycle $K, against the checkpoint it started from ($base_name) and the published model" || rc=1
  base_name=cycle$K; base_dir=$RUNS/cycle$K
done
echo "[score] $(now) scorer exit code $rc"
if [ $rc -eq 0 ]; then echo "E4_SCORE_DONE"; else echo "E4_SCORE_FAILED"; fi
exit $rc
