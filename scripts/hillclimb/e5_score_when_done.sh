#!/usr/bin/env bash
# Waits for the candidate's pass on the threshold-fitting half, then scores the probability readout (CPU only).
set -u
cd /volume/ECG_tokenizer
D=/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs
R=$D/E5_candidate_cycle3
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M ET'; }
echo "[score] $(now) waiting for the fitting-half pass"
until grep -q "E2_READOUT_DONE" "$R/fit_readout.log" 2>/dev/null; do
  if grep -q "GPU_JOB_DONE rc=" "$R/fit_readout.log" 2>/dev/null; then echo "[score] $(now) the pass ended without E2_READOUT_DONE"; echo "E5_SCORE_SKIPPED"; exit 1; fi
  sleep 120
done
source /volume/DeepECG-Bench/.venv/bin/activate
python scripts/hillclimb/e5_score.py --run cycle3=$D/E4_chain/cycle3,$R/fit --run published=$D/E1_e4dw86nh/eval,$D/E1_e4dw86nh/fit --out experiments/hillclimb/results/E5
rc=$?
echo "[score] $(now) scorer exit code $rc"
if [ $rc -eq 0 ]; then echo "E5_SCORE_DONE"; else echo "E5_SCORE_FAILED"; fi
exit $rc
