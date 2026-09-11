#!/usr/bin/env bash
# Judge chain for the SPECTRAL tokenizer's Stage-3 model. Clone of run_depth2_judge_chain.sh
# (the validated Sep-7 chain). ABSOLUTE paths throughout (hazard R8); waits on the ARTIFACT (R11);
# hash-checks ground_truth against the CHAMPION's own s3000 CSV before any comparison (R1b).
set -u
cd /volume/ECG_tokenizer
RUNROOT=/volume/ECG_tokenizer/checkpoints/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma
GEN=/volume/ECG_tokenizer/analysis/x1split_judge/spec01v2_s3000_generations.csv
CHAMP=/volume/ECG_tokenizer/analysis/x1split_judge/timeaxis_s3000_generations.csv   # 72g2pvq9

# 1. wait for the Stage-3 run this chain owns (started after the marker file below)
MARK=/volume/ECG_tokenizer/logs/.spec01_stage3_started
while [ ! -f "$MARK" ]; do sleep 300; done
CK=""
while [ -z "$CK" ]; do
  CK=$(find "$RUNROOT" -name best_model.pt -newer "$MARK" 2>/dev/null | head -1)
  if [ -z "$CK" ] && ! pgrep -f "spec01v2_cb8_timeaxis_retrain" >/dev/null; then
    echo "[judge-chain] Stage-3 process gone with no best_model.pt — ABORT"; exit 1
  fi
  sleep 600
done
echo "[judge-chain] checkpoint $CK ($(date -u))"

# 2. generate on the EXACT s3000 subset
if [ ! -s "$GEN" ]; then
  PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/eval_judge_csv.py \
    --checkpoint "$CK" \
    --subset_parquet /volume/ECG_tokenizer/analysis/x1split_judge/eval_subset_s3000.parquet \
    --output_csv "$GEN" --device cuda:0 --batch_size 16 \
    || { echo "[judge-chain] GENERATION FAILED"; exit 1; }
  echo "[judge-chain] generation done"
fi

# 3. hazard R1b — ground-truth hash must match the champion's CSV
.venv/bin/python - "$GEN" "$CHAMP" <<'PY' || { echo "[judge-chain] GT HASH MISMATCH — do not compare"; exit 1; }
import pandas as pd, hashlib, sys
h = lambda p: hashlib.md5("|".join(pd.read_csv(p).sort_values("waveform_name").ground_truth.astype(str)).encode()).hexdigest()
ha, hb = h(sys.argv[1]), h(sys.argv[2])
print(f"[judge-chain] GT hash new={ha[:12]} champion={hb[:12]} match={ha==hb}")
assert ha == hb
PY
echo "[judge-chain] GT hash OK — judging"

# 4. judge, 8 shards
CSV="$GEN" OUTPUT=/volume/ECG_tokenizer/analysis/x1split_judge/judge_spec01v2_s3000.json \
OUT_DIR=/volume/ECG_tokenizer/analysis/x1split_judge/spec01v2_judge_shards \
SHARDS=8 MAX_PARALLEL=4 bash scripts/run_csv_llm_judge_sharded.sh
[ -s /volume/ECG_tokenizer/analysis/x1split_judge/judge_spec01v2_s3000.json ] \
  && echo "[judge-chain] COMPLETE" || echo "[judge-chain] JUDGE FAILED"
