#!/usr/bin/env bash
# Depth-2 Stage-3 judge chain (GOAL.md Experiment 1). ABSOLUTE paths throughout (hazard R8).
set -u
cd /volume/ECG_tokenizer
CK=/volume/ECG_tokenizer/checkpoints/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma/u9ihbna3_20260905-212136/best_model.pt
GEN=/volume/ECG_tokenizer/analysis/x1split_judge/depth2_stage3_generations.csv
if [ ! -s "$GEN" ]; then
  PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/eval_judge_csv.py \
    --checkpoint "$CK" \
    --subset_parquet /volume/ECG_tokenizer/analysis/x1split_judge/eval_subset_s3000.parquet \
    --output_csv "$GEN" --device cuda:0 --batch_size 16 --max_new_tokens 96 \
    || { echo "[chain] GENERATION FAILED"; exit 1; }
  echo "[chain] generation done"
fi
# hazard R1b: hash-check ground_truth vs the champion's judged CSV before comparing
.venv/bin/python - <<'PY' || { echo "[chain] GT HASH MISMATCH — do not compare"; exit 1; }
import pandas as pd, hashlib
a = pd.read_csv("/volume/ECG_tokenizer/analysis/x1split_judge/depth2_stage3_generations.csv")
b = pd.read_csv("/volume/ECG_tokenizer/analysis/x1split_judge/diag_depth8_generations.csv")
h = lambda df: hashlib.md5("|".join(df.sort_values("waveform_name").ground_truth.astype(str)).encode()).hexdigest()
ha, hb = h(a), h(b)
print(f"[chain] GT hash new={ha[:12]} champion-era={hb[:12]} match={ha==hb}")
assert ha == hb
PY
echo "[chain] GT hash OK — judging"
CSV="$GEN" OUTPUT=/volume/ECG_tokenizer/analysis/x1split_judge/judge_depth2_stage3.json \
OUT_DIR=/volume/ECG_tokenizer/analysis/x1split_judge/depth2_stage3_shards \
SHARDS=8 MAX_PARALLEL=4 bash scripts/run_csv_llm_judge_sharded.sh
[ -s /volume/ECG_tokenizer/analysis/x1split_judge/judge_depth2_stage3.json ] \
  && echo "[chain] COMPLETE" || echo "[chain] JUDGE FAILED"
