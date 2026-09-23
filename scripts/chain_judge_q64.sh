#!/usr/bin/env bash
# Judge chain for Step C.1 (q64 bridge) Stage-3. Clone of chain_judge_l1v2.sh, two changes:
#   1. the run is already going (launched Sep 18, no start-marker step needed);
#   2. generates the PRIMARY comparison at the historical 96-token cap (like-for-like with every
#      other recorded arm incl. the champion's timeaxis_s3000.json), then ALSO regenerates just the
#      578 json_interpretation rows at 256 tokens (Tier-1 finding: 96 tokens truncates ~28% of json
#      answers) and scores q64-vs-champion-at-256 with the deterministic in-process judge, so the
#      one open category is compared under the corrected protocol too, not just the legacy one.
set -u
cd /volume/ECG_tokenizer
RUNROOT=/volume/ECG_tokenizer/checkpoints/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma
GEN=/volume/ECG_tokenizer/analysis/x1split_judge/q64_s3000_generations.csv
CHAMP=/volume/ECG_tokenizer/analysis/x1split_judge/timeaxis_s3000_generations.csv   # 72g2pvq9
S3LOG=/volume/ECG_tokenizer/logs/medgemma_q64.log
START=$(date -u +%s)

# 1. wait for the Stage-3 process to exit cleanly (R11: wait on the artifact/process, not a
#    mid-training best_model.pt snapshot).
while pgrep -f "q64_x1split_cb8_timeaxis_retrain" >/dev/null; do sleep 600; done
sleep 60
if ! grep -q "wandb: Find logs at" "$S3LOG"; then
  echo "[judge-chain-q64] Stage-3 process exited WITHOUT a clean wandb finish — ABORT (check $S3LOG)"; exit 1
fi
if grep -qE "Traceback|CUDA out of memory" "$S3LOG"; then
  echo "[judge-chain-q64] Stage-3 log contains a Traceback — ABORT"; exit 1
fi
# the run dir is timestamped at launch (Sep 18); pick the newest best_model.pt under a q64 run dir
# Run dirs are named <wandb_id>_<timestamp>, NOT after the config (hazard R15: the old "*q64*" glob
# matched nothing and the chain aborted Sep 21 with a finished checkpoint sitting on disk).
CK=${CK:-$(find "$RUNROOT" -path "*gfmrrw6d_*" -name best_model.pt -printf "%T@ %p\n" 2>/dev/null | sort -rn | head -1 | cut -d" " -f2-)}
[ -n "$CK" ] || { echo "[judge-chain-q64] no q64 best_model.pt found — ABORT"; exit 1; }
echo "[judge-chain-q64] checkpoint $CK ($(date -u))"

# 2. generate on the exact s3000 subset, TRAINING-TEMPLATE harness, historical 96-token cap
#    (primary metric — comparable to every other recorded arm in this program).
if [ ! -s "$GEN" ]; then
  PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/eval_judge_csv_trainprompt.py \
    --checkpoint "$CK" \
    --subset_parquet /volume/ECG_tokenizer/analysis/x1split_judge/eval_subset_s3000.parquet \
    --output_csv "$GEN" --device cuda:0 --batch_size 16 --max_new_tokens 96 \
    || { echo "[judge-chain-q64] GENERATION FAILED"; exit 1; }
  echo "[judge-chain-q64] generation done (training-template harness, 96 tokens)"
fi

# 3. hazard R1b — ground-truth hash must match the champion's CSV
.venv/bin/python - "$GEN" "$CHAMP" <<'PY' || { echo "[judge-chain-q64] GT HASH MISMATCH — do not compare"; exit 1; }
import pandas as pd, hashlib, sys
h = lambda p: hashlib.md5("|".join(pd.read_csv(p).sort_values("waveform_name").ground_truth.astype(str)).encode()).hexdigest()
ha, hb = h(sys.argv[1]), h(sys.argv[2])
print(f"[judge-chain-q64] GT hash new={ha[:12]} champion={hb[:12]} match={ha==hb}")
assert ha == hb
PY
echo "[judge-chain-q64] GT hash OK — judging"

set -a; . /volume/LLM_JUDGE/.env; set +a
[ -n "${FIREWORKS_API_KEY:-}" ] || { echo "[judge-chain-q64] FIREWORKS_API_KEY empty — ABORT"; exit 1; }

# 4. judge, 8 shards, legacy wrapper (R14b: the deployed judge behind every recorded score doesn't
#    echo workflow_row_id, which the hardened wrapper requires).
CSV="$GEN" OUTPUT=/volume/ECG_tokenizer/analysis/x1split_judge/judge_q64_s3000.json \
OUT_DIR=/volume/ECG_tokenizer/analysis/x1split_judge/q64_judge_shards_legacy \
SHARDS=8 MAX_PARALLEL=4 bash scripts/run_csv_llm_judge_sharded_legacy.sh
if [ -s /volume/ECG_tokenizer/analysis/x1split_judge/judge_q64_s3000.json ]; then
  echo "[judge-chain-q64] PRIMARY (96-token) COMPLETE"
else
  echo "[judge-chain-q64] JUDGE FAILED"; exit 1
fi

# 5. secondary: json_interpretation only, regenerated at 256 tokens (Tier-1 fix), champion side
#    already exists (champion_json256_s3000_generations.csv). Best-effort — does not gate step 4.
.venv/bin/python - <<'PY'
import pandas as pd
p = pd.read_parquet("/volume/ECG_tokenizer/analysis/x1split_judge/eval_subset_s3000.parquet")
j = p[p.prompt_category == "json_interpretation"]
j.to_parquet("/volume/ECG_tokenizer/analysis/x1split_judge/eval_subset_s3000_json578.parquet", index=False)
print("json578 subset:", len(j), "rows")
PY
PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/eval_judge_csv_trainprompt.py \
  --checkpoint "$CK" \
  --subset_parquet /volume/ECG_tokenizer/analysis/x1split_judge/eval_subset_s3000_json578.parquet \
  --output_csv /volume/ECG_tokenizer/analysis/x1split_judge/q64_json256_s3000_generations.csv \
  --device cuda:0 --batch_size 16 --max_new_tokens 256 \
  && echo "[judge-chain-q64] 256-token json regeneration done" \
  || echo "[judge-chain-q64] 256-token json regeneration FAILED (non-fatal, primary result stands)"

echo "[judge-chain-q64] ALL DONE ($(date -u))"
