#!/usr/bin/env bash
# DEPRECATED (Sep 16 2026, hazard R14): generates with main's rlvr-based harness = out-of-distribution
# prompt template. Do not use for MedGemma judge comparisons. Kept only as provenance.
exit 2
# Judge chain for the CHAMPION (72g2pvq9) re-generated with --group_by_prompt, so the spectral-vs-champion
# comparison is like-for-like (both grouped, same judge, same GT). The August champion CSV used mixed batches. Clone of run_depth2_judge_chain.sh
# (the validated Sep-7 chain). ABSOLUTE paths throughout (hazard R8); waits on the ARTIFACT (R11);
# hash-checks ground_truth against the CHAMPION's own s3000 CSV before any comparison (R1b).
set -u
cd /volume/ECG_tokenizer
CK=/volume/ECG_tokenizer/checkpoints/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma/72g2pvq9_20260822-174049/best_model.pt
GEN=/volume/ECG_tokenizer/analysis/x1split_judge/champion_grouped_s3000_generations.csv
CHAMP=/volume/ECG_tokenizer/analysis/x1split_judge/timeaxis_s3000_generations.csv   # 72g2pvq9

# 1. no wait: the champion checkpoint is final. Same grouped protocol as the spectral chain.

# 2. generate on the EXACT s3000 subset
if [ ! -s "$GEN" ]; then
  PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/eval_judge_csv.py \
    --checkpoint "$CK" \
    --subset_parquet /volume/ECG_tokenizer/analysis/x1split_judge/eval_subset_s3000.parquet \
    --output_csv "$GEN" --device cuda:1 --batch_size 16 --group_by_prompt \
    || { echo "[judge-chain-champ] GENERATION FAILED"; exit 1; }
  # --group_by_prompt (hazard R13, Sep 16): mixed-prompt batches corrupt greedy decoding through
  # left-padding; the spectral model returned "" for 49/200 rows batched, 0/200 grouped or at bs=1.
  echo "[judge-chain-champ] generation done"
fi

# 3. hazard R1b — ground-truth hash must match the champion's CSV
.venv/bin/python - "$GEN" "$CHAMP" <<'PY' || { echo "[judge-chain-champ] GT HASH MISMATCH — do not compare"; exit 1; }
import pandas as pd, hashlib, sys
h = lambda p: hashlib.md5("|".join(pd.read_csv(p).sort_values("waveform_name").ground_truth.astype(str)).encode()).hexdigest()
ha, hb = h(sys.argv[1]), h(sys.argv[2])
print(f"[judge-chain-champ] GT hash new={ha[:12]} champion={hb[:12]} match={ha==hb}")
assert ha == hb
PY
echo "[judge-chain-champ] GT hash OK — judging"

# 3b. the judge client reads FIREWORKS_API_KEY from the environment; main's wrapper does not
#     cd into /volume/LLM_JUDGE (the old one did), so load the repo's .env explicitly.
set -a; . /volume/LLM_JUDGE/.env; set +a
[ -n "${FIREWORKS_API_KEY:-}" ] || { echo "[judge-chain-champ] FIREWORKS_API_KEY empty — ABORT"; exit 1; }

# 4. judge, 8 shards. The wrapper is main's hardened version (merged Sep 13): it REQUIRES absolute
# paths and explicit immutable judge identities (hazard R1). The identities below are labels that
# pin this run's judge configuration (Fireworks MiniMax M2.5, greedy/temp-0 decoding); the
# wrapper records them in every shard and refuses mutable values like "latest"/"default".
CSV="$GEN" OUTPUT=/volume/ECG_tokenizer/analysis/x1split_judge/judge_champion_grouped_s3000.json \
OUT_DIR=/volume/ECG_tokenizer/analysis/x1split_judge/champion_grouped_judge_shards \
SHARDS=8 MAX_PARALLEL=4 \
PYTHON=/volume/ECG_tokenizer/.venv/bin/python \
JUDGE_MODEL_ID=accounts/fireworks/models/minimax-m2p5 \
JUDGE_DEPLOYMENT_ID=fireworks-serverless-minimax-m2p5-2026-09 \
JUDGE_DECODING_ID=temp0-greedy-v1 \
bash scripts/run_csv_llm_judge_sharded.sh
if [ -s /volume/ECG_tokenizer/analysis/x1split_judge/judge_champion_grouped_s3000.json ]; then
  echo "[judge-chain-champ] COMPLETE"
else
  echo "[judge-chain-champ] JUDGE FAILED"; exit 1     # hazard R8: never echo success / exit 0 on failure
fi
