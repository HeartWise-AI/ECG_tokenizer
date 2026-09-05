#!/usr/bin/env bash
# R0a signal-ablation + R0c RVQ cumulative-depth sweep, on the s3000 subset.
set -u
cd /volume/ECG_tokenizer
CK="$1"; SUB="$2"; OUT=/volume/ECG_tokenizer/analysis/x1split_judge
run () { # $1=tag  $2..=env assignments
  local tag="$1"; shift
  local gen="$OUT/diag_${tag}_generations.csv"
  if [ -s "$gen" ]; then echo "[diag] $tag exists, skip"; return; fi
  env "$@" PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/eval_judge_csv.py \
    --checkpoint "$CK" --subset_parquet "$SUB" --output_csv "$gen" \
    --device cuda:2 --batch_size 16 --max_new_tokens 96 > logs/diag_${tag}.log 2>&1
  echo "[diag] $tag generated"
}
run ablate ECG_ABLATE_SIGNAL=1
for k in 1 2 4 8; do run depth$k ECG_RVQ_DEPTH=$k; done
echo "[diag] all generations done — judging"
for tag in ablate depth1 depth2 depth4 depth8; do
  gen="$OUT/diag_${tag}_generations.csv"; jj="$OUT/judge_diag_${tag}.json"
  [ -s "$jj" ] && { echo "[diag] judge $tag exists"; continue; }
  CSV="$gen" OUTPUT="$jj" OUT_DIR="$OUT/diag_${tag}_shards" SHARDS=8 MAX_PARALLEL=4 \
    bash scripts/run_csv_llm_judge_sharded.sh > logs/diag_judge_${tag}.log 2>&1
  [ -s "$jj" ] && echo "[diag] judged $tag" || echo "[diag] JUDGE FAILED $tag"
done
echo "[diag] COMPLETE"
