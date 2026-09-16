#!/usr/bin/env bash
# Judge chain for the DECODER-TAIL-ONLY CONTROL tokenizer's Stage-3 model. Clone of run_depth2_judge_chain.sh
# (the validated Sep-7 chain). ABSOLUTE paths throughout (hazard R8); waits on the ARTIFACT (R11);
# hash-checks ground_truth against the CHAMPION's own s3000 CSV before any comparison (R1b).
set -u
cd /volume/ECG_tokenizer
RUNROOT=/volume/ECG_tokenizer/checkpoints/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma
GEN=/volume/ECG_tokenizer/analysis/x1split_judge/l1v2_s3000_generations.csv
CHAMP=/volume/ECG_tokenizer/analysis/x1split_judge/timeaxis_s3000_generations.csv   # 72g2pvq9

# 1. wait for the Stage-3 run this chain owns to FINISH.
#    LESSON (Sep 13): the runner writes best_model.pt MID-TRAINING (best-by-val-snapshot), so
#    "wait for best_model.pt" fired at step ~4000 of 227k and generated on a half-trained model.
#    The artifact that means "done" is the runner PROCESS exiting cleanly (wandb sync lines at the
#    end of the log) — wait on that, and abort if it exits without them.
MARK=/volume/ECG_tokenizer/logs/.l1v2_stage3_started
S3LOG=/volume/ECG_tokenizer/logs/medgemma_l1v2.log
while [ ! -f "$MARK" ]; do sleep 300; done
while pgrep -f "l1v2_cb8_timeaxis_retrain" >/dev/null; do sleep 600; done
sleep 60
if ! grep -q "wandb: Find logs at" "$S3LOG"; then
  echo "[judge-chain-l1v2] Stage-3 process exited WITHOUT a clean wandb finish — ABORT (check $S3LOG)"; exit 1
fi
if grep -qE "Traceback|CUDA out of memory" "$S3LOG"; then
  echo "[judge-chain-l1v2] Stage-3 log contains a Traceback — ABORT"; exit 1
fi
CK=$(find "$RUNROOT" -name best_model.pt -newer "$MARK" 2>/dev/null | head -1)
[ -n "$CK" ] || { echo "[judge-chain-l1v2] no best_model.pt newer than the start marker — ABORT"; exit 1; }
echo "[judge-chain-l1v2] checkpoint $CK ($(date -u))"

# 2. generate on the EXACT s3000 subset with the TRAINING-TEMPLATE harness (hazard R14, Sep 16):
#    main's eval_judge_csv.py delegates to rlvr_eval_subset.generate_batched, which hard-codes a
#    different chat template ("Question: ... Respond concisely ...", other system message) and
#    hand-rolls left padding -> out-of-distribution prompts + corrupted greedy decoding (junk
#    prefixes, off-task text, empties). The pre-merge script drives ECGClinicalReportDataset +
#    custom_collate_fn, i.e. the exact training prompt, and is what produced the champion's August
#    CSV (judge 0.6598). Same harness, same batch size, same max_new_tokens => like-for-like.
if [ ! -s "$GEN" ]; then
  PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/eval_judge_csv_trainprompt.py \
    --checkpoint "$CK" \
    --subset_parquet /volume/ECG_tokenizer/analysis/x1split_judge/eval_subset_s3000.parquet \
    --output_csv "$GEN" --device cuda:0 --batch_size 16 --max_new_tokens 96 \
    || { echo "[judge-chain-l1v2] GENERATION FAILED"; exit 1; }
  echo "[judge-chain-l1v2] generation done (training-template harness)"
fi

# 3. hazard R1b — ground-truth hash must match the champion's CSV
.venv/bin/python - "$GEN" "$CHAMP" <<'PY' || { echo "[judge-chain-l1v2] GT HASH MISMATCH — do not compare"; exit 1; }
import pandas as pd, hashlib, sys
h = lambda p: hashlib.md5("|".join(pd.read_csv(p).sort_values("waveform_name").ground_truth.astype(str)).encode()).hexdigest()
ha, hb = h(sys.argv[1]), h(sys.argv[2])
print(f"[judge-chain-l1v2] GT hash new={ha[:12]} champion={hb[:12]} match={ha==hb}")
assert ha == hb
PY
echo "[judge-chain-l1v2] GT hash OK — judging"

# 3b. the judge client reads FIREWORKS_API_KEY from the environment; main's wrapper does not
#     cd into /volume/LLM_JUDGE (the old one did), so load the repo's .env explicitly.
set -a; . /volume/LLM_JUDGE/.env; set +a
[ -n "${FIREWORKS_API_KEY:-}" ] || { echo "[judge-chain-l1v2] FIREWORKS_API_KEY empty — ABORT"; exit 1; }

# 4. judge, 8 shards — with the PRE-MERGE wrapper (hazard R14 family, Sep 16 04:50): main's hardened
#    run_csv_llm_judge_sharded.sh expects a judge_eval.py that echoes `workflow_row_id`; the deployed
#    /volume/LLM_JUDGE (unchanged since Mar 2026, i.e. the judge behind the champion's recorded score)
#    does not, so every shard "fails" AFTER scoring. The legacy wrapper is the exact protocol of the
#    depth-2 / full-test / time-axis judge chains. Fresh OUT_DIR so the hardened run's raw files are
#    not merged by accident.
CSV="$GEN" OUTPUT=/volume/ECG_tokenizer/analysis/x1split_judge/judge_l1v2_s3000.json \
OUT_DIR=/volume/ECG_tokenizer/analysis/x1split_judge/l1v2_judge_shards_legacy \
SHARDS=8 MAX_PARALLEL=4 bash scripts/run_csv_llm_judge_sharded_legacy.sh
if [ -s /volume/ECG_tokenizer/analysis/x1split_judge/judge_l1v2_s3000.json ]; then
  echo "[judge-chain-l1v2] COMPLETE"
else
  echo "[judge-chain-l1v2] JUDGE FAILED"; exit 1     # hazard R8: never echo success / exit 0 on failure
fi
