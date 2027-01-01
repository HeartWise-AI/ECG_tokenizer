#!/usr/bin/env bash
# Experiment 1 (pre-registered 2026-12-21): smoke and environment check, then the evaluation set, then the
# threshold-fitting set. Runs on the GPU given by CUDA_VISIBLE_DEVICES. Each stage stops the chain if it fails.
set -euo pipefail
# GPU 0 of this server is kept free at Robert's request (2026-12-22): never start without an explicit card.
case ",${CUDA_VISIBLE_DEVICES:-}," in
  ",,") echo "[e1] CUDA_VISIBLE_DEVICES is not set: launch through run_when_gpu_free.sh 1,2,3" >&2; exit 2 ;;
  *",0,"*) echo "[e1] CUDA_VISIBLE_DEVICES names card 0, which is off limits" >&2; exit 2 ;;
esac
cd /volume/ECG_tokenizer
PY=.venv-hillclimb/bin/python
DATA=/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt
OUT=$DATA/runs/E1_e4dw86nh
export BASE_TOKENIZER_DIR=/workspace/.cache/huggingface/hub/models--google--medgemma-4b-it/snapshots/290cda5eeccbee130f987c4ad74a59ae6f196408
export HF_HUB_CACHE=/root/.cache/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$OUT" && chmod 700 "$DATA/runs" "$OUT"
echo "[e1] stage 1: smoke and reference check"
$PY scripts/hillclimb/e1_decoding_readout.py --qa $DATA/mhi_val_eval_benchfmt_qa_v1.parquet --out-dir $OUT/eval \
    --device 0 --smoke 2 --reference-n 40 --reference-min-match 0.9
echo "[e1] stage 2: evaluation set, arms A0 and A1, readouts"
$PY scripts/hillclimb/e1_decoding_readout.py --qa $DATA/mhi_val_eval_benchfmt_qa_v1.parquet --out-dir $OUT/eval --device 0
echo "[e1] stage 3: threshold-fitting set, outcome questions only"
$PY scripts/hillclimb/e1_decoding_readout.py --qa $DATA/mhi_val_fit_benchfmt_qa_v1.parquet --out-dir $OUT/fit --device 0 \
    --arms A1 --only-outcomes
echo "E1_ALL_DONE"
