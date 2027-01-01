#!/usr/bin/env bash
# Hill climb E2: decode one checkpoint on the selection set with the corrected decoding adopted in E1
# (no repetition penalty, no n-gram ban, 256 tokens for JSON), plus the LVEF and Yes/No readouts.
# Usage (through the queue, never card 0):
#   bash scripts/hillclimb/run_when_gpu_free.sh 1,2,3 bash scripts/hillclimb/e2_readout.sh <checkpoint.pt> <out-dir> [extra args]
set -euo pipefail
cd /volume/ECG_tokenizer
CKPT=${1:?checkpoint}; OUT=${2:?output folder}; shift 2
case ",${CUDA_VISIBLE_DEVICES:-}," in
  ",,") echo "[e2] CUDA_VISIBLE_DEVICES is not set: launch through run_when_gpu_free.sh 1,2,3" >&2; exit 2 ;;
  *",0,"*) echo "[e2] CUDA_VISIBLE_DEVICES names card 0, which is off limits" >&2; exit 2 ;;
esac
export BASE_TOKENIZER_DIR=/workspace/.cache/huggingface/hub/models--google--medgemma-4b-it/snapshots/290cda5eeccbee130f987c4ad74a59ae6f196408
export HF_HUB_CACHE=/root/.cache/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$OUT" && chmod 700 "$OUT"
.venv-hillclimb/bin/python scripts/hillclimb/e1_decoding_readout.py \
  --qa /media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/mhi_val_eval_benchfmt_qa_v1.parquet \
  --out-dir "$OUT" --checkpoint "$CKPT" --device 0 --arms A1 --readouts lvef,margin "$@"
echo "E2_READOUT_DONE"
