#!/usr/bin/env bash
# Hill climb E2 screen: one training arm on the single GPU named by CUDA_VISIBLE_DEVICES.
# Usage (always through the queue, never on card 0):
#   bash scripts/hillclimb/run_when_gpu_free.sh 1,2,3 bash scripts/hillclimb/e2_train.sh <config.yaml>
# Unlike scripts/runner.sh this does not edit the config file and uses the hill-climb environment.
set -euo pipefail
cd /volume/ECG_tokenizer
CONFIG=${1:?config path}
# GPU 0 of this server is kept free at Robert's request (2026-12-22): never start without an explicit card.
case ",${CUDA_VISIBLE_DEVICES:-}," in
  ",,") echo "[e2] CUDA_VISIBLE_DEVICES is not set: launch through run_when_gpu_free.sh 1,2,3" >&2; exit 2 ;;
  *",0,"*) echo "[e2] CUDA_VISIBLE_DEVICES names card 0, which is off limits" >&2; exit 2 ;;
esac
export PYTHON_EXEC=/volume/ECG_tokenizer/.venv-hillclimb/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 NCCL_DEBUG=WARNING TOKENIZERS_PARALLELISM=false
PORT=$((29500 + RANDOM % 400))
echo "[e2] $(TZ=America/Toronto date '+%Y-%m-%d %H:%M ET') config $CONFIG on GPU $CUDA_VISIBLE_DEVICES, port $PORT"
"$PYTHON_EXEC" -m torch.distributed.run --nproc_per_node=1 --master_port=$PORT --nnodes=1 --node_rank=0 \
  scripts/main.py --base_config "$CONFIG"
echo "[e2] $(TZ=America/Toronto date '+%Y-%m-%d %H:%M ET') training ended"
echo "E2_TRAIN_DONE"
