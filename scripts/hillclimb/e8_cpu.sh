#!/usr/bin/env bash
set -euo pipefail
umask 077
cd /volume/ECG_tokenizer
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export BASE_TOKENIZER_DIR=/workspace/.cache/huggingface/hub/models--google--medgemma-4b-it/snapshots/290cda5eeccbee130f987c4ad74a59ae6f196408
export HF_HUB_CACHE=/root/.cache/huggingface/transformers
export PYTHONPATH=/volume/DeepECG-Bench/src:$PWD OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
trap 'echo "E8_EXIT rc=$? $(TZ=America/Toronto date +%FT%T%Z)"' EXIT
nice -n 15 .venv-hillclimb/bin/python -u -m scripts.hillclimb.e8_findings "$@"
