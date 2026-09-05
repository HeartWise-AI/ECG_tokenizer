#!/usr/bin/env bash
# Does the DISCRETE bottleneck destroy temporal localisation?
# Runs the Step-3.1 MIL axis probe on z reconstructed from the first k codebooks.
# If mil_time collapses toward mil_chan as k falls, the channel-major token layout is
# what costs us localisation (TOKENIZER_TIME_AXIS.md §2). If mil_time holds, that
# explanation is wrong and a time-major tokenizer is not justified by this argument.
set -u
cd /volume/ECG_tokenizer
DEV="${DEV:-2}"; N="${N:-10000}"
for d in 1 2 4 8; do
  out=analysis/tokenizer_axis_probe/axis_probe_X1_SPLIT_d${d}.json
  [ -s "$out" ] && { echo "[axis] depth $d exists, skip"; continue; }
  PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/probe_axis_views.py \
    --ckpt checkpoints/x1_split/tokenizer_aux_final.pt --tag X1_SPLIT \
    --device "$DEV" --n "$N" --rvq_depth "$d" > logs/axis_depth_${d}.log 2>&1 \
    && echo "[axis] depth $d done" || echo "[axis] depth $d FAILED (see logs/axis_depth_${d}.log)"
done
echo "[axis] COMPLETE"
