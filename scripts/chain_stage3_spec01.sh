#!/usr/bin/env bash
# Chain: wait for the spectral Stage-1 (k5osz5he) epoch-10 checkpoint, then launch the MedGemma
# Stage-3 retrain on GPUs 0,1 (GPU 2 holds the tail-only Stage-1 chain).  Hazard R11: wait on the
# ARTIFACT, never on a setsid PID.
set -u
cd /volume/ECG_tokenizer
CKPT=checkpoints/ECG_Text_Stage1/ecg_text_stage1_x1spec01v2_cb8_fulletg_timeaxis/k5osz5he_20260910-022732/checkpoints/stage1_last_epoch_010.pt
while [ ! -f "$CKPT" ]; do
  if ! pgrep -f "spec01v2_cb8_fullETG_timeaxis" >/dev/null; then echo "[chain] Stage-1 process gone before epoch 10 — ABORT"; exit 1; fi
  sleep 300
done
sleep 120   # let the writer flush
echo "[chain] Stage-1 epoch-10 checkpoint present $(date -u)"
python - <<'PY'
import torch, sys
p="checkpoints/ECG_Text_Stage1/ecg_text_stage1_x1spec01v2_cb8_fulletg_timeaxis/k5osz5he_20260910-022732/checkpoints/stage1_last_epoch_010.pt"
sd=torch.load(p, map_location="cpu", weights_only=False)
print("[chain] ckpt keys:", list(sd)[:6], "| epoch:", sd.get("epoch"))
PY
touch /volume/ECG_tokenizer/logs/.spec01_stage3_started
MASTER_PORT=29723 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  bash scripts/runner.sh --base_config config/llm_finetuning/medgemma/spec01v2_cb8_timeaxis_retrain.yaml \
  --selected_gpus 0,1 --use_wandb true --run_mode train > logs/medgemma_spec01v2.log 2>&1
echo "[chain] Stage-3 exited $(date -u)"
