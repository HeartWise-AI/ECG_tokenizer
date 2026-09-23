#!/usr/bin/env bash
# NEXT-STEPS action #4: launch the time-axis + aux-endpoint-heads Stage-3 retrain on GPUs 0,1,2 (champion's
# exact recipe: batch 16 x accum 16 x 3 GPUs) once the GPU jobs queued on Sep 23 have exited (hazard R11:
# wait on processes by pattern, not PIDs). Smoke-tested Sep 23 (20 steps; all 3 heads receive gradient).
cd /volume/ECG_tokenizer
while pgrep -f "scripts/eval_judge_csv_trainprompt.py" >/dev/null || pgrep -f "scripts/afib_geval_readout.py" >/dev/null \
      || pgrep -f "scripts/chain_judge_q64.sh" >/dev/null; do sleep 300; done
# the q64 chain's judge step is API-only; GPUs are free once generation processes are gone
sleep 60
echo "[aux-heads-launch] GPUs free at $(date -u) — launching"
exec bash scripts/runner.sh --base_config config/llm_finetuning/medgemma/timeaxis_aux_endpoint_heads.yaml \
  --selected_gpus 0,1,2 --use_wandb true --run_mode train
