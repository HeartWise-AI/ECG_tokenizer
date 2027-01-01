#!/usr/bin/env bash
# Hill climb E3 screen: one arm end to end on the card named by CUDA_VISIBLE_DEVICES: train, then decode the
# end-of-pass checkpoint on the selection set. Usage (through the queue, never card 0):
#   bash scripts/hillclimb/run_when_gpu_free.sh 1,2,3 bash scripts/hillclimb/e3_arm.sh rare_outcomes|more_steps
set -euo pipefail
cd /volume/ECG_tokenizer
ARM=${1:?rare_outcomes or more_steps}
CONFIG=config/llm_finetuning/medgemma/hillclimb_e3_screen_${ARM}.yaml
RUNS=/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/E3_screen
BASE=/media/data1/models/ECG_Tokenizer/hillclimb/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma
TRAIN_FILE=$(grep '^train_dataset_path:' "$CONFIG" | sed 's/.*"\(.*\)"/\1/')
mkdir -p "$RUNS/$ARM" && chmod 700 "$RUNS" "$RUNS/$ARM"
MARK=$RUNS/$ARM/.started; touch "$MARK"
bash scripts/hillclimb/e2_train.sh "$CONFIG"
DIR=""
for cfg in $(find "$BASE" -maxdepth 2 -name config.yaml -newer "$MARK" 2>/dev/null); do
  if grep -q "$TRAIN_FILE" "$cfg"; then DIR=$(dirname "$cfg"); fi
done
CKPT=$DIR/checkpoint_epoch_1.pt
if [ -z "$DIR" ] || [ ! -f "$CKPT" ]; then echo "[e2] no end-of-pass checkpoint found for arm $ARM (folder '$DIR')" >&2; echo "E3_ARM_FAILED"; exit 1; fi
echo "[e2] arm $ARM checkpoint $CKPT sha256 $(sha256sum "$CKPT" | cut -d' ' -f1)"
echo "$CKPT" > "$RUNS/$ARM/checkpoint_path.txt"
bash scripts/hillclimb/e2_readout.sh "$CKPT" "$RUNS/$ARM"
echo "E3_ARM_DONE $ARM"
