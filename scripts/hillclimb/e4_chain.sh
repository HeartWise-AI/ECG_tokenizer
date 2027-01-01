#!/usr/bin/env bash
# Hill climb E4: a chain of 2,000-step cycles on the card named by CUDA_VISIBLE_DEVICES. Each cycle starts from
# the end-of-pass checkpoint of the previous one and trains on its own file. When a cycle's training ends, its
# decoding on the selection set is queued in a separate tmux session (any free card among 1, 2, 3), and the next
# cycle starts on this card. Usage (through the queue, never card 0):
#   bash scripts/hillclimb/run_when_gpu_free.sh 1,2,3 bash scripts/hillclimb/e4_chain.sh <start checkpoint> <cycle> [<cycle> ...]
set -euo pipefail
cd /volume/ECG_tokenizer
PREV=${1:?checkpoint the first cycle starts from}; shift
[ $# -ge 1 ] || { echo "[e4] no cycle given" >&2; exit 2; }
TEMPLATE=config/llm_finetuning/medgemma/hillclimb_e4_chain_cycle3.yaml
DATA=/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt
RUNS=$DATA/runs/E4_chain
BASE=/media/data1/models/ECG_Tokenizer/hillclimb/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma
now() { TZ=America/Toronto date '+%Y-%m-%d %H:%M ET'; }
mkdir -p "$RUNS" && chmod 700 "$RUNS"
for K in "$@"; do
  FILE=$DATA/screens/E4/e4_chain_cycle${K}_n512000_v3.parquet
  [ -f "$FILE" ] || { echo "[e4] no training file for cycle $K: $FILE" >&2; echo "E4_CHAIN_FAILED"; exit 1; }
  [ -f "$PREV" ] || { echo "[e4] no checkpoint to start cycle $K from: $PREV" >&2; echo "E4_CHAIN_FAILED"; exit 1; }
  mkdir -p "$RUNS/cycle$K" && chmod 700 "$RUNS/cycle$K"
  CFG=$RUNS/cycle$K/train_config.yaml
  sed -e "s#^resume_checkpoint_path:.*#resume_checkpoint_path: !!str \"$PREV\"#" -e "s#^train_dataset_path:.*#train_dataset_path: \"$FILE\"#" "$TEMPLATE" > "$CFG"
  [ "$(grep -c "^resume_checkpoint_path: !!str \"$PREV\"$" "$CFG")" = 1 ] && [ "$(grep -c "^train_dataset_path: \"$FILE\"$" "$CFG")" = 1 ] \
    || { echo "[e4] cycle $K: the config was not rewritten as expected" >&2; echo "E4_CHAIN_FAILED"; exit 1; }
  echo "[e4] $(now) cycle $K starts from $PREV"
  MARK=$RUNS/cycle$K/.started; touch "$MARK"
  bash scripts/hillclimb/e2_train.sh "$CFG"
  DIR=""
  for cfg in $(find "$BASE" -maxdepth 2 -name config.yaml -newer "$MARK" 2>/dev/null); do
    if grep -q "$FILE" "$cfg"; then DIR=$(dirname "$cfg"); fi
  done
  CKPT=$DIR/checkpoint_epoch_1.pt
  if [ -z "$DIR" ] || [ ! -f "$CKPT" ]; then echo "[e4] no end-of-pass checkpoint found for cycle $K (folder '$DIR')" >&2; echo "E4_CHAIN_FAILED"; exit 1; fi
  echo "[e4] $(now) cycle $K checkpoint $CKPT sha256 $(sha256sum "$CKPT" | cut -d' ' -f1)"
  echo "$CKPT" > "$RUNS/cycle$K/checkpoint_path.txt"
  # Decoding waits 5 minutes so that the next cycle already holds this card when the queue looks for a free one.
  tmux new-session -d -s "e4_dec$K" "cd /volume/ECG_tokenizer && sleep 300 && bash scripts/hillclimb/run_when_gpu_free.sh 1,2,3 bash scripts/hillclimb/e2_readout.sh $CKPT $RUNS/cycle$K 2>&1 | tee -a $RUNS/cycle${K}_readout.log"
  echo "[e4] $(now) cycle $K decoding queued in tmux e4_dec$K"
  echo "E4_CYCLE_TRAINED $K"
  PREV=$CKPT
done
echo "E4_CHAIN_DONE"
