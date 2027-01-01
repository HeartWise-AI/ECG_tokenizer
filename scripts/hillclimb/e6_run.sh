#!/usr/bin/env bash
# Run through run_when_gpu_free.sh 1,2,3. Never train twice into this run directory.
set -euo pipefail
umask 077
cd /volume/ECG_tokenizer
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[123]$ ]] || exit 2
DATA=/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt
D=$DATA/runs
RUN=$D/E6_outcomes
BASE=/media/data1/models/ECG_Tokenizer/hillclimb/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma
PY=/volume/DeepECG-Bench/.venv/bin/python
CFG=$RUN/train_config.yaml
export WANDB_MODE=offline WANDB_DIR="$RUN" WANDB_CONSOLE=off
export WANDB_RUN_GROUP=hillclimb WANDB_NAME=e6_outcomes
trap 'echo "E6_EXIT rc=$? $(TZ=America/Toronto date +%FT%T%Z)"' EXIT

# A no-clobber marker also protects against a second launch on a different device.
( set -C; echo "$$" > "$RUN/.started" )
echo "3a89d5cf14312d4cde17410dffb40e0bfa6ee5229ad1e050bcb82c784afdf7d5  $DATA/screens/E6/e6_outcomes_n512000_v1.parquet" | sha256sum --check
echo "c72bc8f375d9fc934204c6626a5712d638adf6c738d19841a4ccc539d65701b3  $BASE/fepo1gfw_20261226-201755/checkpoint_epoch_1.pt" | sha256sum --check
git rev-parse HEAD
bash scripts/hillclimb/e2_train.sh "$CFG" >"$RUN/train.log" 2>&1
echo E6_TRAIN_DONE
matches=()
for dir in "$BASE"/*; do
  if [[ -f "$dir/config.yaml" ]] && cmp -s "$CFG" "$dir/config.yaml"; then
    matches+=("$dir/checkpoint_epoch_1.pt")
  fi
done
[[ ${#matches[@]} -eq 1 && -s "${matches[0]}" ]] || { echo "Expected one E6 checkpoint"; exit 1; }
CKPT=${matches[0]}
sha256sum "$CKPT" | tee "$RUN/checkpoint.sha256"
bash scripts/hillclimb/e2_readout.sh "$CKPT" "$RUN" --readouts '' >"$RUN/decode.log" 2>&1
[[ $(wc -l < "$RUN/gen_A1.jsonl") == 22558 ]] || exit 1
echo E6_DECODE_DONE
"$PY" scripts/hillclimb/e2_score.py --run published="$D/E1_e4dw86nh/eval" \
  --run benchfmt="$D/E2_screen/benchfmt" --run rare_outcomes="$D/E3_screen/rare_outcomes" \
  --run more_steps="$D/E3_screen/more_steps" --run cycle3="$D/E4_chain/cycle3" \
  --run cycle4="$D/E4_chain/cycle4" --run e6="$RUN" --test e6 --base cycle4 --ref cycle3 \
  --out "$RUN/results" --title "E6 outcome sampling against matched control and starting checkpoint"
"$PY" -m scripts.hillclimb.e6 assess
echo E6_DONE
