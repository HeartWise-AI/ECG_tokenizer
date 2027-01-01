#!/usr/bin/env bash
# Locked, one-shot local evaluation. The CLI resumes unfinished chunks before scoring.
set -euo pipefail
umask 077
cd /volume/ECG_tokenizer
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[123]$ ]] || exit 2
BENCH=/volume/DeepECG-Bench
DATA=/media/data1/datasets/DeepECG-Bench/physionet_1.0.0
RUN=/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/E4_locked
CLI=$BENCH/.venv/bin/deepecg-bench
export BASE_TOKENIZER_DIR=/workspace/.cache/huggingface/hub/models--google--medgemma-4b-it/snapshots/290cda5eeccbee130f987c4ad74a59ae6f196408
export HF_HUB_CACHE=/root/.cache/huggingface/transformers HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1
trap 'echo "E4_TEST_EXIT rc=$? $(TZ=America/Toronto date +%FT%T%Z)"' EXIT
mkdir -p "$RUN"
exec 8>"$RUN/test.lock"
flock -n 8 || exit 1
[[ ! -e "$RUN/.scoring" ]] || { echo "Already entered scoring. Do not rerun."; exit 1; }
[[ $(git -C "$BENCH" rev-parse HEAD) == a453a3c41221ced4e821c883579d72db96103ae9 ]] || exit 1
git -C "$BENCH" diff --quiet HEAD -- src/deepecg_bench || exit 1
git rev-parse HEAD
"$CLI" doctor --data "$DATA" --json >"$RUN/doctor.json"
model=scripts.hillclimb.locked_e4:LockedE4
run_model() {
  PYTHONPATH="$BENCH/src:$PWD" .venv-hillclimb/bin/python -m deepecg_bench.cli "$@" --model "$model" --json
}
run_model dry-run --questions-per-type 1 >"$RUN/dry.json"
run_model run --data "$DATA" --out "$RUN/raw"
"$CLI" collect --out "$RUN/raw" --data "$DATA" --json
"$CLI" validate --answers "$RUN/raw/answers.parquet" --release "$DATA" --json
( set -C; echo "$$" >"$RUN/.scoring" )
"$CLI" evaluate --release "$DATA" --answers "$RUN/raw/answers.parquet" --name locked_e4 \
  --replicates 1000 --out "$RUN/results" --json >"$RUN/evaluate.json"
test -s "$RUN/results/summary.csv"
echo E4_LOCKED_DONE
