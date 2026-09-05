#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/volume/ECG_tokenizer}
PYTHON_BIN=${PYTHON_BIN:-/opt/conda/bin/python}
CHECKPOINT=${CHECKPOINT:-${ROOT}/checkpoints/grpo_corrected_regression_from_e4d_gate_failures_v1/best_model.pt}
SMOKE_DIR=${SMOKE_DIR:-${ROOT}/analysis/rlvr_eval/grpo_gate_fail_best_1000_gpu2}
SMOKE_SUBSET=${SMOKE_SUBSET:-${SMOKE_DIR}/subset_1000.parquet}
SMOKE_LABEL=${SMOKE_LABEL:-grpo_gate_fail_best_1000_gpu2}
FULL_DIR=${FULL_DIR:-${ROOT}/analysis/rlvr_eval/grpo_gate_fail_best_full_gpu2}
FULL_SUBSET=${FULL_SUBSET:-${ROOT}/output/combined_test_qa_m25k_h25k.parquet}
FULL_LABEL=${FULL_LABEL:-grpo_gate_fail_best_full_gpu2}
PROBE_FILE=${PROBE_FILE:-/media/data1/datasets/MIMIC-IV/adjusted_signals/test/48291868.npy}
WAIT_SECONDS=${WAIT_SECONDS:-300}
PROBE_TIMEOUT=${PROBE_TIMEOUT:-15s}
GEN_TIMEOUT=${GEN_TIMEOUT:-8h}
BATCH_SIZE=${BATCH_SIZE:-8}
FLUSH_EVERY=${FLUSH_EVERY:-50}

mkdir -p "${SMOKE_DIR}" "${FULL_DIR}"

log() {
  printf '[%(%Y-%m-%dT%H:%M:%SZ)T] %s\n' -1 "$*"
}

wait_for_data() {
  while true; do
    if timeout "${PROBE_TIMEOUT}" dd "if=${PROBE_FILE}" of=/dev/null bs=512k count=1 status=none; then
      log "data probe ok: ${PROBE_FILE}"
      return 0
    fi
    log "data probe failed; sleeping ${WAIT_SECONDS}s"
    sleep "${WAIT_SECONDS}"
  done
}

validate_generations() {
  local csv_path=$1
  local expected_rows=$2
  "${PYTHON_BIN}" - "${csv_path}" "${expected_rows}" <<'PY'
import sys
import pandas as pd

path = sys.argv[1]
expected = int(sys.argv[2])
df = pd.read_csv(path)
errors = df["generation"].astype(str).str.startswith("[ERROR:").sum()
empty = df["generation"].isna().sum() + (df["generation"].astype(str).str.len() == 0).sum()
print(f"rows={len(df)} expected={expected} errors={errors} empty={empty}")
if len(df) != expected or errors or empty:
    raise SystemExit(1)
PY
}

run_generation_until_complete() {
  local output_dir=$1
  local subset_parquet=$2
  local label=$3
  local expected_rows=$4
  local flush_every=$5
  local csv_path="${output_dir}/generations_${label}.csv"

  while true; do
    if [[ -f "${csv_path}" ]] && validate_generations "${csv_path}" "${expected_rows}"; then
      log "generation complete: ${csv_path}"
      return 0
    fi

    wait_for_data
    log "starting/resuming generation label=${label}"
    cd "${ROOT}"
    set +e
    CUDA_VISIBLE_DEVICES=2 ECG_BERT_DEVICE=cuda:0 PYTHONPATH="${ROOT}" \
      timeout "${GEN_TIMEOUT}" "${PYTHON_BIN}" -u "${ROOT}/scripts/rlvr_eval_subset.py" \
        --checkpoint "${CHECKPOINT}" \
        --subset_parquet "${subset_parquet}" \
        --output_dir "${output_dir}" \
        --device cuda:0 \
        --max_new_tokens 128 \
        --batch_size "${BATCH_SIZE}" \
        --group_by_prompt \
        --generation_microbatch_size 1 \
        --flush_every "${flush_every}" \
        --resume_partial \
        --label "${label}"
    rc=$?
    set -e
    log "generation command exited rc=${rc} label=${label}"
    if [[ -f "${csv_path}" ]] && validate_generations "${csv_path}" "${expected_rows}"; then
      log "generation complete after rc=${rc}: ${csv_path}"
      return 0
    fi
    log "generation incomplete; will retry after data probe"
  done
}

run_judge_if_needed() {
  local output_dir=$1
  local label=$2
  local csv_path="${output_dir}/generations_${label}.csv"
  local judge_path="${output_dir}/judge_${label}.json"

  if [[ -f "${judge_path}" ]]; then
    log "judge already exists: ${judge_path}"
    return 0
  fi
  log "starting judge label=${label}"
  cd /volume/LLM_JUDGE
  "${PYTHON_BIN}" -u judge_eval.py \
    --csv "${csv_path}" \
    --output "${judge_path}" \
    --checkpoint-interval 500 \
    --verbose
  cd "${ROOT}"
  log "judge complete: ${judge_path}"
}

main() {
  log "GRPO GPU2 eval pipeline starting"
  run_generation_until_complete "${SMOKE_DIR}" "${SMOKE_SUBSET}" "${SMOKE_LABEL}" 1000 "${FLUSH_EVERY}"
  run_judge_if_needed "${SMOKE_DIR}" "${SMOKE_LABEL}"
  run_generation_until_complete "${FULL_DIR}" "${FULL_SUBSET}" "${FULL_LABEL}" 49776 256
  run_judge_if_needed "${FULL_DIR}" "${FULL_LABEL}"
  log "GRPO GPU2 eval pipeline complete"
}

main "$@"
