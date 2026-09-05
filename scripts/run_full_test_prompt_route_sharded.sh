#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/volume/ECG_tokenizer}
TEST_PARQUET=${TEST_PARQUET:-$ROOT/output/combined_test_qa_m25k_h25k.parquet}
ROUTE_METADATA=${ROUTE_METADATA:-$ROOT/analysis/rlvr_eval/prompt_route_v4_3src_strict_interp_v2_120_gate/route_metadata.json}

CKPT_V2=${CKPT_V2:-$ROOT/checkpoints/grpo_corrected_regression_from_e4d_v2/best_model.pt}
CKPT_GATE_FAIL=${CKPT_GATE_FAIL:-$ROOT/checkpoints/grpo_corrected_regression_from_e4d_gate_failures_v1/best_model.pt}
CKPT_RFT_FOCUS=${CKPT_RFT_FOCUS:-$ROOT/checkpoints/rft_120_gate_focus_from_grpo_v2_v1/best_model.pt}

OUT_DIR=${OUT_DIR:-$ROOT/analysis/rlvr_eval/full_test_prompt_route_v4_3src_sharded_128tok}
BASE_JUDGE=${BASE_JUDGE:-$ROOT/analysis/rlvr_eval/full_test_e4d_baseline_sharded_128tok/judge_baseline_full_sharded_128tok.json}
COMPARE_DIR=${COMPARE_DIR:-$ROOT/analysis/rlvr_eval/full_test_prompt_route_v4_3src_compare_128tok}

MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-128}
BATCH_SIZE=${BATCH_SIZE:-8}
GENERATION_MICROBATCH_SIZE=${GENERATION_MICROBATCH_SIZE:-1}
FLUSH_EVERY=${FLUSH_EVERY:-256}
SHARDS_PER_SOURCE=${SHARDS_PER_SOURCE:-12}
GPUS=${GPUS:-0,2}
JOBS_PER_GPU=${JOBS_PER_GPU:-1}
PYTHON=${PYTHON:-/opt/conda/bin/python}
JUDGE_DIR=${JUDGE_DIR:-/volume/LLM_JUDGE}

GATE_SUMMARY=${GATE_SUMMARY:-}
GATE_GENERATIONS_CSV=${GATE_GENERATIONS_CSV:-}
GATE_BASELINE=${GATE_BASELINE:-0.6582121053549624}
GATE_TARGET_DELTA=${GATE_TARGET_DELTA:-0.10}
GATE_TARGET_SCORE=${GATE_TARGET_SCORE:-0.75}
GATE_ROWS=${GATE_ROWS:-120}
ALLOW_FULL_TEST_WITHOUT_GATE=${ALLOW_FULL_TEST_WITHOUT_GATE:-0}

IFS=',' read -r -a GPU_ARRAY <<< "$GPUS"
if [[ ${#GPU_ARRAY[@]} -eq 0 ]]; then
  echo "[prompt-route-full] GPUS is empty" >&2
  exit 1
fi
MAX_PARALLEL=${MAX_PARALLEL:-$(( ${#GPU_ARRAY[@]} * JOBS_PER_GPU ))}

mkdir -p "$OUT_DIR" "$COMPARE_DIR"
SHARD_DIR="$OUT_DIR/shards"
MERGED_CSV="$OUT_DIR/generations_prompt_route_full_sharded_128tok.csv"
FINAL_JUDGE="$OUT_DIR/judge_prompt_route_full_sharded_128tok.json"

echo "[prompt-route-full] root=$ROOT"
echo "[prompt-route-full] test_parquet=$TEST_PARQUET"
echo "[prompt-route-full] route_metadata=$ROUTE_METADATA"
echo "[prompt-route-full] out_dir=$OUT_DIR"
echo "[prompt-route-full] gpus=$GPUS max_parallel=$MAX_PARALLEL shards_per_source=$SHARDS_PER_SOURCE"

if [[ "$ALLOW_FULL_TEST_WITHOUT_GATE" != "1" ]]; then
  GATE_SUMMARY="$GATE_SUMMARY" GATE_GENERATIONS_CSV="$GATE_GENERATIONS_CSV" \
  GATE_BASELINE="$GATE_BASELINE" GATE_TARGET_DELTA="$GATE_TARGET_DELTA" \
  GATE_TARGET_SCORE="$GATE_TARGET_SCORE" GATE_ROWS="$GATE_ROWS" \
  "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

summary_path = os.environ.get("GATE_SUMMARY", "").strip()
if not summary_path:
    raise SystemExit(
        "[prompt-route-full] refusing full test: set GATE_SUMMARY to the "
        "passing 120-row route judge summary, or set "
        "ALLOW_FULL_TEST_WITHOUT_GATE=1 for an intentional manual override."
    )
summary = Path(summary_path)
if not summary.exists():
    raise SystemExit(f"[prompt-route-full] gate summary missing: {summary}")

with summary.open() as f:
    data = json.load(f)
root = data.get("aggregates", data)
score = float(root["overall_score"])
baseline = float(os.environ["GATE_BASELINE"])
target_delta = float(os.environ["GATE_TARGET_DELTA"])
target_score = float(os.environ["GATE_TARGET_SCORE"])
threshold = max(baseline + target_delta, target_score)
if score < threshold:
    raise SystemExit(
        f"[prompt-route-full] refusing full test: gate score {score:.4f} "
        f"< required {threshold:.4f}"
    )

csv_path = Path(os.environ.get("GATE_GENERATIONS_CSV", "").strip())
if not csv_path.exists():
    raise SystemExit(f"[prompt-route-full] gate generations CSV missing: {csv_path}")
df = pd.read_csv(csv_path)
want_rows = int(os.environ["GATE_ROWS"])
if len(df) != want_rows:
    raise SystemExit(
        f"[prompt-route-full] refusing full test: gate CSV rows {len(df)} "
        f"!= required {want_rows}"
    )
path_col = "waveform_path" if "waveform_path" in df.columns else (
    "signal_path" if "signal_path" in df.columns else None
)
if path_col is None:
    raise SystemExit("[prompt-route-full] refusing full test: no signal path column")
not_test = [p for p in df[path_col].astype(str).tolist() if "/test/" not in p]
if not_test:
    raise SystemExit(
        "[prompt-route-full] refusing full test: gate CSV is not all TEST rows; "
        f"first non-test path={not_test[0]}"
    )
print(
    f"[prompt-route-full] gate passed: score={score:.4f} >= {threshold:.4f}; "
    f"rows={len(df)} all TEST"
)
PY
else
  echo "[prompt-route-full] WARNING: bypassing 120-row gate due to ALLOW_FULL_TEST_WITHOUT_GATE=1"
fi

"$PYTHON" - "$TEST_PARQUET" "$ROUTE_METADATA" "$SHARD_DIR" "$SHARDS_PER_SOURCE" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

test_parquet = Path(sys.argv[1])
route_metadata = Path(sys.argv[2])
shard_dir = Path(sys.argv[3])
n_shards = int(sys.argv[4])
shard_dir.mkdir(parents=True, exist_ok=True)

with route_metadata.open() as f:
    meta = json.load(f)
route = {
    (item["prompt_category"], item["prompt"]): item["source"]
    for item in meta.get("route_stats", [])
}
valid_sources = {"v2", "gate_fail", "rft_focus"}

df = pd.read_parquet(test_parquet).copy()
df["source_row_idx"] = np.arange(len(df), dtype=np.int64)
df["route_source"] = [
    route.get((str(cat), str(prompt)), "v2")
    for cat, prompt in zip(df["prompt_category"], df["prompt"])
]
bad = sorted(set(df["route_source"]) - valid_sources)
if bad:
    raise SystemExit(f"unknown route sources in metadata: {bad}")

manifest = {
    "test_parquet": str(test_parquet),
    "route_metadata": str(route_metadata),
    "rows": int(len(df)),
    "shards_per_source": n_shards,
    "source_counts": {k: int(v) for k, v in Counter(df["route_source"]).items()},
    "items": [],
}
for source, sub in df.groupby("route_source", sort=True):
    source_dir = shard_dir / source
    source_dir.mkdir(parents=True, exist_ok=True)
    for shard_idx in range(n_shards):
        part = sub.iloc[np.arange(shard_idx, len(sub), n_shards)].reset_index(drop=True)
        if len(part) == 0:
            continue
        path = source_dir / f"shard_{shard_idx:03d}.parquet"
        part.to_parquet(path, index=False)
        manifest["items"].append({
            "source": source,
            "shard_idx": int(shard_idx),
            "path": str(path),
            "rows": int(len(part)),
        })

(shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps({
    "rows": len(df),
    "source_counts": manifest["source_counts"],
    "shard_items": len(manifest["items"]),
}, indent=2))
PY

csv_complete() {
  local csv_path=$1
  local parquet_path=$2
  [[ -s "$csv_path" ]] || return 1
  "$PYTHON" - "$csv_path" "$parquet_path" <<'PY'
import sys
import pandas as pd

csv_path, parquet_path = sys.argv[1], sys.argv[2]
try:
    got = len(pd.read_csv(csv_path))
    want = len(pd.read_parquet(parquet_path, columns=["prompt_category"]))
except Exception:
    raise SystemExit(1)
raise SystemExit(0 if got == want else 1)
PY
}

ckpt_for_source() {
  case "$1" in
    v2) echo "$CKPT_V2" ;;
    gate_fail) echo "$CKPT_GATE_FAIL" ;;
    rft_focus) echo "$CKPT_RFT_FOCUS" ;;
    *) echo "[prompt-route-full] unknown source: $1" >&2; return 1 ;;
  esac
}

run_generation_shard() {
  local source=$1
  local gpu=$2
  local shard_path=$3
  local shard_tag=$4
  local source_out_dir="$OUT_DIR/$source"
  local label="prompt_route_${source}_shard_${shard_tag}"
  local csv_path="$source_out_dir/generations_${label}.csv"
  local log_path="$source_out_dir/run_generation_shard_${shard_tag}.log"
  local ckpt
  ckpt=$(ckpt_for_source "$source")

  mkdir -p "$source_out_dir"
  if csv_complete "$csv_path" "$shard_path"; then
    echo "[prompt-route-full] $source shard $shard_tag complete; skipping"
    return 0
  fi

  echo "[prompt-route-full] starting $source shard $shard_tag on GPU $gpu"
  CUDA_VISIBLE_DEVICES="$gpu" ECG_BERT_DEVICE=cuda:0 PYTHONPATH="$ROOT" \
    "$PYTHON" -u "$ROOT/scripts/rlvr_eval_subset.py" \
      --checkpoint "$ckpt" \
      --subset_parquet "$shard_path" \
      --output_dir "$source_out_dir" \
      --device cuda:0 \
      --max_new_tokens "$MAX_NEW_TOKENS" \
      --batch_size "$BATCH_SIZE" \
      --group_by_prompt \
      --generation_microbatch_size "$GENERATION_MICROBATCH_SIZE" \
      --flush_every "$FLUSH_EVERY" \
      --resume_partial \
      --label "$label" \
      > "$log_path" 2>&1
}

if ! csv_complete "$MERGED_CSV" "$TEST_PARQUET"; then
  mapfile -t ITEMS < <("$PYTHON" - "$SHARD_DIR/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
for item in manifest["items"]:
    print(f"{item['source']}\t{item['shard_idx']:03d}\t{item['path']}")
PY
)
  job_idx=0
  for item in "${ITEMS[@]}"; do
    IFS=$'\t' read -r source shard_tag shard_path <<< "$item"
    while [[ $(jobs -rp | wc -l) -ge $MAX_PARALLEL ]]; do
      wait -n
    done
    gpu=${GPU_ARRAY[$((job_idx % ${#GPU_ARRAY[@]}))]}
    run_generation_shard "$source" "$gpu" "$shard_path" "$shard_tag" &
    job_idx=$((job_idx + 1))
  done
  wait

  "$PYTHON" - "$TEST_PARQUET" "$OUT_DIR" "$SHARD_DIR/manifest.json" "$MERGED_CSV" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

test_parquet = Path(sys.argv[1])
out_dir = Path(sys.argv[2])
manifest = json.loads(Path(sys.argv[3]).read_text())
merged_csv = Path(sys.argv[4])

frames = []
for item in manifest["items"]:
    source = item["source"]
    shard_idx = int(item["shard_idx"])
    path = out_dir / source / f"generations_prompt_route_{source}_shard_{shard_idx:03d}.csv"
    if not path.exists():
        raise SystemExit(f"missing shard CSV: {path}")
    frame = pd.read_csv(path)
    frame["route_source"] = source
    frames.append(frame)

df = pd.concat(frames, ignore_index=True)
want = len(pd.read_parquet(test_parquet, columns=["prompt_category"]))
if len(df) != want:
    raise SystemExit(f"row count mismatch: got {len(df)} want {want}")
if df["source_row_idx"].duplicated().any():
    dup = df.loc[df["source_row_idx"].duplicated(), "source_row_idx"].iloc[0]
    raise SystemExit(f"duplicate source_row_idx: {dup}")
missing = set(range(want)) - set(df["source_row_idx"].astype(int).tolist())
if missing:
    raise SystemExit(f"missing source rows: first={min(missing)} count={len(missing)}")
df = df.sort_values("source_row_idx").reset_index(drop=True)
df.to_csv(merged_csv, index=False)
print(f"[prompt-route-full] merged route generations: {merged_csv} rows={len(df)}")
PY
else
  echo "[prompt-route-full] merged generation exists; skipping generation"
fi

if [[ -s "$FINAL_JUDGE" ]]; then
  echo "[prompt-route-full] judge exists for $FINAL_JUDGE; skipping"
else
  echo "[prompt-route-full] starting LLM judge for $MERGED_CSV"
  (cd "$JUDGE_DIR" && "$PYTHON" judge_eval.py \
    --csv "$MERGED_CSV" \
    --output "$FINAL_JUDGE") > "$OUT_DIR/run_judge.log" 2>&1
fi

BASE_JUDGE="$BASE_JUDGE" FINAL_JUDGE="$FINAL_JUDGE" COMPARE_DIR="$COMPARE_DIR" \
ROUTE_METADATA="$ROUTE_METADATA" TEST_PARQUET="$TEST_PARQUET" "$PYTHON" - <<'PY'
import json
import os
from pathlib import Path

import pandas as pd

base_judge = Path(os.environ["BASE_JUDGE"])
final_judge = Path(os.environ["FINAL_JUDGE"])
compare_dir = Path(os.environ["COMPARE_DIR"])
compare_dir.mkdir(parents=True, exist_ok=True)
if not base_judge.exists():
    raise SystemExit(f"baseline judge missing: {base_judge}")

def load_summary(path: Path) -> dict:
    with path.open() as f:
        data = json.load(f)
    agg = data.get("aggregates", data)
    return {
        "overall_score": float(agg["overall_score"]),
        "category_aggregates": {
            k: {"count": v.get("count"), "mean_score": v.get("mean_score")}
            for k, v in agg.get("category_aggregates", {}).items()
        },
    }

base = load_summary(base_judge)
final = load_summary(final_judge)
rows = []
for cat in sorted(set(base["category_aggregates"]) | set(final["category_aggregates"])):
    b = base["category_aggregates"].get(cat, {})
    f = final["category_aggregates"].get(cat, {})
    bs = b.get("mean_score")
    fs = f.get("mean_score")
    rows.append({
        "prompt_category": cat,
        "count_baseline": b.get("count"),
        "count_final": f.get("count"),
        "baseline_mean": bs,
        "final_mean": fs,
        "delta": None if bs is None or fs is None else fs - bs,
    })

comparison = {
    "test_parquet": os.environ["TEST_PARQUET"],
    "route_metadata": os.environ["ROUTE_METADATA"],
    "baseline_judge": str(base_judge),
    "final_judge": str(final_judge),
    "baseline_score": base["overall_score"],
    "final_score": final["overall_score"],
    "delta": final["overall_score"] - base["overall_score"],
}
(compare_dir / "comparison_summary.json").write_text(json.dumps(comparison, indent=2))
pd.DataFrame(rows).to_csv(compare_dir / "comparison_by_category.csv", index=False)
print(json.dumps({
    "baseline_overall": base["overall_score"],
    "final_overall": final["overall_score"],
    "overall_delta": comparison["delta"],
    "comparison_dir": str(compare_dir),
}, indent=2))
PY

echo "[prompt-route-full] complete"
