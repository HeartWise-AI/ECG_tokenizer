#!/usr/bin/env bash
set -euo pipefail

ROOT=${ROOT:-/volume/ECG_tokenizer}
PYTHON=${PYTHON:-/opt/conda/bin/python}
JUDGE_DIR=${JUDGE_DIR:-/volume/LLM_JUDGE}

CSV=${CSV:?set CSV to the self-contained generations CSV}
OUTPUT=${OUTPUT:?set OUTPUT to the merged judge JSON path}
OUT_DIR=${OUT_DIR:-$(dirname "$OUTPUT")/judge_shards}
SHARDS=${SHARDS:-16}
MAX_PARALLEL=${MAX_PARALLEL:-4}
CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL:-250}

mkdir -p "$OUT_DIR"
SHARD_DIR="$OUT_DIR/csv"
JUDGE_SHARD_DIR="$OUT_DIR/judge"
mkdir -p "$SHARD_DIR" "$JUDGE_SHARD_DIR"

echo "[judge-sharded] csv=$CSV"
echo "[judge-sharded] output=$OUTPUT"
echo "[judge-sharded] out_dir=$OUT_DIR shards=$SHARDS max_parallel=$MAX_PARALLEL"

"$PYTHON" - "$CSV" "$SHARD_DIR" "$SHARDS" <<'PY'
import json
import sys
from pathlib import Path

import pandas as pd

csv_path = Path(sys.argv[1])
shard_dir = Path(sys.argv[2])
n_shards = int(sys.argv[3])
shard_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(csv_path)
manifest = {
    "csv": str(csv_path),
    "rows": int(len(df)),
    "shards": n_shards,
    "items": [],
}
for shard_idx in range(n_shards):
    part = df.iloc[shard_idx::n_shards].reset_index(drop=True)
    path = shard_dir / f"shard_{shard_idx:03d}.csv"
    part.to_csv(path, index=False)
    manifest["items"].append({
        "shard_idx": shard_idx,
        "path": str(path),
        "rows": int(len(part)),
    })

(shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps({
    "rows": manifest["rows"],
    "shards": n_shards,
    "rows_per_shard_min": min(item["rows"] for item in manifest["items"]),
    "rows_per_shard_max": max(item["rows"] for item in manifest["items"]),
}, indent=2))
PY

judge_complete() {
  local json_path=$1
  local csv_path=$2
  [[ -s "$json_path" ]] || return 1
  "$PYTHON" - "$json_path" "$csv_path" <<'PY'
import json
import sys

import pandas as pd

json_path, csv_path = sys.argv[1], sys.argv[2]
with open(json_path) as f:
    data = json.load(f)
got = int(data.get("aggregates", data).get("total_examples", -1))
want = len(pd.read_csv(csv_path, usecols=["prompt_category"]))
raise SystemExit(0 if got == want else 1)
PY
}

mapfile -t ITEMS < <("$PYTHON" - "$SHARD_DIR/manifest.json" <<'PY'
import json
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
for item in manifest["items"]:
    print(f"{item['shard_idx']:03d}\t{item['path']}")
PY
)

for item in "${ITEMS[@]}"; do
  IFS=$'\t' read -r shard_tag shard_csv <<< "$item"
  shard_json="$JUDGE_SHARD_DIR/judge_shard_${shard_tag}.json"
  shard_log="$JUDGE_SHARD_DIR/judge_shard_${shard_tag}.log"

  if judge_complete "$shard_json" "$shard_csv"; then
    echo "[judge-sharded] shard $shard_tag complete; skipping"
    continue
  fi

  while [[ $(jobs -rp | wc -l) -ge $MAX_PARALLEL ]]; do
    wait -n
  done

  echo "[judge-sharded] starting shard $shard_tag"
  (
    cd "$JUDGE_DIR"
    "$PYTHON" -u judge_eval.py \
      --csv "$shard_csv" \
      --output "$shard_json" \
      --verbose \
      --checkpoint-interval "$CHECKPOINT_INTERVAL"
  ) > "$shard_log" 2>&1 &
done
wait

for item in "${ITEMS[@]}"; do
  IFS=$'\t' read -r shard_tag shard_csv <<< "$item"
  shard_json="$JUDGE_SHARD_DIR/judge_shard_${shard_tag}.json"
  if ! judge_complete "$shard_json" "$shard_csv"; then
    echo "[judge-sharded] shard $shard_tag did not complete cleanly" >&2
    exit 1
  fi
done

"$PYTHON" "$ROOT/scripts/merge_sharded_judge.py" \
  --judge_glob "$JUDGE_SHARD_DIR/judge_shard_*.json" \
  --output "$OUTPUT" \
  --llm_judge_dir "$JUDGE_DIR"

echo "[judge-sharded] complete"
