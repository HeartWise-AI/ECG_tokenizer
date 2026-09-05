#!/usr/bin/env bash
# Waits for the full-test generation driver to finish, then judges all 49,776 rows.
# ABSOLUTE paths throughout: run_csv_llm_judge_sharded.sh cd's into /volume/LLM_JUDGE (hazard R8).
set -u
cd /volume/ECG_tokenizer
# NOTE: do NOT wait on a PID captured from `setsid ... & echo $!` — setsid forks, so that
# pid exits immediately and any `kill -0` guard fires instantly. Wait on the ARTIFACT instead.
TAG="${1:-timeaxis}"
MAX_WAIT_S="${2:-72000}"
OUTDIR=/volume/ECG_tokenizer/analysis/x1split_judge
GEN="$OUTDIR/${TAG}_fulltest_all.csv"
JUDGE="$OUTDIR/judge_${TAG}_fulltest.json"

waited=0
while [ ! -s "$GEN" ]; do
  if ! pgrep -f "run_fulltest_gen_any.sh" > /dev/null && [ ! -s "$GEN" ]; then
    sleep 60   # driver may be between shard groups; re-check once before giving up
    if ! pgrep -f "run_fulltest_gen_any.sh" > /dev/null && [ ! -s "$GEN" ]; then
      echo "[judge50k] generation driver gone and no merged CSV — aborting"; exit 1
    fi
  fi
  sleep 120; waited=$((waited+120))
  if [ "$waited" -gt "$MAX_WAIT_S" ]; then echo "[judge50k] timed out waiting for $GEN"; exit 1; fi
done
sleep 20
if [ ! -s "$GEN" ]; then echo "[judge50k] MERGED GENERATIONS MISSING at $GEN — aborting"; exit 1; fi
rows=$(( $(wc -l < "$GEN") - 1 ))
echo "[judge50k] generations present: $rows rows; starting sharded judge"
if [ "$rows" -lt 49000 ]; then echo "[judge50k] WARNING only $rows rows (expected 49,776)"; fi

CSV="$GEN" OUTPUT="$JUDGE" OUT_DIR="$OUTDIR/${TAG}_fulltest_judge_shards" \
  SHARDS=24 MAX_PARALLEL=6 bash scripts/run_csv_llm_judge_sharded.sh
rc=$?
if [ $rc -ne 0 ] || [ ! -s "$JUDGE" ]; then
  echo "[judge50k] JUDGE FAILED (rc=$rc, output missing or empty)"; exit 1
fi
echo "[judge50k] JUDGE COMPLETE -> $JUDGE"
