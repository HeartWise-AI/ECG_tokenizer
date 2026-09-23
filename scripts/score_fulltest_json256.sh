#!/usr/bin/env bash
# Score the champion's full-test json_interpretation (9,595 rows) at 96 (recorded, Aug 25) vs 256 tokens,
# each raw and with deterministic json_repair post-processing. Deterministic judge, paired bootstrap.
set -eu; cd /volume/ECG_tokenizer/analysis/x1split_judge
SP=${JSON_REPAIR_PYLIB:?path to a dir containing json_repair}
/volume/ECG_tokenizer/.venv/bin/python - <<'PY'
import pandas as pd, glob
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("champion_fulltest_json256_s[0-7].csv"))]); d.to_csv("champion_fulltest_json256_all.csv", index=False); print("rows", len(d))
PY
PYTHONPATH=$SP /volume/ECG_tokenizer/.venv/bin/python - <<'PY'
import pandas as pd, json, json_repair
def fix(g):
    try: json.loads(g); return g
    except Exception:
        o = json_repair.loads(g); return json.dumps(o) if isinstance(o, dict) and o else g
for src, dst in [("champion_fulltest_json256_all.csv", "champion_fulltest_json256repair_all.csv"), ("timeaxis_fulltest_all.csv", "champion_fulltest_json96repair_all.csv")]:
    d = pd.read_csv(src); d = d[d.prompt_category == "json_interpretation"].copy(); d["generation"] = d.generation.astype(str).map(fix); d.to_csv(dst, index=False)
PY
set -a; . /volume/LLM_JUDGE/.env; set +a
/volume/ECG_tokenizer/.venv/bin/python /volume/ECG_tokenizer/scripts/judge_json_threeway.py --out judge_json_fulltest_96_vs_256.json \
  --check champ96=judge_timeaxis_fulltest.json \
  champ96=timeaxis_fulltest_all.csv champ96_repair=champion_fulltest_json96repair_all.csv \
  champ256=champion_fulltest_json256_all.csv champ256_repair=champion_fulltest_json256repair_all.csv
