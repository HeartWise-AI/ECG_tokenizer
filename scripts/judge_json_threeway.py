"""Paired json_interpretation comparison of N generation CSVs with the judge repo's deterministic
JSONInterpretationJudge (no LLM call). Rows paired on (ECG file, prompt); paired bootstrap 95% CIs.
Usage: judge_json_threeway.py --out OUT.json name=GEN.csv [name=GEN.csv ...] [--check name=REF_JUDGE.json]
"""
import argparse, ast, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/volume/LLM_JUDGE")
from judges import JSONInterpretationJudge  # noqa: E402

def load(csv, J):
    c = pd.read_csv(csv); c = c[c.prompt_category == "json_interpretation"]
    k = "json_key" if "json_key" in c.columns else "waveform_name"; q = "question" if "question" in c.columns else "prompt"
    out = {}
    for _, r in c.iterrows():
        v = J.evaluate(str(r.generation), str(r.ground_truth))
        out[(str(r[k]), str(r[q]))] = (float(v.score), bool(v.schema_valid))
    return out

def boot(d, n=5000, seed=0):
    d = np.asarray(d); i = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    b = d[i].mean(1); return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--check", action="append", default=[])
    ap.add_argument("arms", nargs="+"); a = ap.parse_args(); J = JSONInterpretationJudge()
    arms = {s.split("=", 1)[0]: load(s.split("=", 1)[1], J) for s in a.arms}
    keys = sorted(set.intersection(*[set(v) for v in arms.values()]))
    res = {"n_paired": len(keys), "arms": {}, "pairs": {}}
    for n, v in arms.items():
        s = np.array([v[k][0] for k in keys])
        res["arms"][n] = {"n_rows": len(v), "mean": float(s.mean()), "ci95": boot(s), "zero_share": float((s == 0).mean()),
                          "schema_valid_share": float(np.mean([v[k][1] for k in keys]))}
    names = list(arms)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = np.array([arms[names[j]][k][0] - arms[names[i]][k][0] for k in keys])
            res["pairs"][f"{names[j]} - {names[i]}"] = {"delta": float(d.mean()), "ci95": boot(d)}
    for c in a.check:  # recorded-judge mean for this arm's rows (keys may be blank in old judge JSONs)
        n, f = c.split("=", 1); e = [x for x in json.load(open(f))["per_example_verdicts"] if x["prompt_category"] == "json_interpretation"]
        rec = [float((ast.literal_eval(x["verdicts"]) if isinstance(x["verdicts"], str) else x["verdicts"])["json_interpretation_judge"]["score"]) for x in e]
        res["arms"][n]["recorded_mean_all_rows"] = float(np.mean(rec)); res["arms"][n]["inprocess_mean_all_rows"] = float(np.mean([s for s, _ in arms[n].values()]))
    json.dump(res, open(a.out, "w"), indent=2); print(json.dumps(res, indent=2))
