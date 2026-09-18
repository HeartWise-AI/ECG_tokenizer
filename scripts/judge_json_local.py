"""Score json_interpretation rows with the judge repo's own deterministic JSONInterpretationJudge
(the ONLY judge behind that category — no LLM call), so decoding/readout arms can be scored
in-process with paired bootstrap CIs against a recorded judge JSON.

Usage: judge_json_local.py --csv GEN.csv --ref analysis/x1split_judge/judge_timeaxis_s3000.json --out OUT.json
Pairs rows by (json_key, prompt). Checks the reference's recorded per-row scores are reproduced when
the CSV is the reference's own generations (determinism check) via --reproduce REF_GEN.csv.
"""
import argparse, ast, json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "/volume/LLM_JUDGE")
from judges import JSONInterpretationJudge  # noqa: E402

def ref_scores(ref_json):
    d = json.load(open(ref_json)); out = {}
    for e in d["per_example_verdicts"]:
        if e["prompt_category"] != "json_interpretation": continue
        v = e["verdicts"]; v = ast.literal_eval(v) if isinstance(v, str) else v
        out[(str(e["json_key"]), str(e["prompt"]))] = float(v["json_interpretation_judge"]["score"])
    return out

def score_csv(csv, judge):
    c = pd.read_csv(csv); c = c[c.prompt_category == "json_interpretation"]
    key = "json_key" if "json_key" in c.columns else "waveform_name"
    out = {}
    for _, r in c.iterrows():
        vd = judge.evaluate(str(r.generation), str(r.ground_truth))
        out[(str(r[key]), str(r["question"] if "question" in c.columns else r["prompt"]))] = (float(vd.score), bool(vd.schema_valid))
    return out

def paired(a, b, n_boot=5000, seed=0):
    a = np.asarray(a); b = np.asarray(b); d = b - a; rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n_boot, len(d))); bs = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--ref", required=True)
    ap.add_argument("--reproduce", default=None); ap.add_argument("--out", required=True); a = ap.parse_args()
    J = JSONInterpretationJudge(); ref = ref_scores(a.ref)
    if a.reproduce:
        rep = score_csv(a.reproduce, J); ks = [k for k in ref if k in rep]
        mx = max(abs(ref[k] - rep[k][0]) for k in ks)
        print(f"[reproduce] {len(ks)}/{len(ref)} ref rows matched; max |recorded - in-process| = {mx:.4f}")
        assert mx < 1e-6, "in-process judge does not reproduce the recorded scores — ABORT"
    arm = score_csv(a.csv, J); ks = [k for k in ref if k in arm]
    A = [ref[k] for k in ks]; B = [arm[k][0] for k in ks]
    mean_d, lo, hi = paired(A, B)
    res = {"csv": a.csv, "ref": a.ref, "n_paired": len(ks), "n_ref": len(ref), "n_arm": len(arm),
           "ref_mean": float(np.mean(A)), "arm_mean": float(np.mean(B)), "delta": mean_d, "delta_ci95": [lo, hi],
           "ref_zero_share": float(np.mean(np.array(A) == 0)), "arm_zero_share": float(np.mean(np.array(B) == 0)),
           "arm_schema_valid_share": float(np.mean([arm[k][1] for k in ks]))}
    json.dump(res, open(a.out, "w"), indent=2); print(json.dumps(res, indent=2))
