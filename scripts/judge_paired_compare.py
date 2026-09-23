"""Paired per-example comparison of two recorded LLM-judge JSONs on the same subset (same GT hash required
upstream). Pairs rows on (json_key, prompt, prompt_category); overall_score per row; paired bootstrap 95% CI
per category (n >= 20) and example-weighted over all paired rows.
Usage: judge_paired_compare.py --base BASE.json --cand CAND.json --out OUT.json [--label 'cand vs base']
"""
import argparse, json
import numpy as np

def rows(p):
    out = {}
    for e in json.load(open(p))["per_example_verdicts"]:
        k = (str(e["json_key"]), str(e["prompt"]), str(e["prompt_category"]))
        out[k] = float(e["overall_score"])
    return out

def boot(d, n=5000, seed=0):
    d = np.asarray(d); i = np.random.default_rng(seed).integers(0, len(d), (n, len(d))); b = d[i].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--cand", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--label", default="cand vs base"); a = ap.parse_args()
    B, C = rows(a.base), rows(a.cand); keys = [k for k in B if k in C and k[0]]
    res = []
    def add(name, ks):
        b = np.array([B[k] for k in ks]); c = np.array([C[k] for k in ks]); lo, hi = boot(c - b)
        res.append({"category": name, "n": len(ks), "base": float(b.mean()), "cand": float(c.mean()),
                    "delta": float((c - b).mean()), "ci_lo": lo, "ci_hi": hi})
    add("ALL (example-weighted, paired)", keys)
    cats = sorted({k[2] for k in keys}, key=lambda c: -sum(k[2] == c for k in keys))
    for c in cats:
        ks = [k for k in keys if k[2] == c]
        if len(ks) >= 20: add(c, ks)
    json.dump({a.label: res, "n_base": len(B), "n_cand": len(C), "n_paired": len(keys)}, open(a.out, "w"), indent=1)
    print(f"paired {len(keys)} / base {len(B)} / cand {len(C)}")
    for r in res:
        flag = " *" if r["ci_lo"] > 0 or r["ci_hi"] < 0 else ""
        print(f"{r['category']:32s} n={r['n']:5d}  {r['base']:.3f} -> {r['cand']:.3f}  d={r['delta']:+.3f} ({r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}){flag}")
