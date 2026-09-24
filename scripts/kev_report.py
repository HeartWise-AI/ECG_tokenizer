"""Kev sprint: metrics from saved per-row probabilities (kev_final_eval.py), incl. temperature fitted on dev,
ensembles (mean of calibrated log-odds across candidates), paired dAUROC with bootstrap CIs, per-source breakdown.

    PYTHONPATH=. .venv/bin/python scripts/kev_report.py --split dev --cands p0head,b1,p1
    PYTHONPATH=. .venv/bin/python scripts/kev_report.py --split test --cands b1,p1 --ref p0head --temps_from dev
"""
import argparse, json, pickle
from collections import defaultdict
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from models.decision_head import fit_temperature, softmax_np

ENDPOINTS = ["lvef_le40", "lvef_lt50", "shd", "afib_5y", "acs_acute"]
EV = "/volume/ECG_tokenizer/analysis/kev/eval"


def load(name, split):
    return pickle.load(open(f"{EV}/{name}_{split}.pkl", "rb"))


def fam(q): return "patterns" if q.startswith("pat:") else q


def temps(rows):
    by = defaultdict(lambda: ([], []))
    for q, perm, canon, z, _ in rows: by[fam(q)][0].append(z); by[fam(q)][1].append(perm.index(canon))
    return {f: fit_temperature(zs, ys) for f, (zs, ys) in by.items()}


def p_yes_table(rows, T):
    """(qid, path) -> (P(canonical option 1), canonical label) for binary questions."""
    out = {}
    for q, perm, canon, z, path in rows:
        if len(perm) != 2: continue
        p = softmax_np(z, T.get(fam(q), 1.0)); c = np.zeros_like(p); c[perm] = p
        out[(q, path)] = (float(c[1]), int(canon))
    return out


def ece(p, y, bins=10):
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (p >= lo) & (p < lo + 1 / bins) if lo + 1 / bins < 1 else (p >= lo)
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def boot(y, a, b=None, n=1000, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        v.append(roc_auc_score(y[i], a[i]) - (roc_auc_score(y[i], b[i]) if b is not None else 0.0))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True); ap.add_argument("--cands", required=True); ap.add_argument("--ref", default="")
    ap.add_argument("--temps_from", default=""); ap.add_argument("--out", default="")
    a = ap.parse_args()
    names = a.cands.split(",") + ([a.ref] if a.ref else [])
    tabs = {}
    for n in dict.fromkeys(names):
        rows = load(n, a.split)
        T = temps(load(n, a.temps_from)) if a.temps_from else temps(rows)
        tabs[n] = p_yes_table(rows, T)
    if len(a.cands.split(",")) > 1:   # ensemble = mean calibrated log-odds of the candidates
        keys = set.intersection(*[set(tabs[n]) for n in a.cands.split(",")])
        tabs["ENSEMBLE"] = {k: (float(1 / (1 + np.exp(-np.mean([logit(tabs[n][k][0]) for n in a.cands.split(",")])))), tabs[a.cands.split(",")[0]][k][1]) for k in keys}
    res = {}
    for n, tab in tabs.items():
        r = {}
        for q in ENDPOINTS:
            ks = sorted(k for k in tab if k[0] == q)
            if not ks: continue
            y = np.array([tab[k][1] for k in ks]); p = np.array([tab[k][0] for k in ks])
            r[q] = {"n": len(y), "pos": int(y.sum()), "auroc": float(roc_auc_score(y, p)), "ci": boot(y, p), "auprc": float(average_precision_score(y, p)),
                    "brier": float(np.mean((p - y) ** 2)), "ece": ece(p, y)}
            if a.ref and n != a.ref:
                pr = np.array([tabs[a.ref][k][0] for k in ks]); r[q]["delta_vs_ref"] = float(roc_auc_score(y, p) - roc_auc_score(y, pr)); r[q]["delta_ci"] = boot(y, p, pr)
            srcs = defaultdict(list)
            for i, k in enumerate(ks): srcs["mimic" if "/MIMIC" in k[1] or "mimic" in k[1].lower() else "mhi"].append(i)
            r[q]["by_source"] = {s: float(roc_auc_score(y[ix], p[ix])) for s, ix in srcs.items() if len(set(y[ix])) == 2}
        pa = []
        for q in sorted({k[0] for k in tab if k[0].startswith("pat:")}):
            ks = [k for k in tab if k[0] == q]; y = np.array([tab[k][1] for k in ks]); p = np.array([tab[k][0] for k in ks])
            if y.sum() >= 10 and (1 - y).sum() >= 10: pa.append(roc_auc_score(y, p))
        r["patterns_macro"] = float(np.mean(pa)) if pa else float("nan"); r["patterns_n"] = len(pa)
        r["score"] = float(np.mean([r[q]["auroc"] for q in ENDPOINTS if q in r] + [r["patterns_macro"]]))
        res[n] = r
        print(f"{n:10s} score {r['score']:.4f} | " + " ".join(f"{q} {r[q]['auroc']:.2f} ({r[q]['ci'][0]:.2f}–{r[q]['ci'][1]:.2f})" for q in ENDPOINTS if q in r)
              + f" | patterns {r['patterns_macro']:.2f} ({r['patterns_n']})")
    if a.out: json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
