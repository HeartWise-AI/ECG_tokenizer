"""Lean re-fit of the 77-pattern ceiling from cached VQ features (no model reload,
no redundant category refit). Reuses probe_patterns_ceiling.frame() so labels align
to the cached feat_{train,test}.npz exactly via the saved `ok` mask.
"""
import sys, json, numpy as np
sys.path.insert(0, "/volume/ECG_tokenizer")
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from utils.constants import ECG_PATTERNS, DEEPECG_CATEGORIES
from scripts.probe_patterns_ceiling import frame, SIGNAL_COL, MIN_POS

OUT = "analysis/probe_ceiling_p0"
tr = frame("output/combined_train_qa_m5000k_h5000k_weighted.parquet", 60000)
te = frame("output/combined_test_qa_m25k_h25k.parquet", None)
ztr, zte = np.load(f"{OUT}/feat_train.npz"), np.load(f"{OUT}/feat_test.npz")
tr, te = tr[ztr["ok"]].reset_index(drop=True), te[zte["ok"]].reset_index(drop=True)
Ytr = tr[list(ECG_PATTERNS)].values.astype(int)
Yte = te[list(ECG_PATTERNS)].values.astype(int)

per_pattern, preds = {}, {}
for fkey, Xtr, Xte in [("continuous", ztr["cont"], zte["cont"]), ("quantized", ztr["quant"], zte["quant"])]:
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    scores, pred_col = {}, {}
    for i, pat in enumerate(ECG_PATTERNS):
        ytr, yte = Ytr[:, i], Yte[:, i]
        if ytr.sum() < MIN_POS or yte.sum() < MIN_POS or yte.sum() == len(yte):
            continue
        clf = LogisticRegression(solver="liblinear", C=0.5, class_weight="balanced").fit(Xtr_s, ytr)
        p = clf.predict_proba(Xte_s)[:, 1]
        scores[pat] = (float(roc_auc_score(yte, p)), int(yte.sum()))
        pred_col[pat] = p
    per_pattern[fkey] = scores
    preds[fkey] = pred_col

cat_micro = {}
for fkey in ("continuous", "quantized"):
    cm = {}
    for cat, pats in DEEPECG_CATEGORIES.items():
        ys, ss = [], []
        for p in pats:
            if p in preds[fkey]:
                i = ECG_PATTERNS.index(p)
                ys.append(Yte[:, i]); ss.append(preds[fkey][p])
        if ys:
            y, s = np.concatenate(ys), np.concatenate(ss)
            if len(np.unique(y)) == 2:
                cm[cat] = float(roc_auc_score(y, s))
    cat_micro[fkey] = cm

macro = {f: float(np.mean([a for a, _ in s.values()])) for f, s in per_pattern.items()}
json.dump({"per_pattern": per_pattern, "category_micro_auroc": cat_micro, "macro_auroc": macro,
           "n_patterns_scored": {f: len(s) for f, s in per_pattern.items()}},
          open(f"{OUT}/probe_patterns.json", "w"), indent=2)

vit = {"RHYTHM": "0.99", "CONDUCTION": "0.96", "CHAMBER ENLARGEMENT": "0.96",
       "INFARCT, ISCHEMIA": "0.95", "OTHER": "0.97", "PERICARDITIS": "—"}
L = ["# Phase 0.5 — 77-pattern ceiling on VQ tokenizer codes (logreg on frozen features)\n",
     f"Macro AUROC continuous **{macro.get('continuous',0):.2f}** | quantized **{macro.get('quantized',0):.2f}** "
     f"| scored {len(per_pattern['continuous'])}/77 patterns (≥{MIN_POS} pos).",
     "Reference: ViT-CLIP PNG encoder category micro-AUROC 0.94–0.99 · generative P(Yes) macro ~0.63.\n",
     "## Category micro-AUROC (matches ViT-CLIP metric)\n",
     "| Category | continuous | quantized | ViT-CLIP ref |", "|---|---|---|---|"]
for cat in DEEPECG_CATEGORIES:
    c, q = cat_micro["continuous"].get(cat), cat_micro["quantized"].get(cat)
    L.append(f"| {cat} | {c:.2f} | {q:.2f} | {vit.get(cat,'')} |" if c is not None else
             f"| {cat} | — | — | {vit.get(cat,'')} |")
L += ["\n## Per-pattern AUROC (continuous, sorted)\n", "| Pattern | AUROC | n_pos |", "|---|---|---|"]
for pat, (a, n) in sorted(per_pattern["continuous"].items(), key=lambda x: -x[1][0]):
    L.append(f"| {pat} | {a:.2f} | {n} |")
open(f"{OUT}/probe_patterns.md", "w").write("\n".join(L) + "\n")
print("\n".join(L[:18]))
