"""Phase 0.5 — 77-pattern discriminative ceiling on the VQ tokenizer codes.

The decisive test: the ViT-CLIP PNG encoder hit category micro-AUROC 0.94-0.99 on
the 77 patterns; the generative LLM P(Yes) sits ~0.63 macro. This probes the SAME
frozen VQ tokenizer features (continuous pre-quant + quantized) the LLM consumes,
to localize the bottleneck:
  - VQ pattern probe LOW (~0.7)  -> reconstruction tokenizer destroys pattern info
                                    that the raw signal carries -> RETRAIN TOKENIZER.
  - VQ pattern probe HIGH (~0.9) -> codes are fine; the generative readout wastes it.

Reuses extract_features() from probe_endpoint_ceiling. Caches features to npz so
re-runs are instant. Reports per-pattern AUROC + 6-category micro-AUROC (matches the
ViT-CLIP metric) + macro.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/volume/ECG_tokenizer")
from utils.constants import ECG_PATTERNS, DEEPECG_CATEGORIES  # type: ignore
from scripts.binary_auroc_eval import load_model  # type: ignore
from scripts.probe_endpoint_ceiling import extract_features, DEFAULT_CKPT, SIGNAL_COL  # type: ignore

MIN_POS = 20  # need enough positives in BOTH train and test for a stable AUROC


def frame(parquet, cap):
    cols = [SIGNAL_COL] + list(ECG_PATTERNS)
    df = pd.read_parquet(parquet, columns=cols).dropna(subset=[SIGNAL_COL])
    df = df.drop_duplicates(subset=[SIGNAL_COL]).reset_index(drop=True)
    if cap and len(df) > cap:
        df = df.sample(n=cap, random_state=42).reset_index(drop=True)
    return df


def cached_features(model, df, device, cache_path):
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return z["cont"], z["quant"], z["ok"]
    cont, quant, ok = extract_features(model, df[SIGNAL_COL].tolist(), device)
    np.savez(cache_path, cont=cont, quant=quant, ok=ok)
    return cont, quant, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--train_parquet", default="output/combined_train_qa_m5000k_h5000k_weighted.parquet")
    ap.add_argument("--test_parquet", default="output/combined_test_qa_m25k_h25k.parquet")
    ap.add_argument("--train_n", type=int, default=60000)
    ap.add_argument("--output_dir", default="analysis/probe_ceiling_p0")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model, _ = load_model(args.checkpoint, args.device)
    tr, te = frame(args.train_parquet, args.train_n), frame(args.test_parquet, None)
    print(f"unique ECGs: train={len(tr)} test={len(te)}")

    tr_cont, tr_quant, tr_ok = cached_features(model, tr, args.device, f"{args.output_dir}/feat_train.npz")
    te_cont, te_quant, te_ok = cached_features(model, te, args.device, f"{args.output_dir}/feat_test.npz")
    tr, te = tr[tr_ok].reset_index(drop=True), te[te_ok].reset_index(drop=True)

    Ytr = tr[list(ECG_PATTERNS)].values.astype(int)
    Yte = te[list(ECG_PATTERNS)].values.astype(int)

    per_pattern = {}
    for fkey, Xtr, Xte in [("continuous", tr_cont, te_cont), ("quantized", tr_quant, te_quant)]:
        sc = StandardScaler().fit(Xtr)
        Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
        scores = {}  # pattern -> (auroc, n_pos_test)
        for i, pat in enumerate(ECG_PATTERNS):
            ytr, yte = Ytr[:, i], Yte[:, i]
            if ytr.sum() < MIN_POS or yte.sum() < MIN_POS or yte.sum() == len(yte):
                continue
            clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced").fit(Xtr_s, ytr)
            scores[pat] = (float(roc_auc_score(yte, clf.predict_proba(Xte_s)[:, 1])), int(yte.sum()))
        per_pattern[fkey] = scores

    # Category micro-AUROC (pool predictions within each DEEPECG category) — matches ViT-CLIP metric.
    def category_micro(fkey, Xtr_s, Xte_s):
        out = {}
        for cat, pats in DEEPECG_CATEGORIES.items():
            idxs = [ECG_PATTERNS.index(p) for p in pats if p in ECG_PATTERNS]
            ys, ss = [], []
            for i in idxs:
                ytr, yte = Ytr[:, i], Yte[:, i]
                if ytr.sum() < MIN_POS or yte.sum() < MIN_POS:
                    continue
                clf = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced").fit(Xtr_s, ytr)
                ys.append(yte); ss.append(clf.predict_proba(Xte_s)[:, 1])
            if ys:
                y = np.concatenate(ys); s = np.concatenate(ss)
                if len(np.unique(y)) == 2:
                    out[cat] = float(roc_auc_score(y, s))
        return out

    cat_micro = {}
    for fkey, Xtr, Xte in [("continuous", tr_cont, te_cont), ("quantized", tr_quant, te_quant)]:
        sc = StandardScaler().fit(Xtr)
        cat_micro[fkey] = category_micro(fkey, sc.transform(Xtr), sc.transform(Xte))

    macro = {f: float(np.mean([a for a, _ in s.values()])) for f, s in per_pattern.items()}
    out = {"per_pattern": per_pattern, "category_micro_auroc": cat_micro,
           "macro_auroc": macro, "n_patterns_scored": {f: len(s) for f, s in per_pattern.items()}}
    json.dump(out, open(f"{args.output_dir}/probe_patterns.json", "w"), indent=2)

    # Markdown
    L = ["# Phase 0.5 — 77-pattern ceiling on VQ tokenizer codes (logreg on frozen features)\n",
         f"Macro AUROC (continuous) **{macro.get('continuous',0):.2f}** | quantized **{macro.get('quantized',0):.2f}** "
         f"| scored {out['n_patterns_scored']} patterns (≥{MIN_POS} pos).",
         "Reference: ViT-CLIP PNG encoder category micro-AUROC 0.94–0.99 · generative P(Yes) macro ~0.63.\n",
         "## Category micro-AUROC (matches ViT-CLIP metric)\n",
         "| Category | continuous | quantized | ViT-CLIP ref |", "|---|---|---|---|"]
    vit_ref = {"RHYTHM": "0.99", "CONDUCTION": "0.96", "CHAMBER ENLARGEMENT": "0.96",
               "INFARCT, ISCHEMIA": "0.95", "OTHER": "0.97", "PERICARDITIS": "—"}
    for cat in DEEPECG_CATEGORIES:
        c = cat_micro["continuous"].get(cat); q = cat_micro["quantized"].get(cat)
        L.append(f"| {cat} | {c:.2f} | {q:.2f} | {vit_ref.get(cat,'')} |" if c is not None
                 else f"| {cat} | — | — | {vit_ref.get(cat,'')} |")
    L += ["\n## Per-pattern AUROC (continuous, sorted)\n", "| Pattern | AUROC | n_pos |", "|---|---|---|"]
    for pat, (a, n) in sorted(per_pattern["continuous"].items(), key=lambda x: -x[1][0]):
        L.append(f"| {pat} | {a:.2f} | {n} |")
    open(f"{args.output_dir}/probe_patterns.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L[:18]))
    print("...\nWROTE", f"{args.output_dir}/probe_patterns.md")


if __name__ == "__main__":
    main()
