"""Phase 0 — discriminative ceiling probe.

Trains tiny probes (logistic regression + small MLP) on the FROZEN tokenizer
features to measure the achievable per-endpoint AUROC *from the features the LLM
sees*, vs the generative P(Yes) numbers. Answers: is each endpoint feature-limited
(tokenizer destroyed the signal) or readout-limited (signal present, generative
path under-extracts)?

Two feature variants per endpoint:
  (a) continuous pre-quant encoder features  (encoder(x), [B,128,82])
  (b) quantized features                     (quantizer(encoder(x)), [B,128,82])
Each pooled over time to mean||std -> 256-d, then standardized.

GT (from the combined parquets):
  lvef_lte_40 / lvef_lt_50  <- deepecho_Visually_Estimated_EF (numeric)
  incident_afib_5y          <- afib_label_5y (bool)
  shd                       <- echonext_shd_binary (0/1)

Usage:
  python scripts/probe_endpoint_ceiling.py --device cuda:0 --train_n 30000 \
    --output_dir analysis/probe_ceiling_p0
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/volume/ECG_tokenizer")
from scripts.binary_auroc_eval import load_ecg_signal, load_model  # type: ignore

DEFAULT_CKPT = ("checkpoints/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma_P5_fullft/"
                "4b0326so_20260619-193423/best_model.pt")
SIGNAL_COL = "waveform_path_psa"

ENDPOINTS = {
    "lvef_lte_40":     {"col": "deepecho_Visually_Estimated_EF", "fn": lambda v: (v <= 40).astype(int)},
    "lvef_lt_50":      {"col": "deepecho_Visually_Estimated_EF", "fn": lambda v: (v < 50).astype(int)},
    "incident_afib_5y":{"col": "afib_label_5y",                  "fn": lambda v: v.astype(float).round().astype(int)},
    "shd":             {"col": "echonext_shd_binary",            "fn": lambda v: v.astype(float).round().astype(int)},
}
# Generative P(Yes) baselines for context (P5 / e4d-ish), for the report only.
GEN_BASELINE = {"lvef_lte_40": "P5 0.74 / e4d-num 0.80",
                "lvef_lt_50":  "P5 0.72 / e4d-num 0.77",
                "incident_afib_5y": "P5 0.42 / e4d 0.61",
                "shd": "P5 0.70 / e4d 0.74"}


def unique_ecg_frame(parquet: str, cap: int | None) -> pd.DataFrame:
    df = pd.read_parquet(parquet, columns=[SIGNAL_COL] + sorted({e["col"] for e in ENDPOINTS.values()}))
    df = df.dropna(subset=[SIGNAL_COL]).drop_duplicates(subset=[SIGNAL_COL]).reset_index(drop=True)
    if cap is not None and len(df) > cap:
        df = df.sample(n=cap, random_state=42).reset_index(drop=True)
    return df


@torch.no_grad()
def extract_features(model, paths: list[str], device: str, batch: int = 64):
    """Return (cont [N,256], quant [N,256]) mean||std pooled over time."""
    enc, quant = model.encoder.eval(), model.quantizer.eval()
    cont_out, quant_out, ok_mask = [], [], []
    for i in tqdm(range(0, len(paths), batch), desc="features"):
        chunk = paths[i:i + batch]
        sigs, valid = [], []
        for p in chunk:
            try:
                sigs.append(load_ecg_signal(p)); valid.append(True)
            except Exception:
                valid.append(False)
        ok_mask.extend(valid)
        if not sigs:
            continue
        x = torch.cat(sigs, 0).to(device)
        feats = enc(x)                              # [b,128,82]
        qz = quant(feats)
        qz = qz[0] if isinstance(qz, (tuple, list)) else qz   # quantized tensor
        def pool(t):
            return torch.cat([t.mean(-1), t.std(-1)], -1).float().cpu().numpy()  # [b,256]
        cont_out.append(pool(feats)); quant_out.append(pool(qz))
    return np.concatenate(cont_out, 0), np.concatenate(quant_out, 0), np.array(ok_mask)


def boot_auroc(y, s, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, s)
    idx = np.arange(len(y)); vals = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        vals.append(roc_auc_score(y[b], s[b]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return base, lo, hi


def fit_eval(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    out = {}
    lr = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced").fit(Xtr, ytr)
    a, lo, hi = boot_auroc(yte, lr.predict_proba(Xte)[:, 1])
    out["logreg"] = {"auroc": a, "ci": [lo, hi]}
    mlp = MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, early_stopping=True,
                        random_state=42).fit(Xtr, ytr)
    a, lo, hi = boot_auroc(yte, mlp.predict_proba(Xte)[:, 1])
    out["mlp"] = {"auroc": a, "ci": [lo, hi]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=DEFAULT_CKPT)
    ap.add_argument("--train_parquet", default="output/combined_train_qa_m5000k_h5000k_weighted.parquet")
    ap.add_argument("--test_parquet", default="output/combined_test_qa_m25k_h25k.parquet")
    ap.add_argument("--train_n", type=int, default=30000)
    ap.add_argument("--output_dir", default="analysis/probe_ceiling_p0")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading frozen tokenizer (via generative ckpt)...")
    model, _ = load_model(args.checkpoint, args.device)

    tr = unique_ecg_frame(args.train_parquet, args.train_n)
    te = unique_ecg_frame(args.test_parquet, None)
    print(f"unique ECGs: train={len(tr)} test={len(te)}")

    tr_cont, tr_quant, tr_ok = extract_features(model, tr[SIGNAL_COL].tolist(), args.device)
    te_cont, te_quant, te_ok = extract_features(model, te[SIGNAL_COL].tolist(), args.device)
    tr, te = tr[tr_ok].reset_index(drop=True), te[te_ok].reset_index(drop=True)

    results = {}
    lines = ["| Endpoint | feature | probe | AUROC (95% CI) | gen P(Yes) baseline |",
             "|---|---|---|---|---|"]
    for name, spec in ENDPOINTS.items():
        col, fn = spec["col"], spec["fn"]
        ytr_all = pd.to_numeric(tr[col], errors="coerce")
        yte_all = pd.to_numeric(te[col], errors="coerce")
        m_tr, m_te = ytr_all.notna().values, yte_all.notna().values
        ytr = fn(ytr_all[m_tr].values); yte = fn(yte_all[m_te].values)
        results[name] = {}
        for fkey, (Xtr_f, Xte_f) in {"continuous": (tr_cont, te_cont),
                                     "quantized": (tr_quant, te_quant)}.items():
            res = fit_eval(Xtr_f[m_tr], ytr, Xte_f[m_te], yte)
            results[name][fkey] = res
            for probe, r in res.items():
                lines.append(f"| {name} | {fkey} | {probe} | "
                             f"{r['auroc']:.2f} ({r['ci'][0]:.2f}–{r['ci'][1]:.2f}) | "
                             f"{GEN_BASELINE.get(name,'')} |")
        print(f"[{name}] n_test={m_te.sum()} pos={int(yte.sum())} "
              f"cont-mlp={results[name]['continuous']['mlp']['auroc']:.3f} "
              f"quant-mlp={results[name]['quantized']['mlp']['auroc']:.3f}")

    json.dump(results, open(os.path.join(args.output_dir, "probe_ceiling.json"), "w"), indent=2)
    md = "# Phase 0 — Discriminative ceiling probe (frozen tokenizer features)\n\n" + "\n".join(lines) + "\n"
    open(os.path.join(args.output_dir, "probe_ceiling.md"), "w").write(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
