"""Bridge-bottleneck probe: does the 32-token Q-Former cap the readout?

Probes the POST-bridge token_embeddings [B,32,2560] (exactly what the LLM receives,
instruction_hidden=None) for the endpoints + 77 patterns, vs:
  - raw-code probe ceiling     0.84 quant / 0.86 cont (Phase 0)
  - generative P(Yes)          ~0.70 (2wjwbk0b)
If post-bridge ~0.70 -> the Q-Former bottleneck caps it (fix: more query tokens / continuous).
If post-bridge ~0.85 -> the bridge passes the info; the LLM autoregressive readout is the cap.

Uses the deployed 2wjwbk0b base (the model whose readout we're investigating).
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/volume/ECG_tokenizer")
from scripts.binary_auroc_eval import load_model, load_ecg_signal  # type: ignore
from utils.constants import ECG_PATTERNS, DEEPECG_CATEGORIES  # type: ignore

CKPT = "/media/data1/models/ECG_Tokenizer/2wjwbk0b_20260413-224103_ENHANCED/best_model.pt"
SIGNAL_COL = "waveform_path_psa"
MIN_POS = 20
ENDPOINTS = {
    "lvef_lte_40":      ("deepecho_Visually_Estimated_EF", lambda v: (v <= 40).astype(int)),
    "lvef_lt_50":       ("deepecho_Visually_Estimated_EF", lambda v: (v < 50).astype(int)),
    "incident_afib_5y": ("afib_label_5y",                  lambda v: v.astype(float).round().astype(int)),
    "shd":              ("echonext_shd_binary",            lambda v: v.astype(float).round().astype(int)),
}


@torch.no_grad()
def extract(model, paths, device, batch=48):
    enc, quant, br = model.encoder.eval(), model.quantizer.eval(), model.decoder.bridge
    out, ok = [], []
    for i in tqdm(range(0, len(paths), batch), desc="bridge"):
        sigs, valid = [], []
        for p in paths[i:i + batch]:
            try:
                sigs.append(load_ecg_signal(p)); valid.append(True)
            except Exception:
                valid.append(False)
        ok.extend(valid)
        if not sigs:
            continue
        x = torch.cat(sigs, 0).to(device)
        feats = enc(x)
        idx = quant(feats)[1]                                   # [B,128,8] code indices
        res = br.forward_instruction_hidden(idx, instruction_hidden=None, project_to_llm=True)
        te = res["token_embeddings"] if isinstance(res, dict) else res   # [B,32,2560]
        pooled = torch.cat([te.mean(1), te.std(1)], -1).float().cpu().numpy()  # [B,5120]
        out.append(pooled)
    return np.concatenate(out, 0), np.array(ok)


def frame(parquet, cap, cols):
    df = pd.read_parquet(parquet, columns=[SIGNAL_COL] + cols).dropna(subset=[SIGNAL_COL])
    df = df.drop_duplicates(subset=[SIGNAL_COL]).reset_index(drop=True)
    if cap and len(df) > cap:
        df = df.sample(n=cap, random_state=42).reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--train_n", type=int, default=30000)
    ap.add_argument("--out", default="analysis/probe_bridge")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, _ = load_model(CKPT, args.device)

    label_cols = sorted({c for c, _ in ENDPOINTS.values()}) + list(ECG_PATTERNS)
    tr = frame("output/combined_train_qa_m5000k_h5000k_weighted.parquet", args.train_n, label_cols)
    te = frame("output/combined_test_qa_m25k_h25k.parquet", None, label_cols)
    print(f"train={len(tr)} test={len(te)}")

    def feats(df, tag):
        cp = f"{args.out}/feat_{tag}.npz"
        if os.path.exists(cp):
            z = np.load(cp); return z["X"], z["ok"]
        X, ok = extract(model, df[SIGNAL_COL].tolist(), args.device)
        np.savez(cp, X=X, ok=ok); return X, ok
    Xtr, otr = feats(tr, "train"); Xte, ote = feats(te, "test")
    tr, te = tr[otr].reset_index(drop=True), te[ote].reset_index(drop=True)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

    L = ["# Bridge-bottleneck probe — POST-Q-Former token_embeddings (2wjwbk0b)\n",
         "Compare: raw-code 0.84/0.86 (Phase 0) · generative P(Yes) ~0.70.\n",
         "## Endpoints", "| Endpoint | n | pos | post-bridge AUROC | raw-code | generative |", "|---|--:|--:|---|---|---|"]
    rawref = {"lvef_lte_40": "0.83", "lvef_lt_50": "0.81", "incident_afib_5y": "0.68", "shd": "0.69"}
    genref = {"lvef_lte_40": "0.74", "lvef_lt_50": "0.72", "incident_afib_5y": "0.42", "shd": "0.70"}
    res = {"endpoints": {}, "patterns": {}}
    for name, (col, fn) in ENDPOINTS.items():
        ytr = pd.to_numeric(tr[col], errors="coerce"); yte = pd.to_numeric(te[col], errors="coerce")
        mtr, mte = ytr.notna().values, yte.notna().values
        a = roc_auc_score(fn(yte[mte].values),
                          LogisticRegression(solver="liblinear", class_weight="balanced")
                          .fit(Xtr[mtr], fn(ytr[mtr].values)).predict_proba(Xte[mte])[:, 1])
        res["endpoints"][name] = float(a)
        L.append(f"| {name} | {int(mte.sum())} | {int(fn(yte[mte].values).sum())} | **{a:.2f}** | {rawref[name]} | {genref[name]} |")

    # patterns: macro + category micro
    Ytr = tr[list(ECG_PATTERNS)].values.astype(int); Yte = te[list(ECG_PATTERNS)].values.astype(int)
    pat_auc, preds = {}, {}
    for i, pat in enumerate(ECG_PATTERNS):
        if Ytr[:, i].sum() < MIN_POS or Yte[:, i].sum() < MIN_POS:
            continue
        clf = LogisticRegression(solver="liblinear", class_weight="balanced").fit(Xtr, Ytr[:, i])
        p = clf.predict_proba(Xte)[:, 1]; pat_auc[pat] = float(roc_auc_score(Yte[:, i], p)); preds[pat] = p
    macro = float(np.mean(list(pat_auc.values())))
    res["patterns"] = {"macro": macro, "per_pattern": pat_auc, "n_scored": len(pat_auc)}
    L += [f"\n## Patterns: post-bridge macro **{macro:.2f}** (raw-code 0.86 · generative ~0.63) over {len(pat_auc)} patterns\n",
          "| Category | post-bridge micro | raw-code |", "|---|---|---|"]
    rawcat = {"RHYTHM": "0.86", "CONDUCTION": "0.91", "CHAMBER ENLARGEMENT": "0.88",
              "INFARCT, ISCHEMIA": "0.87", "OTHER": "0.85", "PERICARDITIS": "0.95"}
    for cat, pats in DEEPECG_CATEGORIES.items():
        ys, ss = [], []
        for p in pats:
            if p in preds:
                i = ECG_PATTERNS.index(p); ys.append(Yte[:, i]); ss.append(preds[p])
        if ys:
            y, s = np.concatenate(ys), np.concatenate(ss)
            if len(np.unique(y)) == 2:
                L.append(f"| {cat} | {roc_auc_score(y, s):.2f} | {rawcat.get(cat,'')} |")
    json.dump(res, open(f"{args.out}/bridge_probe.json", "w"), indent=2)
    open(f"{args.out}/bridge_probe.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
