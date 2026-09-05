"""Phase A decisive read: linear-probe the CONTRASTIVELY-trained encoder vs the
reconstruction baseline (Phase 0: LVEF≤40 0.83, patterns macro 0.86).

Loads encoder_state_dict from a Phase A SigLIP checkpoint, extracts continuous
features (mean‖std pooled), probes endpoints + 77 patterns. Same test rows as Phase 0.
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np, pandas as pd, torch
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/volume/ECG_tokenizer")
import models  # noqa: F401 populate registry
from utils.registry import ModelRegistry
from utils.enums import ModelName
from utils.constants import ECG_PATTERNS, DEEPECG_CATEGORIES
from scripts.binary_auroc_eval import load_ecg_signal

SIGNAL_COL = "waveform_path_psa"
MIN_POS = 20
ENDPOINTS = {
    "lvef_lte_40":      ("deepecho_Visually_Estimated_EF", lambda v: (v <= 40).astype(int), "0.83"),
    "lvef_lt_50":       ("deepecho_Visually_Estimated_EF", lambda v: (v < 50).astype(int), "0.81"),
    "incident_afib_5y": ("afib_label_5y",                  lambda v: v.astype(float).round().astype(int), "0.68"),
    "shd":              ("echonext_shd_binary",            lambda v: v.astype(float).round().astype(int), "0.69"),
}


def load_encoder(ckpt, device):
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    enc = ModelRegistry.get(ModelName.RESIDUAL_CONV_ENCODER)()
    miss, unexp = enc.load_state_dict(d["encoder_state_dict"], strict=True)
    assert not miss and not unexp, (miss, unexp)
    enc.eval()
    for p in enc.parameters():
        p.requires_grad = False
    return enc.to(device)


@torch.no_grad()
def extract(enc, paths, device, batch=64):
    out, ok = [], []
    for i in tqdm(range(0, len(paths), batch), desc="phaseA-feats"):
        sigs, valid = [], []
        for p in paths[i:i + batch]:
            try:
                sigs.append(load_ecg_signal(p)); valid.append(True)
            except Exception:
                valid.append(False)
        ok.extend(valid)
        if not sigs:
            continue
        f = enc(torch.cat(sigs, 0).to(device))            # [B,128,82]
        out.append(torch.cat([f.mean(-1), f.std(-1)], -1).float().cpu().numpy())
    return np.concatenate(out, 0), np.array(ok)


def frame(parquet, cap, cols):
    df = pd.read_parquet(parquet, columns=[SIGNAL_COL] + cols).dropna(subset=[SIGNAL_COL])
    df = df.drop_duplicates(subset=[SIGNAL_COL]).reset_index(drop=True)
    if cap and len(df) > cap:
        df = df.sample(n=cap, random_state=42).reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--train_n", type=int, default=30000)
    ap.add_argument("--out", default="analysis/probe_phaseA")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    enc = load_encoder(args.checkpoint, args.device)

    label_cols = sorted({c for c, _, _ in ENDPOINTS.values()}) + list(ECG_PATTERNS)
    tr = frame("output/combined_train_qa_m5000k_h5000k_weighted.parquet", args.train_n, label_cols)
    te = frame("output/combined_test_qa_m25k_h25k.parquet", None, label_cols)
    print(f"train={len(tr)} test={len(te)}")

    def feats(df, tag):
        cp = f"{args.out}/feat_{tag}.npz"
        if os.path.exists(cp):
            z = np.load(cp); return z["X"], z["ok"]
        X, ok = extract(enc, df[SIGNAL_COL].tolist(), args.device)
        np.savez(cp, X=X, ok=ok); return X, ok
    Xtr, otr = feats(tr, "train"); Xte, ote = feats(te, "test")
    tr, te = tr[otr].reset_index(drop=True), te[ote].reset_index(drop=True)
    sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

    L = [f"# Phase A probe — contrastive encoder ({os.path.basename(args.checkpoint)})\n",
         "vs Phase 0 reconstruction baseline.\n", "## Endpoints",
         "| Endpoint | n | pos | contrastive AUROC | recon baseline |", "|---|--:|--:|---|---|"]
    res = {"endpoints": {}, "patterns": {}}
    for name, (col, fn, base) in ENDPOINTS.items():
        ytr = pd.to_numeric(tr[col], errors="coerce"); yte = pd.to_numeric(te[col], errors="coerce")
        mtr, mte = ytr.notna().values, yte.notna().values
        a = roc_auc_score(fn(yte[mte].values),
                          LogisticRegression(max_iter=2000, class_weight="balanced")
                          .fit(Xtr[mtr], fn(ytr[mtr].values)).predict_proba(Xte[mte])[:, 1])
        res["endpoints"][name] = float(a)
        L.append(f"| {name} | {int(mte.sum())} | {int(fn(yte[mte].values).sum())} | **{a:.2f}** | {base} |")

    Ytr = tr[list(ECG_PATTERNS)].values.astype(int); Yte = te[list(ECG_PATTERNS)].values.astype(int)
    pat, preds = {}, {}
    for i, p in enumerate(ECG_PATTERNS):
        if Ytr[:, i].sum() < MIN_POS or Yte[:, i].sum() < MIN_POS:
            continue
        clf = LogisticRegression(solver="liblinear", class_weight="balanced").fit(Xtr, Ytr[:, i])
        pr = clf.predict_proba(Xte)[:, 1]; pat[p] = float(roc_auc_score(Yte[:, i], pr)); preds[p] = pr
    macro = float(np.mean(list(pat.values())))
    res["patterns"] = {"macro": macro, "per_pattern": pat, "n": len(pat)}
    L += [f"\n## Patterns: contrastive macro **{macro:.2f}** (recon baseline 0.86) over {len(pat)} patterns\n",
          "| Category | contrastive micro | recon |", "|---|---|---|"]
    rc = {"RHYTHM": "0.86", "CONDUCTION": "0.91", "CHAMBER ENLARGEMENT": "0.88",
          "INFARCT, ISCHEMIA": "0.87", "OTHER": "0.85", "PERICARDITIS": "0.95"}
    for cat, pats in DEEPECG_CATEGORIES.items():
        ys, ss = [], []
        for p in pats:
            if p in preds:
                i = ECG_PATTERNS.index(p); ys.append(Yte[:, i]); ss.append(preds[p])
        if ys:
            y, s = np.concatenate(ys), np.concatenate(ss)
            if len(np.unique(y)) == 2:
                L.append(f"| {cat} | {roc_auc_score(y, s):.2f} | {rc.get(cat,'')} |")
    json.dump(res, open(f"{args.out}/probe_phaseA.json", "w"), indent=2)
    open(f"{args.out}/probe_phaseA.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
