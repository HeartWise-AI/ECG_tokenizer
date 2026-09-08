#!/usr/bin/env python3
"""GATE for the time-major tokenizer arm of the bake-off (GOAL.md, Experiment 2).

Question: if the tokenizer quantised TIME SLICES (the transpose of what it quantises today),
how much of the time-axis information would survive the discrete interface?

Zero tokenizer training. We take the frozen encoder's continuous z (cached by
scripts/probe_axis_views.py), transpose to time-major slices (B, 82, 128), quantise every
82-dim... no — every 128-dim slice vector offline with k-means at several codebook sizes, and
run the SAME MIL time-token probes on the quantised tensor that scored 0.86 on the continuous
one. The codebook is fit on TRAIN patients only (same GroupShuffleSplit seed as the axis
probe); fitting on test would leak.

Decision rule (pre-registered in GOAL.md): quantised mil_time macro >= ~0.83 vs the continuous
0.86 baseline => the time-major arm enters the tokenizer bake-off. Collapse below that => the
arm is dead at the discrete interface and the bake-off runs split-RVQ + FSQ only.

Run on CPU (--device -1) while Stage-3 owns the GPUs.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, "/volume/ECG_tokenizer")
sys.path.insert(0, "/volume/ECG_tokenizer/scripts")

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

import probe_axis_views as pav  # reuse split/labels/probes so numbers are comparable
from utils.constants import ECG_PATTERNS

PROBE_SUBSET = [p for p in pav.PROBES if p[0] in ("marg_chan", "mil_time_lse", "mil_time_max")]


def quantize(train_slices, all_slices, k, seed=0, residual_levels=1):
    """Fit k-means on TRAIN slices only; return all slices snapped to centroids.

    residual_levels=2 emulates a 2-level residual quantiser (RVQ-style): a second codebook
    of the same size is fit on the train residuals and its reconstruction is added back.
    """
    rec = np.zeros_like(all_slices)
    resid_train, resid_all = train_slices, all_slices
    for lvl in range(residual_levels):
        km = MiniBatchKMeans(n_clusters=k, batch_size=8192, n_init=3,
                             max_no_improvement=20, random_state=seed + lvl)
        km.fit(resid_train)
        c_all = km.cluster_centers_[km.predict(resid_all)]
        rec = rec + c_all
        if lvl + 1 < residual_levels:
            resid_train = resid_train - km.cluster_centers_[km.predict(resid_train)]
            resid_all = resid_all - c_all
    return rec.astype(np.float32)


def run_probes(time_tok, tr, te, labels, clinical, dev):
    feats = {
        "time_tok": pav._std_gpu(time_tok[tr], time_tok[te], dev),
        "marg_chan": pav._std_gpu(time_tok.mean(axis=1)[tr], time_tok.mean(axis=1)[te], dev),
    }
    fkey = {"marg_chan": "marg_chan", "mil_time_lse": "time_tok", "mil_time_max": "time_tok"}
    res = {"diagnostic": {}, "clinical": {}}
    for li, (lab, y) in enumerate(labels.items()):
        row = {}
        for pname, _, kind in PROBE_SUBSET:
            Xtr, Xte = feats[fkey[pname]]
            s = pav._fit(Xtr, y[tr], Xte, kind, dev, seed=li)
            row[pname] = round(float(roc_auc_score(y[te], s)), 4)
        row["n_pos"] = int(y.sum())
        res["diagnostic"][lab] = row
    for name, (y, ok) in clinical.items():
        tr_sub, te_sub = np.flatnonzero(ok[tr]), np.flatnonzero(ok[te])
        row = {}
        for pname, _, kind in PROBE_SUBSET:
            Xtr, Xte = feats[fkey[pname]]
            s = pav._fit(Xtr[tr_sub], y[tr][ok[tr]], Xte[te_sub], kind, dev, seed=99)
            row[pname] = round(float(roc_auc_score(y[te][ok[te]], s)), 4)
        res["clinical"][name] = row
    names = [p[0] for p in PROBE_SUBSET]
    loc = [l for l in labels if any(k in l for k in pav.LOCALISED_KEYS)]
    res["macro_all"] = {p: round(float(np.mean([res["diagnostic"][l][p] for l in labels])), 4)
                        for p in names}
    res["macro_localised"] = {p: round(float(np.mean([res["diagnostic"][l][p] for l in loc])), 4)
                              for p in names}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/volume/ECG_tokenizer/analysis/tokenizer_axis_probe/"
                                       "z_cache_X1_SPLIT_n10000.npy")
    ap.add_argument("--device", type=int, default=-1, help="GPU index, or -1 for CPU")
    ap.add_argument("--ks", default="512,1024,4096")
    ap.add_argument("--out", default="/volume/ECG_tokenizer/analysis/tokenizer_axis_probe/"
                                     "time_slice_quantization_gate.json")
    a = ap.parse_args()
    dev = torch.device("cuda", a.device) if a.device >= 0 else torch.device("cpu")

    Z = np.load(a.cache).astype(np.float32)                     # (B, 128 chan, 82 time)
    n = len(Z)
    qa = pd.read_parquet(pav.QA_TEST, columns=(
        ["waveform_name", "waveform_path_psa", "dataset", "deepecho_Visually_Estimated_EF",
         "echonext_shd_binary", "afib_label_5y", "acs_condition_is_acute", "new_PatientID"]
        + ECG_PATTERNS)).drop_duplicates("waveform_name").head(n).reset_index(drop=True)
    assert len(qa) == n, "cache/parquet row mismatch — cache was built from this exact head(n)"

    g = qa["new_PatientID"].astype(str).values
    tr, te = next(GroupShuffleSplit(n_splits=1, train_size=0.7, random_state=42).split(Z, groups=g))
    assert len(set(g[tr]) & set(g[te])) == 0

    labels = {}
    for lab in ECG_PATTERNS:
        y = pd.to_numeric(qa[lab], errors="coerce").fillna(0).ge(1).astype(int).values
        if y[tr].sum() >= 20 and y[te].sum() >= 10:
            labels[lab] = y
    bins = {"lvef_le40": ("deepecho_Visually_Estimated_EF", lambda v: (v <= 40).astype(int)),
            "shd": ("echonext_shd_binary", lambda v: (v >= 1).astype(int)),
            "afib_5y": ("afib_label_5y", lambda v: (v >= 1).astype(int)),
            "acs_acute": ("acs_condition_is_acute", lambda v: (v >= 1).astype(int))}
    clinical = {}
    for name, (col, fn) in bins.items():
        v = pd.to_numeric(qa[col], errors="coerce").values
        ok = np.isfinite(v)
        y = np.where(ok, fn(np.nan_to_num(v)), 0).astype(int)
        if y[tr[ok[tr]]].sum() >= 20 and y[te[ok[te]]].sum() >= 10:
            clinical[name] = (y, ok)
    print(f"[gate] n={n}, labels={len(labels)}, clinical={list(clinical)}", flush=True)

    time_tok = np.ascontiguousarray(Z.transpose(0, 2, 1))       # (B, 82 time, 128 feat)
    slices_all = time_tok.reshape(-1, time_tok.shape[-1])       # (B*82, 128)
    train_mask = np.zeros(n, bool); train_mask[tr] = True
    slices_train = time_tok[train_mask].reshape(-1, time_tok.shape[-1])

    results = {"n": n, "cache": a.cache, "arms": {}}
    print("[gate] continuous baseline (should reproduce the axis probe):", flush=True)
    t0 = time.time()
    results["arms"]["continuous"] = run_probes(time_tok, tr, te, labels, clinical, dev)
    print(f"  continuous macro_all={results['arms']['continuous']['macro_all']}"
          f" ({(time.time()-t0)/60:.1f} min)", flush=True)

    arms = [(f"kmeans_k{k}", int(k), 1) for k in a.ks.split(",")] + [("residual2_k512", 512, 2)]
    for name, k, levels in arms:
        t0 = time.time()
        rec = quantize(slices_train, slices_all, k, residual_levels=levels)
        qt = rec.reshape(time_tok.shape)
        mse = float(np.mean((qt - time_tok) ** 2))
        r = run_probes(qt, tr, te, labels, clinical, dev)
        r["recon_mse"] = round(mse, 6)
        results["arms"][name] = r
        print(f"  {name}: macro_all={r['macro_all']} mse={mse:.4f}"
              f" ({(time.time()-t0)/60:.1f} min)", flush=True)

    json.dump(results, open(a.out, "w"), indent=2)
    print(f"[saved] {a.out}", flush=True)


if __name__ == "__main__":
    main()
