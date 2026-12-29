"""E5: Yes/No probability readout of the outcome questions for a checkpoint, against its written answers.

For each run (name=selection-set folder,fitting-set folder, each with gen_A1.jsonl and readout.jsonl) and each
outcome: the written answer and the probability readout of experiment 1 (mean Yes/No margin, logistic fit and
Youden threshold on the threshold-fitting half, applied unchanged to the selection set). Paired patient-level
bootstrap differences of balanced accuracy: probability minus written within each run, and the first run against
the last (written and probability). Aggregates only. Run in /volume/DeepECG-Bench/.venv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_score as S  # noqa: E402

MEAN_ENDPOINTS = ["shd", "aco", "afib_5y"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=selection folder,fitting folder; the first run is the candidate")
    ap.add_argument("--qa", default=f"{S.DATA}/mhi_val_eval_benchfmt_qa_v1.parquet")
    ap.add_argument("--fit-qa", default=f"{S.DATA}/mhi_val_fit_benchfmt_qa_v1.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstraps", type=int, default=S.B)
    a = ap.parse_args()
    runs = {r.split("=", 1)[0]: r.split("=", 1)[1].split(",") for r in a.run}
    names = list(runs)
    os.makedirs(a.out, exist_ok=True)
    qa, fqa = pd.read_parquet(a.qa), pd.read_parquet(a.fit_qa)
    ecg, fecg = qa.drop_duplicates("waveform_name").set_index("waveform_name"), fqa.drop_duplicates("waveform_name").set_index("waveform_name")
    lab, flab = S.labels(ecg), S.labels(fecg)
    ys = {ep: lab[ep].reindex(ecg.index).values.astype(float) for ep in S.ENDPOINTS}
    preds, res = {}, {"bootstraps": a.bootstraps, "runs": runs, "endpoints": {}, "platt": {}, "pairs": {}}
    md = ["# E5: Yes/No probability readout of the outcome questions", "",
          f"Selection set: {len(ecg):,} ECGs (one per patient). Thresholds fitted on the threshold-fitting half ({len(fecg):,} ECGs) and applied "
          f"unchanged. 95% intervals: patient-level bootstrap, {a.bootstraps} replicates, paired.", "",
          "| Outcome | n (positives) | Run | Readout | Sensitivity | Specificity | Balanced accuracy | AUROC of the score | Probability minus written |", "|---|---|---|---|---|---|---|---|---|"]
    groups = np.arange(len(ecg))

    def bal_acc(key, ep, i):
        y, pr = ys[ep][i], preds[key, ep][i]
        k = ~np.isnan(y)
        return S.sens_spec(y[k], pr[k])[2]

    for ep, (cat, margin_name) in S.ENDPOINTS.items():
        known = ~np.isnan(ys[ep])
        y = ys[ep][known]
        for n_ in names:
            g, ro = S.read_jsonl(os.path.join(runs[n_][0], "gen_A1.jsonl")), S.read_jsonl(os.path.join(runs[n_][0], "readout.jsonl"))
            fro = S.read_jsonl(os.path.join(runs[n_][1], "readout.jsonl"))
            d = g[g.prompt_category == cat].set_index("waveform_name").reindex(ecg.index[known])
            if d.text.isna().any():
                raise SystemExit(f"{n_}: {int(d.text.isna().sum())} {cat} answers missing on the selection set")
            wp, ws = S.text_readout(ep, d.text.values, y)
            mg = ro[(ro.kind == "margin") & (ro.name == margin_name)].set_index("waveform_name").margins.map(np.mean).reindex(ecg.index[known])
            fm = fro[(fro.kind == "margin") & (fro.name == margin_name)].set_index("waveform_name").margins.map(np.mean)
            fy = flab[ep].reindex(fm.index)
            keep = fy.notna() & fm.notna()
            if mg.isna().any() or keep.sum() < 50 or fy[keep].nunique() < 2:
                raise SystemExit(f"{n_}: probability readout of {ep} is incomplete (selection missing {int(mg.isna().sum())}, fitting n {int(keep.sum())})")
            pa_, pb_, thr = S.platt_youden(fm[keep].values, fy[keep].values)
            prob = 1 / (1 + np.exp(-(pa_ * mg.values + pb_)))
            res["platt"].setdefault(n_, {})[ep] = {"a": pa_, "b": pb_, "threshold": thr, "n_fit": int(keep.sum()), "fit_positives": int(fy[keep].sum())}
            for kind, pred, score in (("written", wp, ws), ("probability", (prob >= thr).astype(float), prob)):
                full = np.full(len(ecg), np.nan)
                full[known] = pred
                preds[(n_, kind), ep] = full
                se, sp, ba = S.sens_spec(y, pred)
                diff = ""
                if kind == "probability":
                    dd, lo, hi = S.boot(groups, lambda i, n_=n_, ep=ep: bal_acc((n_, "probability"), ep, i) - bal_acc((n_, "written"), ep, i), a.bootstraps)
                    res["pairs"].setdefault(f"{n_}: probability minus written", {})[ep] = [float(dd), float(lo), float(hi)]
                    diff = S.fmt(dd, lo, hi)
                res["endpoints"].setdefault(ep, {})[f"{n_} {kind}"] = {"n": int(len(y)), "positives": int(y.sum()), "sens": se, "spec": sp, "bal_acc": ba, "auroc": S.auroc(y, score)}
                md.append(f"| {ep} | {len(y):,} ({int(y.sum())}) | {n_} | {kind} | {se:.3f} | {sp:.3f} | {ba:.3f} | {S.auroc(y, score):.3f} | {diff} |")
    md.append("")

    def mean_ba(key, i):
        return np.nanmean([bal_acc(key, e, i) for e in MEAN_ENDPOINTS])

    md += ["## Mean balanced accuracy over " + ", ".join(MEAN_ENDPOINTS), "", "| Run and readout | Mean balanced accuracy |", "|---|---|"]
    keys = [(n_, k) for n_ in names for k in ("written", "probability")]
    for key in keys:
        res.setdefault("mean_bal_acc", {})[" ".join(key)] = float(mean_ba(key, groups))
        md.append(f"| {key[0]} {key[1]} | {mean_ba(key, groups):.3f} |")
    cand, ref = names[0], names[-1]
    comps = [((cand, "probability"), (cand, "written"))]
    if ref != cand:
        comps += [((cand, "probability"), (ref, "written")), ((cand, "probability"), (ref, "probability")), ((cand, "written"), (ref, "written"))]
    md += ["", "## Differences", "", "| Comparison | " + " | ".join(list(S.ENDPOINTS) + ["mean of " + ", ".join(MEAN_ENDPOINTS)]) + " |", "|" + "---|" * (2 + len(S.ENDPOINTS))]
    for x, y_ in comps:
        cells = []
        for ep in list(S.ENDPOINTS) + ["mean"]:
            stat = (lambda i, x=x, y_=y_: mean_ba(x, i) - mean_ba(y_, i)) if ep == "mean" else (lambda i, x=x, y_=y_, ep=ep: bal_acc(x, ep, i) - bal_acc(y_, ep, i))
            dd, lo, hi = S.boot(groups, stat, a.bootstraps)
            res["pairs"].setdefault(f"{' '.join(x)} minus {' '.join(y_)}", {})[ep] = [float(dd), float(lo), float(hi)]
            cells.append(S.fmt(dd, lo, hi))
        md.append(f"| {' '.join(x)} minus {' '.join(y_)} | " + " | ".join(cells) + " |")
    md.append("")
    with open(os.path.join(a.out, "e5_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.out, "e5_results.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
