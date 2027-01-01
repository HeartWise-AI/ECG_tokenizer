"""E2 screen read-out: several checkpoints, each decoded once on the selection set, compared pairwise.

  python scripts/hillclimb/e2_score.py --run published=<dir> --run control=<dir> --run benchfmt=<dir> \
      --test benchfmt --base control --ref published --out experiments/hillclimb/results/E2

Each <dir> holds gen_A1.jsonl (corrected decoding, the setting adopted in E1) for the selection set. Scores are
the deterministic scores of the benchmark package; 95% intervals from 1,000 patient-level bootstraps, paired.
Aggregates only. Run in /volume/DeepECG-Bench/.venv. Reuses the functions of e1_score.py.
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
from deepecg_bench import parsers as P  # noqa: E402
from deepecg_bench.tasks import load_tasks  # noqa: E402

TEXT_ENDPOINTS = {"shd": "structural_heart_disease", "aco": "acs_severity", "afib_5y": "afib_risk", "lvef_le40": "lvef"}
#: Endpoints averaged in the summary line: the three outcome targets of the campaign (HANDOFF.md, section 1).
MEAN_ENDPOINTS = ["shd", "aco", "afib_5y"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=folder with gen_A1.jsonl")
    ap.add_argument("--test", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--qa", default=f"{S.DATA}/mhi_val_eval_benchfmt_qa_v1.parquet")
    ap.add_argument("--fit-qa", default=f"{S.DATA}/mhi_val_fit_benchfmt_qa_v1.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstraps", type=int, default=S.B)
    ap.add_argument("--title", default="E2 screen: training on the benchmark's answer format")
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.run)
    tasks = load_tasks()
    os.makedirs(a.out, exist_ok=True)
    qa = pd.read_parquet(a.qa)
    fit_mean = float(pd.read_parquet(a.fit_qa, columns=["waveform_name", "deepecho_Visually_Estimated_EF"]).drop_duplicates("waveform_name").deepecho_Visually_Estimated_EF.mean())
    gens, items = {}, {}
    for name, folder in runs.items():
        g = S.read_jsonl(os.path.join(folder, "gen_A1.jsonl"))
        df = qa.merge(g[["waveform_name", "prompt_category", "text"]], on=["waveform_name", "prompt_category"], how="left")
        if df.text.isna().any():
            raise SystemExit(f"{name}: {int(df.text.isna().sum())} of {len(df)} questions have no generation; the run is not complete")
        gens[name], items[name] = df, S.item_table(df, tasks)
    names = list(runs)
    pairs = [(a.test, a.base)] + ([(a.test, a.ref), (a.base, a.ref)] if a.ref else [])
    cats_all = sorted(qa.prompt_category.unique())
    cats = [c for c, n in qa.prompt_category.value_counts().items() if n >= tasks["qa"]["min_items_for_macro"]]
    res: dict = {"n_questions": len(qa), "n_ecgs": int(qa.waveform_name.nunique()), "bootstraps": a.bootstraps, "runs": runs, "arms": {n: {} for n in names}, "pairs": {}}
    md = [f"# {a.title}", "",
          f"Selection set: {res['n_ecgs']:,} ECGs (one per patient), {len(qa):,} questions, corrected decoding. 95% intervals: "
          f"patient-level bootstrap, {a.bootstraps} replicates, paired.", ""]

    def macro(idx, it):
        sub = it.iloc[idx]
        return np.nanmean([sub.score[sub.prompt_category == c].mean() for c in cats])

    # ---- item scores -----------------------------------------------------------------------------------------
    head = "| Question type | n | " + " | ".join(names) + " | " + " | ".join(f"{x} minus {y}" for x, y in pairs) + " |"
    md += ["## Item score by question type", "", head, "|" + "---|" * (2 + len(names) + len(pairs))]
    for n_ in names:
        res["arms"][n_]["item_score"] = {c: float(items[n_].score[items[n_].prompt_category == c].mean()) for c in cats_all}
        res["arms"][n_]["macro_item"] = float(macro(np.arange(len(qa)), items[n_]))
    ref_it = items[names[0]]
    for c in cats_all:
        mask = (ref_it.prompt_category == c).values
        g = ref_it.patient_group.values[mask]
        cells = []
        for x, y in pairs:
            dx, dy = items[x].score.values[mask], items[y].score.values[mask]
            d, lo, hi = S.boot(g, lambda i: dx[i].mean() - dy[i].mean(), a.bootstraps)
            res["pairs"].setdefault(f"{x}-{y}", {}).setdefault("item_score", {})[c] = [float(d), float(lo), float(hi)]
            cells.append(S.fmt(d, lo, hi))
        md.append(f"| {c} | {int(mask.sum()):,} | " + " | ".join(f"{res['arms'][n_]['item_score'][c]:.3f}" for n_ in names) + " | " + " | ".join(cells) + " |")
    g = ref_it.patient_group.values
    cells = []
    for x, y in pairs:
        d, lo, hi = S.boot(g, lambda i: macro(i, items[x]) - macro(i, items[y]), a.bootstraps)
        res["pairs"][f"{x}-{y}"]["macro_item"] = [float(d), float(lo), float(hi)]
        cells.append(S.fmt(d, lo, hi))
    md.append(f"| **macro over question types (n >= {tasks['qa']['min_items_for_macro']})** | | " + " | ".join(f"{res['arms'][n_]['macro_item']:.3f}" for n_ in names) + " | " + " | ".join(cells) + " |")
    md.append("")

    # ---- JSON labels -----------------------------------------------------------------------------------------
    md += ["## JSON interpretation labels", "", "| Run | parsed | label micro-F1 | label macro-F1 (labels with >= 20 reference ECGs) |", "|---|---|---|---|"]
    for n_ in names:
        cnt = S.json_label_counts(gens[n_], tasks)
        per = cnt.groupby("label")[["tp", "fp", "fn"]].sum()
        per = per[(per.tp + per.fn) >= 20]
        tot = cnt[["tp", "fp", "fn"]].sum()
        it = items[n_]
        parsed = float(it.parsed[it.prompt_category == "json_interpretation"].mean())
        micro, macro_f = float(S.f1(tot.tp, tot.fp, tot.fn)), float(np.nanmean(S.f1(per.tp.values, per.fp.values, per.fn.values)))
        res["arms"][n_]["json"] = {"parsed": parsed, "label_micro_f1": micro, "label_macro_f1": macro_f, "labels_in_macro": int(len(per))}
        md.append(f"| {n_} | {parsed:.3f} | {micro:.3f} | {macro_f:.3f} ({len(per)} labels) |")
    md.append("")

    # ---- LVEF ------------------------------------------------------------------------------------------------
    md += ["## LVEF (written number)", "", "| Run | n | answers with a number | mean absolute error, points | within 5 points | LVEF <= 40%: AUROC of the number |", "|---|---|---|---|---|---|"]
    for n_ in names:
        d = gens[n_][gens[n_].prompt_category == "lvef"]
        pred = d.text.map(lambda t: P.ef_percent(t) if isinstance(t, str) else None).astype(float)
        err = np.abs(pred.fillna(fit_mean).values - d.deepecho_Visually_Estimated_EF.values)
        e = {"n": int(len(d)), "parsed": float(pred.notna().mean()), "mae": float(err.mean()), "within5": float((err <= 5).mean()),
             "auroc_le40": S.auroc((d.deepecho_Visually_Estimated_EF.round(1) <= 40).astype(float).values, -pred.fillna(fit_mean).values)}
        res["arms"][n_]["lvef"] = e
        md.append(f"| {n_} | {e['n']:,} | {e['parsed']:.3f} | {e['mae']:.2f} | {e['within5']:.3f} | {e['auroc_le40']:.3f} |")
    md.append("")

    # ---- outcome questions, written answer -------------------------------------------------------------------
    ecg = qa.drop_duplicates("waveform_name").set_index("waveform_name")
    lab = S.labels(ecg)
    md += ["## Outcome questions (written answer)", "", "| Endpoint | n (positives) | Run | Sensitivity | Specificity | Balanced accuracy | AUROC of the score |", "|---|---|---|---|---|---|---|"]
    for ep, cat in TEXT_ENDPOINTS.items():
        y = lab[ep].dropna()
        for n_ in names:
            d = gens[n_][gens[n_].prompt_category == cat].set_index("waveform_name").reindex(y.index)
            pred, score = S.text_readout(ep, d.text.values, y.values)
            se, sp, ba = S.sens_spec(y.values, pred)
            res["arms"][n_].setdefault("endpoints", {})[ep] = {"n": int(len(y)), "positives": int(y.sum()), "sens": se, "spec": sp, "bal_acc": ba, "auroc": S.auroc(y.values, score)}
            md.append(f"| {ep} | {len(y):,} ({int(y.sum())}) | {n_} | {se:.3f} | {sp:.3f} | {ba:.3f} | {S.auroc(y.values, score):.3f} |")
    md.append("")

    # ---- written outcome answers: paired differences of balanced accuracy -------------------------------------
    # One ECG per patient in the selection set, so resampling ECGs is the patient-level bootstrap. An endpoint
    # without a positive or a negative in a replicate is left out of that replicate's mean.
    eps = [e for e in MEAN_ENDPOINTS if e in TEXT_ENDPOINTS]
    ys = {ep: lab[ep].reindex(ecg.index).values.astype(float) for ep in TEXT_ENDPOINTS}
    preds = {}
    for ep, cat in TEXT_ENDPOINTS.items():
        known = ~np.isnan(ys[ep])
        for n_ in names:
            d = gens[n_][gens[n_].prompt_category == cat].set_index("waveform_name").reindex(ecg.index[known])
            full = np.full(len(ecg), np.nan)
            full[known] = S.text_readout(ep, d.text.values, ys[ep][known])[0]
            preds[n_, ep] = full

    def bal_acc(n_, ep, i):
        y, pr = ys[ep][i], preds[n_, ep][i]
        k = ~np.isnan(y)
        return S.sens_spec(y[k], pr[k])[2]

    groups = np.arange(len(ecg))
    md += ["## Written outcome answers: differences of balanced accuracy", "",
           "| Endpoint | " + " | ".join(f"{x} minus {y}" for x, y in pairs) + " |", "|" + "---|" * (1 + len(pairs))]
    for ep in list(TEXT_ENDPOINTS) + ["mean of " + ", ".join(eps)]:
        cells = []
        for x, y in pairs:
            if ep in TEXT_ENDPOINTS:
                stat = lambda i, x=x, y=y, ep=ep: bal_acc(x, ep, i) - bal_acc(y, ep, i)  # noqa: E731
            else:
                stat = lambda i, x=x, y=y: np.nanmean([bal_acc(x, e, i) for e in eps]) - np.nanmean([bal_acc(y, e, i) for e in eps])  # noqa: E731
            d, lo, hi = S.boot(groups, stat, a.bootstraps)
            res["pairs"].setdefault(f"{x}-{y}", {}).setdefault("bal_acc", {})[ep] = [float(d), float(lo), float(hi)]
            cells.append(S.fmt(d, lo, hi))
        md.append(f"| {ep} | " + " | ".join(cells) + " |")
    for n_ in names:
        res["arms"][n_]["mean_bal_acc"] = float(np.nanmean([bal_acc(n_, e, groups) for e in eps]))
    md += ["", "Mean balanced accuracy over " + ", ".join(eps) + ": " + "; ".join(f"{n_} {res['arms'][n_]['mean_bal_acc']:.3f}" for n_ in names), ""]
    with open(os.path.join(a.out, "e2_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.out, "e2_results.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
