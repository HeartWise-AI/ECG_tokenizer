"""Score experiment 1 (pre-registered in experiments/hillclimb/prereg/2026-12-21_E1_decoding_readout.md).

Reads the raw outputs of scripts/hillclimb/e1_decoding_readout.py and writes aggregates only (JSON + Markdown).
Item scores come from the DeepECG-Bench package (`deepecg_bench.qa.score_answer`, tasks.yaml), so the numbers are
computed as the benchmark computes them. Intervals: patient-level bootstrap, 1,000 replicates, seed 0; differences
are paired and taken against arm A0 (published decoding).

Scorer details fixed before any result existed:
  - an answer that cannot be parsed scores 0 for its item; for the LVEF error it is given the mean reference LVEF
    of the fitting set (a constant);
  - text readout of the outcome questions as in deepecg_bench.evaluate._text_readout: structural heart disease =
    leading Yes/No or the stated / negated term; acute occlusion = the benchmark's coronary parser; AFib = risk
    level 0/1/2 (positive = moderate or high, label afib_label_5y); LVEF <= 40% = the written number; an
    unreadable answer is placed on the wrong side;
  - A2: expected LVEF = 10 * E[first digit] + E[second digit] (one digit: E[first digit]) from readout.jsonl;
  - A3: least-squares line reference ~ written number on the fitting set, applied to the A1 number;
  - A4: mean of the four Yes/No margins, logistic (Platt) fit and Youden threshold on the fitting set.

Usage (DeepECG-Bench environment):
  python scripts/hillclimb/e1_score.py --run-dir RUNS/E1_e4dw86nh --out experiments/hillclimb/results/E1
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from deepecg_bench import parsers as P
from deepecg_bench.qa import _json_pairs, score_answer
from deepecg_bench.tasks import load_tasks

DATA = "/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt"
ENDPOINTS = {  # name -> (question category of the text readout, margin name)
    "shd": ("structural_heart_disease", "shd"),
    "aco": ("acs_severity", "acute_coronary_occlusion"),
    "afib_5y": ("afib_risk", "incident_afib_5y"),
    "lvef_le40": ("lvef", "lvef_lte_40"),
}
B, SEED = 1000, 0


def read_jsonl(path: str) -> pd.DataFrame:
    return pd.DataFrame([json.loads(line) for line in open(path)]) if os.path.exists(path) else pd.DataFrame()


def load(qa_path: str, run_dir: str, arms: list[str]):
    qa = pd.read_parquet(qa_path)
    gens = {}
    for arm in arms:
        g = read_jsonl(os.path.join(run_dir, f"gen_{arm}.jsonl"))
        if len(g):
            gens[arm] = qa.merge(g[["waveform_name", "prompt_category", "text"]], on=["waveform_name", "prompt_category"], how="left")
    return qa, gens, read_jsonl(os.path.join(run_dir, "readout.jsonl"))


def labels(ecg: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=ecg.index)
    out["shd"] = ecg.echonext_shd
    sev = ecg.acs_condition_severity
    out["aco"] = np.where(sev.isna(), np.nan, sev.astype(str).str.startswith("Acute").astype(float))
    a5 = ecg.afib_label_5y
    out["afib_5y"] = np.where(a5.isna(), np.nan, (a5.astype(str) == "True").astype(float))
    ef = ecg.deepecho_Visually_Estimated_EF
    out["lvef_le40"] = np.where(ef.isna(), np.nan, (ef.round(1) <= 40).astype(float))
    return out


def text_score(endpoint: str, text):
    """Score read from the text answer, as in deepecg_bench.evaluate._text_readout: Yes/No as 1/0, the AFib risk
    level 0/1/2, minus the written LVEF. None when the answer cannot be read."""
    if endpoint == "shd":
        v = P.binary_answer(text, P.SHD_TERMS)
    elif endpoint == "aco":
        v = P.coronary_answer(text)["acute"]
    elif endpoint == "afib_5y":
        v = P.afib_risk_level(text)
    else:
        ef = P.ef_percent(text)
        v = None if ef is None else -ef
    return None if v is None else float(v)


#: Text score at or above this value = positive answer (AFib: moderate or high risk; LVEF: number <= 40).
TEXT_CUT = {"shd": 0.5, "aco": 0.5, "afib_5y": 1.0, "lvef_le40": -40.0}


def text_readout(endpoint: str, texts, y: np.ndarray):
    """(binary prediction, score) from text answers; an unreadable answer is placed on the wrong side, as in the
    benchmark."""
    raw = [text_score(endpoint, t) if isinstance(t, str) else None for t in texts]
    parsed = np.array([v is not None for v in raw])
    s = np.array([v if v is not None else np.nan for v in raw], float)
    lo, hi = np.nanmin(s, initial=0.0) - 1, np.nanmax(s, initial=1.0) + 1
    s = np.where(parsed, s, np.where(y == 1, lo, hi))
    return (s >= TEXT_CUT[endpoint]).astype(float), s


def item_table(df: pd.DataFrame, tasks: dict) -> pd.DataFrame:
    rows = [score_answer(r.prompt_category, r.prompt, r.generated_answer, r.text, tasks) for r in df.itertuples(index=False)]
    out = pd.DataFrame(rows)
    out["waveform_name"], out["prompt_category"], out["patient_group"] = df.waveform_name.values, df.prompt_category.values, df.patient_group.values
    return out


def json_label_counts(df: pd.DataFrame, tasks: dict) -> pd.DataFrame:
    """Per ECG and label: tp / fp / fn of the JSON answer (for the macro-F1 over labels)."""
    keys, rows = tasks["json"]["label_keys"], []
    for r in df[df.prompt_category == "json_interpretation"].itertuples(index=False):
        ref = _json_pairs(P.parse_json(r.generated_answer) or {}, keys)
        pred = _json_pairs(P.parse_json(r.text) or {}, keys)
        for lab in ref | pred:
            rows.append((r.patient_group, lab[1], int(lab in ref and lab in pred), int(lab in pred and lab not in ref), int(lab in ref and lab not in pred)))
    return pd.DataFrame(rows, columns=["patient_group", "label", "tp", "fp", "fn"])


def f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), np.nan)


def auroc(y, s):
    y, s = np.asarray(y, float), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().values
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def sens_spec(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    se = pred[y == 1].mean() if (y == 1).any() else np.nan
    sp = 1 - pred[y == 0].mean() if (y == 0).any() else np.nan
    return float(se), float(sp), float((se + sp) / 2)


def platt_youden(m, y):
    """Logistic fit p = sigmoid(a*m + b), then the threshold with the largest sens + spec.

    Fitted with scikit-learn (near-unregularised). The first version used undamped Newton steps, which diverged
    on two endpoints (slope about 1e8, every probability 0 or 1); the check below stops the run if that recurs."""
    from sklearn.linear_model import LogisticRegression

    m, y = np.asarray(m, float), np.asarray(y, float)
    fit = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(m.reshape(-1, 1), y.astype(int))
    a, b = float(fit.coef_[0, 0]), float(fit.intercept_[0])
    if not (np.isfinite(a) and np.isfinite(b)) or abs(a) > 1e3:
        raise RuntimeError(f"calibration fit did not converge: a={a}, b={b}")
    p = 1 / (1 + np.exp(-(a * m + b)))
    best = max(np.unique(p), key=lambda t: sens_spec(y, p >= t)[2])
    return a, b, float(best)


def boot(groups: np.ndarray, stat, b: int = B, seed: int = SEED):
    """Patient-level bootstrap of `stat(index array)`; returns the point value and a 95% interval (arrays ok)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    point = np.asarray(stat(np.arange(len(groups))), float)
    reps = []
    for _ in range(b):
        pick = rng.integers(0, len(uniq), len(uniq))
        reps.append(np.asarray(stat(np.concatenate([members[i] for i in pick])), float))
    lo, hi = np.nanpercentile(np.stack(reps), [2.5, 97.5], axis=0)
    return point, lo, hi


def fmt(point, lo, hi, digits=3):
    return f"{float(point):.{digits}f} ({float(lo):.{digits}f} to {float(hi):.{digits}f})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="folder with eval/ and fit/ outputs")
    ap.add_argument("--eval-qa", default=f"{DATA}/mhi_val_eval_benchfmt_qa_v1.parquet")
    ap.add_argument("--fit-qa", default=f"{DATA}/mhi_val_fit_benchfmt_qa_v1.parquet")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstraps", type=int, default=B)
    a = ap.parse_args()
    tasks = load_tasks()
    os.makedirs(a.out, exist_ok=True)
    qa, gens, ro = load(a.eval_qa, os.path.join(a.run_dir, "eval"), ["A0", "A1"])
    fit_qa, fit_gens, fit_ro = load(a.fit_qa, os.path.join(a.run_dir, "fit"), ["A1"])
    res: dict = {"n_questions": len(qa), "n_ecgs": int(qa.waveform_name.nunique()), "bootstraps": a.bootstraps, "arms": {}, "notes": []}
    md = ["# E1 results: decoding and readout on the frozen published model", "",
          f"Evaluation set: {res['n_ecgs']:,} ECGs (one per patient), {len(qa):,} questions. 95% intervals: patient-level bootstrap, "
          f"{a.bootstraps} replicates. Differences are paired, against A0 (published decoding).", ""]

    # ---- item scores by question type, A0 vs A1 -------------------------------------------------------------
    items = {arm: item_table(df, tasks) for arm, df in gens.items()}
    for arm, df in gens.items():
        res["arms"][arm] = {"answered": float(df.text.notna().mean())}
    if "A0" in items:
        cats = [c for c, n in qa.prompt_category.value_counts().items() if n >= tasks["qa"]["min_items_for_macro"]]
        base = items["A0"]
        md += ["## Item score by question type", "", "| Question type | n | A0 | A1 | A1 minus A0 |", "|---|---|---|---|---|"]
        for arm in items:
            it = items[arm]
            res["arms"][arm]["item_score"] = {c: float(it.score[it.prompt_category == c].mean()) for c in sorted(qa.prompt_category.unique())}
            res["arms"][arm]["parsed"] = {c: float(it.parsed[it.prompt_category == c].mean()) for c in sorted(qa.prompt_category.unique())}

        def macro(idx, it):
            sub = it.iloc[idx]
            return np.nanmean([sub.score[sub.prompt_category == c].mean() for c in cats])

        if "A1" in items:
            other = items["A1"]
            assert (base.waveform_name.values == other.waveform_name.values).all()
            for c in sorted(qa.prompt_category.unique()):
                mask = (base.prompt_category == c).values
                g = base.patient_group.values[mask]
                s0, s1 = base.score.values[mask], other.score.values[mask]
                d, lo, hi = boot(g, lambda i: s1[i].mean() - s0[i].mean(), a.bootstraps)
                md.append(f"| {c} | {mask.sum():,} | {s0.mean():.3f} | {s1.mean():.3f} | {fmt(d, lo, hi)} |")
                res["arms"]["A1"].setdefault("diff_vs_A0", {})[c] = [float(d), float(lo), float(hi)]
            g = base.patient_group.values
            d, lo, hi = boot(g, lambda i: macro(i, other) - macro(i, base), a.bootstraps)
            m0, m1 = macro(np.arange(len(base)), base), macro(np.arange(len(base)), other)
            md.append(f"| **macro over question types (n >= {tasks['qa']['min_items_for_macro']})** | | {m0:.3f} | {m1:.3f} | {fmt(d, lo, hi)} |")
            res["arms"]["A0"]["macro_item"], res["arms"]["A1"]["macro_item"] = float(m0), float(m1)
            res["arms"]["A1"]["macro_item_diff_vs_A0"] = [float(d), float(lo), float(hi)]
        md.append("")

    # ---- JSON labels ---------------------------------------------------------------------------------------
    md += ["## JSON interpretation labels", "", "| Arm | parsed | label micro-F1 | label macro-F1 (labels with >= 20 reference ECGs) |", "|---|---|---|---|"]
    for arm, df in gens.items():
        lc = json_label_counts(df[df.text.notna()].assign(text=lambda d: d.text), tasks) if len(df) else pd.DataFrame()
        if not len(lc):
            continue
        tot = lc[["tp", "fp", "fn"]].sum()
        per = lc.groupby("label")[["tp", "fp", "fn"]].sum()
        per = per[(per.tp + per.fn) >= 20]
        micro, macro_f = float(f1(tot.tp, tot.fp, tot.fn)), float(np.nanmean(f1(per.tp.values, per.fp.values, per.fn.values)))
        parsed = float(items[arm].parsed[items[arm].prompt_category == "json_interpretation"].mean())
        res["arms"][arm]["json"] = {"parsed": parsed, "label_micro_f1": micro, "label_macro_f1": macro_f, "labels_in_macro": int(len(per))}
        md.append(f"| {arm} | {parsed:.3f} | {micro:.3f} | {macro_f:.3f} ({len(per)} labels) |")
    md.append("")

    # ---- LVEF ----------------------------------------------------------------------------------------------
    ecg = qa.drop_duplicates("waveform_name").set_index("waveform_name")
    fit_ecg = fit_qa.drop_duplicates("waveform_name").set_index("waveform_name")
    fit_mean = float(fit_ecg.deepecho_Visually_Estimated_EF.mean())
    lv = {}
    for arm, df in gens.items():
        d = df[df.prompt_category == "lvef"].set_index("waveform_name")
        lv[arm] = pd.DataFrame({"ref": d.deepecho_Visually_Estimated_EF, "pred": d.text.map(lambda t: P.ef_percent(t) if isinstance(t, str) else None).astype(float), "g": d.patient_group})
    if "A1" in lv and len(ro):
        dg = ro[ro.kind == "lvef"].set_index("waveform_name")

        def expected(r):
            if not isinstance(r.get("p_first"), list):
                return np.nan
            e1 = float(np.dot(np.arange(10), r["p_first"]))
            return 10 * e1 + float(np.dot(np.arange(10), r["p_second"])) if isinstance(r.get("p_second"), list) else e1

        ev = dg.apply(expected, axis=1).reindex(lv["A1"].index)
        lv["A2"] = lv["A1"].assign(pred=ev.where(ev.notna(), lv["A1"].pred))
        if "A1" in fit_gens:
            f = fit_gens["A1"][fit_gens["A1"].prompt_category == "lvef"]
            fp = f.text.map(lambda t: P.ef_percent(t) if isinstance(t, str) else None).astype(float)
            ok = fp.notna() & f.deepecho_Visually_Estimated_EF.notna()
            if ok.sum() >= 30:
                slope, intercept = np.polyfit(fp[ok], f.deepecho_Visually_Estimated_EF[ok], 1)
                lv["A3"] = lv["A1"].assign(pred=(intercept + slope * lv["A1"].pred).clip(5, 85))
                res["lvef_linear_fit"] = {"slope": float(slope), "intercept": float(intercept), "n_fit": int(ok.sum())}
    if lv:
        md += ["## LVEF", "", "| Arm | n | answers with a number | mean absolute error, points | minus A0 | within 5 points | LVEF <= 40%: AUROC of the number |", "|---|---|---|---|---|---|---|"]
        ref0 = lv.get("A0")
        for arm, d in lv.items():
            pred = d.pred.fillna(fit_mean).values
            err = np.abs(pred - d.ref.values)
            entry = {"n": int(len(d)), "parsed": float(d.pred.notna().mean()), "mae": float(err.mean()), "within5": float((err <= 5).mean()),
                     "auroc_le40": auroc((d.ref.round(1) <= 40).astype(float), -pred)}
            diff = ""
            if ref0 is not None and arm != "A0":
                e0 = np.abs(ref0.pred.fillna(fit_mean).values - ref0.ref.values)
                dd, lo, hi = boot(d.g.values, lambda i: err[i].mean() - e0[i].mean(), a.bootstraps)
                entry["mae_diff_vs_A0"] = [float(dd), float(lo), float(hi)]
                diff = fmt(dd, lo, hi, 2)
            res["arms"].setdefault(arm, {})["lvef"] = entry
            md.append(f"| {arm} | {entry['n']:,} | {entry['parsed']:.3f} | {entry['mae']:.2f} | {diff} | {entry['within5']:.3f} | {entry['auroc_le40']:.3f} |")
        md.append("")

    # ---- outcome questions: text against margin ------------------------------------------------------------
    lab, fit_lab = labels(ecg), labels(fit_ecg)
    md += ["## Outcome questions (Yes/No)", "", "| Endpoint | n (positives) | Readout | Sensitivity | Specificity | Balanced accuracy | minus A0 text | AUROC of the score |", "|---|---|---|---|---|---|---|---|"]
    for name, (cat, margin_name) in ENDPOINTS.items():
        y = lab[name].dropna()
        if y.nunique() < 2:
            continue
        rows, base_pred = {}, None
        for arm, df in gens.items():
            d = df[df.prompt_category == cat].set_index("waveform_name").reindex(y.index)
            rows[f"{arm} text"] = text_readout(name, d.text.values, y.values)
        if len(ro) and len(fit_ro):
            mg = ro[(ro.kind == "margin") & (ro.name == margin_name)].set_index("waveform_name").margins.map(np.mean).reindex(y.index)
            fm = fit_ro[(fit_ro.kind == "margin") & (fit_ro.name == margin_name)].set_index("waveform_name").margins.map(np.mean)
            fy = fit_lab[name].reindex(fm.index)
            keep = fy.notna() & fm.notna()
            if mg.notna().all() and keep.sum() >= 50 and fy[keep].nunique() == 2:
                pa, pb, thr = platt_youden(fm[keep].values, fy[keep].values)
                prob = 1 / (1 + np.exp(-(pa * mg.values + pb)))
                rows["A4 margin"] = ((prob >= thr).astype(float), prob)
                res.setdefault("platt", {})[name] = {"a": pa, "b": pb, "threshold": thr, "n_fit": int(keep.sum()), "fit_positives": int(fy[keep].sum())}
        groups = ecg.patient_group.reindex(y.index).values
        base_pred = rows.get("A0 text", (None, None))[0]
        for label_, (pred, score) in rows.items():
            se, sp, ba = sens_spec(y.values, pred)
            entry = {"n": int(len(y)), "positives": int(y.sum()), "sens": se, "spec": sp, "bal_acc": ba}
            diff = ""
            if base_pred is not None and label_ != "A0 text":
                dd, lo, hi = boot(groups, lambda i: sens_spec(y.values[i], pred[i])[2] - sens_spec(y.values[i], base_pred[i])[2], a.bootstraps)
                entry["bal_acc_diff_vs_A0"] = [float(dd), float(lo), float(hi)]
                diff = fmt(dd, lo, hi)
            au = "" if score is None else f"{auroc(y.values, score):.3f}"
            if score is not None:
                entry["auroc"] = auroc(y.values, score)
            res.setdefault("endpoints", {}).setdefault(name, {})[label_] = entry
            md.append(f"| {name} | {len(y):,} ({int(y.sum())}) | {label_} | {se:.3f} | {sp:.3f} | {ba:.3f} | {diff} | {au} |")
    md.append("")
    with open(os.path.join(a.out, "e1_results.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.out, "e1_results.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
