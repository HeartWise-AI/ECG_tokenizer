"""Question bank + record builder for the Kev-style ECG decision mode (docs/readout/KEV_DECISION_MODEL_PLAN.md).

A *record* is one ECG plus the typed questions asked about it; a *row* is one (ECG, question) pair, which the decision
model reads in isolation (Kev's row form: ECG state + that question only). Question types follow Kev / Jev:

    noul    options ["No", "Yes"]           label = index of the true option (Yes = 1 in canonical order)
    choice  K unordered options             label = option index
    score   K ordered levels, low -> high   label = level index

A question is only asked when its label exists for that ECG (no loss masking needed downstream).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

from utils.endpoint_labels import encode_binary_labels
from utils.patient_identity import normalize_patient_ids, patient_disjoint_mask, patient_group_split_masks

TRAIN_PARQUET = "/volume/ECG_tokenizer/output/combined_train_qa_m5000k_h5000k_weighted.REGEN.parquet"
TEST_PARQUET = "/volume/ECG_tokenizer/output/combined_test_qa_m25k_h25k.REGEN.parquet"
PATTERN_CONFIG = "/volume/ECG_tokenizer/config/llm_finetuning/medgemma/e4d_x1split_cb8_timeaxis_retrain.yaml"

NOUL = ["No", "Yes"]
PATTERN_TEMPLATES = ["Does this ECG show {x}?", "Is {x} present on this ECG?", "Is there evidence of {x} on this tracing?"]
LVEF_BINS = ["30% or lower", "31-40%", "41-50%", "51-60%", "Above 60%"]
AFIB_HORIZON = ["Not within 5 years", "Within 2 to 5 years", "Within 2 years"]
ACS_SEVERITY = ["No Coronary Disease", "Non-Obstructive Coronary Disease", "Obstructive Coronary Disease",
                "Obstructive Coronary Disease - PCI Performed", "Chronic Total Coronary Occlusion",
                "Acute Incomplete Coronary Occlusion", "Acute Complete Coronary Occlusion"]

# qid -> (type, [instruction paraphrases; index 0 is the fixed evaluation wording], options)
ENDPOINT_QUESTIONS = {
    "lvef_le40": ("noul", ["Is the left ventricular ejection fraction 40% or lower?",
                           "Does this patient have a reduced ejection fraction of 40% or less?"], NOUL),
    "lvef_lt50": ("noul", ["Is the left ventricular ejection fraction below 50%?",
                           "Is the ejection fraction under 50% for this patient?"], NOUL),
    "lvef_bins": ("score", ["What is the left ventricular ejection fraction?",
                            "Estimate the ejection fraction range for this patient."], LVEF_BINS),
    "shd": ("noul", ["Does this patient have significant structural heart disease on echocardiography?",
                     "Would an echocardiogram show structural heart disease in this patient?"], NOUL),
    "afib_5y": ("noul", ["Will this patient develop atrial fibrillation within the next 5 years?",
                         "Is this patient at risk of incident atrial fibrillation within 5 years?"], NOUL),
    "afib_horizon": ("score", ["When is this patient likely to develop atrial fibrillation?",
                               "How soon is incident atrial fibrillation expected for this patient?"], AFIB_HORIZON),
    "acs_acute": ("noul", ["Does this ECG show an acute coronary occlusion?",
                           "Is there an acute occlusion of a coronary artery?"], NOUL),
    "acs_severity": ("choice", ["What is the coronary disease status on angiography?",
                                "Which coronary angiography finding best matches this ECG?"], ACS_SEVERITY),
}
LABEL_COLUMNS = ["deepecho_Visually_Estimated_EF", "echonext_shd_binary", "afib_label_5y", "afib_label_2y",
                 "acs_condition_is_acute", "acs_condition_severity"]


def pattern_labels() -> list[str]:
    return list(yaml.safe_load(open(PATTERN_CONFIG))["pattern_label_columns"])


@dataclass
class Question:
    qid: str            # "pat:<label>" or an ENDPOINT_QUESTIONS key
    qtype: str
    instr: str
    options: list[str]
    label: int          # index into options (after any permutation)
    perm: list[int] = field(default_factory=list)   # perm[i] = canonical index of displayed option i


def _lvef_bin(ef: float) -> int:
    return int(np.searchsorted([30, 40, 50, 60], ef, side="left"))   # <=30 ->0, <=40 ->1, <=50 ->2, <=60 ->3, >60 ->4


def endpoint_targets(row: pd.Series) -> dict[str, int]:
    """Canonical label index per endpoint question for one ECG; absent labels are omitted."""
    out = {}
    ef = row.get("deepecho_Visually_Estimated_EF")
    if pd.notna(ef):
        out["lvef_le40"], out["lvef_lt50"], out["lvef_bins"] = int(ef <= 40), int(ef < 50), _lvef_bin(float(ef))
    if pd.notna(row.get("echonext_shd_binary")):
        out["shd"] = int(row["echonext_shd_binary"])
    a5, a2 = row.get("afib_label_5y"), row.get("afib_label_2y")
    if a5 is not None and pd.notna(a5):
        out["afib_5y"] = int(bool(a5))
        if a2 is not None and pd.notna(a2):
            out["afib_horizon"] = 2 if bool(a2) else (1 if bool(a5) else 0)
    if pd.notna(row.get("acs_condition_is_acute")):
        out["acs_acute"] = int(row["acs_condition_is_acute"])
    sev = row.get("acs_condition_severity")
    if sev is not None and pd.notna(sev) and sev in ACS_SEVERITY:
        out["acs_severity"] = ACS_SEVERITY.index(sev)
    return out


def make_question(qid: str, canonical_label: int, rng: np.random.Generator | None, patterns: list[str] | None = None) -> Question:
    """rng=None -> fixed evaluation wording and canonical option order; otherwise paraphrase + shuffled options
    (Score levels keep their order: they are ordinal)."""
    if qid.startswith("pat:"):
        name = qid[4:]
        tmpl = PATTERN_TEMPLATES[0 if rng is None else int(rng.integers(len(PATTERN_TEMPLATES)))]
        qtype, instr, options = "noul", tmpl.format(x=name), NOUL
    else:
        qtype, instrs, options = ENDPOINT_QUESTIONS[qid]
        instr = instrs[0 if rng is None else int(rng.integers(len(instrs)))]
    perm = list(range(len(options)))
    if rng is not None and qtype != "score":
        perm = [int(i) for i in rng.permutation(len(options))]
    shown = [options[i] for i in perm]
    return Question(qid, qtype, instr, shown, perm.index(canonical_label), perm)


def load_ecg_table(path: str, patterns: list[str]) -> pd.DataFrame:
    import pyarrow.parquet as pq
    cols = ["waveform_path_psa", "new_PatientID"] + LABEL_COLUMNS + patterns
    names = set(pq.read_schema(path).names)
    missing = [c for c in cols if c not in names]
    if missing:
        raise KeyError(f"{path} lacks columns: {missing[:5]}")
    df = pq.read_table(path, columns=cols).to_pandas().drop_duplicates("waveform_path_psa").reset_index(drop=True)
    for c in ["echonext_shd_binary", "acs_condition_is_acute"]:
        encode_binary_labels(df[c], label_name=c)   # fail closed on anything but 0/1/NaN
    return df


def records_for(df: pd.DataFrame, patterns: list[str], *, n_pattern_q: int, max_pos: int, rng: np.random.Generator | None,
                all_patterns: bool = False, endpoints: bool = True) -> list[dict]:
    """One record per ECG: {path, pid, questions: [Question]}.
    Training (rng given): all available endpoint questions + `n_pattern_q` pattern questions, of which up to `max_pos`
    are positives when the ECG has any (the rest drawn uniformly). Evaluation (all_patterns=True): all 77 patterns."""
    P = df[patterns].to_numpy(dtype=np.float32)
    recs = []
    for i, row in df.iterrows():
        qs = []
        if endpoints:
            for qid, lab in endpoint_targets(row).items():
                qs.append(make_question(qid, lab, rng))
        if all_patterns:
            idx = list(range(len(patterns)))
        elif n_pattern_q:
            pos = np.flatnonzero(P[i] > 0)
            take_pos = list(rng.choice(pos, size=min(max_pos, len(pos)), replace=False)) if len(pos) else []
            rest = [j for j in rng.permutation(len(patterns)) if j not in take_pos][: n_pattern_q - len(take_pos)]
            idx = take_pos + rest
        else:
            idx = []
        for j in idx:
            qs.append(make_question("pat:" + patterns[j], int(P[i, j] > 0), rng))
        if qs:
            recs.append({"path": row["waveform_path_psa"], "pid": row["new_PatientID"], "questions": qs})
    return recs


def build_p0_splits(seed: int = 0, n_random: int = 12000, n_per_endpoint: int = 8000, calib_fraction: float = 0.1,
                    n_test_patterns: int = 2000) -> dict[str, list[dict]]:
    """P0 cohorts. train/calib: patient-disjoint from each other AND from every test patient; the sample over-represents
    endpoint-labelled ECGs (all acute-ACS ECGs kept). test: every endpoint-labelled test ECG (fixed wording, canonical
    order) + all 77 patterns on `n_test_patterns` random test ECGs."""
    rng = np.random.default_rng(seed)
    patterns = pattern_labels()
    tr, te = load_ecg_table(TRAIN_PARQUET, patterns), load_ecg_table(TEST_PARQUET, patterns)
    no_pid = tr["new_PatientID"].isna()
    print(f"[decision-data] dropping {int(no_pid.sum())} train ECGs without a patient id (disjointness unverifiable)")
    tr = tr[~no_pid].reset_index(drop=True)
    tr = tr[patient_disjoint_mask(tr["new_PatientID"], te["new_PatientID"]).to_numpy()].reset_index(drop=True)
    assert not set(tr.waveform_path_psa) & set(te.waveform_path_psa), "test ECG present in train (hazard R12)"
    pick = set(rng.choice(len(tr), n_random, replace=False).tolist())
    for col in ["deepecho_Visually_Estimated_EF", "echonext_shd_binary", "afib_label_5y", "acs_condition_is_acute"]:
        has = np.flatnonzero(tr[col].notna().to_numpy())
        pick |= set(rng.choice(has, min(n_per_endpoint, len(has)), replace=False).tolist())
    pick |= set(np.flatnonzero((tr["acs_condition_is_acute"] == 1).to_numpy()).tolist())
    sub = tr.iloc[sorted(pick)].reset_index(drop=True)
    calib_mask, train_mask = patient_group_split_masks(sub["new_PatientID"], first_fraction=calib_fraction, seed=seed,
                                                       source="kev p0 train sample")
    kw = dict(n_pattern_q=6, max_pos=2)
    out = {"train": records_for(sub[train_mask].reset_index(drop=True), patterns, rng=rng, **kw),
           "calib": records_for(sub[calib_mask].reset_index(drop=True), patterns, rng=rng, **kw)}
    ep = te[te[["deepecho_Visually_Estimated_EF", "echonext_shd_binary", "afib_label_5y", "acs_condition_is_acute"]].notna().any(axis=1)]
    out["test_endpoints"] = records_for(ep.reset_index(drop=True), patterns, n_pattern_q=0, max_pos=0, rng=None)
    tp = te.iloc[np.sort(np.random.default_rng(seed + 1).choice(len(te), n_test_patterns, replace=False))].reset_index(drop=True)
    out["test_patterns"] = records_for(tp, patterns, n_pattern_q=0, max_pos=0, rng=None, all_patterns=True, endpoints=False)
    return out


def question_variant(qid: str, canonical_label: int, wording: int, reverse: bool) -> Question:
    """Fixed paraphrase index + optional reversed option order (robustness evaluation; Score levels also reverse, which
    tests order sensitivity of the ordinal readout too)."""
    if qid.startswith("pat:"):
        qtype, instr, options = "noul", PATTERN_TEMPLATES[wording % len(PATTERN_TEMPLATES)].format(x=qid[4:]), NOUL
    else:
        qtype, instrs, options = ENDPOINT_QUESTIONS[qid]; instr = instrs[wording % len(instrs)]
    perm = list(range(len(options)))[::-1] if reverse else list(range(len(options)))
    return Question(qid, qtype, instr, [options[i] for i in perm], perm.index(canonical_label), perm)


def build_robust_split(calib_recs: list[dict]) -> list[dict]:
    """dev_robust: the dev (calib) endpoint questions under 3 extra views -- (wording 1, canonical order),
    (wording 0, reversed), (wording 1, reversed). The original view is the dev split itself."""
    out = []
    for r in calib_recs:
        qs = [q for q in r["questions"] if not q.qid.startswith("pat:")]
        if not qs: continue
        vq = [question_variant(q.qid, q.perm[q.label], w, rev) for q in qs for (w, rev) in [(1, False), (0, True), (1, True)]]
        out.append({"path": r["path"], "pid": r["pid"], "questions": vq})
    return out


def build_full_splits(exclude_pids: set, seed: int = 1, n_pattern_ecgs: int = 10000, n_pat_q_endpoint: int = 2) -> dict[str, list[dict]]:
    """Day-2 data: EVERY endpoint-labelled train-pool ECG (all its endpoint questions + a few pattern questions), and all
    77 patterns on `n_pattern_ecgs` random train-pool ECGs. Patients in `exclude_pids` (dev/calib) and every test
    patient are removed. Training wording/order randomised."""
    rng = np.random.default_rng(seed)
    patterns = pattern_labels()
    tr, te = load_ecg_table(TRAIN_PARQUET, patterns), load_ecg_table(TEST_PARQUET, patterns)
    tr = tr[tr["new_PatientID"].notna()].reset_index(drop=True)
    tr = tr[patient_disjoint_mask(tr["new_PatientID"], te["new_PatientID"]).to_numpy()].reset_index(drop=True)
    pid = normalize_patient_ids(tr["new_PatientID"], source="train pool")
    ex = {int(float(p)) for p in exclude_pids}
    tr = tr[~pid.isin(ex).to_numpy()].reset_index(drop=True)
    ep = tr[tr[["deepecho_Visually_Estimated_EF", "echonext_shd_binary", "afib_label_5y", "acs_condition_is_acute"]].notna().any(axis=1)].reset_index(drop=True)
    out = {"full_endpoints": records_for(ep, patterns, n_pattern_q=n_pat_q_endpoint, max_pos=1, rng=rng)}
    pp = tr.iloc[np.sort(rng.choice(len(tr), n_pattern_ecgs, replace=False))].reset_index(drop=True)
    recs = records_for(pp, patterns, n_pattern_q=0, max_pos=0, rng=None, all_patterns=True, endpoints=False)
    for r in recs:   # randomise wording/order for training
        r["questions"] = [make_question(q.qid, q.perm[q.label], rng) for q in r["questions"]]
    out["full_patterns"] = recs
    return out
