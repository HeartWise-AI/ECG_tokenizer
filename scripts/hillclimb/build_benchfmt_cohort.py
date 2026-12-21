"""Build an ECG table (one row per ECG) from the MHI label and metadata files, in the column layout the
DeepECG-Bench question-answer generator expects, then write the question-answer pairs.

Why: DeepECG-Bench scores answers written by `deepecg_bench.qagen.build_full_test_qa` (seed 20261103). The
training question-answer file of the published model uses older answer formats (JSON identical in 1.9% of sampled
ECGs, structural heart disease in 0%; see experiments/literature/2026-12-21/00_diagnosis.md section 8). This
script makes validation, threshold-fitting and training sets in the benchmark's format from splits that are not
the benchmark's test split.

Sources (read only):
  labels    /media/data1/muse_ge/ECG_ad20241231_gt_labels_v1.6.parquet   (GT_<class>, outcome labels, Split)
  metadata  /media/data1/muse_ge/ECG_ad20241231_metadata.v1.6._with_translation_ROXs42Bb.cleaned.parquet

Column rules (checked against the existing training rows with --check, see the handoff):
  77 classes            GT_<class> as integer
  report                metadata `translated_diagnosis` (also `original_report`)
  outcome labels        labels file, unchanged (echonext_shd, deepecho_Visually_Estimated_EF, acs_*, afib_label_*)
  intervals             metadata RestingECG_OriginalRestingECGMeasurements_*, numeric
  rr_interval           metadata RestingECG_QRSTimesTypes_GlobalRR, numeric
  ecg_type              pathological / borderline / normal from the label lists in
                        deepecg_bench.qagen.constants.DEEPECG_PATHOLOGICAL_LIMIT (rule of the training-set builder)
  patient_group         anonymous integer per patient (factorised metadata PatientID, shuffled); the identifier
                        itself is never written

Usage (needs the DeepECG-Bench package: /volume/DeepECG-Bench/.venv):
  python scripts/hillclimb/build_benchfmt_cohort.py --check
  python scripts/hillclimb/build_benchfmt_cohort.py --split val --fold 0 --n-random 3500 --n-acs 1500 \
      --seed 20261221 --output OUT_qa.parquet
  python scripts/hillclimb/build_benchfmt_cohort.py --from-train-qa --output TRAIN_benchfmt_qa.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

LABELS = "/media/data1/muse_ge/ECG_ad20241231_gt_labels_v1.6.parquet"
META = "/media/data1/muse_ge/ECG_ad20241231_metadata.v1.6._with_translation_ROXs42Bb.cleaned.parquet"
TRAIN_QA = "/media/data1/datasets/ECG_Tokenizer/combined_train_qa_m5000k_h5000k_weighted.parquet"
OUTCOMES = [
    "echonext_shd",
    "deepecho_Visually_Estimated_EF",
    "acs_condition_severity",
    "acs_pci_regions",
    "afib_label_2y",
    "afib_label_5y",
    "GT_Afib",
    "BERT_Afib",
]
INTERVALS = [
    "RestingECG_OriginalRestingECGMeasurements_" + s
    for s in ("VentricularRate", "PRInterval", "QRSDuration", "QTInterval", "QTCorrected", "QTcFrederica")
]
RR = "RestingECG_QRSTimesTypes_GlobalRR"
META_COLS = ["npy_path", "PatientID", "translated_diagnosis", "diagnosis", "RestingECG_PatientDemographics_Gender", RR, *INTERVALS]
QA_COLS = ["prompt", "prompt_category", "generated_answer"]


def key(series: pd.Series) -> pd.Series:
    return series.astype(str).map(os.path.basename).str.replace(r"\.(npy|xml|h5)$", "", regex=True)


def classes() -> list[str]:
    from deepecg_bench.qagen.constants import ECG_PATTERNS

    return list(ECG_PATTERNS)


def load_sources(split: str | None = None, keys: set[str] | None = None) -> pd.DataFrame:
    """Labels joined to metadata, one row per ECG, restricted to a split or to a set of ECG keys."""
    # One label column is spelled with a non-breaking space in the labels file ("GT_RV1 + SV6\xa0> 11 mm").
    names = {n.replace("\xa0", " "): n for n in pq.ParquetFile(LABELS).schema_arrow.names}
    lab_cols = ["npy_path", "waveform_path_psa", "Split", *OUTCOMES, *("GT_" + c for c in classes())]
    lab = pq.read_table(LABELS, columns=[names[c] for c in dict.fromkeys(lab_cols)]).to_pandas()
    lab.columns = [c.replace("\xa0", " ") for c in lab.columns]
    lab["k"] = key(lab.npy_path)
    lab = lab[lab.Split == split] if split else lab[lab.k.isin(keys)]
    meta = pq.read_table(META, columns=META_COLS).to_pandas()
    meta["k"] = key(meta.npy_path)
    df = lab.merge(meta.drop(columns=["npy_path"]), on="k", validate="one_to_one")
    return df


def to_table(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["waveform_path_psa"] = df.waveform_path_psa.astype(str)
    out["waveform_name"] = out.waveform_path_psa.map(os.path.basename)
    out["dataset"] = "mhi"
    out["split"] = df.Split
    out["report"] = df.translated_diagnosis
    out["original_report"] = df.translated_diagnosis
    out["translated_diagnosis"] = df.translated_diagnosis
    out["diagnosis"] = df.diagnosis
    out["gender"] = df.RestingECG_PatientDemographics_Gender
    for c in INTERVALS:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    for c in OUTCOMES:
        out[c] = df[c]
    cls = {c: pd.to_numeric(df["GT_" + c], errors="coerce").fillna(0).astype("int64") for c in classes()}
    out = pd.concat([out, pd.DataFrame(cls, index=df.index)], axis=1)
    out["rr_interval"] = pd.to_numeric(df[RR], errors="coerce")
    # ECG type as in the builder of the training set (generate_train_test_datasets.py): pathological if any
    # label of the pathological list is present, else borderline if any label of the limit list is, else normal.
    from deepecg_bench.qagen.constants import DEEPECG_PATHOLOGICAL_LIMIT

    rule = DEEPECG_PATHOLOGICAL_LIMIT["deepecg"]
    patho = out[[c for c in rule["pathological"] if c in out.columns]].ge(1).any(axis=1)
    limit = out[[c for c in rule["limit"] if c in out.columns]].ge(1).any(axis=1)
    out["ecg_type"] = np.where(patho, "pathological", np.where(limit, "borderline", "normal"))
    codes, _ = pd.factorize(df.PatientID.astype(str))
    perm = np.random.default_rng(seed).permutation(codes.max() + 1)
    out["patient_group"] = perm[codes]
    return out.reset_index(drop=True)


def fold_of(patient_ids: pd.Series, seed: int, folds: int) -> pd.Series:
    """Fold of each patient from a hash of (seed, patient), so the folds are patient-disjoint and reproducible."""
    return patient_ids.astype(str).map(lambda p: int(hashlib.sha256(f"{seed}|{p}".encode()).hexdigest()[:8], 16) % folds)


def sample(df: pd.DataFrame, n_random: int, n_acs: int, seed: int) -> pd.DataFrame:
    """One ECG per patient: up to n_acs patients with a coronary angiography label (their labelled ECG), then up
    to n_random other patients (a random ECG each). The bootstrap unit stays the patient."""
    rng = np.random.default_rng(seed)
    df = df[df.waveform_path_psa.notna() & df.translated_diagnosis.notna()]
    df = df.iloc[rng.permutation(len(df))]
    acs = df[df.acs_condition_severity.notna()].drop_duplicates("PatientID").head(n_acs)
    rest = df[~df.PatientID.isin(set(acs.PatientID))].drop_duplicates("PatientID").head(n_random)
    return pd.concat([acs, rest])


def build_qa(table: pd.DataFrame, output: str, workers: int) -> int:
    from deepecg_bench.qagen import build_full_test_qa as B

    with tempfile.TemporaryDirectory() as tmp:
        inp = os.path.join(tmp, "ecgs.parquet")
        table.to_parquet(inp, index=False)
        tmp_out = output + ".tmp"
        err = B.build(inp, tmp_out, workers=workers)
    os.replace(tmp_out, output)
    return err


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(n: int, workers: int) -> int:
    """Reproduction check: for n MHI training ECGs, the pairs built from this script's table must equal the pairs
    the generator builds from the existing training rows (same ECG, same question type)."""
    from deepecg_bench.qagen import build_full_test_qa as B

    pf = pq.ParquetFile(TRAIN_QA)
    t = pf.read_row_group(pf.metadata.num_row_groups - 1).to_pandas()
    t = t[t.dataset == "mhi"].drop_duplicates("waveform_name")
    t = t.sample(n, random_state=1)
    drop = [c for c in [*QA_COLS, "prompt_weight", "sample_weight", "has_special_question", "special_question_category"] if c in t.columns]
    ref = t.drop(columns=drop)
    mine = to_table(load_sources(keys=set(key(ref.waveform_name))), seed=0)
    assert len(mine) == len(ref), (len(mine), len(ref))
    with tempfile.TemporaryDirectory() as tmp:
        ref.to_parquet(f"{tmp}/ref.parquet", index=False)
        mine.to_parquet(f"{tmp}/mine.parquet", index=False)
        B.build(f"{tmp}/ref.parquet", f"{tmp}/ref_qa.parquet", workers=workers)
        B.build(f"{tmp}/mine.parquet", f"{tmp}/mine_qa.parquet", workers=workers)
        cols = ["waveform_name", *QA_COLS]
        a = pd.read_parquet(f"{tmp}/ref_qa.parquet", columns=cols)
        b = pd.read_parquet(f"{tmp}/mine_qa.parquet", columns=cols)
    m = a.merge(b, on=["waveform_name", "prompt_category"], how="outer", suffixes=("_ref", "_mine"), indicator=True)
    m["same_prompt"] = m.prompt_ref == m.prompt_mine
    m["same_answer"] = m.generated_answer_ref == m.generated_answer_mine
    print(f"pairs: reference {len(a):,}, this script {len(b):,}, in both {(m._merge == 'both').sum():,}")
    print(m.groupby("prompt_category").agg(n=("same_answer", "size"), in_both=("_merge", lambda s: (s == "both").mean()), same_prompt=("same_prompt", "mean"), same_answer=("same_answer", "mean")).round(4).to_string())
    ok = bool((m._merge == "both").all() and m.same_prompt.all() and m.same_answer.all())
    print("REPRODUCTION", "OK" if ok else "FAILED")
    return 0 if ok else 1


def from_train_qa(output: str, workers: int, max_ecgs: int | None, seed: int) -> int:
    """Training set in the benchmark's answer format: the ECG rows of the current training question-answer file
    (MHI and MIMIC, same ECGs as the published model was trained on) go through the benchmark generator. The
    per-ECG sampling weight of the current file is kept (`sample_weight`, the largest weight of the ECG's rows)."""
    from deepecg_bench.qagen import build_full_test_qa as B

    drop = [*QA_COLS, "prompt_weight", "has_special_question", "special_question_category"]
    pf = pq.ParquetFile(TRAIN_QA)
    parts = []
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g).to_pandas()
        t = t.drop(columns=[c for c in drop if c in t.columns])
        t["sample_weight"] = t.groupby("waveform_name").sample_weight.transform("max")
        parts.append(t.drop_duplicates("waveform_name"))
        print(f"row group {g + 1}/{pf.metadata.num_row_groups}: {sum(len(p) for p in parts):,} ECG rows so far", flush=True)
    ecg = pd.concat(parts, ignore_index=True)
    ecg["sample_weight"] = ecg.groupby("waveform_name").sample_weight.transform("max")
    ecg = ecg.drop_duplicates("waveform_name").reset_index(drop=True)
    if max_ecgs and len(ecg) > max_ecgs:
        ecg = ecg.sample(max_ecgs, random_state=seed).reset_index(drop=True)
    print(f"ECGs {len(ecg):,} by dataset {ecg.dataset.value_counts().to_dict()}", flush=True)
    with tempfile.TemporaryDirectory(dir=os.path.dirname(output)) as tmp:
        inp = os.path.join(tmp, "ecgs.parquet")
        ecg.to_parquet(inp, index=False)
        del ecg, parts
        tmp_out = output + ".tmp"
        err = B.build(inp, tmp_out, workers=workers)
    os.replace(tmp_out, output)
    qa = pd.read_parquet(output, columns=["waveform_name", "dataset", "prompt_category", "generated_answer"])
    print(f"ECGs {qa.waveform_name.nunique():,}, pairs {len(qa):,}, generator errors {err}")
    print(pd.crosstab(qa.prompt_category, qa.dataset).to_string())
    print("errors by dataset", qa[qa.generated_answer.astype(str).str.startswith("__ERROR__")].dataset.value_counts().to_dict())
    print("sha256", sha256(output))
    return 1 if err else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--check-n", type=int, default=20000)
    ap.add_argument("--split", choices=["train", "val"])
    ap.add_argument("--n-random", type=int, default=3500)
    ap.add_argument("--n-acs", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--fold", type=int, help="keep the patients of this fold only (with --folds)")
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--fold-seed", type=int, default=20261221)
    ap.add_argument("--from-train-qa", action="store_true", help="benchmark-format pairs for the ECGs of the current training file")
    ap.add_argument("--max-ecgs", type=int)
    ap.add_argument("--output")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.check:
        return check(a.check_n, a.workers)
    assert a.output and not os.path.exists(a.output), "need a new --output path"
    if a.from_train_qa:
        return from_train_qa(a.output, a.workers, a.max_ecgs, a.seed)
    assert a.split, "need --split"
    df = load_sources(split=a.split)
    print(f"{a.split}: {len(df):,} ECGs, {df.PatientID.nunique():,} patients")
    if a.fold is not None:
        df = df[fold_of(df.PatientID, a.fold_seed, a.folds) == a.fold]
        print(f"fold {a.fold} of {a.folds}: {len(df):,} ECGs, {df.PatientID.nunique():,} patients")
    table = to_table(sample(df, a.n_random, a.n_acs, a.seed), a.seed)
    err = build_qa(table, a.output, a.workers)
    qa = pd.read_parquet(a.output, columns=["waveform_name", "patient_group", "prompt_category"])
    print(f"ECGs {qa.waveform_name.nunique():,}, patients {qa.patient_group.nunique():,}, pairs {len(qa):,}, generator errors {err}")
    print(qa.prompt_category.value_counts().to_string())
    print("sha256", sha256(a.output))
    return 1 if err else 0


if __name__ == "__main__":
    sys.exit(main())
