"""Prepare the E6 training file once, or apply the preregistered decision to E2 scorer output.

Run as a module with /volume/DeepECG-Bench/.venv/bin/python. Only aggregate counts leave the NAS.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from deepecg_bench.parsers import afib_risk_level

from scripts.hillclimb.locked_e4 import WEIGHTS

ROOT = Path("/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt")
CONTROL = ROOT / "screens/E4/e4_chain_cycle4_n512000_v3.parquet"
CONTROL_SHA = "95e624d0dd6a930c7a1c04cc1296db1880b970d6b385a52ffa1248251713eaa3"
TRAIN = ROOT / "screens/E6/e6_outcomes_n512000_v1.parquet"
RUN = ROOT / "runs/E6_outcomes"
TARGETS = {"afib_risk": 0.5, "acs_severity": 0.25}
MEAN = "mean of shd, aco, afib_5y"


def outcome(answer):
    if answer.startswith("Yes"):
        return 1
    if answer.startswith("No"):
        return 0
    return None


def resample(frame):
    """Replace negative slots with whole rows of the same type, cycling through positives."""
    rng = np.random.default_rng(20261231)
    indices = np.arange(len(frame))
    for cat, rate in TARGETS.items():
        slots = np.flatnonzero(frame.prompt_category == cat)
        answers = frame.generated_answer.iloc[slots]
        levels = answers.map(afib_risk_level if cat == "afib_risk" else outcome)
        positive = slots[levels.isin([1, 2])]
        negative = slots[levels == 0]
        extra = int(np.ceil(len(slots) * rate)) - len(positive)
        if not len(positive) or not 0 <= extra <= len(negative):
            raise ValueError(f"Cannot reach target for {cat}")
        dest = rng.choice(negative, extra, replace=False)
        for start in range(0, extra, len(positive)):
            block = dest[start : start + len(positive)]
            indices[block] = rng.permutation(positive)[: len(block)]
        print(
            f"{cat}: {len(positive)} -> {len(positive) + extra} positives of {len(slots)}"
        )
    return indices


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare():
    if TRAIN.exists() or digest(CONTROL) != CONTROL_SHA:
        raise ValueError("Output already exists or control fingerprint changed")
    cfg = yaml.safe_load((ROOT / "runs/E4_chain/cycle4/train_config.yaml").read_text())
    if cfg["resume_checkpoint_path"] != WEIGHTS or cfg["train_dataset_path"] != str(
        CONTROL
    ):
        raise ValueError("Unexpected control recipe")
    cfg["train_dataset_path"] = str(TRAIN)
    table = pq.read_table(CONTROL)
    cols = ["prompt_category", "generated_answer", "waveform_path_psa", "dataset"]
    frame = table.select(cols).to_pandas()
    idx = resample(frame)
    result = table.take(idx)
    if len(result) != 512000 or not table["prompt_category"].equals(
        result["prompt_category"]
    ):
        raise ValueError("Question mix changed")
    if not table["dataset"].equals(result["dataset"]):
        raise ValueError("Source mix changed")
    TRAIN.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    RUN.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=TRAIN.parent) as temp:
        path = Path(temp) / TRAIN.name
        pq.write_table(result, path, compression="zstd")
        path.chmod(0o600)
        if not pq.read_table(path, columns=cols).equals(result.select(cols)):
            raise ValueError("Training file failed readback")
        os.link(path, TRAIN)  # atomically publish without replacing an existing version
    with (RUN / "train_config.yaml").open("x") as out:
        yaml.safe_dump(cfg, out, sort_keys=False)
    print(
        "Rows",
        len(idx),
        "distinct rows",
        len(np.unique(idx)),
        "ECGs",
        frame.waveform_path_psa.iloc[idx].nunique(),
        "sources",
        frame.dataset.value_counts().to_dict(),
    )
    print(digest(TRAIN), TRAIN)


def decision(candidate, control, counts):
    gains = [pair["bal_acc"][MEAN] for pair in (candidate, control)]
    if any(d <= 0 for d, _, _ in gains) or candidate["macro_item"][0] < -0.010:
        return "stop"
    if any(
        candidate["bal_acc"][ep][0] < -0.020
        for ep in ("shd", "aco", "afib_5y", "lvef_le40")
    ):
        return "stop"
    if any(
        candidate["item_score"][cat][0] < -0.020
        for cat, n in counts.items()
        if n >= 30 and cat not in TARGETS
    ):
        return "stop"
    return "go" if all(d >= 0.010 and lo > 0 for d, lo, _ in gains) else "same"


def assess():
    results = json.loads((RUN / "results/e2_results.json").read_text())
    if (results["n_ecgs"], results["n_questions"], results["bootstraps"]) != (
        4351,
        22558,
        1000,
    ):
        raise ValueError("Incomplete validation evidence")
    qa = pd.read_parquet(
        ROOT / "mhi_val_eval_benchfmt_qa_v1.parquet", columns=["prompt_category"]
    )
    pairs = results["pairs"]
    verdict = decision(
        pairs["e6-cycle3"], pairs["e6-cycle4"], qa.prompt_category.value_counts()
    )
    print("E6_DECISION", verdict)
    (RUN / "results/decision.txt").write_text(verdict + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "assess"])
    args = parser.parse_args()
    os.umask(0o077)
    if args.action == "prepare":
        prepare()
    else:
        assess()
