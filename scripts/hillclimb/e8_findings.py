"""Small CPU-only finding heads. Save aggregate metrics only."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from deepecg_bench.tasks import load_tasks
from sklearn.preprocessing import StandardScaler
from torch import nn

from scripts.hillclimb import e1_score as score
from scripts.hillclimb.e6 import CONTROL, CONTROL_SHA, digest
from scripts.probe_bridge import load_tokenizer
from scripts.probe_tokenizer import BASELINE, pool
from utils.ecg_waveform import load_ecg_waveform

ROOT = Path(score.DATA)
RUN = ROOT / "runs/E8_findings"
SHA = "d1eab01e4891950b34fce526e800c73aa0bce5d9df015d6ecf02d08c2f33d1d4"
CAT = "json_interpretation"


@torch.inference_mode()
def features(paths):
    with open(BASELINE, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != SHA:
            raise ValueError("Wrong tokenizer")
    enc, q = load_tokenizer("cpu", BASELINE)
    out = []
    with ThreadPoolExecutor(4) as reader:
        for i in range(0, len(paths), 32):
            try:
                x = np.stack(list(reader.map(load_ecg_waveform, paths[i : i + 32])))
            except (RuntimeError, ValueError, OSError):
                raise ValueError("ECG input failed") from None
            z, _, _ = q(enc(torch.from_numpy(x)))
            out.append(pool(z, "concat").numpy())
            if i % 512 == 0:
                print(f"Encoded {i + len(x)}/{len(paths)}", flush=True)
    feat = np.concatenate(out)
    if feat.shape != (len(paths), 292) or not np.isfinite(feat).all():
        raise ValueError("Invalid representation")
    return feat


def fit(x, y, nonlinear, epochs):
    torch.manual_seed(42)
    rng = torch.Generator().manual_seed(42)
    inputs, targets = torch.from_numpy(x), torch.from_numpy(y)
    width, count = x.shape[1], y.shape[1]
    model = (
        nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, count))
        if nonlinear
        else nn.Linear(width, count)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for epoch in range(epochs):
        for idx in torch.randperm(len(y), generator=rng).split(128):
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(inputs[idx]), targets[idx]
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Invalid loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
        if (epoch + 1) % 5 == 0:
            print(
                f"nonlinear={nonlinear} epoch={epoch + 1} last batch loss={loss.item():.4f}",
                flush=True,
            )
    return model.eval()


def counts(truth, pred, labels):
    # Exact key-label matches for TP/FP/FN. Aggregate by label only after matching, as in E1.
    out = np.zeros((len(truth), len(labels), 3), dtype=np.int32)
    for i, (a, b) in enumerate(zip(truth, pred, strict=True)):
        for item in a | b:
            out[i, labels[item[1]], 0 if item in a & b else 1 if item in b else 2] += 1
    return out


def evaluate(reference, arms):
    labels = {
        name: i
        for i, name in enumerate(
            sorted(
                {
                    s
                    for rows in [reference, *arms.values()]
                    for row in rows
                    for _, s in row
                }
            )
        )
    }
    tables = {k: counts(reference, v, labels) for k, v in arms.items()}
    eligible = tables["cycle3"][:, :, [0, 2]].sum(axis=(0, 2)) >= 20

    def metrics(t):
        return np.array(
            [float(score.f1(*t.sum(0))), float(np.nanmean(score.f1(*t[eligible].T)))]
        )

    result = {
        "n": len(reference),
        "macro_labels": int(eligible.sum()),
        "arms": {},
        "tokenizer_sha256": SHA,
    }
    for name, table in tables.items():
        micro, macro = metrics(table.sum(0))
        extra = [p - b for p, b in zip(arms[name], arms["cycle3"], strict=True)]
        total = sum(map(len, extra))
        correct = sum(len(e & t) for e, t in zip(extra, reference, strict=True))
        result["arms"][name] = {
            "micro": micro,
            "macro": macro,
            "extra": total,
            "correct_extra": correct,
            "extra_precision": correct / total if total else None,
        }
    for name, expected in (("published", [0.676, 0.291]), ("cycle3", [0.786, 0.467])):
        if not np.allclose(metrics(tables[name].sum(0)), expected, atol=0.001, rtol=0):
            raise ValueError("Baseline reproduction failed")
    # Resample patients using multiplicities, with the same draw for each arm.
    rng = np.random.default_rng(0)
    n = len(reference)
    draws = np.stack(
        [np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(1000)]
    ).astype(np.float32)

    def bootstrap(t):
        sums = (draws @ t.reshape(n, -1).astype(np.float32)).reshape(len(draws), -1, 3)
        return np.array([metrics(d) for d in sums])

    base = bootstrap(tables["cycle3"])
    for name in ("linear", "nonlinear"):
        diff = metrics(tables[name].sum(0)) - metrics(tables["cycle3"].sum(0))
        ci = np.percentile(bootstrap(tables[name]) - base, [2.5, 97.5], axis=0)
        result["arms"][name]["delta_vs_cycle3_micro_macro"] = np.vstack(
            [diff, ci]
        ).T.tolist()
    (micro, _, _), (macro, lo, _) = result["arms"]["nonlinear"][
        "delta_vs_cycle3_micro_macro"
    ]
    result["decision"] = (
        "stop"
        if macro <= 0 or micro < -0.010
        else "go"
        if macro >= 0.010 and lo > 0
        else "same"
    )
    return result


def main(smoke):
    os.umask(0o077)
    if digest(CONTROL) != CONTROL_SHA:
        raise ValueError("Control hash mismatch")
    key = "waveform_path_psa"
    cols = [key, "generated_answer"]
    train = (
        pd.read_parquet(
            CONTROL,
            columns=cols,
            filters=[("prompt_category", "==", CAT), ("dataset", "==", "mhi")],
        )
        .drop_duplicates(key)
        .head(8192)
    )
    val = pd.read_parquet(
        ROOT / "mhi_val_eval_benchfmt_qa_v1.parquet",
        columns=[*cols, "waveform_name"],
        filters=[("prompt_category", "==", CAT)],
    )
    if (
        len(train) != 8192
        or len(val) != 4351
        or not val[key].is_unique
        or set(train[key]) & set(val[key])
    ):
        raise ValueError("Unexpected cohort")
    if smoke:
        x = features(train[key].iloc[:8].tolist())
        for arm in (False, True):
            fit(
                x,
                np.random.default_rng(0).integers(2, size=(8, 3)).astype(np.float32),
                arm,
                1,
            )
        print("E8_SMOKE_DONE")
        return
    keys = load_tasks()["json"]["label_keys"]

    def pairs(texts):
        return [score._json_pairs(score.P.parse_json(t) or {}, keys) for t in texts]

    targets = pairs(train.generated_answer)
    vocab = sorted(set.union(*targets))
    y = np.array([[v in row for v in vocab] for row in targets], np.float32)
    raw = features(train[key].tolist() + val[key].tolist())
    x = StandardScaler().fit(raw[: len(train)]).transform(raw)
    arms = {}
    for name, sub in (("published", "E1_e4dw86nh/eval"), ("cycle3", "E4_chain/cycle3")):
        frame = score.read_jsonl(ROOT / "runs" / sub / "gen_A1.jsonl")
        texts = (
            frame[frame.prompt_category == CAT]
            .set_index("waveform_name")
            .text.loc[val.waveform_name]
        )
        arms[name] = pairs(texts)
    for name in ("linear", "nonlinear"):
        model = fit(x[: len(train)], y, name == "nonlinear", 20)
        with torch.no_grad():
            pred = model(torch.from_numpy(x[len(train) :])).numpy() >= 0
        arms[name] = [{vocab[i] for i in np.flatnonzero(row)} for row in pred]
    result = evaluate(pairs(val.generated_answer), arms)
    result.update(n_train=len(train), training_pairs=len(vocab))
    with (RUN / "results.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result))
    print("E8_DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    main(parser.parse_args().smoke)
