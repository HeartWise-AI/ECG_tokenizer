"""E3 screen: two 512,000-row training files derived from the E2 benchmark-format screen file.

rare_outcomes: the E2 benchmark-format file, with the culprit-artery and occlusion-severity questions replaced by
               every such row of the benchmark-format training file (natural label distribution, no sampling
               weight). The extra rows take the place of randomly chosen interpretation, JSON interpretation and
               classification rows, in proportion to their counts. Every other row stays at its position.
more_steps   : a fresh draw with the same number of rows per question type as the E2 benchmark-format file, from
               rows it did not use (probability proportional to the sampling weight), for a second 2,000 steps.

Run in /volume/DeepECG-Bench/.venv. Aggregates only on stdout.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_e2_screen_sets import KEYS, NEW, OLD, take_rows, write  # noqa: E402

E2 = "/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/screens/E2/e2_screen_benchfmt_n512000_v1.parquet"
RARE = ["culprit_artery", "acs_severity"]
DONORS = ["interpretation", "json_interpretation", "classification"]


def summary(name: str, fn: str, t: pa.Table, digest: str) -> pd.Series:
    d = t.select(KEYS + ["dataset"]).to_pandas()
    print(f"{name}: {fn} rows {len(d):,} ECGs {d.waveform_path_psa.nunique():,} by dataset {d.dataset.value_counts().to_dict()} sha256 {digest}")
    return d.prompt_category.value_counts()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    base = pq.read_table(E2)
    columns = base.schema.names
    b = base.select(KEYS).to_pandas()
    n = len(b)
    new = pd.read_parquet(NEW, columns=KEYS + ["sample_weight"])
    cat_new = new.prompt_category.to_numpy()

    # ---- rare_outcomes -------------------------------------------------------------------------------------
    rare_rows = np.flatnonzero(np.isin(cat_new, RARE))
    slots_rare = np.flatnonzero(b.prompt_category.isin(RARE).to_numpy())
    extra = len(rare_rows) - len(slots_rare)
    donors = np.flatnonzero(b.prompt_category.isin(DONORS).to_numpy())
    share = b.prompt_category.iloc[donors].value_counts(normalize=True)
    take = {c: int(round(extra * share[c])) for c in DONORS}
    take[DONORS[0]] += extra - sum(take.values())
    slots_donor = np.concatenate([rng.choice(np.flatnonzero((b.prompt_category == c).to_numpy()), size=k, replace=False) for c, k in take.items()])
    slots = np.concatenate([slots_rare, slots_donor])
    slots = slots[rng.permutation(len(slots))]
    t_rare = take_rows(NEW, rare_rows, columns).cast(base.schema)
    keep = np.setdiff1d(np.arange(n), slots)
    pos = np.concatenate([keep, slots])
    t_a = pa.concat_tables([base.take(pa.array(keep)), t_rare]).take(pa.array(np.argsort(pos, kind="stable")))

    # ---- more_steps ----------------------------------------------------------------------------------------
    used = pd.MultiIndex.from_frame(b)
    counts = b.prompt_category.value_counts()
    free_new = ~pd.MultiIndex.from_frame(new[KEYS]).isin(used)
    w_new = new.sample_weight.to_numpy(float)
    pick_new, pick_old = [], []
    old = None
    for cat, k in counts.items():
        pool = np.flatnonzero((cat_new == cat) & free_new)
        if len(pool):
            if len(pool) < k:
                raise SystemExit(f"not enough unused benchmark-format rows of type {cat}: {len(pool)} < {k}")
            key = rng.random(len(pool)) ** (1.0 / w_new[pool])
            pick_new.append(pool[np.argpartition(-key, k - 1)[:k]])
        else:  # training-only question type: fresh rows of the published training file
            if old is None:
                old = pd.read_parquet(OLD, columns=KEYS)
                free_old = ~pd.MultiIndex.from_frame(old).isin(used)
            pool = np.flatnonzero((old.prompt_category.to_numpy() == cat) & free_old)
            pick_old.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
    pick_new = np.concatenate(pick_new)
    parts = [take_rows(NEW, pick_new, columns).cast(base.schema)]
    if pick_old:
        parts.append(take_rows(OLD, np.concatenate(pick_old), columns).cast(base.schema))
    t_b = pa.concat_tables(parts)
    t_b = t_b.take(pa.array(rng.permutation(len(t_b))))

    os.makedirs(a.out_dir, exist_ok=True)
    os.chmod(a.out_dir, 0o700)
    cats = {"E2 benchfmt": counts}
    for name, t in (("rare_outcomes", t_a), ("more_steps", t_b)):
        fn = f"e3_screen_{name}_n{len(t)}_v1.parquet"
        cats[name] = summary(name, fn, t, write(t, os.path.join(a.out_dir, fn)))
    print(pd.DataFrame(cats).fillna(0).astype(int).to_string())
    a_keys = t_a.select(KEYS).to_pandas()
    same = (a_keys.waveform_path_psa.values == b.waveform_path_psa.values) & (a_keys.prompt_category.values == b.prompt_category.values)
    b_keys = pd.MultiIndex.from_frame(t_b.select(KEYS).to_pandas())
    print(f"rare_outcomes: rows identical to the E2 file at the same position {same.mean():.4f}; rows replaced {int((~same).sum()):,}")
    print(f"more_steps: rows also in the E2 file {int(b_keys.isin(used).sum()):,}; duplicate (ECG, type) rows {int(b_keys.duplicated().sum()):,}")
    for name, t in (("rare_outcomes", t_a), ("E2 benchfmt", base)):
        d = t.select(["prompt_category", "generated_answer"]).to_pandas()
        c = d[d.prompt_category == "culprit_artery"].generated_answer.str.extract(r"culprit artery is the (.*?) with", expand=False)
        print(f"{name}: culprit-artery rows {len(c):,}, share of the most frequent segments {c.value_counts(normalize=True).round(3).head(4).to_dict()}")
    print("E3_SETS_DONE")


if __name__ == "__main__":
    main()
