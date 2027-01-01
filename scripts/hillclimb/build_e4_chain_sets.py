"""E4 chain: one 512,000-row benchmark-format training file per further cycle of 2,000 optimizer steps.

Each file has the number of rows per question type of the E2 benchmark-format file, except culprit artery: every
culprit-artery question of the training set is in every file (E3 decision), and the extra rows take the place of
interpretation, JSON interpretation and classification rows in proportion to their counts. Occlusion-severity
questions are not taken whole: 2,346 per file are drawn by sampling weight from all occlusion-severity questions,
whether or not the chain has used them, so that the share of "Yes" answers stays near the 13% of the E2 file
(drawing only unused rows would let it fall to 7%, because the weighted draws use the positives up; taking all
rows gives 6% and lowered the balanced accuracy of the written occlusion answer in the E3 "rare outcomes" arm;
see the E4 pre-registration). Other question types: rows not yet used by the chain (E2 benchmark-format file, E3 "more steps" file, earlier cycles), drawn with
probability proportional to the sampling weight; when a question type has too few unused rows, the remainder is
drawn the same way from the rows the chain has already used. Training-only question types (not produced by the
benchmark generator) come from the published training file, as in E2 and E3.

Run in /volume/DeepECG-Bench/.venv. Aggregates only on stdout.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute  # noqa: F401
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_e2_screen_sets import KEYS, NEW, OLD, take_rows, write  # noqa: E402

S = "/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/screens"
CHAIN_SO_FAR = [f"{S}/E2/e2_screen_benchfmt_n512000_v1.parquet", f"{S}/E3/e3_screen_more_steps_n512000_v1.parquet"]
COUNTS_FROM = CHAIN_SO_FAR[0]
RARE = ["culprit_artery"]
DONORS = ["interpretation", "json_interpretation", "classification"]
REUSE = ["acs_severity"]  # drawn from all rows of the type in every cycle


def weighted_draw(rng, pool: np.ndarray, w: np.ndarray, k: int) -> np.ndarray:
    """k rows of pool without replacement, probability proportional to w (Efraimidis-Spirakis)."""
    if k == 0:
        return pool[:0]
    key = rng.random(len(pool)) ** (1.0 / w[pool])
    return pool[np.argpartition(-key, k - 1)[:k]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--cycles", type=int, nargs="+", default=[3, 4])
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    schema = pq.read_schema(COUNTS_FROM)
    columns = schema.names
    counts = pq.read_table(COUNTS_FROM, columns=["prompt_category"]).to_pandas().prompt_category.value_counts()
    new = pd.read_parquet(NEW, columns=KEYS + ["sample_weight"])
    for cat in RARE:  # all rows of these question types; the donors give up the difference
        extra = int((new.prompt_category == cat).sum()) - int(counts[cat])
        share = counts[DONORS] / counts[DONORS].sum()
        take = {c: int(round(extra * share[c])) for c in DONORS}
        take[DONORS[0]] += extra - sum(take.values())
        counts[cat] += extra
        for c in DONORS:
            counts[c] -= take[c]
    assert int(counts.sum()) == 512000
    cat_new, w_new = new.prompt_category.to_numpy(), new.sample_weight.to_numpy(float)
    idx_new = pd.MultiIndex.from_frame(new[KEYS])
    old = pd.read_parquet(OLD, columns=KEYS + ["sample_weight"])
    cat_old, w_old = old.prompt_category.to_numpy(), old.sample_weight.to_numpy(float)
    idx_old = pd.MultiIndex.from_frame(old[KEYS])
    used = pd.MultiIndex.from_frame(pd.concat([pq.read_table(f, columns=KEYS).to_pandas() for f in CHAIN_SO_FAR]).drop_duplicates())
    os.makedirs(a.out_dir, exist_ok=True)
    os.chmod(a.out_dir, 0o700)
    table_counts, files = {"per-type target": counts}, {}
    for cyc in a.cycles:
        used_new, used_old = idx_new.isin(used), idx_old.isin(used)
        pick_new, pick_old, short = [], [], {}
        for cat, k in counts.items():
            k = int(k)
            if cat in RARE:
                rows = np.flatnonzero(cat_new == cat)
                if len(rows) != k:
                    raise SystemExit(f"{cat}: {len(rows)} rows in the training set, {k} expected")
                pick_new.append(rows)
                continue
            src_cat, src_used, src_w, dest = (cat_new, used_new, w_new, pick_new) if (cat_new == cat).any() else (cat_old, used_old, w_old, pick_old)
            fresh = np.flatnonzero(src_cat == cat) if cat in REUSE else np.flatnonzero((src_cat == cat) & ~src_used)
            take = weighted_draw(rng, fresh, src_w, min(k, len(fresh)))
            if len(take) < k:
                seen = np.flatnonzero((src_cat == cat) & src_used)
                short[cat] = k - len(take)
                take = np.concatenate([take, weighted_draw(rng, seen, src_w, k - len(take))])
            dest.append(take)
        pick_new = np.concatenate(pick_new)
        parts = [take_rows(NEW, pick_new, columns).cast(schema)]
        if pick_old:
            parts.append(take_rows(OLD, np.concatenate(pick_old), columns).cast(schema))
        t = pa.concat_tables(parts)
        t = t.take(pa.array(rng.permutation(len(t))))
        fn = f"e4_chain_cycle{cyc}_n{len(t)}_v3.parquet"
        digest = write(t, os.path.join(a.out_dir, fn))
        d = t.select(KEYS + ["dataset"]).to_pandas()
        keys = pd.MultiIndex.from_frame(d[KEYS])
        print(f"cycle {cyc}: {fn} rows {len(d):,} ECGs {d.waveform_path_psa.nunique():,} by dataset {d.dataset.value_counts().to_dict()} sha256 {digest}")
        print(f"cycle {cyc}: rows already used earlier in the chain {int(keys.isin(used).sum()):,} (question types short of unused rows: {short}); duplicate (ECG, type) rows {int(keys.duplicated().sum()):,}")
        table_counts[f"cycle {cyc}"] = d.prompt_category.value_counts()
        for cat in ("acs_severity", "culprit_artery"):
            ans = t.filter(pa.compute.equal(t["prompt_category"], cat))["generated_answer"].to_pandas()
            circ = ans.str.contains("Proximal Circumflex").mean()
            print(f"cycle {cyc}: {cat} rows {len(ans):,}, answers starting with Yes {ans.str.startswith('Yes').mean():.3f}, naming the proximal circumflex {circ:.3f}")
        files[cyc] = fn
        used = used.append(keys).drop_duplicates()
    print(pd.DataFrame(table_counts).fillna(0).astype(int).to_string())
    print("E4_SETS_DONE")


if __name__ == "__main__":
    main()
