"""E2 screen: two matched training files of N rows each, read once each, in shuffled order, without weights.

control : N rows of the published model's training file, drawn without replacement with probability
          proportional to its `sample_weight` (so the question mix is the one the published model was trained on).
benchfmt: the same rows, except that every row whose question type exists in the benchmark is replaced by the
          benchmark-format row of the same ECG and question type (`train_m5000k_h5000k_benchfmt_qa_v1.parquet`);
          when that ECG has no such row, by a benchmark-format row of the same type from another ECG. Rows of the
          training-only question types are kept unchanged.

The two files therefore have the same number of rows per question type; the only difference is the wording of the
question and the format of the answer. Run in /volume/DeepECG-Bench/.venv (pandas, pyarrow). Aggregates only on
stdout.
"""
from __future__ import annotations

import argparse
import hashlib
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

OLD = "/media/data1/datasets/ECG_Tokenizer/combined_train_qa_m5000k_h5000k_weighted.parquet"
NEW = "/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/train_m5000k_h5000k_benchfmt_qa_v1.parquet"
KEYS = ["waveform_path_psa", "prompt_category"]


def take_rows(path: str, rows: np.ndarray, columns: list[str]) -> pa.Table:
    """Rows `rows` (global row numbers, any order) of a parquet file, returned in that order."""
    pf = pq.ParquetFile(path)
    order = np.argsort(rows, kind="stable")
    srt, parts, start = rows[order], [], 0
    for g in range(pf.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        lo, hi = np.searchsorted(srt, start), np.searchsorted(srt, start + n)
        if hi > lo:
            parts.append(pf.read_row_group(g, columns=columns).take(pa.array(srt[lo:hi] - start)))
        start += n
    table = pa.concat_tables(parts)
    back = np.empty(len(rows), dtype=np.int64)
    back[order] = np.arange(len(rows))
    return table.take(pa.array(back))


def write(table: pa.Table, path: str) -> str:
    tmp = path + ".tmp"
    pq.write_table(table, tmp, compression="zstd")
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=512_000)
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    columns = pq.ParquetFile(NEW).schema.names  # a subset of the old file's columns
    old = pd.read_parquet(OLD, columns=KEYS + ["sample_weight"])
    new = pd.read_parquet(NEW, columns=KEYS)

    # control: weighted draw without replacement (Efraimidis-Spirakis keys), then a fixed shuffle
    key = rng.random(len(old)) ** (1.0 / old.sample_weight.to_numpy(float))
    ctrl = np.argpartition(-key, a.rows)[: a.rows]
    ctrl = ctrl[rng.permutation(a.rows)]
    c = old.iloc[ctrl].reset_index(drop=True)

    # benchmark format: same ECG and type when it exists and is not used yet, else another ECG of the same type
    new_types = set(new.prompt_category.unique())
    new_row = pd.Series(np.arange(len(new)), index=pd.MultiIndex.from_frame(new[KEYS]))
    first = ~c.duplicated(KEYS)
    idx = pd.MultiIndex.from_frame(c[KEYS])
    match = np.where(first.to_numpy(), new_row.reindex(idx).to_numpy(), np.nan)
    common = c.prompt_category.isin(new_types).to_numpy()
    src_new = np.full(a.rows, -1, dtype=np.int64)
    ok = common & ~np.isnan(match)
    src_new[ok] = match[ok].astype(np.int64)
    used = set(src_new[ok].tolist())
    fallback = 0
    for cat in sorted(new_types):
        need = np.flatnonzero(common & ~ok & (c.prompt_category.to_numpy() == cat))
        if not len(need):
            continue
        pool = np.flatnonzero(new.prompt_category.to_numpy() == cat)
        pool = pool[~np.isin(pool, np.fromiter(used, dtype=np.int64, count=len(used)))]
        if len(pool) < len(need):
            raise SystemExit(f"not enough benchmark-format rows of type {cat}: {len(pool)} < {len(need)}")
        src_new[need] = rng.choice(pool, size=len(need), replace=False)
        fallback += len(need)

    t_ctrl = take_rows(OLD, ctrl, columns)
    keep_old = np.flatnonzero(~common)
    from_new = np.flatnonzero(common)
    t_new = take_rows(NEW, src_new[from_new], columns).cast(t_ctrl.schema)
    pos = np.concatenate([from_new, keep_old])
    t_bench = pa.concat_tables([t_new, t_ctrl.take(pa.array(keep_old))]).take(pa.array(np.argsort(pos, kind="stable")))

    os.makedirs(a.out_dir, exist_ok=True)
    os.chmod(a.out_dir, 0o700)
    out = {"control": (t_ctrl, f"e2_screen_control_oldfmt_n{a.rows}_v1.parquet"), "benchfmt": (t_bench, f"e2_screen_benchfmt_n{a.rows}_v1.parquet")}
    cats = {}
    for name, (t, fn) in out.items():
        digest = write(t, os.path.join(a.out_dir, fn))
        d = t.select(KEYS + ["dataset", "generated_answer"]).to_pandas()
        cats[name] = d.prompt_category.value_counts()
        words = d.generated_answer.astype(str).str.split().str.len()
        print(f"{name}: {fn} rows {len(d):,} ECGs {d.waveform_path_psa.nunique():,} by dataset {d.dataset.value_counts().to_dict()} "
              f"answer words median {words.median():.0f} mean {words.mean():.1f} sha256 {digest}")
    same_type = (t_ctrl.column("prompt_category").to_pandas().values == t_bench.column("prompt_category").to_pandas().values).mean()
    same_ecg = (t_ctrl.column("waveform_path_psa").to_pandas().values == t_bench.column("waveform_path_psa").to_pandas().values).mean()
    print(pd.DataFrame(cats).fillna(0).astype(int).to_string())
    print(f"rows with the same question type at the same position {same_type:.4f}; same ECG {same_ecg:.4f}; "
          f"benchmark-format rows from another ECG {fallback:,}; rows kept unchanged (training-only types) {len(keep_old):,}")
    print("E2_SETS_DONE")


if __name__ == "__main__":
    main()
