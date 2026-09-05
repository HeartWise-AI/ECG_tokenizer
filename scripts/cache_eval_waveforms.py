#!/usr/bin/env python3
"""Cache eval waveforms locally with a per-file timeout.

This avoids holding a GPU while a hard-mounted NFS waveform read is stuck.
Rows that cannot be read within the timeout are skipped and replaced from the
same prompt category when possible.
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty

import numpy as np
import pandas as pd


def _cache_one(src: str, dst: str, queue: mp.Queue) -> None:
    try:
        arr = np.load(src)
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        tmp = f"{dst}.tmp.{os.getpid()}"
        np.save(tmp, arr)
        tmp_npy = tmp if tmp.endswith(".npy") else f"{tmp}.npy"
        os.replace(tmp_npy, dst)
        queue.put(("ok", arr.shape, ""))
    except Exception as exc:  # pragma: no cover - used as subprocess boundary
        queue.put(("error", None, repr(exc)))


def cache_with_timeout(src: str, cache_dir: Path, timeout_s: float) -> tuple[bool, str, str]:
    digest = hashlib.sha1(src.encode("utf-8")).hexdigest()[:16]
    name = Path(src).name
    dst = cache_dir / f"{digest}_{name}"
    if dst.exists():
        return True, str(dst), "cached"

    queue: mp.Queue = mp.Queue(maxsize=1)
    proc = mp.Process(target=_cache_one, args=(src, str(dst), queue), daemon=True)
    proc.start()
    proc.join(timeout_s)
    if proc.is_alive():
        proc.kill()
        proc.join(2)
        return False, str(dst), "timeout"
    try:
        status, _shape, detail = queue.get_nowait()
    except Empty:
        return False, str(dst), f"exit_{proc.exitcode}"
    if status == "ok":
        return True, str(dst), detail
    return False, str(dst), detail


def iter_candidates(seed_subset: pd.DataFrame, pool: pd.DataFrame, seed: int):
    yielded = set()
    for _, row in seed_subset.iterrows():
        key = str(row.get("source_row_idx", row.name))
        yielded.add(key)
        yield row

    rng = np.random.default_rng(seed)
    for _cat, group in pool.groupby("prompt_category", sort=True):
        order = rng.permutation(len(group))
        for pos in order:
            row = group.iloc[int(pos)]
            key = str(row.get("source_row_idx", row.name))
            if key in yielded:
                continue
            yielded.add(key)
            yield row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed_subset", required=True)
    parser.add_argument("--pool_parquet", required=True)
    parser.add_argument("--output_parquet", required=True)
    parser.add_argument("--cache_dir", required=True)
    parser.add_argument("--target_rows", type=int, default=1000)
    parser.add_argument("--timeout_s", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_subset = pd.read_parquet(args.seed_subset).reset_index(drop=True)
    pool = pd.read_parquet(args.pool_parquet)
    if "source_row_idx" not in pool.columns:
        pool = pool.reset_index().rename(columns={"index": "source_row_idx"})
    if "source_row_idx" not in seed_subset.columns:
        seed_subset["source_row_idx"] = np.arange(len(seed_subset), dtype=np.int64)

    cache_dir = Path(args.cache_dir)
    output_rows = []
    failures = []

    for row in iter_candidates(seed_subset, pool, args.seed):
        src = str(row["waveform_path_psa"])
        ok, cached_path, detail = cache_with_timeout(src, cache_dir, args.timeout_s)
        if not ok:
            failures.append({"waveform_path_psa": src, "detail": detail})
            print(f"[cache] skip {detail}: {src}", flush=True)
            continue
        new_row = row.copy()
        new_row["waveform_path_psa_original"] = src
        new_row["waveform_path_psa"] = cached_path
        output_rows.append(new_row)
        if len(output_rows) % 25 == 0 or len(output_rows) == args.target_rows:
            print(f"[cache] {len(output_rows)}/{args.target_rows}", flush=True)
        if len(output_rows) >= args.target_rows:
            break

    if len(output_rows) < args.target_rows:
        raise SystemExit(f"Only cached {len(output_rows)}/{args.target_rows} rows")

    out = pd.DataFrame(output_rows).reset_index(drop=True)
    out.to_parquet(args.output_parquet, index=False)
    fail_path = Path(args.output_parquet).with_suffix(".failures.csv")
    pd.DataFrame(failures).to_csv(fail_path, index=False)
    print(f"[cache] saved {args.output_parquet}")
    print(f"[cache] failures {len(failures)} -> {fail_path}")


if __name__ == "__main__":
    main()
