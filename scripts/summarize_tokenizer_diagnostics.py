#!/usr/bin/env python
"""Summarise the R0a signal-ablation + R0c RVQ-depth sweep.

All five arms are the SAME checkpoint on the SAME 3,000-row subset judged by the SAME judge
version on the same day, so the deltas here are not exposed to the judge-version or GT-version
hazards that invalidated earlier cross-model tables. `depth8` is the internal baseline (the
model as deployed); `ablate` is the floor (ECG zeroed — whatever the language prior alone can
score). Signal attribution for any arm is (arm - ablate); headroom is (depth8 - arm).

Reports BOTH the fixed-weight macro `overall_score` and the example-weighted mean, because the
macro is a mean over categories with fixed weights and has inverted a sign before (hazard R1c
in docs/tokenizer_aux_loss/NEXT_STEPS.md).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

ARMS = ["ablate", "depth1", "depth2", "depth4", "depth8"]
BASE, FLOOR = "depth8", "ablate"


def load_arm(out_dir: Path, tag: str) -> Dict[str, object] | None:
    merged = out_dir / f"judge_diag_{tag}.json"
    if merged.exists() and merged.stat().st_size > 0:
        # the sharded merger nests what a single-shard summary puts at top level
        d = json.loads(merged.read_text())
        return d.get("aggregates", d)
    # fall back to whatever shards have landed, so the table can be read mid-run
    shards = sorted((out_dir / f"diag_{tag}_shards" / "judge").glob("judge_shard_*_summary.json"))
    if not shards:
        return None
    macro: List[float] = []
    cats: Dict[str, List[tuple]] = {}
    for f in shards:
        d = json.loads(f.read_text())
        if d.get("overall_score") is not None:
            macro.append(float(d["overall_score"]))
        for cat, agg in (d.get("category_aggregates") or {}).items():
            cats.setdefault(cat, []).append((float(agg["mean_score"]), int(agg["count"])))
    return {
        "overall_score": sum(macro) / len(macro) if macro else None,
        "category_aggregates": {
            c: {"mean_score": sum(m * n for m, n in v) / sum(n for _, n in v),
                "count": sum(n for _, n in v)}
            for c, v in cats.items()
        },
        "_partial_shards": len(shards),
    }


def example_weighted(arm: Dict[str, object]) -> float | None:
    cats = arm.get("category_aggregates") or {}
    num = sum(float(a["mean_score"]) * int(a["count"]) for a in cats.values())
    den = sum(int(a["count"]) for a in cats.values())
    return num / den if den else None


def fmt(x, nd=3):
    return "  —  " if x is None else f"{x:.{nd}f}"


def paired_table(out_dir: Path, n_boot: int = 10000) -> List[str]:
    """Per-example paired bootstrap over rows present in ALL arms.

    Pairing matters: the arms share the checkpoint, the subset and the judge run, so the
    row-level differences are the same-patient differences. An unpaired comparison of the
    category means would carry the between-patient variance too and could hide a real effect
    (or, on the small categories, invent one).
    """
    import numpy as np
    rng = np.random.default_rng(0)
    per_arm = {}
    for t in ARMS:
        f = out_dir / f"judge_diag_{t}.json"
        if not (f.exists() and f.stat().st_size):
            continue
        per_arm[t] = {
            (v["json_key"], v["prompt_category"]): float(v["overall_score"])
            for v in json.loads(f.read_text())["per_example_verdicts"]
        }
    if len(per_arm) < 2:
        return ["_(needs at least two completed arms)_"]
    keys = set.intersection(*(set(a) for a in per_arm.values()))
    pairs = [(BASE, FLOOR), ("depth1", FLOOR), (BASE, "depth1")]
    pairs = [(x, y) for x, y in pairs if x in per_arm and y in per_arm]

    out = [f"Paired on {len(keys)} rows present in all {len(per_arm)} arms.\n",
           "| slice | n | " + " | ".join(f"{x}−{y}" for x, y in pairs) + " |",
           "|---|---|" + "---|" * len(pairs)]
    cats = [None] + sorted({k[1] for k in keys})
    for cat in cats:
        ks = [k for k in keys if cat is None or k[1] == cat]
        if len(ks) < 20 and cat is not None:
            continue  # n<20 categories are noise; the full table above still lists them
        cells = []
        for x, y in pairs:
            d = np.array([per_arm[x][k] - per_arm[y][k] for k in ks])
            bs = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            star = "" if lo <= 0 <= hi else " \\*"
            cells.append(f"{d.mean():+.3f} ({lo:+.3f}, {hi:+.3f}){star}")
        out.append(f"| {cat or '**ALL ROWS**'} | {len(ks)} | " + " | ".join(cells) + " |")
    out.append("\n\\* CI excludes zero.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="analysis/x1split_judge")
    ap.add_argument("--markdown", default=None, help="also write the tables to this file")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    arms = {t: load_arm(out_dir, t) for t in ARMS}
    have = {t: a for t, a in arms.items() if a}
    if not have:
        raise SystemExit(f"no judge results under {out_dir}")

    lines: List[str] = []
    partial = {t: a.get("_partial_shards") for t, a in have.items() if a.get("_partial_shards")}
    if partial:
        lines.append(f"**PARTIAL — arms still judging: {partial} (of 8 shards each)**\n")

    base, floor = have.get(BASE), have.get(FLOOR)
    lines.append("### Headline — how much of the score is the ECG?\n")
    lines.append("| arm | macro overall | example-weighted | vs ablate (macro) | vs depth8 (macro) |")
    lines.append("|---|---|---|---|---|")
    for t in ARMS:
        a = have.get(t)
        if not a:
            lines.append(f"| {t} | — | — | — | — |")
            continue
        m, e = a.get("overall_score"), example_weighted(a)
        d_floor = None if not floor or m is None else m - floor["overall_score"]
        d_base = None if not base or m is None else m - base["overall_score"]
        lines.append(f"| {t} | {fmt(m)} | {fmt(e)} | {fmt(d_floor, 3)} | {fmt(d_base, 3)} |")

    if base and floor:
        span = base["overall_score"] - floor["overall_score"]
        lines.append(
            f"\n**Signal-attributable span = {span:.3f}** of the {base['overall_score']:.3f} "
            f"headline ({100 * span / base['overall_score']:.0f}%). The remaining "
            f"{floor['overall_score']:.3f} ({100 * floor['overall_score'] / base['overall_score']:.0f}%) "
            "is what the language prior scores with the ECG zeroed.\n"
        )

    lines.append("### Per category — signal attribution and depth saturation\n")
    cats = sorted({c for a in have.values() for c in (a.get("category_aggregates") or {})})
    lines.append("| category | n | ablate | d1 | d2 | d4 | d8 | signal span (d8−abl) | % of d8 from signal |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for c in cats:
        vals = {t: (have[t].get("category_aggregates") or {}).get(c) for t in ARMS if t in have}
        n = next((int(v["count"]) for v in vals.values() if v), 0)
        cells = [fmt(None if not vals.get(t) else float(vals[t]["mean_score"])) for t in ARMS]
        b = vals.get(BASE)
        f_ = vals.get(FLOOR)
        span = pct = None
        if b and f_:
            span = float(b["mean_score"]) - float(f_["mean_score"])
            pct = 100 * span / float(b["mean_score"]) if float(b["mean_score"]) else None
        lines.append(
            f"| {c} | {n} | " + " | ".join(cells) + f" | {fmt(span)} | "
            + ("  —  " if pct is None else f"{pct:.0f}%") + " |"
        )

    lines.append("\n### Paired deltas, 95% bootstrap CI\n")
    lines.append("Same rows in every arm, so these are paired — far tighter than comparing the")
    lines.append("category means above, and the only form in which a delta should be quoted.\n")
    lines.extend(paired_table(out_dir))

    text = "\n".join(lines)
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text + "\n")
        print(f"\n[written] {args.markdown}")


if __name__ == "__main__":
    main()
