#!/usr/bin/env python3
"""Report annotation progress for the DeepECG-Tok Labelbox reader-study projects.

Reads LABELBOX_API_KEY + LB_PROJECT_* from .env and prints an overview
(labeled / in_review / to_label / total) per project. Intended for a daily
progress check.

Usage:
  set -a; source .env; set +a
  python scripts/labelbox_annotation_count.py
"""
import os
import sys

import labelbox as lb

PROJECTS = [
    ("Single R1 (independent)", "LB_PROJECT_SINGLE_R1"),
    ("Single R2 (consensus-3)", "LB_PROJECT_SINGLE_R2"),
    ("Comparative A/B", "LB_PROJECT_COMPARE"),
]


def main() -> int:
    key = os.environ.get("LABELBOX_API_KEY")
    if not key:
        print("LABELBOX_API_KEY not set (source .env first)", file=sys.stderr)
        return 1
    client = lb.Client(api_key=key)
    print(f"{'project':<28} {'labeled':>8} {'review':>8} {'to_label':>9} {'skipped':>8} {'total':>7}  pct")
    for label, env in PROJECTS:
        pid = os.environ.get(env)
        if not pid:
            print(f"{label:<28} (env {env} missing)")
            continue
        ov = client.get_project(pid).get_overview()
        pct = 100.0 * ov.labeled / ov.total_data_rows if ov.total_data_rows else 0.0
        print(
            f"{label:<28} {ov.labeled:>8} {ov.in_review:>8} {ov.to_label:>9} "
            f"{ov.skipped:>8} {ov.total_data_rows:>7}  {pct:5.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
