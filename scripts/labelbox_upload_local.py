#!/usr/bin/env python3
"""
Provision the DeepECG-Tok reader study in Labelbox using LOCAL image upload
(Labelbox-hosted storage) — no AWS/S3 required. For each study it creates a
dataset, uploads the images as data rows (global_key = external_id), creates a
project, attaches the pre-created ontology, and batches the rows.

This is the no-AWS path; scripts/labelbox_provision.py is the S3-hosted path.

Usage:
  python scripts/labelbox_upload_local.py --study both
"""
import argparse
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "analysis", "labelbox_blind_ab_e4d")

STUDIES = {
    "single": {
        "manifest": "labelbox_manifest.csv",
        "ontology_env": "LB_ONTOLOGY_SINGLE",
        "project": "DeepECG-Tok reader study — Single-report (independent rating)",
        "dataset": "deepecg-tok-single",
    },
    "compare": {
        "manifest": "labelbox_manifest_sidebyside.csv",
        "ontology_env": "LB_ONTOLOGY_COMPARE",
        "project": "DeepECG-Tok reader study — Comparative A/B (forced-choice)",
        "dataset": "deepecg-tok-compare",
    },
}


def provision(key):
    import labelbox as lb
    cfg = STUDIES[key]
    man = pd.read_csv(os.path.join(OUT_DIR, cfg["manifest"]))
    items = [{"row_data": os.path.join(OUT_DIR, r.row_data),  # local path -> LB uploads it
              "global_key": r.external_id,
              "media_type": "IMAGE"} for r in man.itertuples()]

    client = lb.Client(api_key=os.environ["LABELBOX_API_KEY"])
    dataset = client.create_dataset(name=cfg["dataset"])
    print(f"[{key}] dataset {dataset.uid}: uploading {len(items)} local images ...")
    task = dataset.create_data_rows(items)
    task.wait_till_done()
    print(f"[{key}] upload status={task.status} errors={task.errors}")

    project = client.create_project(name=cfg["project"], media_type=lb.MediaType.Image)
    ontology = client.get_ontology(os.environ[cfg["ontology_env"]])
    project.connect_ontology(ontology)
    project.create_batch(f"{key}-batch-1", global_keys=list(man["external_id"]), priority=5)
    print(f"[{key}] project {project.uid} wired to ontology {ontology.uid}; batched {len(man)} rows")
    return {"study": key, "dataset": dataset.uid, "project": project.uid, "ontology": ontology.uid}


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
    except ImportError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["single", "compare", "both"], default="both")
    args = ap.parse_args()
    keys = ["single", "compare"] if args.study == "both" else [args.study]
    out = [provision(k) for k in keys]
    print("\nDONE:")
    for o in out:
        print(" ", o)


if __name__ == "__main__":
    main()
