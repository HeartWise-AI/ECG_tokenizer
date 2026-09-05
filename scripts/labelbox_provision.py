#!/usr/bin/env python3
"""
Provision the DeepECG-Tok reader study in S3 + Labelbox.

Per study (single / compare):
  1. create a private S3 bucket and upload the images,
  2. generate 7-day presigned URLs for each image,
  3. create a Labelbox dataset + data rows (global_key = external_id),
  4. create a Labelbox project, attach the pre-created ontology, and batch the rows.

Credentials:
  - LABELBOX_API_KEY            from .env
  - AWS creds: resolved via 1Password if OP refs are set (OP_AWS_ACCESS_KEY_ID /
    OP_AWS_SECRET_ACCESS_KEY like "op://Vault/Item/field" and `op` CLI present),
    otherwise the standard boto3 chain (env vars / ~/.aws). Or run the whole script
    under 1Password:  op run --env-file=.env -- python scripts/labelbox_provision.py ...

Usage:
  python scripts/labelbox_provision.py --study both
  python scripts/labelbox_provision.py --study single --skip-s3   # images already hosted
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "analysis", "labelbox_blind_ab_e4d")
PRESIGN_EXPIRY = 7 * 24 * 3600  # 7 days (SigV4 max)

STUDIES = {
    "single": {
        "manifest": "labelbox_manifest.csv",
        "img_subdir": "images",
        "bucket_env": "S3_BUCKET_SINGLE",
        "ontology_env": "LB_ONTOLOGY_SINGLE",
        "project": "DeepECG-Tok reader study — Single-report (independent rating)",
        "dataset": "deepecg-tok-single",
    },
    "compare": {
        "manifest": "labelbox_manifest_sidebyside.csv",
        "img_subdir": "images_sidebyside",
        "bucket_env": "S3_BUCKET_COMPARE",
        "ontology_env": "LB_ONTOLOGY_COMPARE",
        "project": "DeepECG-Tok reader study — Comparative A/B (forced-choice)",
        "dataset": "deepecg-tok-compare",
    },
}


def _op_read(ref):
    return subprocess.run(["op", "read", ref], capture_output=True, text=True, check=True).stdout.strip()


def resolve_aws_env():
    """Populate AWS_ACCESS_KEY_ID/SECRET from 1Password refs if provided."""
    have_op = subprocess.run(["bash", "-lc", "command -v op"], capture_output=True).returncode == 0
    for var, opref in (("AWS_ACCESS_KEY_ID", "OP_AWS_ACCESS_KEY_ID"),
                       ("AWS_SECRET_ACCESS_KEY", "OP_AWS_SECRET_ACCESS_KEY")):
        ref = os.environ.get(opref)
        if ref and have_op and not os.environ.get(var):
            os.environ[var] = _op_read(ref)


def s3_client():
    import boto3
    return boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))


def ensure_bucket(s3, bucket, region):
    existing = [b["Name"] for b in s3.list_buckets()["Buckets"]]
    if bucket in existing:
        print(f"  bucket exists: {bucket}")
        return
    kwargs = {"Bucket": bucket}
    if region != "us-east-1":
        kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
    s3.create_bucket(**kwargs)
    s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
        "BlockPublicAcls": True, "IgnorePublicAcls": True,
        "BlockPublicPolicy": True, "RestrictPublicBuckets": True})
    print(f"  created private bucket: {bucket}")


def upload_and_sign(s3, bucket, local_dir, files):
    rows = {}
    for i, fn in enumerate(files, 1):
        s3.upload_file(os.path.join(local_dir, fn), bucket, fn,
                       ExtraArgs={"ContentType": "image/png"})
        rows[fn] = s3.generate_presigned_url(
            "get_object", Params={"Bucket": bucket, "Key": fn}, ExpiresIn=PRESIGN_EXPIRY)
        if i % 50 == 0:
            print(f"    uploaded {i}/{len(files)}")
    print(f"  uploaded+signed {len(files)} images to {bucket}")
    return rows


def provision_study(key, skip_s3):
    import labelbox as lb
    cfg = STUDIES[key]
    man = pd.read_csv(os.path.join(OUT_DIR, cfg["manifest"]))
    img_dir = os.path.join(OUT_DIR, cfg["img_subdir"])
    files = [os.path.basename(p) for p in man["row_data"]]

    # 1-2. S3
    if skip_s3:
        url_col = "row_data_url"
        if url_col not in man.columns:
            sys.exit(f"--skip-s3 needs a '{url_col}' column in {cfg['manifest']}")
        urls = dict(zip(man["external_id"], man[url_col]))
    else:
        resolve_aws_env()
        s3 = s3_client()
        s3.list_buckets()  # fails fast on bad creds
        region = os.environ.get("AWS_REGION", "us-east-1")
        bucket = os.environ[cfg["bucket_env"]]
        ensure_bucket(s3, bucket, region)
        fn_to_url = upload_and_sign(s3, bucket, img_dir, files)
        urls = {r.external_id: fn_to_url[os.path.basename(r.row_data)] for r in man.itertuples()}
        man["row_data_url"] = man["external_id"].map(urls)
        man.to_csv(os.path.join(OUT_DIR, cfg["manifest"]), index=False)

    # 3. Labelbox dataset + data rows
    client = lb.Client(api_key=os.environ["LABELBOX_API_KEY"])
    dataset = client.create_dataset(name=cfg["dataset"])
    items = [{"row_data": urls[eid], "global_key": eid,
              "media_type": "IMAGE"} for eid in man["external_id"]]
    task = dataset.create_data_rows(items)
    task.wait_till_done()
    print(f"  dataset {dataset.uid}: {len(items)} data rows (errors: {task.errors})")

    # 4. project + ontology + batch
    project = client.create_project(name=cfg["project"], media_type=lb.MediaType.Image)
    ontology = client.get_ontology(os.environ[cfg["ontology_env"]])
    project.connect_ontology(ontology)
    project.create_batch(f"{key}-batch-1", global_keys=list(man["external_id"]), priority=5)
    print(f"  project {project.uid} '{cfg['project']}' wired to ontology {ontology.uid}")
    return {"study": key, "dataset": dataset.uid, "project": project.uid, "ontology": ontology.uid}


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(ROOT, ".env"))
    except ImportError:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", choices=["single", "compare", "both"], default="both")
    ap.add_argument("--skip-s3", action="store_true", help="images already hosted (row_data_url present)")
    args = ap.parse_args()
    keys = ["single", "compare"] if args.study == "both" else [args.study]
    out = []
    for k in keys:
        print(f"== provisioning study: {k} ==")
        out.append(provision_study(k, args.skip_s3))
    print("\nDONE:")
    for o in out:
        print(" ", o)


if __name__ == "__main__":
    main()
