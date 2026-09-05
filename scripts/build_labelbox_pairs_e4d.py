#!/usr/bin/env python3
"""
Build A/B PAIRED annotation images for the e4d (e4dw86nh) TEST Q&A.

For ~15 examples per prompt_category (JSON interpretation excluded), each ECG
gets TWO image copies, each showing the prompt + ONE answer:
  <external_id>_A.png  -> prompt + e4d generation
  <external_id>_B.png  -> prompt + ground truth
The answer is rendered under a neutral "Answer:" header (source not shown on
image); the _A/_B -> source mapping is fixed and recorded in the key file.

Outputs (under OUT_DIR):
  images/<external_id>_A.png , images/<external_id>_B.png
  images_clean/<external_id>.png     header-free ECG (no leak)
  labelbox_manifest.csv              one row per image
  answer_key.csv                     one row per ECG (pair), with both texts
"""
import os
import sys
import shutil
import random
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, "/volume/DeepECG_Preprocess")
from ecg_plotter.core import NPYECGPlotter  # noqa: E402

# ---- config ---------------------------------------------------------------
ENHANCED_CSV = "/volume/LLM_JUDGE/output/e4dw86nh_rerun_results_enhanced.csv"
TEST_PARQUET = "/volume/ECG_tokenizer/output/combined_test_qa_m25k_h25k.parquet"
OUT_DIR = "/volume/ECG_tokenizer/analysis/labelbox_blind_ab_e4d"
PER_CATEGORY = 23
AMPLITUDE_FACTOR = 1200
WIDTH = 1400
SEED = 20260615

# JSON interpretation excluded ("dont put JSON"); biomarker/prediction categories
# excluded (LVEF, afib_risk, structural_heart_disease) - not readable off the tracing.
# 9 on-ECG categories x 23 = 207 ECG pairs (>= 200).
CATEGORIES = [
    "interpretation",
    "classification",
    "category_rhythm",
    "category_infarct_ischemia",
    "category_conduction",
    "category_other",
    "category_chamber_enlargement",
    "acs_severity",
    "culprit_artery",
]
DATASET_MAP = {"mimic": "MIMICIV", "mhi": "MHI"}

# ---- text header rendering ------------------------------------------------
FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf")
FONT = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans.ttf"), 22)
FONT_B = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"), 22)
LINE_H, PAD, MARGIN = 30, 18, 16


def _wrap(draw, label, text, max_w):
    words = str(text).split()
    lines, cur = [], label + " "
    for w in words:
        trial = cur + w + " "
        if draw.textlength(trial, font=FONT) <= max_w or cur == label + " ":
            cur = trial
        else:
            lines.append(cur.rstrip())
            cur = "    " + w + " "
    lines.append(cur.rstrip())
    return lines


def render_clean(psa_path, dataset_tag, out_png):
    plotter = NPYECGPlotter(
        npy_path=psa_path, dataset=DATASET_MAP[dataset_tag], out_dir="/tmp", width=WIDTH
    )
    plotter.amplitude_factor = AMPLITUDE_FACTOR
    img, _ = plotter.plot_ecg(title="", save=False, anonymize=True, show_diagnosis=False)
    img.convert("RGB").save(out_png, dpi=(240, 240))


def add_header(clean_png, out_png, prompt, answer):
    ecg = Image.open(clean_png).convert("RGB")
    W = ecg.width
    max_w = W - 2 * MARGIN
    scratch = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    lines = []
    lines += _wrap(scratch, "Prompt:", prompt, max_w)
    lines.append("")
    lines += _wrap(scratch, "Answer:", answer, max_w)

    header_h = PAD * 2 + LINE_H * len(lines)
    canvas = Image.new("RGB", (W, header_h + ecg.height), "white")
    draw = ImageDraw.Draw(canvas)
    y = PAD
    for line in lines:
        if line.startswith(("Prompt:", "Answer:")):
            lab, _, rest = line.partition(" ")
            draw.text((MARGIN, y), lab, fill="black", font=FONT_B)
            xoff = draw.textlength(lab + " ", font=FONT_B)
            draw.text((MARGIN + xoff, y), rest, fill="black", font=FONT)
        else:
            draw.text((MARGIN, y), line, fill="black", font=FONT)
        y += LINE_H
    draw.line([(0, header_h - 1), (W, header_h - 1)], fill="#999999", width=2)
    canvas.paste(ecg, (0, header_h))
    canvas.save(out_png, dpi=(240, 240))


def main():
    rng = random.Random(SEED)
    img_dir = os.path.join(OUT_DIR, "images")
    clean_dir = os.path.join(OUT_DIR, "images_clean")
    # fresh start
    for d in (img_dir, clean_dir):
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)

    csv = pd.read_csv(ENHANCED_CSV, low_memory=False).reset_index(drop=True)
    pq = pd.read_parquet(
        TEST_PARQUET, columns=["waveform_name", "waveform_path_psa", "dataset"]
    )
    assert (csv["json_key"].values == pq["waveform_name"].values).all()
    csv["waveform_path_psa"] = pq["waveform_path_psa"].values
    csv["dataset"] = pq["dataset"].values

    manifest, key = [], []
    clean_cache = {}
    ex_n = 0

    for cat in CATEGORIES:
        pool = csv[csv["prompt_category"] == cat]
        pool = pool[
            pool["ground_truth"].notna() & pool["generation"].notna()
            & (pool["ground_truth"].astype(str).str.strip() != "")
            & (pool["generation"].astype(str).str.strip() != "")
        ]
        n = min(PER_CATEGORY, len(pool))
        idxs = rng.sample(list(pool.index), n)
        for idx in idxs:
            row = csv.loc[idx]
            ex_n += 1
            base = f"ex{ex_n:03d}_{cat}"
            wname = str(row["json_key"])
            clean_png = os.path.join(clean_dir, f"{base}.png")
            if wname in clean_cache:
                shutil.copyfile(clean_cache[wname], clean_png)
            else:
                try:
                    render_clean(str(row["waveform_path_psa"]), str(row["dataset"]), clean_png)
                    clean_cache[wname] = clean_png
                except Exception as e:  # noqa: BLE001
                    print(f"[WARN] render failed {base} {wname}: {e}")
                    continue

            gt = str(row["ground_truth"]).strip()
            gen = str(row["generation"]).strip()
            prompt = str(row["prompt"]).strip()
            # fixed mapping: _A = generation, _B = ground truth
            for copy, ans, src in [("A", gen, "e4d_generation"), ("B", gt, "ground_truth")]:
                out_png = os.path.join(img_dir, f"{base}_{copy}.png")
                add_header(clean_png, out_png, prompt, ans)
                manifest.append({
                    "external_id": f"{base}_{copy}",
                    "row_data": f"images/{base}_{copy}.png",
                    "prompt_category": cat,
                    "dataset": row["dataset"],
                    "copy": copy,
                    "answer_source": src,
                    "prompt": prompt,
                    "answer": ans,
                })
            key.append({
                "base_id": base,
                "prompt_category": cat,
                "dataset": row["dataset"],
                "waveform_name": wname,
                "prompt": prompt,
                "image_A_generation": f"images/{base}_A.png",
                "image_B_ground_truth": f"images/{base}_B.png",
                "e4d_generation": gen,
                "ground_truth": gt,
                "overall_score": row.get("overall_score", ""),
                "waveform_path_psa": row["waveform_path_psa"],
            })
        print(f"[{cat}] sampled {n} (pool {len(pool)})")

    pd.DataFrame(manifest).to_csv(os.path.join(OUT_DIR, "labelbox_manifest.csv"), index=False)
    pd.DataFrame(key).to_csv(os.path.join(OUT_DIR, "answer_key.csv"), index=False)
    print(f"\nECG pairs: {len(key)}  images: {len(manifest)}  unique ECGs: {len(clean_cache)}")
    print(f"OUT_DIR: {OUT_DIR}")


if __name__ == "__main__":
    main()
