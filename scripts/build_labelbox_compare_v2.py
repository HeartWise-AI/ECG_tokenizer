#!/usr/bin/env python3
"""
Build the COMPARATIVE A/B study (v2) on a set of ECGs that do NOT overlap the
single-report study. Each case = the ECG + two answers side by side, labelled
**A** / **B**, with the AI generation vs ground-truth assignment SHUFFLED per case.
The local key records, per filename, which of A/B is the AI answer and which is GT.

Outputs (under OUT_DIR):
  images_sidebyside/<base>.png            one composed image per case
  images_sidebyside_clean/<base>.png      header-free ECG (one per case)
  labelbox_manifest_sidebyside.csv        external_id, row_data, category, dataset, prompt
  answer_key_sidebyside.csv               base_id, image_file, A_source, B_source, ...
"""
import os
import random
import shutil
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
sys.path.insert(0, "/volume/DeepECG_Preprocess")
from ecg_plotter.core import NPYECGPlotter  # noqa: E402

ENHANCED_CSV = "/volume/LLM_JUDGE/output/e4dw86nh_rerun_results_enhanced.csv"
TEST_PARQUET = "/volume/ECG_tokenizer/output/combined_test_qa_m25k_h25k.parquet"
OUT_DIR = "/volume/ECG_tokenizer/analysis/labelbox_blind_ab_e4d"
SINGLE_KEY = os.path.join(OUT_DIR, "answer_key.csv")   # to exclude its waveforms
SB_DIR = os.path.join(OUT_DIR, "images_sidebyside")
CLEAN_DIR = os.path.join(OUT_DIR, "images_sidebyside_clean")
PER_CATEGORY = 23
AMPLITUDE_FACTOR = 1200
WIDTH = 1400
SEED = 20260617          # different seed -> different draw, then exclusion guarantees no overlap
CATEGORIES = [
    "interpretation", "classification", "category_rhythm", "category_infarct_ischemia",
    "category_conduction", "category_other", "category_chamber_enlargement",
    "acs_severity", "culprit_artery",
]
DATASET_MAP = {"mimic": "MIMICIV", "mhi": "MHI"}

FONT_DIR = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf")
FONT = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans.ttf"), 20)
FONT_B = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSans-Bold.ttf"), 20)
LINE_H, PAD, MARGIN, COLGAP = 27, 16, 16, 28


def wrap(draw, label, text, max_w):
    words = str(text).split()
    lines, cur = [], (label + " " if label else "")
    for w in words:
        trial = cur + w + " "
        if draw.textlength(trial, font=FONT) <= max_w or cur in ("", label + " "):
            cur = trial
        else:
            lines.append(cur.rstrip())
            cur = "    " + w + " "
    lines.append(cur.rstrip())
    return lines


def draw_lines(draw, x, y, lines, bold_prefixes=()):
    for line in lines:
        if any(line.startswith(p) for p in bold_prefixes):
            lab, _, rest = line.partition(" ")
            draw.text((x, y), lab, fill="black", font=FONT_B)
            draw.text((x + draw.textlength(lab + " ", font=FONT_B), y), rest, fill="black", font=FONT)
        else:
            draw.text((x, y), line, fill="black", font=FONT)
        y += LINE_H
    return y


def render_clean(psa_path, dataset_tag, out_png):
    pl = NPYECGPlotter(npy_path=psa_path, dataset=DATASET_MAP[dataset_tag], out_dir="/tmp", width=WIDTH)
    pl.amplitude_factor = AMPLITUDE_FACTOR
    img, _ = pl.plot_ecg(title="", save=False, anonymize=True, show_diagnosis=False)
    img.convert("RGB").save(out_png, dpi=(240, 240))


def compose(clean_png, out_png, prompt, ans_a, ans_b):
    ecg = Image.open(clean_png).convert("RGB")
    W = ecg.width
    col_w = (W - 2 * MARGIN - COLGAP) // 2
    sc = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    p_lines = wrap(sc, "Prompt:", prompt, W - 2 * MARGIN)
    a_lines = ["A:"] + wrap(sc, "", ans_a, col_w)
    b_lines = ["B:"] + wrap(sc, "", ans_b, col_w)
    header_h = PAD * 2 + LINE_H * (len(p_lines) + 1 + max(len(a_lines), len(b_lines)))
    canvas = Image.new("RGB", (W, header_h + ecg.height), "white")
    d = ImageDraw.Draw(canvas)
    y = draw_lines(d, MARGIN, PAD, p_lines, bold_prefixes=("Prompt:",)) + LINE_H
    draw_lines(d, MARGIN, y, a_lines, bold_prefixes=("A:",))
    draw_lines(d, MARGIN + col_w + COLGAP, y, b_lines, bold_prefixes=("B:",))
    d.line([(MARGIN + col_w + COLGAP // 2, y - 4), (MARGIN + col_w + COLGAP // 2, header_h - 6)], fill="#cccccc", width=2)
    d.line([(0, header_h - 1), (W, header_h - 1)], fill="#999999", width=2)
    canvas.paste(ecg, (0, header_h))
    canvas.save(out_png, dpi=(240, 240))


def main():
    rng = random.Random(SEED)
    for d in (SB_DIR, CLEAN_DIR):
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)

    csv = pd.read_csv(ENHANCED_CSV, low_memory=False).reset_index(drop=True)
    pq = pd.read_parquet(TEST_PARQUET, columns=["waveform_name", "waveform_path_psa", "dataset"])
    assert (csv["json_key"].values == pq["waveform_name"].values).all()
    csv["waveform_path_psa"] = pq["waveform_path_psa"].values
    csv["dataset"] = pq["dataset"].values

    # EXCLUDE every ECG used by the single-report study -> guarantees no overlap
    used = set(pd.read_csv(SINGLE_KEY)["waveform_name"].astype(str))
    print(f"excluding {len(used)} single-study ECGs from the A/B draw")

    manifest, key = [], []
    n = 0
    for cat in CATEGORIES:
        pool = csv[(csv["prompt_category"] == cat)
                   & (~csv["json_key"].astype(str).isin(used))
                   & csv["ground_truth"].notna() & csv["generation"].notna()
                   & (csv["ground_truth"].astype(str).str.strip() != "")
                   & (csv["generation"].astype(str).str.strip() != "")]
        # distinct waveforms within the category sample
        pool = pool.drop_duplicates(subset="json_key")
        take = min(PER_CATEGORY, len(pool))
        idxs = rng.sample(list(pool.index), take)
        for idx in idxs:
            r = csv.loc[idx]
            n += 1
            base = f"cmp{n:03d}_{cat}"
            wname = str(r["json_key"])
            used.add(wname)  # also keep the A/B draw internally unique
            clean = os.path.join(CLEAN_DIR, f"{base}.png")
            render_clean(str(r["waveform_path_psa"]), str(r["dataset"]), clean)
            gen, gt = str(r["generation"]).strip(), str(r["ground_truth"]).strip()
            model_is_a = rng.random() < 0.5          # shuffle AI vs GT into A/B
            ans_a, ans_b = (gen, gt) if model_is_a else (gt, gen)
            out_png = os.path.join(SB_DIR, f"{base}.png")
            compose(clean, out_png, str(r["prompt"]).strip(), ans_a, ans_b)
            manifest.append({"external_id": base, "row_data": f"images_sidebyside/{base}.png",
                             "prompt_category": cat, "dataset": r["dataset"], "prompt": str(r["prompt"]).strip()})
            key.append({"base_id": base, "image_file": f"{base}.png", "prompt_category": cat,
                        "dataset": r["dataset"], "waveform_name": wname,
                        "A_source": "e4d_generation" if model_is_a else "ground_truth",
                        "B_source": "ground_truth" if model_is_a else "e4d_generation",
                        "A_text": ans_a, "B_text": ans_b})
        print(f"[{cat}] sampled {take} (non-overlapping pool {len(pool)})")

    pd.DataFrame(manifest).to_csv(os.path.join(OUT_DIR, "labelbox_manifest_sidebyside.csv"), index=False)
    kdf = pd.DataFrame(key)
    kdf.to_csv(os.path.join(OUT_DIR, "answer_key_sidebyside.csv"), index=False)
    # sanity: no overlap with single study + balanced shuffle
    single_w = set(pd.read_csv(SINGLE_KEY)["waveform_name"].astype(str))
    overlap = single_w & set(kdf["waveform_name"].astype(str))
    print(f"\nA/B cases: {len(kdf)}  overlap with single study: {len(overlap)}")
    print("A_source balance:", kdf["A_source"].value_counts().to_dict())


if __name__ == "__main__":
    main()
