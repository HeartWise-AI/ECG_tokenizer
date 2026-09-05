#!/usr/bin/env python3
"""
Build the SIDE-BY-SIDE comparative annotation set for the e4d reader study.

Reuses the exact 207 ECG cases from the single-report build (reads answer_key.csv
and images_clean/ produced by build_labelbox_pairs_e4d.py), and composes ONE image
per case = the 12-lead ECG + TWO reports side by side (Report 1 / Report 2), order
randomized & blinded. Pairs with the comparative ontology (forced-choice preference).

Outputs (under OUT_DIR):
  images_sidebyside/<base_id>.png
  labelbox_manifest_sidebyside.csv   one row per case (image + prompt + category)
  answer_key_sidebyside.csv          report1/report2 -> model/reference mapping (hidden)
"""
import os
import random

import matplotlib
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = "/volume/ECG_tokenizer/analysis/labelbox_blind_ab_e4d"
KEY_CSV = os.path.join(OUT_DIR, "answer_key.csv")
CLEAN_DIR = os.path.join(OUT_DIR, "images_clean")
SB_DIR = os.path.join(OUT_DIR, "images_sidebyside")
SEED = 20260615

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


def compose(clean_png, out_png, prompt, rep1, rep2):
    ecg = Image.open(clean_png).convert("RGB")
    W = ecg.width
    col_w = (W - 2 * MARGIN - COLGAP) // 2
    scratch = ImageDraw.Draw(Image.new("RGB", (10, 10)))

    prompt_lines = wrap(scratch, "Prompt:", prompt, W - 2 * MARGIN)
    r1_lines = ["Report 1:"] + wrap(scratch, "", rep1, col_w)
    r2_lines = ["Report 2:"] + wrap(scratch, "", rep2, col_w)

    header_h = PAD * 2 + LINE_H * (len(prompt_lines) + 1 + max(len(r1_lines), len(r2_lines)))
    canvas = Image.new("RGB", (W, header_h + ecg.height), "white")
    draw = ImageDraw.Draw(canvas)

    y = PAD
    y = draw_lines(draw, MARGIN, y, prompt_lines, bold_prefixes=("Prompt:",))
    y += LINE_H  # spacer row
    col_top = y
    draw_lines(draw, MARGIN, col_top, r1_lines, bold_prefixes=("Report 1:",))
    draw_lines(draw, MARGIN + col_w + COLGAP, col_top, r2_lines, bold_prefixes=("Report 2:",))
    # column divider + header separator
    draw.line([(MARGIN + col_w + COLGAP // 2, col_top - 4), (MARGIN + col_w + COLGAP // 2, header_h - 6)],
              fill="#cccccc", width=2)
    draw.line([(0, header_h - 1), (W, header_h - 1)], fill="#999999", width=2)
    canvas.paste(ecg, (0, header_h))
    canvas.save(out_png, dpi=(240, 240))


def main():
    rng = random.Random(SEED)
    os.makedirs(SB_DIR, exist_ok=True)
    key = pd.read_csv(KEY_CSV)

    manifest, sb_key = [], []
    for _, r in key.iterrows():
        base = r["base_id"]
        clean = os.path.join(CLEAN_DIR, f"{base}.png")
        if not os.path.exists(clean):
            print(f"[WARN] missing clean ECG for {base}; run build_labelbox_pairs_e4d.py first")
            continue
        gen, gt = str(r["e4d_generation"]).strip(), str(r["ground_truth"]).strip()
        # randomize which side is the model
        model_is_r1 = rng.random() < 0.5
        rep1, rep2 = (gen, gt) if model_is_r1 else (gt, gen)
        out_png = os.path.join(SB_DIR, f"{base}.png")
        compose(clean, out_png, str(r["prompt"]).strip(), rep1, rep2)

        manifest.append({
            "external_id": base,
            "row_data": f"images_sidebyside/{base}.png",
            "prompt_category": r["prompt_category"],
            "dataset": r["dataset"],
            "prompt": str(r["prompt"]).strip(),
        })
        sb_key.append({
            "base_id": base,
            "prompt_category": r["prompt_category"],
            "dataset": r["dataset"],
            "report1_source": "e4d_generation" if model_is_r1 else "ground_truth",
            "report2_source": "ground_truth" if model_is_r1 else "e4d_generation",
            "report1_text": rep1,
            "report2_text": rep2,
            "waveform_name": r["waveform_name"],
        })
    pd.DataFrame(manifest).to_csv(os.path.join(OUT_DIR, "labelbox_manifest_sidebyside.csv"), index=False)
    pd.DataFrame(sb_key).to_csv(os.path.join(OUT_DIR, "answer_key_sidebyside.csv"), index=False)
    print(f"Side-by-side cases: {len(manifest)}  -> {SB_DIR}")


if __name__ == "__main__":
    main()
