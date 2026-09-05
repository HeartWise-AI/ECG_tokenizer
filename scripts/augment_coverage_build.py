#!/usr/bin/env python3
"""
Augment both reader studies so each of the 77 ECG_PATTERNS diagnoses has >=2
examples (where the test pool allows). Uses the disjoint plan in _augment_plan.json
(json_keys to add per study, non-overlapping). For each added ECG it uses that ECG's
'interpretation' eval row, renders the ECG, builds the study image(s), and appends to
the existing manifests/keys. New images go into images/ (single _A/_B) and
images_sidebyside/ (A/B). Prints the new global_keys per study for the Labelbox step.
"""
import json
import os
import random
import sys
import warnings

import matplotlib
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

warnings.filterwarnings("ignore")
matplotlib.use("Agg")
sys.path.insert(0, "/volume/DeepECG_Preprocess")
from ecg_plotter.core import NPYECGPlotter  # noqa: E402

ENHANCED = "/volume/LLM_JUDGE/output/e4dw86nh_rerun_results_enhanced.csv"
PARQUET = "/volume/ECG_tokenizer/output/combined_test_qa_m25k_h25k.parquet"
OUT = "/volume/ECG_tokenizer/analysis/labelbox_blind_ab_e4d"
TMP = "/tmp/aug_clean"
AMP, W, SEED = 1200, 1400, 20260619
DS = {"mimic": "MIMICIV", "mhi": "MHI"}
FD = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf")
F = ImageFont.truetype(os.path.join(FD, "DejaVuSans.ttf"), 20)
FB = ImageFont.truetype(os.path.join(FD, "DejaVuSans-Bold.ttf"), 20)
LH, PAD, MG, GAP = 27, 16, 16, 28


def wrap(d, lab, t, mw):
    out, cur = [], (lab + " " if lab else "")
    for w in str(t).split():
        tr = cur + w + " "
        if d.textlength(tr, font=F) <= mw or cur in ("", lab + " "):
            cur = tr
        else:
            out.append(cur.rstrip()); cur = "    " + w + " "
    out.append(cur.rstrip()); return out


def dl(d, x, y, lines, bold=()):
    for ln in lines:
        if any(ln.startswith(p) for p in bold):
            lab, _, rest = ln.partition(" ")
            d.text((x, y), lab, fill="black", font=FB)
            d.text((x + d.textlength(lab + " ", font=FB), y), rest, fill="black", font=F)
        else:
            d.text((x, y), ln, fill="black", font=F)
        y += LH
    return y


def clean(psa, ds, out):
    pl = NPYECGPlotter(npy_path=psa, dataset=DS[ds], out_dir="/tmp", width=W)
    pl.amplitude_factor = AMP
    img, _ = pl.plot_ecg(title="", save=False, anonymize=True, show_diagnosis=False)
    img.convert("RGB").save(out, dpi=(240, 240))


def header_single(cln, out, prompt, answer):
    ecg = Image.open(cln).convert("RGB"); Wd = ecg.width; mw = Wd - 2 * MG
    sc = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    lines = wrap(sc, "Prompt:", prompt, mw) + [""] + wrap(sc, "Answer:", answer, mw)
    h = PAD * 2 + LH * len(lines)
    c = Image.new("RGB", (Wd, h + ecg.height), "white"); d = ImageDraw.Draw(c)
    dl(d, MG, PAD, lines, bold=("Prompt:", "Answer:"))
    d.line([(0, h - 1), (Wd, h - 1)], fill="#999999", width=2); c.paste(ecg, (0, h)); c.save(out, dpi=(240, 240))


def compose_ab(cln, out, prompt, a, b):
    ecg = Image.open(cln).convert("RGB"); Wd = ecg.width; cw = (Wd - 2 * MG - GAP) // 2
    sc = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    pl = wrap(sc, "Prompt:", prompt, Wd - 2 * MG); al = ["A:"] + wrap(sc, "", a, cw); bl = ["B:"] + wrap(sc, "", b, cw)
    h = PAD * 2 + LH * (len(pl) + 1 + max(len(al), len(bl)))
    c = Image.new("RGB", (Wd, h + ecg.height), "white"); d = ImageDraw.Draw(c)
    y = dl(d, MG, PAD, pl, bold=("Prompt:",)) + LH
    dl(d, MG, y, al, bold=("A:",)); dl(d, MG + cw + GAP, y, bl, bold=("B:",))
    d.line([(MG + cw + GAP // 2, y - 4), (MG + cw + GAP // 2, h - 6)], fill="#cccccc", width=2)
    d.line([(0, h - 1), (Wd, h - 1)], fill="#999999", width=2); c.paste(ecg, (0, h)); c.save(out, dpi=(240, 240))


def main():
    rng = random.Random(SEED); os.makedirs(TMP, exist_ok=True)
    plan = json.load(open(f"{OUT}/_augment_plan.json"))
    csv = pd.read_csv(ENHANCED, low_memory=False).reset_index(drop=True)
    pq = pd.read_parquet(PARQUET, columns=["waveform_name", "waveform_path_psa", "dataset"])
    csv["waveform_path_psa"] = pq["waveform_path_psa"].values
    csv["dataset"] = pq["dataset"].values
    # one usable eval row per ECG: prefer interpretation
    cand = csv[csv["prompt_category"] == "interpretation"].drop_duplicates("json_key").set_index("json_key")

    man_s = pd.read_csv(f"{OUT}/labelbox_manifest.csv"); key_s = pd.read_csv(f"{OUT}/answer_key.csv")
    man_a = pd.read_csv(f"{OUT}/labelbox_manifest_sidebyside.csv"); key_a = pd.read_csv(f"{OUT}/answer_key_sidebyside.csv")
    new = {"single": [], "ab": []}

    for i, wk in enumerate(plan["single"], 1):
        if wk not in cand.index:
            print("skip single", wk); continue
        r = cand.loc[wk]; base = f"sglaug{i:03d}_interpretation"
        cln = f"{TMP}/{base}.png"; clean(str(r.waveform_path_psa), str(r.dataset), cln)
        gen, gt, pr = str(r.generation).strip(), str(r.ground_truth).strip(), str(r.prompt).strip()
        for copy, ans, src in [("A", gen, "e4d_generation"), ("B", gt, "ground_truth")]:
            op = f"{OUT}/images/{base}_{copy}.png"; header_single(cln, op, pr, ans)
            man_s.loc[len(man_s)] = {"external_id": f"{base}_{copy}", "row_data": f"images/{base}_{copy}.png",
                                     "prompt_category": "interpretation", "dataset": r.dataset, "copy": copy,
                                     "answer_source": src, "prompt": pr, "answer": ans}
        key_s.loc[len(key_s)] = {"base_id": base, "prompt_category": "interpretation", "dataset": r.dataset,
                                 "waveform_name": wk, "prompt": pr, "image_A_generation": f"images/{base}_A.png",
                                 "image_B_ground_truth": f"images/{base}_B.png", "e4d_generation": gen,
                                 "ground_truth": gt, "overall_score": r.get("overall_score", ""),
                                 "waveform_path_psa": r.waveform_path_psa}
        new["single"] += [f"{base}_A", f"{base}_B"]

    for i, wk in enumerate(plan["ab"], 1):
        if wk not in cand.index:
            print("skip ab", wk); continue
        r = cand.loc[wk]; base = f"cmpaug{i:03d}_interpretation"
        cln = f"{TMP}/{base}.png"; clean(str(r.waveform_path_psa), str(r.dataset), cln)
        gen, gt, pr = str(r.generation).strip(), str(r.ground_truth).strip(), str(r.prompt).strip()
        a_is_model = rng.random() < 0.5
        a, b = (gen, gt) if a_is_model else (gt, gen)
        op = f"{OUT}/images_sidebyside/{base}.png"; compose_ab(cln, op, pr, a, b)
        man_a.loc[len(man_a)] = {"external_id": base, "row_data": f"images_sidebyside/{base}.png",
                                 "prompt_category": "interpretation", "dataset": r.dataset, "prompt": pr}
        key_a.loc[len(key_a)] = {"base_id": base, "image_file": f"{base}.png", "prompt_category": "interpretation",
                                 "dataset": r.dataset, "waveform_name": wk,
                                 "A_source": "e4d_generation" if a_is_model else "ground_truth",
                                 "B_source": "ground_truth" if a_is_model else "e4d_generation", "A_text": a, "B_text": b}
        new["ab"].append(base)

    man_s.to_csv(f"{OUT}/labelbox_manifest.csv", index=False); key_s.to_csv(f"{OUT}/answer_key.csv", index=False)
    man_a.to_csv(f"{OUT}/labelbox_manifest_sidebyside.csv", index=False); key_a.to_csv(f"{OUT}/answer_key_sidebyside.csv", index=False)
    json.dump(new, open(f"{OUT}/_augment_new_keys.json", "w"))
    print(f"single new rows: {len(new['single'])} images | ab new cases: {len(new['ab'])}")
    print(f"single manifest now {len(man_s)} | ab manifest now {len(man_a)}")


if __name__ == "__main__":
    main()
