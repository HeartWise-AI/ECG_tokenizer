#!/usr/bin/env python3
"""
Add Brugada + Right-superior-axis examples (the 2 diagnoses absent from the eval
pool) to BOTH reader studies, using freshly-run e4d inference as the model answer
and translated_diagnosis as the reference. 2 Brugada + 2 RSA per study, disjoint.
Appends to the manifests/keys and writes the new global_keys for the Labelbox step.
"""
import json
import os
import random
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.augment_coverage_build import clean, header_single, compose_ab  # noqa: E402

OUT = "/volume/ECG_tokenizer/analysis/labelbox_blind_ab_e4d"
TMP = "/tmp/brsa_clean"
META = "/volume/DeepECG_Preprocess/output/ECG_ad20241231_metadata.v1.6._with_translation_ROXs42Bb.cleaned.parquet"
INF = f"{OUT}/brugada_rsa_inference/e4d_brugada_rsa.csv"
QA = "/volume/ECG_tokenizer/output/brugada_rsa_qa_v1.parquet"
N_PER = 2  # examples per diagnosis per study
SEED = 20260619


def main():
    rng = random.Random(SEED); os.makedirs(TMP, exist_ok=True)
    qa = pd.read_parquet(QA)
    inf = pd.read_csv(INF)[["waveform_name", "generation"]]
    meta = pd.read_parquet(META, columns=["npy_path", "translated_diagnosis"])
    d = qa.merge(inf, on="waveform_name", how="left").merge(meta, on="npy_path", how="left")
    d = d[d["generation"].notna() & d["translated_diagnosis"].notna()].copy()
    d["dataset"] = "mhi"

    picks = {}
    used = set()
    for dx, col in [("brg", "Brugada"), ("rsa", "Right superior axis")]:
        pool = d[(d[col] == 1) & (~d["waveform_name"].isin(used))]
        sel = pool.sample(n=min(2 * N_PER, len(pool)), random_state=SEED)
        picks[dx] = sel
        used.update(sel["waveform_name"])

    man_s = pd.read_csv(f"{OUT}/labelbox_manifest.csv"); key_s = pd.read_csv(f"{OUT}/answer_key.csv")
    man_a = pd.read_csv(f"{OUT}/labelbox_manifest_sidebyside.csv"); key_a = pd.read_csv(f"{OUT}/answer_key_sidebyside.csv")
    new = {"single": [], "ab": []}

    for dx, sel in picks.items():
        rows = list(sel.itertuples())
        half = len(rows) // 2
        for study, chunk in [("single", rows[:half]), ("ab", rows[half:])]:
            for j, r in enumerate(chunk, 1):
                base = f"{study[:3]}{dx}{j}_interpretation"
                cln = f"{TMP}/{base}.png"
                clean(str(r.waveform_path_psa), "mhi", cln)
                gen = str(r.generation).strip(); gt = str(r.translated_diagnosis).strip(); pr = str(r.prompt).strip()
                if study == "single":
                    for copy, ans, src in [("A", gen, "e4d_generation"), ("B", gt, "ground_truth")]:
                        op = f"{OUT}/images/{base}_{copy}.png"; header_single(cln, op, pr, ans)
                        man_s.loc[len(man_s)] = {"external_id": f"{base}_{copy}", "row_data": f"images/{base}_{copy}.png",
                                                 "prompt_category": "interpretation", "dataset": "mhi", "copy": copy,
                                                 "answer_source": src, "prompt": pr, "answer": ans}
                    key_s.loc[len(key_s)] = {"base_id": base, "prompt_category": "interpretation", "dataset": "mhi",
                                             "waveform_name": r.waveform_name, "prompt": pr,
                                             "image_A_generation": f"images/{base}_A.png", "image_B_ground_truth": f"images/{base}_B.png",
                                             "e4d_generation": gen, "ground_truth": gt, "overall_score": "",
                                             "waveform_path_psa": r.waveform_path_psa}
                    new["single"] += [f"{base}_A", f"{base}_B"]
                else:
                    a_is_model = rng.random() < 0.5
                    a, b = (gen, gt) if a_is_model else (gt, gen)
                    op = f"{OUT}/images_sidebyside/{base}.png"; compose_ab(cln, op, pr, a, b)
                    man_a.loc[len(man_a)] = {"external_id": base, "row_data": f"images_sidebyside/{base}.png",
                                             "prompt_category": "interpretation", "dataset": "mhi", "prompt": pr}
                    key_a.loc[len(key_a)] = {"base_id": base, "image_file": f"{base}.png", "prompt_category": "interpretation",
                                             "dataset": "mhi", "waveform_name": r.waveform_name,
                                             "A_source": "e4d_generation" if a_is_model else "ground_truth",
                                             "B_source": "ground_truth" if a_is_model else "e4d_generation", "A_text": a, "B_text": b}
                    new["ab"].append(base)

    man_s.to_csv(f"{OUT}/labelbox_manifest.csv", index=False); key_s.to_csv(f"{OUT}/answer_key.csv", index=False)
    man_a.to_csv(f"{OUT}/labelbox_manifest_sidebyside.csv", index=False); key_a.to_csv(f"{OUT}/answer_key_sidebyside.csv", index=False)
    json.dump(new, open(f"{OUT}/_brsa_new_keys.json", "w"))
    print("single new images:", len(new["single"]), "| ab new cases:", len(new["ab"]))


if __name__ == "__main__":
    main()
