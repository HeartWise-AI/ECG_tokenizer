#!/usr/bin/env python3
"""
Build (and optionally create) the DeepECG-Tok COMPARATIVE reader-study ontology in
Labelbox. This is the side-by-side A/B design (AMIE-style): each data row shows the
ECG + TWO reports (Report 1 / Report 2, randomized & blinded). The reader expresses a
forced-choice preference AND rates each report on its own ordinal quality + flags.

Companion to labelbox_ontology_single.py (independent-rating design). Use whichever
matches the image layout (side-by-side cases here; separate _A/_B images there).

Usage:
  python scripts/labelbox_ontology_compare.py            # print/validate only
  python scripts/labelbox_ontology_compare.py --create   # create (needs LABELBOX_API_KEY)
"""
import argparse
import os

import labelbox as lb
from labelbox import Classification, OntologyBuilder, Option

LIKERT4 = {
    "correct": ("Clinical correctness", ["1 - major errors", "2", "3", "4 - fully correct"]),
    "complete": ("Completeness (omissions of significant findings)",
                 ["1 - major omissions", "2", "3", "4 - complete"]),
    "clarity": ("Clarity & conciseness", ["1 - poor", "2", "3", "4 - excellent"]),
}
NUMERIC = {
    "hr": "heart rate within margin? (AAMI EC13: +/-10% or +/-5 bpm)",
    "pr": "PR within margin? (IEC 60601-2-25: +/-10 ms)",
    "qrs": "QRS within margin? (IEC 60601-2-25: +/-6 ms)",
    "qt": "QT/QTc within margin? (IEC 60601-2-25: +/-12 ms)",
}
ERR_TYPES = ["False finding", "Missed finding", "Wrong measurement", "Overinterpretation"]


def radio(name, instr, opts, nested=None):
    options = [Option(value=o, options=(nested or {}).get(o, [])) for o in opts] \
        if nested else [Option(value=o) for o in opts]
    return Classification(class_type=Classification.Type.RADIO, name=name,
                          instructions=instr, options=options)


def checklist(name, instr, opts):
    return Classification(class_type=Classification.Type.CHECKLIST, name=name,
                          instructions=instr, options=[Option(value=o) for o in opts])


def report_block(prefix):
    """Per-report items, prefixed r1_/r2_ (Report 1 / Report 2)."""
    label = "A" if prefix == "r1" else "B"
    items = [radio(f"{prefix}_{k}", f"{label}: {instr}", opts)
             for k, (instr, opts) in LIKERT4.items()]
    err_nested = {"Yes": [
        checklist(f"{prefix}_err_type", f"{label}: classify each error", ERR_TYPES),
        radio(f"{prefix}_err_harm", f"{label}: harm of most severe error",
              ["None", "Minor (insignificant)", "Significant (major)"]),
    ]}
    items.append(radio(f"{prefix}_err_present",
                       f"{label}: clinically significant error or hallucination?",
                       ["Yes", "No"], nested=err_nested))
    items.append(radio(f"{prefix}_dx_correct",
        f"{label}: is the primary diagnosis correct vs the reference? "
        "The primary diagnosis is the MOST pathological finding "
        "(e.g. heart attack, chamber enlargement, or arrhythmia).",
        ["Correct", "Incorrect", "Indeterminate"]))
    return items


def build_ontology():
    b = OntologyBuilder()
    # forced-choice preference (case level)
    b.add_classification(radio("pref_overall",
        "Which answer (A or B) is the more accurate and clinically useful overall ECG interpretation?",
        ["A", "B", "Both equal (tie)"]))
    b.add_classification(radio("pref_confidence", "Confidence in that preference",
                               ["Low", "Moderate", "High"]))
    # per-report blocks
    for prefix in ("r1", "r2"):
        for c in report_block(prefix):
            b.add_classification(c)
    # adjudication + notes
    b.add_classification(radio("adjudicate",
        "Does either answer appear correct where it disagrees with the other / the reference?",
        ["No", "Yes - A", "Yes - B", "Unsure"]))
    b.add_classification(Classification(class_type=Classification.Type.TEXT,
        name="reader_notes", instructions="Free-text rationale (optional)"))
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--create", action="store_true")
    ap.add_argument("--name", default="DeepECG-Tok comparative A/B (forced-choice) v1")
    args = ap.parse_args()
    ob = build_ontology()
    print(f"Built ontology '{args.name}' with {len(ob.classifications)} top-level classifications:")
    for c in ob.classifications:
        print(f"  - {c.name} ({c.class_type.value})")
    if args.create:
        try:
            from dotenv import load_dotenv
            load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))
        except ImportError:
            pass
        api_key = os.environ.get("LABELBOX_API_KEY") or os.environ.get("LB_API_KEY")
        if not api_key:
            raise SystemExit("Set LABELBOX_API_KEY (e.g. in .env) to create the ontology.")
        client = lb.Client(api_key=api_key)
        ontology = client.create_ontology(
            name=args.name, normalized=ob.asdict(), media_type=lb.MediaType.Image)
        print(f"Created ontology: {ontology.uid}")


if __name__ == "__main__":
    main()
