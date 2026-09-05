#!/usr/bin/env python3
"""
Build (and optionally create) the DeepECG-Tok blinded reader-study ontology in
Labelbox. Implements ANNOTATION_ONTOLOGY.md as a SINGLE-REPORT-per-image,
independent-rating design (RCQ-style): each data row shows the ECG + ONE report
(model or reference, blinded); the reader scores it on its own. Model-vs-reference
head-to-head is derived post-hoc by pairing the two images of each ECG via the key.

Usage:
  python scripts/labelbox_ontology_deepecg.py            # print/validate ontology only
  python scripts/labelbox_ontology_deepecg.py --create   # create in Labelbox (needs LABELBOX_API_KEY)

SDK pattern mirrors /volume/DeepECG_Preprocess/1_LoadLabelbox_Annotations.ipynb.
"""
import argparse
import os
import sys

import labelbox as lb
from labelbox import Classification, OntologyBuilder, Option

# canonical 77-diagnosis list (BERT classifier set) — single source of truth
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.constants import ECG_PATTERNS  # noqa: E402

LIKERT4 = {
    "correct": ("Clinical correctness of this report",
                ["1 - major errors", "2", "3", "4 - fully correct"]),
    "complete": ("Completeness - are clinically significant findings omitted?",
                 ["1 - major omissions", "2", "3", "4 - complete"]),
    "clarity": ("Clarity & conciseness for a treating clinician",
                ["1 - poor", "2", "3", "4 - excellent"]),
}
NUMERIC = {
    "hr": "Reported heart rate within margin of the ECG? (AAMI EC13: +/-10% or +/-5 bpm)",
    "pr": "Reported PR within margin? (IEC 60601-2-25: +/-10 ms)",
    "qrs": "Reported QRS within margin? (IEC 60601-2-25: +/-6 ms)",
    "qt": "Reported QT/QTc within margin? (IEC 60601-2-25: +/-12 ms)",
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


def text(name, instr):
    return Classification(class_type=Classification.Type.TEXT, name=name, instructions=instr)


def build_ontology():
    """Single-report ontology: read the ECG, rate THIS report."""
    b = OntologyBuilder()

    # ordinal quality (1-4)
    for key, (instr, opts) in LIKERT4.items():
        b.add_classification(radio(key, instr, opts))

    # Mayo-style overall grade
    b.add_classification(radio("accgrade",
        "Overall, this interpretation is (Mayo schema)",
        ["Ideal", "Acceptable", "Unacceptable"]))

    # clinically significant error / hallucination -> nested type + harm
    err_nested = {"Yes": [
        checklist("err_type", "Classify each error", ERR_TYPES),
        radio("err_harm", "Clinical harm of the most severe error",
              ["None", "Minor (insignificant)", "Significant (major)"]),
    ]}
    b.add_classification(radio("err_present",
        "Contains a clinically significant error or hallucinated finding?",
        ["Yes", "No"], nested=err_nested))

    # missing findings: yes/no gate -> pick which (77) + free text
    b.add_classification(radio("missing_present",
        "Is any finding PRESENT on the ECG missing from this report (omission)?",
        ["Yes", "No"], nested={"Yes": [
            checklist("missing_dx", "If missing, select what is missing", ECG_PATTERNS),
            text("missing_other", "Other missing finding(s) not in the list (free text)"),
        ]}))
    # additional diagnoses that shouldn't be there (hallucinated): yes/no gate -> pick which (77)
    b.add_classification(radio("additional_present",
        "Is the report adding additional diagnoses that shouldn't be there?",
        ["Yes", "No"], nested={"Yes": [
            checklist("additional_dx", "Select the additional diagnoses that shouldn't be there", ECG_PATTERNS),
            text("additional_other", "Other additional finding(s) not in the list (free text)"),
        ]}))

    b.add_classification(Classification(class_type=Classification.Type.TEXT,
        name="reader_notes", instructions="Free-text rationale (optional)"))
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--create", action="store_true", help="create the ontology in Labelbox")
    ap.add_argument("--name", default="DeepECG-Tok single-report (independent rating) v1")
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
