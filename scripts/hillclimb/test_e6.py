"""Run with the DeepECG-Bench interpreter from the repository root."""

import unittest

import numpy as np
import pandas as pd

from scripts.hillclimb.e6 import decision, resample


class OutcomeScreen(unittest.TestCase):
    def test_preserve_non_targets_and_unknown_answers(self):
        frame = pd.DataFrame(
            {
                "prompt_category": ["afib_risk"] * 6 + ["acs_severity"] * 8 + ["other"],
                "generated_answer": [
                    "Moderate risk",
                    "Low risk",
                    "Low risk",
                    "Low risk",
                    "Low risk",
                    "unknown",
                    "Yes",
                ]
                + ["No"] * 7
                + ["No"],
            }
        )
        indices = resample(frame)
        np.testing.assert_array_equal(indices, resample(frame))
        self.assertEqual(indices.tolist().count(0), 3)
        self.assertEqual(indices.tolist().count(6), 2)
        self.assertEqual(indices[[5, 14]].tolist(), [5, 14])
        self.assertEqual(
            frame.prompt_category.iloc[indices].tolist(), frame.prompt_category.tolist()
        )

    def test_no_positive_pool(self):
        with self.assertRaises(ValueError):
            resample(
                pd.DataFrame(
                    {"prompt_category": ["afib_risk"], "generated_answer": ["Low risk"]}
                )
            )

    def test_gate(self):
        pair = {
            "bal_acc": {
                "mean of shd, aco, afib_5y": [0.015, 0.001, 0.03],
                **{
                    ep: [0.01, -0.02, 0.02]
                    for ep in ("shd", "aco", "afib_5y", "lvef_le40")
                },
            },
            "macro_item": [-0.005, -0.02, 0.01],
            "item_score": {"afib_risk": [-0.04], "other": [-0.03]},
        }
        self.assertEqual(decision(pair, pair, {"other": 5}), "go")
        self.assertEqual(decision(pair, pair, {"other": 30}), "stop")
        pair["bal_acc"]["mean of shd, aco, afib_5y"][1] = 0
        self.assertEqual(decision(pair, pair, {"other": 5}), "same")
