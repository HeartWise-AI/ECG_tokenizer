"""Unit tests for the Kev-style decision mode (data/decision_dataset.py, models/decision_head.py). CPU only."""
import numpy as np
import pandas as pd
import pytest
import torch

from data.decision_dataset import ACS_SEVERITY, NOUL, endpoint_targets, make_question
from models.decision_head import PointerHead, fit_temperature, pad_options, row_ids, rps_loss, softmax_np


def test_endpoint_targets_mapping():
    row = pd.Series({"deepecho_Visually_Estimated_EF": 35.0, "echonext_shd_binary": 1.0, "afib_label_5y": True,
                     "afib_label_2y": False, "acs_condition_is_acute": 0.0, "acs_condition_severity": "No Coronary Disease"})
    t = endpoint_targets(row)
    assert t == {"lvef_le40": 1, "lvef_lt50": 1, "lvef_bins": 1, "shd": 1, "afib_5y": 1, "afib_horizon": 1,
                 "acs_acute": 0, "acs_severity": 0}
    assert endpoint_targets(pd.Series({"deepecho_Visually_Estimated_EF": 60.0}))["lvef_bins"] == 3
    assert endpoint_targets(pd.Series({"deepecho_Visually_Estimated_EF": 61.0}))["lvef_bins"] == 4
    empty = pd.Series({c: np.nan for c in ["deepecho_Visually_Estimated_EF", "echonext_shd_binary", "acs_condition_is_acute"]})
    assert endpoint_targets(empty) == {}


@pytest.mark.parametrize("qid,lab", [("pat:Afib", 1), ("acs_severity", 5), ("lvef_bins", 3), ("shd", 0)])
def test_make_question_permutation_keeps_label(qid, lab):
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = make_question(qid, lab, rng)
        assert q.perm[q.label] == lab                      # displayed label maps back to the canonical label
        if q.qtype == "score":
            assert q.perm == list(range(len(q.options)))   # ordinal levels are never shuffled
    fixed = make_question(qid, lab, None)
    assert fixed.perm == list(range(len(fixed.options))) and fixed.label == lab


def test_row_ids_boundaries():
    tok = pytest.importorskip("transformers").AutoTokenizer.from_pretrained("google/medgemma-4b-it")
    ids, opt_idx, decide = row_ids(tok, "Does this ECG show Afib?", NOUL)
    assert decide == len(ids) - 1 and len(opt_idx) == 2 and opt_idx[0] < opt_idx[1] < decide
    assert tok.convert_tokens_to_ids("<start_of_image>") in ids
    for oi, opt in zip(opt_idx, NOUL):   # the option index is the LAST token of the line "X. {opt}"
        assert tok.decode(ids[: oi + 1]).endswith(opt) and not tok.decode(ids[: oi]).endswith(opt)
    ids7, oi7, _ = row_ids(tok, "What is the coronary disease status?", ACS_SEVERITY)
    assert len(oi7) == 7
    for oi, opt in zip(oi7, ACS_SEVERITY):
        assert tok.decode(ids7[: oi + 1]).endswith(opt) and not tok.decode(ids7[: oi]).endswith(opt)


def test_pointer_head_masking_and_standardisation():
    torch.manual_seed(0)
    head = PointerHead(16, dp=8)
    hd, ho = torch.randn(3, 16) * 100, torch.randn(3, 4, 16) * 100
    head.set_input_stats(hd, ho.reshape(-1, 16))
    opts, mask = pad_options([ho[0, :2], ho[1, :4], ho[2, :3]])
    z = head(hd, opts, mask)
    p = torch.softmax(z, -1)
    assert torch.allclose(p[0, 2:], torch.zeros(2)) and torch.allclose(p.sum(-1), torch.ones(3))
    assert torch.isfinite(z[mask]).all() and z[mask].abs().max() < 1e3   # standardised inputs -> sane logits


def test_rps_zero_for_perfect_and_temperature_keeps_argmax():
    z = torch.tensor([[-50.0, 50.0, -50.0]]); m = torch.ones(1, 3, dtype=torch.bool)
    assert rps_loss(z, torch.tensor([1]), m).item() < 1e-6
    assert rps_loss(z, torch.tensor([0]), m).item() > 0.4
    logits = [np.array([2.0, 0.0]), np.array([0.0, 3.0]), np.array([1.0, 0.5])]
    T = fit_temperature(logits, [0, 1, 1])
    assert all(softmax_np(l, T).argmax() == l.argmax() for l in logits)
