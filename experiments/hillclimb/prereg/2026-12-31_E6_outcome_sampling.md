# E6 · Positive outcome sampling, 2026-12-31 ET

## Decision before training

The 6,000-step candidate lost 0.040 in AFib balanced accuracy versus the published
model. Its sensitivity is 0.300. Another ordinary cycle lowered occlusion sensitivity
from 0.643 to 0.557. The E5 readout did not restore either outcome. Test the first
part of idea 4 in the literature synthesis. Can showing more positive answers repair
the written answers while preserving the macro score? This is a validation screen.

The request approved continuing the campaign. For the ambiguous trade-off I chose
balanced accuracy as the primary endpoint of this screen with a macro guardrail.
The locked E4 test is separate. Its outputs must never affect E6.

## One fit and a historical matched control

- Start from E4 cycle 3, SHA256
  `c72bc8f375d9fc934204c6626a5712d638adf6c738d19841a4ccc539d65701b3`.
  Reuse the completed E4 cycle 4 control, including its seed 42, 512,000 questions,
  schedule restart, 2,000 updates, batch 4 × accumulation 64, and final epoch 1 only.
  No early selection. Stop for nonfinite loss, invalid inputs or failed completion.
- Reuse the identical cycle 4 file positions. At seed 20261231, randomly replace
  low AFib and negative occlusion answers with whole positive training rows of the
  same category from that file. Draw without replacement until exhausting each
  pool, then reshuffle it. Target 50% moderate/high AFib and 25% acute occlusion
  (round up, denominator all questions of that type). Leave unparsed answers alone.
  Structural disease is already 48% positive. No other category, prompt template,
  label, or patient split changes. Repeated rows are intentional. A gain could
  reflect memorization or a decision threshold shift, so also report AUROC.
- Score all 22,558 selection questions on 4,351 validation patients with E1 A1,
  e2_score.py, paired 1,000 patient bootstraps, seed 0. Include the published
  model and both cycles. No benchmark access. Budget about 18 h training plus
  8 h decoding on one free card among 1, 2, 3.

## Decision

Advance to independent validation only if **all** checks pass.

1. Mean written balanced accuracy across structural disease, occlusion and AFib
   improves by at least 0.010 versus both cycle 4 and cycle 3, with the lower
   paired 95% interval above zero for both comparisons.
2. Relative to cycle 3, macro item score falls by at most 0.010 and no written
   endpoint (including LVEF ≤40%) falls by more than 0.020 in balanced accuracy.
3. No non-target question type with at least 30 questions falls by more than
   0.020 in item score versus cycle 3. Report both targeted item losses separately.

Stop this recipe on harm or a nonpositive primary difference. Otherwise a missed
gate means no clear gain. No follow-on training or test is triggered by this screen.
Repeated selection makes the validation estimates optimistic.
