# E7 · AFib answer vocabulary, 2026-12-31 ET

September's recovered [script](https://github.com/HeartWise-AI/ECG_tokenizer/blob/a6e0a42bb1d36183235284f765714871e1013921/scripts/afib_geval_readout.py)
suggests a missing control in E5. Its four Yes/No prompts and its choice of
tokens both differ from training. The five-year target includes moderate risk.
The 42,862 AFib answers in the training control include 27,265 low, 1,243
moderate, 14,347 high and seven unparsed. The first three templates begin with
Low, Moderate and Yes. Each is a single token.

One CPU-only screen on frozen E4 cycle 3, same weights as the locked test.
Use **only** the existing patient-disjoint MHI validation halves, one original
question per ECG. Score the first response position once. Fit logistic
calibration and Youden cutoffs on 2,482 fitting patients only, as in E5.
Apply unchanged to 2,498 selection patients (547 positives).

- Matched control uses Yes minus No logits on this original question.
- Intervention uses logsumexp(Moderate, Yes) minus Low, since the endpoint is
  AFib by five years. No paraphrase averaging. No token search.
- Compare with saved E4 and published written answers, plus the E5 results for
  context. Check initial batched logits against a single forward pass, and
  require at least 95% agreement of first-token risk class with the saved E4
  written class. Fail closed on missing rows or invalid calibration.
- Advance as a readout for future evaluation only if balanced accuracy beats
  both E4 text and the matched control by at least 0.020 with both paired
  95% intervals above zero and is at least the published text balanced accuracy.
  A nonpositive difference against E4 text means stop. Otherwise mark same.
  Report sensitivity, specificity and AUROC. Use 1,000 paired patient
  bootstraps, seed 0. This cannot change the locked benchmark or E6 criteria.
