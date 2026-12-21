# Diagnosis before the sweep: where DeepECG-Tok loses on DeepECG-Bench

Written 2026-12-21 (ET). Executed on this server from the internal inference package
(`/media/data1/datasets/DeepECG-Bench/inference`, published reference model = run `e4dw86nh`) and the released
answer key (`physionet_1.0.0/qa_pairs.parquet`). Aggregates only; no row was printed. Everything here is
descriptive: nothing was fitted, tuned or selected on the benchmark. Scripts: `diagnosis_scripts/diag1-4.py`
(run with the DeepECG-Bench environment).

## 1. The text says much less than a classifier on the same tokenizer knows

Same 25,000 ECGs, same answer key (the label lists of the JSON interpretation question), 53 labels with at least
20 positive ECGs, label spelling ignored:

| Readout | macro-F1 | micro-F1 | macro AUROC |
|---|---|---|---|
| DeepECG-Tok LLM, JSON text | 0.28 | 0.69 | not applicable |
| Classifier on the same frozen tokenizer (EfficientNet probe, threshold 0.5) | 0.54 | 0.84 | 0.96 |
| DeepECG-SL classifier (threshold 0.5) | 0.66 | 0.88 | 0.98 |
| Linear probe on the same tokenizer (threshold 0.5) | 0.09 | 0.62 | 0.77 |

The classifier on the same tokenizer beats the LLM text by more than 0.2 F1 on 34 of 53 labels; the LLM is better
on none. Largest gaps: premature atrial complex (0.02 vs 0.70), regularly irregular rhythm (0.03 vs 0.69),
premature ventricular complex (0.17 vs 0.78), acute pericarditis (0.01 vs 0.57), atrial paced (0.19 vs 0.59),
anterior Q wave (0.14 vs 0.54), first-degree AV block (0.39 vs 0.78).

Recall by label frequency (LLM text, spelling ignored): 0.72 for the 10 labels with more than 2,000 positives, 0.31
for 500 to 2,000, 0.18 for 100 to 500, 0.06 for 20 to 100. The model mostly writes the common findings.
Consistent with the August finding that zeroing the ECG removes only 0.25 of the 0.66 judge score.

Consequence: the information is in the tokenizer (non-linear probe), it is not linearly readable (linear probe 0.77),
and the bridge + LLM do not read it. The first lever is the readout path, not the tokenizer and not the LLM size.

## 2. A spelling mismatch costs points that are not model errors

The reference model was trained on an answer key that spells localized findings `Q wave_inferior_II_III_aVF`
(checked in `combined_train_qa_m5000k_h5000k_weighted.parquet` and `combined_test_qa_m25k_h25k.parquet`); the
benchmark key (`deepecg_bench.qagen`) spells them `Q wave (inferior - II, III, aVF)`. The benchmark scorer matches
names exactly, so every localized Q-wave, ST-elevation and ST-depression label, `Atrial tachycardia (>= 100 BPM)`
and `2nd degree AV block - mobitz 1/2` score zero.

| JSON label score | exact names (as published) | punctuation-insensitive |
|---|---|---|
| micro-F1, all labels | 0.645 | 0.686 |
| macro-F1 (53 labels) | 0.214 | 0.283 |
| infarct / ischemia labels, F1 | 0.016 | 0.255 |

49 label strings the model writes exist in no reference answer; they account for 11,674 of 34,395 false positives.
Fix: train on question-answer pairs produced by the benchmark generator on the training split (same templates and
vocabulary as the test set), and tell Rohan the scorer penalises spelling.

## 3. LVEF: a coarse, biased number

n = 5,881. Mean absolute error 7.95 EF points (always predicting the mean: 9.73), correlation 0.62, bias −3.4
points (true mean 52.0, predicted 48.7). The model writes only 12 distinct values and 5 of them make up 90% of
answers. Category agreement: true above 50% is called 41 to 50% in 36% of cases; true 31 to 40% is spread over
three categories (37% / 26% / 30%). A dedicated classifier reaches AUROC 0.94 for LVEF 40% or less against 0.85
for the text. Levers: regression-aware training or decoding of the number; a bias correction fitted on training-side
validation data would be descriptive evidence only until tested on a locked model.

## 4. AFib risk and structural heart disease: weak discrimination, wrong base rate

AFib risk: the reference answers are low 90%, moderate 3%, high 6%; the model answers high in 32% and never
moderate. It says high for 30% of true low and 52% of true high. Text AUROC 0.60 against 0.76 for the dedicated
model. Structural heart disease: prevalence 0.43, model says yes in 0.37, text AUROC 0.65 against 0.72 for the
log-probability readout of the same LLM and 0.735 for the dedicated model. Acute coronary occlusion: 52 positives
of 890; text sensitivity 0.44, log-probability readout AUROC 0.86.

## 5. Things that are not the problem

- Parsing: 371 of 25,000 JSON answers are not valid JSON (1.5%); other categories parse at 88 to 100%.
- Length: answers are as long as the references in every category (median words), so the 96-token cap is not
  what limits the published model.

## 6. Constraints found while orienting

- The benchmark (25,000 MHI test ECGs) is the locked test set. The internal sample used for selection until
  September (`eval_subset_s3000`) is drawn from the internal test parquet, whose MHI half overlaps the benchmark.
  This campaign needs a training-side validation set in benchmark format (MHI `Split == "val"`, 149,177 ECGs in
  the v1.6 label file) and must stop selecting on the test parquet.
- Checkpoints on this server: `e4dw86nh` and `2wjwbk0b` only (`/media/data1/models/ECG_Tokenizer`). The August
  champion `72g2pvq9`, its Stage-1 bridge `6aeuhpxo` and the `x1_split` tokenizer are not on this server or the NAS.
- GPUs here (2026-12-21 16:25 ET): four 48 GB cards, all busy; GPU 0 is reserved for DeepCORO.
- The repository pins torch 2.6 + cu124, which does not support these cards; the system Python (torch 2.14,
  transformers 5.17, peft 0.21) does.

## 7. Decoding settings (added after the sweep, measured with the MedGemma tokenizer; `diagnosis_scripts/diag5.py`)

The published runs decode with `no_repeat_ngram_size=5`, `repetition_penalty=1.1` and at most 96 new tokens.
Share of reference answers that contain a repeated 5-token sequence, which that setting cannot write verbatim:

| Answer key | JSON interpretation | infarct / ischemia category | classification | interpretation |
|---|---|---|---|---|
| Training spelling (internal test parquet) | 1.5% | 27.0% | 10.1% | 2.6% |
| Benchmark spelling (released key) | 22.5% | 13.0% | 4.6% | 1.2% |

Reference JSON answers longer than 96 tokens: 2.2% in the training spelling, 15.2% in the benchmark spelling.
For the published model the ban is not what limits JSON (label micro-F1 0.68 where the reference has no repeat,
0.70 where it has one), but it does block a quarter of the infarct / ischemia category answers, and it would block
a fifth of JSON answers once the model is trained on the benchmark spelling. Any retrain on the benchmark answer
format has to drop the ban and raise the JSON cap to 256 tokens.

## 8. The published model was tested on answer formats it was not trained on (`diagnosis_scripts/diag6.py`)

6,000 MHI training ECGs sampled from the training question-answer file; for each ECG and question type, the
current training answer against the answer the benchmark generator (`deepecg_bench.qagen`, seed 20261103) writes
for the same ECG. Share of identical answers:

| Question type | n | identical | median words, training / benchmark |
|---|---|---|---|
| JSON interpretation | 4,676 | 1.9% (4.6% ignoring punctuation) | 5 / 12 |
| structural heart disease | 1,180 | 0% | 9 / 6 |
| classification | 5,002 | 21.7% | 14 / 14 |
| category questions (rhythm, conduction, infarct, chamber, other) | 1,895 | 11 to 26% | similar |
| occlusion severity | 131 | 82.4% | 8 / 8 |
| interpretation | 5,563 | 96.7% | 16 / 16 |
| AFib risk, LVEF, culprit artery | 3,524 | 100% | same |

The comparison is by ECG and question type; the question wording is drawn separately in the two sets, so for
classification and category questions part of the difference is the question asked, not the answer format. For
JSON and structural heart disease the difference is the format. The benchmark rule asks 5.07 question types per
ECG against 4.25 in the training set, and the training set has four question types the benchmark does not ask
(`ecg_interval`, `localization_q_wave`, `localization_qrs_axis`, `localization_t_wave`).

Consequence: experiment 2 (train on the benchmark generator's output for training ECGs) is a format fix for JSON
and structural heart disease in addition to the label spelling, and it costs CPU minutes: 6,000 ECGs gave 30,446
pairs in 3 seconds with no generator error.
