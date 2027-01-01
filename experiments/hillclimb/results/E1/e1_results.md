# E1 results: decoding and readout on the frozen published model

Evaluation set: 4,351 ECGs (one per patient), 22,558 questions. 95% intervals: patient-level bootstrap, 1000 replicates. Differences are paired, against A0 (published decoding).

## Item score by question type

| Question type | n | A0 | A1 | A1 minus A0 |
|---|---|---|---|---|
| acs_severity | 851 | 0.952 | 0.952 | 0.000 (0.000 to 0.000) |
| afib_risk | 2,498 | 0.683 | 0.683 | 0.000 (0.000 to 0.000) |
| category_chamber_enlargement | 185 | 0.858 | 0.858 | 0.000 (0.000 to 0.000) |
| category_conduction | 506 | 0.529 | 0.530 | 0.001 (-0.001 to 0.005) |
| category_infarct_ischemia | 297 | 0.468 | 0.476 | 0.008 (-0.003 to 0.019) |
| category_other | 1,712 | 0.788 | 0.789 | 0.001 (0.000 to 0.002) |
| category_pericarditis | 5 | 1.000 | 1.000 | 0.000 (0.000 to 0.000) |
| category_rhythm | 1,646 | 0.904 | 0.905 | 0.001 (-0.000 to 0.003) |
| classification | 4,351 | 0.729 | 0.729 | 0.000 (0.000 to 0.000) |
| culprit_artery | 68 | 0.588 | 0.588 | 0.000 (0.000 to 0.000) |
| interpretation | 4,351 | 0.802 | 0.807 | 0.005 (0.003 to 0.006) |
| json_interpretation | 4,351 | 0.688 | 0.710 | 0.022 (0.020 to 0.025) |
| lvef | 721 | 0.616 | 0.656 | 0.040 (0.021 to 0.061) |
| structural_heart_disease | 1,016 | 0.679 | 0.679 | 0.000 (0.000 to 0.000) |
| **macro over question types (n >= 30)** | | 0.714 | 0.720 | 0.006 (0.004 to 0.008) |

## JSON interpretation labels

| Arm | parsed | label micro-F1 | label macro-F1 (labels with >= 20 reference ECGs) |
|---|---|---|---|
| A0 | 0.987 | 0.655 | 0.251 (42 labels) |
| A1 | 1.000 | 0.676 | 0.291 (42 labels) |

## LVEF

| Arm | n | answers with a number | mean absolute error, points | minus A0 | within 5 points | LVEF <= 40%: AUROC of the number |
|---|---|---|---|---|---|---|
| A0 | 721 | 1.000 | 7.34 |  | 0.537 | 0.856 |
| A1 | 721 | 1.000 | 6.85 | -0.49 (-0.67 to -0.34) | 0.581 | 0.868 |
| A2 | 721 | 1.000 | 6.90 | -0.44 (-0.81 to -0.11) | 0.467 | 0.892 |
| A3 | 721 | 1.000 | 6.54 | -0.80 (-1.20 to -0.43) | 0.533 | 0.868 |

## Outcome questions (Yes/No)

| Endpoint | n (positives) | Readout | Sensitivity | Specificity | Balanced accuracy | minus A0 text | AUROC of the score |
|---|---|---|---|---|---|---|---|
| shd | 1,016 (358) | A0 text | 0.497 | 0.778 | 0.638 |  | 0.638 |
| shd | 1,016 (358) | A1 text | 0.497 | 0.778 | 0.638 | 0.000 (0.000 to 0.000) | 0.638 |
| shd | 1,016 (358) | A4 margin | 0.612 | 0.710 | 0.661 | 0.023 (-0.000 to 0.050) | 0.730 |
| aco | 851 (70) | A0 text | 0.629 | 0.981 | 0.805 |  | 0.805 |
| aco | 851 (70) | A1 text | 0.629 | 0.981 | 0.805 | 0.000 (0.000 to 0.000) | 0.805 |
| aco | 851 (70) | A4 margin | 0.771 | 0.930 | 0.851 | 0.046 (0.006 to 0.089) | 0.923 |
| afib_5y | 2,498 (547) | A0 text | 0.516 | 0.742 | 0.629 |  | 0.629 |
| afib_5y | 2,498 (547) | A1 text | 0.516 | 0.742 | 0.629 | 0.000 (0.000 to 0.000) | 0.629 |
| afib_5y | 2,498 (547) | A4 margin | 0.420 | 0.696 | 0.558 | -0.071 (-0.099 to -0.042) | 0.577 |
| lvef_le40 | 721 (117) | A0 text | 0.692 | 0.873 | 0.782 |  | 0.856 |
| lvef_le40 | 721 (117) | A1 text | 0.692 | 0.873 | 0.782 | 0.000 (0.000 to 0.000) | 0.868 |
| lvef_le40 | 721 (117) | A4 margin | 0.667 | 0.762 | 0.714 | -0.068 (-0.116 to -0.020) | 0.803 |

