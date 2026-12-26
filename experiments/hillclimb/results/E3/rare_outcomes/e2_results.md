# E3 screen, arm rare_outcomes, against the E2 benchmark-format checkpoint and the published model

Selection set: 4,351 ECGs (one per patient), 22,558 questions, corrected decoding. 95% intervals: patient-level bootstrap, 1000 replicates, paired.

## Item score by question type

| Question type | n | published | e2_benchfmt | rare_outcomes | rare_outcomes minus e2_benchfmt | rare_outcomes minus published | e2_benchfmt minus published |
|---|---|---|---|---|---|---|---|
| acs_severity | 851 | 0.952 | 0.951 | 0.954 | 0.004 (-0.005 to 0.013) | 0.002 (-0.008 to 0.013) | -0.001 (-0.008 to 0.006) |
| afib_risk | 2,498 | 0.683 | 0.683 | 0.694 | 0.011 (-0.000 to 0.022) | 0.012 (-0.001 to 0.024) | 0.001 (-0.011 to 0.012) |
| category_chamber_enlargement | 185 | 0.858 | 0.852 | 0.865 | 0.013 (0.000 to 0.029) | 0.007 (-0.043 to 0.056) | -0.005 (-0.061 to 0.049) |
| category_conduction | 506 | 0.530 | 0.812 | 0.811 | -0.001 (-0.018 to 0.019) | 0.281 (0.236 to 0.328) | 0.282 (0.237 to 0.328) |
| category_infarct_ischemia | 297 | 0.476 | 0.785 | 0.804 | 0.019 (-0.007 to 0.046) | 0.328 (0.269 to 0.391) | 0.309 (0.247 to 0.371) |
| category_other | 1,712 | 0.789 | 0.800 | 0.800 | 0.001 (-0.009 to 0.011) | 0.011 (-0.003 to 0.026) | 0.011 (-0.005 to 0.026) |
| category_pericarditis | 5 | 1.000 | 1.000 | 1.000 | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| category_rhythm | 1,646 | 0.905 | 0.922 | 0.920 | -0.002 (-0.007 to 0.003) | 0.015 (0.006 to 0.023) | 0.017 (0.009 to 0.025) |
| classification | 4,351 | 0.729 | 0.741 | 0.736 | -0.005 (-0.011 to 0.002) | 0.008 (0.000 to 0.015) | 0.012 (0.005 to 0.019) |
| culprit_artery | 68 | 0.588 | 0.397 | 0.706 | 0.309 (0.176 to 0.441) | 0.118 (0.015 to 0.221) | -0.191 (-0.309 to -0.074) |
| interpretation | 4,351 | 0.807 | 0.804 | 0.806 | 0.001 (-0.003 to 0.006) | -0.002 (-0.006 to 0.003) | -0.003 (-0.008 to 0.002) |
| json_interpretation | 4,351 | 0.710 | 0.806 | 0.807 | 0.001 (-0.002 to 0.004) | 0.097 (0.091 to 0.102) | 0.096 (0.090 to 0.102) |
| lvef | 721 | 0.656 | 0.678 | 0.677 | -0.001 (-0.025 to 0.021) | 0.021 (-0.004 to 0.046) | 0.022 (-0.003 to 0.046) |
| structural_heart_disease | 1,016 | 0.679 | 0.685 | 0.694 | 0.009 (-0.008 to 0.026) | 0.015 (-0.006 to 0.035) | 0.006 (-0.014 to 0.026) |
| **macro over question types (n >= 30)** | | 0.720 | 0.763 | 0.790 | 0.027 (0.017 to 0.039) | 0.070 (0.059 to 0.082) | 0.043 (0.032 to 0.054) |

## JSON interpretation labels

| Run | parsed | label micro-F1 | label macro-F1 (labels with >= 20 reference ECGs) |
|---|---|---|---|
| published | 1.000 | 0.676 | 0.291 (42 labels) |
| e2_benchfmt | 1.000 | 0.780 | 0.454 (42 labels) |
| rare_outcomes | 1.000 | 0.781 | 0.460 (42 labels) |

## LVEF (written number)

| Run | n | answers with a number | mean absolute error, points | within 5 points | LVEF <= 40%: AUROC of the number |
|---|---|---|---|---|---|
| published | 721 | 1.000 | 6.85 | 0.581 | 0.868 |
| e2_benchfmt | 721 | 1.000 | 6.49 | 0.603 | 0.872 |
| rare_outcomes | 721 | 1.000 | 6.55 | 0.591 | 0.856 |

## Outcome questions (written answer)

| Endpoint | n (positives) | Run | Sensitivity | Specificity | Balanced accuracy | AUROC of the score |
|---|---|---|---|---|---|---|
| shd | 1,016 (358) | published | 0.497 | 0.778 | 0.638 | 0.638 |
| shd | 1,016 (358) | e2_benchfmt | 0.556 | 0.755 | 0.656 | 0.656 |
| shd | 1,016 (358) | rare_outcomes | 0.592 | 0.749 | 0.671 | 0.671 |
| aco | 851 (70) | published | 0.629 | 0.981 | 0.805 | 0.805 |
| aco | 851 (70) | e2_benchfmt | 0.600 | 0.982 | 0.791 | 0.791 |
| aco | 851 (70) | rare_outcomes | 0.529 | 0.992 | 0.760 | 0.760 |
| afib_5y | 2,498 (547) | published | 0.516 | 0.742 | 0.629 | 0.629 |
| afib_5y | 2,498 (547) | e2_benchfmt | 0.473 | 0.752 | 0.613 | 0.613 |
| afib_5y | 2,498 (547) | rare_outcomes | 0.492 | 0.761 | 0.626 | 0.626 |
| lvef_le40 | 721 (117) | published | 0.692 | 0.873 | 0.782 | 0.868 |
| lvef_le40 | 721 (117) | e2_benchfmt | 0.632 | 0.912 | 0.772 | 0.872 |
| lvef_le40 | 721 (117) | rare_outcomes | 0.607 | 0.901 | 0.754 | 0.856 |

## Written outcome answers: differences of balanced accuracy

| Endpoint | rare_outcomes minus e2_benchfmt | rare_outcomes minus published | e2_benchfmt minus published |
|---|---|---|---|
| shd | 0.015 (-0.003 to 0.033) | 0.033 (0.011 to 0.055) | 0.018 (-0.004 to 0.041) |
| aco | -0.031 (-0.065 to -0.002) | -0.044 (-0.085 to -0.004) | -0.014 (-0.042 to 0.014) |
| afib_5y | 0.013 (-0.003 to 0.028) | -0.002 (-0.018 to 0.014) | -0.016 (-0.032 to -0.001) |
| lvef_le40 | -0.019 (-0.050 to 0.012) | -0.029 (-0.065 to 0.008) | -0.010 (-0.047 to 0.024) |
| mean of shd, aco, afib_5y | -0.001 (-0.014 to 0.012) | -0.005 (-0.021 to 0.012) | -0.004 (-0.017 to 0.010) |

Mean balanced accuracy over shd, aco, afib_5y: published 0.690; e2_benchfmt 0.687; rare_outcomes 0.686
