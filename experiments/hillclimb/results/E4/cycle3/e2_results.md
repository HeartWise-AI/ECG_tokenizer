# E4 chain, cycle 3, against the checkpoint it started from (more_steps) and the published model

Selection set: 4,351 ECGs (one per patient), 22,558 questions, corrected decoding. 95% intervals: patient-level bootstrap, 1000 replicates, paired.

## Item score by question type

| Question type | n | published | rare_outcomes | more_steps | cycle3 | cycle3 minus more_steps | cycle3 minus published | more_steps minus published |
|---|---|---|---|---|---|---|---|---|
| acs_severity | 851 | 0.952 | 0.954 | 0.952 | 0.948 | -0.004 (-0.011 to 0.004) | -0.004 (-0.011 to 0.004) | 0.000 (-0.007 to 0.008) |
| afib_risk | 2,498 | 0.683 | 0.694 | 0.741 | 0.745 | 0.003 (-0.007 to 0.014) | 0.062 (0.048 to 0.078) | 0.059 (0.045 to 0.074) |
| category_chamber_enlargement | 185 | 0.858 | 0.865 | 0.870 | 0.876 | 0.005 (-0.011 to 0.027) | 0.018 (-0.029 to 0.068) | 0.013 (-0.034 to 0.063) |
| category_conduction | 506 | 0.530 | 0.811 | 0.815 | 0.814 | -0.001 (-0.018 to 0.017) | 0.284 (0.241 to 0.331) | 0.285 (0.240 to 0.333) |
| category_infarct_ischemia | 297 | 0.476 | 0.804 | 0.799 | 0.812 | 0.012 (-0.015 to 0.040) | 0.335 (0.281 to 0.397) | 0.323 (0.263 to 0.389) |
| category_other | 1,712 | 0.789 | 0.800 | 0.796 | 0.801 | 0.004 (-0.008 to 0.016) | 0.011 (-0.004 to 0.029) | 0.007 (-0.008 to 0.023) |
| category_pericarditis | 5 | 1.000 | 1.000 | 0.933 | 0.933 | 0.000 (0.000 to 0.000) | -0.067 (-0.200 to 0.000) | -0.067 (-0.200 to 0.000) |
| category_rhythm | 1,646 | 0.905 | 0.920 | 0.921 | 0.920 | -0.001 (-0.007 to 0.005) | 0.014 (0.006 to 0.024) | 0.015 (0.007 to 0.024) |
| classification | 4,351 | 0.729 | 0.736 | 0.769 | 0.764 | -0.005 (-0.013 to 0.002) | 0.035 (0.027 to 0.043) | 0.040 (0.031 to 0.049) |
| culprit_artery | 68 | 0.588 | 0.706 | 0.559 | 0.721 | 0.162 (0.059 to 0.279) | 0.132 (0.044 to 0.235) | -0.029 (-0.147 to 0.089) |
| interpretation | 4,351 | 0.807 | 0.806 | 0.807 | 0.809 | 0.003 (-0.002 to 0.007) | 0.002 (-0.003 to 0.007) | -0.001 (-0.005 to 0.004) |
| json_interpretation | 4,351 | 0.710 | 0.807 | 0.811 | 0.813 | 0.002 (-0.002 to 0.005) | 0.103 (0.098 to 0.108) | 0.101 (0.096 to 0.107) |
| lvef | 721 | 0.656 | 0.677 | 0.705 | 0.714 | 0.010 (-0.011 to 0.031) | 0.058 (0.031 to 0.087) | 0.049 (0.021 to 0.076) |
| structural_heart_disease | 1,016 | 0.679 | 0.694 | 0.698 | 0.694 | -0.004 (-0.022 to 0.013) | 0.015 (-0.007 to 0.035) | 0.019 (-0.001 to 0.039) |
| **macro over question types (n >= 30)** | | 0.720 | 0.790 | 0.788 | 0.802 | 0.014 (0.004 to 0.024) | 0.082 (0.071 to 0.093) | 0.068 (0.056 to 0.080) |

## JSON interpretation labels

| Run | parsed | label micro-F1 | label macro-F1 (labels with >= 20 reference ECGs) |
|---|---|---|---|
| published | 1.000 | 0.676 | 0.291 (42 labels) |
| rare_outcomes | 1.000 | 0.781 | 0.460 (42 labels) |
| more_steps | 1.000 | 0.784 | 0.468 (42 labels) |
| cycle3 | 1.000 | 0.786 | 0.467 (42 labels) |

## LVEF (written number)

| Run | n | answers with a number | mean absolute error, points | within 5 points | LVEF <= 40%: AUROC of the number |
|---|---|---|---|---|---|
| published | 721 | 1.000 | 6.85 | 0.581 | 0.868 |
| rare_outcomes | 721 | 1.000 | 6.55 | 0.591 | 0.856 |
| more_steps | 721 | 1.000 | 6.16 | 0.653 | 0.846 |
| cycle3 | 721 | 1.000 | 6.19 | 0.659 | 0.856 |

## Outcome questions (written answer)

| Endpoint | n (positives) | Run | Sensitivity | Specificity | Balanced accuracy | AUROC of the score |
|---|---|---|---|---|---|---|
| shd | 1,016 (358) | published | 0.497 | 0.778 | 0.638 | 0.638 |
| shd | 1,016 (358) | rare_outcomes | 0.592 | 0.749 | 0.671 | 0.671 |
| shd | 1,016 (358) | more_steps | 0.559 | 0.774 | 0.666 | 0.666 |
| shd | 1,016 (358) | cycle3 | 0.534 | 0.781 | 0.657 | 0.657 |
| aco | 851 (70) | published | 0.629 | 0.981 | 0.805 | 0.805 |
| aco | 851 (70) | rare_outcomes | 0.529 | 0.992 | 0.760 | 0.760 |
| aco | 851 (70) | more_steps | 0.643 | 0.980 | 0.811 | 0.811 |
| aco | 851 (70) | cycle3 | 0.643 | 0.976 | 0.809 | 0.809 |
| afib_5y | 2,498 (547) | published | 0.516 | 0.742 | 0.629 | 0.629 |
| afib_5y | 2,498 (547) | rare_outcomes | 0.492 | 0.761 | 0.626 | 0.626 |
| afib_5y | 2,498 (547) | more_steps | 0.355 | 0.859 | 0.607 | 0.607 |
| afib_5y | 2,498 (547) | cycle3 | 0.300 | 0.876 | 0.588 | 0.588 |
| lvef_le40 | 721 (117) | published | 0.692 | 0.873 | 0.782 | 0.868 |
| lvef_le40 | 721 (117) | rare_outcomes | 0.607 | 0.901 | 0.754 | 0.856 |
| lvef_le40 | 721 (117) | more_steps | 0.607 | 0.922 | 0.765 | 0.846 |
| lvef_le40 | 721 (117) | cycle3 | 0.538 | 0.935 | 0.737 | 0.856 |

## Written outcome answers: differences of balanced accuracy

| Endpoint | cycle3 minus more_steps | cycle3 minus published | more_steps minus published |
|---|---|---|---|
| shd | -0.009 (-0.027 to 0.007) | 0.020 (-0.001 to 0.041) | 0.028 (0.006 to 0.051) |
| aco | -0.002 (-0.021 to 0.017) | 0.005 (-0.026 to 0.036) | 0.007 (-0.023 to 0.040) |
| afib_5y | -0.018 (-0.032 to -0.005) | -0.040 (-0.060 to -0.022) | -0.022 (-0.042 to -0.002) |
| lvef_le40 | -0.028 (-0.065 to 0.010) | -0.045 (-0.087 to -0.008) | -0.018 (-0.055 to 0.018) |
| mean of shd, aco, afib_5y | -0.010 (-0.020 to 0.001) | -0.005 (-0.020 to 0.008) | 0.004 (-0.010 to 0.019) |

Mean balanced accuracy over shd, aco, afib_5y: published 0.690; rare_outcomes 0.686; more_steps 0.695; cycle3 0.685
