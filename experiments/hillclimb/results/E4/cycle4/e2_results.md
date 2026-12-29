# E4 chain, cycle 4, against the checkpoint it started from (cycle3) and the published model

Selection set: 4,351 ECGs (one per patient), 22,558 questions, corrected decoding. 95% intervals: patient-level bootstrap, 1000 replicates, paired.

## Item score by question type

| Question type | n | published | rare_outcomes | cycle3 | cycle4 | cycle4 minus cycle3 | cycle4 minus published | cycle3 minus published |
|---|---|---|---|---|---|---|---|---|
| acs_severity | 851 | 0.952 | 0.954 | 0.948 | 0.947 | -0.001 (-0.011 to 0.007) | -0.005 (-0.014 to 0.004) | -0.004 (-0.011 to 0.004) |
| afib_risk | 2,498 | 0.683 | 0.694 | 0.745 | 0.743 | -0.002 (-0.012 to 0.008) | 0.060 (0.045 to 0.077) | 0.062 (0.048 to 0.078) |
| category_chamber_enlargement | 185 | 0.858 | 0.865 | 0.876 | 0.874 | -0.002 (-0.029 to 0.022) | 0.016 (-0.034 to 0.067) | 0.018 (-0.029 to 0.068) |
| category_conduction | 506 | 0.530 | 0.811 | 0.814 | 0.806 | -0.008 (-0.027 to 0.010) | 0.276 (0.231 to 0.325) | 0.284 (0.241 to 0.331) |
| category_infarct_ischemia | 297 | 0.476 | 0.804 | 0.812 | 0.818 | 0.006 (-0.019 to 0.030) | 0.342 (0.285 to 0.400) | 0.335 (0.281 to 0.397) |
| category_other | 1,712 | 0.789 | 0.800 | 0.801 | 0.797 | -0.004 (-0.017 to 0.008) | 0.008 (-0.009 to 0.025) | 0.011 (-0.004 to 0.029) |
| category_pericarditis | 5 | 1.000 | 1.000 | 0.933 | 1.000 | 0.067 (0.000 to 0.200) | 0.000 (0.000 to 0.000) | -0.067 (-0.200 to 0.000) |
| category_rhythm | 1,646 | 0.905 | 0.920 | 0.920 | 0.916 | -0.003 (-0.010 to 0.003) | 0.011 (0.003 to 0.021) | 0.014 (0.006 to 0.024) |
| classification | 4,351 | 0.729 | 0.736 | 0.764 | 0.758 | -0.005 (-0.012 to 0.002) | 0.030 (0.021 to 0.038) | 0.035 (0.027 to 0.043) |
| culprit_artery | 68 | 0.588 | 0.706 | 0.721 | 0.691 | -0.029 (-0.103 to 0.044) | 0.103 (0.000 to 0.206) | 0.132 (0.044 to 0.235) |
| interpretation | 4,351 | 0.807 | 0.806 | 0.809 | 0.812 | 0.002 (-0.002 to 0.006) | 0.004 (-0.000 to 0.009) | 0.002 (-0.003 to 0.007) |
| json_interpretation | 4,351 | 0.710 | 0.807 | 0.813 | 0.812 | -0.001 (-0.004 to 0.003) | 0.103 (0.097 to 0.108) | 0.103 (0.098 to 0.108) |
| lvef | 721 | 0.656 | 0.677 | 0.714 | 0.703 | -0.011 (-0.031 to 0.008) | 0.047 (0.019 to 0.076) | 0.058 (0.031 to 0.087) |
| structural_heart_disease | 1,016 | 0.679 | 0.694 | 0.694 | 0.701 | 0.007 (-0.010 to 0.026) | 0.022 (0.002 to 0.042) | 0.015 (-0.007 to 0.035) |
| **macro over question types (n >= 30)** | | 0.720 | 0.790 | 0.802 | 0.798 | -0.004 (-0.011 to 0.003) | 0.078 (0.068 to 0.089) | 0.082 (0.071 to 0.093) |

## JSON interpretation labels

| Run | parsed | label micro-F1 | label macro-F1 (labels with >= 20 reference ECGs) |
|---|---|---|---|
| published | 1.000 | 0.676 | 0.291 (42 labels) |
| rare_outcomes | 1.000 | 0.781 | 0.460 (42 labels) |
| cycle3 | 1.000 | 0.786 | 0.467 (42 labels) |
| cycle4 | 1.000 | 0.784 | 0.463 (42 labels) |

## LVEF (written number)

| Run | n | answers with a number | mean absolute error, points | within 5 points | LVEF <= 40%: AUROC of the number |
|---|---|---|---|---|---|
| published | 721 | 1.000 | 6.85 | 0.581 | 0.868 |
| rare_outcomes | 721 | 1.000 | 6.55 | 0.591 | 0.856 |
| cycle3 | 721 | 1.000 | 6.19 | 0.659 | 0.856 |
| cycle4 | 721 | 1.000 | 6.52 | 0.648 | 0.831 |

## Outcome questions (written answer)

| Endpoint | n (positives) | Run | Sensitivity | Specificity | Balanced accuracy | AUROC of the score |
|---|---|---|---|---|---|---|
| shd | 1,016 (358) | published | 0.497 | 0.778 | 0.638 | 0.638 |
| shd | 1,016 (358) | rare_outcomes | 0.592 | 0.749 | 0.671 | 0.671 |
| shd | 1,016 (358) | cycle3 | 0.534 | 0.781 | 0.657 | 0.657 |
| shd | 1,016 (358) | cycle4 | 0.514 | 0.802 | 0.658 | 0.658 |
| aco | 851 (70) | published | 0.629 | 0.981 | 0.805 | 0.805 |
| aco | 851 (70) | rare_outcomes | 0.529 | 0.992 | 0.760 | 0.760 |
| aco | 851 (70) | cycle3 | 0.643 | 0.976 | 0.809 | 0.809 |
| aco | 851 (70) | cycle4 | 0.557 | 0.982 | 0.770 | 0.770 |
| afib_5y | 2,498 (547) | published | 0.516 | 0.742 | 0.629 | 0.629 |
| afib_5y | 2,498 (547) | rare_outcomes | 0.492 | 0.761 | 0.626 | 0.626 |
| afib_5y | 2,498 (547) | cycle3 | 0.300 | 0.876 | 0.588 | 0.588 |
| afib_5y | 2,498 (547) | cycle4 | 0.274 | 0.881 | 0.578 | 0.578 |
| lvef_le40 | 721 (117) | published | 0.692 | 0.873 | 0.782 | 0.868 |
| lvef_le40 | 721 (117) | rare_outcomes | 0.607 | 0.901 | 0.754 | 0.856 |
| lvef_le40 | 721 (117) | cycle3 | 0.538 | 0.935 | 0.737 | 0.856 |
| lvef_le40 | 721 (117) | cycle4 | 0.436 | 0.952 | 0.694 | 0.831 |

## Written outcome answers: differences of balanced accuracy

| Endpoint | cycle4 minus cycle3 | cycle4 minus published | cycle3 minus published |
|---|---|---|---|
| shd | 0.001 (-0.018 to 0.020) | 0.021 (-0.003 to 0.043) | 0.020 (-0.001 to 0.041) |
| aco | -0.040 (-0.076 to -0.009) | -0.035 (-0.068 to -0.007) | 0.005 (-0.026 to 0.036) |
| afib_5y | -0.010 (-0.025 to 0.004) | -0.051 (-0.072 to -0.030) | -0.040 (-0.060 to -0.022) |
| lvef_le40 | -0.043 (-0.079 to -0.009) | -0.088 (-0.134 to -0.048) | -0.045 (-0.087 to -0.008) |
| mean of shd, aco, afib_5y | -0.016 (-0.031 to -0.002) | -0.022 (-0.036 to -0.008) | -0.005 (-0.020 to 0.008) |

Mean balanced accuracy over shd, aco, afib_5y: published 0.690; rare_outcomes 0.686; cycle3 0.685; cycle4 0.668
