# E2 screen: training on the benchmark's answer format

Selection set: 4,351 ECGs (one per patient), 22,558 questions, corrected decoding. 95% intervals: patient-level bootstrap, 1000 replicates, paired.

## Item score by question type

| Question type | n | published | control | benchfmt | benchfmt minus control | benchfmt minus published | control minus published |
|---|---|---|---|---|---|---|---|
| acs_severity | 851 | 0.952 | 0.949 | 0.951 | 0.001 (-0.006 to 0.008) | -0.001 (-0.008 to 0.006) | -0.002 (-0.011 to 0.006) |
| afib_risk | 2,498 | 0.683 | 0.685 | 0.683 | -0.002 (-0.014 to 0.010) | 0.001 (-0.011 to 0.012) | 0.003 (-0.009 to 0.015) |
| category_chamber_enlargement | 185 | 0.858 | 0.843 | 0.852 | 0.009 (-0.040 to 0.059) | -0.005 (-0.061 to 0.049) | -0.014 (-0.043 to 0.011) |
| category_conduction | 506 | 0.530 | 0.525 | 0.812 | 0.288 (0.242 to 0.335) | 0.282 (0.237 to 0.328) | -0.005 (-0.024 to 0.013) |
| category_infarct_ischemia | 297 | 0.476 | 0.462 | 0.785 | 0.323 (0.262 to 0.387) | 0.309 (0.247 to 0.371) | -0.014 (-0.031 to 0.002) |
| category_other | 1,712 | 0.789 | 0.786 | 0.800 | 0.013 (-0.002 to 0.027) | 0.011 (-0.005 to 0.026) | -0.003 (-0.014 to 0.009) |
| category_pericarditis | 5 | 1.000 | 1.000 | 1.000 | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) | 0.000 (0.000 to 0.000) |
| category_rhythm | 1,646 | 0.905 | 0.902 | 0.922 | 0.019 (0.011 to 0.028) | 0.017 (0.009 to 0.025) | -0.003 (-0.008 to 0.003) |
| classification | 4,351 | 0.729 | 0.737 | 0.741 | 0.004 (-0.003 to 0.010) | 0.012 (0.005 to 0.019) | 0.009 (0.002 to 0.015) |
| culprit_artery | 68 | 0.588 | 0.324 | 0.397 | 0.074 (-0.044 to 0.191) | -0.191 (-0.309 to -0.074) | -0.265 (-0.397 to -0.132) |
| interpretation | 4,351 | 0.807 | 0.804 | 0.804 | 0.000 (-0.004 to 0.004) | -0.003 (-0.008 to 0.002) | -0.003 (-0.008 to 0.001) |
| json_interpretation | 4,351 | 0.710 | 0.763 | 0.806 | 0.043 (0.038 to 0.047) | 0.096 (0.090 to 0.102) | 0.053 (0.049 to 0.059) |
| lvef | 721 | 0.656 | 0.678 | 0.678 | 0.000 (-0.025 to 0.024) | 0.022 (-0.003 to 0.046) | 0.022 (-0.004 to 0.049) |
| structural_heart_disease | 1,016 | 0.679 | 0.687 | 0.685 | -0.002 (-0.020 to 0.016) | 0.006 (-0.014 to 0.026) | 0.008 (-0.010 to 0.027) |
| **macro over question types (n >= 30)** | | 0.720 | 0.704 | 0.763 | 0.059 (0.048 to 0.071) | 0.043 (0.032 to 0.054) | -0.016 (-0.027 to -0.006) |

## JSON interpretation labels

| Run | parsed | label micro-F1 | label macro-F1 (labels with >= 20 reference ECGs) |
|---|---|---|---|
| published | 1.000 | 0.676 | 0.291 (42 labels) |
| control | 1.000 | 0.726 | 0.333 (42 labels) |
| benchfmt | 1.000 | 0.780 | 0.454 (42 labels) |

## LVEF (written number)

| Run | n | answers with a number | mean absolute error, points | within 5 points | LVEF <= 40%: AUROC of the number |
|---|---|---|---|---|---|
| published | 721 | 1.000 | 6.85 | 0.581 | 0.868 |
| control | 721 | 1.000 | 6.50 | 0.607 | 0.876 |
| benchfmt | 721 | 1.000 | 6.49 | 0.603 | 0.872 |

## Outcome questions (written answer)

| Endpoint | n (positives) | Run | Sensitivity | Specificity | Balanced accuracy | AUROC of the score |
|---|---|---|---|---|---|---|
| shd | 1,016 (358) | published | 0.497 | 0.778 | 0.638 | 0.638 |
| shd | 1,016 (358) | control | 0.528 | 0.774 | 0.651 | 0.651 |
| shd | 1,016 (358) | benchfmt | 0.556 | 0.755 | 0.656 | 0.656 |
| aco | 851 (70) | published | 0.629 | 0.981 | 0.805 | 0.805 |
| aco | 851 (70) | control | 0.614 | 0.980 | 0.797 | 0.797 |
| aco | 851 (70) | benchfmt | 0.600 | 0.982 | 0.791 | 0.791 |
| afib_5y | 2,498 (547) | published | 0.516 | 0.742 | 0.629 | 0.629 |
| afib_5y | 2,498 (547) | control | 0.495 | 0.749 | 0.622 | 0.622 |
| afib_5y | 2,498 (547) | benchfmt | 0.473 | 0.752 | 0.613 | 0.613 |
| lvef_le40 | 721 (117) | published | 0.692 | 0.873 | 0.782 | 0.868 |
| lvef_le40 | 721 (117) | control | 0.675 | 0.896 | 0.785 | 0.876 |
| lvef_le40 | 721 (117) | benchfmt | 0.632 | 0.912 | 0.772 | 0.872 |
