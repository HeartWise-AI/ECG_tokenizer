# E5: Yes/No probability readout of the outcome questions

Selection set: 4,351 ECGs (one per patient). Thresholds fitted on the threshold-fitting half (4,457 ECGs) and applied unchanged. 95% intervals: patient-level bootstrap, 1000 replicates, paired.

| Outcome | n (positives) | Run | Readout | Sensitivity | Specificity | Balanced accuracy | AUROC of the score | Probability minus written |
|---|---|---|---|---|---|---|---|---|
| shd | 1,016 (358) | cycle3 | written | 0.534 | 0.781 | 0.657 | 0.657 |  |
| shd | 1,016 (358) | cycle3 | probability | 0.737 | 0.634 | 0.686 | 0.737 | 0.028 (0.004 to 0.053) |
| shd | 1,016 (358) | published | written | 0.497 | 0.778 | 0.638 | 0.638 |  |
| shd | 1,016 (358) | published | probability | 0.612 | 0.710 | 0.661 | 0.730 | 0.023 (-0.002 to 0.049) |
| aco | 851 (70) | cycle3 | written | 0.643 | 0.976 | 0.809 | 0.809 |  |
| aco | 851 (70) | cycle3 | probability | 0.700 | 0.922 | 0.811 | 0.900 | 0.002 (-0.024 to 0.033) |
| aco | 851 (70) | published | written | 0.629 | 0.981 | 0.805 | 0.805 |  |
| aco | 851 (70) | published | probability | 0.771 | 0.930 | 0.851 | 0.923 | 0.046 (0.007 to 0.087) |
| afib_5y | 2,498 (547) | cycle3 | written | 0.300 | 0.876 | 0.588 | 0.588 |  |
| afib_5y | 2,498 (547) | cycle3 | probability | 0.430 | 0.661 | 0.545 | 0.583 | -0.043 (-0.071 to -0.016) |
| afib_5y | 2,498 (547) | published | written | 0.516 | 0.742 | 0.629 | 0.629 |  |
| afib_5y | 2,498 (547) | published | probability | 0.420 | 0.696 | 0.558 | 0.577 | -0.071 (-0.100 to -0.044) |
| lvef_le40 | 721 (117) | cycle3 | written | 0.538 | 0.935 | 0.737 | 0.856 |  |
| lvef_le40 | 721 (117) | cycle3 | probability | 0.803 | 0.573 | 0.688 | 0.754 | -0.049 (-0.101 to 0.007) |
| lvef_le40 | 721 (117) | published | written | 0.692 | 0.873 | 0.782 | 0.868 |  |
| lvef_le40 | 721 (117) | published | probability | 0.667 | 0.762 | 0.714 | 0.803 | -0.068 (-0.115 to -0.018) |

## Mean balanced accuracy over shd, aco, afib_5y

| Run and readout | Mean balanced accuracy |
|---|---|
| cycle3 written | 0.685 |
| cycle3 probability | 0.681 |
| published written | 0.690 |
| published probability | 0.690 |

## Differences

| Comparison | shd | aco | afib_5y | lvef_le40 | mean of shd, aco, afib_5y |
|---|---|---|---|---|---|
| cycle3 probability minus cycle3 written | 0.028 (0.004 to 0.053) | 0.002 (-0.024 to 0.033) | -0.043 (-0.071 to -0.016) | -0.049 (-0.101 to 0.007) | -0.004 (-0.020 to 0.012) |
| cycle3 probability minus published written | 0.048 (0.021 to 0.074) | 0.006 (-0.027 to 0.046) | -0.083 (-0.113 to -0.055) | -0.094 (-0.143 to -0.041) | -0.010 (-0.027 to 0.009) |
| cycle3 probability minus published probability | 0.025 (0.000 to 0.048) | -0.040 (-0.077 to -0.001) | -0.013 (-0.037 to 0.012) | -0.026 (-0.075 to 0.019) | -0.009 (-0.026 to 0.006) |
| cycle3 written minus published written | 0.020 (-0.001 to 0.041) | 0.005 (-0.026 to 0.036) | -0.040 (-0.060 to -0.022) | -0.045 (-0.087 to -0.008) | -0.005 (-0.020 to 0.008) |
