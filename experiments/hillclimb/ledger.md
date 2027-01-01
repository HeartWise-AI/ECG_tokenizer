| id | parent | idea | kind | status | val | n | diff | why | evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1_original |  | Published decoding | audit | go | 0.714 | 4351 |  | Reference | results/E1/e1_results.json |
| E1 | E1_original | Corrected decoding | safe | go | 0.720 | 4351 |  | Published checkpoint comparison baseline | results/E1/e1_results.json |
| E2_control | E1 | Old answer format | safe | stop | 0.704 | 4351 | -0.016 [-0.027, -0.006] | Culprit accuracy fell | results/E2/e2_results.json |
| E2 | E1 | Benchmark format | wild | go | 0.763 | 4351 | +0.043 [+0.032, +0.054] | Beat matched control | results/E2/e2_results.json |
| E3_rare | E1 | All rare questions | wild | go | 0.790 | 4351 | +0.070 [+0.059, +0.082] | Keep all culprit questions only | results/E3/rare_outcomes/e2_results.json |
| E3 | E2 | 4,000 steps | safe | go | 0.788 | 4351 | +0.068 [+0.056, +0.080] | Improved macro with named loss | results/E3/more_steps/e2_results.json |
| E4 | E3 | 6,000 steps | safe | go | 0.802 | 4351 | +0.082 [+0.071, +0.093] | Locked for local scoring | results/E4/cycle3/e2_results.json |
| E4_long | E4 | 8,000 steps | safe | stop | 0.798 | 4351 | +0.078 [+0.068, +0.089] | Outcome answers worsened | results/E4/cycle4/e2_results.json |
| E5 | E4 | Yes/No calibration | audit | same |  |  |  | No mean gain across outcomes | results/E5/e5_results.json |
| Test | E4 | Local test queued | audit | plan |  |  |  | Awaiting GPU |  |
| E6 | E4 | Outcome sampling queued | safe | plan |  |  |  | Awaiting GPU |  |
| E7 | E4 | AFib vocabulary | audit | run |  |  |  | CPU validation |  |
| E8 | E1 | Frozen finding heads | wild | run |  |  |  | CPU training screen |  |
