# E8 · Can a small head supply missing findings? 2026-12-31 ET

Screen the prerequisite for idea 3 without changing the prompt or the locked model.
One linear and one nonlinear multi-label classifier on 292 pooled features of the
frozen reconstruction tokenizer. Reuse the first 8,192 distinct MHI JSON examples
in the shuffled E4 cycle 4 **training** file. No new split or saved subset.
No synthetic labels except in smoke tests. Use all 4,351 selection ECGs for
evaluation and the published and cycle 3 answers already saved on those ECGs.

Fit the scaler and output vocabulary on training only. Use AdamW, learning rate
0.003, batch 128, BCE, fixed 20 epochs, seed 42, no early stopping. The nonlinear
arm adds one 256-unit hidden layer with ReLU. Read sigmoid scores at 0.5.
No further hyperparameter search. Use the existing JSON scorer's key and label
semantics. Report micro-F1 and macro-F1 on labels with at least 20 reference
ECGs for macro, with 1,000 paired patient bootstrap replicates, seed 0.
Require reproduction of the published and cycle 3 F1s within 0.001.

Only the nonlinear arm can advance. To justify a hint screen it must beat
cycle 3 by ≥0.010 macro-F1 with lower paired 95% limit above zero, and lose
≤0.010 micro-F1. A nonpositive macro difference or micro harm stops the
pooled recipe. Otherwise mark same. Report precision and count of extra
findings absent from cycle 3 as descriptive. No test, ensemble or prompt
training. Failure here leaves the larger EfficientNet probe untested.
