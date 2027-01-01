# E4 cycle 3 · locked local evaluation, 2026-12-31 ET

One evaluation of the 6,000-step candidate on the released 25,000 ECGs and 125,100
questions. Use the local DeepECG-Bench CLI at a453a3c41221ced4e821c883579d72db96103ae9.
The release doctor verified ground-truth hashes, counts and format. Require a
synthetic dry run and full answer validation before scoring. Keep outputs private.
No remote judge. No test-based changes, calibration, reranking or model selection.

Use fepo1gfw epoch 1 SHA256
`c72bc8f375d9fc934204c6626a5712d638adf6c738d19841a4ccc539d65701b3`.
The validation decision and paired comparisons for both candidates are in
[the E4 record](2026-12-26_E4_chain_cycles.md) and [cycle 4 evidence](../results/E4/cycle4/e2_results.json).
The E5 probability mean was unchanged. Lock the text-only configuration that
achieved the selected macro score, with no linear LVEF rewrite or substitute
Yes/No prompts. The alternative readouts remain separate descriptive analyses.
Use one greedy answer to each supplied question with the unchanged MedGemma
template, no repetition penalty or n-gram ban, 256 tokens for prompts mentioning
JSON and 96 otherwise. This rule matched all 22,558 validation categories.

Report the local deterministic macro item score, JSON label F1, LVEF and written
endpoints available from the CLI with 1,000 patient bootstraps. Compare only
compatible published aggregates on the same questions and scoring version.
The 1,000-ECG hosted judge score is a distinct metric and remains unavailable.
Do not use E6 results to change this run or its outputs to select E6.
