<!-- Verified Codex CLI Review Header
Model: gpt-6.2-astra
Reasoning effort: high
Service tier: default (non-Fast)
Sandbox: read-only
Session ID: 01a23878-3600-7072-967a-daea50186a6b
-->

1. **CRITICAL — cached logits can still change the verdict.** Explicit `.npy` inputs validate all seven requested fields. The notebook’s `:`-delimited order hashes matched the evaluator on all three exported splits. The automatic cache path, however, accepts a missing `npy_sha256` and ignores conflicting experiment and epoch values. Substituting Treatment’s fresh logits for Control’s changed a synthetic `GO` to `NO_GO` with the checkpoint hash unchanged. [Cache validation](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/eval_v4_2_pilot_gate.py:367)
2. **IMPORTANT — resume accepts incomplete reports.** The shipped notebook accepted the evaluator’s valid GO and rejected both bare `{"verdict":"GO"}` and `replay_mode:true`. It also unlocked epoch 16 with `gates` missing, `replay_mode` missing or set to `"true"`, or Control’s checkpoint entry declaring epoch 30. Both checkpoint hashes are checked, but Treatment’s check occurs after Control runs. [Report validation](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/g2-leaf-v4-2-pilot-colab.ipynb:394) · [Checkpoint check](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/g2-leaf-v4-2-pilot-colab.ipynb:576)
3. **PASS — pilot evidence.** The evaluator enforces all three manifest pins and registered slice counts, including six clean BS rows. It rejects an empty `clean_zero_stamp` slice and requires dual calibration for both arms. [Evaluator](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/eval_v4_2_pilot_gate.py:221)
4. **PASS — pilot operations.** Both arms’ local and Drive stale-checkpoint checks precede Control. Cold staging reads the 7.29 GB base once over FUSE and hashes the local copy. Resume restores `train.log`. CU calculation includes export time, and the plan budgets **~3.0–3.2 CU**. [Runner](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/colab_cells_v4_2.py:753) · [Budget](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/v4-2-option-c-pilot-plan.md:70)
5. **MINOR — the margin threshold retains a tolerance.** The unrounded `0.2499996` correctly failed. `0.2499999999995` passed because the comparison uses `0.25 - EPS`. Packaging passed: the embedded registration matches the source, lists all seven holdout corpora, and both overlay ZIP copies match `bundle-hashes.json`. [Comparison](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/eval_v4_2_pilot_gate.py:697) · [Bundle hashes](C:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-2-20261203/bundle/bundle-hashes.json)

23 pytest cases passed; four additional test functions passed with file writes redirected to memory. The generated and staged notebooks matched. No GPU run or CU spend occurred.

**NO_GO_FIX_FIRST**