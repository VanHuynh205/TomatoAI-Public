<!-- Verified Codex CLI Review Header
Model: gpt-6.2-astra
Reasoning effort: high
Service tier: default (non-Fast)
Sandbox: read-only
Session ID: 01a23667-5227-7f61-99be-b6431e435f73
-->

**NO-GO** for the single-shot Chrome Google Drive upload and Colab Pro L4 Pilot/Train. **IMPORTANT #2 remains OPEN.** Remaining issues: **0 CRITICAL, 1 IMPORTANT, 0 MINOR**.

The CLI skips the registration check when given an explicit `--experiment-id`. I set both payload IDs and the flag to `unregistered_round6`. The grader exited `0` with **13/13 floors**, **23/23 gates**, and `EXPLORATORY_PASS_NOT_PROMOTION_ELIGIBLE`. Omitting the flag correctly rejected those same payloads. [CLI validation](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/eval_v4_1_benchmark.py:504)

The registered path worked. The staged Cell 4 summarizer and real v4 local blocks graded all 36 rules without `KeyError`. The passing fixture cleared all 36. All six staged upload files matched their inventory SHA-256 hashes.

To close #2, require the merged experiment ID to exist in `registration["experiments"]` even when the flag is supplied. Add a CLI regression for the unregistered-ID case above.