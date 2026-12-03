# GPT 6.2 Astra High — Phase 3 GO Review Round 4 (Verified Header)

- **CLI:** `OpenAI Codex v0.172.0` (`codex exec --skip-git-repo-check --model gpt-6.2-astra -c 'model_reasoning_effort="high"' -c 'service_tier="default"' --sandbox read-only --ephemeral`)
- **Model:** `gpt-6.2-astra` (`reasoning effort: high`, `service_tier: default`)
- **Session ID:** `01a23646-6711-7252-9d3e-274acd16745c`
- **Stderr Log:** `C:\Users\admin\.gemini\antigravity\brain\1449a2e5-ecf9-45dc-aa1d-b55e883c3c41\scratch\astra_p3_r4_stderr.log`

---

**NO-GO for the single-shot Chrome upload and Colab L4 Pilot/Train.** The staged archives match their SHA-256 pins, and the registration resolves. The staged notebook would still publish incorrect calibration diagnostics, and its holdout output cannot be graded as written.

### Round 3 closure

| Item | Status | Direct verification |
|---|---|---|
| IMPORTANT #1 · SIFT | **CLOSED** | I recomputed all 25 flagged references with production preprocessing. Three had zero keypoints, 22 had 1–14, and ref `12749` had 14. The summaries are byte-identical and record threshold 15, 1,197 accepted candidates, zero holdout collisions, and zero fallback hits. [Screen summary](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/hash-screen-v6-summary.json) |
| IMPORTANT #3 · Inventory and log | **OPEN** | `entries` contains 1,560 unique paths. The three `DISPOSABLE` rules and full verification log are present. All 1,557 readable files matched size and SHA-256, with zero untracked files in readable directories. ACLs blocked three diagnostic exports. The remaining **MINOR** metadata defect is `total_entries=1386` alongside `entry_count=1560`. [Inventory](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/bundle-inventory.json:12557) |
| MINOR #4 · Provenance note | **CLOSED** | Both rerun branches preserve the existing note explaining the change from 31 to 29 clean non-lab BS images. [Recovery code](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/recover_rf_provenance.py:602) |

### Phase 3 audit

The packaged manifest contains **18,731 rows** split **15,591 / 1,493 / 1,647**. I verified the requested recipe, 3,793 protected holdouts, 13 floors, 23 promotion gates, and `exploratory_29_clean` with `promotion_eligible=false`. The regenerated notebook matches staging. Pilot and Train share their output and Drive paths. The fresh-Pilot guard, 7.00-CU calculation, HOLD cleanup, and five-holdout FP32 parity assertion are present. GPU parity remains unmeasured.

**Remaining IMPORTANT issues**

1. **Cell 3 miscounts every accepted prediction.** The predictor returns `status="ok"`. The notebook checks for `"predicted"`. I reproduced an accepted bacterial-spot prediction that the staged expression counted as rejected. This forces reported positive coverage to 0% and negative rejection to 100%. [Notebook generator](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/colab_cells_v4_1.py:953) · [Prediction contract](C:/Users/admin/code/DoAnCN_CaChua/ai/dinov3_inference.py:173)
2. **Cell 4 output and the grader disagree.** Passing Cell 4’s legacy summary to the grader raised `KeyError('n')`. Four promotion rules also raised `KeyError` on the real v4 benchmark. Separately, a malformed support of `91.9` passed the `53/91` floor because extraction truncated it to `91`. Cell 4 also copies the frozen model hashes into its report without comparing them to the evaluated files. [Cell 4](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/colab_cells_v4_1.py:1113) · [Grader](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/eval_v4_1_benchmark.py:61)
3. **Resume loses the Pilot epoch’s timing fields.** The timers cover the requested operations, and both JSON copies receive the measurements. However, `last.pt` is saved before those fields are added. Resume reloads history from that checkpoint and overwrites `history.json` on the next save. [Checkpoint write](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:3623) · [Resume](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:3334)

**Verification:** 13 read-only Phase 3 tests passed in this review. The saved log records 219 targeted passes, passing targeted Ruff and mypy, and matching immutable pins. Full pytest recorded 1,633 passed, three archived-artifact failures, and four skips. Full Ruff recorded 31 waived legacy findings. [Verification log](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/phase1-2-recheck-verification.log)

No **CRITICAL** issue found. Hold the handoff until the corrected staged notebook and grader pass an end-to-end check on their actual output. No upload or paid L4 run was performed.