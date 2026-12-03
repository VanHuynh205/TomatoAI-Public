### Task 7 (HITL): Chạy Colab v2, đánh giá, quyết định promote

**Files:**
- Create: `docs/progress/2026-11-24-g2-fruit-v2/report.md`; `ai/artifacts/g2-fruit-v2-f2/` và `TomatoAI-Public/MODEL_CARD-fruit.md` chỉ khi promote
- Modify: hằng `DEFAULT_FRUIT_MODEL_BUNDLE` ở Task 10 v1 thành `"ai/artifacts/g2-fruit-v2-f2"` chỉ khi promote

- [ ] **Step 1:** Chạy preflight, upload, train trên Colab T4. Tải `g2-fruit-train-results.zip` về `.scratch/g2-fruit-v2/colab-results/` (`KEEP_EVIDENCE`).
- [ ] **Step 2:** So SHA-256 với dòng `G2_FRUIT_PHASE1_FROZEN`. So SHA từng tệp bundle với `frozen-model.json`. Chạy `validate_cnn_gru_export(bundle, require_trained=True, class_ids=None)` cho F0 và F2.
- [ ] **Step 3:** Chạy cell eval, tải `g2-fruit-test-results.zip` và so SHA với `G2_FRUIT_PHASE2_DONE`.
- [ ] **Step 4:** Chạy `fruit_colab.py parity` cho F0 và F2, kỳ vọng `max_abs_logit_diff <= 1e-4`.
- [ ] **Step 5:** Viết `report.md` theo khung `docs/progress/2026-11-20-g2-fruit/report.md`, thêm cột `group_recall` và `test_groups`. Đạt gate thì chép bundle và viết model card, ghi công từng nguồn Roboflow kèm license. Trượt thì ghi "không promote" kèm số liệu, giữ bundle smoke.
