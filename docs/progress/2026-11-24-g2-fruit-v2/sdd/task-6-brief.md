### Task 6 (HITL): Chốt gate v2 trước khi mở test

**Files:**
- Modify: `_bmad-output/initiative-g2-fruit/tickets/epic-fruit-model/epic-fruit-model.md` (Notes, Decision mới, giữ Decision v1)

- [ ] **Step 1 (HITL): Người dùng chốt gate v2.** Đề xuất:
  1. `macro_f1_fruit` F2 `>=` F0.
  2. `group_recall` mỗi lớp quả có `test_groups >= 5` phải `>= 0.60`. Lớp report-only chỉ báo cáo. `recall` theo dòng cũng chỉ báo cáo.
  3. Tỷ lệ nhận nhầm `not_tomato_fruit` phần lá cà chua `<= 0.10`.
  4. `coverage_in_domain >= 0.70`.

  Ghi SHA-256 của `g2-fruit-test.zip` v2 vào Decision.

