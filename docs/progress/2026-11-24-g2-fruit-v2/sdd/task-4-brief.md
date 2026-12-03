### Task 4: Build dữ liệu v2 và audit

**Files:**
- Create: `docs/progress/2026-11-24-g2-fruit-v2/audit.md`, `docs/progress/2026-11-24-g2-fruit-v2/progress.md`
- Output: `.scratch/g2-fruit-v2/build/{manifest.csv,g2-fruit-data.zip,g2-fruit-test.zip}` (`KEEP_REUSE`, ghi inventory trước)

**Interfaces:**
- Consumes: Task 1–3.
- Produces: `manifest.csv` v2 và hai zip, dùng cho Task 5.

- [ ] **Step 1: Build.** Chạy `python -m ai.prepare_fruit build --sources infra/data/fruit-v2/sources.json --classes infra/data/fruit-v2/classes.json --seed g2-fruit-v2 --test-source <mỗi nguồn test> --min-test-groups 5 ...`. Các cờ lá, âm, A4 và TFDD giữ như lệnh v1 trong `docs/progress/2026-11-20-g2-fruit/progress.md`. Lớp âm test: rút từ phần pool âm chưa dùng ở v1 với seed v2, loại mọi SHA có trong manifest v1.
- [ ] **Step 2: Kiểm.** Một script tạm trong scratchpad in ra các số sau, và mỗi số phải đúng như kỳ vọng:
  - 0 cặp rò rỉ giữa 4 split.
  - 0 SHA của test v2 có mặt trong manifest v1 hoặc test zip v1.
  - Mọi dòng test v2 thuộc nguồn `test` hoặc tập âm test mới.
  - Mỗi lớp quả có `>= 5` nhóm test, hoặc nằm trong danh sách report-only.
  - Mọi tầng `(class, source)` có từ 3 nhóm trở lên đều có mặt ở cả hai tập val.
- [ ] **Step 3: Ghi `audit.md`.** Bảng dòng và nhóm theo split × lớp × nguồn, license từng nguồn, số cặp gần trùng đã gộp, SHA-256 ba tệp.

