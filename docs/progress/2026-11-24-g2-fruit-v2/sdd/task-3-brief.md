# Plan header (Global Constraints + Review Focus)
## Bối cảnh từ v1

- F2 trượt gate điều kiện 2. Recall test: early_blight 0.500, late_blight 0.227, mold 0.467, sunburn 0.571.
- Lỗi tập trung ở `tfdd_v3`. Trên test, mỗi lớp bệnh của nguồn này chỉ có 1–2 nhóm cảnh vật lý, nhưng có 8–33 dòng do Roboflow tăng cường 3× và một ảnh có nhiều hộp. Metric tính theo dòng nên một quả cà chua quyết định cả lớp.
- Train có 2–4 nhóm `tfdd_v3` cho mỗi lớp bệnh. `val_select`/`val_calib` không có `tfdd_v3` cho blossom_end_rot, early_blight, mold. Ngưỡng 0.9548 vì vậy được chọn mà không thấy ảnh ngoài đồng kiểu TFDD.
- Người dùng chốt ngày 24/11/2026: test v2 lấy từ nguồn mới và gộp test v1 vào train. Được thêm nguồn Roboflow sau khi kiểm license.

## Global Constraints

- `run_id` và seed: `g2-fruit-v2`. Không dùng lại `g2-fruit-v1` cho bất kỳ đầu ra nào.
- Danh sách lớp giữ nguyên 8 lớp của `infra/data/fruit-v1/classes.json`, lớp cuối là `not_tomato_fruit`. Contract app (T9–T12) không đổi.
- Không đổi bundle, ngưỡng hay test của G2 lá. `ai/cnn_gru_train.build_three_way_split` giữ nguyên hành vi. Split phân tầng mới nằm trong `ai/prepare_fruit.py`.
- Raw bất biến dưới `.scratch/g2-fruit-v2/raw/<source_id>/`. Ghi inventory trước khi tạo file trong `.scratch/` (AGENTS.md).
- Mỗi nguồn mới phải có `license` kiểm được trên trang dự án Roboflow ở đúng phiên bản tải. Nguồn không ghi license thì không dùng.
- Agent không nhập API key Roboflow. Người dùng tự tải bản export YOLO.
- Gate v2 phải chốt trước khi chạy cell eval. Không đổi ngưỡng sau khi đã mở test v2.
- Không đánh giá model v2 trên `g2-fruit-test.zip` v1 để ra quyết định promote.

## Review Focus

1. Một ảnh của nguồn `test` trùng hoặc gần trùng (resize, nén lại, crop Roboflow) với ảnh của nguồn `train`. Kỳ vọng: cả thành phần đó ra khỏi test và đi vào train/val. Task 2 và Task 3 có test cho trường hợp này.
2. Nguồn `test` có ít hơn 5 nhóm cho một lớp quả. Kỳ vọng: `build_rows` báo lỗi nêu tên lớp, không lặng lẽ tạo test thiếu lớp. Task 3 có test.
3. Một tầng (lớp, nguồn) có từ 3 nhóm trở lên mà không nhóm nào vào `val_select` hoặc `val_calib`. Kỳ vọng: không xảy ra; mỗi tầng như vậy có ít nhất 1 nhóm ở mỗi tập val. Task 3 có test.
4. Lớp có nhiều dòng nhưng ít nhóm, ví dụ 33 dòng trong 1 nhóm. Kỳ vọng: `group_recall` tính mỗi nhóm một phiếu và khác `recall` theo dòng. Task 5 có test.
5. `fruit_colab.py build` chạy lại trên dữ liệu v1. Kỳ vọng: từ chối vì `inputs_sha256` không khớp lock v2, không ghi đè bundle v1. Task 5 có test qua guard stale lock sẵn có, tham số theo RUN_ID mới.

---

### Task 3: Khóa test theo nguồn `test`, chia val phân tầng

**Files:**
- Modify: `ai/prepare_fruit.py:1084-1161` (`lock_test_groups`), `ai/prepare_fruit.py:1390-1510` (`build_rows`), `ai/prepare_fruit.py:2971-3046` (CLI)
- Test: `tests/ai/test_prepare_fruit.py`

**Interfaces:**
- Consumes: `role` (Task 1), group đã gộp (Task 2).
- Produces:
  - `lock_test_groups(..., test_sources: Collection[str] = (), never_test_shas: Collection[str] = (), min_test_groups: int = 5)`. Khi `test_sources` khác rỗng:
    1. Khóa mọi thành phần có toàn bộ dòng thuộc `test_sources`.
    2. Với mỗi lớp (kể cả `not_tomato_fruit`) có ít hơn `min_test_groups` nhóm đã khóa, bù thành phần theo thứ tự `_det_hash(seed, group)` tới `min(len(nhóm lớp), max(min_test_groups, round(fraction * len(nhóm lớp))))`. Chỉ bù từ thành phần không chứa dòng nào có `sha256` hoặc `original_sha256` thuộc `never_test_shas`.
    3. Truyền thêm `holdout_sources` hoặc `forced_test_groups` thì báo `ValueError`.
  - Quyết định 24/11/2026 (người dùng): không nguồn Roboflow nào có sunburn/target_spot, nên lớp thiếu nhóm từ nguồn test được bù từ nhóm train/val v1. `never_test_shas` là SHA của mọi dòng `split == "test"` trong manifest v1, để 626 dòng test v1 không quay lại test.
  - `stratified_three_way_split(rows, *, seed: str, ratios=(0.74, 0.13, 0.13)) -> dict[str, str]`. Thành phần nhóm lấy theo `sha256`/`original_sha256`/`path` giống `build_three_way_split`. Trong mỗi tầng `(class_id, source)` có từ 3 thành phần trở lên, có ít nhất 1 thành phần vào `val_select` và 1 vào `val_calib`, thứ tự quyết định bằng `_det_hash(seed, group)`.
  - `build_rows(..., test_sources=(), never_test_shas=(), min_test_groups: int = 5, report_only_classes: Collection[str] = ())` truyền tiếp cho `lock_test_groups`, rồi báo `ValueError` liệt kê các lớp còn ít hơn `min_test_groups` nhóm test, trừ lớp trong `report_only_classes`. Chỉ kiểm khi `test_sources` khác rỗng.
  - `run_build` lấy `test_sources` từ các nguồn có `role == "test"` (Task 1), không có cờ `--test-source`. CLI thêm `--v1-manifest <path>` (đọc SHA của dòng `split == "test"` thành `never_test_shas`), `--min-test-groups`, `--report-only-class` (lặp được). `--seed` mặc định vẫn là `g2-fruit-v1` để lệnh v1 tái tạo được; lệnh v2 truyền `--seed g2-fruit-v2`.

- [ ] **Step 1: Test thất bại.**
  - `test_test_sources_lock_only_pure_components`: thành phần chỉ gồm dòng `s_test` nằm trong test. Thành phần lẫn `s_test` và `s_train` nằm ngoài test. Lớp đã có `>= min_test_groups` nhóm từ `s_test` thì không nhóm `s_train` nào của lớp đó vào test.
  - `test_test_sources_fill_missing_class_excluding_v1_test`: lớp `fruit_sunburn` không có dòng `s_test`, có 10 nhóm `s_train`, 3 nhóm trong đó chứa SHA thuộc `never_test_shas`. Kết quả: đúng 5 nhóm sunburn trong test, không nhóm nào chứa SHA của `never_test_shas`. Kết quả không đổi khi đảo thứ tự dòng.
  - `test_test_sources_reject_mixed_holdout_args`: truyền cả `test_sources` và `holdout_sources` thì `ValueError`.
  - `test_build_rows_requires_min_test_groups`: một lớp có 4 nhóm test với `min_test_groups=5` thì `ValueError` nêu tên lớp. Thêm lớp đó vào `report_only_classes` thì pass.
  - `test_stratified_split_covers_every_stratum`: tầng `(fruit_mold, tfdd_v3)` có 4 nhóm thì có `>= 1` nhóm ở `val_select` và `>= 1` ở `val_calib`. Kết quả không đổi khi đảo thứ tự dòng. Không có rò rỉ (`_count_leakage_pairs == 0`).
- [ ] **Step 2: Chạy** `-k "test_sources or min_test_groups or stratified"`, kỳ vọng FAIL.
- [ ] **Step 3: Cài đặt** theo Interfaces. `build_rows` gọi `stratified_three_way_split` khi `test_sources` khác rỗng; khi rỗng vẫn gọi `build_three_way_split` để v1 không đổi. Guard "lớp không có dòng train" sẵn có vẫn chạy.
- [ ] **Step 4: Chạy lại,** kỳ vọng PASS. Chạy cả `tests/ai/`: test v1 và G2 lá giữ nguyên kết quả.

