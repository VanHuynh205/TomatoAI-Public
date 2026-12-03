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

### Task 5: Gói Colab v2 và metric theo nhóm

**Files:**
- Modify: `docs/progress/2026-11-20-g2-fruit/fruit_colab.py`. Đổi `RUN_ID`/`SEED` thành `"g2-fruit-v2"`, `WORKDIR = "/content/g2-fruit-v2-run"`, `BUNDLE_DIR = ROOT / ".scratch/g2-fruit-v2/colab-bundle"`, `NOTEBOOK_PATH = ROOT / "ai/notebooks/g2-fruit-v2-colab.ipynb"`. `REPORT_DIR` trỏ `docs/progress/2026-11-24-g2-fruit-v2/`. Đường dẫn data theo Task 4.
- Modify: phần tính `per_class` trong `_EVAL_SCRIPT` (khoảng dòng 423-434)
- Test: `tests/ai/test_fruit_colab.py`

**Interfaces:**
- Consumes: manifest và zip của Task 4.
- Produces: `per_class[c]` có thêm `test_groups: int` và `group_recall: float | None`. `group_recall` là trung bình qua các nhóm (group) của tỷ lệ dòng đúng và được nhận trong nhóm đó. `test-metrics.json` có thêm `macro_group_recall_fruit`.

- [ ] **Step 1: Test thất bại.**
  - `test_eval_group_recall_weights_each_group_once`: một lớp có nhóm g1 với 10 dòng đúng và nhóm g2 với 1 dòng sai thì `recall == 10/11`, `group_recall == 0.5`, `test_groups == 2`. Test chạy hàm metric trích từ `_EVAL_SCRIPT` trên CSV tổng hợp.
  - Sửa `test_registration_scales_samples_to_small_dataset`: kỳ vọng `run_id == seed == "g2-fruit-v2"`.
- [ ] **Step 2: Chạy** `pytest tests/ai/test_fruit_colab.py -q -p no:cacheprovider`, kỳ vọng FAIL đúng 2 test trên.
- [ ] **Step 3: Cài đặt.** Tách khối metric trong `_EVAL_SCRIPT` thành hàm `fruit_metrics(records, classes) -> dict` để test gọi được, rồi thêm hai trường trên. Đổi các hằng số theo Files.
- [ ] **Step 4: Chạy lại,** kỳ vọng PASS cả 10+ test. Chạy `ruff` và `mypy --follow-imports=silent` trên `fruit_colab.py`.
- [ ] **Step 5: Build gói.** Chạy `fruit_colab.py build`. Ghi `registration.json` v2 (samples/epoch theo `n_train` mới; báo lỗi capacity nếu sampler không đủ), code zip, parts và notebook. Chạy smoke CPU 1 epoch F2 như Task 6 v1 (`artifact_kind="fixture"`).

