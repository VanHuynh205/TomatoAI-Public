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

### Task 1 (HITL): Chọn và nhập nguồn Roboflow

**Files:**
- Create: `infra/data/fruit-v2/sources.json`, `infra/data/fruit-v2/classes.json` (chép từ fruit-v1, không sửa lớp)
- Create: `docs/progress/2026-11-24-g2-fruit-v2/source-survey.md`, `docs/progress/2026-11-24-g2-fruit-v2/scratch-inventory.csv`
- Modify: `ai/prepare_fruit.py:45-58` (`_ALLOWED_SOURCE_KEYS` thêm `"role"`), `ai/prepare_fruit.py:96-110` (`SourceConfig.role: Literal["train", "test"]`, mặc định `"train"` khi thiếu)
- Test: `tests/ai/test_prepare_fruit.py`

**Interfaces:**
- Produces: `load_sources_config(path)["<id>"]["role"]` luôn có giá trị `"train"` hoặc `"test"`.

- [ ] **Step 1: Khảo sát ứng viên.** Từ `C:\Users\admin\Downloads\dataset-benh-tren-qua-ca-chua.md` xét bộ 9 lớp (Mold, Late_Blight, Blossom_End_Rot, Healthy_Tomato), Mendoza và Toma Thorough. Với mỗi dự án ghi vào `source-survey.md`: URL, phiên bản, license, số ảnh gốc theo lớp quả của ta, có tăng cường hay không và nghi trùng với TFDD v3 hay không. TFDD v3 cũng là một dự án Roboflow (`tomato-fruit-diseases-detection-uwa4c` v3).
- [ ] **Step 2 (HITL): Người dùng chọn vai trò.** Mỗi nguồn được chọn mang `role` `train` hoặc `test`. Tiêu chí cho nhóm nguồn `test`: gộp lại có ít nhất 5 nhóm ảnh gốc độc lập cho mỗi lớp trong 7 lớp quả, hoặc người dùng chấp nhận ghi lớp thiếu là "chỉ báo cáo" trong gate v2 (Task 6). Người dùng tải export YOLO vào `.scratch/g2-fruit-v2/raw/<source_id>/`. Ghi inventory `KEEP_REUSE` trước khi tải.
- [ ] **Step 3: Test thất bại** `test_load_sources_config_role`: `role` thiếu thì trả `"train"`, `"test"` giữ nguyên, `"holdout"` báo `ValueError` có chữ `role`.
- [ ] **Step 4: Chạy** `.venv-dev/Scripts/python.exe -m pytest tests/ai/test_prepare_fruit.py -q -p no:cacheprovider -k role`, kỳ vọng FAIL.
- [ ] **Step 5: Thêm `role`** vào `_ALLOWED_SOURCE_KEYS`, `SourceConfig` và phần kiểm trong `load_sources_config`.
- [ ] **Step 6: Chạy lại,** kỳ vọng PASS. Viết `sources.json` v2 gồm 4 nguồn v1 (`role: "train"`) cộng các nguồn mới, mỗi nguồn có `label_map` về 8 lớp. Chạy `python -m ai.prepare_fruit intake` và `audit` với `--sources infra/data/fruit-v2/sources.json`.

