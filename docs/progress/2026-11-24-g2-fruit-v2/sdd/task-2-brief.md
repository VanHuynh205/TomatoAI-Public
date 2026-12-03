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

### Task 2: Gộp nhóm ảnh gần trùng giữa các nguồn

**Files:**
- Modify: `ai/prepare_fruit.py` (thêm hàm cạnh `_cluster_physical_scenes`, gọi trong `run_build` sau bước gom cảnh theo nguồn)
- Test: `tests/ai/test_prepare_fruit.py`

**Interfaces:**
- Produces: `dhash64(image: Image.Image) -> int` và `cross_source_duplicate_groups(records: Sequence[_BuildRecord], *, max_hamming: int = 6) -> dict[str, str]` (map group cũ sang group gộp). Bản ghi của các nguồn khác nhau có dHash cách nhau `<= max_hamming` và qua `_verify_sift_homography` được gộp chung một group. Group gộp lấy tên `min()` của các group thành phần.

- [ ] **Step 1: Test thất bại.**
  - `test_dhash_stable_under_resize_and_jpeg`: ảnh 640×640 so với bản resize 320×320 cộng JPEG quality 70 có Hamming `<= 6`. Hai ảnh khác nội dung có Hamming `> 6`.
  - `test_cross_source_duplicates_share_group`: ảnh A thuộc nguồn `s_train` và bản crop 90% của A thuộc nguồn `s_test` cùng group sau khi gộp. Ảnh B khác nội dung giữ group riêng.
- [ ] **Step 2: Chạy** `pytest tests/ai/test_prepare_fruit.py -q -p no:cacheprovider -k "dhash or cross_source"`, kỳ vọng FAIL.
- [ ] **Step 3: Cài đặt.** `dhash64` dùng ảnh xám 9×8 của Pillow, bit `pixel[x] > pixel[x+1]`. Ứng viên lấy theo bucket 16 bit đầu để tránh so sánh mọi cặp. Ứng viên chỉ được gộp khi `_verify_sift_homography` đồng ý. Không cài thêm dependency.
- [ ] **Step 4: Chạy lại,** kỳ vọng PASS. Chạy toàn bộ `tests/ai/test_prepare_fruit.py`, kỳ vọng không có test cũ nào đổi kết quả.

