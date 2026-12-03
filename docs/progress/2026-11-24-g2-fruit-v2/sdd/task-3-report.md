# Task 3 report: khóa test theo nguồn `test`, chia val phân tầng

Status: DONE

## Thay đổi

`ai/prepare_fruit.py`:

- `_group_components(rows, fields) -> dict[group, rep]`: helper union-find dùng chung, rep là tên nhóm nhỏ nhất của thành phần. `lock_test_groups` dùng nó với `group/original_sha256/sha256/path` như trước. `stratified_three_way_split` dùng nó với `sha256/original_sha256/normalized_sha256/path` như `build_three_way_split`. Logic union-find cũ trong `lock_test_groups` đã được thay bằng helper này, không còn bản chép.
- `lock_test_groups(..., holdout_sources=(), test_sources=(), never_test_shas=(), min_test_groups=5)`. `holdout_sources` giờ có mặc định `()`. Khi `test_sources` khác rỗng:
  1. Khóa mọi thành phần mà mọi dòng thuộc `test_sources`. Thành phần lẫn nguồn test và train bị chặn, không vào test.
  2. Lớp nào có ít hơn `min_test_groups` nhóm đã khóa thì được bù tới `min(len, max(min_test_groups, round(fraction*len)))` theo `(_det_hash(seed, g), g)`. Chỉ bù từ thành phần không chạm nguồn test và không có dòng nào có `sha256`/`original_sha256` thuộc `never_test_shas`.
  3. Có thêm `holdout_sources` hoặc `forced_test_groups` thì `ValueError`. `min_test_groups` phải là int >= 1.
  Nhánh v1 (không có `test_sources`) giữ nguyên thuật toán, ngưỡng 3 nhóm/lớp.
- `stratified_three_way_split(rows, *, seed, ratios=(0.74, 0.13, 0.13)) -> dict[group, split]`. Thành phần thuộc mọi tầng `(class_id, source)` mà dòng của nó chạm tới. Thứ tự thành phần là `(_det_hash(seed, rep), rep)`, nên kết quả không phụ thuộc thứ tự dòng.
  - Lượt 1: duyệt tầng theo thứ tự sort. Tầng nào có >= 3 thành phần mà chưa có `val_select`/`val_calib` thì gán thành phần tự do đầu tiên. Không còn thành phần tự do thì `ValueError` thay vì lặng lẽ tạo tầng thiếu val.
  - Lượt 2: mỗi thành phần còn lại vào split có điểm thiếu hụt lớn nhất, cộng qua các tầng của nó: `ratio*(n+1) - count`. Hòa thì ưu tiên train, rồi val_select, rồi val_calib.
  - Kiểm `ratios` giống `build_three_way_split`.
- `read_v1_test_shas(path) -> set[str]`: đọc CSV manifest, lấy `sha256` và `original_sha256` khác rỗng của các dòng `split == "test"`. File không tồn tại hoặc thiếu cột `split/sha256/original_sha256` thì `ValueError`.
- `build_rows(..., test_sources=(), never_test_shas=(), min_test_groups=5, report_only_classes=())`: kiểm `report_only_classes` thuộc `classes` (ValueError nếu không), truyền tham số cho `lock_test_groups`. Khi có `test_sources`: báo `ValueError` liệt kê lớp (trong `classes`) có ít hơn `min_test_groups` nhóm test, kèm số nhóm, trừ lớp report-only. Sau đó gọi `stratified_three_way_split`. Không có `test_sources` thì vẫn gọi `ai.cnn_gru_train.build_three_way_split`. Kiểm leakage và guard "classes without train rows after test lock" vẫn chạy ở cả hai nhánh.
- `run_build(..., v1_manifest=None, min_test_groups=5, report_only_classes=())`: `test_sources` là các id có `role == "test"`. `never_test_shas` đọc từ `v1_manifest`. Truyền `v1_manifest` khi không có nguồn test nào thì `ValueError`.
- Minor hoãn từ Task 2: khi `cross_source_dedupe`, tên trong `forced_test_groups` giờ đi qua `group_remap.get(g, g)`. Nhóm forced do `target_spot_test_date`/`force_test_tfdd_mold` vốn đã đọc `rec.group` sau remap.
- CLI `build`: thêm `--v1-manifest <path>`, `--min-test-groups` (mặc định 5), `--report-only-class` (lặp được). `--seed` mặc định vẫn là `g2-fruit-v1`.

`tests/ai/test_prepare_fruit.py`: thêm 7 test.

- `test_test_sources_lock_only_pure_components`
- `test_test_sources_fill_missing_class_excluding_v1_test` (kèm kiểm khi đảo thứ tự dòng)
- `test_test_sources_reject_mixed_holdout_args`
- `test_build_rows_requires_min_test_groups` (kèm kiểm report-only và lớp report-only không hợp lệ)
- `test_stratified_split_covers_every_stratum` (đảo thứ tự dòng, hai nhóm chung sha nhận cùng split, `_count_leakage_pairs == 0`, tỉ lệ train 0.6–0.8)
- `test_read_v1_test_shas_collects_test_rows`
- `test_run_build_passes_test_sources_from_role`: kiểm wiring role, v1-manifest, min/report-only, lỗi khi thiếu nguồn test, và forced group được remap. Test spy `build_rows`.

## TDD

RED, chạy `-k "test_sources or min_test_groups or stratified or v1_test_shas"` trước khi sửa code: 6 failed. Lý do: `TypeError: lock_test_groups() got an unexpected keyword argument 'test_sources'` (3), `TypeError: build_rows() ... 'test_sources'` (1), `ImportError` cho `stratified_three_way_split` và `read_v1_test_shas`.

GREEN: sau khi sửa, 6 passed. Test wiring `run_build` viết sau phần cài đặt. Tôi kiểm nó bằng cách tạm bỏ dòng remap forced: test fail (1 failed), khôi phục thì pass.

## Bộ test

- Baseline trước khi sửa: `tests/ai/test_prepare_fruit.py tests/ai/test_fruit_colab.py tests/ai/test_cnn_gru_train.py` cho 95 passed, 1 skipped (cộng 6 test mới đang fail).
- Sau khi sửa: 102 passed, 1 skipped. Test skip là test có sẵn.
- `ruff check`: All checks passed. `ruff format --check`: 2 files already formatted. `mypy --follow-imports=silent ai/prepare_fruit.py`: Success.

## Tự review

- v1 không đổi: nhánh không có `test_sources` giữ ngưỡng, thứ tự candidate và `build_three_way_split`. Test e2e `run_build` v1 có sẵn vẫn pass. Repo không có git nên tôi không so được byte của bundle v1 thật. Bằng chứng duy nhất là các test v1 hiện có.
- Không sửa `ai/cnn_gru_train.py`. Không thêm dependency.
- `ruff format` chạy trên cả hai file. Lần chạy đầu báo "2 files reformatted". Tôi không xác định được ngoài code mới còn có dòng nào bị đổi định dạng hay không, vì không có git diff.

## Rủi ro và lưu ý

1. Ở chế độ test-source, mọi nhóm forced đều bị từ chối. Vì vậy lệnh v2 không được truyền `--forced-test-group`, `--target-spot-test-date`, `--force-test-tfdd-mold`, `--a4-leaf-test-limit` hay `--test-negative-limit`: mấy cờ này đưa nhóm vào `effective_forced` nên sẽ gây `ValueError`. Negative test (`not_tomato_fruit`) ở v2 đến từ bước bù, lấy từ các nhóm negative chính.
2. Kiểm min-test-groups chạy trên mọi lớp trong `classes`, kể cả lớp không có dòng nào. Lớp hoàn toàn vắng mặt cũng bị báo lỗi, trừ khi nằm trong `--report-only-class`.
3. Thành phần thuần nguồn test được khóa vào test kể cả khi chứa SHA thuộc `never_test_shas`. `never_test_shas` chỉ giới hạn bước bù, đúng như brief viết. Ảnh test v1 trùng ảnh của nguồn test mới thì vẫn vào test v2.
4. `stratified_three_way_split` báo `ValueError` khi một tầng >= 3 thành phần không còn thành phần tự do để nhận val. Trường hợp này chỉ xảy ra khi các thành phần trải nhiều tầng một cách bất thường. Tôi chọn báo lỗi thay vì để tầng thiếu val.
5. Receipt/bundle hash chưa ghi `test_sources`, `min_test_groups` hay `report_only_classes`. Brief không yêu cầu.
