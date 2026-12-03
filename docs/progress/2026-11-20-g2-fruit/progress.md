# Tiến độ triển khai G2-quả

Ngày cập nhật: 22/11/2026. Kế hoạch gốc: [2026-11-20-g2-fruit.md](../../superpowers/plans/2026-11-20-g2-fruit.md). Workspace `DoAnCN_CaChua` không khởi tạo Git, nên nhóm phát triển lưu mốc kiểm chứng từng task tại tệp này.

## Epic 1 (`epic-fruit-data`, R1): Task 1, thư viện crop và intake quả

Trạng thái: `DONE`.

### Tệp đích, điều phối đa mô hình và kỹ năng áp dụng

Nhóm thực thi hoàn tất hai tệp mới: `ai/prepare_fruit.py` (383 dòng ở Task 1, xử lý intake, cắt khung quả và kiểm kê dữ liệu thô) và `tests/ai/test_prepare_fruit.py` (29 hàm kiểm thử, sinh 36 ca chạy thực tế sau parametrize).

Phiên làm việc phối hợp song song `/swarm` và `/boost`: `tdd-tests` trên `claude-sonnet-4-6` viết kiểm thử pha RED (`ModuleNotFoundError: No module named 'ai.prepare_fruit'`), `/boost` `DeepCoder` cài đặt `ai/prepare_fruit.py` ở pha GREEN, `verifier` trên `claude-opus-4-6-thinking` rà soát bảo mật và chạy kiểm chứng độc lập ở Wave 3, `checkpoint-docs` trên `gemini-4-carbon-high` khởi tạo và cập nhật hồ sơ tiến độ, và `monitor` giám sát trạng thái swarm.

Kỹ năng áp dụng: `writing-plans`, `native_swarm`, `swarm_pane`, `swarm_monitor`, `/boost` (`DeepCoder`), `test-driven-development`, `ponytail`, `modern-python`, `open-code-review-delegate`, `verification-before-completion`, `stop-slop`, `humanizer`.

### Giao diện và chốt bảo mật Task 1 trong `ai/prepare_fruit.py`

Module tái dùng `ai.artifacts._local` để chặn đường dẫn mạng (UNC, URL) trên cả 6 đầu vào `Path`, gọi `ai.data._decode_rgb` để chống decompression bomb kèm xoay ảnh theo EXIF trước khi tính tọa độ cắt, làm tròn `round(..., 9)` trước `math.floor`/`math.ceil` và băm SHA-256 bằng `hashlib.file_digest`. Với XML VOC, parser `expat` chặn `<!DOCTYPE`, `<!ENTITY` và parameter entity, đồng thời giới hạn kích thước tệp ở `_XML_LIMIT = 1_000_000` byte. Khi duyệt cây thư mục và mở tệp, `_is_reparse` và `_open_regular_file` loại trừ symlink, junction, reparse point Windows cùng kiểm tra `O_NOFOLLOW` và inode để chặn TOCTOU.

- `FruitSample`: frozen dataclass lưu `(source: str, raw_path: str, raw_sha256: str, box_index: int | None, raw_label: str, image: PIL.Image.Image)`.
- `crop_yolo(image_path: Path, label_path: Path, names: Sequence[str], *, pad: float = 0.10, source: str) -> list[FruitSample]`: đọc nhãn YOLO TXT chuẩn hóa `cls cx cy w h`, xoay EXIF trước khi cắt, nới mỗi cạnh theo tỷ lệ `pad` và kẹp tọa độ trong biên ảnh.
- `crop_voc(image_path: Path, xml_path: Path, keep: set[str], *, pad: float = 0.10, source: str) -> list[FruitSample]`: đọc XML Pascal VOC qua `xml.etree.ElementTree` sau bước lọc DTD/ENTITY của `expat`, giữ các `<object><name>` thuộc `keep`, nới khung `pad` và kẹp biên.
- `folder_samples(root: Path, mapping: Mapping[str, str], *, source: str) -> list[FruitSample]`: quét ảnh theo thư mục con khớp khóa trong `mapping`, giữ tên thư mục gốc ở `raw_label`, đặt `box_index = None` và bỏ qua thư mục ngoài ánh xạ hoặc tệp không phải ảnh.
- `raw_inventory(root: Path) -> list[dict[str, str]]`: duyệt `root`, trả về danh sách `{"path", "bytes", "sha256"}` của các tệp thường và bỏ qua symlink hoặc junction.

### Kết quả kiểm chứng Task 1 (Wave 3)

`@verifier` (`claude-opus-4-6-thinking`) chạy độc lập toàn bộ phép kiểm tra và đối chiếu danh mục S1 đến S11 cùng Q1 đến Q8, kết luận `PASS` (không có lỗi, không hồi quy, không cần thêm test bổ sung):

- `pytest tests/ai/test_prepare_fruit.py -v`: `35 passed, 1 skipped` trong `5.90s`. Ca skip duy nhất là `test_raw_inventory_skips_symlinks` do Windows sandbox không cấp quyền tạo `os.symlink`.
- `ruff check ai/prepare_fruit.py tests/ai/test_prepare_fruit.py`: `All checks passed!`.
- `ruff format --check ai/prepare_fruit.py tests/ai/test_prepare_fruit.py`: `2 files already formatted`.
- `mypy ai/prepare_fruit.py tests/ai/test_prepare_fruit.py` (`strict = true` trong `pyproject.toml`): `Success: no issues found in 2 source files`.
- Toàn bộ suite `tests/ai`: `3 failed, 1306 passed, 4 skipped` trong `269.91s`. Ba ca fail tồn tại sẵn từ trước do thiếu artifact cục bộ không lưu trong workspace: `test_candidate_split_guard.py::test_real_bryan_candidates_and_exact_byte_protections` (`FileNotFoundError: ai/artifacts/yolo26s-cls-v1/metadata.json`), `test_dinov3_v2_comparison.py::test_report_checks_frozen_exports_and_scores_locked_rows` (`FileNotFoundError: infra/derived/dinov3-colab-v1/model/classifier.safetensors`), và `test_master_exposure.py::test_real_ledgers_preserve_all_old_guards_and_new_review_reservations` (`ValueError: Invalid pinned metadata path: ai/artifacts/yolo26s-cls-v1/metadata.json`). Khi bỏ chọn 3 ca phụ thuộc artifact cục bộ này (1.310 ca được chọn), kết quả đạt `1306 passed, 4 skipped, 0 failed`.

## Epic 1 (`epic-fruit-data`, R1): Task 2, tải raw, audit lớp và chốt danh sách lớp

Trạng thái: `DONE` (Steps 1-4 và Steps 5-6 HITL hoàn tất ngày 22/11/2026).

### Tệp tạo mới và chỉnh sửa (Steps 1-6)

- `ai/prepare_fruit.py` (1017 dòng; giữ nguyên phần Task 1 ở dòng 1-429, bổ sung Task 2): thêm `TOM2024_AMBIGUOUS_FOLDERS`, `SourceConfig` (`TypedDict`), `audit_counts`, `load_review_csv`, `reviewed_folder_samples`, `load_sources_config`, `format_audit_markdown`, `run_intake`, `run_audit` và CLI `main` (`intake|audit --sources --out [--base-dir]`) ghi tệp nguyên tử qua `.pending`, `os.fsync` và `os.replace`.
- `tests/ai/test_prepare_fruit.py`: giữ nguyên 36 ca Task 1 và bổ sung 8 hàm kiểm thử (19 ca mới); chạy `pytest tests/ai/test_prepare_fruit.py -q` sau khi khóa cấu hình Wave 4 đạt `54 passed, 1 skipped in 5.88s` (1 ca skip do quyền symlink trên Windows).
- `infra/data/fruit-v1/sources.json`: cấu hình 4 nguồn đợt 1 (`tfdd_v3`, `yongbo_liu_v1`, `tom2024`, `leaf_fruit_swtt5wy2pr`, không dùng Roboflow); gộp `GrayMold_Fruit -> fruit_mold`; ghi rõ giấy phép từng nguồn và giữ nguyên xung đột `yongbo_liu_v1` (`CC BY 4.0` trên Mendeley Data/Hugging Face so với `CC BY-NC 4.0` trong bài báo Data in Brief Vol. 63, 112032); cập nhật `leaf_fruit_swtt5wy2pr` sang `domain="other"` cùng tên thư mục số nhiều (`Healthy Fruits`, `Target Spot Fruits`). Kiểm tra `load_sources_config` pass toàn bộ 4 nguồn.
- `infra/data/fruit-v1/tom2024-review.csv`: hoàn tất duyệt `447` ảnh thuộc ba thư mục mơ hồ của TOM2024 (`183` accept, `264` reject: `Alternaria` 84/238, `Sunburn` 39/12, `Tomato_late_blight` 60/14) và kiểm chứng bằng `load_review_csv`.
- `infra/data/fruit-v1/classes.json`: khóa `schema_version = 1` với 8 lớp hoạt động trong `class_ids` (`fruit_blossom_end_rot`, `fruit_early_blight`, `fruit_healthy`, `fruit_late_blight`, `fruit_mold`, `fruit_sunburn`, `fruit_target_spot`, `not_tomato_fruit` ở cuối) và 4 lớp hoãn trong `deferred` (`fruit_anthracnose`, `fruit_cracking`, `fruit_fruitworm`, `fruit_gray_mold`). Mọi ID khớp `ai.contracts.CLASS_ID_PATTERN`.
- `docs/progress/2026-11-20-g2-fruit/audit.md` và `_bmad-output/initiative-g2-fruit/tickets/epic-fruit-data/epic-fruit-data.md`: chuyển trạng thái sang `LOCKED`, lưu nguyên văn bảng `.scratch/g2-fruit/audit-counts.md`, bảng cảnh vật lý SIFT/EXIF, quyết định HITL `Decision (2026-11-22)` và hướng dẫn chia split cho Task 3.

### Kết quả `intake`, kiểm toán `.scratch` và dọn tệp tạm (Waves 1-6)

- `intake` (`.scratch/g2-fruit/raw-inventory.csv`, SHA-256 `b313593bfcc97cf2a28f78c1fca12420c4d921ee542a9e9c9dad06c8e0746a75`): ghi nhận `6,153` tệp thường trên 4 nguồn (`1,370,849,985` byte tổng cộng, `6,094` SHA-256 duy nhất, `0` trùng lặp chéo nguồn). Bổ sung `.scratch/g2-fruit/tfdd-orig-check/` (`288` ảnh gốc / `282` SHA-256 duy nhất, `377,465,489` byte, nhãn `KEEP_REUSE`) từ `Raw Data.zip` để gom nhóm cảnh vật lý ở Task 3.
- `audit` (`.scratch/g2-fruit/audit-counts.md`, `680` byte, SHA-256 `3e08f14393aa08883fb479996e0db0b8b44d0b475011e566933c372596acacef`): phản ánh đầy đủ số nhóm `raw_sha256` sau khi gộp `fruit_mold`.
- Dọn thư mục tạm và kiểm tra [scratch-inventory.csv](scratch-inventory.csv): xóa `DISPOSABLE` `.scratch/g2-fruit/downloads/` (`18` tệp, giải phóng `4,382,353,839` byte) và `.scratch/g2-fruit/review-sheets/` (`36` tệp, giải phóng `53,982,853` byte), gỡ `.venv/` thừa ở gốc dự án (`182` tệp, giữ nguyên `.venv-dev/`), và đối chiếu kích thước cùng SHA-256 của 5 thư mục `KEEP_REUSE` và 2 tệp `KEEP_EVIDENCE`.
- Điều phối đa mô hình Waves 1-6 cho Task 2 HITL (`/swarm` + `/boost`): `dl-tfdd`, `dl-leaf-fruit`, `dl-tom2024`, `dl-yongbo`, `t2-configs-merger`, `checkpoint-docs`, `monitor` (`gemini-4-hydrogen-xhigh`); `review-alternaria`, `review-sunburn`, `review-late-blight` (`gemini-4-neon-high`); `/boost` `DeepInvestigator` thực hiện kiểm toán cảnh vật lý SIFT và EXIF.

## Epic 2 (`epic-fruit-model`, R2-R4): Task 4, inference CNN-GRU đọc danh sách lớp từ bundle

Trạng thái: `DONE`.

### Tệp chỉnh sửa và hành vi đã cài đặt

- `ai/dinov3_inference.py`: bổ sung tham số `classes: Sequence[str] = CLASSES` cho `prediction_from_logits`. Hàm từ chối chuỗi/bytes truyền nhầm thay cho `Sequence`, danh sách dưới 2 lớp, phần tử rỗng hoặc trùng lặp, shape `logits` khác `(1, len(classes))`, `logits` không hữu hạn và giá trị kiểu `bool` ở `temperature`/`threshold`; coi `classes[-1]` là lớp âm và loại khỏi `top_k[:3]`.
- `ai/cnn_gru_inference.py`: bổ sung tham số `class_ids: Sequence[str] | None = CLASSES` cho `validate_cnn_gru_export` và `CnnGruPredictor`. Với mặc định `CLASSES`, hệ thống vẫn kiểm khớp đúng 9 lớp lá và từ chối bundle quả ở slot lá; khi truyền `class_ids=None`, hàm chấp nhận 3-64 mã lớp duy nhất khớp `CLASS_ID_PATTERN` có phần tử cuối bắt đầu bằng `not_tomato_`, trả thêm khóa `"class_ids": tuple[str, ...]` và giữ nguyên toàn bộ kiểm tra 3 tệp `CNN_GRU_FILES`, reparse point, digest SHA-256, giới hạn dung lượng, `require_trained` và `state_dict` strict. `CnnGruPredictor.class_ids` trả `self._all_class_ids[:-1]` và truyền `classes=self._all_class_ids` sang `prediction_from_logits`.
- `tests/ai/test_dinov3_inference.py`: giữ nguyên 4 test lá cũ, bổ sung `test_prediction_from_logits_supports_custom_classes` và `test_prediction_from_logits_rejects_mismatched_logits_or_invalid_classes`.
- `tests/ai/test_cnn_gru_inference.py`: giữ nguyên 6 test lá cũ, mở rộng helper `_write_cnn_gru_bundle(..., class_ids: Sequence[str] = CLASSES)` và bổ sung `test_leaf_default_still_rejects_fruit_bundle`, `test_fruit_bundle_loads_with_open_class_ids`, `test_open_class_ids_reject_invalid_lists` (5 ca parametrize `bad`), `test_prediction_from_logits_uses_given_negative_class`.
- Tương thích ngược và phụ thuộc: `DinoV3Predictor`, `DinoV2Predictor`, `ai/cnn_gru_train.py`, `desktop/server.py` và `desktop/release.py` tiếp tục giữ mặc định 9 lớp lá `CLASSES`. Kiểm tra AST import xác nhận `ai/prepare_fruit.py` chỉ dùng stdlib, `PIL`, `ai` (không có HTTP/download client) và `ai/cnn_gru_inference.py` chỉ dùng stdlib, `PIL`, `torch`, `safetensors`, `ai` (không có `transformers`, `timm`, `ultralytics`).

## Kiểm chứng và điều phối đa mô hình đợt Task 2 (Steps 1-4) + Task 4

`t2-t4-verifier` kiểm tra độc lập (read-only, 0 tệp sửa đổi), rà soát toàn bộ 10/10 tệp và đối chiếu checklist `#32`, kết luận `PASS` với 0 phát hiện Critical/High/Medium và 0 hồi quy:

- `pytest` trên 7 tệp (`tests/ai/test_prepare_fruit.py`, `tests/ai/test_cnn_gru_inference.py`, `tests/ai/test_dinov3_inference.py`, `tests/ai/test_dinov2_inference.py`, `tests/ai/test_cnn_gru_train.py`, `desktop/tests/test_server.py`, `desktop/tests/test_offline_release.py`): `100 passed, 1 skipped, 1 warning in 46.85s` (1 ca skip là `test_raw_inventory_skips_symlinks` do quyền tạo symlink trên Windows).
- `ruff check` trên 6 tệp Python đã chạm (`ai/prepare_fruit.py`, `ai/dinov3_inference.py`, `ai/cnn_gru_inference.py`, `tests/ai/test_prepare_fruit.py`, `tests/ai/test_cnn_gru_inference.py`, `tests/ai/test_dinov3_inference.py`): `All checks passed!`.
- `ruff format --check` trên cùng 6 tệp: `6 files already formatted`.
- `mypy` (`strict = true` theo `pyproject.toml`): `mypy ai/prepare_fruit.py tests/ai/test_prepare_fruit.py` đạt `Success: no issues found in 2 source files`; `mypy --follow-imports=silent` trên cả 6 tệp T2/T4 đạt `Success: no issues found in 6 source files`.

Phân công mô hình trong đợt Task 2 (Steps 1-4) + Task 4 (`/swarm` + `/boost`):

- `gemini-4-hydrogen-xhigh`: `t2-tests`, `t4-tests-cnngru`, `t4-tests-dinov3`, `t2-data-configs`, `t2-scratch-docs`, `checkpoint-docs`, `monitor`.
- `gemini-4-neon-high` + `/boost` `DeepCoder`: `t2-impl`, `t2-t4-verifier`, `DeepCoder` (cài đặt `ai/dinov3_inference.py` và `ai/cnn_gru_inference.py` cho Task 4).

## Epic 1 (`epic-fruit-data`, R1): Task 3, build manifest, split chống rò rỉ và gói Colab

Trạng thái: `DONE`.

### Tệp chỉnh sửa, API mới và cơ chế khôi phục dữ liệu

- `ai/prepare_fruit.py` (`3039` dòng; giữ nguyên phần Task 1-2 ở dòng 1-1023, bổ sung phần Task 3 ở dòng 1026-3039): thêm `MANIFEST_COLUMNS` (9 cột khớp schema `_load_manifest_rows`), `load_classes_config`, `lock_test_groups`, `negative_rows`, `build_rows`, `run_build` và nhánh CLI `build` trong `main`. Module gom cảnh vật lý qua `_cluster_physical_scenes`, dùng `_load_tfdd_recovered` khôi phục `217` crop sạch từ `163` ảnh gốc trong `.scratch/g2-fruit/tfdd-orig-check/` (ưu tiên bản không viền đen, ghép thêm `30` bản gốc lật ngang qua `_sift_extract(..., hflip=True)`), đặt `cv2.setRNGSeed(0)` trước `cv2.findHomography` trong `_verify_sift_homography`, và cô lập `15` tiền tố trùng tên chéo lớp/split (`1091..1123`) bằng khóa `(top_part, rf_prefix, label_tuple)` ở `_load_tfdd_recovered` cùng `(source, class_id, posix_parent, rf_prefix)` ở `build_rows`. Khi đóng gói zip, module ghi qua `.pending`, `os.fsync` và `os.replace`, giới hạn dung lượng đọc member zip bằng `_IMAGE_ZIP_LIMIT = 50_000_000` qua `_read_zip_bounded` trong `_render_png_bytes` và chặn reparse point trong `_records_from_neg_rows`.
- `tests/ai/test_prepare_fruit.py` (`1929` dòng; giữ nguyên `38` hàm / `55` ca Task 1-2, bổ sung `7` hàm Task 3 nâng tổng số lên `45` hàm / `62` ca): thêm `test_augmented_siblings_share_group_and_split`, `test_test_groups_never_appear_in_train_manifest`, `test_lock_test_groups_holds_out_whole_source_and_min_three_groups`, `test_negative_rows_relabel_leaf_images`, `test_manifest_rejects_class_not_in_classes_json`, `test_load_classes_config_validates_schema` và `test_run_build_writes_atomic_zips_and_hashes`. Chạy `pytest tests/ai/test_prepare_fruit.py -q` sau khi sửa đạt `61 passed, 1 skipped` trong `6.78s` (1 ca skip do quyền tạo symlink Windows trong `test_raw_inventory_skips_symlinks`).

### Kết quả build thật `g2-fruit-v1` và kiểm kê `.scratch`

- Build thật xuất ra `2,652` hàng (`2,184` nhóm vật lý) chia đủ 8 lớp trên cả 4 split (`train = 1,444`, `val_select = 294`, `val_calib = 288`, `test = 626`), đạt `leakage_pairs = 0`, `>= 4` nhóm vật lý mỗi lớp trong `test` và `0` tệp `.pending`:
  - `.scratch/g2-fruit/colab-bundle/g2-fruit-data.zip`: `573,802,374` B (`SHA-256: 0e205c9281d7e799ed86aa7b9f62a66d6c0f7867f6a27ff3afde6598c4f04211`), `2,026` PNG.
  - `.scratch/g2-fruit/colab-bundle/g2-fruit-test.zip`: `184,698,320` B (`SHA-256: 6b4d07b00a0f3d37bfeb061ff2b8a5fac551dbd98fc62f3cfc75d8463ebb20b9`), `626` PNG.
  - `.scratch/g2-fruit/colab-bundle/bundle-hashes.json`: `5,061` B (`SHA-256: ff27ccc8b0c747d140ef2b31ca98b9276361bc644418aa49d7488d6f0fdf7e4d`).
- Nhóm cập nhật đủ 3 hàng `KEEP_EVIDENCE` trong [scratch-inventory.csv](scratch-inventory.csv) cùng số liệu phân bố chi tiết trong [audit.md](audit.md), và xác nhận 5 thư mục `KEEP_REUSE` cùng 2 tệp `KEEP_EVIDENCE` trước đó giữ nguyên SHA-256.

## Epic 2 (`epic-fruit-model`, R2-R4): Task 5, tham số hóa danh sách lớp trong train CNN-GRU

Trạng thái: `DONE`.

### Tệp chỉnh sửa và tương thích ngược

- `ai/cnn_gru_train.py` (`1810` dòng): thêm `_is_negative` (`class_id.startswith("not_tomato_")`), `_validate_classes` (yêu cầu 3-64 mã lớp duy nhất khớp `CLASS_ID_PATTERN` với phần tử cuối là lớp âm) và tham số `classes: Sequence[str] = CLASSES` cho `cnn_bigru_weights_strict`, `_compute_val_select_metrics`, `calibrate_and_export`, `CnnGruImageDataset`, `_load_manifest_rows` và `train_cnn_gru`. `_resolve_registration_experiment` đọc và kiểm tra `classes` từ registration JSON; `run_config` ghi thêm `"classes": list(active_classes)` để từ chối resume khi đổi danh sách lớp.
- Tương thích ngược G2 lá: hàm `build_three_way_split` giữ nguyên từng byte và các tham số mặc định giữ `CLASSES`. Trong `_compute_val_select_metrics`, nhánh `healthy` nhận các mã lớp kết thúc bằng `"healthy"`, còn khi thiếu `"bacterial_spot"` thì `precision_nonlab_bs` nhận `1.0` với chú thích `# shortcut: guardrail BS chỉ có nghĩa với lá`.
- `tests/ai/test_cnn_gru_train.py` (`1017` dòng; giữ nguyên `10` hàm / `12` ca lá cũ, bổ sung `6` hàm / `7` ca mới): thêm `test_registration_classes_flow_into_export`, `test_weights_strict_treats_not_tomato_fruit_as_negative_bucket`, `test_manifest_rejects_leaf_class_in_fruit_run` (2 ca parametrize `healthy`, `not_tomato_leaf`), `test_val_metrics_fruit_healthy_recall_and_bs_neutral`, `test_resolve_registration_experiment_validates_classes` và `test_resume_rejects_different_classes`.
- Chạy chéo với dữ liệu thật `g2-fruit-data.zip` (`1,444` hàng `train`, `samples = 1,856`, `total_cap = 1,904.15`): `_load_manifest_rows(..., verify_hashes=True, classes=fruit_classes)` kiểm khớp `2,026` PNG, và `cnn_bigru_weights_strict` cho tỷ trọng `field = 46.47%` (`60.32%` lớp quả), `other = 29.33%` (`38.07%` lớp quả, thấp hơn mức `43%`), `negative = 22.97%` và `controlled = 1.24%` (`1.61%` lớp quả).

## Kiểm chứng tổng hợp Wave 3 và điều phối đa mô hình (Task 3 + Task 5)

`t3-t5-verifier` hoàn tất rà soát read-only lần cuối (`Step A3`, 0 tệp tạo/sửa/xóa), kết luận `PASS` với 0 phát hiện Critical, High hoặc Medium (chỉ giữ 2 lưu ý mức Low không chặn về trường hợp biên `scene_cluster=True` khi `tfdd_raw_dir=None` và ngưỡng ngầm `negative_limit > 100` trong `ai/prepare_fruit.py`):

- `.venv-dev\Scripts\python.exe -m pytest tests/ai/test_prepare_fruit.py tests/ai/test_cnn_gru_train.py tests/ai/test_cnn_gru_colab.py tests/ai/test_cnn_gru_inference.py tests/ai/test_dinov3_inference.py tests/ai/test_dinov2_inference.py desktop/tests/test_server.py desktop/tests/test_offline_release.py -q`: `120 passed, 1 skipped, 1 warning in 80.64s (0:01:20)` (1 ca skip do quyền tạo symlink Windows trong `test_raw_inventory_skips_symlinks`).
- `.venv-dev\Scripts\python.exe -m ruff check` và `ruff format --check` trên `ai/prepare_fruit.py`, `tests/ai/test_prepare_fruit.py`, `ai/cnn_gru_train.py`, `tests/ai/test_cnn_gru_train.py`: `All checks passed!` và `4 files already formatted`.
- `.venv-dev\Scripts\python.exe -m mypy --follow-imports=silent` trên cùng 4 tệp: `Success: no issues found in 4 source files`.
- Kiểm tra AST top-level import trên `ai/prepare_fruit.py`, `ai/cnn_gru_train.py`, `ai/cnn_gru_inference.py` và `ai/dinov3_inference.py`: 0 thư viện cấm (`dino`, `yolo`, `ultralytics`, `transformers`, `timm`), 0 `cv2`/`numpy` ở top-level trong `ai/prepare_fruit.py`, `ai/cnn_gru_inference.py` và `ai/dinov3_inference.py` (`ai/cnn_gru_train.py` chỉ giữ import `numpy` huấn luyện có sẵn ở dòng 22 và 25).

Phân công đa mô hình và kỹ năng áp dụng trong Wave 3 (`/swarm` + `/boost`):

- `gemini-4-hydrogen-xhigh`: `t3-tests`, `t5-tests`, `checkpoint-docs`, `monitor`.
- `gemini-4-neon-high` + `/boost`: `t3-impl`, `t5-impl`, `t3-real-build`, `t3-t5-verifier`, `DeepInvestigator`.
- Kỹ năng áp dụng: `native_swarm`, `swarm_pane`, `ponytail`, `modern-python`, `test-driven-development`, `verification-before-completion`, `open-code-review-delegate`, `differential-review`, `executing-plans`, `subagent-driven-development`, `stop-slop`, `humanizer`.

## Bước kế tiếp

Theo [2026-11-20-g2-fruit.md](../../superpowers/plans/2026-11-20-g2-fruit.md), các nhánh triển khai kế tiếp chạy như sau:

1. Epic 2, Task 6 (`docs/progress/2026-11-20-g2-fruit/fruit_colab.py`, `docs/progress/2026-11-20-g2-fruit/registration.json`, `ai/notebooks/g2-fruit-colab.ipynb`, `tests/ai/test_fruit_colab.py`): xây notebook train F0 (`ConvNeXt-Tiny` + GAP) và F2 (`ConvNeXt-Tiny` + Axial-BiGRU-GSA) tiêu thụ `g2-fruit-data.zip` và `g2-fruit-test.zip`, rồi chạy smoke CPU 2 step ra `.scratch/g2-fruit/smoke-bundle/` (`DISPOSABLE`).
2. Epic 2, Task 7 (HITL): chốt gate đánh giá trước khi mở test, chạy Colab T4 cho F0 và F2, kiểm tra `check_parity` trên Windows `<= 1e-4` và quyết định promote `ai/artifacts/g2-fruit-v1-f2/` cùng `TomatoAI-Public/MODEL_CARD-fruit.md`.
3. Song song ở Epic 3 (`epic-fruit-app`, Tasks 8-12): Task 8 (`care-fruit-v1.json`) -> Task 9 (`backend` định tuyến `organ` + OpenAPI) -> Task 10 (`desktop` nạp bundle quả và fallback lá) -> Task 11 (UI chọn Lá/Quả) -> Task 12 (E2E lá và quả).

## Review Task 1-5 (23/11/2026)

Skill: `open-code-review-delegate` (checklist và định dạng finding; workspace không phải Git nên `ocr delegate preview` không chạy, review đọc trực tiếp từng file), `spec-to-code-compliance` (đối chiếu Interfaces của plan, chạy inline vì lệnh `/spec-to-code-compliance:spec-compliance` không có trong phiên), `caveman:surgical-patch` (sửa lỗi), `verification-before-completion`.

- Sửa `ai/prepare_fruit.py` `build_rows`: lớp có tối đa 3 nhóm bị `lock_test_groups` khóa hết vào test, manifest vẫn được ghi và `train_cnn_gru` bỏ qua lớp đó mà không báo. Nay `build_rows` dừng với `ValueError: classes without train rows after test lock: <lớp>`. Regression: `test_build_rows_rejects_class_left_without_train_rows`. Fixture `test_test_groups_never_appear_in_train_manifest` thêm 15 nhóm train `fruit_target_spot` từ `tom2024`, vì fixture cũ holdout nguồn duy nhất của lớp này. Zip thật không đổi: mọi lớp đều có dòng train (`fruit_sunburn` ít nhất, 22 dòng).
- Kiểm tra zip thật: 0 rò rỉ theo `group`, `original_sha256`, `sha256`, `path`; 0 lệch SHA-256 giữa manifest và PNG; SHA hai zip khớp `bundle-hashes.json`.
- Còn mở: 504 dòng `not_tomato_fruit` (357 trong data zip, 147 trong test zip) có `license = "see-source"` vì manifest lá không có cột license; sửa cần build lại zip. Task 6 chưa có tệp nào (`fruit_colab.py`, `registration.json`, notebook, `tests/ai/test_fruit_colab.py`). CLI `ai.cnn_gru_train` không có cờ `--stop-after-epoch` và nhận `--seed` kiểu int, nên smoke ở Task 6 Step 4 phải gọi `train_cnn_gru(...)` trực tiếp.
- Kiểm chứng: `pytest` 8 tệp (`tests/ai/test_prepare_fruit.py`, `test_cnn_gru_inference.py`, `test_dinov3_inference.py`, `test_dinov2_inference.py`, `test_cnn_gru_train.py`, `test_cnn_gru_colab.py`, `desktop/tests/test_server.py`, `desktop/tests/test_offline_release.py`): `121 passed, 1 skipped`. `ruff check`, `ruff format --check`, `mypy --follow-imports=silent` trên 2 tệp đã sửa: sạch. E2E không chạy vì thay đổi chỉ nằm trong pipeline dữ liệu, app không gọi `ai/prepare_fruit.py`.

## Epic 2 (`epic-fruit-model`, R2-R4): Task 6, gói và notebook Colab G2-quả (23/11/2026)

Skill: `superpowers:executing-plans` (thực thi inline; ledger là tệp này vì workspace không có Git nên không chạy `task-start`/`task-done`), `superpowers:test-driven-development` (10 test viết trước, RED do `ModuleNotFoundError`, rồi GREEN), `ponytail` (tái dùng `colab_cells._render`, `_FROZEN_INPUT_CHECK`, `preflight_cell`, `upload_cell`, `colab_package.BASE_AI_FILES`/`CNN_GRU_AI_FILES`), `superpowers:verification-before-completion`.

Tệp tạo mới: `docs/progress/2026-11-20-g2-fruit/fruit_colab.py`, `docs/progress/2026-11-20-g2-fruit/registration.json` (sinh bởi `fruit_colab.py build`, SHA-256 `fc27fe90ac9db6169dfb28308fd4d6bc52c7555717a8ea69e3e91c763d372814`), `ai/notebooks/g2-fruit-colab.ipynb` (1 markdown + 4 cell code: preflight, upload, train, eval), `tests/ai/test_fruit_colab.py`.

Đầu ra `.scratch` (đã khai báo `DISPOSABLE` trong `scratch-inventory.csv` trước khi tạo): `colab-bundle/g2-fruit-code.zip` (14 tệp, SHA-256 `3203877d9637b3d753e99d611fc542dfbb2b533c2b0167c0b96241989ab2cc5f`), `colab-bundle/parts/` (11 part data + 4 part test, mỗi part <= 50 MiB, ghép lại khớp SHA zip gốc), `smoke-run/` (1,09 GB), `smoke-bundle/` (bundle fixture 3 tệp cho T9-T12).

Registration: `n_train = 1444`, `samples_per_epoch = 1856`, `steps_per_epoch = 58` cho cả F0 và F2; `inputs_sha256` khớp `manifest.csv` trong data zip và hai zip trong `bundle-hashes.json`.

Ruling:
- F0 lấy nguyên cấu hình G2 (ConvNeXt-Tiny 22k->1k 384, MixStyle, stochastic depth 0,15) và chỉ đặt `use_gru_head = false`, để F0 so với F2 chỉ khác đầu GRU. Nếu sai: F0 cần cấu hình riêng và phải sinh lại registration.
- `build_registration` gọi `cnn_bigru_weights_strict` để từ chối ngay khi `samples_per_epoch` vượt capacity của sampler (train thật: capacity 1904,1, samples 1856). Nếu sai: thêm vài dòng kiểm tra không cần thiết.
- Hai zip lớn hơn 50 MiB nên `build` tách part cho `files.upload`; nếu đặt zip sẵn ở `MyDrive/TomatoAI/g2-fruit-v1/` thì cell upload chép thẳng từ Drive và bỏ qua part. Nếu sai: tốn 724 MB đĩa cho part.
- Smoke gọi `train_cnn_gru` trực tiếp với `epochs = 1`, `samples = 64` (2 step), `artifact_kind = "fixture"`, không tải pretrained. CLI không có `--stop-after-epoch`, và `stop_after_epoch < epochs` chỉ trả `paused` mà không xuất bundle. Nếu sai: bundle smoke có trọng số ngẫu nhiên, chỉ dùng để test app, không dùng để đánh giá.
- `check_parity` so logits CPU Windows với `cpu_logits_fp32` của Colab (cùng loại thiết bị); PNG đọc tại `<thư mục parity JSON>/parity-png/`, khớp bố cục `F2/parity-png-fp32.json` và `F2/parity-png/` trong `g2-fruit-test-results.zip`. Nếu sai: đổi sang `gpu_logits_fp32`.
- `test_eval_cell_refuses_stale_lock` chạy cho cả `train_cell` và `eval_cell` (6 ca) theo mẫu test lá.

Kiểm chứng:
- `pytest tests/ai/test_fruit_colab.py`: `10 passed`. Cùng `test_cnn_gru_colab.py`, `test_cnn_gru_inference.py`, `test_cnn_gru_train.py`, `test_prepare_fruit.py`: `110 passed, 1 skipped` (ca skip là symlink trên Windows).
- `ruff check`, `ruff format --check`, `mypy --follow-imports=silent` trên `fruit_colab.py` và `test_fruit_colab.py`: sạch.
- Code zip giải nén ra thư mục tạm, `python -I` import được `ai.cnn_gru_train` và `ai.cnn_gru_inference` mà không cần repo; 14/14 hash nội bộ khớp. Notebook sinh ra compile được cả 4 cell và chứa SHA code zip.
- Smoke F2 trên data thật: `status completed` sau 138 s; `validate_cnn_gru_export(smoke-bundle, class_ids=None)` trả 8 lớp quả, `artifact_kind = "fixture"`; `CnnGruPredictor(...).predict` chạy được.
- Final review: self-review (no subagent tool), không có finding Critical/Important.
- Chưa kiểm: các cell chưa chạy trên Colab thật (preflight GPU, upload, train 22 epoch, eval). Phần đó là T7.

Lưu ý: nếu build lại zip dữ liệu (ví dụ để điền license cho 504 dòng `not_tomato_fruit`), phải chạy lại `fruit_colab.py build` để cập nhật `registration.json`, part, code zip và notebook.

## Epic 2, Task 7 Step 1 (HITL): chốt gate (24/11/2026)

Người dùng chốt gate đề xuất của plan trước khi mở test. Decision ghi tại `_bmad-output/initiative-g2-fruit/tickets/epic-fruit-model/epic-fruit-model.md` (Notes): F2 `macro_f1_fruit >=` F0; recall từng lớp quả `>= 0.60`; chấp nhận nhầm phần lá cà chua của `not_tomato_fruit` `<= 0.10` trên 201 dòng thuộc `leaf_fruit_a4_neg`, `rachin`, `plantvillage`, `ghana_ccmt`; `coverage_in_domain >= 0.70`. Bước kế tiếp (Step 2, HITL): người dùng chạy notebook `ai/notebooks/g2-fruit-colab.ipynb` trên Colab T4 (preflight, upload, train), tải `g2-fruit-train-results.zip` về `.scratch/g2-fruit/colab-results/` (`KEEP_EVIDENCE`).

## Checkpoint T7 Step 2–3 (24/11/2026)

- Step 2: notebook chạy trên Colab T4 qua agent-browser (Chrome người dùng). Upload đạt `UPLOAD_ALL_VERIFIED`; data zip `0e205c92…`, test zip `6b4d07b0…`, code zip `9aac3149…` khớp bản local. Train xong `G2_FRUIT_PHASE1_FROZEN`, `g2-fruit-train-results.zip` 234824457 byte, SHA-256 `abc3b86999652a9ca69c36c93d2d1261c0ec5e85b7b0b79c75ac2a5a4f9a3667`, lưu ở `.scratch/g2-fruit/colab-results/` (`KEEP_EVIDENCE`).
- Step 3: SHA từng tệp bundle khớp `frozen-model.json`; `validate_cnn_gru_export(require_trained=True, class_ids=None)` pass cho F0 và F2 (8 lớp, size 288).
  - F0 (GAP): epoch 8 raw, T=0.9026, threshold 0.9389, val_calib coverage 0.852, lọt âm 0.0.
  - F2 (BiGRU): epoch 13 ema, T=0.9023, threshold 0.9548, val_calib coverage 0.852, lọt âm 0.0.
- Tiếp: Step 4 chạy cell eval (gate đã khóa trước khi mở test).

## Checkpoint T7 Step 4–6 (24/11/2026)

- Step 4: cell eval chạy xong `G2_FRUIT_PHASE2_DONE`, `g2-fruit-test-results.zip` SHA-256 `fb85eedd507976f995a6169714035ec3e1230466417ce0301872b268fb66efdb` (`KEEP_EVIDENCE`). Số liệu đầy đủ trong `report.md`.
- Step 5: parity CPU Windows max_abs_logit_diff F0 6.199e-06, F2 5.245e-06 (`<= 1e-4`).
- Step 6: gate trượt điều kiện 2 (recall early_blight 0.500, late_blight 0.227, mold 0.467, sunburn 0.571). Điều kiện 1, 3, 4 đạt. Quyết định: không promote; không tạo `ai/artifacts/g2-fruit-v1-f2/`, dừng R7 packaging, giữ bundle smoke cho test app.
