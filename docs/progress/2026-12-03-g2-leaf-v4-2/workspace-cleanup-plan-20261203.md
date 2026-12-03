# Kế hoạch dọn dẹp workspace Wave 2 (2026-12-03)

- **Trạng thái:** Chỉ lập inventory và kế hoạch (đã cập nhật sau vòng kiểm toán tiền-xóa của DeepInvestigator) — **chưa xóa bất kỳ file nào**.
- **Inventory chuẩn (ngoài `.scratch/`):** `docs/progress/2026-12-03-g2-leaf-v4-2/workspace-cleanup-inventory-20261203.json`
- **Quy chuẩn áp dụng:** Vòng đời `.scratch/` trong `AGENTS.md` (chỉ xóa từng file thường có nhãn `DISPOSABLE` khớp inventory, giữ nguyên mọi reparse point/junction và bỏ qua đích của nó).

## 1. Tóm tắt dung lượng & Kiểm tra an toàn

| Phân loại | Số mục / file | Dung lượng (MB) | Dung lượng (GiB) | Hành động |
| --- | ---: | ---: | ---: | --- |
| `DISPOSABLE` trong `.scratch/` | 37 file | 16,524.61 MB | 16.14 GiB | Sẵn sàng xóa theo inventory |
| `DISPOSABLE` ngoài `.scratch/` | 13,583 file | 2,047.71 MB | 2.00 GiB | Sẵn sàng xóa theo inventory |
| **Tổng `DISPOSABLE`** | **13,620 file** | **18,572.32 MB** | **18.14 GiB** | **Tổng dung lượng dự kiến giải phóng** |
| `REVIEW_REQUIRED` (giữ nguyên) | 32 mục | 14,450.32 MB | 14.11 GiB | Không xóa, chờ người dùng duyệt |

### Kết quả kiểm tra tự động (Programmatic Assertions)
- **0** file `DISPOSABLE` trùng với `g2-fruit*`, `.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/**`, `ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/**`, `docs/progress/**/*.md`, `docs/verification/**`, `library/**` / `infra/library/**`, hoặc bất kỳ symlink / Windows reparse point nào.
- **0** file `DISPOSABLE` trùng lặp (overlap) với bất kỳ mục `REVIEW_REQUIRED` hoặc `KEEP_*` nào.
- **0** file `DISPOSABLE` xuất hiện trong `train-val-calib-v4.csv`, `train-val-calib-v4-1.csv`, `train-val-calib-v4-2.csv`, `eval-fresh-v4-2-supp.csv`, `oos-stress-inat-spots.csv`, hoặc `docs/progress/2026-12-01-g2-leaf-v4-1/holdout-reference-lock-v4-1.json` (tổng 23,982 đường dẫn chuẩn hóa đã đối chiếu).
- **Các ứng viên đã hạ bậc / rút khỏi `DISPOSABLE` để bảo vệ:**
  1. `ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/` (3 file, `117.74 MB`) → **`REVIEW_REQUIRED`** vì `model.safetensors` đang được ghim trong `immutable_pins.production_g2_v1_weights` của `holdout-reference-lock-v4-1.json`.
  2. `docs/progress/2026-11-20-g2-fruit/__pycache__/fruit_colab.cpython-312.pyc` → **`KEEP_REUSE`** (giữ nguyên 100% `g2-fruit*`).
  3. `.scratch/g2-leaf-v4-2-20261203/bundle/g2-leaf-v4-2-overlay.zip` & `.scratch/g2-leaf-v4-2-20261203/drive-staging/g2-leaf-v4-2-20261203/g2-leaf-v4-2-overlay.zip` (2 file, `4.39 MB`) → **`KEEP_REUSE`** vì được đọc/băm/khẳng định bởi `tests/ai/test_v4_2_phase_c2_packaging.py`.
  4. `.scratch/g2-leaf-v4-20261130/smoke/G2_v4_B_fresh384/model/{model.safetensors,leaf-classifier.json,cnn-gru-release.json}` (3 file, `106.31 MB`) → **`KEEP_EVIDENCE`** vì được khẳng định bởi `tests/ai/test_v4_phase3_packaging.py`.
  5. `infra/derived/dinov3-colab-v{1,2}/__pycache__/compare_results.cpython-312.pyc` (2 file, `0.04 MB`) → rút khỏi `DISPOSABLE` để giữ nguyên 100% `infra/derived/` dưới `REVIEW_REQUIRED` (0 overlap).

### Phát hiện quan trọng về `G2_v4_1`
- `.scratch/g2-leaf-v4-1-20261201/v4_prod_calib_diag/trainer_prod_export/model/model.safetensors` (`117.73 MB`, SHA-256 `507b80c758f119bd...`) **trùng byte 100%** với `G2_v4_B_fresh384` tại `.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/model.safetensors` (chỉ là bản xuất chẩn đoán tái hiệu chỉnh `diagnostic_only: true`, không phải trọng số `G2_v4_1`). Do đó bản trùng này được gán `DISPOSABLE`, trong khi các file JSON/logits chẩn đoán vẫn giữ `KEEP_EVIDENCE`.
- `.scratch/g2-leaf-v4-1-20261201/hold-diag/last.pt` **không tồn tại cục bộ** (hiện lưu trên Google Drive); thư mục `hold-diag/` chỉ còn `cache/*.npy` và `*.meta.json` (`0.58 MB`) và được giữ `KEEP_EVIDENCE`.

---

## 2. Danh sách `DISPOSABLE` (13,620 file — 18,572.32 MB / 18.14 GiB)

### 2.1. Trong `.scratch/` (37 file — 16,524.61 MB / 16.14 GiB)

| Nhóm | Đường dẫn | Số file | Dung lượng (MB) | Lý do |
| --- | --- | ---: | ---: | --- |
| `scratch_v4_1_drive_staging_zips` | `.scratch/g2-leaf-v4-1-20261201/drive-staging/g2-leaf-v4-1-20261201/*.zip` | 3 | 7,154.70 | Zip upload Colab (`data/holdout/code`) tái tạo được; dữ liệu giải nén & notebook/JSON giữ lại |
| `scratch_v3_bundle_zips` | `.scratch/g2-leaf-v3-20261129/bundle/*.zip` | 3 | 6,726.28 | Zip upload Colab v3 đã cũ; `sources/` và `manifests/` giữ nguyên |
| `scratch_v2_bundle_zips` | `.scratch/g2-leaf-v2-20261128/bundle/*.zip` | 3 | 1,339.98 | Zip upload Colab v2 đã cũ; các nguồn còn tham chiếu (`sheikh`, `plantdisease_holdout`) giữ nguyên |
| `scratch_v4_2_pilot_ep8_checkpoints_and_cache` | `.scratch/g2-leaf-v4-2-20261203/pilot-ep8/{*/last.pt, cache/*, */ep8_ema_logits/*}` | 18 | 938.95 | Checkpoint pilot ep8 (`469.23 MB` x2) & cache/logits `.npy`; giữ lại `history.json` và `train.log` |
| `scratch_v3_obsolete_model_and_extracted_zip` | `.scratch/g2-leaf-v3-20261129/colab_results/{extracted/train/G2_v3_B_recipe/model/*, g2-leaf-v3-test-results.zip}` | 4 | 122.50 | Model `G2_v3_B_recipe` đã thay thế & file zip kết quả đã giải nén; giữ toàn bộ CSV/JSON đánh giá |
| `scratch_v2_obsolete_model_and_extracted_zip` | `.scratch/g2-leaf-v2-20261128/colab-results/{extracted/train/G2_v2_full/model/*, g2-leaf-v2-test-results.zip}` | 4 | 122.21 | Model `G2_v2_full` đã thay thế & file zip kết quả đã giải nén; giữ toàn bộ CSV/JSON đánh giá |
| `scratch_v4_1_duplicate_v4_model` | `.scratch/g2-leaf-v4-1-20261201/v4_prod_calib_diag/trainer_prod_export/model/model.safetensors` | 1 | 117.73 | Bản sao trùng byte SHA-256 của `preserved_v4_ep30_ema/model/model.safetensors` |
| `scratch_v4_1_bundle_code_zip` | `.scratch/g2-leaf-v4-1-20261201/bundle/g2-leaf-v4-1-code.zip` | 1 | 2.26 | Zip code v4.1 tái tạo được; giữ lại `bundle-hashes.json` và `manifest-parts.json` |

### 2.2. Ngoài `.scratch/` (13,583 file — 2,047.71 MB / 2.00 GiB)

| Nhóm | Đường dẫn | Số file | Dung lượng (MB) | Lý do |
| --- | --- | ---: | ---: | --- |
| `project_desktop_dist_field_guide_20261118` | `desktop/dist/field-guide-20261118/` | 6,674 | 969.35 | Bản build PyInstaller 2026-11-18 đóng gói model CNN-BiGRU cũ (gitignored, build lại từ `desktop/app.spec`) |
| `project_desktop_dist_tomato_desktop` | `desktop/dist/TomatoDesktop/` | 6,670 | 969.15 | Bản build PyInstaller 2026-11-18 đóng gói model CNN-BiGRU cũ (gitignored, build lại từ `desktop/app.spec`) |
| `project_mypy_cache` | `.mypy_cache/` | 4 | 101.62 | Cache công cụ mypy (gitignored, tự sinh lại) |
| `project_pycaches` | `__pycache__/` (15 thư mục ngoài `.venv-dev`, `node_modules`, `.scratch`, `desktop/dist`, `g2-fruit`, `infra/derived`) | 212 | 6.59 | Bytecode Python tự sinh lại |
| `project_tomato_desktop_egg_info` | `tomato_desktop.egg-info/` | 5 | 0.81 | Metadata `egg-info` dư thừa (`.venv-dev` đang dùng PEP 660 editable `.dist-info`) |
| `project_pytest_cache` | `.pytest_cache/` | 5 | 0.18 | Cache pytest (gitignored, tự sinh lại) |
| `project_ruff_cache` | `.ruff_cache/` | 13 | 0.01 | Cache ruff (gitignored, tự sinh lại) |

---

## 3. Các neo bảo vệ `KEEP_PRODUCTION` / `KEEP_REUSE` / `KEEP_EVIDENCE`

### 3.1. File neo trọng yếu (đã ghi nhận SHA-256 trong inventory)

| Nhãn | Đường dẫn | Kích thước (B) | SHA-256 (16 ký tự đầu) |
| --- | --- | ---: | --- |
| `KEEP_PRODUCTION` | `ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/model.safetensors` | 123,453,100 | `507b80c758f119bd` |
| `KEEP_PRODUCTION` | `ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/leaf-classifier.json` | 1,254 | `fe18e54584e0c65b` |
| `KEEP_PRODUCTION` | `ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/cnn-gru-release.json` | 482 | `31b6c9bf9ddba978` |
| `KEEP_REUSE` | `.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/model.safetensors` | 123,453,100 | `507b80c758f119bd` |
| `KEEP_REUSE` | `.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/leaf-classifier.json` | 1,254 | `fe18e54584e0c65b` |
| `KEEP_REUSE` | `.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/cnn-gru-release.json` | 482 | `31b6c9bf9ddba978` |
| `KEEP_REUSE` | `.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/last.pt` | 492,030,271 | `462e013cff633527` |
| `KEEP_REUSE` | `.scratch/g2-leaf-v4-2-20261203/bundle/g2-leaf-v4-2-overlay.zip` | 2,301,279 | *(ghi đầy đủ trong JSON)* |
| `KEEP_REUSE` | `.scratch/g2-leaf-v4-2-20261203/drive-staging/g2-leaf-v4-2-20261203/g2-leaf-v4-2-overlay.zip` | 2,301,279 | *(ghi đầy đủ trong JSON)* |
| `KEEP_EVIDENCE` | `docs/verification/2026-11-28-g2-review-gate.json` | 4,811 | `17f42609f8ef6c6f` |
| `KEEP_EVIDENCE` | `docs/progress/2026-12-01-g2-leaf-v4-1/holdout-reference-lock-v4-1.json` | 2,439,264 | `828d0b70783580ad` |
| `KEEP_EVIDENCE` | `.scratch/g2-leaf-v4-20261130/smoke/G2_v4_B_fresh384/model/{model.safetensors,leaf-classifier.json,cnn-gru-release.json}` | 111,474,804 (3 file) | *(ghi đầy đủ trong JSON)* |

### 3.2. Các cây thư mục giữ nguyên chính
- **G2-Fruit (100% nguyên vẹn):** `.scratch/g2-fruit/` (`1,695.10 MB`), `.scratch/g2-fruit-v2/` (`2,862.43 MB`), `.scratch/g2-fruit-v3/` (`5,919.55 MB`).
- **Tài liệu & Kho tri thức:** `docs/` (`1,872` file, `163.43 MB`, trừ `__pycache__`), `infra/library/` (`395` file, `2.55 MB`).
- **Dữ liệu & Manifest G2-Leaf đang dùng:** `preserved_v4_ep30_ema/` (`587.04 MB`), `v4/qa/` (`501.15 MB`), `v4-1/staged_wave2/` (`355.07 MB`), `v4-1-research/roboflow_accepted/` (`48.90 MB`), `v4-2/accepted/` (`112.28 MB`), `v3/sources/` (`6,591.91 MB`) + `bg_pool/` (`77.68 MB`), `v2/sources/{sheikh,plantdisease_holdout}` (`376.28 MB`), `audit/hash_screen_v3/` (`17.85 MB`), toàn bộ `manifests/`, `hash_screen_v5/v6`, `hold-diag/` (`0.58 MB`).
- **Môi trường & Dữ liệu lõi dự án:** `.venv-dev/` (`1,097.34 MB`), `frontend/node_modules/` (`172.51 MB`), `infra/{tomato_vn,tomato_plantvillage,plant_doc,dataset-archives}` (`87.00 MB`).

---

## 4. Danh sách `REVIEW_REQUIRED` (32 mục — 14,450.32 MB / 14.11 GiB — GIỮ NGUYÊN)

Các mục sau **không bị xóa** trong đợt dọn tự động; chỉ xử lý khi có xác nhận riêng từ người dùng:

### Ứng viên dung lượng lớn đáng cân nhắc nếu cần giải phóng thêm
1. `infra/derived/` — `8,449` file, **`9,014.91 MB` (~8.80 GiB)**: trộn lẫn zip/ảnh dataset nhiều GB (`dinov2`, `dinov3`, `yolo26s`) với JSON benchmark và zip đang bị `holdout-reference-lock-v4-1.json` tham chiếu (`dinov3-colab-holdout.zip`).
2. `.scratch/g2-leaf-v3-20261129/raw/` — `785` file, **`4,194.61 MB` (~4.10 GiB)**: các file zip gốc đầy đủ từ upstream (`scidb_multimodal_2026`, `barak_valley`, `sheikh_raw_lb`...); `sources/` chỉ giữ tập con đã tuyển chọn.
3. `.scratch/g2-leaf-v2-20261128/sources/{fieldplant,tlid,wur}` — `6,727` file, **`756.90 MB`**: không còn được manifest v4+ hay holdout lock tham chiếu (nhiều khả năng đã được thay thế bởi `v3/sources/`).
4. `ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/` — `3` file, **`117.74 MB`**: model CNN-BiGRU 2026-11-18; đã hạ bậc xuống `REVIEW_REQUIRED` vì `model.safetensors` đang được ghim tại `immutable_pins.production_g2_v1_weights` trong `holdout-reference-lock-v4-1.json`.

### Các mục nghiên cứu, tài liệu & công cụ khác (giữ nguyên)
- **Ngoài `.scratch/`:** `graphify-out/` (`24.88 MB`), `TomatoAI-Public/` (`5.02 MB`, repo git riêng), `frontend/.e2e/` (`2.53 MB`), `_bmad/` (`0.63 MB`), `outputs/` (`0.37 MB`), `word-setup-20261113/` (`0.10 MB`), `_bmad-output/` (`0.05 MB`), `.impeccable/` (`0.01 MB`), `dsh-bundles/` (`<0.01 MB`).
- **Trong `.scratch/`:** `g2-leaf-v3-research/` (`138.96 MB`), `g2-leaf-audit-20261128/{geometry-screen*,hash-screen,hash_screen_v2}` (`72.11 MB`), `g2-leaf-v4-research/` (`50.05 MB`), `cnn-bigru-20261118/` (`33.93 MB`), `g2-leaf-v4-1-research/{bapari_audit_sheet.png,sheets}` (`33.79 MB`), `plantdoc-clean-v1/` (`3.14 MB`), `plantdoc-diagnosis/` (`0.53 MB`), `g2-leaf-candidate-audit/` (`0.06 MB`), `m7-oracle-regression.py` (`0.01 MB`).
- **5 Windows Reparse Points (Junctions) — TUYỆT ĐỐI KHÔNG XÓA / KHÔNG DUYỆT ĐÍCH:**
  - `.scratch/retrain-20261107/` (1 junction)
  - `.scratch/yolo-image/` (1 junction)
  - `.scratch/yolo-task2/` (2 junctions)
  - `.scratch/yolo-task3/` (1 junction)
