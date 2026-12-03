# Sổ Đăng Ký Model & Trạng Thái Bảo Toàn G2-Leaf v4 (`2026-11-30`)

Tài liệu này chốt trạng thái bảo toàn cục bộ sau đợt chẩn đoán Phase 4 cho `G2_v4_B_fresh384` (epoch 30 EMA). Model phát hành gốc trong `ai/artifacts/` được giữ nguyên trạng; không có đợt ghi đè production nào được thực hiện.

## 1. Bốn Dòng Model G2-Leaf Được Bảo Toàn

| # | Dòng model | `model_version` | Kích thước ảnh | Trạng thái | Đường dẫn thư mục |
| --- | --- | --- | ---: | --- | --- |
| 1 | Production gốc (`G2` v1) | `cnn-bigru-20261118-g2-convnext_tiny_axial_bigru` | `288 px` | `PRODUCTION_ACTIVE` (`guardrail_passed: true`) | [cnn-bigru-20261118-g2-convnext_tiny_axial_bigru](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru) |
| 2 | `G2_v2_full` | `g2-leaf-v2-20261128-g2_v2_full-convnext_tiny_axial_bigru_full` | `288 px` | `PRESERVED_HOLD` (`guardrail_passed: false`) | [G2_v2_full/model](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_full/model) |
| 3 | `G2_v3_B_recipe` | `g2-leaf-v3-20261129-g2_v3_b_recipe` | `384 px` | `PRESERVED_HOLD` (`guardrail_passed: false`) | [G2_v3_B_recipe/model](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v3-20261129/colab_results/extracted/train/G2_v3_B_recipe/model) |
| 4 | `G2_v4_B_fresh384` (ep30 EMA) | `g2-leaf-v4-20261130-g2_v4_b_fresh384-diag-ep30-ema` | `384 px` | **`EXPLORATORY_HOLD`** (`guardrail_passed: false`, chỉ chẩn đoán) | [preserved_v4_ep30_ema/model](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model) |

## 2. Kiểm Kê Tệp, Kích Thước & SHA-256

### (1) Production gốc — `ai/artifacts/` (chỉ đọc, không chỉnh sửa)

- Kiến trúc: `convnext_tiny` + Axial BiGRU (`use_gru_head: true`, `hidden_dim: 256`, `proj_dim: 512`), epoch `15` (`raw`), `T = 1.284033`, `threshold = 0.785408`.

| Tệp | Kích thước (bytes) | SHA-256 | Nhãn |
| --- | ---: | --- | --- |
| [model.safetensors](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/model.safetensors) | `123,453,100` | `85e0450a49a95f77e640a9e1ff63d8d9dc4befb5fe8bcd8674caa16d316a1a9e` | `KEEP_PRODUCTION` |
| [leaf-classifier.json](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/leaf-classifier.json) | `1,056` | `3a9d075b70208952c3e484187980432cb2ac867c9a9f330734eec69fcf4e4630` | `KEEP_PRODUCTION` |
| [cnn-gru-release.json](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/cnn-gru-release.json) | `466` | `b5dd51f78d58f6e219fb5d10418f1917c7322c3d1482122e9633cd9eee8d3f0a` | `KEEP_PRODUCTION` |

### (2) `G2_v2_full`

- Kiến trúc: `convnext_tiny` + Axial BiGRU, epoch `25` (`ema`), `T = 0.951644`, `threshold = 0.960853`.

| Tệp | Kích thước (bytes) | SHA-256 | Nhãn |
| --- | ---: | --- | --- |
| [model.safetensors](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_full/model/model.safetensors) | `123,453,100` | `6ad532e6b4eaba992a436dbd92e5288c725be8ad05a96f5c4982146cdb279572` | `KEEP_EVIDENCE` |
| [leaf-classifier.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_full/model/leaf-classifier.json) | `1,073` | `747d92020a8ff36405b6d6141fecd4ed4a4cd28a8c8151f5da0075cd13d4dd35` | `KEEP_EVIDENCE` |
| [cnn-gru-release.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_full/model/cnn-gru-release.json) | `480` | `bd3ee69f67cae1d6f4f367b7b9f3bf3047ccd45eabcf75372334fe28640c9d80` | `KEEP_EVIDENCE` |

### (3) `G2_v3_B_recipe`

- Kiến trúc: `convnext_tiny` + Axial BiGRU (`384 px`), epoch `22` (`raw`), `T = 1.026351`, `threshold = 0.822870`.

| Tệp | Kích thước (bytes) | SHA-256 | Nhãn |
| --- | ---: | --- | --- |
| [model.safetensors](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v3-20261129/colab_results/extracted/train/G2_v3_B_recipe/model/model.safetensors) | `123,453,100` | `a81ae45766799502c79e83f3d78ea8f92820fc70282bb64c070f053038114c0c` | `KEEP_EVIDENCE` |
| [leaf-classifier.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v3-20261129/colab_results/extracted/train/G2_v3_B_recipe/model/leaf-classifier.json) | `1,178` | `655964bb139cd58b3739ee7cf5fb537728ce06cac2d9b73b6fd75f69c450dcec` | `KEEP_EVIDENCE` |
| [cnn-gru-release.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v3-20261129/colab_results/extracted/train/G2_v3_B_recipe/model/cnn-gru-release.json) | `453` | `475d8ec77b206f2fa0b2a879fb20d5cb7607870756e72807c10acce12de85ffa` | `KEEP_EVIDENCE` |

### (4) `G2_v4_B_fresh384` (Epoch 30 EMA — `EXPLORATORY_HOLD`)

- Kiến trúc: `convnext_tiny` + Axial BiGRU (`384 px`), trích xuất từ `last.pt["ema_model"]` sau khi Cell 3 dừng `G2_LEAF_V4_HOLD` (`f1_nonlab_bs = 0.0 < 0.55`, không có checkpoint cooldown đạt guardrail).
- Hiệu chuẩn chẩn đoán (`val_calib`, 1,501 ảnh): `T = 1.4411354224591222`, `threshold = 0.7506388588916617`, `target_coverage = 0.80`, `guardrail_passed = false`, `exploratory_hold = true`.
- Kiểm định xuất bundle: `validate_cnn_gru_export(..., require_trained=True)` **PASS** và `CnnGruPredictor(..., require_trained=True).predict(...)` **PASS**.

| Tệp trong `.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/` | Kích thước (bytes) | SHA-256 | Nhãn |
| --- | ---: | --- | --- |
| [model/model.safetensors](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/model.safetensors) | `123,453,100` | `507b80c758f119bd17c5d6890d943f77b76c229f8101ebc76b04af48679851f2` | `KEEP_EVIDENCE` |
| [model/leaf-classifier.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/leaf-classifier.json) | `1,254` | `fe18e54584e0c65bf00a16b4d6a9fb4126b0ded74580dc93d76dcbb9d8b17a3f` | `KEEP_EVIDENCE` |
| [model/cnn-gru-release.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/cnn-gru-release.json) | `482` | `31b6c9bf9ddba9788ead5de3055b9d163a83121ba142e2b10e12074073826a2d` | `KEEP_EVIDENCE` |
| [last.pt](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/last.pt) | `492,030,271` | `462e013cff6335272bb7881c4c0ca140f88875342ba7719206cc8c1c67e36c28` | `KEEP_EVIDENCE` |
| [history.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/history.json) | `34,620` | `cae274602d78af103e77ac36b52bf18727a41ce0dbca2219b25f6b0055f98792` | `KEEP_EVIDENCE` |
| [calibration.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/calibration.json) | `573` | `b9b5bd84a7f85aa00fd1e6331478230d710e636922c4e760787a510a02359098` | `KEEP_EVIDENCE` |
| [val_select_per_source_report.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/val_select_per_source_report.json) | `26,770` | `87a0c1964b1ce8ec480c5f4b06530c73b77c5e6427b8c5e6b99224f038bae318` | `KEEP_EVIDENCE` |
| [val_select_pair_confusion.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/val_select_pair_confusion.json) | `8,718` | `eedf321520ba5c3ef460c51b960b5d5d4d50344fe960505d2d7ee396cd2f71b7` | `KEEP_EVIDENCE` |
| [val_calib_hard_oos_by_bucket.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/val_calib_hard_oos_by_bucket.json) | `1,191` | `1db35f927e4d37a281824442682de71d1dedce66d771066164dad8821b813b3b` | `KEEP_EVIDENCE` |

## 3. So Sánh Chỉ Số Chính Của 4 Dòng Model

Nguồn số liệu: [all-models-benchmark-v3.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/all-models-benchmark-v3.json) và [diag-ep30-ema-benchmark.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json).

| Tập đánh giá / Chỉ số | (1) `G2` v1 (`ai/artifacts`) | (2) `G2_v2_full` | (3) `G2_v3_B_recipe` | (4) `G2_v4_B` ep30 EMA (`EXPLORATORY_HOLD`) |
| --- | ---: | ---: | ---: | ---: |
| `legacy` (2,647) All Acc / mF1 / Field Acc | 60.71% / 65.80% / 42.37% | 69.13% / 72.06% / 55.26% | 67.55% / 71.29% / 53.76% | **72.16% / 74.97% / 61.21%** |
| `legacy` NegRej (296) | 96.96% | **97.30%** | 95.95% | 94.59% |
| `external` (460) All Acc / mF1 / Field Acc | 59.78% / 64.16% / 55.40% | 64.57% / 71.16% / 66.91% | 65.65% / 70.41% / **79.14%** | **70.65% / 74.50% / 79.14%** |
| `external` NegRej (70) | 98.57% | **100.00%** | **100.00%** | **100.00%** |
| `plantdisease` (210) All Acc / mF1 | 38.10% / 48.01% | 64.29% / 70.25% | 50.00% / 61.92% | **67.62% / 79.43%** |
| `test.rar` Tag `L` (173) Acc / mF1 | 56.65% / 56.78% | 57.80% / 59.89% | 66.47% / 67.50% | **69.94% / 70.57%** |
| `test.rar` Clean Unexposed (121) Acc | — | 42.15% | 59.50% | **62.81%** |
| `test.rar` OOS (56) Reject | **87.50%** (49/56) | 85.71% (48/56) | 73.21% (41/56) | 78.57% (44/56) |
| `new_unseen_holdout` UAE (211) Acc / mF1 | 51.66% / 44.95% | 55.45% / 51.81% | 54.98% / **64.11%** | **58.77%** / 60.16% |
| `slif` BS thực địa (21) Acc | **38.10%** (8/21) | 9.52% (2/21) | 0.00% (0/21) | 0.00% (0/21) |
| `ylcv_clean_holdout` (15) Acc | — | 73.33% (11/15) | 73.33% (11/15) | 73.33% (11/15) |
| Độ trễ CPU trung vị (20 ảnh, 2-view TTA) | — | 197.52 ms | 314.35 ms | 346.73 ms (p95 `603.40 ms`) |

## 4. Tài Sản Bất Biến & Tài Sản Giữ Nguyên (`KEEP`)

- **Tài sản `G2 Fruit` (`KEEP` — không chỉnh sửa, không xóa):**
  - Thư mục `.scratch/g2-fruit/` (`6,480` tệp), `.scratch/g2-fruit-v2/` (`31,494` tệp, gồm bundle `F0`), `.scratch/g2-fruit-v3/` (`55` tệp).
  - Báo cáo lịch sử: [2026-11-20-g2-fruit](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-20-g2-fruit), [2026-11-24-g2-fruit-v2](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-24-g2-fruit-v2), [2026-11-25-g2-fruit-v3](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-25-g2-fruit-v3).
- **Toàn bộ báo cáo lịch sử dưới `docs/progress/**` (`KEEP`):**
  - Bao gồm toàn bộ các thư mục đợt làm việc (`2026-11-07-retrain`, `2026-11-18-cnn-bigru`, `2026-11-20-g2-fruit`, `2026-11-24-g2-fruit-v2`, `2026-11-25-g2-fruit-v3`, `2026-11-26-g2-leaf-webtest`, `2026-11-28-g2-leaf-v2`, `2026-11-29-g2-leaf-v3`, `2026-11-30-g2-leaf-v4`, `yolo-image`, `yolo-image-recovery`, `yolo26s-field-colab-2026-11-10`, `yoloe-video`).
- **Tệp chốt bất biến (`IMMUTABLE`):**
  - `C:\Users\admin\Downloads\test.rar` — SHA-256 `fe86e9ef230ec3842d47d4fc6cb9e757fa50c5a2737365614310f2e40e2086e2`
  - [2026-11-28-g2-review-gate.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/verification/2026-11-28-g2-review-gate.json) — SHA-256 `17f42609f8ef6c6fd192e981a5546d3493f2c278f3f345f5e60e1279b0430da7`
  - `.scratch/g2-leaf-audit-20261128/hash_screen_v3/` (`KEEP_REUSE`)
