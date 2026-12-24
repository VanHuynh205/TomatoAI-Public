# Tổng Hợp Benchmark & Lịch Sử Các Phiên Bản G2-Leaf (`2026-12-03`)

Tài liệu này tổng hợp tiến trình huấn luyện, số lượng ảnh, tỉ lệ nhận đúng từng bệnh và bộ công cụ đánh giá của các thế hệ mô hình **G2-Leaf (`ConvNeXt-Tiny + Axial-BiGRU`, 9 lớp)**.

## 1. So Sánh Tổng Quan Các Thế Hệ Model

| Tập test (số ảnh) | `G2` v1 (`288 px`, Release `v0.1.0`) | `G2_v2_full` (`288 px`) | `G2_v3_B_recipe` (`384 px`) | **`G2_v4_B_fresh384` (Active Base, `384 px`)** | `G2_v4_1` (`HOLD`, `384 px`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `legacy` (2,647) Acc / mF1 / Field | 60.71% / 65.80% / 42.37% | 69.13% / 72.06% / 55.26% | 67.55% / 71.29% / 53.76% | 72.16% / 74.97% / 61.21% | **73.67% / 75.82% / 63.41%** |
| `external` (460) Acc / mF1 / Field | 59.78% / 64.16% / 55.40% | 64.57% / 71.16% / 66.91% | 65.65% / 70.41% / **79.14%** | 70.65% / 74.50% / **79.14%** | **71.09% / 76.70%** / 76.26% |
| `plantdisease` (210) Acc / mF1 | 38.10% / 48.01% | 64.29% / 70.25% | 50.00% / 61.92% | 67.62% / 79.43% | **74.76% / 83.43%** |
| `new_unseen_holdout` UAE (211) Acc / mF1 | 51.66% / 44.95% | 55.45% / 51.81% | 54.98% / **64.11%** | 58.77% / 60.16% | **61.61% / 62.93%** |
| `ylcv_clean_holdout` (15) Acc | — | 73.33% | 73.33% | 73.33% (11/15) | **86.67%** (13/15) |
| `test.rar` Tag `L` (173) Acc / mF1 | 56.65% / 56.78% | 57.80% / 59.89% | 66.47% / 67.50% | **69.94% / 70.57%** | 68.21% / 68.16% |
| `test.rar` Clean Unexposed (121) Acc | — | 42.15% | 59.50% | **62.81%** (76/121) | 59.50% (72/121) |
| `test.rar` OOS (56) Reject | **87.50%** (49/56) | 85.71% (48/56) | 73.21% (41/56) | 78.57% (44/56) | 76.79% (43/56) |
| `slif` BS thực địa (21) Acc | **38.10%** (8/21) | 9.52% (2/21) | 0.00% (0/21) | 0.00% (0/21) | 0.00% (0/21) |
| `eval-fresh` bổ sung (342) Acc | — | — | — | **73.10%** | 71.05% |

- **Lý do chọn `G2_v4_B_fresh384` làm model gốc của ứng dụng:** ổn định hơn trên ảnh thực địa mới (`test.rar` Clean Unexposed `62.81%`, `external` Field `79.14%`, `eval-fresh` `73.10%`), không dính `5` lỗi tụt ngược nghiêm trọng về lá khỏe và mốc sương như `G2_v4_1` (`external.tom2024_healthy` `83.1%` vs `74.0%`, `UAE healthy` `89.4%` vs `79.8%`), khoảng ngưỡng hiệu chuẩn hợp lệ rộng hơn (`[0.432, 0.751]` vs `[0.628, 0.643]`), và có độ chính xác sau lọc ngưỡng (`accepted_positive_accuracy`) cao hơn trên `legacy`, `external` và `UAE`.
- **Nhánh `G2_v4_2` Option 2b (loss-only, 9-pair `batch_mean`):** dừng tại epoch 8 (`NO_GO`, `5` hạng mục không đạt trên cổng kiểm định [pilot-ep8-gate-verdict.json](../progress/2026-12-03-g2-leaf-v4-2/pilot-ep8-gate-verdict.json); xem [stop-decision-v4-2.md](../progress/2026-12-03-g2-leaf-v4-2/stop-decision-v4-2.md)).

## 2. Số Ảnh Huấn Luyện Theo Lớp (`G2_v4_B_fresh384` vs `G2_v4_1`)

| Lớp bệnh | `G2_v4_B_fresh384` (`train`) | `G2_v4_1` (`train`) | `G2` v1 (`train`) |
| --- | ---: | ---: | ---: |
| `bacterial_spot` | 1,364 | 1,487 | 1,018 |
| `early_blight` | 1,540 | 1,601 | 760 |
| `late_blight` | 1,852 | 1,852 | 608 |
| `leaf_mold` | 731 | 731 | 685 |
| `septoria_leaf_spot` | 1,360 | 1,419 | 1,256 |
| `spider_mites` | 868 | 868 | 314 |
| `yellow_leaf_curl` | 889 | 994 | 360 |
| `healthy` | 2,708 | 2,708 | 954 |
| `not_tomato_leaf` | 3,346 | 3,931 | 807 |
| **Tổng `train`** | **14,658** | **15,591** | **6,762** |
| `val_select` + `val_calib` | 1,506 + 1,501 | 1,493 + 1,647 | 1,422 + 1,527 |

Cả v4 và v4.1 dùng thêm `557` ảnh nền `bg_pool` khi ghép nền.

## 3. Tỉ Lệ Đúng (`Recall`) Từng Bệnh Của `G2_v4_B_fresh384` (Active Base)

| Lớp bệnh | `legacy` (2,647) | `external` (460) | `plantdisease` (210) | `UAE unseen` (211) | `test.rar` Tag `L` (173) | `slif` / `ylcv` | `eval-fresh` (342) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `bacterial_spot` | 68.04% (132/194) | 24.55% (27/110) | — | 27.08% (26/96) | 21.05% (4/19) | `slif`: 0.00% (0/21) | 18.75% (3/16) |
| `early_blight` | 62.09% (380/612) | — | — | 45.45% (5/11) | 77.27% (17/22) | — | 21.43% (3/14) |
| `late_blight` | 81.12% (159/196) | 76.29% (74/97) | 57.14% (52/91) | — | 84.62% (11/13) | — | 50.00% (4/8) |
| `leaf_mold` | 97.40% (75/77) | — | — | — | 72.73% (24/33) | — | 68.29% (28/41) |
| `septoria_leaf_spot` | 91.71% (343/374) | — | — | — | 46.43% (13/28) | — | 50.00% (3/6) |
| `spider_mites` | 98.67% (74/75) | — | — | — | 85.29% (29/34) | — | 100.00% (1/1) |
| `yellow_leaf_curl` | 43.69% (135/309) | — | — | — | 75.00% (3/4) | `ylcv`: 73.33% (11/15) | 75.00% (9/12) |
| `healthy` | 69.46% (357/514) | 84.15% (154/183) | 75.63% (90/119) | 89.42% (93/104) | 100.00% (20/20) | — | 50.00% (2/4) |
| `not_tomato_leaf` | 86.15% (255/296) | 100.00% (70/70) | — | — | OOS rej: 78.57% (44/56) | — | 82.08% (197/240) |

## 4. Báo Cáo Chi Tiết & Bộ Script Đánh Giá / Huấn Luyện

- **Báo cáo & kết quả JSON theo từng đợt:**
  - `G2` v1: `docs/progress/2026-11-18-cnn-bigru/` (`benchmark-results.json`, `registration.json`, `colab_cells.py`)
  - `G2` v2: `docs/progress/2026-11-28-g2-leaf-v2/`
  - `G2` v3: `docs/progress/2026-11-29-g2-leaf-v3/` (`all-models-benchmark-v3.json`)
  - `G2` v4 (`G2_v4_B_fresh384`): `docs/progress/2026-11-30-g2-leaf-v4/` (`model-registry-and-state-v4.md`, `diag-ep30-ema-report.md`, `diag-ep30-ema-benchmark.json`, `eval_v4_diag_ep30.py`, `g2-leaf-v4-colab.ipynb`)
  - `G2` v4.1: `docs/progress/2026-12-01-g2-leaf-v4-1/` (`wave1-retro-lessons.md`, `wave1-v4-error-audit.md`, `eval_v4_1_benchmark.py`, `eval_v4_1_hold_diag.py`, `g2-leaf-v4-1-colab.ipynb`, `hold-evidence/`)
  - `G2` v4.2 (pilot Option 2b `NO_GO`): `docs/progress/2026-12-03-g2-leaf-v4-2/` (`v4-2-option-c-pilot-plan.md`, `pilot-ep8-gate-verdict.json`, `v4-2-fresh-baselines.json`, `stop-decision-v4-2.md`, `eval_v4_2_pilot_gate.py`, `eval_v4_2_fresh_baselines.py`, `g2-leaf-v4-2-pilot-colab.ipynb`)
  - `G2 Fruit` (nhánh phân loại quả): `docs/progress/2026-11-20-g2-fruit/`, `2026-11-24-g2-fruit-v2/`, `2026-11-25-g2-fruit-v3/`
- **Module lõi để huấn luyện và benchmark trên máy mới:** `ai/cnn_gru_train.py`, `ai/cnn_gru_model.py`, `ai/cnn_gru_inference.py`, `ai/calibration.py`. Ba module đánh giá cũ `ai/benchmark.py`, `ai/evaluate.py`, `ai/evaluation_protocol.py` đã gỡ khỏi `main` từ `v0.3.0` và còn ở commit `701b220`.
