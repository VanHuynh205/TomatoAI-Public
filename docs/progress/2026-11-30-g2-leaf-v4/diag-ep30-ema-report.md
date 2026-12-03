# Báo cáo chẩn đoán cục bộ G2-Leaf v4 (`G2_v4_B_fresh384`, Epoch 30 EMA — `EXPLORATORY_HOLD`)

> [!IMPORTANT]
> **Trạng thái:** `EXPLORATORY_HOLD — DIAGNOSTIC ONLY` (trích từ `last.pt` epoch 30 EMA sau khi Cell 3 dừng `G2_LEAF_V4_HOLD` do `f1_nonlab_bs = 0.0 < 0.55`). **Không promote vào `ai/artifacts/`**.

- **JSON nguồn:** [diag-ep30-ema-benchmark.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json)
- **Script:** [eval_v4_diag_ep30.py](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/eval_v4_diag_ep30.py)
- **Parity batch vs single (FP32 2-view TTA):** `4.77e-07` (`< 1e-5`, PASS)
- **CPU latency (384 px, 20 ảnh):** median **`346.73 ms`**, p95 `603.40 ms` (`<= 450 ms`, PASS)
- **Hiệu chuẩn (`val_calib`, 1,501 ảnh):** `calibration_status = OK`, `T = 1.4411`, `tau_neg = 0.4316`, `tau_cov = 0.7506`, `threshold = 0.7506`, OOS reject `99.08%` (`324/327`, Hard OOS `F=33/33`, `S=24/24`, `M=36/36`, `X=43/43` đều `100%`), độ phủ non-lab `80.11%`.

## 1. Tổng hợp 7 bộ holdout (`v4 ep30 EMA` vs `G2_v3_B_recipe` vs `G2_v2_full`)

| Bộ đánh giá | Chỉ số | `G2_v4_B` (ep30 EMA) | `G2_v3_B_recipe` | `G2_v2_full` | Chênh lệch vs v3 |
| --- | --- | ---: | ---: | ---: | ---: |
| `legacy` (2,647) | All Acc / mF1 / Field Acc | **72.16% / 74.97% / 61.21%** | 67.55% / 71.29% / 53.76% | 69.13% / 72.06% / 55.26% | **+4.61 / +3.68 / +7.45 pp** |
| `external` (460) | All Acc / mF1 / Field Acc | **70.65% / 74.50% / 79.14%** | 65.65% / 70.41% / 79.14% | 64.57% / 71.16% / 66.91% | **+5.00 / +4.09 / +0.00 pp** |
| `plantdisease` (210) | All Acc / HLT / LB | **67.62% / 75.63% / 57.14%** | 50.00% / 66.39% / 28.57% | 64.29% / 89.92% / 30.77% | **+17.62 / +9.24 / +28.57 pp** |
| `test.rar tag_L` (173) | Acc / mF1 | **69.94% / 70.57%** | 66.47% / 67.50% | 57.80% / 59.89% | **+3.47 / +3.07 pp** |
| `test.rar unexp` (136) | Acc / mF1 | **66.91% / 66.65%** | 63.97% / 63.96% | 48.53% / 51.90% | **+2.94 / +2.69 pp** |
| `test.rar clean` (121) | Acc / mF1 | **62.81% / 65.62%** | 59.50% / 63.39% | 42.15% / 43.16% | **+3.31 / +2.23 pp** |
| `test.rar OOS` (56) | Reject / raw_neg | **78.57% (44/56) / 26/56** | 73.21% (41/56) / 14/56 | 85.71% (48/56) / 27/56 | **+5.36 pp / +12 ảnh** |
| `new_unseen` (UAE, 211) | All Acc / mF1 (`CI: N/A`) | **58.77%** / 60.16% | 54.98% / **64.11%** | 55.45% / 51.81% | **+3.79** / -3.95 pp |
| `slif` (BS, 21) | Acc | 0.00% (0/21) | 0.00% (0/21) | 9.52% (2/21) | 0.00 pp |
| `ylcv_clean` (15) | Acc (mô tả theo nguồn) | 73.33% (11/15) | 73.33% (11/15) | 73.33% (11/15) | 0.00 pp |

## 2. Chi tiết theo 4 lớp mục tiêu & 4 lớp khóa (`test.rar tag_L` + slices)

| Lớp / Slice | `G2_v4_B` (ep30 EMA) | `G2_v3_B_recipe` | `G2_v2_full` | Ghi chú |
| --- | ---: | ---: | ---: | --- |
| `late_blight` (`plantdisease` 91) | **57.14%** (52/91) | 28.57% (26/91) | 30.77% (28/91) | Tăng gấp đôi (+28.6 pp) |
| `late_blight` (`test.rar` 13) | **84.62%** (11/13) | 61.54% (8/13) | 76.92% (10/13) | Tăng mạnh (+23.1 pp) |
| `septoria_leaf_spot` (`test.rar` 28) | **46.43%** (13/28) | 25.00% (7/28) | 39.29% (11/28) | Tăng mạnh (+21.4 pp, đạt ngưỡng `>=46%`) |
| `yellow_leaf_curl` (`ylcv_clean` 15 / `test.rar` 4) | 11/15 (EPPO 8/9, iNat 2/4, Digi 1/2) / 3/4 | 11/15 / 3/4 | 11/15 / 3/4 | Ổn định; `tom2024 HLT` tăng **74.0% -> 83.1%** |
| `bacterial_spot` (`Taiwan` 110 / `test.rar` 19 / `SLIF` 21) | 24.55% / 21.05% (4/19) / 0/21 | 31.82% / 26.32% (5/19) / 0/21 | 25.45% / 21.05% (4/19) / 2/21 | **Điểm yếu duy nhất chưa cải thiện** (do thiếu nguồn BS ngoài vườn) |
| `spider_mites` (`test.rar` 34 / `legacy PV`) | 85.29% (29/34) / 98.67% | 91.18% (31/34) / 100.00% | 44.12% (15/34) / - | Giữ vững vùng cao; `UAE BS->SM` còn `36/96` |
| `leaf_mold` (`test.rar` 33) | 72.73% (24/33) | 75.76% (25/33) | 72.73% (24/33) | Đạt sàn `>= 24/33` |
| `early_blight` (`test.rar` 22 / `legacy PV` / `EB fp`) | **77.27%** (17/22) / **92.00%** / `fp=27` | 72.73% (16/22) / 78.67% | 59.09% (13/22) | `PV EB` tăng +13.3 pp, nhưng `EB fp=27` trên `test.rar` (12 SLS + 9 BS + 4 LM + 2 LB) |
| `healthy` (`test.rar` 20 / `tom2024` 77) | **100.00%** / **83.12%** (`HLT->YLC=5/77`) | 100.00% / 74.03% | 100.00% | `tom2024 HLT` cải thiện +9.1 pp |
