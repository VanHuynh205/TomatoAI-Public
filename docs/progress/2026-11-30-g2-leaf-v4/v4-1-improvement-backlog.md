# Backlog cải thiện G2-Leaf v4.1

Tài liệu này tổng hợp kết quả chẩn đoán cục bộ của bản chạy `G2_v4_B_fresh384` (Epoch 30 EMA, trạng thái `EXPLORATORY_HOLD`, chưa promote vào `ai/artifacts/`) làm đầu vào trực tiếp cho vòng dữ liệu và công thức huấn luyện v4.1.

Nguồn đối chiếu chính:
- [diag-ep30-ema-benchmark.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json)
- [diag-ep30-ema-report.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-report.md)
- [all-models-benchmark-v3.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/all-models-benchmark-v3.json)
- [val_select_pair_confusion.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/diag_ep30_ema/val_select_pair_confusion.json)
- [val_select_per_source_report.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/diag_ep30_ema/val_select_per_source_report.json)
- [val_calib_hard_oos_by_bucket.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/diag_ep30_ema/val_calib_hard_oos_by_bucket.json)
- [registration-v4.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/registration-v4.json)

## 1. 3 điểm nghẽn phát hiện ở G2-Leaf v4

### 1.1. `bacterial_spot` ngoài vườn sụp đổ trên mọi tập không phải lab

Ở tập huấn luyện v4 (`1,364` ảnh `bacterial_spot`), có `692` ảnh `controlled` (`hossain_v1` `376`, `plantvillage` `314`, `plantseg_v7` `2`) và `672` ảnh non-lab. Riêng phần `field` (`404` ảnh) gần như dồn vào một nguồn duy nhất là `plantcity` (`399` ảnh, thêm `5` ảnh `imtiaz`), cùng `38` ảnh web `plantdoc` và `230` ảnh nhà kính `scidb_multimodal_tomato_2026` (bị giới hạn `sampler_caps.greenhouse = 0.45` và `sampler_domain_shares.greenhouse = 0.12`). Khi ra khỏi `plantcity` và lab, mô hình mất hoàn toàn khả năng nhận diện:

- `val_select` non-lab: `0/25` (`0.00%`, kích hoạt lệnh dừng `G2_LEAF_V4_HOLD` vì `f1_nonlab_bs = 0.0 < 0.55`; trong 25 ảnh này có `11` ảnh bị chốt `ok` sai nhãn và `14` ảnh `uncertain`).
  - `bapari_2025_v1` (`21` ảnh): dự đoán thành `early_blight` `8`, `healthy` `7`, `late_blight` `5`, `spider_mites` `1`.
  - `plantdoc` (`4` ảnh): dự đoán thành `septoria_leaf_spot` `3`, `healthy` `1`.
- `SLIF` (`21` ảnh BS ngoài vườn): `0/21` (`0.00%`), dự đoán thành `early_blight` `13`, `late_blight` `7`, `not_tomato_leaf` `1`.
- `test.rar tag_L` (`19` ảnh BS): `4/19` (`21.05%`), ngang v2 (`21.05%`) và thấp hơn v3 (`5/19 = 26.32%`). `15` ảnh sai rơi vào `early_blight` `9`, `septoria_leaf_spot` `5`, `not_tomato_leaf` `1`.
- `external` (`Taiwan`, `110` ảnh BS): `27/110` (`24.55%`), giảm `7.27 pp` so với v3 (`35/110 = 31.82%`). Phân bố sai tập trung ở `early_blight` `27`, `septoria_leaf_spot` `26`, `healthy` `11`, `late_blight` `6`, `leaf_mold` `5`, `not_tomato_leaf` `4`, `yellow_leaf_curl` `3`, `spider_mites` `1`.
- `UAE new_unseen` (`96` ảnh BS): `26/96` (`27.08%`), giảm `10.42 pp` so với v3 (`36/96 = 37.50%`). Cặp lệch `BS -> SM` vẫn còn `36/96` (`37.50%`), tiếp theo là `BS -> healthy` `22/96`.

### 1.2. Hút nhầm mạnh về `early_blight`

Mô hình v4 tăng recall `early_blight` trên `test.rar tag_L` lên `17/22` (`77.27%`, v3 là `72.73%`, v2 là `59.09%`) nhưng kéo theo `27` dương tính giả (`EB fp = 27`, precision chỉ còn `38.64%`, F1 `51.52%`). Dù đã giảm `11` ca so với v3 (`fp = 38`), con số này vẫn vượt trần `<= 18` tới `9` ảnh (v2 ở mức `fp = 16`):

- Phân rã `27` ảnh `EB fp` trên `test.rar tag_L`: `12` ảnh từ `septoria_leaf_spot`, `9` ảnh từ `bacterial_spot`, `4` ảnh từ `leaf_mold`, `2` ảnh từ `late_blight`.
- Trên `val_select` non-lab ([val_select_pair_confusion.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/diag_ep30_ema/val_select_pair_confusion.json)): hướng `septoria_leaf_spot -> early_blight` có `13` ca (chiều ngược `early_blight -> septoria_leaf_spot` chỉ `1` ca), cộng thêm `38` ảnh `yellow_leaf_curl` và `8` ảnh `bacterial_spot` bị hút sang `early_blight`.
- Trong [registration-v4.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/registration-v4.json), danh sách `hard_pairs` chỉ gồm `(LB, EB)`, `(BS, SLS)` và `(EB, BS)` hai chiều, thiếu hoàn toàn cặp `(septoria_leaf_spot, early_blight)` và `(bacterial_spot, spider_mites)`.

### 1.3. Hai ngưỡng hồi quy phục hồi mạnh so với v3 nhưng chưa chạm mốc v2

- `plantdisease` lớp `healthy`: v4 đạt `90/119` (`75.63%`), tăng `9.24 pp` so với v3 (`79/119 = 66.39%`), vẫn thiếu `15` ảnh (`12.61 pp`) so với đích `>= 105/119` (`88.24%`) và thấp hơn v2 (`107/119 = 89.92%`).
- `test.rar` OOS (`56` ảnh gồm `F=24`, `X=19`, `M=12`, `S=1`): v4 từ chối `44/56` (`78.57%`) và nhận đúng lớp âm thô `raw_neg = 26/56` (`46.43%`). So với v3 (`41/56 = 73.21%`, `raw_neg = 14/56`), v4 phục hồi thêm `+3` ảnh reject và `+12` ảnh `raw_neg`, nhưng vẫn dưới đích reject `>= 48/56` (`85.71%`, bằng v2) thiếu `4` ảnh và dưới đích `raw_neg >= 28/56` (`50.00%`) thiếu `2` ảnh.
- Điểm đáng chú ý khi đối chiếu [val_calib_hard_oos_by_bucket.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/diag_ep30_ema/val_calib_hard_oos_by_bucket.json): trên `val_calib`, mọi bucket Hard OOS (`F=33/33`, `S=24/24`, `M=36/36`, `X=43/43`) đều đạt reject `100%` (tổng OOS `324/327 = 99.08%`, `raw_neg` `94.19%`), cho thấy miền OOS ở `test.rar` vẫn khó hơn tập `val_calib` hiện tại, đặc biệt ở các ảnh lá thực vật gần họ cà và ảnh pha trộn `M`/`X` (nơi `raw_negative_recall` trên `val_calib` thấp nhất là `M = 88.89%` và `X = 93.02%`).

## 2. Bảng recall từng bệnh trên đủ 7 bộ holdout (`v4 ep30 EMA` vs `G2_v3_B_recipe` vs `G2_v2_full`)

Các số liệu dưới đây là raw recall (`tp/support`) tính trực tiếp từ [diag-ep30-ema-benchmark.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json) và [all-models-benchmark-v3.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/all-models-benchmark-v3.json). Ký hiệu `-` nghĩa là lớp đó không có mẫu (`support = 0`) trong bộ đánh giá tương ứng.

### 2.1. `test.rar tag_L` (173 ảnh)

| Lớp bệnh | `G2_v4_B` (ep30 EMA) | `G2_v3_B_recipe` | `G2_v2_full` | Chênh lệch v4 vs v3 |
| --- | ---: | ---: | ---: | ---: |
| `bacterial_spot` | 21.05% (4/19) | 26.32% (5/19) | 21.05% (4/19) | -5.26 pp |
| `early_blight` | 77.27% (17/22) | 72.73% (16/22) | 59.09% (13/22) | +4.55 pp |
| `late_blight` | 84.62% (11/13) | 61.54% (8/13) | 76.92% (10/13) | +23.08 pp |
| `leaf_mold` | 72.73% (24/33) | 75.76% (25/33) | 72.73% (24/33) | -3.03 pp |
| `septoria_leaf_spot` | 46.43% (13/28) | 25.00% (7/28) | 39.29% (11/28) | +21.43 pp |
| `spider_mites` | 85.29% (29/34) | 91.18% (31/34) | 44.12% (15/34) | -5.88 pp |
| `yellow_leaf_curl` | 75.00% (3/4) | 75.00% (3/4) | 75.00% (3/4) | 0.00 pp |
| `healthy` | 100.00% (20/20) | 100.00% (20/20) | 100.00% (20/20) | 0.00 pp |

### 2.2. `external` (460 ảnh: `taiwan_tomato` 313 + `tom2024` 147)

| Lớp bệnh | `G2_v4_B` (ep30 EMA) | `G2_v3_B_recipe` | `G2_v2_full` | Chênh lệch v4 vs v3 |
| --- | ---: | ---: | ---: | ---: |
| `bacterial_spot` | 24.55% (27/110) | 31.82% (35/110) | 25.45% (28/110) | -7.27 pp |
| `late_blight` | 76.29% (74/97) | 79.38% (77/97) | 63.92% (62/97) | -3.09 pp |
| `healthy` | 84.15% (154/183) | 66.12% (121/183) | 74.86% (137/183) | +18.03 pp |
| `not_tomato_leaf` | 100.00% (70/70) | 98.57% (69/70) | 100.00% (70/70) | +1.43 pp |

Riêng lát cắt `tom2024 healthy` (77 ảnh): v4 đạt `83.12%` (`64/77`, `HLT -> YLC = 5/77`), tăng `+9.09 pp` so với v3 (`74.03%`).

### 2.3. `legacy` (2,647 ảnh: `rachin`, `plantvillage`, `ghana_ccmt`, `plantdoc`, `plantdoc_other_leaves`, `soilclass`, `openimages_hands`, `imtiaz`)

| Lớp bệnh | `G2_v4_B` (ep30 EMA) | `G2_v3_B_recipe` | `G2_v2_full` | Chênh lệch v4 vs v3 |
| --- | ---: | ---: | ---: | ---: |
| `bacterial_spot` | 68.04% (132/194) | 76.29% (148/194) | 68.04% (132/194) | -8.25 pp |
| `early_blight` | 62.09% (380/612) | 62.25% (381/612) | 54.90% (336/612) | -0.16 pp |
| `late_blight` | 81.12% (159/196) | 56.63% (111/196) | 59.69% (117/196) | +24.49 pp |
| `leaf_mold` | 97.40% (75/77) | 97.40% (75/77) | 100.00% (77/77) | 0.00 pp |
| `septoria_leaf_spot` | 91.71% (343/374) | 92.25% (345/374) | 94.92% (355/374) | -0.53 pp |
| `spider_mites` | 98.67% (74/75) | 100.00% (75/75) | 100.00% (75/75) | -1.33 pp |
| `yellow_leaf_curl` | 43.69% (135/309) | 24.27% (75/309) | 23.95% (74/309) | +19.42 pp |
| `healthy` | 69.46% (357/514) | 60.70% (312/514) | 76.65% (394/514) | +8.75 pp |
| `not_tomato_leaf` | 86.15% (255/296) | 89.86% (266/296) | 91.22% (270/296) | -3.72 pp |

### 2.4. `plantdisease` (210 ảnh)

| Lớp bệnh | `G2_v4_B` (ep30 EMA) | `G2_v3_B_recipe` | `G2_v2_full` | Chênh lệch v4 vs v3 |
| --- | ---: | ---: | ---: | ---: |
| `late_blight` | 57.14% (52/91) | 28.57% (26/91) | 30.77% (28/91) | +28.57 pp |
| `healthy` | 75.63% (90/119) | 66.39% (79/119) | 89.92% (107/119) | +9.24 pp |

### 2.5. `SLIF` (21 ảnh)

| Lớp bệnh | `G2_v4_B` (ep30 EMA) | `G2_v3_B_recipe` | `G2_v2_full` | Chênh lệch v4 vs v3 |
| --- | ---: | ---: | ---: | ---: |
| `bacterial_spot` | 0.00% (0/21) | 0.00% (0/21) | 9.52% (2/21) | 0.00 pp |

### 2.6. `UAE new_unseen` (211 ảnh, `ci_mode = N/A`)

| Lớp bệnh | `G2_v4_B` (ep30 EMA) | `G2_v3_B_recipe` | `G2_v2_full` | Chênh lệch v4 vs v3 |
| --- | ---: | ---: | ---: | ---: |
| `bacterial_spot` | 27.08% (26/96) | 37.50% (36/96) | 13.54% (13/96) | -10.42 pp |
| `early_blight` | 45.45% (5/11) | 45.45% (5/11) | 36.36% (4/11) | 0.00 pp |
| `healthy` | 89.42% (93/104) | 72.12% (75/104) | 96.15% (100/104) | +17.31 pp |

### 2.7. `ylcv_clean_holdout` (15 ảnh, báo cáo mô tả theo nguồn)

| Lớp bệnh / Nguồn | `G2_v4_B` (ep30 EMA) | `G2_v3_B_recipe` | `G2_v2_full` | Chênh lệch v4 vs v3 |
| --- | ---: | ---: | ---: | ---: |
| `yellow_leaf_curl` (tổng) | 73.33% (11/15) | 73.33% (11/15) | 73.33% (11/15) | 0.00 pp |
| `ylcv_eppo_tylcv0` | 88.89% (8/9, 1 -> `healthy`) | - | - | - |
| `ylcv_inat_begomovirus` | 50.00% (2/4, 2 -> `not_tomato_leaf`) | - | - | - |
| `ylcv_digigreen_2026` | 50.00% (1/2, 1 -> `leaf_mold`) | - | - | - |

## 3. Danh sách ưu tiên cải thiện cho v4.1 (mục tiêu tối thiểu `>= 65-70%`)

Bảng dưới liệt kê mọi lát cắt lớp bệnh trên 7 bộ holdout đang có recall dưới `65%` ở v4, sắp xếp nghiêm ngặt từ recall thấp nhất lên cao nhất.

| Ưu tiên | Lớp bệnh | Lát cắt holdout yếu nhất | Recall v4 | Recall v3 | Chênh lệch v4 vs v3 | Khoảng trống tới 65% | Khoảng trống tới 70% |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **P0** | `bacterial_spot` | `SLIF` (21) | 0.00% (0/21) | 0.00% | 0.00 pp | +65.00 pp | +70.00 pp |
| **P0** | `bacterial_spot` | `test.rar tag_L` (19) | 21.05% (4/19) | 26.32% | -5.26 pp | +43.95 pp | +48.95 pp |
| **P0** | `bacterial_spot` | `external` Taiwan (110) | 24.55% (27/110) | 31.82% | -7.27 pp | +40.45 pp | +45.45 pp |
| **P0** | `bacterial_spot` | `UAE new_unseen` (96) | 27.08% (26/96) | 37.50% | -10.42 pp | +37.92 pp | +42.92 pp |
| **P1** | `yellow_leaf_curl` | `legacy` (309) | 43.69% (135/309) | 24.27% | +19.42 pp | +21.31 pp | +26.31 pp |
| **P2** | `early_blight` | `UAE new_unseen` (11) | 45.45% (5/11) | 45.45% | 0.00 pp | +19.55 pp | +24.55 pp |
| **P2** | `early_blight` | `legacy` (612) | 62.09% (380/612) | 62.25% | -0.16 pp | +2.91 pp | +7.91 pp |
| **P3** | `septoria_leaf_spot` | `test.rar tag_L` (28) | 46.43% (13/28) | 25.00% | +21.43 pp | +18.57 pp | +23.57 pp |
| **P4** | `late_blight` | `plantdisease` (91) | 57.14% (52/91) | 28.57% | +28.57 pp | +7.86 pp | +12.86 pp |

Ghi chú bổ sung cho các lát cắt nằm trong dải `65-70%`: `legacy bacterial_spot` đạt `68.04%` (`132/194`, thiếu `1.96 pp` để chạm `70%`) và `legacy healthy` đạt `69.46%` (`357/514`, thiếu `0.54 pp` để chạm `70%`).

### P0: `bacterial_spot` (0.00% đến 27.08% trên các bộ ngoài vườn; gap `+37.92` đến `+70.00 pp`)

- **Hiện trạng & nguyên nhân gốc:** Lớp duy nhất đi lùi ở v4 trên mọi tập holdout ngoài vườn (`SLIF` `0/21`, `val_select` non-lab `0/25`, `test.rar` `4/19 = 21.05%`, `Taiwan` `27/110 = 24.55%`, `UAE` `26/96 = 27.08%`). Nguyên nhân nằm ở cấu trúc dữ liệu: `98.8%` ảnh `field` của lớp này (`399/404`) đến từ một nguồn duy nhất (`plantcity`), trong khi `230` ảnh nhà kính `scidb` bị trần `greenhouse` bóp tỷ trọng xuống `0.12`. Mô hình học đặc trưng nền của `plantcity` và lab thay vì đốm vi khuẩn ướt viền vàng trên lá thực địa.
- **Kế hoạch v4.1 (dữ liệu + công thức):**
  1. Bổ sung ít nhất `350-500` ảnh `bacterial_spot` ngoài vườn đa nguồn (iNaturalist Research Grade `Xanthomonas` trên *Solanum lycopersicum*, EPPO, extension universities, PlantSeg/FieldPlant đã QA sạch) với `>= 4` nguồn độc lập ngoài `plantcity` và `PlantVillage`, giữ strict dedup `pHash` + `SHA-256` chống rò rỉ với `SLIF`, `Taiwan`, `UAE` và `test.rar`.
  2. Tách trần `greenhouse` riêng cho `bacterial_spot` hoặc nới `max_source_share` / thêm trọng số theo nguồn để `scidb` không bị ép xuống quá thấp trong khi chờ nguồn field mới, đồng thời đảm bảo `val_select` non-lab `bacterial_spot` có `>= 40` ảnh từ tối thiểu `3` nguồn sạch (rà soát lại chất lượng nhãn `21` ảnh BS trong `bapari_2025_v1`, nơi mô hình đoán `7` ảnh là `healthy` và `8` ảnh là `early_blight`).
  3. Thêm cặp `("bacterial_spot", "spider_mites")` vào `hard_pairs` (hiện `UAE BS -> SM = 36/96`) với trọng số kiểm soát `0.06-0.08`, kết hợp bài học từ v3 là giữ `spider_mites` trên `test.rar >= 85%` để không làm sụp đổ lớp nhện đỏ như v2 (`44.12%`).

### P1: `yellow_leaf_curl` (43.69% trên `legacy`; gap `+21.31` đến `+26.31 pp`)

- **Hiện trạng & nguyên nhân gốc:** Đã tăng mạnh `+19.42 pp` trên `legacy` (`24.27% -> 43.69%`, `135/309`), giữ vững `73.33%` (`11/15`) trên `ylcv_clean_holdout` và `75.00%` (`3/4`) trên `test.rar`, đồng thời không còn phá `tom2024 healthy` (tăng từ `74.03%` lên `83.12%`). Tuy nhiên tập huấn luyện chỉ có `189` ảnh non-lab (`147` field, `8` web, `34` mixed) so với `700` ảnh lab, khiến `legacy` (chủ yếu từ `rachin`) vẫn dưới `50%` và `val_select` non-lab (`bapari_2025_v1`) chỉ đạt `7/114` (`6.14%`), với `56/123` ảnh rơi sang `healthy` và `38/123` ảnh rơi sang `early_blight`.
- **Kế hoạch v4.1 (dữ liệu + công thức):**
  1. Bổ sung `200-300` ảnh `yellow_leaf_curl` thực địa giai đoạn sớm và trung bình (xoăn lá nhẹ, vàng mép lá, chưa cháy lá) từ iNaturalist begomovirus/TYLCV, EPPO và nguồn khuyến nông để nâng tỷ lệ non-lab của lớp từ `21.3%` (`189/889`) lên `>= 45%`.
  2. Giữ bài học từ v3 -> v4: không tăng trọng số lớp YLC một cách thô bạo vì sẽ kéo `healthy -> YLC` tăng trở lại trên `tom2024` và `plantdisease`. Kiểm tra riêng bộ nhãn `bapari_2025_v1` (`114` ảnh YLC) để loại ảnh gắn nhãn sai hoặc lá khỏe lẫn vào `val_select`.

### P2: `early_blight` (45.45% trên `UAE`, 62.09% trên `legacy`; gap `+19.55` đến `+24.55 pp` trên `UAE`, `+2.91` đến `+7.91 pp` trên `legacy`; đồng thời `EB fp = 27` trên `test.rar`)

- **Hiện trạng & nguyên nhân gốc:** Lớp `early_blight` đang bị lệch hai đầu: hút quá mạnh các lớp đốm lá khác trên `test.rar` (`fp = 27` vs sàn `<= 18`, precision `38.64%`) và trên `val_select` non-lab (`54` fp riêng ở `bapari`), nhưng lại thiếu recall ở `UAE` (`5/11 = 45.45%`, mẫu nhỏ) và `legacy` (`380/612 = 62.09%`, chủ yếu `rachin`). Việc thiếu biên rạch ròi giữa vòng đồng tâm của *Alternaria solani* với đốm nhỏ của `septoria_leaf_spot` và `bacterial_spot` khiến lớp này trở thành "thùng chứa mặc định" cho mọi ảnh đốm lá ngoài vườn.
- **Kế hoạch v4.1 (dữ liệu + công thức):**
  1. Rà soát và lọc bớt ảnh `early_blight` mờ, thiếu vòng đồng tâm đặc trưng trong tập huấn luyện field (`647` ảnh), ưu tiên ảnh rõ tổn thương đồng tâm và ảnh cận cảnh 384 px.
  2. Thêm trực tiếp cặp `("septoria_leaf_spot", "early_blight")` hai chiều vào `hard_pairs` và duy trì `("bacterial_spot", "early_blight")` để giảm `EB fp` trên `test.rar` về `<= 18` mà không đánh mất recall `>= 72%`.
  3. Theo dõi F1 và precision của `early_blight` trên `val_select` non-lab trong tiêu chí chọn checkpoint thay vì chỉ nhìn recall tổng.

### P3: `septoria_leaf_spot` (46.43% trên `test.rar tag_L`; gap `+18.57` đến `+23.57 pp`)

- **Hiện trạng & nguyên nhân gốc:** Tăng nhảy vọt `+21.43 pp` so với v3 (`25.00% -> 46.43%`, `13/28`) nhờ giữ được `1,045` ảnh non-lab và đầu vào 384 px, nhưng vẫn dưới ngưỡng `50%` trên `test.rar` (`12/28` ảnh bị kéo sang `early_blight`). Trên `val_select`, lớp này đạt `94.12%` (`112/119`) ở `ghana_ccmt` nhưng chỉ đạt `45.45%` (`5/11`) ở `plantdoc`, `0/12` ở `bapari` và `0/4` ở `plantseg_v7`. Nguyên nhân là `97.8%` ảnh field (`935/956`) chỉ đến từ `ghana_ccmt` (`600`) và `plantcity` (`335`), còn nguồn web/iNat mở mới có `110` ảnh.
- **Kế hoạch v4.1 (dữ liệu + công thức):**
  1. Bổ sung `200-300` ảnh `septoria_leaf_spot` thực địa từ nhiều giống cà chua và ánh sáng tự nhiên ngoài `ghana_ccmt`/`plantcity` (mở rộng `sls_inat_ccbync`, `inat_pathogens_open`, ảnh khuyến nông có đốm tròn tâm xám viền nâu đậm và ổ bào tử đen).
  2. Áp dụng `hard_pairs` cho `("septoria_leaf_spot", "early_blight")` để cắt dòng chảy `SLS -> EB` (`12/28` trên `test.rar`, `13` ca trên `val_select` non-lab).
  3. Hạ tỷ trọng lặp của `ghana_ccmt` bằng `max_source_share <= 0.35` cho riêng lớp `septoria_leaf_spot` để mô hình không quá khớp vào phông nền Tây Phi.

### P4: `late_blight` trên `plantdisease` (57.14%; gap `+7.86` đến `+12.86 pp`)

- **Hiện trạng & nguyên nhân gốc:** Đây là lớp cải thiện ấn tượng nhất của v4: tăng gấp đôi trên `plantdisease` (`28.57% -> 57.14%`, `52/91`), đạt `84.62%` (`11/13`) trên `test.rar`, `81.12%` (`159/196`) trên `legacy` và `76.29%` (`74/97`) trên `external`. Phần thiếu hụt tập trung ở `plantdisease` (`39/91` ảnh sai) và `fieldplant_v11` (`4/7 = 57.14%`), chủ yếu ở các tổn thương mốc sương lớn, chuyển nâu khô dễ lẫn với `early_blight` hoặc lá già.
- **Kế hoạch v4.1 (dữ liệu + công thức):**
  1. Giữ nguyên nền tảng đã chứng minh hiệu quả ở v4 (đầu vào `384 px`, `MixStyle` cross-domain `p = 0.35`, `bg_composite_prob = 0.25`, `cooldown` 6 epoch với `EMA`).
  2. Bổ sung `150-200` ảnh `late_blight` giai đoạn vết bệnh lan rộng/cháy rìa lá trong điều kiện nắng gắt và ánh sáng hỗn hợp (bổ sung cho `lb_inat_group_a` và `lb_wikimedia_expanded`), đồng thời giữ cặp `("late_blight", "early_blight")` trong `hard_pairs`.

### Bảo vệ hai ngưỡng hồi quy song song với P0-P4

- **`plantdisease healthy` (`75.63%`, đích `>= 105/119 = 88.24%`):** Giữ tỷ lệ `healthy` ngoài vườn đa điều kiện ánh sáng (lá có bụi, bóng râm, vết côn trùng nhẹ không phải bệnh) và tránh tăng trọng số lớp bệnh theo kiểu đẩy biên `healthy` lùi lại như v3.
- **`test.rar OOS` (`44/56 = 78.57%`, `raw_neg = 26/56`; đích `>= 48/56` và `raw_neg >= 28/56`):** Bổ sung thêm ảnh Hard OOS nhóm `M` (lá cây khác bị bệnh đốm, gần họ cà như khoai tây/ớt/cà tím) và `X` (cảnh trồng trọt lẫn nhiều bộ phận thân/quả/đất) vào tập huấn luyện `not_tomato_leaf`, đồng thời bổ sung nhóm tương đương vào `val_calib` để ngưỡng `tau_neg` / `tau_cov` bám sát độ khó thực tế của `test.rar`.
