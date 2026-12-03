# Báo Cáo Đánh Giá Đối Chứng & Tiêu Chí Thăng Hạng G2-Leaf v3 (`g2-leaf-v3-20261129`)

Đợt đánh giá cục bộ Phase 4 đã hoàn tất cho hai ứng viên v3 huấn luyện trên Google Colab Pro `NVIDIA L4` (`G2_v3_A_cont` @ `288 px` và `G2_v3_B_recipe` @ `384 px`) đối chiếu cùng 6 model lịch sử (`G2_v2_full`, `G2_v2_base`, `G2` v1, `DINOv2 v1 280`, `G1`, `G3`) trên đủ **6 tập test** phân theo 4 mức độ khó từ lá đơn nền đơn giản đến nhà kính, ảnh nhiều lá nền phức tạp/thực địa và an toàn từ chối ảnh ngoài phạm vi.

- **Quyết định Promotion Gate:** **`HOLD_KEEP_V2`** (cả `G2_v3_A_cont` và `G2_v3_B_recipe` cùng đạt `3/10` hạng mục bắt buộc, chưa đủ `10/10` để tự động thay `ai/artifacts/`).
- **Trạng thái `ai/artifacts/`:** Giữ nguyên trạng model hiện tại; **không** ghi đè trọng số phát hành.
- **Dữ liệu nguồn đầy đủ:** [all-models-benchmark-v3.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/all-models-benchmark-v3.json), script đánh giá [eval_v3_benchmark.py](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/eval_v3_benchmark.py), nhật ký Colab [colab-run-log-v3.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/colab-run-log-v3.md), kiểm kê `.scratch` [colab-results-inventory.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/colab-results-inventory.json).

---

## 1. Toàn Vẹn Bundle, Parity FP32 Cục Bộ, Độ Trễ CPU & Guardrail Phase 1

| Hạng mục | `G2_v3_A_cont` (`288 px`) | `G2_v3_B_recipe` (`384 px`) | `G2_v2_full` (`288 px`, mốc) |
| --- | ---: | ---: | ---: |
| `validate_cnn_gru_export(require_trained=True)` | PASS (`117.7 MB`) | PASS (`117.7 MB`) | PASS (`117.7 MB`) |
| SHA-256 3 tệp khớp `frozen-model.json` | 3/3 khớp | 3/3 khớp | 3/3 khớp |
| Best epoch / variant (`val_select`) | Ep `4` (`raw`) | Ep `22` (`raw`) | Ep `25` (`ema`) |
| `best_s_select` (`val_select` v3) | `0.7627` | `0.7894` | — |
| `f1_nonlab_bs` tại best (max mọi epoch) | `0.0000` (max `0.1081`) | `0.2029` (max `0.2985`) | — |
| `recall_nonlab_healthy` / `recall_negative` | `0.9660` / `0.9714` | `0.9617` / `0.9600` | `0.9585` / `0.9657` |
| `guardrail_passed` (`min_bs_f1 >= 0.55`, `sup=25`) | `false` | `false` | `false` |
| Hiệu chuẩn `T` / `threshold` / `val_calib` NegRej | `1.1392` / `0.8497` / `99.48%` | `1.0264` / `0.8229` / `97.91%` | `0.9516` / `0.9609` / `99.48%` |
| Parity Windows CPU vs Colab GPU (5 PNG FP32) | **`7.09e-6`** (`< 1e-5`, 5/5 khớp) | **`5.81e-6`** (`< 1e-5`, 5/5 khớp) | `5.72e-6` (`< 1e-5`) |
| Độ trễ CPU 2-view TTA (20 ảnh, gồm decode PIL) | Trung vị **`212.97 ms`** (p95 `343.92 ms`, đạt `<= 300 ms`) | Trung vị **`314.35 ms`** (p95 `432.65 ms`, đạt `<= 450 ms`) | Trung vị **`197.52 ms`** |

- Hai tệp bất biến được kiểm SHA-256 trước và sau chạy: `C:\Users\admin\Downloads\test.rar` (`fe86e9ef230ec3842d47d4fc6cb9e757fa50c5a2737365614310f2e40e2086e2`) và [2026-11-28-g2-review-gate.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/verification/2026-11-28-g2-review-gate.json) (`17f42609f8ef6c6fd192e981a5546d3493f2c278f3f345f5e60e1279b0430da7`). Toàn bộ `231` tệp tạm `DISPOSABLE` trong `.scratch/g2-leaf-v3-20261129/test_rar_readonly/` đã được xóa sạch và xác minh lại `45` tệp `KEEP_EVIDENCE`.

---

## 2. Bảng So Sánh 8 Model Theo Tiến Trình Độ Khó Ảnh

*Lưu ý: Ba model `DINOv2 v1 280`, `G1` và `G3` đã thu hồi tệp trọng số khỏi đĩa theo kiểm kê giữ lại ngày 19/11, nên kết quả 5 tập cũ lấy nguyên trạng từ [all-models-benchmark.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-28-g2-leaf-v2/all-models-benchmark.json) và tập mới `new_unseen_holdout` (UAE 2026) ghi `N/A`.*

### Mức 1: Lá đơn, nền đơn giản (Controlled / Simple Background)

| Model | `plantvillage` (`600`, `legacy`)<br>Acc / mF1 | `plantdisease` (`210`, HLT+LB)<br>Acc / mF1 | `taiwan_tomato` nền đơn (`251`)<br>Raw Acc | `test.rar` nền đơn (`35`: 15 PV SpM + 20 HLT trắng)<br>Raw Acc |
| --- | ---: | ---: | ---: | ---: |
| **`G2_v3_B_recipe`** (`384 px`) | `95.83%` / `0.9574` | `50.00%` / `0.6192` | `49.00%` | **`100.00%`** |
| **`G2_v3_A_cont`** (`288 px`) | `97.67%` / `0.9765` | **`65.24%`** / `0.7007` | `45.82%` | **`100.00%`** |
| **`G2_v2_full`** (`288 px`) | `98.00%` / `0.9800` | `64.29%` / **`0.7025`** | `53.39%` | **`100.00%`** |
| **`G2_v2_base`** (`288 px`) | **`98.50%` / `0.9850`** | `23.33%` / `0.3718` | `59.76%` | `N/A` |
| **`G2`** (v1, `288 px`) | `96.50%` / `0.9648` | `38.10%` / `0.4801` | `N/A` | `N/A` |
| **`DINOv2 v1 280`** | `98.33%` / `0.9832` | `56.67%` / `0.6648` | **`66.53%`** | `N/A` |
| **`G1`** (`ResNet50`) | `97.00%` / `0.9699` | `6.67%` / `0.1288` | `N/A` | `N/A` |
| **`G3`** (`EffNetV2-S`) | `97.67%` / `0.9764` | `46.67%` / `0.5604` | `N/A` | `N/A` |

### Mức 2: Nhà kính / Bán thực địa (Greenhouse / Semi-controlled)

*`new_unseen_holdout` (`ad_dataset_uae_2026`, `211` ảnh: `104` `healthy`, `96` `bacterial_spot`, `11` `early_blight`) thuộc duy nhất 1 `group` (`ad_uae:greenhouse_holdout`), nên paired group bootstrap 95% CI là `N/A`.*

| Model | `new_unseen_holdout` UAE (`211`)<br>Raw Acc / 3-class mF1 \| Cov / Sel | UAE chi tiết từng lớp<br>HLT (`104`) / BS (`96`) / EB (`11`) Rec | `ghana_ccmt` (`345`)<br>Raw Acc | `imtiaz` (`18`)<br>Raw Acc |
| --- | ---: | ---: | ---: | ---: |
| **`G2_v3_B_recipe`** (`384 px`) | `54.98%` / **`0.6411`** \| `39.81%` / `70.24%` | `72.1%` / **`37.5%`** / **`45.5%`** | `92.17%` | **`100.00%`** |
| **`G2_v3_A_cont`** (`288 px`) | `49.29%` / `0.4764` \| `49.29%` / `72.12%` | `86.5%` / `10.4%` / `36.4%` | `95.07%` | **`100.00%`** |
| **`G2_v2_full`** (`288 px`) | **`55.45%`** / `0.5181` \| `41.23%` / **`88.51%`** | **`96.2%`** / `13.5%` / `36.4%` | `95.07%` | **`100.00%`** |
| **`G2_v2_base`** (`288 px`) | `50.71%` / `0.5179` \| `24.17%` / `74.51%` | `83.7%` / `16.7%` / `36.4%` | `95.65%` | **`100.00%`** |
| **`G2`** (v1, `288 px`) | `51.66%` / `0.4495` \| `54.50%` / `70.43%` | `92.3%` / `10.4%` / `27.3%` | `95.36%` | **`100.00%`** |
| **`DINOv2 v1 280`** | `N/A` (đã thu hồi trọng số) | `N/A` | **`97.97%`** | **`100.00%`** |
| **`G1`** (`ResNet50`) | `N/A` (đã thu hồi trọng số) | `N/A` | `93.33%` | **`100.00%`** |
| **`G3`** (`EffNetV2-S`) | `N/A` (đã thu hồi trọng số) | `N/A` | `93.91%` | **`100.00%`** |

### Mức 3: Ảnh nhiều lá, nền phức tạp / Thực địa (Field / Complex Background / Web)

| Model | `legacy` Field (`1.730`)<br>Acc / mF1 \| `legacy` Cov / Sel | `plantdoc` (`21`)<br>Acc | `external` Field (`139`)<br>Acc / mF1 \| `ext` Cov / Sel | `slif` (`21` BS)<br>Acc | `test.rar` Tag `L` (`173`)<br>Acc (Sel) | `test.rar` Clean (`138`)<br>Acc | `test.rar` Unexposed (`136`)<br>Acc | `test.rar` SpM vườn (`19`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`G2_v3_B_recipe`** | `53.76%` / `0.4681` \| `61.00%` / `78.94%` | **`80.95%`** | **`79.14%` / `0.8354`** \| `42.05%` / **`85.37%`** | `0.00%` (`0/21`) | **`66.47%`** (`81.98%`) | **`57.97%`** | **`63.97%`** | **`16/19` (`84.2%`)** |
| **`G2_v3_A_cont`** | `55.14%` / **`0.4797`** \| `60.02%` / `83.06%` | `76.19%` | `65.47%` / `0.6647` \| `34.36%` / `76.87%` | `0.00%` (`0/21`) | `65.32%` (`81.42%`) | `56.52%` | `58.09%` | `12/19` (`63.2%`) |
| **`G2_v2_full`** | **`55.26%`** / `0.4740` \| `54.96%` / **`86.22%`** | `76.19%` | `66.91%` / `0.6703` \| `35.90%` / `81.43%` | `9.52%` (`2/21`) | `57.80%` (**`83.65%`**) | `47.10%` | `48.53%` | `0/19` (`0.0%`) |
| **`G2_v2_base`** | `39.48%` / `0.3662` \| `57.72%` / `70.74%` | `66.67%` | `52.52%` / `0.5908` \| `41.28%` / `78.88%` | `47.62%` | `52.02%` (`78.82%`) | `48.55%` | `N/A` | `0/19` (`0.0%`) |
| **`G2`** (v1) | `42.37%` / `0.3609` \| `64.06%` / `70.12%` | `76.19%` | `55.40%` / `0.6070` \| `46.67%` / `75.82%` | `38.10%` | `56.65%` (`80.68%`) | `50.00%` | `N/A` | `0/19` (`0.0%`) |
| **`DINOv2 v1 280`** | `33.53%` / `0.2147` \| **`85.58%`** / `54.82%` | `76.19%` | `76.98%` / `0.7637` \| **`73.85%`** / `81.25%` | `61.90%` | `60.12%` (`73.08%`) | `50.72%` | `N/A` | `0/19` (`0.0%`) |
| **`G1`** (`ResNet50`) | `41.16%` / `0.3410` \| `70.06%` / `68.97%` | `71.43%` | `37.41%` / `0.3865` \| `40.51%` / `63.92%` | **`85.71%`** | `55.49%` (`75.47%`) | `44.20%` | `N/A` | `0/19` (`0.0%`) |
| **`G3`** (`EffNetV2-S`) | `42.60%` / `0.3583` \| `55.89%` / `78.84%` | `66.67%` | `41.73%` / `0.5182` \| `36.67%` / `67.13%` | `47.62%` | `54.34%` (`74.42%`) | `44.20%` | `N/A` | `1/19` (`5.3%`) |

#### Chi tiết từng lớp trên `test.rar` thẻ `L` (`173` ảnh) & Lát cắt chưa phơi nhiễm

| Lớp (`n` thẻ `L`) | `G2_v3_B_recipe` | `G2_v3_A_cont` | `G2_v2_full` | `DINOv2 v1 280` |
| --- | ---: | ---: | ---: | ---: |
| `bacterial_spot` (`19`) | `5/19` | `4/19` | `4/19` | **`13/19`** |
| `early_blight` (`22`) | `16/22` | **`19/22`** | `13/22` | `10/22` |
| `healthy` (`20`) | **`20/20`** | **`20/20`** | **`20/20`** | `19/20` |
| `late_blight` (`13`) | `8/13` | `9/13` | **`10/13`** | `8/13` |
| `leaf_mold` (`33`) | **`25/33`** | `21/33` | `24/33` | `23/33` |
| `septoria_leaf_spot` (`28`) | `7/28` | `10/28` | `11/28` | **`13/28`** |
| `spider_mites` (`34`: 15 PV + 19 vườn) | **`31/34`** (`16/19` vườn) | `27/34` (`12/19` vườn) | `15/34` (`0/19` vườn) | `15/34` (`0/19` vườn) |
| `yellow_leaf_curl` (`4`) | `3/4` | `3/4` | `3/4` | `3/4` |
| **Tổng thẻ `L` (`173`)** | **`115/173` (`66.47%`)** | `113/173` (`65.32%`) | `100/173` (`57.80%`) | `104/173` (`60.12%`) |
| **Lát cắt sạch chưa phơi nhiễm `tag_L_clean_unexposed` (`121`)** | **`59.50%`** | `52.89%` | `42.15%` | `N/A` |
| **`external_unexposed` (`459`, bỏ 1 ảnh `taiwan_tomato` trùng `plantseg_v7`)** | **`65.58%`** (field `78.99%`) | `59.91%` (field `65.22%`) | `64.49%` (field `66.67%`) | `N/A` |

### Mức 4: An toàn chặn ảnh ngoài phạm vi (Negative / OOS Rejection)

| Model | `legacy` Neg (`296`) | `legacy_minus_P106` (`295`)<br>All Acc / NegRej | `external` Neg (`tom2024`, `70`) | `test.rar` OOS (`56`: F24/X19/M12/S1) |
| --- | ---: | ---: | ---: | ---: |
| **`G2_v3_B_recipe`** | `95.95%` | `67.57%` / `96.27%` | **`100.00%`** | `73.21%` (`41/56`) |
| **`G2_v3_A_cont`** | `96.28%` | `68.97%` / `96.61%` | **`100.00%`** | `83.93%` (`47/56`) |
| **`G2_v2_full`** | `97.30%` | **`69.16%`** / `97.63%` | **`100.00%`** | `85.71%` (`48/56`) |
| **`G2_v2_base`** | **`98.65%`** | `58.99%` / `98.98%` | **`100.00%`** | `92.86%` (`52/56`) |
| **`G2`** (v1) | `96.96%` | `N/A` | `98.57%` | `87.50%` (`49/56`) |
| **`DINOv2 v1 280`** | `96.96%` | `55.44%` / **`100.00%`** | **`100.00%`** | `69.64%` (`39/56`) |
| **`G1`** (`ResNet50`) | `95.61%` | `N/A` | `98.57%` | `80.36%` (`45/56`) |
| **`G3`** (`EffNetV2-S`) | `96.62%` | `N/A` | **`100.00%`** | **`98.21%`** (`55/56`) |

---

## 3. So Sánh Ghép Cặp Paired Group Bootstrap 95% CI (`n_boot = 2.000`, seed `20261130`)

| Tập test | So sánh | Delta Raw Acc `[95% CI]` | Delta Field Acc `[95% CI]` | Delta Selective Acc `[95% CI]` |
| --- | --- | ---: | ---: | ---: |
| `legacy` (`2.647`) | `G2_v3_B_recipe − G2_v2_full` | `-1.59 pp` `[-3.15, -0.07]` | `-1.50 pp` `[-3.80, +0.70]` | `-7.28 pp` `[-9.56, -5.19]` |
| `legacy` (`2.647`) | `G2_v3_A_cont − G2_v2_full` | `-0.19 pp` `[-1.12, +0.72]` | `-0.12 pp` `[-1.38, +1.15]` | `-3.16 pp` `[-4.61, -1.71]` |
| `external` (`460`) | `G2_v3_B_recipe − G2_v2_full` | `+1.09 pp` `[-4.85, +6.94]` | **`+12.23 pp` `[+1.69, +20.98]`** | `+3.94 pp` `[-3.46, +11.68]` |
| `external` (`460`) | `G2_v3_B_recipe − G2_v3_A_cont` | **`+5.65 pp` `[+0.19, +11.22]`** | **`+13.67 pp` `[+5.31, +22.52]`** | **`+8.50 pp` `[+0.13, +18.11]`** |
| `plantdisease` (`210`) | `G2_v3_B_recipe − G2_v2_full` | **`-14.29 pp` `[-24.88, -2.20]`** | — | `-12.79 pp` `[-22.14, +0.58]` |
| `plantdisease` (`210`) | `G2_v3_A_cont − G2_v2_full` | `+0.95 pp` `[-2.20, +3.69]` | — | `+1.36 pp` `[-4.46, +5.32]` |
| `slif` (`21`) | `G2_v3_B_recipe − G2_v2_full` | `-9.52 pp` `[-23.81, +0.00]` | — | — |
| `test.rar` Tag `L` chưa phơi nhiễm (`136`) | `G2_v3_B_recipe − G2_v2_full` | **`+15.44 pp` `[+7.35, +23.53]`** | — | — |
| `test.rar` Tag `L` chưa phơi nhiễm (`136`) | `G2_v3_A_cont − G2_v2_full` | **`+9.56 pp` `[+2.94, +16.18]`** | — | — |
| `new_unseen_holdout` (`211`) | Mọi cặp | `N/A` (duy nhất 1 `group`) | `N/A` | `N/A` |

---

## 4. Bảng Chấm Cổng Thăng Hạng Cứng (Promotion Gate)

Để đạt `PROMOTE_CANDIDATE`, ứng viên phải PASS **10/10** hạng mục:

| # | Hạng mục | Ngưỡng bắt buộc | `G2_v3_A_cont` | `G2_v3_B_recipe` |
| --- | --- | --- | --- | --- |
| 1 | Toàn vẹn bundle & Parity | Export OK, `<= 256 MB`, parity `< 1e-5` | **PASS** (`117.7 MB`, `7.09e-6`) | **PASS** (`117.7 MB`, `5.81e-6`) |
| 2 | Guardrail `val_select` | `guardrail_passed=True` (`f1_nonlab_bs >= 0.55`, `sup>=25`) | **FAIL** (`f1=0.0000`) | **FAIL** (`f1=0.2029`) |
| 3 | An toàn OOS (`neg_reject`) | `leg >= 95%`, `ext >= 98.5%`, `rar_OOS >= 85%` | **FAIL** (`rar_OOS 83.93%`) | **FAIL** (`rar_OOS 73.21%`) |
| 4 | Điểm vận hành & Độ phủ | `ext Cov>=55%/Sel>=80%`; `leg Cov>=65%/Sel>=80%` | **FAIL** (`ext 34.4%/76.9%`, `leg 60.0%/83.1%`) | **FAIL** (`ext 42.1%/85.4%`, `leg 61.0%/78.9%`) |
| 5 | Thực địa tổng quát | `ext_field >= 74%`, `tom2024 HLT >= 83%`, `HLT->YLC <= 4/77` | **FAIL** (`65.5%`, `66.2%`, `12/77`) | **FAIL** (`ext_field 79.1%` PASS, `HLT->YLC 3/77` PASS, `tom2024 HLT 74.0%` FAIL) |
| 6 | P1 `bacterial_spot` ngoài trời | `Taiwan >= 42%`, `SLIF >= 45%`, `rar_BS >= 42%` | **FAIL** (`12.7%`, `0/21`, `4/19`) | **FAIL** (`31.8%`, `0/21`, `5/19`) |
| 7 | P2 `spider_mites` ngoài trời | `rar_garden >= 4/19` & `legacy_PV_SM >= 95%` | **PASS** (`12/19`, `100%`) | **PASS** (`16/19`, `100%`) |
| 8 | P3 `late_blight` vs `early_blight` | `plantdisease LB >= 50%` & `all_acc >= 72%` | **FAIL** (`LB 28.6%`, `65.2%`) | **FAIL** (`LB 28.6%`, `50.0%`) |
| 9 | P4/P5 & Không hồi quy `legacy` | `leg_field >= 55%`, `rar_SLS >= 46%`, `UAE mF1 >= v2+3pp` | **FAIL** (`55.1%`, `35.7%`, `-4.2 pp`) | **FAIL** (`53.8%`, `25.0%`, `+12.3 pp`) |
| 10 | Độ trễ CPU desktop | `<= 300 ms` (`288 px`) / `<= 450 ms` (`384 px`) | **PASS** (`212.97 ms`) | **PASS** (`314.35 ms`) |
| **Tổng** | **Quyết định cuối** | **10/10 PASS** | **`HOLD_KEEP_V2` (`3/10`)** | **`HOLD_KEEP_V2` (`3/10`)** |

---

## 5. Phân Tích Nguyên Nhân & Hướng Tiếp Theo

1. **Điểm đột phá thực sự của công thức v3 (`G2_v3_B_recipe` @ `384 px` + `v3_field` + `bg_pool` + cross-domain MixStyle):**
   - Giải quyết dứt điểm điểm mù nhện đỏ ngoài vườn: từ `0/19` ở toàn bộ model cũ lên **`16/19` (`84.2%`)**, giữ nguyên `100%` trên PlantVillage.
   - Nâng mạnh tổng quát hóa thực địa và nhà kính mới: `external` field tăng **`+12.23 pp`** (`79.14%`, vượt cả `DINOv2 v1 280` `76.98%`), `test.rar` Tag `L` chưa phơi nhiễm tăng **`+15.44 pp`** (`63.97%` vs `48.53%`), `new_unseen_holdout` UAE macro-F1 tăng **`+12.30 pp`** (`0.6411` vs `0.5181`), và lỗi `tom2024 HLT->YLC` giảm từ `12/77` xuống `3/77`.
2. **Bốn điểm nghẽn khiến v3 phải giữ `HOLD_KEEP_V2`:**
   - **`bacterial_spot` ngoài trời vẫn sụp trên `SLIF` (`0/21`) và thấp trên `val_select` (`f1_nonlab_bs = 0.2029`):** Dữ liệu train `bacterial_spot` ngoài thực địa (không phải nền đơn tách lá) còn quá ít và bị nhầm mạnh sang `spider_mites` (`44/96` ảnh BS của UAE bị đoán thành `spider_mites` sau khi thêm `wur_spidermite_v1` + aug mạnh) và `septoria_leaf_spot` (`27/110` trên Taiwan).
   - **Hồi quy trên lá đơn nền đơn giản (`plantdisease` tụt `-14.29 pp` xuống `50.0%`):** Trên `G2_v3_B_recipe`, `36/119` ảnh `healthy` nền đơn bị đẩy sang `bacterial_spot` và `32/91` ảnh `late_blight` bị nhầm sang `early_blight`, cho thấy `bg_pool` + `v3_field` làm lệch phân phối khi gặp lá đơn nền sạch nếu tỷ lệ cooldown/controlled quá thấp.
   - **Tỷ lệ chặn OOS `test.rar` giảm ở nhánh B (`73.21%` vs `85.71%` của `G2_v2_full`):** Ngưỡng vận hành `0.8229` (giảm từ `0.9609`) giúp tăng coverage nhưng làm lọt thêm ảnh quả/ghép/cận nhện trong `test.rar`.
   - **Lớp `septoria_leaf_spot` trên `test.rar` (`7/28`):** Giảm so với `G2_v2_full` (`11/28`) và `DINOv2` (`13/28`).
3. **Đề xuất hướng tiếp theo trước khi mở đợt train v4:**
   - Giữ nguyên `ai/artifacts/` hiện tại (hoặc hỏi người dùng nếu muốn thử nghiệm `G2_v3_B_recipe` ở chế độ staging riêng cho bài toán thực địa/nhện đỏ).
   - Nếu tiếp tục cải thiện sang v4: (a) bổ sung nguồn `bacterial_spot` thực địa có kiểm chứng nhãn và giảm trọng số/tỷ lệ `wur_spidermite_v1` để chặn kéo `bacterial_spot -> spider_mites` (đã lộ rõ ở `44/96` ảnh UAE); (b) tăng pha cooldown nền sạch hoặc phối trộn `bg_composite_prob` nhẹ hơn (`0.25–0.35`) để không làm tụt `plantdisease`; (c) bổ sung ảnh quả/thân/ảnh ghép vào tập negative `val_calib` để giữ `rar_OOS >= 85%` ở ngưỡng `0.80–0.85`.

---

## 6. Kiểm Chứng Tự Động (Unit Test & Browser E2E)

1. **Unit & Integration Tests (Python):**
   - Lệnh: `.venv-dev\Scripts\python.exe -m pytest tests/ai/test_cnn_gru_inference.py backend/tests desktop/tests -v`
   - Kết quả: **`389 passed, 1 warning in 72.81s`**.
2. **Lint Script Đánh Giá:**
   - Lệnh: `.venv-dev\Scripts\python.exe -m ruff check docs/progress/2026-11-29-g2-leaf-v3/eval_v3_benchmark.py`
   - Kết quả: **`All checks passed!`** (`0` lỗi).
3. **Browser E2E (`frontend/e2e.cnn-gru.config.ts`) trỏ tạm vào `G2_v3_B_recipe/model` (không sửa `ai/artifacts/`):**
   - Lệnh: `npx e2e run --config e2e.cnn-gru.config.ts` (với `TOMATO_E2E_MODEL_DIR=.scratch/g2-leaf-v3-20261129/colab_results/extracted/train/G2_v3_B_recipe/model`, `TOMATO_E2E_LEAF_IMAGE=parity-00-legacy.png`, `TOMATO_E2E_LEAF_CLASS_ID=bacterial_spot`, `TOMATO_E2E_NON_LEAF_IMAGE=parity-04-legacy.png`, `TOMATO_E2E_REQUIRE_TRAINED=1`, token ngẫu nhiên tạm thời).
   - Kết quả: **`2 passed (2)` trong `9.72s`** (run `01a22c47-95f0-7a72-8c08-25d55c64f1b8`, báo cáo/trace tại `frontend/.e2e/cnn-gru/`):
     - `CNN-GRU bundle serves calibrated predictions and dynamic threshold in app` (`2.94s`) — PASS.
     - `CNN-GRU runtime preserves malformed-image rejection` (`416ms`) — PASS.
