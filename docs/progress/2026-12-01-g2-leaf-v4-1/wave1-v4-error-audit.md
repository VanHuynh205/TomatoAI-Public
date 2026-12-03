# Đợt 1B — Kiểm toán định lượng sâu lỗi G2-Leaf v4 (`G2_v4_B_fresh384`, ep30 EMA)

- **Ngày thực hiện:** 2026-12-01
- **Người phụ trách:** `v4-deep-auditor`
- **Phạm vi:** Phân tích read-only toàn bộ `history.json`, `diag-ep30-ema-benchmark.json`, `registration-v4.json`, `train-val-calib-v4.csv`, `split-lock-v4-report.json`, báo cáo chẩn đoán Astra #9, thuật toán `_water_fill` & training loop trong [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py), và kiểm tra trực quan nhãn `bapari_2025_v1` từ ảnh gốc trên đĩa.
- **Tài liệu đối chiếu chính:**
  - [diag-ep30-ema-benchmark.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json)
  - [registration-v4.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/registration-v4.json)
  - [build_v4_manifests.py](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/build_v4_manifests.py)
  - [eval_v4_diag_ep30.py](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/eval_v4_diag_ep30.py)
  - [ylcv-clean-holdout-staging.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/ylcv-clean-holdout-staging.csv)
  - [history.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/history.json)
  - [val_select_pair_confusion.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/diag_ep30_ema/val_select_pair_confusion.json)
  - [val_select_per_source_report.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/diag_ep30_ema/val_select_per_source_report.json)
  - [val_calib_hard_oos_by_bucket.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/diag_ep30_ema/val_calib_hard_oos_by_bucket.json)
  - [split-lock-v4-report.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/manifests/split-lock-v4-report.json)

---

## 1. Diễn biến 30 epoch từ `history.json` và nguyên nhân kích hoạt `G2_LEAF_V4_HOLD`

### 1.1. Nguyên nhân chính xác kích hoạt `G2_LEAF_V4_HOLD`

Trong [registration-v4.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/registration-v4.json#L1136-L1143), `G2_v4_B_fresh384` khóa chọn checkpoint chỉ trong giai đoạn cooldown (`select_cooldown_only = true`, ep 25–30) và bắt buộc vượt qua cả 3 guardrail trong [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py#L867-L933):

| Guardrail | Ngưỡng yêu cầu | Giá trị thực tế ep 25–30 (raw) | Giá trị thực tế ep 25–30 (EMA) | Kết quả |
| --- | ---: | ---: | ---: | :---: |
| `support_nonlab_bs >= min_bs_support` | `>= 25` | `25` | `25` | PASS |
| `min_healthy_nonlab_recall` | `>= 0.82` | `0.9702 – 0.9787` | `0.9702 – 0.9787` | PASS |
| `min_negative_recall` | `>= 0.92` | `0.9543 – 0.9657` | `0.9600 – 0.9657` | PASS |
| **`min_bs_nonlab_f1`** | **`>= 0.55`** | **`0.0000` (mọi ep 25–30)** | **`0.0000` (mọi ep 25–30)** | **FAIL** |

- Do `ep_best_key[0] == False` trên toàn bộ ep 25–30, biến `allow_best_update` tại [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py#L3088-L3091) luôn là `False`, dẫn đến `best_key is None` ở cuối ep 30 ([ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py#L3211-L3243)).
- Trainer ghi `selection-hold.json` với `reason = "NO_COOLDOWN_GUARDRAIL_CHECKPOINT"`, xóa bundle export cũ, trả mã thoát `2`, và Cell 3 ([colab_cells_v4.py](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/colab_cells_v4.py#L1061-L1073)) in `G2_LEAF_V4_HOLD`.
- **Quan trọng:** Không chỉ cooldown bị rớt, mà **cả 30 epoch không có epoch nào chạm nổi `0.55`**: đỉnh cao nhất lịch sử của `f1_nonlab_bs` chỉ đạt **`0.1667` EMA ở ep 6** (`4/25` recall) và **`0.1176` raw ở ep 5** (`3/25` recall). Từ **ep 16 đến ep 30**, EMA `f1_nonlab_bs` sụp hẳn về **`0.0000`** (`0/25`), còn raw chỉ lóe nhẹ ở ep 19 (`0.0800`) và ep 20 (`0.0976`) rồi về `0.0000` từ ep 21 đến ep 30.

### 1.2. Bảng diễn biến các mốc chính qua 30 epoch (`raw` vs `EMA`)

| Ep | Giai đoạn | CD | MixStyle | `train_loss` | Variant chọn | `raw s_select` | `ema s_select` | `raw nl_mF1` | `ema nl_mF1` | `raw bs_F1` | `ema bs_F1` | `ema hlt_R` | `ema neg_R` |
|---:|:---:|:---:|:---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | S1 | N | Y | 2.0315 | raw | 0.5279 | — | 0.4466 | — | 0.0290 | — | — | — |
| 2 | S1 | N | Y | 1.5615 | raw | 0.6017 | — | 0.5296 | — | 0.0000 | — | — | — |
| 4 | S2 | N | Y | 1.1094 | ema | 0.6433 | 0.6588 | 0.5315 | 0.5428 | 0.0000 | 0.0500 | 0.9702 | 0.8057 |
| 5 | S2 | N | Y | 0.9523 | raw | 0.6780 | 0.6667 | 0.5608 | 0.5437 | **0.1176** | 0.0784 | 0.9745 | 0.8229 |
| 6 | S2 | N | Y | 0.8752 | raw | 0.7005 | 0.6901 | 0.5882 | 0.5984 | 0.1081 | **0.1667** | 0.9745 | 0.8514 |
| 7 | S2 | N | Y | 0.7876 | ema | 0.6852 | 0.6974 | 0.5940 | **0.6028** | 0.0755 | 0.1224 | 0.9745 | 0.8743 |
| 13 | S2 | N | Y | 0.5960 | raw | 0.7204 | 0.7093 | **0.6033** | 0.5875 | 0.0513 | 0.0426 | 0.9660 | 0.9257 |
| 16 | S2 | N | Y | 0.5562 | ema | 0.6907 | 0.6954 | 0.5531 | 0.5723 | 0.0000 | 0.0000 | 0.9574 | 0.9257 |
| 20 | S2 | N | Y | 0.4994 | raw | 0.7061 | 0.7043 | 0.5848 | 0.5785 | 0.0976 | 0.0000 | 0.9702 | 0.9429 |
| 22 | S2 | N | Y | 0.4821 | raw | 0.7119 | 0.7089 | 0.6023 | 0.5859 | 0.0000 | 0.0000 | 0.9745 | 0.9486 |
| **24** | **S2** | **N** | **Y** | **0.4766** | **raw** | **0.7231** | **0.7197** | 0.5928 | 0.5889 | 0.0000 | 0.0000 | 0.9745 | 0.9543 |
| 25 | S2 | Y | N | 0.2347 | ema | 0.7141 | 0.7154 | 0.5825 | 0.5858 | 0.0000 | 0.0000 | 0.9745 | 0.9600 |
| 26 | S2 | Y | N | 0.2283 | ema | 0.7143 | 0.7158 | 0.5835 | 0.5857 | 0.0000 | 0.0000 | 0.9702 | **0.9657** |
| 29 | S2 | Y | N | 0.2258 | raw | 0.7151 | 0.7135 | 0.5836 | 0.5801 | 0.0000 | 0.0000 | 0.9745 | 0.9600 |
| **30** | **S2** | **Y** | **N** | **0.2206** | **ema** | 0.7145 | **0.7173** | 0.5810 | 0.5839 | 0.0000 | 0.0000 | **0.9787** | **0.9657** |

### 1.3. Tổng hợp đỉnh (peaks) và nhận xét động học huấn luyện

- **Đỉnh `s_select`:** `raw = 0.7231` (ep 24), `EMA = 0.7197` (ep 24). Trong cooldown (ep 25–30), `EMA` ổn định hơn `raw` ở 5/6 epoch và đạt đỉnh cooldown tại **ep 30 (`0.7173`)**.
- **Đỉnh `nonlab_class_macro_f1`:** `raw = 0.6033` (ep 13), `EMA = 0.6028` (ep 7) — giảm nhẹ về `0.5839` ở ep 30 chủ yếu do `f1_nonlab_bs` rơi từ `0.1667` xuống `0.0000` (mất ~`0.024` trên trung bình 7 lớp non-lab).
- **Tác động của cooldown (ep 25–30):** Khi tắt `MixStyle`, `bg_composite` và hạ `label_smoothing` từ `0.04 -> 0.01`, `train_loss` giảm đột ngột từ `0.4766` (ep 24) xuống `0.2347` (ep 25) -> `0.2206` (ep 30), giúp `recall_negative` EMA đạt đỉnh `0.9657` và `recall_nonlab_healthy` EMA đạt đỉnh `0.9787`, nhưng hoàn toàn không cứu được `bacterial_spot` non-lab.

---

## 2. Phép tính định lượng tỷ trọng rút mẫu thực tế mỗi epoch (`_water_fill`)

Chạy trực tiếp logic `cnn_bigru_weights_strict` ([ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py#L303-L710)) trên toàn bộ `14,658` dòng `train` của [train-val-calib-v4.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv) với tham số v4 (`samples=5760`, `base=640.0/class`, `caps={field:1.6, greenhouse:0.45, other:1.5, controlled:1.15, negative:1.05}`, `domain_shares={field:0.60, greenhouse:0.12, controlled:0.18, other:0.10}`, `max_domain_shares={greenhouse:0.35}`, `max_class_ratio=1.05`, `max_source_share=0.45`). Kết quả đối chiếu với `effective_draws_by_source` trong [split-lock-v4-report.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/manifests/split-lock-v4-report.json#L118-L155) khớp tuyệt đối (**`max_abs_diff = 0.000000`**).

### 2.1. Bằng chứng toán học về lỗi thiết kế `source-cap transfer` làm bóp `field` & `scidb`

Tại [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py#L605-L642), trước khi chia trọng số cho từng nguồn trong mỗi bucket `(class, domain)`, code tính `capped_total = sum(min(cnt * dom_cap, max_source_share * budget))` và **chuyển toàn bộ `deficit = budget - capped_total` sang domain khác theo thứ tự ưu tiên `("other", "controlled", "greenhouse", "field")`**. Chính cơ chế này gây ra 2 hệ quả ngược chiều trên `bacterial_spot` và `yellow_leaf_curl`:

1. **`bacterial_spot` bị rút ruột `field` đổ sang `controlled`, còn `scidb` bị trần `greenhouse` bóp nghẹt:**
   - Phân bổ `_water_fill` ban đầu cấp cho `(bacterial_spot, field)` = **`388.67` draws (`60.7%`)**, `(controlled)` = `116.60`, `(greenhouse)` = `77.73`, `(other)` = `57.00` (chạm trần `38 * 1.5`).
   - Nhưng trong `(bacterial_spot, field)` chỉ có 2 nguồn: `plantcity` (`399` ảnh) và `imtiaz` (`5` ảnh, `cap = 8.00`). Với `max_source_share = 0.45`:
     `capped_total = min(638.40, 0.45 * 388.67 = 174.90) + min(8.00, 174.90) = 182.90`.
   - **Hệ quả:** `deficit = 388.67 - 182.90 = 205.77` draws bị **cắt khỏi `field` và đổ toàn bộ sang `controlled`** (`116.60 -> 322.37`). Sau đó `controlled` tự thừa `29.94` draws (do chỉ có 2 nguồn lớn `hossain_v1` & `plantvillage` + 2 ảnh `plantseg_v7`), chuyển `25.77` sang `greenhouse` thì **đụng trần cứng `230 * 0.45 = 103.50`** của `scidb_multimodal_tomato_2026`, và `4.17` bật lại về `field`.
   - **Kết cục thực tế mỗi epoch của `bacterial_spot` (`640.00` draws):**
     - `controlled` phình lên **`292.43` draws (`45.7%` cả lớp — gấp 2.54x mục tiêu `18%`!)**.
     - `field` tụt xuống **`187.07` draws (`29.2%` — chưa bằng nửa mục tiêu `60%`!)**, và bên trong `field`, **`plantcity` vẫn áp đảo `179.07 / 187.07 = 95.7%` phần field** (vì `imtiaz` chỉ có 5 ảnh nên phần `rem` sau `max_source_share` vẫn trả hết về `plantcity`!).
     - `scidb_multimodal_tomato_2026` (`230` ảnh nhà kính sạch duy nhất) bị **khóa chết ở `103.50` draws (`16.2%` cả lớp, `0.450x/ảnh`)** do `caps.greenhouse = 0.45`.
2. **`septoria_leaf_spot` bị `plantcity` + `ghana_ccmt` chiếm `92.1%` phần field (`61.4%` cả lớp):**
   - `(septoria_leaf_spot, field)` có `426.33` draws (`66.6%` cả lớp). Hai nguồn nhỏ (`sls_inat_ccbync` 15 ảnh, `inat_pathogens_open` 6 ảnh) chạm trần `1.6x` chỉ nhận tổng `33.60` draws (`7.9%` field). Toàn bộ `392.72` draws còn lại chia đôi cho **`plantcity` (`196.36 = 46.1%` field) và `ghana_ccmt` (`196.36 = 46.1%` field)**. Do đó mô hình khớp cực cao trên `ghana_ccmt` (`94.1%` trên `val_select`) nhưng yếu hẳn trên ảnh web/thực địa ngoài Tây Phi (`test.rar 46.4%`, `plantdoc 45.5%`).
3. **`yellow_leaf_curl` bị `controlled` áp đảo tới `59.3%`:**
   - Vì `field` chỉ có `147` ảnh (`cap = 235.20`), lại bị `source-cap transfer` đẩy `57.36` sang `controlled` (rồi nhận lại `19.53`), cuối cùng `controlled` chiếm **`379.63` draws (`59.3%`)** (`plantvillage 189.81 + hossain_v1 189.81`), còn `field` chỉ có `197.37` (`30.8%`).

### 2.2. Bảng tỷ trọng rút mẫu thực tế (`effective draws/epoch`) theo `class × domain × source`

#### A. 5 lớp trọng tâm kiểm toán (`640.00` draws/lớp/epoch)

| Lớp | Domain | Raw (`n`) | Domain Cap | Draws/epoch | % Lớp | Chi tiết theo nguồn (`draws` \| `% domain` \| `% lớp` \| `draws/ảnh`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`bacterial_spot`** | `controlled` | 692 | 795.80 | **292.43** | **45.7%** | `hossain_v1`: 145.06 (49.6% \| 22.7% \| 0.386x); `plantvillage`: 145.06 (49.6% \| 22.7% \| 0.462x); `plantseg_v7`: 2.30 (0.8% \| 0.4% \| 1.150x) |
| (`raw=1,364`) | `field` | 404 | 646.40 | **187.07** | **29.2%** | **`plantcity`: 179.07 (95.7% \| 28.0% \| 0.449x)**; `imtiaz`: 8.00 (4.3% \| 1.2% \| 1.600x) |
| | `greenhouse` | 230 | 103.50 | **103.50** | **16.2%** | **`scidb_multimodal_tomato_2026`: 103.50 (100% \| 16.2% \| 0.450x — CHẠM TRẦN)** |
| | `other` | 38 | 57.00 | **57.00** | **8.9%** | `plantdoc`: 57.00 (100% \| 8.9% \| 1.500x — CHẠM TRẦN) |
| **`septoria_leaf_spot`** | `field` | 956 | 1,529.60 | **426.33** | **66.6%** | **`plantcity`: 196.36 (46.1% \| 30.7% \| 0.586x)**; **`ghana_ccmt`: 196.36 (46.1% \| 30.7% \| 0.327x)**; `sls_inat_ccbync`: 24.00 (5.6% \| 3.8% \| 1.600x); `inat_pathogens_open`: 9.60 (2.3% \| 1.5% \| 1.600x) |
| (`raw=1,360`) | `controlled` | 315 | 362.25 | **139.19** | **21.7%** | `plantvillage`: 139.19 (100% \| 21.7% \| 0.442x) |
| | `other` | 89 | 133.50 | **74.49** | **11.6%** | `plantdoc`: 37.24 (50.0% \| 5.8% \| 0.591x); `plantseg_v7`: 37.24 (50.0% \| 5.8% \| 1.432x) |
| **`yellow_leaf_curl`** | `controlled` | 700 | 805.00 | **379.63** | **59.3%** | `plantvillage`: 189.81 (50.0% \| 29.7% \| 0.605x); `hossain_v1`: 189.81 (50.0% \| 29.7% \| 0.492x) |
| (`raw=889`) | `field` | 147 | 235.20 | **197.37** | **30.8%** | `fieldplant_v11`: 125.37 (63.5% \| 19.6% \| 1.229x); `chen_tomato_disease_2025`: 72.00 (36.5% \| 11.2% \| 1.600x) |
| | `other` | 42 | 63.00 | **63.00** | **9.8%** | `plantseg_v7`: 51.00 (81.0% \| 8.0% \| 1.500x); `plantdoc`: 12.00 (19.0% \| 1.9% \| 1.500x) |
| **`early_blight`** | `field` | 647 | 1,035.20 | **436.36** | **68.2%** | `plantcity`: 109.19 (25.0%); `barak_valley`: 109.19 (25.0%); `chen_2025`: 109.19 (25.0%); `imtiaz`: 104.00 (23.8% \| 1.6x); `wikimedia`: 3.20; `inat_pathogens`: 1.60 |
| (`raw=1,540`) | `controlled` | 816 | 938.40 | **128.96** | **20.2%** | `plantvillage`: 62.18 (48.2%); `sheikh_v1`: 62.18 (48.2%); `hossain_v1`: 4.60 (3.6%) |
| | `other` | 77 | 115.50 | **74.67** | **11.7%** | `plantseg_v7`: 37.34 (50.0%); `plantdoc`: 37.34 (50.0%) |
| **`not_tomato_leaf`** | `negative` | 3,346 | 3,513.30 | **640.00** | **100.0%** | 15 nguồn lớn nhận đều **`38.61` draws/nguồn (`6.0%`)** (`fieldplant_v11`, `plantdoc_other_leaves`, `openimages_hands`, `potato_bari_2026`, `wikimedia_hard_oos_*` [3 nguồn], `roboflow_1501_v2`, `leaf_fruit_swtt5wy2pr`, `slif_brinjal_2026`, `yeesi_tanzania_2022`, `soilclass`, `tomato_greenhouse_burusa`, `eggplant_realfield_bd_2026`, `potato_stagewise_lb_2026`); 5 nguồn nhỏ chạm trần `1.05x`: `roboflow_tfdd9` (33.60), `roboflow_ripeness_rotten` (22.05), `inat_pathogens_open` (2.10), `wikimedia_tomato_p3p5` (2.10), `inat_wikimedia_open_p1p2` (1.05) |

#### B. Tóm tắt nhanh 4 lớp còn lại (`640.00` draws/lớp/epoch)

- **`late_blight` (`raw=1,852`):** `field` 425.93 (66.6%: `plantcity`/`barak_valley`/`fieldplant_v11` mỗi nguồn 118.51, `imtiaz` 65.60, `lb_inat_group_a` 3.20, `wikimedia` 1.60); `controlled` 127.78 (20.0%); `other` 78.95 (12.3%: `plantseg`/`plantdoc`/`potatomato_2026` mỗi nguồn 26.32); `greenhouse` 7.34 (1.1%: `scidb` 6.89, `lb_inat` 0.45).
- **`leaf_mold` (`raw=731`):** `field` 442.39 (69.1%: `plantcity` 240.79 [37.6%], `chen_2025` 192.00 [30.0%]); `other` 112.50 (17.6%); `controlled` 62.61 (9.8%); `greenhouse` 22.50 (3.5%: `scidb`).
- **`spider_mites` (`raw=868`):** `controlled` 358.80 (56.1%: `plantvillage`); `greenhouse` 224.00 (35.0% — chạm trần `max_domain_shares.greenhouse = 0.35`: `wur_spidermite_v1`); `field` 57.20 (8.9%: `chen_2025` 49.20, `inat_wikimedia` 8.00).
- **`healthy` (`raw=2,708`):** `field` 420.67 (65.7%: chia đều 5 nguồn mỗi nguồn 84.13 = 13.1% lớp); `controlled` 113.58 (17.7%); `greenhouse` 96.75 (15.1%: `wur_spidermite_v1`); `other` 9.00 (1.4%).

### 2.3. Kiểm tra các cơ chế huấn luyện khác trong `ai/cnn_gru_train.py`

- **`hard_pairs` (`hard_pair_weight = 0.08`, [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py#L744-L767)):** Thêm penalty `-log(1 - p_b)` khi ground truth là `a`. Cấu hình v4 chỉ đặt 3 cặp hai chiều `(LB, EB)`, `(BS, SLS)`, `(EB, BS)` — **thiếu hoàn toàn `(septoria_leaf_spot, early_blight)`** (gây 12/28 ca `SLS -> EB` trên `test.rar` và 13 ca trên `val_select` non-lab) và **thiếu `(bacterial_spot, spider_mites)`** (gây 36/96 ca `BS -> SM` trên `UAE`).
- **`bg_composite_prob = 0.25` ([ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py#L1881-L1889)):** Chỉ áp dụng cho ảnh `controlled` ngoài cooldown (ep 1–24), tắt ở cooldown (ep 25–30). Hợp lý để tránh phá màu lá thật, nhưng khi `BS` có tới `45.7%` là `controlled` và `YLC` có `59.3%` là `controlled`, chỉ ghép nền 25% không đủ bù thiếu hụt ảnh thực địa đa dạng.
- **`MixStyle` (`mixstyle=True, p=0.35, alpha=0.12, cross_domain=True`, [ai/cnn_gru_model.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_model.py#L320-L471), [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py#L2902-L2905)):** Trộn thống kê đặc trưng xuyên domain ở ConvNeXt stages trong ep 1–24, tự tắt ở cooldown ep 25–30. Cơ chế này giúp `late_blight` và `legacy` tăng mạnh (`+28.6 pp` trên `plantdisease LB`), cần giữ nguyên ở v4.1.
- **`calibration` ([eval_v4_diag_ep30.py](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/eval_v4_diag_ep30.py#L260-L369)):** `calibration_status = OK`, `T = 1.4411`, `tau_neg = 0.4316`, `tau_cov = 0.7506`, `chosen_threshold = 0.7506` (`threshold_scope = nonlab_in_domain`). Trên `val_calib`, reject OOS đạt `324/327 = 99.08%` (`F=33/33, S=24/24, M=36/36, X=43/43`, `baseline=188/191`), nhưng sang `test.rar OOS` tụt còn `44/56 = 78.57%` (`raw_neg = 26/56 = 46.43%`) -> chênh lệch độ khó `val_calib` vs `test.rar` OOS lên tới `20.5 pp`.

---

## 3. Kiểm định thực nghiệm giả thuyết nhãn nhiễu `bapari_2025_v1` & rà soát nguồn trên đĩa

### 3.1. Tình trạng ảnh gốc trên đĩa & bằng chứng contact sheet

- **Xác nhận trên đĩa:** Toàn bộ **`451 / 451` ảnh gốc `bapari_2025_v1`** trong `train-val-calib-v4.csv` vẫn còn đầy đủ (`val_select`: `21` BS, `114` YLC, `12` SLS, `87` healthy; `val_calib`: `5` BS, `113` YLC, `13` SLS, `86` healthy).
- **Contact sheet kiểm tra trực quan (`KEEP_EVIDENCE`):**
  - Đường dẫn: [bapari_audit_sheet.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/bapari_audit_sheet.png)
  - Metadata (inventory ngoài `.scratch/`): nhãn `KEEP_EVIDENCE`, kích thước `3,748,014 bytes`, mtime `1796125003`, SHA-256 `5c2f1f9bea62e562d05a570a0e069d6f058a1740faac4c0b7133f625d4e3aa81`.
  - Nội dung: 3 hàng trên gồm **toàn bộ `21/21` ảnh `bapari_2025_v1` `bacterial_spot` trong `val_select`** (`B001.jpg`–`B161.jpg`); 3 hàng dưới gồm **`21/114` ảnh mẫu trải đều `bapari_2025_v1` `yellow_leaf_curl` trong `val_select`** (`3.jpg`–`710.jpg`).

### 3.2. Kết luận trực quan từ `bapari_audit_sheet.png`

1. **`bapari_2025_v1` `bacterial_spot` (`21` ảnh = `84%` của `val_select` non-lab BS): XÁC NHẬN NHÃN NHIỄU NẶNG / KHÔNG ĐẶC HIỆU.**
   - **~7–8/21 ảnh là lá gần như khỏe mạnh hoặc chỉ có bụi/vết xước siêu nhỏ**, hoàn toàn không thấy đốm vi khuẩn ướt viền vàng đặc trưng: `B011.jpg`, `B029.jpg`, `B055.jpg`, `B059.jpg`, `B089.jpg`, `B100.jpg`, `B131.jpg`. Điều này giải thích trực tiếp tại sao mô hình đoán **`7/21` ảnh là `healthy`**.
   - **`2/21` ảnh là lỗ côn trùng cắn (shot-hole/chewing):** `B061.jpg`, `B096.jpg`.
   - **~8–10/21 ảnh là cháy mép lá, đốm nâu lớn hoặc vàng loang giống EB/LB/dinh dưỡng:** `B003.jpg`, `B034.jpg`, `B091.jpg`, `B148.jpg`, `B150.jpg`, `B161.jpg` — giải thích trực tiếp **`8/21` đoán `early_blight` + `5/21` đoán `late_blight`**.
   - **Bản chất của `G2_LEAF_V4_HOLD` là LỖI KÉP:** (a) `bapari_2025_v1` BS (kế thừa từ v3, chưa từng được QA lọc lại như YLCV) làm hỏng thước đo `val_select` BS (`21/25 = 84%`), khiến ngưỡng `f1_nonlab_bs >= 0.55` bất khả thi; **đồng thời** (b) mô hình thật sự sụp đổ BS trên các holdout sạch (`SLIF 0/21`, `test.rar 4/19`, `Taiwan 27/110`, `UAE 26/96`, `plantdoc val_select 0/4`), nên **không thể chỉ xóa `bapari` BS rồi bỏ qua lỗi mô hình**.
2. **`bapari_2025_v1` `yellow_leaf_curl` (`114` ảnh `val_select`, `tp = 7/114 = 6.14%`): XÁC NHẬN LÀ LỆCH KIỂU HÌNH TRIỆU CHỨNG (PHENOTYPE MISMATCH), KHÔNG PHẢI RÁC NHÃN.**
   - `21/21` ảnh mẫu kiểm tra (`3.jpg`, `71.jpg`, `122.jpg`, `175.jpg`, `238.jpg`, `308.jpg`, `313.jpg`, `531.jpg`, `560.jpg`, `626.jpg`, `641.jpg`, `677.jpg`...) đều đúng là lá đơn cà chua cuộn mép lên trên (khớp báo cáo QA [qa-mendeley-report.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/qa-mendeley-report.md#L54-L64)).
   - Tuy nhiên, phần lớn ảnh `bapari` YLC có **phiến lá xanh đều (thiếu vàng gân/vàng rìa nặng kiểu TYLCV kinh điển), lộ mặt dưới xám bụi khi cuộn mép** (rất gần biểu hiện cuốn lá sinh lý do nắng/nhiệt), khác xa tập train YLC vốn có `59.3%` là lab lá vàng rực (`plantvillage` + `hossain_v1`). Vì vậy trên `val_select` non-lab, YLC bị đoán thành **`healthy` (`56/123`)**, **`early_blight` (`38/123`)** và **`late_blight` (`13/123`)**, trong khi trên `ylcv_clean_holdout` (EPPO) mô hình vẫn đạt **`8/9 = 88.9%`**.

### 3.3. Rà soát nhanh `.scratch/g2-leaf-v4-research/` và `.scratch/g2-leaf-v3-research/`

- **`.scratch/g2-leaf-v4-research/samples/` (6 thư mục):** Tất cả đều đã được QA và phân loại xong trong v4 (`lb_inat_group_a`: 24 ảnh -> lấy 8; `lb_wikimedia_expanded`: 20 -> lấy 4; `sls_inat_ccbync`: 25 -> lấy 21; `ylcv_digigreen_2026`: 17 -> 2 holdout; `ylcv_eppo_tylcv0`: 21 -> 9 holdout; `ylcv_inat_begomovirus`: 6 -> 4 holdout). Các sheet khác trong `sheets/` (`bs_baspac_field`, `bs_inria_crop_disease`, `bs_rajesh_tomato`, `lb_sfld_2026`) là nguồn đã bị đưa vào `BANNED_SOURCES` tại [build_v4_manifests.py](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/build_v4_manifests.py#L48-L57) do trùng/bẩn. **Không còn kho ảnh BS/SLS/YLC sạch nào chưa khai thác trong thư mục này.**
- **`.scratch/g2-leaf-v3-research/samples/` (12 thư mục, tổng 179 ảnh mẫu khảo sát):**
  - Đã bị cấm trong `BANNED_SOURCES`: `bugwood_p1_bs` (trùng `plantdoc` & `test.rar` với `dHash=0..1` theo `dedup-metadata-summary.json`), `plantwild_v2_bs`.
  - Đã khai thác vào train v3/v4: `inat_pathogens_open` (11), `inat_wikimedia_open_p1p2` (6), `wikimedia_tomato_p3p5` (7), `tomato_greenhouse_burusa` (200 neg).
  - Chưa dùng nhưng chỉ là sample nhỏ khảo sát (12–20 ảnh): `dadlptl_2025` (16), `inat_solanaceae_neg` (18 — tiềm năng tham khảo cho Hard OOS nhóm `M` nhưng cần mở rộng crawl mới), `olid_i_tomato_mite` (12, lớp khóa), `inat_ccbync_tomato_mites` (7, lớp khóa), `bugwood_p2_mites` (16, lớp khóa).
- **Kết luận về nguồn trên đĩa:** **Không có nguồn ảnh sạch quy mô lớn nào bị bỏ sót trên đĩa cho `bacterial_spot`, `septoria_leaf_spot` hay `yellow_leaf_curl`.** Đợt 2 bắt buộc phải săn nguồn mới bên ngoài.

---

## 4. Ma trận nhầm lẫn chi tiết trên 7 holdout cho 3 điểm nghẽn và mọi lát cắt <= 50%

### 4.1. Điểm nghẽn 1 — Sụp đổ `bacterial_spot` ngoài vườn

| Lát cắt holdout / val | Support | TP (Recall) | Precision / F1 | Phân bố dự đoán sai (`raw_top1`) |
| --- | ---: | ---: | ---: | --- |
| `val_select` non-lab (`bapari` 21 + `plantdoc` 4) | 25 | **0 (0.00%)** | 0.0% / 0.0% | `bapari`: EB 8, HLT 7, LB 5, SM 1 \| `plantdoc`: SLS 3, HLT 1 |
| **`SLIF`** (field BS) | 21 | **0 (0.00%)** | 0.0% / 0.0% | **EB 13 (61.9%)**, **LB 7 (33.3%)**, OOS 1 (4.8%) |
| **`test.rar tag_L`** | 19 | **4 (21.05%)** | 44.4% / 28.6% | **EB 9 (47.4%)**, **SLS 5 (26.3%)**, OOS 1 (5.3%) |
| **`external` (`taiwan_tomato`)** | 110 | **27 (24.55%)** | 77.1% / 37.2% | **EB 27 (24.5%)**, **SLS 26 (23.6%)**, HLT 11, LB 6, LM 5, OOS 4, YLC 3, SM 1 |
| **`new_unseen` (`UAE`)** | 96 | **26 (27.08%)** | 76.5% / 40.0% | **SM 36 (37.5%)**, **HLT 22 (22.9%)**, LB 4, EB 2, LM 2, SLS 2, OOS 1, YLC 1 |
| `legacy` (`rachin` 117 + `PV` 75 + `plantdoc` 2) | 194 | 132 (68.04%) | **27.4%** / **39.1%** | `PV`: 75/75 (100%); `rachin`: **55/117 (47.0%, `fp = 331`, F1 = 21.9%)** |

**Mẫu lỗi xuyên suốt:** Trên lá thật có đốm (`SLIF`, `test.rar`, `Taiwan`), `bacterial_spot` bị hút chủ yếu vào **`early_blight`** (`49` ca tổng cộng) và **`septoria_leaf_spot`** (`31` ca). Riêng `UAE` (lá nhà kính đốm mịn màu nhạt) bị hút mạnh sang **`spider_mites` (`36/96`)** và **`healthy` (`22/96`)**. Ngược lại trên `rachin`, BS lại tạo tới `331` dương tính giả (precision tụt xuống `27.4%`).

### 4.2. Điểm nghẽn 2 — Hút nhầm mạnh về `early_blight` (`EB fp = 27` trên `test.rar tag_L`)

- **`test.rar tag_L` (`early_blight` support = 22):** `TP = 17` (`77.27%`), **`FP = 27`** (Precision `38.64%`, F1 `51.52%`, vượt trần `<= 18` tới `9` ảnh):
  - Nguồn gốc 27 ca `EB fp`: **`septoria_leaf_spot -> EB`: 12**, **`bacterial_spot -> EB`: 9**, **`leaf_mold -> EB`: 4**, **`late_blight -> EB`: 2**.
- **`val_select` non-lab:** `SLS -> EB = 13` (chiều ngược `EB -> SLS` chỉ `1` ca — bất đối xứng 13:1); `YLC -> EB = 38` (từ `bapari`); `BS -> EB = 8`; `LB -> EB = 3`; `HLT -> EB = 1`; `OOS -> EB = 1`. Tổng `EB fp` non-lab trên `val_select` = `64` (riêng `bapari` chiếm `54`).

### 4.3. Điểm nghẽn 3 — Hai ngưỡng hồi quy (`plantdisease HLT` và `test.rar OOS`)

- **`plantdisease` (210 ảnh — `healthy` 119, `late_blight` 91):**
  - `healthy`: `90/119 = 75.63%` (`fn = 29`, `fp = 0`, F1 `86.12%`). Tăng `+9.24 pp` so với v3 (`66.39%`), nhưng vẫn thấp hơn v2 (`107/119 = 89.92%`) tới **`-14.29 pp`** và thiếu `15` ảnh so với mốc đích `>= 105/119` (`88.24%`).
  - `late_blight`: `52/91 = 57.14%` (`fn = 39`, `fp = 0`, F1 `72.73%`), tăng gấp đôi v3 (`28.57%`), còn thiếu `7.86–12.86 pp` để chạm `65–70%`.
  - Độ phủ chấp nhận (`coverage`) trên `plantdisease` chỉ đạt `47.62%` (`100/210`, `accepted_acc = 87.0%`).
- **`test.rar OOS` (`56` ảnh: `F=24`, `X=19`, `M=12`, `S=1`):**
  - Reject tại ngưỡng `0.7506`: **`44/56 = 78.57%`** (v3: `41/56 = 73.21%`, v2: `48/56 = 85.71%`). Thiếu **`4` ảnh (`-7.14 pp`)** so với mốc v2 (`>= 48/56`).
  - Nhận diện lớp âm thô `raw_not_tomato_leaf`: **`26/56 = 46.43%`** (v3: `14/56 = 25.00%`, v2: `27/56 = 48.21%`). Thiếu `2` ảnh so với đích `>= 28/56` (`50.0%`).
  - Đối chiếu `val_calib` Hard OOS ([val_calib_hard_oos_by_bucket.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/diag_ep30_ema/val_calib_hard_oos_by_bucket.json)): hai bucket có `raw_negative_recall` thấp nhất là **`M` (`32/36 = 88.89%`)** và **`X` (`40/43 = 93.02%`)**, trong khi `F` (`33/33`) và `S` (`24/24`) đều `100%`.

### 4.4. Tổng hợp toàn bộ các lát cắt `<= 50%` trên 7 holdout

| Lớp | Lát cắt holdout | Support | TP | Recall v4 | F1 v4 | Recall v3 | Lỗi chính |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bacterial_spot` | `SLIF` | 21 | 0 | **0.00%** | 0.00% | 0.00% | EB (13), LB (7) |
| `bacterial_spot` | `test.rar tag_L` | 19 | 4 | **21.05%** | 28.57% | 26.32% | EB (9), SLS (5) |
| `bacterial_spot` | `external` (`Taiwan`) | 110 | 27 | **24.55%** | 37.24% | 31.82% | EB (27), SLS (26), HLT (11) |
| `bacterial_spot` | `new_unseen` (`UAE`) | 96 | 26 | **27.08%** | 40.00% | 37.50% | SM (36), HLT (22) |
| `yellow_leaf_curl` | `legacy` (`rachin` 234 + `PV` 75) | 309 | 135 | **43.69%** | 58.19% | 24.27% | `PV`: 74/75 (98.7%); `rachin`: **61/234 (26.1%, F1 38.9%)** |
| `early_blight` | `new_unseen` (`UAE`) | 11 | 5 | **45.45%** | 55.56% | 45.45% | Mẫu nhỏ (`n=11`), thiếu ảnh nhà kính nắng gắt |
| `septoria_leaf_spot` | `test.rar tag_L` | 28 | 13 | **46.43%** | 54.17% | 25.00% | **EB (12/28 = 42.9%)**, BS (2), LM (1) |
| `bacterial_spot` | `legacy` (`rachin` riêng) | 117 | 55 | **47.01%** | **21.87%** | — | `fp = 331` (over-predict BS trên ảnh `rachin`) |
| `yellow_leaf_curl` | `ylcv_clean` (`iNat` / `DigiGreen`) | 4 / 2 | 2 / 1 | **50.00%** | 66.67% | — | `iNat`: 2 -> OOS; `DigiGreen`: 1 -> LM |

---

## 5. Bảng sàn hồi quy cứng (`regression floors`) và khoảng trống (`gap`) tới 65–70%

### 5.1. Sàn hồi quy cứng cho 4 lớp khóa (không được phá vỡ ở v4.1)

| Lớp khóa | Lát cắt giám sát | `G2_v4_B` (ep30 EMA) | `G2_v3_B_recipe` | `G2_v2_full` | **Sàn hồi quy cứng v4.1** | Lý do chốt sàn |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`spider_mites`** | `test.rar tag_L` (34) | 85.29% (29/34, F1 92.1%) | 91.18% (31/34) | 44.12% (15/34) | **`>= 85.0%` (`>= 29/34`)** | Ngăn tái diễn sụp đổ v2 (`44.1%`) khi thêm `hard_pairs` `(BS, SM)` |
| **`spider_mites`** | `test.rar clean` (19) | 73.68% (14/19, F1 84.8%) | — | — | **`>= 73.7%` (`>= 14/19`)** | Bảo vệ độ nhạy nhện đỏ ảnh thực địa sạch không lộ |
| **`spider_mites`** | `legacy PV` (75) | 98.67% (74/75, F1 97.4%) | 100.00% (75/75) | 100.00% (75/75) | **`>= 97.3%` (`>= 73/75`)** | Giữ ổn định nền lab |
| **`leaf_mold`** | `test.rar tag_L` (33) | 72.73% (24/33, F1 78.7%) | 75.76% (25/33) | 72.73% (24/33) | **`>= 72.7%` (`>= 24/33`)** | Giữ sàn đã khóa từ v2/v3/v4 |
| **`leaf_mold`** | `legacy` (77) | 97.40% (75/77, F1 85.2%) | 97.40% (75/77) | 100.00% (77/77) | **`>= 96.1%` (`>= 74/77`)** | Giữ ổn định nền |
| **`healthy`** | `test.rar tag_L` (20) | 100.00% (20/20, F1 95.2%) | 100.00% (20/20) | 100.00% (20/20) | **`>= 95.0%` (`>= 19/20`)** | Không đẩy lá khỏe sang bệnh |
| **`healthy`** | `external` (`tom2024` 77) | 83.12% (64/77, `->YLC=5`) | 74.03% (57/77) | — | **`>= 83.1%` (`>= 64/77`, `->YLC <= 5`)** | Ngăn bệnh `HLT -> YLC` tái phát khi bơm dữ liệu YLC |
| **`healthy`** | `plantdisease` (119) | 75.63% (90/119) | 66.39% (79/119) | 89.92% (107/119) | **`>= 85.0%` (mục tiêu `>= 105/119 = 88.2%`)** | Phải phục hồi về tiệm cận v2 |
| **`healthy`** | `new_unseen UAE` (104) | 89.42% (93/104) | 72.12% (75/104) | 96.15% (100/104) | **`>= 88.5%` (`>= 92/104`)** | Giữ thành quả `+17.3 pp` của v4 |
| **`late_blight`** | `test.rar tag_L` (13) | 84.62% (11/13, F1 78.6%) | 61.54% (8/13) | 76.92% (10/13) | **`>= 76.9%` (`>= 10/13`)** | Giữ đà tăng mạnh của v4 |
| **`late_blight`** | `legacy` (196) | 81.12% (159/196, F1 71.8%) | 56.63% (111/196) | 59.69% (117/196) | **`>= 78.0%` (`>= 153/196`)** | Giữ thành quả `+24.5 pp` của v4 |
| **`late_blight`** | `external` (97) | 76.29% (74/97, F1 82.7%) | 79.38% (77/97) | 63.92% (62/97) | **`>= 76.0%` (`>= 74/97`)** | Giữ ổn định Taiwan LB |
| **`late_blight`** | `plantdisease` (91) | 57.14% (52/91, F1 72.7%) | 28.57% (26/91) | 30.77% (28/91) | **`>= 65.0%` (`>= 60/91`)** | Vượt ngưỡng mục tiêu 65% |

*Sàn phụ trợ đi kèm:* `test.rar tag_L` `EB fp <= 18` (hiện `27`, cần giảm `>= 9` ca) đồng thời giữ `EB recall >= 72.7%` (`>= 16/22`); `test.rar OOS` reject `>= 85.7%` (`>= 48/56`, hiện `44/56`) và `raw_neg >= 50.0%` (`>= 28/56`, hiện `26/56`).

### 5.2. Khoảng trống (`gap`) cần bù để nhóm mục tiêu đạt `>= 65–70%`

| Ưu tiên | Lớp mục tiêu | Lát cắt holdout | Recall v4 | Gap tới 65% | Gap tới 70% | Nút thắt gốc cần giải ở v4.1 |
| :---: | --- | --- | ---: | ---: | ---: | --- |
| **P0** | `bacterial_spot` | `SLIF` (21) | 0.00% (0/21) | **+65.00 pp** (+14 ảnh) | **+70.00 pp** (+15 ảnh) | Bổ sung >= 350–500 ảnh BS field đa nguồn (`>= 4` nguồn độc lập), gỡ trần `greenhouse=0.45` cho `scidb` & sửa `source-cap transfer` |
| **P0** | `bacterial_spot` | `test.rar tag_L` (19) | 21.05% (4/19) | **+43.95 pp** (+9 ảnh) | **+48.95 pp** (+10 ảnh) | Cắt `BS -> EB` (9) và `BS -> SLS` (5); loại `bapari` BS nhiễu khỏi `val_select` và thay bằng `>= 3` nguồn BS sạch |
| **P0** | `bacterial_spot` | `external` (`Taiwan` 110) | 24.55% (27/110) | **+40.45 pp** (+45 ảnh) | **+45.45 pp** (+50 ảnh) | Cắt `BS -> EB` (27) & `BS -> SLS` (26) bằng dữ liệu BS ngoài vườn đa giống/ánh sáng |
| **P0** | `bacterial_spot` | `UAE new_unseen` (96) | 27.08% (26/96) | **+37.92 pp** (+37 ảnh) | **+42.92 pp** (+42 ảnh) | Thêm `("bacterial_spot", "spider_mites")` vào `hard_pairs` cắt `36/96` ca `BS -> SM` |
| **P1** | `yellow_leaf_curl` | `legacy` (309) | 43.69% (135/309) | **+21.31 pp** (+66 ảnh) | **+26.31 pp** (+82 ảnh) | Bơm 200–300 ảnh YLC ngoài vườn (kể cả giai đoạn cuốn lá sớm ít vàng) để giảm tỷ trọng `controlled` từ `59.3%` xuống `<= 30%` |
| **P2** | `septoria_leaf_spot` | `test.rar tag_L` (28) | 46.43% (13/28) | **+18.57 pp** (+6 ảnh) | **+23.57 pp** (+7 ảnh) | Thêm `("septoria_leaf_spot", "early_blight")` hai chiều vào `hard_pairs` (cắt `12/28` `SLS -> EB`); bơm 200–300 ảnh SLS ngoài `plantcity`/`ghana_ccmt` |
| **P3** | `early_blight` | `UAE` (11) / `legacy` (612) | 45.45% / 62.09% | **+19.55 / +2.91 pp** | **+24.55 / +7.91 pp** | Tinh lọc ảnh EB rõ vòng đồng tâm; hạ `EB fp` trên `test.rar` từ `27` về `<= 18` |
| **P4** | `late_blight` *(data-locked v4.1)* | `plantdisease` (91) | 57.14% (52/91) | **+7.86 pp** (+8 ảnh) | **+12.86 pp** (+12 ảnh) | Lớp khóa dữ liệu (không thêm ảnh train LB ở v4.1); tối ưu qua recipe/loss (`384 px` + `MixStyle` + `EMA` + giữ `("late_blight", "early_blight")` trong `hard_pairs` và giảm hút nhầm `EB`) |
