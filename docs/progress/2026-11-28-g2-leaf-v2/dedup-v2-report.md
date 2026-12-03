# Báo cáo Dedup toàn cục & Khóa Split G2-Leaf v2 (`g2-leaf-v2-20261128`)

Ngày khóa: `2026-11-28T14:22:54Z`  
Seed / Tỷ lệ chia nhóm: `g2-leaf-v2-20261128` / `(0.74, 0.13, 0.13)` qua `ai.cnn_gru_train.build_three_way_split`  
Công cụ sàng lọc: `ai/g2_leaf_screen.py` (`byte_sha256`, EXIF-RGB `pixel_sha256`, 8-hướng $D_4$ `dhash <= 4`)  
Script tái lập: [.scratch/g2-leaf-v2-20261128/manifests/build_v2_manifests.py](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/manifests/build_v2_manifests.py)  
JSON chuẩn: [dedup-v2-report.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-28-g2-leaf-v2/dedup-v2-report.json)

---

## 1. Nhánh A sạch (`train-val-calib-baseline.csv` / `train-val-calib-base.csv`)

Từ `9.711` dòng lịch sử trong `.scratch/cnn-bigru-20261118/manifests/train-val-calib.csv`:

- **Loại bỏ `501` dòng**:
  - `436` dòng `bapari_2025_v1` (cách ly toàn bộ theo cổng kiểm tra).
  - `51` dòng xung đột nhãn (`label_conflict=true` trong thành phần liên thông lịch sử: `plantdoc_other_leaves` 35, `plantdoc` 11, `imtiaz` 3, `chen_tomato_disease_2025` 1, `plantseg_v7` 1).
  - `14` dòng khớp `legacy` trong `hash_screen_v3`/`geometry-screen-v2` (`imtiaz` 13, `plantdoc_other_leaves` 1); `0` dòng khớp `external` (`taiwan_tomato`, `tom2024`).
- **Hợp nhất thành phần liên thông & khóa split**:
  - Hợp nhất toàn bộ `5.498` cạnh hash + geometry còn lại cùng `group` / `split_block` / `sha256` / `original_sha256` / `normalized_sha256` / `path` thành **`3.638` thành phần nguyên tử (`g2v2_comp:*`)**, xác minh `0` xung đột nhãn trên đường khớp trùng lặp.
  - Chia lại `9.210` dòng qua `build_three_way_split(..., seed="g2-leaf-v2-20261128", ratios=(0.74, 0.13, 0.13))`:
    - `train`: **6.929** (`hossain_v1` 381/381 giữ nguyên trong `train`)
    - `val_select`: **1.201**
    - `val_calib`: **1.080**
  - Xác minh `0` cặp hash/geometry/`group`/`split_block` cắt ngang ranh giới split, và đủ **9/9 lớp** có số mẫu dương ở cả 3 split.
  - Đã trích xuất và kiểm chứng SHA-256 cho toàn bộ **9.210** ảnh vào `.scratch/g2-leaf-v2-20261128/manifests/images/`.

| Lớp (`class_id`) | Branch A `train` | Branch A `val_select` | Branch A `val_calib` | Tổng Branch A |
| --- | ---: | ---: | ---: | ---: |
| `bacterial_spot` | 1.135 | 62 | 63 | 1.260 |
| `early_blight` | 681 | 215 | 146 | 1.042 |
| `healthy` | 1.024 | 174 | 167 | 1.365 |
| `late_blight` | 713 | 80 | 78 | 871 |
| `leaf_mold` | 562 | 220 | 150 | 932 |
| `not_tomato_leaf` | 785 | 136 | 152 | 1.073 |
| `septoria_leaf_spot` | 1.355 | 193 | 204 | 1.752 |
| `spider_mites` | 314 | 55 | 56 | 425 |
| `yellow_leaf_curl` | 360 | 66 | 64 | 490 |
| **Tổng** | **6.929** | **1.201** | **1.080** | **9.210** |

---

## 2. Dedup toàn cục `8.430` ảnh mới (`fieldplant`, `wur`, `sheikh`, `tlid`, `plantdisease_holdout`)

Sàng lọc toàn bộ `8.430` ảnh (chi tiết từng cặp tại [v2-dedup-pairs.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/manifests/v2-dedup-pairs.csv), danh sách loại tại [v2-dropped-rows.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/manifests/v2-dropped-rows.csv)):

- **So với `12.839` dòng G2 lịch sử (`g2_dev`, `legacy`, `external`, `slif`)**: **0** ảnh trùng (`0` byte SHA-256, `0` pixel SHA-256, `0` 8-hướng `dHash <= 4`).
- **Trùng lặp nội bộ & xung đột nhãn trong `8.430` ảnh mới (`28` ảnh bị loại)**:
  - `sheikh` (`1.500 -> 1.491`): loại `9` bản trùng exact byte+pixel (`image_0040/41`, `0187/88`, `0189/90`, `0191/92`, `0285/86`, `0287/88`, `0289/90`, `0291/92`, `0293/94`); giữ `2` cặp `dHash <= 4` (`0325/26`, `0346/47`) trong cùng cụm.
  - `tlid` (`5.083 -> 5.069`): loại `12` bản trùng exact byte+pixel và **`2` ảnh xung đột nhãn ở `dHash = 0`** (`IMG_851_0.jpg` `healthy` vs `IMG_777_2_1.jpg` `bacterial_spot`). Ngoài ra hợp nhất `9` cặp `dHash <= 4` khác `blk_*` vào chung `split_block` (`g2v2_new_comp:*`) để không cắt ngang ranh giới split.
  - `wur` (`1.114 -> 1.109`): loại **`2` bản trùng exact byte+pixel trái nhãn** (`wur_row0072` `healthy` vs `wur_row0653` `spider_mites` trên cùng ảnh `23-row4-103444559-0009.jpg`) và `3` bản trùng exact byte+pixel cùng nhãn `spider_mites`.
  - `fieldplant` (`523 -> 523`): `0` trùng lịch sử, `0` trùng nội bộ/chéo.
  - `plantdisease_holdout` (`210 -> 210`): `0` trùng với Branch A, Branch B, `legacy`, `external`, `slif`; `3` cặp `dHash <= 4` nội bộ cùng lớp đều nằm trọn trong `split=test`.
- **Cặp chéo giữa các nguồn mới (`fieldplant`, `wur`, `sheikh`, `tlid`, `plantdisease_holdout`)**: **0**.

---

## 3. Nhánh B (`train-val-calib-v2.csv` / `train-val-calib-full.csv`) & Holdout (`plantdisease-holdout.csv`)

- **Tổng Nhánh B**: **17.402 dòng** = `9.210` (Nhánh A sạch) + `8.192` (bổ sung đã dedup: `fieldplant_v11` 523, `wur_spidermite_v1` 1.109, `sheikh_v1` 1.491, `tlid_v2` 5.069).
- **Tổng Holdout chưa từng lộ (`plantdisease_holdout`)**: **210 dòng** (`healthy` 119, `late_blight` 91, `domain=controlled`, `split=test`).

### 3.1. Phân bố `class_id x split` của Nhánh B (`17.402`)

| Lớp (`class_id`) | `train` | `val_select` | `val_calib` | Tổng Branch B |
| --- | ---: | ---: | ---: | ---: |
| `bacterial_spot` | 2.877 | 362 | 405 | 3.644 |
| `early_blight` | 1.180 | 215 | 146 | 1.541 |
| `healthy` | 3.975 | 662 | 675 | 5.312 |
| `late_blight` | 1.244 | 87 | 85 | 1.416 |
| `leaf_mold` | 562 | 220 | 150 | 932 |
| `not_tomato_leaf` | 1.007 | 175 | 191 | 1.373 |
| `septoria_leaf_spot` | 1.355 | 193 | 204 | 1.752 |
| `spider_mites` | 646 | 212 | 84 | 942 |
| `yellow_leaf_curl` | 360 | 66 | 64 | 490 |
| **Tổng** | **13.206** | **2.192** | **2.004** | **17.402** |

### 3.2. Phân bố `domain x split` của Nhánh B (`17.402`)

| Miền (`domain`) | `train` | `val_select` | `val_calib` | Tổng |
| --- | ---: | ---: | ---: | ---: |
| `controlled` | 8.072 | 1.134 | 1.138 | 10.344 |
| `field` | 3.906 | 839 | 633 | 5.378 |
| `mixed` | 203 | 38 | 37 | 278 |
| `soil_capture` | 335 | 56 | 72 | 463 |
| `web` | 690 | 125 | 124 | 939 |

### 3.3. Phân bố `source x split` của Nhánh B (`17.402`)

| Nguồn (`source`) | `train` | `val_select` | `val_calib` | Tổng | Ghi chú |
| --- | ---: | ---: | ---: | ---: | --- |
| `fieldplant_v11` | 371 | 76 | 76 | 523 | Mới (Tier 1 field) |
| `wur_spidermite_v1` | 727 | 226 | 156 | 1.109 | Mới (Tier 2 greenhouse `field`) |
| `sheikh_v1` | 1.491 | 0 | 0 | 1.491 | Mới (Tier 3; chỉ 2 nhóm `date:device`/lớp `< 6` nên khóa vào `train`) |
| `tlid_v2` | 3.688 | 689 | 692 | 5.069 | Mới (Tier 3 cutout `controlled`) |
| `plantvillage` | 2.509 | 445 | 446 | 3.400 | Nhánh A sạch |
| `plantcity` | 1.777 | 280 | 140 | 2.197 | Nhánh A sạch |
| `ghana_ccmt` | 822 | 217 | 223 | 1.262 | Nhánh A sạch |
| `soilclass` | 335 | 56 | 72 | 463 | Nhánh A sạch |
| `plantdoc_other_leaves` | 320 | 57 | 57 | 434 | Nhánh A sạch |
| `hossain_v1` | 381 | 0 | 0 | 381 | Nhánh A sạch (chỉ `train`) |
| `plantdoc` | 240 | 45 | 44 | 329 | Nhánh A sạch |
| `imtiaz` | 209 | 40 | 38 | 287 | Nhánh A sạch |
| `plantseg_v7` | 176 | 32 | 32 | 240 | Nhánh A sạch |
| `openimages_hands` | 130 | 23 | 23 | 176 | Nhánh A sạch |
| `chen_tomato_disease_2025` | 30 | 6 | 5 | 41 | Nhánh A sạch |

---

## 4. Tệp đầu ra đã khóa & kiểm kê

- Manifests trong `.scratch/g2-leaf-v2-20261128/manifests/`:
  - [train-val-calib-baseline.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/manifests/train-val-calib-baseline.csv) & [train-val-calib-base.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/manifests/train-val-calib-base.csv) (`9.210` dòng; bản sao baseline tại [docs/progress/2026-11-28-g2-leaf-v2/train-val-calib-baseline.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-28-g2-leaf-v2/train-val-calib-baseline.csv))
  - [train-val-calib-v2.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/manifests/train-val-calib-v2.csv) & [train-val-calib-full.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/manifests/train-val-calib-full.csv) (`17.402` dòng)
  - [plantdisease-holdout.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/manifests/plantdisease-holdout.csv) & [holdouts/plantdisease/test.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/manifests/holdouts/plantdisease/test.csv) (`210` dòng)
  - [new-images-index.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/manifests/new-images-index.csv) (`8.402` ánh xạ `path,sha256,local_path` cho toàn bộ ảnh mới giữ lại)
- Kiểm kê đầy đủ `bytes`, `mtime_utc`, `sha256`: [manifests-inventory.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-28-g2-leaf-v2/manifests-inventory.json)
