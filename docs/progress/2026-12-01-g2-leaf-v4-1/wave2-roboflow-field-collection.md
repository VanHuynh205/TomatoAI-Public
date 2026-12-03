# Báo Cáo Thu Thập Ảnh Vườn Bổ Sung Trên Roboflow Universe (`G2-Leaf v4.1`)

- **Ngày thực hiện:** `2026-12-01`
- **Phương thức:** Kết nối trực tiếp phiên Chrome đã đăng nhập `universe.roboflow.com` qua `browser-harness` (sàng lọc trực quan trên web trước khi tải, tải trọn bộ ZIP gốc, lọc đơn nhãn mục tiêu, khử `.rf.` / grayscale / góc đen xoay, kiểm định trực quan từng contact sheet bằng `read_file`, xóa sạch toàn bộ ZIP tạm).
- **Quy tắc khóa lớp mạnh (`PASS`):** **`0` ảnh** lưu lại cho 4 lớp khóa (`spider_mites`, `leaf_mold`, `healthy`, `late_blight`).
- **Quy tắc nạp huấn luyện (xác nhận trực tiếp bởi người dùng):** Toàn bộ **`488` ảnh sạch** giữ lại trong `.scratch/g2-leaf-v4-1-research/roboflow_accepted/` (cùng toàn bộ ảnh sạch của 13 nguồn Đợt 2) sẽ được nạp **đầy đủ** ở Phase 1 khi huấn luyện, không chỉ dùng 20–36 ảnh mẫu xem trước.

---

## 1. Kết Quả Thu Thập ĐẠT (`2` Dự Án Độc Lập — `488` Ảnh Sạch Đầy Đủ)

| Nhóm mục tiêu | Slug nguồn | Dự án Roboflow Universe (URL & Version) | Giấy phép | Miền | Số ảnh thô -> Sạch giữ lại (`KEEP_REUSE`) | Thư mục lưu cục bộ | Contact Sheet (`KEEP_EVIDENCE`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`BS` (P0)** | `tomatoyolo12_crops` | `https://universe.roboflow.com/tomatoyolo12/tomato-leaf-disease-detection-mvxng/dataset/2` (`631` ảnh gốc 4K, `No augmentations`) | **`MIT`** (Group A) | `field` (cây trồng chậu/luống ngoài trời, chụp ĐT tháng 7/2025) | `631` ảnh gốc -> **`359` ảnh cận lá BS sạch** (`>= 224 px`, padding `+12%`, `IoU <= 0.10` với lớp bệnh khác, khử `dHash128 <= 10`) | `.scratch/g2-leaf-v4-1-research/roboflow_accepted/bacterial_spot/tomatoyolo12_crops/` | [rf_bacterial_spot_tomatoyolo12_crops.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/rf_bacterial_spot_tomatoyolo12_crops.png) |
| **`SLS` (P3)** | `tomatoyolo12_crops` | *(cùng kho `tomatoyolo12/dataset/2`)* | **`MIT`** (Group A) | `field` | **`30` ảnh cận lá SLS sạch** (`>= 224 px`, `IoU <= 0.10` với lớp khác) | `.scratch/g2-leaf-v4-1-research/roboflow_accepted/septoria_leaf_spot/tomatoyolo12_crops/` | [rf_septoria_leaf_spot_tomatoyolo12_crops.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/rf_septoria_leaf_spot_tomatoyolo12_crops.png) |
| **`YLC` (P1)** | `ict_designed` | `https://universe.roboflow.com/ict-designed/tomato-disease-kdtqi/dataset/2` (`300` ảnh, lớp `T_curl`) | **`CC BY 4.0`** (Group A) | `greenhouse` / `field` (cây cà chua trồng chậu Hàn Quốc, `V006_77_1_19_*`) | `99` ảnh `T_curl` -> **`99` ảnh YLC sạch (`99/99`)** đúng kiểu hình lá cuộn xanh giai đoạn sớm–trung bình | `.scratch/g2-leaf-v4-1-research/roboflow_accepted/yellow_leaf_curl/ict_designed/` | [rf_yellow_leaf_curl_ict_designed.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/rf_yellow_leaf_curl_ict_designed.png) |
| **Tổng bổ sung Roboflow** | **2 dự án** | — | **100% Group A (`MIT` / `CC BY 4.0`)** | `field` / `greenhouse` | **`488` ảnh sạch đầy đủ (`51,3 MB`)** | `.scratch/g2-leaf-v4-1-research/roboflow_accepted/` | `3` contact sheet |

### Tác động trực tiếp lên kế hoạch G2-Leaf v4.1 (đã chốt với GPT 6.2 Astra High)
1. **Mở khóa cổng `promotion_eligible = true` cho `bacterial_spot`:**
   - Trước đợt này, BS chỉ có `27` ảnh mới (`agmmu` 22 + `us_ext` 5), khiến `val_select` non-lab BS bị kẹt ở `31` ảnh (`promotion_eligible = false`) và `0` ảnh BS field mới cho `train`.
   - Nay có thêm **`359` ảnh cận lá BS thực địa sạch (`MIT`)** chụp qua nhiều ngày/cây khác nhau (`20250706`, `20250713`, `20250721`): đủ để tách nhóm theo ngày/ảnh gốc lấy **`>= 20` ảnh vào `val_select` non-lab BS** (nâng lên `>= 51` ảnh từ `4` nguồn độc lập, mỗi nguồn `< 50%` → **đạt chuẩn mở `promotion_eligible = true`**) và vẫn còn **`~330+` ảnh BS thực địa sạch bơm thẳng vào `train`** (giải quyết trực tiếp rủi ro tồn dư số 1 của Astra Vòng 3).
2. **Tăng gấp 4 lần nguồn `yellow_leaf_curl` kiểu hình sớm–trung bình:**
   - `+99` ảnh `ict_designed` (`CC BY 4.0`) nâng tổng nguồn YLC mới từ `28–29` lên **`127–128` ảnh sạch**, đánh trúng kiểu hình lá cuộn xanh/ít vàng từng làm v4 trượt nặng trên `bapari` (`6,14%`) và `rachin` (`26,1%`).
3. **Bắt buộc ở Phase 1:** Chạy đầy đủ `hash_screen_v6` (SHA-256 + dHash128 8 hướng + SIFT/RANSAC) trên cả `488` ảnh này chéo với `3.793` mục của 7 tập holdout và khóa `split_block` theo ảnh gốc/ngày chụp (`tomatoyolo12`) và tiền tố cây (`ict_designed`) trước khi khóa manifest v4.1.

---

## 2. Các Dự Án Đã Sàng Lọc & LOẠI (`42` Dự Án)

### 2.1. Loại sau khi tải ZIP & kiểm định trực quan (`2` dự án — đã xóa sạch ZIP & contact sheet)
| Dự án | Lý do loại cụ thể |
| --- | --- |
| `absolute-foods-ownqh/tomato-disease-b518h` (`dataset/3`, 896 ảnh) | Kiểm định trực quan `27` BS + `34` SLS + `7` YLC phát hiện bộ ảnh thu thập từ Google trộn lẫn **lá cam (`Citrus_Bact`), lá ớt (`Pepper_Bact`), đậu nành (`Soyabean_Sep`), khoai tây (`Potato_Sept`), quả cà chua và watermark Shutterstock/Alamy** → **LOẠI TOÀN BỘ**. |
| `anamol-basnet-omt1r/tomato-disease-m8xmv` (`dataset/1`, 703 ảnh) | Sau khi lọc đơn nhãn + khử `.rf.`/đa bệnh chỉ còn duy nhất `1` ảnh BS → **LOẠI**. |

### 2.2. Loại ngay trên web qua ảnh xem trước (`~40` dự án — không tải ZIP)
- **Clone PlantVillage nền xám (22 dự án):** `youssef-khaled-yei9d/tomato-bacterial-spot-2cgbq`, `tomato-leaf-disease-brnbi/tomato-bacterial-spot-elzgw`, `thesis-okplj/tomato-bacterial-spot`, `toma32/tomato-bacterial-spot-slt8f` (+ nền đen), `shanxikejidaxue-kmf9j/bacterial-spot-jtvsn`, `sam-01/juliet-tomato-bacterial-spot`, `raivand/tomato-leaf-bacterial-spot`, `mark28/bacterial-spot-unryk`, `machine-learning-cgjc3/bacterial-spot-9qy9n`, `youssef-khaled-yei9d/tomato-yellow-leaf-curl-virus-mbbg1`, `tomato2-ukrme/yellow-leaf-curl-virus` (+ Shutterstock), `cipi-p24b4/leaf-tomato-disease`, `datasetv2-nckpu/tomato-leaf-disease-fbcyy`, `pdi-zjp5h/tomato-leaf-disease-cj1p6`, `bll/tomato-leaf-disease-26o5d`, `bal-q0iuh/tomato-leaf-disease-o7wuj`, `bll/tomato-leaf-disease-u1yac`, `jenny-rv8wl/tomato-leaf-disease-miclb`, `tomatodataset-z8chc/tomato-disease-tfpzn`, `deni-a/tomato-disease-8hoir`, `adam-malik-mohd-yusoff/tomato-plant-disease-detection-system`, `dalatens-workspace/bacterial-spot-6w2es` (trộn PV).
- **Clone PlantDoc (`739` ảnh) (5 dự án):** `test-7/tomato-leaf-disease-1ilgo`, `test-2-vz5cc/tomato-leaf-disease-rhumt`, `test-5/tomato-leaf-disease-wuh1l`, `test-4/tomato-leaf-disease-v6wgs`, `test-1-xuetz/tomato-leaf-disease-8y2g4`.
- **Sai đối tượng (quả cà chua / lá ớt / nhãn chung `disease`) (4 dự án):** `proyecto-poro/tomate-xanthomonas` (100% quả), `traps-workspace/bacterial-spot-frikg` (lá ớt), `project-yolo/tomato-disease-ofise-jbngn` (quả), `yongjin-lee/tomato-leaf-disease-detection-ckprm` (chỉ có 1 nhãn chung `disease`).
- **Tạm không nạp để giữ sạch miền (2 dự án):** `test-nlg4b/tomato-ip1et` (lẫn PV + watermark Alamy), `tomatoleafdiseasesvietnamptech/tomato-leaf-disease-vietnam` (không có BS, trộn nhiều ảnh ghép lưới PV/QR giấy đen).

---

## 3. Xác Nhận Dọn Ổ Đĩa `.scratch`
- Đã xóa sạch toàn bộ `.scratch/g2-leaf-v4-1-research/tmp_rf/` (**`606` tệp tạm, giải phóng `936,8 MB`**) và `6` contact sheet bị loại/thay thế.
- Đã cập nhật đầy đủ vào [scratch-inventory.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/scratch-inventory.csv).
