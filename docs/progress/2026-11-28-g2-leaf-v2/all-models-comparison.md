# Bảng So Sánh Điểm Số Toàn Bộ Model Lá Cà Chua Hiện Còn Trong Dự Án

Báo cáo tổng hợp điểm số của **6 model phân loại bệnh lá cà chua còn trọng số trên đĩa** trên **5 bộ test** (`legacy`, `external`, `slif`, `plantdisease`, và bộ ngoài `C:\Users\admin\Downloads\test.rar`). Các cặp `(model, test set)` đã có biên nhận đo trước đó được tái sử dụng nguyên trạng; chỉ chạy CPU cho các cặp còn thiếu theo đúng hợp đồng tiền xử lý & hiệu chuẩn runtime (`DinoV2Predictor` ở `280 px`, `CnnGruPredictor` ở `288 px`, 2-flip horizontal TTA FP32).

---

## 1. Phạm vi Model & Nguồn Dữ Liệu Đo

| Model | Kiến trúc & Nhánh | Nguồn trên đĩa | Kích thước / Hiệu chuẩn | Nguồn kết quả tái dùng vs đo mới |
| --- | --- | --- | --- | --- |
| **`DINOv2 v1 280`** | ViT-B/14 (`dinov2`) | [dinov2-v1-280](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/dinov2-v1-280) | `280 px`, `T=1.0000`, `th=0.5000` | Tái dùng `legacy`, `external`, `slif`; **đo mới** `plantdisease`, `test.rar` |
| **`G1`** | ResNet50 + Axial-BiGRU | [cnn-bigru-20261118-g1](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/cnn-bigru-20261118-g1-resnet50_axial_bigru) | `288 px`, `T=1.2176`, `th=0.8113` | Tái dùng `legacy`, `external`, `slif`; **đo mới** `plantdisease`, `test.rar` |
| **`G2`** (v1) | ConvNeXt-Tiny + Axial-BiGRU | [cnn-bigru-20261118-g2](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru) | `288 px`, `T=1.2840`, `th=0.7854` | Tái dùng `legacy`, `external`, `slif`, `test.rar`; **đo mới** `plantdisease` |
| **`G3`** | EfficientNetV2-S + Axial-BiGRU | [cnn-bigru-20261118-g3](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/cnn-bigru-20261118-g3-efficientnet_v2_s_axial_bigru) | `288 px`, `T=1.2654`, `th=0.8750` | Tái dùng `legacy`, `external`, `slif`; **đo mới** `plantdisease`, `test.rar` |
| **`G2_v2_base`** | ConvNeXt-Tiny + Axial-BiGRU (`v2 base`) | [G2_v2_base/model](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_base/model) | `288 px`, `T=1.0124`, `th=0.9613` | Tái dùng `legacy`, `external`, `plantdisease`; **đo mới** `slif`, `test.rar` |
| **`G2_v2_full`** | ConvNeXt-Tiny + Axial-BiGRU (`v2 full`) | [G2_v2_full/model](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_full/model) | `288 px`, `T=0.9516`, `th=0.9609` | Tái dùng `legacy`, `external`, `plantdisease`; **đo mới** `slif`, `test.rar` |

> [!NOTE]
> Các model lịch sử đã thu hồi (`G0`, `DINOv3 v1`, `DINOv3 v2`, `ResNet50 E08`, `YOLO26s P07`) không còn tệp trọng số trên đĩa theo [inventory.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/verification/model-retention-2026-11-19/inventory.json). Hai nhánh `F0`/`F2` thuộc bài toán quả cà chua nên nằm ngoài bảng này. Toàn bộ dữ liệu JSON gốc lưu tại [all-models-benchmark.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-28-g2-leaf-v2/all-models-benchmark.json).

---

## 2. Bảng So Sánh Tổng Hợp 6 Model Trên 5 Bộ Test

- **Chú giải cột:** `Raw Acc / mF1` là độ chính xác và Macro-F1 trước ngưỡng tin cậy; `Field` chỉ tính trên tập con ảnh thực địa (`1.730` ở `legacy`, `139` ở `external`); `Cov / Sel Acc` là tỷ lệ trả lời (`status="ok"`) trên nhóm in-domain và độ chính xác trong số được trả lời; `Neg Rej` là tỷ lệ chặn đúng mẫu không phải lá cà chua (`296` ở `legacy`, `70` ở `external`) hoặc `56` ảnh ngoài phạm vi (`F/X/M/S`) của `test.rar`.

| Model | `legacy` (`2.647`)<br>Acc / mF1 (Field Acc/mF1) \| Cov / Sel \| NegRej | `external` (`460`)<br>Acc / mF1 (Field Acc/mF1) \| Cov / Sel \| NegRej | `slif` (`21`)<br>Acc / mF1 \| Cov / Sel | `plantdisease` (`210`)<br>Acc / mF1 \| Cov / Sel | `test.rar` (`229` tổng)<br>All \| Tag L (`173`) \| Clean (`138`) \| SpM19 \| OOS Rej (`56`) |
| --- | --- | --- | --- | --- | --- |
| **`DINOv2 v1 280`** | `55.46%` / `0.6255` (`33.53%` / `0.2147`) \| `85.58%` / `54.82%` \| `96.96%` | **`74.78%` / `0.7980`** (**`76.98%` / `0.7637`**) \| `73.85%` / `81.25%` \| **`100%`** | `61.90%` / `0.7647` \| `61.90%` / `69.23%` | `56.67%` / `0.6648` \| `40.00%` / `71.43%` | **`50.66%`** (`0.5653`, sel `70.75%`) \| **`60.12%`** (`0.6453`, sel `73.08%`) \| **`50.72%`** (`0.5224`) \| `0/19` \| `69.64%` (`39/56`) |
| **`G1`** (`ResNet50`) | `59.65%` / `0.6459` (`41.16%` / `0.3410`) \| `70.06%` / `68.97%` \| `95.61%` | `48.48%` / `0.5309` (`37.41%` / `0.3865`) \| `40.51%` / `63.92%` \| `98.57%` | **`85.71%` / `0.9231`** \| `57.14%` / **`91.67%`** | `6.67%` / `0.1288` \| `60.48%` / `5.51%` | `45.41%` (`0.5487`, sel `72.65%`) \| `55.49%` (`0.6035`, sel `75.47%`) \| `44.20%` (`0.4724`) \| `0/19` \| `80.36%` (`45/56`) |
| **`G2`** (v1) | `60.71%` / `0.6580` (`42.37%` / `0.3609`) \| `64.06%` / `70.12%` \| `96.96%` | `59.78%` / `0.6416` (`55.40%` / `0.6070`) \| `46.67%` / `75.82%` \| `98.57%` | `38.10%` / `0.5517` \| `28.57%` / `16.67%` | `38.10%` / `0.4801` \| `39.05%` / `63.41%` | `46.29%` (`0.5062`, sel `76.84%`) \| `56.65%` (`0.5678`, sel `80.68%`) \| `50.00%` (`0.4693`) \| `0/19` \| `87.50%` (`49/56`) |
| **`G3`** (`EffNetV2-S`) | `60.79%` / `0.6470` (`42.60%` / `0.3583`) \| `55.89%` / `78.84%` \| `96.62%` | `53.04%` / `0.5854` (`41.73%` / `0.5182`) \| `36.67%` / `67.13%` \| **`100%`** | `47.62%` / `0.6452` \| `23.81%` / `60.00%` | `46.67%` / `0.5604` \| `28.57%` / `68.33%` | `43.67%` (`0.5385`, sel `73.56%`) \| `54.34%` (`0.5907`, sel `74.42%`) \| `44.20%` (`0.4735`) \| **`1/19`** \| **`98.21%`** (`55/56`) |
| **`G2_v2_base`** | `58.97%` / `0.6508` (`39.48%` / `0.3662`) \| `57.72%` / `70.74%` \| **`98.65%`** | `63.04%` / `0.7087` (`52.52%` / `0.5908`) \| `41.28%` / `78.88%` \| **`100%`** | `47.62%` / `0.6452` \| `14.29%` / `0.00%` | `23.33%` / `0.3718` \| `9.05%` / `47.37%` | `42.79%` (`0.4778`, sel `77.53%`) \| `52.02%` (`0.5495`, sel `78.82%`) \| `48.55%` (`0.4830`) \| `0/19` \| `92.86%` (`52/56`) |
| **`G2_v2_full`** | **`69.13%` / `0.7206`** (**`55.26%` / `0.4740`**) \| `54.96%` / **`86.22%`** \| `97.30%` | `64.57%` / `0.7116` (`66.91%` / `0.6703`) \| `35.90%` / **`81.43%`** \| **`100%`** | `9.52%` / `0.1739` \| `19.05%` / `0.00%` | **`64.29%` / `0.7025`** \| `53.81%` / **`80.53%`** | `48.03%` (`0.5287`, **sel `82.14%`**) \| `57.80%` (`0.5989`, **sel `83.65%`**) \| `47.10%` (`0.4727`) \| `0/19` \| `85.71%` (`48/56`) |

---

## 3. Chi Tiết Theo Lớp Trên Tập Thẻ `L` Của `test.rar` (`173` ảnh)

| Lớp (`n` thẻ `L`) | `DINOv2 v1 280` | `G1` | `G2` (v1) | `G3` | `G2_v2_base` | `G2_v2_full` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bacterial_spot` (`19`) | **`13/19`** | `8/19` | `6/19` | `8/19` | `5/19` | `4/19` |
| `early_blight` (`22`) | `10/22` | `12/22` | `11/22` | `11/22` | `12/22` | **`13/22`** |
| `healthy` (`20`) | `19/20` | **`20/20`** | `14/20` | `18/20` | `8/20` | **`20/20`** |
| `late_blight` (`13`) | `8/13` | `11/13` | **`12/13`** | `10/13` | `10/13` | `10/13` |
| `leaf_mold` (`33`) | `23/33` | `16/33` | `23/33` | `16/33` | **`24/33`** | **`24/33`** |
| `septoria_leaf_spot` (`28`) | `13/28` | `11/28` | **`14/28`** | `12/28` | `13/28` | `11/28` |
| `spider_mites` (`34`, gồm `15` PV + `19` vườn) | `15/34` (`0/19` vườn) | `15/34` (`0/19` vườn) | `15/34` (`0/19` vườn) | **`16/34`** (`1/19` vườn) | `15/34` (`0/19` vườn) | `15/34` (`0/19` vườn) |
| `yellow_leaf_curl` (`4`) | `3/4` | `3/4` | `3/4` | `3/4` | `3/4` | `3/4` |
| **Tổng đúng Raw (`173`)** | **`104/173` (`60.12%`)** | `96/173` (`55.49%`) | `98/173` (`56.65%`) | `94/173` (`54.34%`) | `90/173` (`52.02%`) | `100/173` (`57.80%`) |
| **Chấp nhận đúng (`ok`)** | `95/130` (`73.08%`) | `80/106` (`75.47%`) | `71/88` (`80.68%`) | `64/86` (`74.42%`) | `67/85` (`78.82%`) | **`87/104` (`83.65%`)** |

---

## 4. Nhận Xét Rút Ra

1. **`G2_v2_full` thắng lớn về tổng thể lẫn độ tin cậy khi trả kết quả:** Đứng **#1 trên `legacy`** (`69.13%` acc, `0.7206` mF1, field `55.26%`), **#1 trên `plantdisease`** (`64.29%` acc, `0.7025` mF1), và **#1 trong nhóm CNN-GRU trên `external` & `test.rar`**. Đặc biệt khi model đã chấp nhận trả lời (`status="ok"`), độ chính xác thực tế của `G2_v2_full` cao nhất ở cả **4/4 tập lớn** (`legacy` `86.22%`, `external` `81.43%`, `plantdisease` `80.53%`, `test.rar` `82.14%` tổng / `83.65%` thẻ `L`).
2. **Điểm yếu rõ ràng còn sót ở `G2_v2_full`:**
   - **Lớp `bacterial_spot` ngoài vườn:** Tụt xuống `2/21` (`9.52%`) trên `slif` và `4/19` trên `test.rar` (cũng giảm nhẹ ở `Taiwan Tomato`), vì đợt v2 bổ sung `TLID` nền xám cắt lá mà chưa bổ sung nguồn `bacterial_spot` ngoài thực địa.
   - **Nhện đỏ ngoài vườn (`spider_mites`):** Dù `WUR/4TU` giúp `legacy` đạt `0.9934` F1 trên nguồn nhà kính, `0/19` ảnh nhện đỏ thực địa web trong `test.rar` được nhận đúng — các ảnh này chủ yếu bị kéo sang `leaf_mold` / `early_blight` / `septoria`.
   - **Ngưỡng tin cậy `threshold=0.9609`:** Tạo selective accuracy rất cao (`81–86%`) nhưng giữ `coverage` khá thấp (`35.9%` trên `external`, `48.9%` trên `test.rar` tổng).
3. **`DINOv2 v1 280` vẫn mạnh nhất về `bacterial_spot` & tổng quát hóa thô trên ảnh web mới** (`50.66%` / `60.12%` trên `test.rar`, `74.78%` trên `external`), nhưng yếu hơn `G2_v2_full` rõ ở `legacy` (`55.46%` vs `69.13%`), độ tin cậy khi trả kết quả (`70.75%` vs `82.14%` trên `test.rar`) và tỷ lệ chặn ảnh ngoài phạm vi (`69.64%` vs `85.71%`).
