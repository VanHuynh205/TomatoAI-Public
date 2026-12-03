# Ghi Chú Ưu Tiên Dữ Liệu Bệnh Cần Train Thêm Cho `G2` Lá

Tài liệu này tổng hợp điểm yếu theo từng lớp bệnh của model **`G2_v2_full`** (`ConvNeXt-Tiny + Axial-BiGRU`, `288 px`, `T = 0.9516`, `threshold = 0.9609`) để định hướng thu thập và tuyển chọn dữ liệu cho vòng huấn luyện tiếp theo.

Nguồn số liệu gốc: [all-models-benchmark.json](all-models-benchmark.json) · [all-models-comparison.md](all-models-comparison.md) · [colab-eval-report.md](colab-eval-report.md)

---

## 1. Tổng quan `G2_v2_full` trên 5 bộ test

| Bộ test | Quy mô & tính chất | Đúng thô (Raw Acc) | Macro-F1 | Tỷ lệ trả lời (`ok`) | Đúng khi trả lời (`ok`) | Chặn ảnh ngoài phạm vi |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`legacy`** | `2.647` ảnh (`1.730` vườn, `600` PV, `296` âm, `21` web) | `69.1%` (`1.830/2.647`) | `0.7206` | `55.0%` | `86.2%` | `97.3%` (`288/296`) |
| **`external`** | `460` ảnh (`313` Taiwan Tomato, `147` Tom2024) | `64.6%` (`297/460`) | `0.7116` | `35.9%` | `81.4%` | `100.0%` (`70/70`) |
| **`plantdisease`** | `210` ảnh nền đơn mới (`119` khỏe, `91` mốc sương) | `64.3%` (`135/210`) | `0.7025` | `53.8%` | `80.5%` | - |
| **`slif`** | `21` ảnh thực địa (100% đốm vi khuẩn) | `9.5%` (`2/21`) | `0.1739` | `19.0%` | `0.0%` (`0/4`) | - |
| **`test.rar` (thẻ `L`)** | `173` ảnh lá cà chua thực tế (`229` tổng, `56` ngoài phạm vi) | `57.8%` (`100/173`) | `0.5989` | `60.1%` | `83.7%` (`87/104`) | `85.7%` (`48/56`) |

---

## 2. Tỷ lệ đúng theo từng bệnh (tách riêng nền đơn và thực địa)

Ở bộ `legacy`, nền đơn (`PlantVillage`) thường đạt `92%–100%` nên cần đọc tách khỏi nhóm thực địa ngoài vườn để thấy đúng khoảng trống.

| Mức ưu tiên | Lớp bệnh | `legacy` nền đơn | `legacy` thực địa | `external` (Taiwan / Tom2024) | `slif` (thực địa) | `plantdisease` (nền đơn mới) | `test.rar` thẻ `L` | Hay bị đoán nhầm thành |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Rất cao | **`bacterial_spot`** (Đốm vi khuẩn) | `97.3%` (`73/75`) | `48.7%` (`57/117`) | `25.5%` (`28/110`) | `9.5%` (`2/21`) | - | `21.1%` (`4/19`) | `septoria_leaf_spot`, `early_blight` |
| Rất cao | **`spider_mites`** (Nhện đỏ) | `100.0%` (`75/75`) | - | - | - | - | `44.1%` (`15/34`)* | `0/19` ảnh vườn bị kéo sang bệnh đốm/mốc lá |
| Cao | **`late_blight`** (Mốc sương) | `92.0%` (`69/75`) | `37.9%` (`44/116`) | `63.9%` (`62/97`) | - | `30.8%` (`28/91`) | `76.9%` (`10/13`) | `early_blight`, `leaf_mold`, `bacterial_spot` |
| Cao | **`early_blight`** (Đốm vòng) | `97.3%` (`73/75`) | `48.8%` (`259/531`) | - | - | - | `59.1%` (`13/22`) | `bacterial_spot`, `septoria_leaf_spot` |
| Trung bình - Cao | **`yellow_leaf_curl`** (Xoăn vàng lá) | `98.7%` (`74/75`) | `0.0%` (`0/234`)** | - | - | - | `75.0%` (`3/4`) | `bacterial_spot`, `early_blight` |
| Trung bình | **`septoria_leaf_spot`** (Đốm lá Septoria) | `98.7%` (`74/75`) | `94.2%` (`278/295`) | - | - | - | `39.3%` (`11/28`) | Tụt mạnh khi rời nguồn `ghana_ccmt` |
| Theo dõi | **`leaf_mold`** (Mốc lá) | `100.0%` (`75/75`) | - (`2/2` web) | - | - | - | `72.7%` (`24/33`) | `ok` đúng `20/21` (`95.2%`), thiếu test vườn |
| Ổn | **`healthy`** (Lá khỏe) | `100.0%` (`75/75`) | `72.8%` (`318/437`) | `74.9%` (`137/183`) | - | `89.9%` (`107/119`) | `100.0%` (`20/20`) | `bacterial_spot` (trên `rachin`), `late_blight` |
| Ổn | **`not_tomato_leaf`** (Âm bản) | `91.2%` (`270/296`, chặn `97.3%`) | - | `100.0%` (`70/70`) | - | - | Chặn `85.7%` (`48/56`) | Một phần lá cây khác ở PlantDoc (`26/167`) |

- *Ghi chú `spider_mites` trên `test.rar`: `15/15` ảnh nền đơn PlantVillage đều đúng, nhưng **`0/19` ảnh nhện đỏ chụp ngoài vườn** được nhận đúng.*
- *Ghi chú `yellow_leaf_curl` trên `legacy` thực địa: `234` ảnh thuộc `rachin` bị nhiễu nhãn và chụp toàn tán (`6/6` model chỉ đạt `0%–3%`), còn `test.rar` mới có `4` ảnh sạch nên vẫn thiếu ảnh thực địa.*

---

## 3. Thứ tự ưu tiên train thêm và lý do

1. **`bacterial_spot` (Đốm vi khuẩn) ngoài thực địa — Ưu tiên #1**
   - **Số liệu yếu:** tụt đồng loạt trên cả 4 nguồn ngoài nền đơn: `48.7%` (`57/117`) trên `legacy` vườn, `25.5%` (`28/110`) trên `external`, `9.5%` (`2/21`) trên `slif` và `21.1%` (`4/19`) trên `test.rar` — gộp lại chỉ đạt **`91/267` (`34.1%`)**.
   - **Nguyên nhân:** đợt v2 bổ sung `TLID` (lá rời nền xám đồng nhất) chưa bù được khoảng trống ảnh chụp ngoài vườn; đặc trưng đốm nhỏ dễ bị model kéo sang `septoria_leaf_spot` (`44/110` trên `external`) và `early_blight` (`27/194` trên `legacy`, `17/110` trên `external`).
   - **Hướng bổ sung:** ưu tiên rà kỹ các nguồn thực địa sẵn có trong `infra/derived/dinov2-next-test-v1/` (Bapari, Chen, SLIF) và bổ sung ảnh đốm vi khuẩn ngoài vườn nhiều điều kiện ánh sáng.

2. **`spider_mites` (Nhện đỏ) ngoài thực địa — Ưu tiên #2**
   - **Số liệu yếu:** đạt `100%` trên nền đơn PV và `0.9934` F1 trên nguồn nhà kính `WUR/4TU`, nhưng **`0/19` (`0.0%`)** trên ảnh nhện đỏ thực địa của `test.rar`.
   - **Nguyên nhân:** model học quá sát đặc trưng ánh sáng/màu lá của nhà kính WUR và nền PlantVillage; khi gặp ảnh vườn thật có lốm đốm vàng bạc và bóng lá tự nhiên, dự đoán bị kéo sang `leaf_mold`, `early_blight` và `septoria_leaf_spot`.
   - **Hướng bổ sung:** cần ảnh thực địa chụp cận lá bị nhện đỏ ngoài ruộng/vườn (lá có đốm châm vàng li ti hoặc mặt dưới có tơ/bạc lá), tránh phụ thuộc riêng ảnh nhà kính.

3. **`late_blight` (Mốc sương) và `early_blight` (Đốm vòng) — Ưu tiên #3**
   - **Số liệu yếu:** `late_blight` chỉ đạt `37.9%` (`44/116`) trên `legacy` vườn và `30.8%` (`28/91`) trên bộ nền đơn mới `plantdisease`; `early_blight` thực địa đạt `48.8%` (`259/531`) trên `legacy` và `59.1%` (`13/22`) trên `test.rar`.
   - **Nguyên nhân:** cặp bệnh nhầm chéo lẫn nhau mạnh nhất: `37/91` ca `late_blight` trên `plantdisease` và `49/196` trên `legacy` bị đoán nhầm thành `early_blight`; ngược lại `early_blight` trên `legacy` bị kéo sang `bacterial_spot` (`186/612`) và `septoria_leaf_spot` (`46/612`).
   - **Hướng bổ sung:** ảnh rõ vết cháy loang sũng nước / mốc trắng viền lá của `late_blight` (cả thực địa lẫn nền đơn ngoài PV) và ảnh `early_blight` vườn rõ vòng đồng tâm vàng bao quanh.

4. **`septoria_leaf_spot` (Đốm lá Septoria) ngoài nguồn `ghana_ccmt` — Ưu tiên #4**
   - **Số liệu yếu:** `legacy` vườn đạt `94.2%` (`278/295`), nhưng sang bộ ảnh ngoài `test.rar` giảm còn `39.3%` (`11/28`).
   - **Nguyên nhân:** phần lớn mẫu thực địa `septoria_leaf_spot` đang đến từ một nguồn duy nhất (`ghana_ccmt`), làm model bám đặc trưng nền/camera của nguồn đó và giảm độ tổng quát khi gặp ảnh web/ruộng khác nguồn.
   - **Hướng bổ sung:** bổ sung ảnh `septoria_leaf_spot` từ nhiều vùng chụp/thiết bị khác nhau (đốm tròn nhỏ tâm xám tro viền sẫm).

5. **`yellow_leaf_curl` (Xoăn vàng lá) và `leaf_mold` (Mốc lá) ngoài vườn — Ưu tiên #5**
   - **Số liệu thiếu hụt:** `yellow_leaf_curl` trên `legacy` vườn vướng `234` ảnh `rachin` nhiễu nhãn (`0%` ở hầu hết model), còn `test.rar` chỉ có `4` ảnh sạch (`3/4`); `leaf_mold` đạt `72.7%` (`24/33`) trên `test.rar` nhưng chưa có tập test vườn độc lập nhiều mẫu ngoài PV/nhà kính.
   - **Hướng bổ sung:** thu thập thêm ảnh thực địa chất lượng sạch cho cả tập train lẫn tập holdout/test của hai lớp này, tránh dựa vào mẫu tán cây xa hoặc ảnh gắn nhãn hàng loạt.

6. **Lưu ý kèm theo về ngưỡng hiệu chuẩn (`threshold = 0.9609`)**
   - Ngưỡng này giúp `G2_v2_full` đạt selective accuracy rất cao (`86.2%` trên `legacy`, `81.4%` trên `external`, `80.5%` trên `plantdisease`, `83.7%` trên `test.rar` thẻ `L`) nhưng kéo `coverage` xuống `35.9%` (`external`) và `48.9%` (`test.rar` tổng). Đợt huấn luyện tới nên rà thêm chính sách hiệu chuẩn / tập `val_calib` đại diện thực địa để không bỏ lọt quá nhiều ca đúng.
