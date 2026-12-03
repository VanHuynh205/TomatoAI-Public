# Báo cáo Huấn luyện & Đánh giá Colab G2-Leaf v2 (`g2-leaf-v2-20261128`)

Đợt chạy đối chứng A/B trên Google Colab Pro (`NVIDIA L4`, `23,66 GB` VRAM, `52,96 GB` RAM) đã hoàn tất trọn vẹn cả hai mô hình **`G2_v2_base`** (manifest nền làm sạch `9.210` ảnh) và **`G2_v2_full`** (`17.402` ảnh, gộp thêm thực địa `FieldPlant v11` + `WUR Spider-Mite` và nền đơn `Sheikh` + `TLID v2`) ở lịch **36 epoch/mô hình**, kiểm tra parity FP32 CPU/GPU và chấm 3 tập holdout khóa kín (`legacy`, `external`, `plantdisease`).

- **Tình trạng phát hành:** Giữ nguyên khóa ở [2026-11-28-g2-review-gate.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/verification/2026-11-28-g2-review-gate.json); **chưa** chép trọng số vào `ai/artifacts/` để chờ quyết định promote từ người dùng.

---

## 1. Vận hành Colab & Toàn vẹn Artifact

- **Notebook Colab:** [g2-leaf-v2-colab.ipynb](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-28-g2-leaf-v2/g2-leaf-v2-colab.ipynb) (`https://colab.research.google.com/drive/13mmHK_CMXb1kt8T041lKu2Qe-SNAJ8fv`)
- **Thư mục Drive:** `MyDrive/TomatoAI/g2-leaf-v2-20261128/` (`138hA4FA3F8dvSX6jj6iHX_AThL4O_Kl-`), chép thẳng cả 3 gói `g2-leaf-v2-data.zip`, `g2-leaf-v2-holdout.zip`, `g2-leaf-v2-code.zip` sang `/content` với khớp 100% byte và SHA-256 (`ARCHIVE_READY` / `UPLOAD_ALL_VERIFIED`).
- **Đơn vị điện toán:** Bắt đầu `75.82` CU → Sau Phase 1 (`72` epoch) `71.16` CU → Sau Phase 2 & ngắt/xóa runtime L4 còn **`70.96` CU** (**tổng tiêu hao `4.86` CU**).
- **Xác minh cục bộ trên Windows (`.venv-dev`):**
  - `g2-leaf-v2-train-results.zip` (`246.994.064` B): SHA-256 `333caf84981351cb26ab6d20ffce85cba960e786f1ade6b60cf7a9599859f2d2` (khớp marker `G2_LEAF_V2_PHASE1_FROZEN`).
  - `g2-leaf-v2-test-results.zip` (`4.694.583` B): SHA-256 `d8425a41af0ee0fc487737f6c4dad5c4073bfd964283435919862cb1da9b4713` (khớp marker `G2_LEAF_V2_PHASE2_DONE`).
  - `frozen-model.json` trùng khớp từng byte giữa hai ZIP; toàn bộ 6 tệp trong `G2_v2_base/model` và `G2_v2_full/model` qua `validate_cnn_gru_export(require_trained=True)`.
  - Parity FP32 trên 5 ảnh PNG không nén (`parity-png/`):
    - `G2_v2_base`: Colab CPU vs GPU max diff `1.43e-6`; Windows CPU vs Colab GPU max diff **`3.22e-6`** (khớp 5/5 trạng thái & nhãn).
    - `G2_v2_full`: Colab CPU vs GPU max diff `2.86e-6`; Windows CPU vs Colab GPU max diff **`5.72e-6`** (khớp 5/5 trạng thái & nhãn).
- **Kiểm kê & log chi tiết:** [colab-run-log.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-28-g2-leaf-v2/colab-run-log.md), [colab-results-inventory.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-28-g2-leaf-v2/colab-results-inventory.json) (`42` tệp `KEEP_EVIDENCE` trong `.scratch/g2-leaf-v2-20261128/colab-results/`).

---

## 2. Kết quả Huấn luyện & Hiệu chuẩn (Phase 1)

| Chỉ số | `G2_v2_base` (`6.929` train) | `G2_v2_full` (`13.206` train) |
| --- | ---: | ---: |
| Số epoch chạy / `total_steps` | `36` / `8.096` | `36` / `8.097` |
| Best epoch / variant | **`35` / `raw`** | **`25` / `ema`** |
| Best `s_select` (`val_select`) | `0.8796` | `0.8743` |
| `tomato_macro_f1` (`val_select` best) | `0.9165` | **`0.9237`** |
| `recall_nonlab_healthy` / `recall_negative` | `0.9407` / `0.9559` | **`0.9585` / `0.9657`** |
| `precision_nonlab_bs` (`val_select` best) | `0.0588` | `0.0588` (raw ep 25: `0.0833`) |
| `guardrail_passed` (`val_select` min BS prec `0.70`) | `false` | `false` |
| `temperature` (NLL before → after) | `1.0124` (`0.1856 → 0.1855`) | `0.9516` (`0.1441 → 0.1434`) |
| `threshold` (`target_coverage=0.85`) | `0.96126` | `0.96085` |
| `val_calib` coverage / neg reject rate | `0.8502` / `0.9934` | `0.8505` / **`0.9948`** |

---

## 3. So sánh Holdout (`G2_v2_full` vs `G2_v2_base`)

### Bảng tổng hợp 3 tập holdout khóa kín

| Tập holdout | Mô hình | Raw Acc | Raw Macro-F1 | Field `n` | Field Acc | Field Macro-F1 | Coverage | Selective Acc | Neg Reject |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `legacy` (`2.647`) | `G2` cũ (`18/11`) | `0.6071` | `0.6580` | `1.730` | `0.4237` | `0.3609` | `0.6406` | `0.7012` | `0.9696` |
| `legacy` (`2.647`) | `G2_v2_base` | `0.5897` | `0.6508` | `1.730` | `0.3948` | `0.3662` | `0.5772` | `0.7074` | **`0.9865`** |
| `legacy` (`2.647`) | **`G2_v2_full`** | **`0.6913`** | **`0.7206`** | `1.730` | **`0.5526`** | **`0.4740`** | `0.5496` | **`0.8622`** | `0.9730` |
| `external` (`460`) | `G2` cũ (`18/11`) | `0.5978` | `0.6416` | `139` | `0.5540` | `0.6070` | `0.4667` | `0.7582` | `0.9857` |
| `external` (`460`) | `G2_v2_base` | `0.6304` | `0.7087` | `139` | `0.5252` | `0.5908` | `0.4128` | `0.7888` | **`1.0000`** |
| `external` (`460`) | **`G2_v2_full`** | **`0.6457`** | **`0.7116`** | `139` | **`0.6691`** | **`0.6703`** | `0.3590` | **`0.8143`** | **`1.0000`** |
| `plantdisease` (`210`) | `G2_v2_base` | `0.2333` | `0.3718` | `0` | — | — | `0.0905` | `0.4737` | — |
| `plantdisease` (`210`) | **`G2_v2_full`** | **`0.6429`** | **`0.7025`** | `0` | — | — | **`0.5381`** | **`0.8053`** | — |

*(Chi tiết nguồn trong `external`: `TOM2024` `147` ảnh tăng mạnh từ `0.6803` acc / `0.7793` mF1 lên **`0.8503` acc / `0.9167` mF1**; ngược lại `Taiwan Tomato` `313` ảnh giảm từ `0.6070` / `0.7001` xuống `0.5495` / `0.6420`.)*

### Đối chiếu theo nhóm ảnh độc lập (`paired delta = G2_v2_full - G2_v2_base`)

- **`legacy` (`1.809` nhóm in-domain chung):** raw group acc tăng **`+0.1515`** (`351` nhóm cải thiện vs `79` nhóm giảm, `1.379` hòa); accepted group acc tăng `+0.0553` (`188` vs `81`). Các lớp tăng mạnh F1 trên `legacy`: `healthy` (`0.5622 → 0.8099`), `early_blight` (`0.4931 → 0.6228`), `spider_mites` (`0.8772 → 0.9934`), `leaf_mold` (`0.7938 → 0.8508`), `late_blight` (`0.6382 → 0.6822`), `bacterial_spot` (`0.2840 → 0.3359`).
- **`external` (`85` nhóm in-domain chung):** raw group acc tăng **`+0.1717`** (`24` nhóm cải thiện vs `13` nhóm giảm, `48` hòa); accepted group acc tăng `+0.0926` (`16` vs `14`).
- **`plantdisease` (`4` nhóm độc lập):** cả `4/4` nhóm đều cải thiện, raw group acc tăng **`+0.3634`**, accepted group acc tăng **`+0.3465`**. Lớp `healthy` (`119` ảnh) hết sụp đổ (`0.2605` recall / `78` ảnh nhầm sang `bacterial_spot` ở `base` → **`0.8992` recall / `0.9345` F1** ở `full`).

---

## 4. Điểm mạnh & Khoảng trống còn lại trước khi promote

1. **Tác động rõ rệt của bộ dữ liệu v2 (`field` + `controlled`):** `G2_v2_full` vượt trội rõ cả `G2_v2_base` lẫn `G2` cũ (`18/11`) ở cả ảnh thực địa (`legacy field` `+15.78 pp` acc, `external field` `+14.39 pp` acc, `TOM2024` `+17.00 pp` acc) và độ tin cậy khi nhận dự đoán (`selective accuracy` `86.22%` trên `legacy`, `81.43%` trên `external`, `80.53%` trên `plantdisease`), đồng thời giữ từ chối mẫu âm `100%` (`70/70`) trên `external` và `97.30%` trên `legacy`.
2. **Hai điểm nghẽn chưa nên promote ngay không kèm xử lý:**
   - **Ngưỡng tin cậy & độ phủ (`coverage`):** `threshold = 0.9609` (tính từ `target_coverage=0.85` trên `val_calib`) quá gắt với ảnh thực địa OOD nên chỉ nhận `35.9%` mẫu in-domain của `external` và `55.0%` của `legacy`. Có thể hiệu chuẩn lại ngưỡng vận hành thấp hơn hoặc đánh giá thêm đường cong risk-coverage từ `logits` đã lưu mà không cần train lại.
   - **Nhầm lẫn lớp bệnh đốm vi khuẩn (`bacterial_spot`) & mốc sương (`late_blight`):** Trên `Taiwan Tomato`, `44/110` ảnh `bacterial_spot` bị nhận nhầm sang `septoria_leaf_spot` và `17/110` sang `early_blight` (do `TLID` bổ sung `bacterial_spot` nền xám tách lá, chưa có nguồn `bacterial_spot` thực địa mới); trên `plantdisease`, `37/91` ảnh `late_blight` bị nhầm sang `early_blight`. Trên `legacy`, lớp `yellow_leaf_curl` thực địa vẫn thấp recall (`0.2395`).
3. **Bước tiếp theo khi bạn duyệt:** Nếu muốn thử nạp `G2_v2_full` vào app để test E2E hoặc hạ ngưỡng `threshold` đánh đổi giữa `coverage` và `selective_accuracy` trên dữ liệu đã lưu, cho tôi biết phương án bạn chọn trước khi chạm `ai/artifacts/` và gate.
