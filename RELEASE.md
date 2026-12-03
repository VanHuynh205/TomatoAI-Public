# Phát Hành TomatoDesktop G2-Leaf v4 (`v0.2.0-g2-leaf-v4-fresh384`)

Model mặc định là **`g2-leaf-v4-20261130-g2_v4_b_fresh384-diag-ep30-ema`** (`384 px`, epoch 30 EMA, ConvNeXt-Tiny + Axial-BiGRU) chạy CPU Windows x64 và kèm catalog `care-v1`. [Model card](MODEL_CARD.md) · [Tổng hợp benchmark](docs/experiments/g2-leaf-v4-benchmark-2026-12-03.md) · [Thông báo thành phần](desktop/notices/NOTICE.md)

| Asset | Đường dẫn sau giải nén |
| --- | --- |
| `TomatoDesktop-Windows-x64-g2-v4.zip` | `TomatoDesktop/TomatoDesktop.exe` (giữ nguyên `_internal/` và `release-manifest.json`) |
| `TomatoDesktop-G2-v4-model.zip` | `ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/` (giải nén tại gốc repo) |
| `SHA256SUMS.txt` | SHA-256 của cả hai tệp ZIP phát hành |

## Thay đổi so với bản `v0.1.0-g2-convnext-tiny-bigru`

- Nâng cấp model gốc mặc định từ `G2` v1 (`288 px`, `6,762` ảnh train) lên `G2_v4_B_fresh384` (`384 px`, `14,658` ảnh train + `557` ảnh nền `bg_pool`).
- Gói EXE mới `TomatoDesktop-Windows-x64-g2-v4.zip` giải nén gọn ngay ở `TomatoDesktop\TomatoDesktop.exe`, chạy trực tiếp `G2_v4_B_fresh384` không cần cài Python, và ghi tường minh `exploratory_hold: true` trong `release-manifest.json`.
- Đường dẫn bundle khi chạy từ mã nguồn đổi sang `ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/`; `Start.ps1` và `desktop/server.py` tự động dùng bundle mới này.
- Giao diện hiển thị nhãn model gọn `G2 · 30/11/2026`.
- Đầy đủ mã nguồn, báo cáo, điểm benchmark, notebook Colab và bộ script đánh giá cho các thế hệ G2-Leaf (`v1`–`v4.2`) và nhánh G2-Fruit đã được đồng bộ vào kho mã nguồn.
- Mốc phát hành trước: [v0.1.0-g2-convnext-tiny-bigru](https://github.com/VanHuynh205/TomatoAI-Public/releases/tag/v0.1.0-g2-convnext-tiny-bigru).
