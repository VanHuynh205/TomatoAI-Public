# Model Card: G2-Leaf v4 (`G2_v4_B_fresh384`) — ConvNeXt-Tiny + Axial-BiGRU

`G2_v4_B_fresh384` (`g2-leaf-v4-20261130-g2_v4_b_fresh384-diag-ep30-ema`) là model gốc mặc định cho runtime ứng dụng Tomato Desktop từ bản `v0.2.0`.

## Thông số kiến trúc và suy luận

- **Kiến trúc:** Backbone `convnext_tiny` (`convnext_tiny_22k_1k_384`, giấy phép MIT từ Meta) kết hợp đầu phân loại Axial-BiGRU (`use_gru_head: true`, `proj_dim: 512`, `hidden_dim: 256`).
- **Checkpoint:** Trọng số EMA ở epoch `30`, huấn luyện trên `14,658` ảnh `train` (`1,506` `val_select`, `1,501` `val_calib`, cộng `557` ảnh nền `bg_pool`).
- **Suy luận CPU:** Ảnh đầu vào `384 px`, 2-view horizontal-flip TTA, hiệu chuẩn nhiệt độ `T = 1.4411354224591222`, ngưỡng chấp nhận `threshold = 0.7506388588916617`. Độ trễ CPU trung vị khoảng `346.7 ms` (p95 `603.4 ms`).
- **Số lớp:** 8 lớp lá cà chua (`bacterial_spot`, `early_blight`, `late_blight`, `leaf_mold`, `septoria_leaf_spot`, `spider_mites`, `yellow_leaf_curl`, `healthy`) cùng lớp âm `not_tomato_leaf`.
- **Liên kết kỹ thuật:** [Cấu hình suy luận](ai/cnn_gru_inference.py) · [Tổng hợp benchmark v1–v4.2](docs/experiments/g2-leaf-v4-benchmark-2026-12-03.md) · [Hồ sơ đăng ký v4](docs/progress/2026-11-30-g2-leaf-v4/model-registry-and-state-v4.md)

## Trạng thái kiểm định và giới hạn đã biết

- `leaf-classifier.json` giữ trung thực trạng thái `guardrail_passed: false` và `exploratory_hold: true` vì điểm yếu của lớp `bacterial_spot` ngoài thực địa (hay nhầm sang `early_blight`/`late_blight`: `24.55%` trên `external`, `27.08%` trên `UAE`, `21.05%` trên `test.rar`, `0/21` trên `slif`).
- Trên các bệnh chính khác và tập ảnh thực địa mới, `G2_v4_B_fresh384` vượt trội hơn bản `v0.1.0` (`legacy` `72.16%` vs `60.71%`, `external` Field `79.14%` vs `55.40%`, `plantdisease` `67.62%` vs `38.10%`, `test.rar` Tag `L` `69.94%` vs `56.65%`).
- Vì `guardrail_passed: false`, mặc định `desktop/release.py` vẫn chặn đóng gói release chuẩn; các gói EXE `v0.2.0`, `v0.3.0` và `v0.3.1` tiếp tục dùng cờ `--allow-exploratory-hold` và ghi `exploratory_hold: true` trong `release-manifest.json` để người dùng và công cụ kiểm định nhận biết rõ phạm vi sử dụng.

## Cài đặt và kiểm tra SHA-256

Giải nén `TomatoDesktop-G2-v4-model.zip` tại gốc repo để tạo thư mục `ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/`. `cnn-gru-release.json` khóa SHA-256 cho metadata và state dict. [Đường dẫn cài đặt](docs/SETUP_WINDOWS.md#chạy-từ-mã-nguồn)

| Tệp | Kích thước (bytes) | SHA-256 |
| --- | ---: | --- |
| `model.safetensors` | `123,453,100` | `507b80c758f119bd17c5d6890d943f77b76c229f8101ebc76b04af48679851f2` |
| `leaf-classifier.json` | `1,254` | `fe18e54584e0c65bf00a16b4d6a9fb4126b0ded74580dc93d76dcbb9d8b17a3f` |
| `cnn-gru-release.json` | `482` | `31b6c9bf9ddba9788ead5de3055b9d163a83121ba142e2b10e12074073826a2d` |

## Provenance và phạm vi sử dụng

Trọng số tiền huấn luyện `ConvNeXt-Tiny` của Meta có giấy phép MIT. Tập huấn luyện G2-Leaf v4 thuộc phạm vi học thuật phi thương mại (`group_b_academic`, gồm nhiều bộ dữ liệu nguồn mở và nguồn `CC BY-NC`). Bản trọng số được chia sẻ phục vụ nghiên cứu, đồ án và cộng tác phi thương mại; không cấp phép thương mại cho trọng số tinh chỉnh. Xem thêm [Thông báo thành phần](desktop/notices/NOTICE.md), [Giấy phép ConvNeXt](desktop/notices/convnext/LICENSE), và [Ghi công dữ liệu](DATASET_ATTRIBUTIONS.md).

Mốc phát hành trước: [v0.2.0-g2-leaf-v4-fresh384](https://github.com/VanHuynh205/TomatoAI-Public/releases/tag/v0.2.0-g2-leaf-v4-fresh384) (G2-Leaf v4 + `care-v1`) · [v0.1.0-g2-convnext-tiny-bigru](https://github.com/VanHuynh205/TomatoAI-Public/releases/tag/v0.1.0-g2-convnext-tiny-bigru) (G2 v1 `288 px`) · [v0.1.0-dinov2-v1-280](https://github.com/VanHuynh205/TomatoAI-Public/releases/tag/v0.1.0-dinov2-v1-280) (DINOv2 v1).
