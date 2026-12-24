# Tomato Desktop

Tomato Desktop nhận diện dấu hiệu bệnh trên ảnh lá cà chua bằng mô hình **G2-Leaf v4 (`G2_v4_B_fresh384`, ConvNeXt-Tiny + Axial-BiGRU, `384 px`)**. Ứng dụng chạy trên CPU Windows, xử lý ảnh tại máy và hiển thị thẻ chăm sóc tiếng Việt có nguồn.

## Bắt đầu trên máy mới

- Mở [hướng dẫn chạy app EXE có sẵn](docs/SETUP_WINDOWS.md#chạy-app-có-sẵn) để tải `TomatoDesktop-Windows-x64-g2-v4.zip`, xác minh SHA-256 và mở ngay `TomatoDesktop\TomatoDesktop.exe` chạy sẵn `G2_v4_B_fresh384` cùng tri thức `care-v1.1`.
- Mở [hướng dẫn chạy từ mã nguồn](docs/SETUP_WINDOWS.md#chạy-từ-mã-nguồn) để tải gói trọng số G2-Leaf v4 (`TomatoDesktop-G2-v4-model.zip`), xác minh SHA-256 và chạy `./Start.ps1`.
- Mở [hướng dẫn phát triển và kiểm thử](docs/SETUP_WINDOWS.md#phát-triển-và-kiểm-thử) để build frontend, chạy kiểm thử hoặc tiếp tục phát triển tính năng.
- Mở [hướng dẫn huấn luyện thêm và chạy benchmark](docs/SETUP_WINDOWS.md#huấn-luyện-thêm-và-chạy-benchmark-trên-máy-mới) để tái lập huấn luyện trên Colab/GPU và đo độ chính xác model sau khi train.

Gói Windows (`TomatoDesktop.exe` tích hợp sẵn `G2_v4_B_fresh384` và `care-v1.1`) và gói trọng số riêng đều được phân phối dưới dạng ZIP qua GitHub Releases. Cây mã nguồn giữ nguyên đường dẫn module, tệp cấu hình, báo cáo từng đợt train, bộ script benchmark và kiểm thử. [GitHub Releases (`v0.3.1-g2-leaf-v4-care-v1.1`)](https://github.com/VanHuynh205/TomatoAI-Public/releases/tag/v0.3.1-g2-leaf-v4-care-v1.1)

## Tiếp tục phát triển và huấn luyện

| Đường dẫn | Nội dung |
| --- | --- |
| `ai/` | Model G2-Leaf, runtime suy luận (`cnn_gru_inference.py`, `bundle_io.py`), huấn luyện (`cnn_gru_train.py`), hiệu chuẩn (`calibration.py`) và sàng lọc dữ liệu (`g2_leaf_screen.py`) |
| `backend/` | API nội bộ, giới hạn đầu vào và catalog chăm sóc |
| `desktop/` | Launcher Windows, build PyInstaller, thông báo thành phần và kiểm thử |
| `frontend/` | React, TypeScript, OpenAPI types, kiểm thử và giao diện đã build |
| `infra/knowledge/` | Catalog và đầu vào chăm sóc đã duyệt |
| `docs/experiments/` | Tổng hợp benchmark [G2-Leaf v1–v4.2](docs/experiments/g2-leaf-v4-benchmark-2026-12-03.md) và [mốc v1](docs/experiments/cnn-bigru-benchmark-2026-11-18.md) |
| `docs/progress/` | Báo cáo chi tiết từng model, kinh nghiệm (`wave1-retro-lessons.md`), notebook Colab, cấu hình đăng ký và bộ script đánh giá lưu trữ (chạy lại nguyên trạng tại commit `701b220`) |
| `tests/` | Kiểm thử AI (`tests/ai/`), kiểm thử hợp đồng đóng gói/đánh giá và kiểm tra checkout Public (`tests/test_public_release.py`) |

## Giấy phép

Mã dự án dùng Apache-2.0. Nội dung chăm sóc và thành phần bên thứ ba giữ thông báo và phạm vi giấy phép riêng. Xem hồ sơ model trước khi tái sử dụng checkpoint. [LICENSE](LICENSE) · [NOTICE](NOTICE) · [Model card](MODEL_CARD.md) · [Ghi công dữ liệu](DATASET_ATTRIBUTIONS.md)
