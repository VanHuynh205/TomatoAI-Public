# Phát Hành TomatoDesktop v0.3.1 (`v0.3.1-g2-leaf-v4-care-v1.1`)

Model mặc định là **`g2-leaf-v4-20261130-g2_v4_b_fresh384-diag-ep30-ema`** (`384 px`, epoch 30 EMA, ConvNeXt-Tiny + Axial-BiGRU) chạy CPU Windows x64, đi kèm catalog **`care-v1.1`** và giao diện mới theo chủ đề thiên nhiên/nông nghiệp. [Model card](MODEL_CARD.md) · [Tổng hợp benchmark](docs/experiments/g2-leaf-v4-benchmark-2026-12-03.md) · [Thông báo thành phần](desktop/notices/NOTICE.md)

| Asset | Đường dẫn sau giải nén | SHA-256 |
| --- | --- | --- |
| `TomatoDesktop-Windows-x64-g2-v4.zip` (`266.9 MiB`) | `TomatoDesktop/TomatoDesktop.exe` (giữ nguyên `_internal/` và `release-manifest.json`) | `f2ab7a70faecf2a1abfe47b30fc414b7450b1276bc9e30dbbdb2c467e1cb0466` |
| `TomatoDesktop-G2-v4-model.zip` (`109.3 MiB`) | `ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/` (giải nén tại gốc repo) | `be34736c597c00f953adb23c37243e3b86879cefca49380dc2b68015b6433513` |
| `SHA256SUMS.txt` | SHA-256 của cả hai tệp ZIP phát hành | đối chiếu trên trang Release |

## Thay đổi so với bản `v0.3.0-g2-leaf-v4-care-v1.1`

Phát hành ngày 24/12/2026. Gói trọng số `TomatoDesktop-G2-v4-model.zip` giữ nguyên như bản trước.

- Hiện cửa sổ chờ trong lúc ứng dụng khởi động.
- Khi xử lý quá 30 giây, ứng dụng báo đúng là quá thời gian chờ và cho thử lại, không còn báo mất kết nối.
- Dựng ConvNeXt-Tiny bằng PyTorch thuần khi suy luận và tính mã băm của gói theo nhiều luồng. Danh sách thư viện chạy ứng dụng bỏ Ultralytics, Transformers, OpenCV và Matplotlib; OpenCV và Transformers chỉ còn cần khi phát triển và kiểm thử.
- Thêm kiểm thử so `docs/contracts/openapi-v1.json` với API đang chạy.
- Sửa chỉ số nhện hai chấm ngoài vườn trong script đánh giá v4: 14/19, không phải 29/34 ([đính chính](docs/progress/2026-11-30-g2-leaf-v4/errata-2026-12-24.md)). Trọng số, nhiệt độ và ngưỡng của mô hình không đổi.

## Thay đổi của `v0.3.0` so với bản `v0.2.0-g2-leaf-v4-fresh384`

- **Tri thức chăm sóc `care-v1.1`:** Mở rộng schema và 8 thẻ chăm sóc với tổng quan bệnh, 36 hành động phân nhóm (`cultural`, `nutrition`, `ipm`, `general`) và 9 mục tham khảo hoạt chất/thuốc BVTV (giữ `phi_status: "unverified"` trung thực khi chưa xác minh nhãn gốc).
- **Giao diện thiên nhiên/nông nghiệp:** Thiết kế lại `Diagnosis` và `CareCard`, phân nhóm hành động rõ ràng, dễ đọc, đáp ứng tốt màn hẹp và reduced motion.
- **Hiển thị đủ 8 nhóm lá & chính sách 3 trạng thái trung thực:**
  - Trả đủ điểm 8 lớp lá cà chua đã huấn luyện (`top_k=None`) cùng dòng điểm nhóm loại trừ **Không phải lá cà chua**.
  - Vượt ngưỡng chuẩn (`>= 0.7506`): trả `ok` và tự động mở thẻ chăm sóc.
  - Lá thắng nhưng dưới ngưỡng chuẩn: trả `uncertain`, hiện **"Gợi ý cần đối chiếu"** kèm huy hiệu **"Dưới ngưỡng"**, không tự mở thẻ chăm sóc; người dùng chủ động mở thẻ gợi ý hoặc từng nhóm trong 8 nhóm lá.
  - Lớp âm thắng hoặc đồng điểm (kể cả toàn bộ logit bằng 0): trả `uncertain`, chặn mở thẻ chăm sóc.
- **Mở rộng & gia cố giải mã ảnh:** Hỗ trợ ảnh tĩnh **JPEG, PNG, WebP, BMP** (kèm alias `image/jpg`, `image/x-ms-bmp`, `image/x-bmp` và suy MIME từ đuôi tệp khi `File.type` rỗng); kiểm header WebP (`VP8 `, `VP8X`, `VP8L`) vượt 20 MP trước `Image.open`, bắt `EOFError` (`422`), và ghép nền trắng cho ảnh alpha/PNG `tRNS` (`RGBA`, `LA`, `PA`, `P`, `RGB`, `L`).
- **Tinh gọn mã nguồn & thêm CI:** Gỡ mã model cũ (`B0`/`ResNet50`/`DINO`/`YOLO`), tách `ai/bundle_io.py` không phụ thuộc `torch`, và đưa `.github/workflows/ci.yml` lên `main`.
- **Quy ước phiên bản:** Phiên bản gói/manifest nội bộ `app_version` giữ `0.1.0` (khớp `pyproject.toml`, `frontend/package.json`, `desktop/release.py` và `release-manifest.json`), được quản lý độc lập với tag phân phối GitHub Release (`v0.3.1-g2-leaf-v4-care-v1.1`).
- **Ghi nhận phản biện chéo:** Hoàn tất 3 vòng review độc lập với GPT 6.3 Astra High (`R1 -> R2 -> R3 CONSENSUS: YES`).
- Mốc phát hành trước: [v0.3.0-g2-leaf-v4-care-v1.1](https://github.com/VanHuynh205/TomatoAI-Public/releases/tag/v0.3.0-g2-leaf-v4-care-v1.1), [v0.2.0-g2-leaf-v4-fresh384](https://github.com/VanHuynh205/TomatoAI-Public/releases/tag/v0.2.0-g2-leaf-v4-fresh384).
