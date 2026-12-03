# Báo cáo chuyển đổi model G2-Leaf nền và dọn dẹp workspace (2026-12-03)

Tài liệu này ghi nhận kết quả chuyển đổi model G2-Leaf mặc định sang `G2_v4_B_fresh384` (Đợt 1) và đợt dọn dẹp workspace có kiểm chứng SHA-256 (Đợt 2).

## 1. Model G2-Leaf mặc định mới (`G2_v4_B_fresh384`)

App hiện nạp bộ artifact [ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384) làm model G2-Leaf mặc định (`convnext_tiny`, độ phân giải `384px`, `ep30 EMA`, nhiệt độ `1.441135`, ngưỡng `0.750639`).

### Các tệp đã cập nhật ở Đợt 1
- Bộ artifact: [model.safetensors](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/model.safetensors) (`507b80c758f119bd...`), [leaf-classifier.json](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/leaf-classifier.json) (`fe18e54584e0c65b...`) và [cnn-gru-release.json](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/cnn-gru-release.json) (`31b6c9bf9ddba978...`), khớp byte 100% với bản gốc tại `.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/`.
- Cấu hình runtime và giao diện: [desktop/server.py](file:///c:/Users/admin/code/DoAnCN_CaChua/desktop/server.py) (`DEFAULT_MODEL_BUNDLE`), [desktop/notices/NOTICE.md](file:///c:/Users/admin/code/DoAnCN_CaChua/desktop/notices/NOTICE.md), [frontend/src/format.ts](file:///c:/Users/admin/code/DoAnCN_CaChua/frontend/src/format.ts) (mở rộng regex `modelLabel()` sang `(?:[-_]|$)` để hiển thị `G2 · 30/11/2026`), [frontend/src/format.test.ts](file:///c:/Users/admin/code/DoAnCN_CaChua/frontend/src/format.test.ts), [desktop/tests/test_lifecycle.py](file:///c:/Users/admin/code/DoAnCN_CaChua/desktop/tests/test_lifecycle.py) và [frontend/integration/dinov3.e2e.ts](file:///c:/Users/admin/code/DoAnCN_CaChua/frontend/integration/dinov3.e2e.ts).
- Cổng phát hành nghiêm ngặt: [desktop/release.py](file:///c:/Users/admin/code/DoAnCN_CaChua/desktop/release.py#L321-L322) giữ nguyên kiểm tra `guardrail_passed: true` cùng bộ kiểm thử tại [desktop/tests/test_package.py](file:///c:/Users/admin/code/DoAnCN_CaChua/desktop/tests/test_package.py#L692-L716). Metadata của `G2_v4_B_fresh384` giữ trung thực (`guardrail_passed: false`, `exploratory_hold: true`), nên bản build chính thức vẫn bị chặn cho đến khi có model vượt qua guardrail.

### Kết quả kiểm chứng Đợt 1 và sau dọn dẹp
- **Đợt 1 (xác minh độc lập):** `pytest` toàn bộ `tests/ai/test_cnn_gru_*.py`, `desktop/tests/` và `backend/tests/` đạt `467 passed, 0 failed`; `ruff check` sạch lỗi; `vitest` đạt `38/38 passed`; E2E Chromium (`frontend/e2e.cnn-gru.config.ts`, `TOMATO_E2E_REQUIRE_TRAINED=1`) đạt `2/2 passed`, hiển thị `Mô hình: G2 · 30/11/2026` và trả đúng nhãn trên cặp ảnh `val_select`.
- **Sau dọn dẹp (Đợt 2):** `validate_cnn_gru_export(..., require_trained=True)` pass; suy luận trực tiếp bằng `CnnGruPredictor` trên ảnh `val_select` (`.scratch/g2-leaf-v3-20261129/sources/bapari_2025_v1/healthy/DF007.jpg`) trả `status='ok'`, `class_id='healthy'`, điểm `0.839334`; bộ `pytest` mở rộng (`test_cnn_gru_inference`, `test_cnn_gru_model`, `test_v4_phase3_packaging`, `test_v4_1_phase3_packaging`, `test_v4_2_phase_c2_packaging`, `test_v4_2_pilot_gate`, `desktop/tests/`) đạt `233 passed, 0 failed, 0 skipped` trong `104.54s`.

## 2. Kết quả dọn dẹp workspace (Đợt 2)

Quá trình xóa đọc danh mục [workspace-cleanup-inventory-20261203.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/workspace-cleanup-inventory-20261203.json), đối chiếu đường dẫn, thuộc tính không phải reparse point trên từng tệp và mọi thư mục cha, kích thước và mã băm SHA-256 trước khi gỡ từng tệp thường. Biên nhận đầy đủ nằm tại [workspace-cleanup-receipt-20261203.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/workspace-cleanup-receipt-20261203.json).

| Hạng mục | Giá trị |
| --- | ---: |
| Số tệp `DISPOSABLE` đã xóa | `13,620` |
| Dung lượng giải phóng | `19,474,486,805 B` (`18,572.32 MB` / `18.14 GiB`) |
| Số thư mục rỗng đã thu gọn | `3,201` |
| Số tệp bị bỏ qua (`skipped`) | `0` |
| Số lỗi (`errors`) | `0` |

Ngoài ra, [scratch-inventory-v4-2.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/scratch-inventory-v4-2.json) đã đồng bộ loại bỏ `18` tệp `pilot-ep8` đã xóa (còn `408` mục khớp đĩa 100%) và [workspace-cleanup-plan-20261203.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/workspace-cleanup-plan-20261203.md) đã chỉnh lại hai số liệu kích thước hiển thị ở bảng neo bảo vệ.

## 3. Tài nguyên được giữ nguyên và xác minh toàn vẹn

- **14/14 tệp neo trọng yếu (`keep_file_anchors`):** Đều khớp kích thước và SHA-256 sau khi xóa, gồm bộ active [ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384), bản lưu `.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/` (cả `last.pt`), [2026-11-28-g2-review-gate.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/verification/2026-11-28-g2-review-gate.json), [holdout-reference-lock-v4-1.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/holdout-reference-lock-v4-1.json), hai bản `g2-leaf-v4-2-overlay.zip` và 3 tệp smoke `G2_v4_B_fresh384` mà test đóng gói sử dụng.
- **Trạng thái `G2_v4_1`:** Trọng số `last.pt` của `G2_v4_1` lưu trên Google Drive, không nằm cục bộ. Toàn bộ manifest, dữ liệu staging và metadata/cache `hold-diag/` của v4.1 cục bộ vẫn được giữ nguyên; chỉ xóa bản sao trùng byte của `G2_v4_B_fresh384` tại `v4_prod_calib_diag/trainer_prod_export/model/model.safetensors`.
- **Dữ liệu và tài liệu cốt lõi:** Ba thư mục `G2 Fruit` (`.scratch/g2-fruit`, `.scratch/g2-fruit-v2`, `.scratch/g2-fruit-v3`), 5 Windows junction dưới `.scratch/{retrain-20261107,yolo-image,yolo-task2,yolo-task3}`, toàn bộ dữ liệu huấn luyện tham chiếu bởi manifest, 7 tập holdout khóa, cùng toàn bộ `docs/` và kết quả benchmark đều còn nguyên vẹn.

## 4. Các mục `REVIEW_REQUIRED` giữ nguyên (32 mục, 14.11 GiB)

`32` mục nhãn `REVIEW_REQUIRED` (`15,152,260,602 B` / `14.11 GiB`) không bị động tới để chờ quyết định riêng của bạn. Bốn mục chiếm dung lượng lớn nhất gồm:
1. `infra/derived/` (`8,449` tệp, `9,014.91 MB`), đang chứa lẫn dữ liệu benchmark và zip được tham chiếu trong `holdout-reference-lock-v4-1.json`.
2. `.scratch/g2-leaf-v3-20261129/raw/` (`785` tệp, `4,194.61 MB`), chứa các gói zip gốc từ upstream.
3. `.scratch/g2-leaf-v2-20261128/sources/{fieldplant,tlid,wur}` (`6,727` tệp, `756.90 MB`), chưa có tham chiếu từ manifest v4 trở đi.
4. [ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru) (`3` tệp, `117.74 MB`), được giữ lại vì `model.safetensors` đang ghim tại `immutable_pins.production_g2_v1_weights` trong `holdout-reference-lock-v4-1.json`.
