# Quyết Định Dừng Nhánh G2-Leaf v4.2 Loss-Only (`2026-12-03`)

- **Ngày chốt:** `2026-12-03`
- **Trạng thái:** `STOPPED_NO_GO_AT_EP8`
- **Phạm vi đóng:** Thí nghiệm đơn biến Option 2b (`G2_v4_2_treat_bs_loss` đối chiếu `G2_v4_2_ctrl_v4base`, `run_id: g2-leaf-v4-2-20261203`) dừng tại epoch 8 theo yêu cầu người dùng; giữ nguyên mô hình baseline đã xác minh trước đó để không tốn thêm Compute Units (CU).
- **Tệp kết luận cổng kiểm định:** [pilot-ep8-gate-verdict.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/pilot-ep8-gate-verdict.json)
- **Đăng ký thí nghiệm:** [registration-v4-2.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/registration-v4-2.json)

## 1. Chi Phí Compute & Trạng Thái Runtime

- Tổng CU đã dùng cho `pilot_ep8` trên Colab L4: **`3.0528 CU`** (`1.5286 CU` Control + `1.5242 CU` Treatment).
- Runtime Colab L4 đã ngắt kết nối (`0 CU/hr`), lịch giám sát định kỳ đã hủy, không chạy tiếp giai đoạn `mid_ep16` hay `full_ep30`.

## 2. Kết Quả Cổng Kiểm Định Epoch 8 EMA (`NO_GO`)

Đánh giá 2-view FP32 trên `last.pt["ema_model"]` tại epoch 8 (`replay_mode: false`) trả về `NO_GO` với `5` hạng mục không đạt:

| Hạng mục không đạt | Control | Treatment (Option 2b) | Chênh lệch / Ghi chú |
| --- | ---: | ---: | --- |
| `primary_gate_1.val_select_nonlab_bs` | F1 `0.1961` (`TP=5/29`, `FP=17`) | F1 `0.2000` (`TP=5/29`, `FP=16`) | `delta_f1=+0.0039` (< `+0.03`), `delta_tp=0` |
| `primary_gate_2.clean_zero_stamp_non_regression` (**VETO**) | `TP=2/6` (`33.3%`) | `TP=1/6` (`16.7%`) | `delta_tp=-1` (tụt recall trên tập sạch không dấu góc) |
| `primary_gate_2.pooled_16_non_regression` | `TP=2/16` (`12.5%`) | `TP=1/16` (`6.25%`) | `delta_tp=-1` |
| `primary_gate_2.gain_or_margin_tiebreaker` | mean margin `-3.5599` | mean margin `-3.6367` | `delta=-0.0769` |
| `guardrail.fresh_khetleaf_negative_raw_recall` | `0.6958` | `0.6750` | `delta=-0.0208` (vượt ngưỡng cho phép `-0.02`) |

Chỉnh trọng số hàm mất mát `hard_pairs` trên tập huấn luyện hiện có không thu hẹp được khoảng cách miền của `bacterial_spot` ngoài thực địa (phần lớn ảnh BS vẫn bị nhận nhầm sang `early_blight` hoặc `late_blight`). Nếu tiếp tục cải thiện `bacterial_spot` về sau, cần đi theo hướng bổ sung dữ liệu thực địa sạch đa nguồn trước khi huấn luyện lại.

## 3. Mô Hình Baseline Giữ Nguyên (Đã Xác Minh SHA-256)

Không có đợt ghi đè model hay thay đổi cấu hình phát hành nào. Hai mốc baseline đã xác minh khớp nguyên vẹn SHA-256 so với [model-registry-and-state-v4.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/model-registry-and-state-v4.md):

1. **Production đang hoạt động (`PRODUCTION_ACTIVE`, `288 px`, `guardrail_passed: true`):**
   - [model.safetensors](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/model.safetensors) (`123,453,100` B): `85e0450a49a95f77e640a9e1ff63d8d9dc4befb5fe8bcd8674caa16d316a1a9e`
   - [leaf-classifier.json](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/leaf-classifier.json) (`1,056` B): `3a9d075b70208952c3e484187980432cb2ac867c9a9f330734eec69fcf4e4630`
   - [cnn-gru-release.json](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/cnn-gru-release.json) (`466` B): `b5dd51f78d58f6e219fb5d10418f1917c7322c3d1482122e9633cd9eee8d3f0a`

2. **Baseline thăm dò `384 px` tốt nhất đã bảo toàn (`G2_v4_B_fresh384` ep30 EMA, `EXPLORATORY_HOLD`):**
   - [model.safetensors](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/model.safetensors) (`123,453,100` B): `507b80c758f119bd17c5d6890d943f77b76c229f8101ebc76b04af48679851f2`
   - [leaf-classifier.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/leaf-classifier.json) (`1,254` B): `fe18e54584e0c65bf00a16b4d6a9fb4126b0ded74580dc93d76dcbb9d8b17a3f`
   - [cnn-gru-release.json](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/cnn-gru-release.json) (`482` B): `31b6c9bf9ddba9788ead5de3055b9d163a83121ba142e2b10e12074073826a2d`

## 4. Ranh Giới Bảo Toàn & Lưu Trữ `.scratch`

- **7 tập holdout khóa (`3,793` ảnh):** hoàn toàn không bị đụng chạm.
- **Mã nguồn & tệp bất biến:** thư mục `ai/` (`13/13` tệp), `test.rar`, và [2026-11-28-g2-review-gate.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/verification/2026-11-28-g2-review-gate.json) (`sha256=17f42609f8ef6c6fd192e981a5546d3493f2c278f3f345f5e60e1279b0430da7`) giữ nguyên trạng.
- **Bằng chứng `pilot-ep8`:** toàn bộ `18` tệp hai nhánh cùng `4` tệp cache đánh giá trong `.scratch/g2-leaf-v4-2-20261203/pilot-ep8/` được giữ nhãn `KEEP_REUSE` trong [scratch-inventory-v4-2.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/scratch-inventory-v4-2.json) (`426` mục, đã đối soát đủ).
- **Lưu ý phụ về v4.1:** trong lúc Chrome tải `last.pt` từ Drive, tệp cũ `.scratch/g2-leaf-v4-1-20261201/hold-diag/last.pt` bị ghi đè do thư mục tải mặc định của phiên CDP trỏ vào đó; nếu về sau cần lại checkpoint v4.1 này thì tải lại từ thư mục Drive của v4.1.
