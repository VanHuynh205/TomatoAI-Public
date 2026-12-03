# Biên Bản Phản Biện Hậu-Roboflow — Vòng 3 (GPT 6.2 Astra High)

- **Thời điểm:** `2026-12-01 21:47` (`UTC+7`)
- **Công cụ:** `OpenAI Codex v0.172.0` (`--sandbox read-only --ephemeral`)
- **Model / Cấu hình (xác minh từ `$stderrLog`):** `model = "gpt-6.2-astra"`, `reasoning effort = "high"`, `service_tier = "default"` (không dùng `fast`)
- **Session ID:** `01a23212-07e1-79c2-a9f4-1b3336b98442`
- **Tokens used:** `56,336`
- **Tài liệu thẩm định:** [2026-12-01-g2-leaf-v4-1-colab-training.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md) (đối chiếu 5 điểm còn mở từ Vòng 2)

---

**GO cho Phase 1–2.** Cả 5 điểm Vòng 2 đã đóng ở cấp kế hoạch. Trong phạm vi này, còn **0 CRITICAL, 0 IMPORTANT, 0 MINOR**.

| Điểm | Kết quả đối chiếu |
|---|---|
| CRITICAL · C1 | S2 khóa `20 <= k <= 30`. Mỗi nguồn phải chiếm `< 50%` trên split cuối sau khi gom cả crop cùng cây khác ngày. Task 2 yêu cầu `k=19` FAIL dù `50 >= 45` và `22/50 = 44%`, `k=20/30` PASS khi đủ các điều kiện khác, `k=31` FAIL. Thiếu provenance, xé nhóm cây/burst hoặc hao hụt ảnh nền làm vi phạm ngưỡng đều phải FAIL. [Dòng 8](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:8) · [167](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:167) · [275](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:275) |
| IMPORTANT · C1 | `hash_screen_v6` đối chiếu đủ 7 holdout, cả `val_select` và `val_calib` của `train-val-calib-v4.csv`, đồng thời khử trùng lặp chéo giữa ứng viên. Cả S1 và S2 phải kiểm tra tập ID xử lý thành công bằng đúng tập ID kỳ vọng cho từng holdout và từng split lịch sử. [Dòng 265](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:265) |
| IMPORTANT · I5 | `488` ảnh Roboflow, gồm `99` ảnh `ict_designed`, đều là **ứng viên**. Manifest sau Visual QA từng ảnh ở Phase 1 mới chốt số đạt và phân miền `greenhouse`/`controlled` cho ICT. [Dòng 8](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:8) · [75](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:75) · [135](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:135) · [264](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:264) |
| MINOR · C3 | Phép tính khớp trên 640 lượt lấy mẫu. `plantcity` 129,92 (20,30%) + `tomatoyolo12_crops` 129,92 (20,30%) + `imtiaz` 8,00 (1,25%) = 267,84 (41,85%). Task 3 ghi đúng **41,85% cho toàn miền BS field**, **20,30% cho riêng Roboflow** trong kịch bản dự tính. [Dòng 55](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:55) · [207](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:207) · [296](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:296) |
| MINOR · I6 | Trong tổng `262` ảnh gắn tag Septoria, chỉ `92` ảnh đơn bệnh thuộc `38` FAQ được đưa vào QA. Kế hoạch cấm dùng `170` ảnh đồng chẩn đoán làm nhãn đơn. [Dòng 138](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:138) · [144](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:144) |

Vòng 3 chỉ thẩm định tài liệu. S1 vẫn mặc định với `promotion_eligible=false`. Việc mở S2 còn phụ thuộc QA, manifest thực tế và kết quả chạy các test đã quy định.
