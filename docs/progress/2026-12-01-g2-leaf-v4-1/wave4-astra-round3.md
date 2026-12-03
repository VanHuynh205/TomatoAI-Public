# Biên Bản Phản Biện Vòng 3 (Hội Tụ Cuối) — GPT 6.2 Astra High (`G2-Leaf v4.1`)

## Xác thực mô hình & phiên chạy (`codex exec`)

- **Thời điểm:** `2026-12-01`
- **CLI:** `OpenAI Codex v0.172.0`
- **Model:** `gpt-6.2-astra`
- **Reasoning effort:** `high`
- **Service tier:** `default` (không dùng `fast`)
- **Sandbox:** `read-only`, `--ephemeral`
- **Session ID:** `01a231b6-3878-7a32-b4cd-a1993db6b4b1`
- **Xác minh từ `$stderrLog`:** `model: gpt-6.2-astra`, `provider: openai`, `reasoning effort: high`, `sandbox: read-only`, exit code `0`.

---

## Phản hồi nguyên văn Vòng 3

**Phán quyết Vòng 3: kế hoạch G2-Leaf v4.1 hướng A1 đã hội tụ. Được mở Phase 1–2. Full Train L4 vẫn phải qua cổng Pilot.** Đối chiếu trực tiếp hai tệp cho thấy cả 8 mục Vòng 2 đã có quyết định hoặc phép kiểm đúng thời điểm. Trong phạm vi này, **không còn `CRITICAL` hay `IMPORTANT` chưa đóng trong đặc tả**. [Biên bản Vòng 2, dòng 48–62](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/wave4-astra-round2.md:48)

| Mục | Trạng thái | Bằng chứng trong [kế hoạch cuối](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md) | Dòng |
|---|---|---|---|
| C1 · Evaluator | Chuyển pha thực thi hợp lệ | Task 4 Step 3 tạo và test evaluator **trước Pilot**. Tách `14/19` khỏi `29/34`, từ chối sai `N`, kiểm sàn clean SM `14` PASS / `13` FAIL. Ba trần FP kiểm đúng chiều PASS/FAIL lần lượt `18/19`, `15/16`, `5/6`. | 106, 110–111, **292** |
| C3 · ID và SHA | Chuyển pha thực thi hợp lệ | Task 1 khóa 3.793 ID duy nhất kèm SHA-256 trước khi tải dữ liệu. Step 4 so tập ID xử lý thành công với tập kỳ vọng cho **7/7 corpus** và cho ứng viên ở **từng bước quét**. Registration nạp trực tiếp khóa này. | **248, 251**, 290 |
| C5 · Ngân sách L4 | Chuyển pha thực thi hợp lệ | Mốc `276,915 s/ep` đã gồm EMA, trước lưu và mirror. Dự toán `285–290 s/ep` cho 27 epoch tương ứng `5,13–5,22 CU`, tổng `6,43–6,72 CU`. Quyết định resume dùng số đo Pilot. | **295, 312, 317–320** |
| CRITICAL mới · Phát hành | Đóng | `HOLD` kết thúc tại Task 4. Với bundle `OK`, Task 5 Step 2 chỉ ghi xét duyệt. Step 3 chạy test và Browser E2E trên `G2_v4_1_fresh384/model`. Chỉ Step 4 được thay `ai/artifacts/`, sau khi đạt Step 1–3 và có phê duyệt tường minh của người dùng. | 23, **296–297, 304–307** |
| I4 · Bốn lớp khóa | Chuyển pha thực thi hợp lệ | Gate so `Counter` trên `(sha256, class_id, group, split)` với v4, đồng thời kiểm khóa duy nhất và số dòng. Dòng thêm, thiếu hoặc lặp đều làm trượt gate. | 25, 95, **258**, 264–266 |
| I5 · Độc lập iNat | Chuyển pha thực thi hợp lệ | Kiểm giao rỗng riêng cho `obs_id` và `session_group`. Kiểm thêm `pathogen_taxon` cho `inat_nontomato_leaf_spots`, `host_taxon` cho `inat_solanaceae_weeds`. | **262**, 266 |
| I7 · Một bộ kết quả 5+2 | Đóng | Giữ nguyên 5 kết quả Colab đã khóa kèm SHA, chỉ chạy thêm `SLIF` và `test.rar`. Lần chạy lại phải cùng SHA bundle và ghi là tái lập. Báo cáo xác định cả 7 tập đã tham gia thiết kế recipe và dùng để đo hồi quy. | **297, 304** |
| I12 · Mẫu số calibration | Chuyển pha thực thi hợp lệ | Chốt `total_neg`, `hard_oos_total` và từng bucket `F/S/M/X` từ CSV vào split report, nạp vào registration, rồi đối chiếu mọi báo cáo. `537/346` còn xuất hiện ở bảng rủi ro, nhưng dòng 161 quy định rõ đây là dự kiến nếu toàn bộ ảnh qua QA. | **161, 262, 264, 290, 296**, 328 |

**Ba cổng trước Full Train L4**

1. **Khóa dữ liệu.** Đối soát ID và SHA, xác nhận bốn lớp khóa, kiểm độc lập iNat, chốt mẫu số calibration và xuất baseline v4 theo đường phát hành. Nhánh 31 BS được chạy thí nghiệm với `promotion_eligible=false`. [Dòng 248–266](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:248)
2. **Trước Pilot.** Audit sampler trên manifest cuối, đạt các kiểm tra Phase 2 và khớp preflight giữa package với notebook. Test CPU phải chứng minh resume tương đương chạy liên tục, xử lý đúng `OK/HOLD`. Evaluator phải vượt các test biên trên JSON v4. [Dòng 282–292](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:282)
3. **Sau Pilot ep 3.** Xác nhận đã mở backbone, VRAM `≤ 6,5 GiB`, không NaN/OOM và tổng trọng số theo lớp, miền khớp báo cáo. Đo riêng `t_ep3_train_val`, `t_save_ckpt`, `t_drive_mirror`. Chỉ resume đúng `last.pt` khi `CU_used + CU_proj_ep4_30 + CU_calib_eval_parity ≤ 7,00 CU`. **Thiếu phép đo hoặc vượt trần thì dừng tại Pilot.** [Dòng 294–296](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:294)

Vòng 3 chỉ xác nhận đặc tả. Chưa chạy test v4.1, Pilot, parity hay E2E.
