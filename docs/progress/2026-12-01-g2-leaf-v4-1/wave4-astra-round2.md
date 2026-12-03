# Biên Bản Phản Biện Vòng 2 — GPT 6.2 Astra High (`G2-Leaf v4.1`)

## Xác thực mô hình & phiên chạy (`codex exec`)

- **Thời điểm:** `2026-12-01`
- **CLI:** `OpenAI Codex v0.172.0`
- **Model:** `gpt-6.2-astra`
- **Reasoning effort:** `high`
- **Service tier:** `default` (không dùng `fast`)
- **Sandbox:** `read-only`, `--ephemeral`
- **Session ID:** `01a231ae-d8c8-7e20-a3cc-324a820a1fe9`
- **Xác minh từ `$stderrLog`:** `model: gpt-6.2-astra`, `provider: openai`, `reasoning effort: high`, `sandbox: read-only`, exit code `0`.

---

## Phản hồi nguyên văn Vòng 2

**Phán quyết Vòng 2: `CONDITIONAL-GO`.** Có thể bắt đầu Phase 1–2 theo hướng A1, giữ `ConvNeXt-Tiny + Axial-BiGRU`, 384 px, 9 lớp. **Chưa mở Full Train L4.** Nhánh 31 BS đủ để chạy thí nghiệm với `promotion_eligible=false`.

Tôi đã đọc trực tiếp toàn bộ [kế hoạch v4.1](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md) và [biên bản Vòng 1](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/wave4-astra-round1.md). Trong 19 mục, **5 Đóng, 7 Chuyển pha thực thi hợp lệ, 7 Chưa đóng**. “Đóng” áp dụng cho quyết định hoặc lỗi trong đặc tả. “Chuyển pha thực thi hợp lệ” nghĩa là kế hoạch đã đặt đúng phép kiểm và thời điểm, kết quả vẫn phải thu khi thực thi.

### Bảng đối chiếu 19 mục

Các số dòng trong bảng thuộc **bản kế hoạch đã cập nhật**.

| Mục | Trạng thái | Bằng chứng và kết luận |
|---|---|---|
| **C1** | **Chưa đóng** | Dòng **106, 110–111, 117, 122** sửa đúng lát SM `14/19`, tách khỏi `29/34`, phân biệt sàn HLT `101/119` với Promotion `105/119`, chốt LB `53/91`, Stretch `60/91`. Nhưng dòng **292** cần chạy evaluator trước Pilot, trong khi dòng **301–304** mới giao tạo evaluator ở Phase 4. Test “thiếu 1 ảnh” cũng chưa kiểm chiều ngược của `max_fp` tại dòng **82**. |
| **C2** | **Đóng** | Dòng **151–155, 259–261, 305** giữ nguyên block `plantcity`/`scidb`, khóa nhánh `22+5+4=31`, `min_bs_support=30` và chặn tự động promote. Điều kiện bật cờ đã ghi đủ ba phép kiểm trên manifest thật: `N≥45`, ít nhất 3 nguồn, nguồn lớn nhất `<50%`. |
| **C3** | **Chưa đóng** | Dòng **32, 138, 163, 246–251** bổ sung đúng 9 ứng viên EPPO, hai `obs_id`, hash trước/sau crop, dedup chéo và lỗi đọc/SIFT. Tuy nhiên dòng **251** chỉ so **số lượng** theo corpus. Danh sách ID kèm SHA tới dòng **290** mới được khóa. Một ID lặp thay một ID thiếu vẫn cho đúng số lượng. |
| **C4** | **Chuyển pha thực thi hợp lệ** | Dòng **218–221, 279, 290–291, 297** khóa `s_select_version="v3"`, kiểm cả hai preflight, tương thích checkpoint v4, từ chối đổi knob, so run liên tục với resume và thử đủ nhánh `OK/HOLD`. Parity CPU/GPU FP32 2-view `<1e-5` và SHA tại nơi nhận đã có bước đo riêng. |
| **C5** | **Chưa đóng** | Dòng **295, 311, 315–319** sửa đúng lịch Pilot rồi resume ep 4–30, giữ trần `7,00 CU`. Từ `history.json`, riêng ep 4–30 đã mất **276,915 s/ep trước mirror**. Dòng **317** dự toán `278 s/ep` gồm mirror, chỉ chừa **1,085 s/ep**. Dòng **295** yêu cầu dự báo nhưng chưa quy định cách bù cho EMA bắt đầu ở ep 4. |
| **C6** | **Chuyển pha thực thi hợp lệ** | Dòng **47, 255, 265** yêu cầu so hai đường calibration trên logits v4 ep30 EMA, dùng hàm phát hành, lưu `v4-ep30-production-calib-baseline.json` riêng và giữ `EXPLORATORY_HOLD`. Đây là đầu ra bắt buộc của Phase 1. |
| **I1** | **Đóng** | Dòng **45, 48, 68, 185, 194, 304** đặt transfer đúng trong `cnn_bigru_weights_strict`, ghi `plantcity` chiếm `96,30%` phần field BS, `0` ảnh field BS mới tạo gradient, và yêu cầu báo recall/FP theo miền, gồm `rachin`. |
| **I2** | **Chuyển pha thực thi hợp lệ** | Dòng **75, 195, 282** ghi đúng `45+14 → 35,43%`, `47+15 → 34,88%` và khoảng thiếu YLC `+26/+66` TP. Audit dùng số ảnh còn lại sau QA. Nhánh cho phép `≤36%` là mức nới so với `≤35%` và phải ghi rõ nhánh thực dùng trong báo cáo. |
| **I3** | **Đóng** | Dòng **87, 155, 296** yêu cầu TP/FP/FN theo nguồn, recall theo 8 FAQ, số nhóm cạnh số ảnh và F1 khi lần lượt bỏ từng nguồn. Đủ để nhận ra một nguồn kéo F1 tổng qua `0,55`. |
| **I4** | **Chưa đóng** | Dòng **95–101, 258, 282** sửa đúng các số tiếp xúc và vùng mù SM. Còn một lỗi ở phép khóa: đẳng thức **tập** cho phép lặp một dòng đã có mà vẫn PASS. Điều đó phá cam kết “0 thêm/0 bớt dòng” và có thể đổi trọng số sampler. Cần so đa tập hoặc chứng minh khóa duy nhất rồi so tập và số dòng. |
| **I5** | **Chưa đóng** | Dòng **140–144, 246, 249** mô tả đúng mức độc lập và có đủ trường staging. Nhưng dòng **262** kiểm giao của cả tuple `(pathogen_taxon, host_taxon, obs_id, session_group)`. Hai ảnh cùng phiên nhưng khác `obs_id` có tuple khác nhau và vẫn PASS. Cùng taxon nhưng khác phiên cũng vậy. |
| **I6** | **Chuyển pha thực thi hợp lệ** | Dòng **149, 156–158, 250, 260** ghi đúng ngoại lệ `bapari:nazirpur`, blind-triage cả 227 ảnh theo nguyên `group`, giữ burst/SIFT, yêu cầu báo có/không có `bapari`, và ghi rõ calib BS non-lab chỉ còn 7 ảnh `plantdoc`. |
| **I7** | **Chưa đóng** | Dòng **179, 326** khóa recipe và quy định nhãn cho vòng chỉnh sau holdout. Nhưng dòng **297** chạy 5 tập trên Colab, rồi dòng **304** yêu cầu chạy lại đủ 7 tập cục bộ. Chưa quy định tái sử dụng 5 kết quả đã khóa. Chính dòng **34, 46** cũng cho thấy kết quả v4 trên các tập này đã ảnh hưởng lựa chọn cặp phạt. |
| **I8** | **Chuyển pha thực thi hợp lệ** | Dòng **182–186, 257, 275, 282** đặt kiểm split trước và audit sampler sau hook, nêu đủ 5 vị trí kiểm cap, partial map, global `None`, thiếu capacity, lớp một miền và tổng share sau merge. |
| **I9** | **Chuyển pha thực thi hợp lệ** | Dòng **198–206, 276** ghi đúng ý nghĩa kỳ vọng của `0,12`, gradient qua softmax 9 lớp, phép trừ CE, bảo toàn đóng góp trong `batch_mean` và `ValueError` khi trộn vector với `concat_mean`. |
| **I10** | **Chuyển pha thực thi hợp lệ** | Dòng **209–211, 277, 295, 304** phân biệt số lần thử `73,11 → 47,85/ep` với số lần đổi nền thật. Có test qua dataset/pool, callable eval một đối số, RNG mặc định, cooldown và phép đo `HLT→YLC`. |
| **I11** | **Đóng** | Dòng **82, 213–216, 278** cố định EB non-lab ở `log-only` trên mẫu dương, giữ 3 guardrail lõi, đăng ký metric và đặt trần riêng `test.rar EB fp≤18`. |
| **I12** | **Chưa đóng** | Dòng **161, 221, 296, 327** chốt đúng một checkpoint, cấm thử lại trên calib, giữ hai ngưỡng và phân biệt hai nguyên nhân HOLD. Nhưng dòng **262** cho manifest PASS với `≥500` âm và `≥300` hard, trong khi dòng **296** mặc định báo `537/346`. Chưa bảo đảm mẫu số và bốn bucket trong báo cáo khớp manifest đã chạy. |
| **M1** | **Đóng** | Dòng **44, 86, 173** phân biệt accuracy với mF1, ghi hòa `ylcv_clean=11/15` và ghi đúng UAE mF1 v4 `60,16%` thấp hơn v3 `64,11%`. |

### Phát hiện ảnh hưởng quyết định

**Ba CRITICAL còn mở là C1, C3 và C5.** Với C1, JSON v4 xác nhận lát clean thật có `support=19, tp=14`, còn khóa mang tên `field_spider_mites_L_19` chứa `n=34, raw_correct=29`. Trước Pilot, evaluator phải đọc đúng hai lát, từ chối sai `N`, cho `14` PASS và `13` FAIL ở lát clean, đồng thời cho `18` PASS và `19` FAIL ở trần EB FP. Cần áp cùng nguyên tắc cho các sàn còn lại. [JSON lát clean](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json:481) · [Khóa đặt sai tên và EB FP](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json:501)

Với C3, phải so **tập ID duy nhất thực sự xử lý thành công** với danh sách tham chiếu đã ghim cho từng corpus, đồng thời đối soát các ứng viên đi vào từng bước quét. Đây chính là điểm yếu của screener v4: bộ đếm SIFT lấy độ dài danh sách query dự kiến. Với C5, tổng 30 epoch và tổng ba epoch đầu trong bản sửa đều đúng. Phần chưa chứng minh là thời gian còn lại **sau** Pilot, khi trainer đã bật EMA và còn phải ghi checkpoint, mirror Drive. [Bộ đếm screener v4](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/screen_v4_dedup.py:605) · [History L4](C:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/history.json:60) · [Điểm dừng đồng hồ epoch](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:3100) · [Bước mirror](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:3161)

**Bốn IMPORTANT còn mở là I4, I5, I7 và I12.** Với I5, cần kiểm riêng `obs_id`, `session_group` và taxon dùng để chia từng slug. Với I7, khóa một bộ kết quả gồm 5 tập Colab và 2 tập local. Nếu chạy lại để đối soát, dùng cùng SHA và ghi đó là lần tái lập. Bảy tập này đo hồi quy trên benchmark đã tham gia thiết kế recipe. Với I12, hoặc khóa đúng `191+346=537` và từng bucket, hoặc ghi mẫu số thực từ manifest vào registration rồi dùng chính số đó suốt báo cáo. [Quy tắc chia iNat](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:142) · [Gate manifest](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:258)

**Một CRITICAL mới nằm ở thứ tự phát hành.** Dòng **23** yêu cầu người dùng phê duyệt trước khi thay production. Dòng **305** lại cho “tự động promote vào `ai/artifacts/`” theo năm điều kiện, trong khi E2E và trình ký nằm ở dòng **306**. Rủi ro xuất hiện khi nhánh mở rộng đạt `promotion_eligible=true`. Task 5 Step 2 chỉ nên ghi kết quả xét duyệt. Việc thay bundle production phải đứng sau E2E thành công và phê duyệt tường minh. `HOLD` phải kết thúc trước các bước cần bundle `OK`. [Ràng buộc production](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:23) · [Thứ tự Task 5](C:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-12-01-g2-leaf-v4-1-colab-training.md:305)

### Cổng trước Full Train L4

1. **Trước khi khóa manifest:** đối soát đúng ID của 3.793 mục và các ứng viên, kiểm bội số dòng bốn lớp khóa, kiểm độc lập iNat theo từng khóa, chốt mẫu số calib. Xuất baseline calibration v4 theo đường phát hành. Nhánh 31 BS giữ `promotion_eligible=false`.
2. **Trước Pilot:** audit sampler trên manifest cuối, đối chiếu tổng trọng số **theo lớp và miền** với báo cáo. Chạy evaluator trên JSON v4 và test CPU từ registration thật qua notebook, checkpoint, resume và `OK/HOLD`. Khóa quy trình đánh giá 5+2 tập và thứ tự E2E, phê duyệt, phát hành.
3. **Sau Pilot ep 3:** chỉ resume đúng `last.pt` khi **CU đã dùng + CU dự báo cho ep 4–30 + calibration/eval/parity ≤ 7,00**. Dự báo cần dùng mốc lịch sử **276,915 s/ep** cho phần ep 4–30, điều chỉnh theo tốc độ v4.1 và chi phí ghi/mirror đo được. Vượt trần hoặc thiếu phép đo thì dừng tại Pilot.

Vòng này chỉ thẩm định tài liệu và đối chiếu bằng chứng v4. Chưa chạy test v4.1, Pilot, parity hay E2E. **Phán quyết cho phép bắt đầu Phase 1–2; quyền mở Full Train phụ thuộc ba cổng trên.**
