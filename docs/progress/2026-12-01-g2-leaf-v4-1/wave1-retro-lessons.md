# Hậu Kiểm Lịch Sử G2-Leaf (v1 → v4), Blocklist Dữ Liệu & Đề Xuất Kỹ Thuật Cho v4.1

- **Đợt làm việc:** Đợt 1A (`retro-historian`) — Chuẩn bị cho `G2-Leaf v4.1` (`2026-12-01`)
- **Mục tiêu:** Đối chiếu có dẫn chứng toàn bộ kế hoạch, dữ liệu, nhật ký huấn luyện, cổng kiểm định và kết quả đánh giá từ v1 → v4; khóa danh sách Blocklist chống rò rỉ/trùng lặp cho Đợt 2; và đề xuất hướng kỹ thuật khả thi kéo các bệnh `<= 50%` lên `>= 65–70%` trong khung **1 model 9 lớp**, giữ data-locked cho 4 lớp mạnh (`spider_mites`, `leaf_mold`, `healthy`, `late_blight`).
- **Trạng thái production hiện tại (`ai/artifacts/`):** Giữ nguyên `G2` v1 (`cnn-bigru-20261118-g2-convnext_tiny_axial_bigru`, `288 px`). Ba thế hệ `G2_v2_full`, `G2_v3_B_recipe` và `G2_v4_B_fresh384` (ep30 EMA) đều đang ở trạng thái bảo toàn `HOLD` / `EXPLORATORY_HOLD` (xem [model-registry-and-state-v4.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/model-registry-and-state-v4.md)).

---

## 1. Đối Chiếu Tiến Hóa v1 → v2 → v3 → v4

### 1.1. Kiến trúc, Dữ liệu & Công thức Huấn luyện

Tất cả 4 thế hệ `G2` đều dùng cùng lõi kiến trúc **`ConvNeXt-Tiny` (`convnext_tiny_22k_1k_384.pth`, MIT) + `Cascaded 2D Axial-BiGRU` (`proj_dim=512`, `hidden_dim=256`) + `Gated Spatial Attention` (head `FP32`)**, 9 lớp (`8` nhãn cà chua + `not_tomato_leaf`), xuất đúng 3 tệp `CNN_GRU_FILES` (`model.safetensors = 123.453.100 B` / `117,7 MiB <= 256 MB`), suy luận 2-view horizontal-flip TTA FP32, parity CPU/GPU `< 1e-5`.

| Hạng mục | v1 (`G2`, `2026-11-18`) | v2 (`G2_v2_full`, `2026-11-28`) | v3 (`G2_v3_B_recipe`, `2026-11-29`) | v4 (`G2_v4_B_fresh384`, `2026-11-30`) |
| --- | --- | --- | --- | --- |
| **Kế hoạch / Đăng ký** | [2026-11-18-cnn-bigru-colab-training.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-11-18-cnn-bigru-colab-training.md) | [registration-v2.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-28-g2-leaf-v2/registration-v2.json) | [registration-v3.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/registration-v3.json) | [registration-v4.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/registration-v4.json) |
| **Độ phân giải / Lưới `F4`** | `288 px` (`9×9`) | `288 px` (`9×9`) | **`384 px` (`12×12`)** *(A_cont: `288 px`)* | **`384 px` (`12×12`)** |
| **Độ trễ CPU 2-view TTA** | `169,5 ms` *(đo 288 px)* | `197,52 ms` (median) | `314,35 ms` (p95 `432,65 ms`) | `346,73 ms` (p95 `603,40 ms`) |
| **Quy mô dữ liệu (`train / val_sel / val_cal`)** | `6.762 / 1.422 / 1.527` (`9.711`) | `13.206 / 2.192 / 2.004` (`17.402`) | `13.703 / 1.383 / 1.249` (`16.335`) | `14.658 / 1.506 / 1.501` (`17.665`) |
| **Thay đổi dữ liệu chính** | Lõi đa nguồn `dinov3-colab-v2` (`bapari` tách sang `val_*`, `hossain` khóa `train`) | Thêm `fieldplant_v11`, `wur_spidermite_v1`, `sheikh_v1`, **`tlid_v2`** (`5.069` cutout xám) | **Bỏ 100% `tlid_v2`**; thêm `scidb_multimodal_2026` (`230` BS), `barak_valley`, A2 (`iNat`/`Wiki`/`burusa`), khóa `bapari` ngoài `train`; thêm holdout UAE (`211`) | Khóa 4 lớp mạnh; thực nạp sau dedup: `hossain_v1` (`154` LB + `386` YLC; staging `161/394`), `bapari` YLC (`227` `val_*`: `114` `val_select` + `113` `val_calib`; staging `242`), `potatomato` (`22` LB; staging `37`), `lb_inat/wiki` (`7` + `3` = `10`; staging `8+4=12`), `sls_inat_ccbync` (`21`), **`510` Hard OOS** (`374` train + `136` `val_calib`); thêm `ylcv_clean_holdout` (`15`) |
| **Lịch train (`ep / stage1 / cooldown`)** | `18 / 3 / 3` (`4.800` mẫu/ep, `2.700` steps) | `36 / 3 / 6` (`7.200` mẫu/ep, `8.100` steps) | `30 / 2 / 4` (`7.200` mẫu/ep, `6.750` steps) | `30 / 2 / 6` (`5.760` mẫu/ep, `5.400` steps) |
| **Augmentation & MixStyle** | `v1` chuẩn; tắt MixStyle trên ResNet, bật nhẹ trên ConvNeXt | `v2`; MixStyle `p=0,35, α=0,10` | `v3_field`; **`bg_composite=0,55`**, `cutmix=0,20`, MixStyle cross-domain `p=0,45, α=0,15` | `v3_field`; **`bg_composite=0,25`**, `cutmix=0,10`, MixStyle cross-domain `p=0,35, α=0,12` *(tắt sạch ở 6 ep cooldown)* |
| **Sampler & `delta` (`prior_matched_ce`)** | `caps`: fld `1,4`/oth `1,5`/ctrl `0,85`/neg `1,05`; `delta` lệch SM `-0,69` / YLC `-0,46` | Như v1 (`samples=7.200`) | Thêm bucket `greenhouse` (`cap=0,55`, `max_share=0,43`), `max_class_ratio=1,10`, `max_source_share=0,50`; **`delta` lệch SM `-0,33` / YLC `-0,35`** | `caps`: fld `1,6`/gh `0,45`/oth `1,5`/ctrl `1,15`/neg `1,05`; `max_gh=0,35`; `domain_shares={0,60/0,12/0,18/0,10}`; **`max(|delta|) = 0,0000` cả 9 lớp** |
| **`hard_pairs` & `weight`** | Không có | Không có | `6` cặp (`LB↔EB, BS↔SLS, EB↔BS`) @ `0,08` | Giữ nguyên `6` cặp `v3_B` @ `0,08` *(tránh loãng `.mean()`)* |
| **Chọn checkpoint & Guardrail** | `best_ep=15 (raw)`; `guardrail_passed=true` | `best_ep=25 (ema)`; `guardrail_passed=false` (`prec_bs=0,059`) | `best_ep=22 (raw)` *(chưa cooldown!)*; `guardrail_passed=false` (`f1_bs=0,2029`) | `select_cooldown_only=true` -> **`HOLD`** (`f1_bs=0,0 < 0,55`); chẩn đoán trên `ep30 EMA` |
| **Hiệu chuẩn (`T / th / scope`)** | `T=1,2840 / th=0,7854` (`all_in_domain`, cov `0,85`) | `T=0,9516 / th=0,9609` (`all_in_domain`, cov `0,85`) | `T=1,0264 / th=0,8229` (`nonlab_in_domain`, cov `0,75`, `nonlab/ctrl=0,85/0,15`) | `T=1,4411 / th=0,7506` (`nonlab_in_domain`, cov `0,80`, `min_neg_rej=0,96`, `tau_neg=0,4316`, `Fraction` exact) |
| **Trạng thái Cổng** | `PRODUCTION_ACTIVE` (`ai/artifacts/`) | `HOLD_KEEP_V2` | `HOLD_KEEP_V2` (`3/10` Promotion Gate) | `EXPLORATORY_HOLD` (`v4-core`, `promotion_eligible=false`) |

### 1.2. Kết Quả Đối Chiếu Trên Đủ 7 Tập Holdout

Nguồn số liệu: [all-models-comparison.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-28-g2-leaf-v2/all-models-comparison.md), [colab-eval-report-v3.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/colab-eval-report-v3.md), [diag-ep30-ema-report.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-report.md), [v4-1-improvement-backlog.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/v4-1-improvement-backlog.md), [model-registry-and-state-v4.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/model-registry-and-state-v4.md).

| Tập Holdout / Lát cắt | `G2` v1 (`288`) | `G2_v2_base` (`288`) | `G2_v2_full` (`288`) | `G2_v3_A_cont` (`288`) | `G2_v3_B_recipe` (`384`) | **`G2_v4_B` ep30 EMA (`384`)** | Xu hướng v3 → v4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`legacy` (`2.647`)** All Acc / mF1 | `60,71%` / `0,6580` | `58,97%` / `0,6508` | `69,13%` / `0,7206` | `68,94%` / — | `67,55%` / `0,7129` | **`72,16%` / `0,7497`** | **`+4,61 / +3,68 pp`** |
| **`legacy` Field (`1.730`)** Acc / NegRej (`296`) | `42,37%` / `96,96%` | `39,48%` / `98,65%` | `55,26%` / `97,30%` | `55,14%` / `96,28%` | `53,76%` / `95,95%` | **`61,21%`** / `94,59%` | **`+7,45 pp`** / `-1,36 pp` |
| **`external` (`460`)** All Acc / mF1 | `59,78%` / `0,6416` | `63,04%` / `0,7087` | `64,57%` / `0,7116` | `60,00%` / — | `65,65%` / `0,7041` | **`70,65%` / `0,7450`** | **`+5,00 / +4,09 pp`** |
| **`external` Field (`139`)** Acc / NegRej (`70`) | `55,40%` / `98,57%` | `52,52%` / `100%` | `66,91%` / `100%` | `65,47%` / `100%` | **`79,14%`** / `100%` | **`79,14%`** / `100%` | `0,00 pp` (giữ đỉnh) |
| **`plantdisease` (`210`)** All / HLT (`119`) / LB (`91`) | `38,10%` / — / — | `23,33%` / `26,1%` / — | `64,29%` / **`89,92%`** / `30,77%` | `65,24%` / **`93,28%`** / `28,57%` | `50,00%` / `66,39%` / `28,57%` | **`67,62%`** / `75,63%` / **`57,14%`** | **`+17,62 / +9,24 / +28,57 pp`** |
| **`test.rar` Tag `L` (`173`)** Acc / mF1 | `56,65%` / `0,5678` | `52,02%` / `0,5495` | `57,80%` / `0,5989` | `65,32%` / — | `66,47%` / `0,6750` | **`69,94%` / `0,7057`** | **`+3,47 / +3,07 pp`** |
| **`test.rar` Unexposed (`136`) / Clean (`121`)** | — / `50,00%`*(138)* | — / `48,55%`*(138)* | `48,53%` / `42,15%` | `58,09%` / `52,89%` | `63,97%` / `59,50%` | **`66,91%` / `62,81%`** | **`+2,94 / +3,31 pp`** |
| **`test.rar` SpM vườn (`19`) / Tổng SM (`34`)** | `0/19` / `15/34` | `0/19` / `15/34` | `0/19` / `15/34` | `12/19` / `27/34` | **`16/19`** / **`31/34`** | `14/19`* / `29/34` (`85,3%`) | `-5,88 pp` (giữ vùng cao) |
| **`test.rar` OOS (`56`)** Reject / `raw_neg` | `87,50%` / `21/56` | **`92,86%`** / `26/56` | `85,71%` / **`27/56`** | `83,93%` / **`31/56`** | `73,21%` / `14/56` | `78,57%` (`44/56`) / `26/56` | **`+5,36 pp` / `+12` ảnh** |
| **`new_unseen_holdout` UAE (`211`, CI `N/A`)** Acc / 3c-mF1 | `51,66%` / `0,4495` | `50,71%` / `0,5179` | `55,45%` / `0,5181` | `49,29%` / `0,4764` | `54,98%` / **`0,6411`** | **`58,77%`** / `0,6016` | `+3,79` / `-3,95 pp` |
| **`SLIF` (`21` BS thực địa)** Acc | **`38,10%` (`8/21`)** | **`47,62%` (`10/21`)** | `9,52%` (`2/21`) | `0,00%` (`0/21`) | `0,00%` (`0/21`) | `0,00%` (`0/21`) | `0,00 pp` *(sụp đổ)* |
| **`ylcv_clean_holdout` (`15`, mô tả)** Acc | — | — | `73,33%` (`11/15`) | — | `73,33%` (`11/15`) | `73,33%` (`11/15`) | `0,00 pp` (ổn định) |

*\*Ghi chú `spider_mites` trên `test.rar` v4: tổng `29/34` gồm `15/15` PV + `14/19` ảnh vườn (đạt sàn `>= 14/19`).*

### 1.3. Hiện Trạng Recall Từng Lớp Bệnh Ở v4 (Xếp Hạng Các Lát Cắt `< 65%`)

Từ [v4-1-improvement-backlog.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/v4-1-improvement-backlog.md#L118-L130):
- **4 lớp mạnh (đã đạt cao / ổn định, data-locked ở v4.1):**
  - `healthy`: `test.rar 100%`, `tom2024 83,12%` (`+9,09 pp` vs v3), `UAE 89,42%` (`+17,31 pp`), `external 84,15%` (`+18,03 pp`); chỉ còn `plantdisease 75,63%` cần kéo lại `>= 88,2%` bằng recipe/cooldown.
  - `spider_mites`: `legacy PV 98,67%`, `test.rar 85,29%` (`29/34`, vườn `14/19`).
  - `leaf_mold`: `legacy 97,40%`, `test.rar 72,73%` (`24/33`).
  - `late_blight`: tăng bứt phá ở v4 — `test.rar 84,62%` (`11/13`, `+23,08 pp`), `legacy 81,12%` (`+24,49 pp`), `external 76,29%`, `plantdisease 57,14%` (`52/91`, `+28,57 pp` vs v3).
- **Các lát cắt yếu `<= 50%` (và `< 65%`) cần kéo lên `>= 65–70%` ở v4.1:**
  1. **P0 `bacterial_spot`:** `SLIF 0,00%` (`0/21`), `test.rar 21,05%` (`4/19`), `Taiwan 24,55%` (`27/110`), `UAE 27,08%` (`26/96`), `val_select non-lab 0/25` — **lớp duy nhất đi lùi trên mọi tập non-lab ở v4**.
  2. **P1 `yellow_leaf_curl`:** `legacy 43,69%` (`135/309`, đã tăng `+19,42 pp` vs v3; riêng `ylcv_clean` `73,33%` và `test.rar` `3/4`), `val_select non-lab bapari 7/114` (`6,14%`).
  3. **P2 `early_blight`:** `UAE 45,45%` (`5/11`), `legacy 62,09%` (`380/612`); trên `test.rar` recall `77,27%` nhưng **hút `EB fp = 27`** (precision `38,64%`, vượt trần `<= 18`).
  4. **P3 `septoria_leaf_spot`:** `test.rar 46,43%` (`13/28`, tăng `+21,43 pp` vs v3 nhưng `12/28` vẫn bị hút sang `early_blight`).
  5. **P4 `late_blight` (`plantdisease`):** `57,14%` (`52/91`, còn thiếu `7,86–12,86 pp` để đạt `65–70%`, nhưng đã khóa data lớp này -> tối ưu bằng recipe/loss/cooldown).

---

## 2. Những Gì Đã Phát Huy Hiệu Quả Mạnh (Phải Giữ Nguyên Ở v4.1)

1. **Kiến trúc `ConvNeXt-Tiny (22k_1k_384) + Cascaded 2D Axial-BiGRU + GSA` ở `384 px` (khởi tạo sạch):**
   - Lưới đặc trưng `12×12` ở `384 px` + khởi tạo sạch từ `convnext_tiny_22k_1k_384.pth` (không warm-start từ `288 px`) giúp `G2_v3_B_recipe` thắng `G2_v3_A_cont` **`+13,67 pp`** trên `external` field (`79,14%` vs `65,47%`), **`+16,47 pp`** trên `UAE` 3-class mF1 (`0,6411` vs `0,4764`), và kéo `spider_mites` vườn từ `0/19` lên `16/19`. V4 giữ nguyên xương sống này và nâng tổng điểm trên **6/7 tập holdout** lên mức cao nhất lịch sử (`legacy 72,16%`, `external 70,65%`, `plantdisease 67,62%`, `test.rar tag_L 69,94%`, `UAE 58,77%`).
   - Giữ nguyên head bọc `FP32`, `model.safetensors = 123,45 MB <= 256 MB`, 2-view horizontal-flip TTA FP32, parity CPU/GPU `< 1e-5` (`4,77e-7` ở v4), độ trễ CPU trung vị `<= 450 ms`.

2. **Tổ hợp `v3_field` nhẹ hóa (`bg_composite_prob = 0,25`, `cutmix_prob = 0,10`, `MixStyle` cross-domain `p = 0,35, α = 0,12`) + Cooldown 6 epoch sạch với `EMA` (`decay = 0,994`):**
   - Hạ `bg_composite_prob` từ `0,55 → 0,25`, `cutmix` từ `0,20 → 0,10`, tăng cooldown từ `4 → 6` epoch và tắt sạch `bg_composite` / `CutMix` / `MixStyle` trong cooldown đã **đảo ngược hoàn toàn hồi quy nền đơn của v3**: `plantdisease` bật **`+17,62 pp`** (`50,00% → 67,62%`), `plantdisease LB` tăng gấp đôi (`28,57% → 57,14%`), `tom2024 HLT` tăng **`+9,09 pp`** (`74,03% → 83,12%`), `PV EB` tăng **`+13,33 pp`** (`78,67% → 92,00%`), và `legacy field` tăng **`+7,45 pp`** (`53,76% → 61,21%`).

3. **Cân bằng tiên nghiệm hoàn hảo `samples_per_epoch = 5.760` (`max(|delta|) = 0,0000`) + `prior_matched_ce_loss`:**
   - Ở v3 (`7.200` mẫu/ep), `spider_mites` (`delta = -0,3307`) và `yellow_leaf_curl` (`delta = -0,3476`) bị thiếu ngân sách, tạo lợi thế logit sai lệch `+0,4222` khi suy luận. Ở v4 (`5.760` mẫu/ep = `640,0` lượt rút/lớp), `max(|delta|) = 0,0000` trên cả 9 lớp, góp phần giảm lỗi kéo nhầm `UAE BS → SM` từ `44/96` xuống `36/96` và giữ `tom2024 HLT → YLC` ở mức thấp (`5/77`).

4. **Nguồn dữ liệu sạch chọn lọc đã chứng minh hiệu quả ở v3–v4:**
   - `wur_spidermite_v1` (`517` SM `greenhouse`, `train`-only) + `chen_tomato_disease_2025` (`34` SM): giữ vững `spider_mites` vườn ở vùng `84–85%` (vượt xa `0/19` của v1/v2).
   - `hossain_v1` (`154` LB + `386` YLC `controlled` non-PV, `train`-only; staging `161/394`) + `potatomato_2026` (`22` LB; staging `37`) + `lb_inat_group_a` (`7`: `3` train + `4` `val_select`; staging `8`) + `lb_wikimedia_expanded` (`3`: `1` train + `2` `val_select`; staging `4`): tạo bước nhảy `LB` trên cả `plantdisease` (`+28,57 pp`), `test.rar` (`+23,08 pp`) lẫn `legacy` (`+24,49 pp`).
   - `sls_inat_ccbync` (`21` SLS đa vùng): góp phần kéo `SLS` trên `test.rar` từ `25,00% → 46,43%` (`+21,43 pp`).
   - `510` ảnh Hard OOS (`F/S/M/X`, `374` train + `136` `val_calib` độc lập hoàn toàn): phục hồi `test.rar` `raw_neg` từ `14/56` lên `26/56` (`+12` ảnh) và `OOS reject` từ `73,21% → 78,57%`, đạt `100%` trên cả 4 bucket Hard OOS của `val_calib`.

5. **Hiệu chuẩn `Fraction` chính xác + `tau_neg` (`np.nextafter`) + kỷ luật vận hành:**
   - Khóa `threshold_scope = "nonlab_in_domain"`, tính trọng số cân bằng theo nguồn bằng `Fraction` chính xác, kiểm đồng thời `[tau_neg, tau_cov]` và Fail-Closed `INFEASIBLE_BOTH`.
   - Quy trình **Visual QA contact sheet bắt buộc** trước khi nạp (đã chặn `37.354` ảnh ScienceDB `00286`/`00246`, `2.191` ảnh `TomatoPataQA`, `SFLD` cutout trắng), **Pilot `3` epoch** (ép `stage1 = false` ở ep 3 để đo đúng VRAM `~5,66 GiB`), và khóa `phase1-frozen-lock.json` trước khi mở holdout.

---

## 3. Các Sai Lầm / Anti-Pattern Từng Vấp & Bài Học Tránh Lặp Lại

| # | Anti-Pattern / Sai lầm đã vấp | Bằng chứng định lượng & hậu quả | Bài học bắt buộc cho v4.1 |
| --- | --- | --- | --- |
| **1** | **Tăng trọng số lớp `YLC` thô bạo hoặc để `delta` âm** | Ở v2/v3 A (`delta` âm / lệch phân phối), `tom2024 HLT → YLC` nhảy lên `12/77`; ở v3 B (`delta_SM = -0,3307`), lợi thế logit `+0,4222` đẩy `44/96` ảnh BS của UAE sang `SM`. | **Không** buff thô trọng số lớp bệnh. Luôn giữ `max(|delta|) <= 0,05` (lý tưởng `0,0000`) và cải thiện bằng dữ liệu thực địa sạch + biên phân tách. |
| **2** | **Trần `greenhouse` dùng chung bóp nghẹt `scidb` `bacterial_spot`** | Ở v4, hạ chung `sampler_caps.greenhouse = 0,45`, `max_domain_shares.greenhouse = 0,35` và `sampler_domain_shares.greenhouse = 0,12` để kìm `wur` SM (`517` ảnh), nhưng vô tình **bóp luôn `scidb_multimodal` (`230` BS nhà kính sạch duy nhất)** -> BS tụt đồng loạt ở v4 (`Taiwan -7,27 pp`, `UAE -10,42 pp`, `test.rar -5,26 pp`, `legacy -8,25 pp`). | **Tách chính sách trần miền theo lớp** (per-class domain cap/share): giữ trần chặt `greenhouse` cho `spider_mites` (`wur`), nhưng mở trần cao hơn cho `bacterial_spot` (`scidb`). |
| **3** | **Phụ thuộc đơn nguồn trên lớp thực địa (`plantcity`, `ghana_ccmt`)** | Trong train v4: **`98,8%`** (`399/404`) ảnh `field` của `bacterial_spot` đến từ `plantcity`; **`97,8%`** (`935/956`) ảnh `field` của `septoria_leaf_spot` đến từ `ghana_ccmt` (`600`) + `plantcity` (`335`). Rời nguồn là sụp: `SLIF 0/21`, `test.rar BS 4/19`, `val_select SLS plantdoc 5/11`, `bapari 0/12`, `test.rar SLS 13/28`. | Bắt buộc đa dạng hóa nguồn `on_plant` ngoài `plantcity`/`ghana_ccmt` (`>= 4` nguồn độc lập cho BS/SLS) và áp `max_source_share <= 0,35` cho nguồn áp đảo sau khi có nguồn thay thế. |
| **4** | **Thiếu 2 cặp `hard_pairs` `(SLS, EB)` và `(BS, SM)` do sợ loãng `.mean()`** | Vì `prior_matched_ce_loss` lấy `.mean()` trên danh sách cặp, mở từ 6 lên 11 cặp làm loãng `-55,2%` lực phạt cũ -> v4 giữ nguyên 6 cặp v3, bỏ trống `(SLS, EB)` và `(BS, SM)`. Hậu quả: `test.rar EB fp = 27` (`12` từ `SLS`, `9` từ `BS`), `val_select SLS → EB = 13`, và `UAE BS → SM = 36/96`. | Sửa công thức tính phạt cặp khó (tách chuẩn hóa hoặc trọng số riêng từng cặp, không chia đều `.mean()` làm loãng), rồi bổ sung ngay `(SLS, EB)` và `(BS, SM)`. |
| **5** | **`bapari_2025_v1` nhiễu nhãn & chiếm áp đảo trong `val_select` non-lab** | `bapari` chiếm `21/25` (`84%`) BS non-lab và `114/123` (`92,7%`) YLC non-lab trên `val_select`. Ở v4 ep30 EMA, `bapari` đạt `0/21` BS (`8` đoán EB, `7` HLT, `5` LB) và `7/114` (`6,14%`) YLC (`56` đoán HLT, `38` EB), kích hoạt `G2_LEAF_V4_HOLD` dù 6/7 holdout tăng điểm mạnh. | Kiểm định lại nhãn từng ảnh `bapari` BS (`21`) & YLC (`114`) bằng chuyên gia/contact sheet; đồng thời bổ sung nguồn thực địa sạch khác vào `val_select` để **không nguồn nào chiếm `>= 50%`** và `BS val_select >= 40` (`>= 3` nguồn). |
| **6** | **Chọn checkpoint trước cooldown & dùng nền giả `tlid_v2` / `bg_composite` quá nặng** | v2 nạp `5.069` ảnh cutout nền xám `tlid_v2` -> `SLIF` tụt `-38,1 pp` (`47,62% → 9,52%`) và `val_calib` controlled phình `62,8%`. v3 dùng `bg_composite=0,55` + chọn `ep 22 raw` trước cooldown -> `plantdisease` tụt `-14,29 pp`. | Cấm vĩnh viễn ảnh cutout nền xám/trắng giả (`tlid_v2`, `SFLD`); giữ `select_cooldown_only = true` và `bg_composite_prob <= 0,25` (tắt ở cooldown). |
| **7** | **Nạp nguồn chưa Visual QA / rò rỉ bảng băm holdout** | v2 quên nạp `210` ảnh `plantdisease` vào `hash_screen_v3` (phải vá ở `hash_screen_v4`). Nếu không soi contact sheet ở v4 Phase 1, `data.zip` (`00286`), `data_merged.zip` (`00246`) và `TomatoPataQA` đã bơm gần `40.000` ảnh PV/PlantDoc/pre-aug vào train. | Luôn chạy Visual QA 24 ảnh/nguồn + `hash_screen` đủ **7 holdout** (byte SHA-256 + dHash128 8 hướng + SIFT/RANSAC cho nguồn web/Nhóm B) trước khi ghi manifest. |
| **8** | **Lỗi vận hành `HOLD` / bundle / CLI / Drive mirror (v3 & v4 Phase 2)** | v3: `model_version > 64` ký tự crash cuối Nhánh A sau 16 epoch. v4 Phase 2 (Astra R1/R2): `HOLD` để lại `model/` + `frozen-model.json` cũ; `shutil.rmtree(..., ignore_errors=True)` giấu lỗi xóa; CLI `main()` trả exit code `0` khi `HOLD`; `coverage unattainable` crash thay vì ghi `INFEASIBLE_BOTH`; làm tròn float trước `Fraction` gây thiếu `1/62500000000000000`; `_validated_weights` bỏ lọt `Fraction(-1, 10**400)`; `drive_dir` giữ `calibration.json` `HOLD` cũ khi lần sau `OK`; `guardrail_thresholds={}` vô hiệu sàn metric. | Toàn bộ 12 phát hiện R1 + 4 lỗ hổng R2 đã được vá & ghim unit test (`126/126` pass). Ở v4.1, **không** phá các bất biến này: giữ CLI exit code `2` khi `HOLD`, giữ `Fraction` exact, giữ purge bundle fail-loud + sync Drive `OK`/`HOLD`, và luôn chạy đủ bộ `pytest tests/ai/` + CPU smoke test trước khi lên L4. |

---

## 4. Danh Sách Blocklist & Nguồn Đã Dùng Cho Đợt 2

Mục này là danh sách khóa chuẩn để các agent săn dữ liệu Đợt 2 **không làm rò rỉ holdout**, **không tải trùng nguồn đã dùng**, và **không tốn thời gian khảo sát lại nguồn đã loại**.

### 4.1. (a) 7 Tập Holdout Bảo Vệ — TUYỆT ĐỐI CẤM RÒ RỈ

Cấm mọi trùng lặp byte SHA-256, pixel, `dHash128` (8 hướng) và SIFT/RANSAC với bất kỳ ảnh nào thuộc 7 tập sau:

| # | Tên Holdout | Quy mô | Nguồn gốc / DOI / Đường dẫn khóa | Ghi chú cấm rò rỉ |
| --- | --- | ---: | --- | --- |
| 1 | **`test.rar`** *(local-only, IMMUTABLE)* | `229` (`173` thẻ `L`, `56` OOS `F24/X19/M12/S1`) | `C:\Users\admin\Downloads\test.rar` (`SHA-256: fe86e9ef230ec3842d47d4fc6cb9e757fa50c5a2737365614310f2e40e2086e2`); gồm `20` ảnh `sheikh_v1` (`Mendeley_9jxvtgh325`), `15` PV SpM, `PlantDoc`, ảnh web | Đã từng phát hiện rò rỉ từ `bugwood_p1_bs` (`1234099.jpg`), `plantwild_v2_bs` (`google_0014.jpg`), và `20` ảnh `sheikh_v1` (đã loại). |
| 2 | **`SLIF`** *(local-only)* | `21` (`100%` BS thực địa) | `SLIF-Tomato` (`10.34740/kaggle/ds/8911633`, `slif-bacterial-photo-intake.csv`, `t0559..t0618`) | Cấm lấy bất kỳ ảnh cà chua nào từ `SLIF-Tomato`; nếu lấy cây khác (ví dụ cà tím `slif_brinjal`) bắt buộc chạy dHash chéo. |
| 3 | **`external` (`Taiwan` + `TOM2024`)** | `460` (`313` Taiwan + `147` TOM2024) | `Taiwan Tomato`: Mendeley `10.17632/ngdgg79rzb.1` (Ya-Han Chang 2020); `TOM2024`: Mendeley `10.17632/3d4yg89rtr.1` | Cấm nạp nhánh lá `Taiwan` và `TOM2024`. Lưu ý `33` ảnh quả `tom2024` trong v4 chỉ nằm ở `val_calib_only` Hard OOS (không vào `train`). |
| 4 | **`plantdisease`** | `210` (`119` HLT + `91` LB) | `PlantDiseaseSet-Tomato v1`, Zenodo `10.5281/zenodo.24544439` (Antioquia, Colombia) | Đã nạp đủ `210` ảnh vào `hash_screen_v4/v5`. Cấm nạp bất kỳ ảnh nào từ Zenodo `24544439`. |
| 5 | **`new_unseen_holdout` (`UAE`)** | `211` (`104` HLT, `96` BS, `11` EB) | `ad_dataset_uae_2026`, Figshare `10.6084/m9.figshare.31145998.v2` (Muhammad Shafay 2026) | Toàn bộ kho Figshare `31145998` khóa làm unseen holdout nhà kính. |
| 6 | **`ylcv_clean_holdout`** | `15` (cận lá YLCV) | `ylcv_eppo_tylcv0` (`9` ảnh: IDs `10213, 10607, 10609, 10611, 15974, 15975, 5146, 5147, 5149`), `ylcv_digigreen_2026` (`2` ảnh: `00633.jpg, 00744.jpg`), `ylcv_inat_begomovirus` (`4` ảnh: `obs 29766425, 74376904`) | Cấm đưa các ảnh/quan sát này (và cùng `obs_id`) vào `train` hoặc `val_*`. |
| 7 | **`legacy`** | `2.647` | `dinov3-colab-holdout.zip` (`SHA-256` manifest `721ab09d...`): gồm **`rachin`** (`1.367` ảnh, Mendeley `10.17632/jttrv2w27r.2`), lát test `plantvillage` (`600`), `ghana_ccmt` (`345`), `plantdoc` (`21`), `plantdoc_other_leaves` (gồm `P106`), `soilclass`, `openimages_hands`, `imtiaz` (`18`) | **Đặc biệt lưu ý:** Mendeley `10.17632/jttrv2w27r.2` chính là `legacy:rachin` — tuyệt đối không tải lại nhầm làm nguồn mới. |

### 4.2. (b) Mọi Nguồn Đã Nạp Vào Train / Val (v1–v4)

| Nhóm đời | Tên nguồn (`source`) | DOI / URL sơ cấp | Miền & Vai trò hiện tại ở v4 | Mức khai thác |
| --- | --- | --- | --- | --- |
| **Lõi v1–v2** | `plantvillage` | `10.3389/fpls.2016.01419` (`spMohanty`) | `controlled`, 3-way split | Đã khóa tối đa; cấm nạp thêm PV clone. |
| **Lõi v1–v2** | `plantcity` | `10.17632/w8kh2xkspx.2` | `field`, 3-way split (`399` BS, `335` SLS, `282` LB...) | Đã nạp tối đa bản sạch. |
| **Lõi v1–v2** | `ghana_ccmt` | `10.17632/bwh3zbpkpv.1` | `field`, 3-way split (`600` train / `119` val_sel / `130` val_cal SLS) | Đã nạp tối đa; đang quá tải ở SLS. |
| **Lõi v1–v2** | `imtiaz` | `10.17632/bpfd9cns5g.2` | `field`, 3-way split (đã trừ `16` ca rò `legacy`/xung đột) | Đã nạp tối đa bản sạch. |
| **Lõi v1–v2** | `plantdoc` & `plantdoc_other_leaves` | `arXiv:1911.10317` | `web` / `negative` (đã loại `P106` & 2 ảnh BS sai loài) | Đã nạp tối đa. |
| **Lõi v1–v2** | `soilclass` | `10.17632/6mx34nshm4.1` | `negative` (`463`) + `bg_pool` (chỉ phần `train`) | Đã nạp tối đa. |
| **Lõi v1–v2** | `openimages_hands` | Open Images V7 (`/m/0k65p`) | `negative` (`176`) | Đã nạp tối đa. |
| **Lõi v1–v4** | `hossain_v1` | `10.17632/93h9p62kg4.1` | `controlled` non-PV, `train`-only (`376` BS, `4` EB, `1` LM + v4 thực nạp `154` LB, `386` YLC; staging `161/394`) | Đã khai thác hết các lớp yếu. |
| **Lõi v1–v4** | `bapari_2025_v1` | `10.17632/74zvtzx9pr.1` | `field` (Nazirpur), **khóa `0` trong `train`**, chỉ `val_select`/`val_calib` (BS/SLS/HLT + v4 thực nạp `227` YLC: `114` `val_select` + `113` `val_calib`; staging `242`) | Đã khai thác đủ; cần kiểm định lại nhãn BS/YLC. |
| **Nhóm B v1–v4** | `plantseg_v7` | `10.5281/zenodo.17719108` (`CC BY-NC`) | `mixed` (`222` dòng giữ nguyên sau SIFT/RANSAC) | **Cấm mở rộng `334` ảnh dư.** |
| **Nhóm B v1–v4** | `chen_tomato_disease_2025` | `10.5281/zenodo.15868289` | `field/web`, `train`-only (`34` SM, `45` YLCV, LM, EB) | Đã lọc sạch `.rf.` ở v3. |
| **Mở khóa v2–v3** | `fieldplant_v11` | Roboflow v11 / `10.1109/ACCESS.2023.3263042` | `field` (`919` crop sạch gồm `283` LB, `102` YLCV + `bg_pool`) | `1.269` box `Brown Spots` bị cách ly (`keep=false` cho BS). |
| **Mở khóa v2–v3** | `wur_spidermite_v1` | 4TU `2f504942-4d23-462f-a3a9-ded817017bbb` | `greenhouse`, `train`-only (`517` SM + `592` HLT) | **Khóa nguyên `100%` trong `train`.** |
| **Mở khóa v2–v3** | `sheikh_v1` | `10.17632/swtt5wy2pr.1` / `9jxvtgh325.1` | `controlled`, `train`-only (`480` HLT + `492` LB, đã trừ `20` trùng `test.rar`) | Đã khai thác hết phần sạch (loại `2.000` ảnh Leaf Curl/Bushy Stunt/quả). |
| **Mở khóa v3** | `scidb_multimodal_tomato_2026` | `10.57760/sciencedb.j00001.01797` | `greenhouse`, `train`-only (`230` BS, `50` LM, `33` LB) | **Khóa nguyên `100%` trong `train`**; cần mở trần sampler riêng cho BS. |
| **Mở khóa v3** | `barak_valley_tomato_2026` | `10.5281/zenodo.23969986` | `field` (`213` EB, `154` LB, `459` HLT) | Đã nạp đầy đủ. |
| **Mở khóa v3** | Nguồn A2 & Âm tính Wave 3 | `inat_wikimedia_open_p1p2`, `wikimedia_tomato_p3p5`, `inat_pathogens_open`, `inat_solanaceae_neg`, `tomato_greenhouse_burusa`, 16 kho âm tính họ Cà `CC BY 4.0` | `field` / `greenhouse` / `negative` | Đã nạp đầy đủ phần duyệt ở v3. |
| **Mở khóa v4** | Nguồn lớp yếu v4 | `potatomato_2026` (`10.17632/354fsxwccb.1`, `22` LB `web` `train`-only; staging `37`), `lb_inat_group_a` (`7` LB: `3` train + `4` `val_select`; staging `8`), `lb_wikimedia_expanded` (`3` LB: `1` train + `2` `val_select`; staging `4`), `sls_inat_ccbync` (`21` SLS Group B) | `field` / `web` / `controlled` | Đã Visual QA & dedup sạch. |
| **Mở khóa v4** | Hard OOS `510` ảnh (`F/S/M/X`) | `roboflow_1501_v2`, `leaf_fruit_swtt5wy2pr`, `roboflow_tfdd9`, `roboflow_ripeness_rotten` (từ `train` `g2-fruit-v3`), `wikimedia_hard_oos_*`, `inat_hard_oos_*`, `tom2024` quả (`33` `val_calib_only`) | `negative` (`374` `train_only` + `136` `val_calib_only`) | Sạch `100%`; v4.1 cần bổ sung thêm `M` (lá họ Cà bị đốm) & `X` khó hơn. |

### 4.3. (c) Mọi Nguồn Đã Khảo Sát Nhưng Bị Loại (Cấm Mất Công Quét Lại Ở Đợt 2)

| Tên nguồn / Nhóm nguồn | DOI / URL | Lý do loại bỏ đã xác minh |
| --- | --- | --- |
| **`tlid_v2`** | Mendeley / v2 | `5.069` ảnh cắt lá tách nền xám đồng nhất -> gây tụt `SLIF` `-38,1 pp` và lệch `val_calib`. |
| **`scidb_tomato_5_15cm_2025`** (`data.zip`, `10.057` ảnh) | `10.57760/sciencedb.agriculture.00286` | Không có ánh xạ class ID ở bất kỳ nguồn sơ cấp nào; pre-aug Cutout/Gaussian nặng; `cls2` `100%` PV/PlantDoc clone; `cls4` là lớp khóa `healthy` ([qa-scidb-report.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/qa-scidb-report.md)). |
| **`scidb_tomato_yolo_2025`** (`data_merged.zip`, `27.297` ảnh) | `10.57760/sciencedb.agriculture.00246` | `100%` (`7.867/7.867`) file chữ là Roboflow `.rf.` pre-aug; `cls9` BS `24/24` là PV xoay `±10°` góc đen; `cls2/6/8` là PV/PlantDoc remix ([qa-scidb-report.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/qa-scidb-report.md)). |
| **`tomatopataqa_wild`** (`TomatoPataQA.zip`) | `10.17632/9tnkrcpy59.2` | `100%` `test_wild` (`353`) và `test_wild_unknown` (`1.838`) là **PlantDoc remix**; `train/val/test` là remix PV + `hossain_v1` + `sheikh_v1` ([qa-mendeley-report.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/qa-mendeley-report.md)). |
| **`lb_sfld_2026`** (Banu & Hossain 2026) | `10.17632/sd5m3mgvvx.1` | `20/20` ảnh `Original` bị tẩy nền trắng giả (white cutout) và nhét ảnh pre-aug (`_hflip_rotate`, `_shift_2`, `_zoom_0.12`) vào thư mục gốc; `0` BS. |
| **`bugwood_p1_bs`** | `api.bugwood.org` (`sub=9498,56506`) | `0/16` lá trên cây (`75%` đĩa petri/quả/ớt), `16/16` watermark đen, **`1234099.jpg` rò `test.rar`**. |
| **`plantwild_v2_bs`** | `HF uqtwei2/PlantWild` | `CC BY-NC-ND 4.0`, `87,5%` trùng `plantseg_v7`, **`google_0014.jpg` rò `test.rar`**, lẫn quả/collage/watermark. |
| **`BaSPaC`** | `github.com/m-hasheminejad/BaSPaC` | Thiếu file `LICENSE`; `lab/` `100%` PV; `field/` chỉ `34` ảnh độ phân giải cực thấp (`80×107`–`227×227`), lá rời vải đen, thumbnail Google. |
| **`PlantTom`** (Mostafa 2026) | `10.5281/zenodo.22966699` | Remix PV + PlantDoc + Bryan (2023) + FieldPlant + Roboflow pre-aug. |
| **16 kho HF là PV/PlantDoc/CCMT clone** | `InriaXagriscienceFM/crop_disease_classification`, `Rajesh2058k/tomato-leaves-dataset`, `Nhuu/Tomato`, `BuiTu07/tomato-leaf-disease-nckh`, `RatnambarBaghel/crop-disease-balanced-5022`, `yacik/plant_disease_dataset`, `Project-AgML/{Plant_leaf_diseases_dataset_classification, YOLOv8_PlantDisease_classification, tomato_leaf_disease, crop_pest_disease_classification}`, `tmoon-atx/tomato_leaf_small_2000`, `steward768320`, `Rouaaaa`, `milliyin`, `GeorffreyArevalo`, `Thien1402/Tomato-Leaf-YOLO`, `MuzammilMax/PlantDisease_E2_Dataset` | Xác minh file tree/Visual QA: `100%` bản sao PlantVillage `224/256 px`, PlantDoc, `ghana_ccmt`, hoặc Roboflow `.rf.` pre-aug. |
| **`Project-AgML/tomato_leaf_disease_detection`** & `sspinawin/...` | Hugging Face | Reformat của `imtiaz` / thiếu tên lớp (`'0'..'6'`) + nhân bản xoay Roboflow nặng. |
| **`sichuan`** & mirror `Project-AgML/tomato_disease_detection_greenhouse` | `10.17632/c2x8rynybg.1` / HF | Nhãn `viral_leaf` gộp lẫn TYLCV + ToCV; mâu thuẫn `CC BY-NC` bài báo `PMC12553018`. |
| **`HamidAli08/Tomato-Leaf-Disease-Dataset`** / `Malik Pakistan` | `Mendeley 3mbnb82mxd` | `81%` tạp nhiễm PV/PlantDoc và rò rỉ `taiwan_tomato`. |
| **`TRUMO12/navchbot-tomato-leaf-boxes`** | Hugging Face | `annotations/` là PlantDoc; `greenhouse/` không có nhãn bệnh (`tomato_leaf` đơn lớp). |
| **`tfdd_v3`** (trong Hard OOS `g2-fruit-v3`) | Nội bộ v4 | Cận trùng cảnh (`F198` vs `F090`, rổ lưới đỏ) với `roboflow_tfdd9`. |
| **Nguồn sai lớp / nhị phân / không có ảnh lá** | `xc94xbg239.1`, `rnbsw72zb5.1` (nhị phân); `FarmGuard/tomato-variant-a-multiclass` (`0` BS/SLS/YLCV); `Zenodo 15634361` (LB khoai tây) & `19656245` (scan lá khỏe); `Zenodo 14020689/14121500` (code/PDF); `USDA ADC 26046328.v2` (siêu phổ); `lb_inat_group_b` (`82,6%` quả/thân); `sls_wikimedia_new` (watermark Bugwood/thước cam); `sls_gbif_muob` (2 ảnh xấu); `Project-AgML/AgroBench` (3 ảnh/zip lớn); `infra/tomato_vn` (0 BS valid/test, mapping chưa giải quyết) | Không đáp ứng bài toán 9 lớp hoặc ROI quá thấp / sai định dạng. |

*Lưu ý 3 nguồn **chưa loại vĩnh viễn** (đang ở trạng thái treo có điều kiện, Đợt 2 có thể kiểm tra nếu cần): (1) **`agmmu_v1_extension`** (`shreyansh24/AgMMU_85k-images_768px`, `26,6 GB` — chứa `29` ảnh BS + `8` ảnh LB vườn Mỹ độc lập holdout châu Á/Phi, Group B); (2) **`fc45dhlpd_2026`** (`10.17632/ph9g2cfxwm.1`, `4,25 GB` — chưa kiểm ZIP Central Directory do Mendeley 502 trước đó); (3) **`10.17632/z6jp232g5j.1`** (Sifat & Hosen 2025 — chưa kiểm do Mendeley 502).*

---

## 5. Đề Xuất Các Hướng Kỹ Thuật Mới Khả Thi Cho v4.1

Ràng buộc chung: **1 model duy nhất 9 lớp** (`ConvNeXt-Tiny + Axial-BiGRU + GSA`, `384 px`, `<= 256 MB`, giữ nguyên hợp đồng `ai/cnn_gru_inference.py` và 3 tệp export), **data-locked cho 4 lớp mạnh (`spider_mites`, `leaf_mold`, `healthy`, `late_blight`)** (không thêm nguồn `train` mới cho 4 lớp này; giữ nguyên `100%` `wur` `517` SM và `scidb` `230` BS trong `train`).

### 5.1. Sửa Cơ Chế Sampler Theo Lớp (`per-class domain/source caps`) — Xử Lý Điểm Nghẽn #1 (`BS` & `SLS`)

- **Vấn đề v4:** `max_domain_shares.greenhouse = 0,35` và `sampler_domain_shares.greenhouse = 0,12` áp chung cho mọi lớp khiến `scidb_multimodal` (`230` BS nhà kính sạch) bị bóp cùng với `wur` (`517` SM). Tương tự, `ghana_ccmt` (`600` SLS) và `plantcity` (`399` BS) vẫn chiếm áp đảo tỷ trọng `field` nội lớp.
- **Đề xuất v4.1:**
  1. Thêm tham số tùy chọn `per_class_domain_caps` / `per_class_max_source_share` trong `cnn_bigru_weights_strict` (tương thích ngược mặc định `None`, vẫn giữ bất biến `sum(weights) == samples` và `max(|delta|) <= 0,05`):
     - Giữ trần chặt `greenhouse <= 0,35` (`cap = 0,45`) **riêng cho `spider_mites`** (khống chế `wur`).
     - Mở trần `greenhouse` **riêng cho `bacterial_spot`** (`cap = 1,0–1,2`, `max_share = 0,55`) để `scidb_multimodal` (`230` ảnh) không bị khóa trần ở `16,2%` (`103,50` draws/epoch do chạm trần cứng `230 × 0,45`, khởi điểm từ `domain_shares.greenhouse = 0,12`) khi kết hợp nguồn BS thực địa mới.
     - Siết `max_source_share <= 0,35` **riêng cho `septoria_leaf_spot`** (giảm quá khớp phông nền Tây Phi `ghana_ccmt`) và **`bacterial_spot`** (giảm bám nền `plantcity`) ngay khi Đợt 2 bổ sung đủ nguồn mới.

### 5.2. Nâng Cấp `hard_pairs` Không Bị Loãng Gradient — Xử Lý Điểm Nghẽn #2 (`EB fp = 27`) & `UAE BS → SM`

- **Vấn đề v4:** Trong `prior_matched_ce_loss`, phạt `hard_pairs` tính trung bình `.mean()` trên tổng số cặp khiến mở rộng từ 6 lên 11 cặp làm loãng **`-55,2%`** lực phạt mỗi cặp cũ; ngược lại giữ 6 cặp cũ lại bỏ lọt 2 cặp nhầm lớn nhất là **`SLS → EB`** (`12/28` trên `test.rar`, `13` ca trên `val_select`) và **`BS → SM`** (`36/96` trên `UAE`).
- **Đề xuất v4.1:**
  1. Đổi cơ chế tổng hợp phạt cặp khó sang **tổng có trọng số theo từng cặp** (`weighted sum` với trọng số riêng từng cặp `w_pair`, không chia cho `len(hard_pairs)`), hoặc chỉ tính trung bình trên **các cặp thực sự khớp nhãn `target` của từng mẫu trong batch** (`per-sample active pair average`):
     - Khi tính theo từng mẫu có nhãn `y`, mỗi lớp chỉ có `1–3` lớp dễ nhầm tương ứng, nên thêm cặp cho lớp khác **không hề làm loãng** lực phạt của lớp cũ!
  2. Bổ sung 2 cặp trọng tâm kèm trọng số riêng:
     - `("septoria_leaf_spot", "early_blight")` (`w = 0,08`) và `("bacterial_spot", "early_blight")` (`w = 0,08`) — cắt trực tiếp `21/27` ca `EB fp` trên `test.rar` (`12` SLS + `9` BS).
     - `("bacterial_spot", "spider_mites")` (`w = 0,06`, bất đối xứng 1 chiều `BS → SM`, không phạt ngược `SM → BS` để bảo toàn `spider_mites >= 14/19`).
     - Giữ `("late_blight", "early_blight")`, `("early_blight", "late_blight")`, `("bacterial_spot", "septoria_leaf_spot")`, `("septoria_leaf_spot", "bacterial_spot")`.

### 5.3. Lọc Nhiễu `early_blight` & Tái Kiểm Định `val_select` Non-Lab (Gỡ Lỗi `G2_LEAF_V4_HOLD`)

- **Làm sạch `early_blight` `train` (không thuộc 4 lớp data-locked ở v4.1):** Rà và loại các ảnh `early_blight` field mờ, thiếu vòng đồng tâm *Alternaria solani* trong `647` ảnh field để `early_blight` ngừng đóng vai trò "thùng chứa mặc định" cho mọi ảnh đốm lá ngoài vườn; bổ sung theo dõi **`eb_nonlab_precision` / `eb_nonlab_f1`** trên `val_select`.
- **Audit & tái cân bằng `val_select` non-lab:**
  1. Chạy blind-triage lại `21` ảnh BS và `114` ảnh YLC của `bapari_2025_v1` (nơi v4 ep30 đoán `7/21` BS và `56/114` YLC là `healthy`) để loại ảnh lá khỏe/nhầm nhãn làm méo `f1_nonlab_bs`.
  2. Dùng nguồn BS thực địa mới từ Đợt 2 (ưu tiên cả `AgMMU` `29` BS vườn Mỹ nếu trích được sạch) để mở rộng `val_select` non-lab BS lên **`>= 40–45` ảnh từ `>= 3` nguồn độc lập**, không nguồn nào chiếm `>= 50%` (mở khóa lại chế độ `promotion_eligible = true`).

### 5.4. Tăng Độ Nhạy Đặc Trưng Đốm Nhỏ (Lesion-Scale) & Đa Miền Ở `384 px`

- **Giữ `384 px` + tinh chỉnh augmentation đúng hướng thực địa:**
  - Tiếp tục cấm `RandomResizedCrop` `scale < 0,55` và `hue > 0,025`. Bổ sung **JPEG compression (`Q=60..95`, `p=0,25`) + Slight Motion/Gaussian Blur nhẹ (`p=0,15`)** trong pha chính (tắt ở 6 epoch cooldown) để thu hẹp khoảng cách máy ảnh/nén ảnh điện thoại trên `SLIF`, `Taiwan`, `test.rar`.
  - **Giữ nguyên kiến trúc hiện tại cho lần chạy chính v4.1** (theo nguyên tắc tối giản `ponytail`, chỉ thay 1–2 biến có kiểm chứng). Nếu sau khi bổ sung dữ liệu BS/SLS thực địa mà recall đốm nhỏ `1–3 mm` vẫn chạm trần ở `12×12`, mới xét phương án nâng cấp nhỏ ở vòng sau: hợp nhất đặc trưng đa tỷ lệ (`stage3` `24×24` downsampled + `stage4` `12×12`) trước Axial-BiGRU (vẫn giữ `< 256 MB`).

### 5.5. Kéo Hai Ngưỡng Hồi Quy Về Đích (`plantdisease HLT >= 88,2%`, `test.rar OOS >= 85,7%` & `raw_neg >= 28/56`)

1. **Khôi phục `plantdisease healthy` (`75,63% → >= 88,2%`, thiếu `15` ảnh) mà không làm tụt `LB` (`57,14%`):**
   - Hạ nhẹ `bg_composite_prob` từ **`0,25 → 0,15–0,20`** và tăng `sampler_domain_shares.controlled` từ **`0,18 → 0,22`** (điều chỉnh nhẹ `field: 0,58 / gh: 0,12 / ctrl: 0,22 / other: 0,08`, `sum = 1,00`), giữ đủ **6 epoch cooldown** tắt sạch `bg_composite`/`CutMix`/`MixStyle`.
   - Không tăng trọng số lớp bệnh theo kiểu đẩy biên `healthy` lùi lại.
2. **Đưa `test.rar OOS` từ `44/56` (`78,57%`, `raw_neg 26/56`) lên `>= 48/56` (`85,71%`, `raw_neg >= 28/56`):**
   - Trong `val_calib`, hai bucket Hard OOS có `raw_negative_recall` thấp nhất ở v4 là **`M` (`88,89%`)** và **`X` (`93,02%`)** ([v4-1-improvement-backlog.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/v4-1-improvement-backlog.md#L40)).
   - Bổ sung có trọng tâm `150–250` ảnh Hard OOS mới cho đúng hai nhóm khó nhất: **`M`** (lá cây họ Cà bị bệnh đốm — khoai tây, ớt, cà tím bị đốm lá) và **`X`** (cảnh trồng trọt pha trộn thân/quả/đất/côn trùng cận cảnh), chia tách nguồn độc lập vào cả `train` và `val_calib` để `tau_neg` / `tau_cov` phản ánh đúng độ khó thực tế của `test.rar`.
   - Khảo sát thêm (offline trên logits `val_calib`, không cần retrain) xem **Energy / Max-Logit OOS score** kết hợp softmax có nới rộng biên tách `test.rar OOS` mà không giảm coverage non-lab `>= 0,80` hay không; chỉ đưa vào pipeline nếu tương thích sạch với `ai/cnn_gru_inference.py`.

### 5.6. Mục Tiêu Định Lượng Cho Đợt 2 (Thu Thập Dữ Liệu) & Cổng Chốt v4.1

- **Đợt 2 chỉ săn dữ liệu mới cho 3 lớp bệnh yếu + Hard OOS `M/X` (tuyệt đối KHÔNG thêm nguồn `train` cho 4 lớp khóa `spider_mites`, `leaf_mold`, `healthy`, `late_blight`):**
  - **`bacterial_spot` (P0):** `>= 350–500` ảnh `on_plant` ngoài trời/nhà kính từ `>= 4` nguồn độc lập ngoài `plantcity` & `PlantVillage` (kể cả rà `AgMMU` `768px` `29` BS và các nguồn khuyến nông/iNat/Mendeley mới ngoài Blocklist mục 4.3).
  - **`yellow_leaf_curl` (P1):** `>= 200–300` ảnh cận lá thực địa giai đoạn sớm/trung bình (xoăn mép, vàng liên gân, không chụp tán xa kiểu `rachin`) để nâng tỷ lệ non-lab từ `21,3%` lên `>= 45%`.
  - **`septoria_leaf_spot` (P3):** `>= 200–300` ảnh thực địa đa vùng ngoài `ghana_ccmt`/`plantcity` (rõ đốm tròn tâm xám viền nâu đậm).
  - **Hard OOS `M/X`:** `>= 150–250` ảnh sạch (tách nguồn độc lập cho `val_calib`).
- **Mục tiêu chất lượng v4.1:** Đưa mọi lớp bệnh `<= 50%` tiến tới **`>= 65–70%`** (ưu tiên phá băng `SLIF`, `test.rar BS`, `Taiwan BS`, `UAE BS`, `test.rar SLS`, `legacy YLC`), giảm `test.rar EB fp <= 18`, kéo `plantdisease HLT >= 88,2%`, `test.rar OOS >= 48/56` (`raw_neg >= 28/56`), đồng thời **giữ vững 4 lớp khóa** (`test.rar SM >= 14/19`, `LM >= 24/33`, `LB >= 10/13`, `HLT = 20/20`) và đạt `guardrail_passed = true` trong pha cooldown.
