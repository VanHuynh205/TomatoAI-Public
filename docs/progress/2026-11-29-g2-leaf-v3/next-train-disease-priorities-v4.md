# Ghi Chú Ưu Tiên Huấn Luyện Tiếp Theo (G2-Leaf v4) & Danh Mục Giữ Lại

Tài liệu này chốt lại các nhóm bệnh mà model lá hiện nhận diện chưa tốt sau đợt đánh giá Phase 4 `g2-leaf-v3-20261129`, các điểm tiến bộ cần bảo toàn của `G2_v3_B_recipe` (`384 px`), và danh mục model, dữ liệu, tệp bất biến phải giữ lại cho vòng train lá v4 cùng kế hoạch train quả `g2-fruit-v3`.

- **Quyết định Phase 4 v3:** `HOLD_KEEP_V2` (`G2_v3_A_cont` và `G2_v3_B_recipe` cùng đạt `3/10` cổng Promotion Gate; `ai/artifacts/` giữ nguyên model gốc).
- **Nguồn số liệu:** [colab-eval-report-v3.md](colab-eval-report-v3.md) · [all-models-benchmark-v3.json](all-models-benchmark-v3.json) · [2026-11-29-g2-v3-review-gate.json](../../verification/2026-11-29-g2-v3-review-gate.json) · [next-train-disease-priorities.md](../2026-11-28-g2-leaf-v2/next-train-disease-priorities.md).

---

## 1. Bốn bệnh model đang nhận diện yếu (ưu tiên cho đợt train v4)

| Ưu tiên | Lớp bệnh | Số liệu yếu ghi nhận trên `G2_v3_B_recipe` (`384 px`) | Kiểu nhầm chính & nguyên nhân | Hướng xử lý cho v4 |
| --- | --- | --- | --- | --- |
| **#1 (Rất cao)** | **`bacterial_spot`** (Đốm vi khuẩn) | Yếu xuyên suốt cả nền đơn (`57.9%`; `taiwan` nền đơn `25.0%`) lẫn thực địa (`46.5%`): `test.rar` `5/19` (`26.3%`), `slif` `0/21` (`0.0%`), nhà kính UAE `36/96` (`37.5%`), `val_select` `f1_nonlab_bs = 0.2029` | Trên UAE, `44/96` ảnh bị kéo sang `spider_mites`; trên `taiwan` nền đơn, `25` ảnh nhầm sang `septoria_leaf_spot`. Thiếu ảnh `bacterial_spot` chụp thực địa đã kiểm nhãn, trong khi `wur_spidermite_v1` + aug mạnh kéo đốm nhỏ về phía nhện đỏ | Bổ sung nguồn `bacterial_spot` thực địa đã duyệt nhãn (rà tiếp mẫu `bugwood_p1_bs`, `plantwild_v2_bs` trong `.scratch/g2-leaf-v3-research/` và nguồn mới), giảm trọng số/tỷ lệ `wur_spidermite_v1` để chặn kéo `BS -> spider_mites` |
| **#2 (Cao)** | **`late_blight`** (Mốc sương) | Yếu thứ hai ở cả nền đơn (`60.5%`; `plantdisease` tụt `26/91 = 28.6%`) lẫn thực địa (`50.5%`; `legacy` thực địa `38/116 = 32.8%`); `test.rar` `8/13` (`61.5%`) | Trên `plantdisease` nhầm `32` ca sang `early_blight` và `20` ca sang `bacterial_spot`; trên `legacy` thực địa nhầm `49` ca sang `early_blight` | Bổ sung ảnh mốc sương rõ vết cháy loang sũng nước/mốc trắng viền lá ở cả nền đơn ngoài PlantVillage lẫn ngoài vườn; tăng pha cooldown nền sạch và hạ `bg_composite_prob` (`0.25–0.35`) để không lệch phân phối nền đơn |
| **#3 (Cao)** | **`septoria_leaf_spot`** (Đốm lá Septoria) | Thấp nhất trên `test.rar` thẻ `L` ở `G2_v3_B_recipe`: `7/28` (`25.0%`), giảm so với `G2_v2_full` (`11/28 = 39.3%`) và `G2` v1 (`14/28 = 50.0%`), dù `ghana_ccmt` đạt `268/295` (`90.8%`) | Dữ liệu thực địa hiện bám quá sát đặc trưng nguồn `ghana_ccmt`; rời nguồn đó là độ nhạy tụt mạnh | Bổ sung ảnh đốm lá Septoria thực địa đa nguồn/đa thiết bị (đốm tròn nhỏ tâm xám tro viền sẫm), giảm phụ thuộc riêng vào `ghana_ccmt` |
| **#4 (Trung bình - Cao)** | **`yellow_leaf_curl`** (Xoăn vàng lá) | Thấp nhất trên tổng hợp thực địa (`1.7%`, `4/238`) do bộ `rachin` trong `legacy` chỉ đạt `1/234` (`0.4%`); `test.rar` mới có `4` ảnh (`3/4 = 75.0%`) | `rachin` chụp toàn tán và nhiễu nhãn: `142` ca bị đoán thành `bacterial_spot`, `58` ca thành `early_blight`. Thiếu nghiêm trọng ảnh thực địa sạch cho cả train lẫn holdout | Thu thập thêm ảnh lá xoăn vàng thực địa chụp rõ lá (không chụp tán xa hàng loạt) cho cả tập train và một lát cắt holdout sạch ngoài `rachin` |

### Bảng tổng hợp đầy đủ 8 lớp bệnh trên `G2_v3_B_recipe` (`384 px`, theo miền ảnh)

| Lớp bệnh | Nền đơn tổng hợp (PV + `plantdisease` + `taiwan` nền đơn + `test.rar` nền đơn) | Thực địa + nhà kính tổng hợp (`legacy` field + `plantdoc` + `external` field + `slif` + `test.rar` vườn + UAE) | Trạng thái cho v4 |
| --- | ---: | ---: | --- |
| **`bacterial_spot`** | `57.9%` (`99/171`) | `46.5%` (`125/269`, gồm UAE `36/96`) | Ưu tiên **#1** |
| **`late_blight`** | `60.5%` (`130/215`) | `50.5%` (`92/182`) | Ưu tiên **#2** |
| **`septoria_leaf_spot`** | `98.7%` (`74/75`) | `85.0%` (`278/327`, nhưng `test.rar` tụt còn `7/28 = 25.0%`) | Ưu tiên **#3** |
| **`yellow_leaf_curl`** | `98.7%` (`74/75`) | `1.7%` (`4/238`, `rachin` `1/234`, `test.rar` `3/4`) | Ưu tiên **#4** |
| **`early_blight`** | `78.7%` (`59/75`) | `60.2%` (`343/570`, `legacy` field `317/531`, UAE `5/11`, `test.rar` `16/22`) | Theo dõi sát (dễ nhầm chéo `late_blight` / `bacterial_spot`) |
| **`healthy`** | `74.4%` (`238/320`, `plantdisease` tụt `79/119 = 66.4%`) | `59.5%` (`369/620`, `tom2024` `57/77 = 74.0%`, UAE `75/104 = 72.1%`) | Chặn hồi quy nền sạch (`plantdisease`) và nâng `tom2024 >= 83%` |
| **`leaf_mold`** | `98.7%` (`74/75`) | `74.3%` (`26/35`, `test.rar` `25/33`) | Giữ ổn định, bổ sung thêm holdout vườn |
| **`spider_mites`** | `100.0%` (`90/90`) | `84.2%` (`16/19` `test.rar` vườn) | Bảo toàn tiến bộ, giảm kéo nhầm từ `bacterial_spot` |

---

## 2. Điểm tiến bộ cần bảo toàn & hồi quy cần khắc phục ở v4

### Điểm tiến bộ của `G2_v3_B_recipe` (`384 px`) phải giữ được khi train tiếp

- **`spider_mites` ngoài vườn:** tăng từ `0/19` (`0.0%`) ở toàn bộ model cũ lên **`16/19` (`84.2%`)**, giữ nguyên **`100%`** trên nền đơn PlantVillage.
- **Thực địa tổng quát `external` field:** đạt **`79.14%`** (`+12.23 pp` so với `G2_v2_full` `66.91%`, vượt cả `DINOv2 v1 280` `76.98%`).
- **`test.rar` thẻ `L` chưa phơi nhiễm (`136` ảnh):** đạt **`63.97%`** (`+15.44 pp` so với `G2_v2_full` `48.53%`); lát cắt sạch chưa phơi nhiễm (`121` ảnh) đạt `59.50%` vs `42.15%`.
- **Nhà kính unseen UAE 2026 (`new_unseen_holdout`):** macro-F1 3 lớp tăng lên **`0.6411`** (`+12.30 pp` so với `0.5181` của `G2_v2_full`).
- **Giảm lỗi báo nhầm lá khỏe thành xoăn vàng trên `tom2024`:** `HLT -> YLC` giảm từ `12/77` xuống `3/77`.

### Điểm hồi quy phải chặn khi chuyển sang v4

1. **Hồi quy trên nền đơn mới `plantdisease` (`50.00%` vs `64.29%`, `-14.29 pp`):** `36/119` ảnh `healthy` nền đơn bị đẩy sang `bacterial_spot` và `32/91` ảnh `late_blight` nhầm sang `early_blight`. Cần tăng tỷ lệ cooldown nền sạch và hạ `bg_composite_prob` về khoảng `0.25–0.35`.
2. **Hồi quy chặn OOS trên `test.rar` (`73.21%` = `41/56` vs `85.71%` = `48/56` ở `G2_v2_full`):** ngưỡng hiệu chuẩn hạ từ `0.9609` xuống `0.8229` giúp mở rộng coverage nhưng lọt thêm ảnh quả/ghép/cận nhện. Cần bổ sung ảnh quả, thân, ảnh ghép và cận nhện không lá vào tập âm `val_calib` để giữ `rar_OOS >= 85%` ngay tại vùng ngưỡng `0.80–0.85`.
3. **Hồi quy `septoria_leaf_spot` trên `test.rar` (`7/28` vs `11/28` của `G2_v2_full`):** theo dõi riêng recall lớp này ở mọi thí nghiệm cân bằng lại trọng số `bacterial_spot` và `spider_mites`.

---

## 3. Danh mục tài sản ĐÁNH DẤU GIỮ để train thêm (tránh xóa nhầm)

### A. Ba model lá được giữ nguyên trọng số (`KEEP_REUSE`)

| Model | Vai trò | Đường dẫn trên đĩa | SHA-256 `model.safetensors` |
| --- | --- | --- | --- |
| **G2 gốc dự án** (`288 px`) | Model phát hành hiện tại của app (`ai/artifacts/`) | `ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/` | `85e0450a49a95f77e640a9e1ff63d8d9dc4befb5fe8bcd8674caa16d316a1a9e` |
| **`G2_v3_B_recipe`** (`384 px`) | Ứng viên v3 mạnh nhất về thực địa & nhện đỏ (`16/19`), mốc đối chiếu và khởi tạo cho v4 | `.scratch/g2-leaf-v3-20261129/colab_results/extracted/train/G2_v3_B_recipe/` | `a81ae45766799502c79e83f3d78ea8f92820fc70282bb64c070f053038114c0c` |
| **`G2_v2_full`** (`288 px`) | Mốc đối chứng v2 (`HOLD_KEEP_V2`), mạnh trên nền đơn (`plantdisease 64.29%`) và chặn OOS (`85.71%`) | `.scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_full/` | `6ad532e6b4eaba992a436dbd92e5288c725be8ad05a96f5c4982146cdb279572` |

*Các model lá cũ đã gỡ trọng số (`G2_v3_A_cont`, `G2_v2_base`, cùng `DINOv2 v1 280`, `G1`, `G3` từ đợt 29/11) vẫn giữ đầy đủ kết quả test, predictions CSV, metrics JSON, `history.json`, `calibration.json` và `train.log` để so sánh sau này.*

### B. Dữ liệu, manifest & nguồn train lá cần giữ cho v4 (`KEEP_REUSE` / `KEEP_EVIDENCE`)

- **Nguồn và pool v3:** `.scratch/g2-leaf-v3-20261129/{raw/**,sources/**,bg_pool/**,manifests/**,hash_screen_v4/**,hash_screen_v4_full/**,bundle/{g2-leaf-v3-data.zip,g2-leaf-v3-holdout.zip,g2-leaf-v3-code.zip,bundle-hashes.json,parts/manifest-parts.json}}`.
- **Nguồn và holdout v2:** `.scratch/g2-leaf-v2-20261128/{sources/**,manifests/**,bundle/**}` (chứa `plantdisease_holdout` 210 ảnh và các nguồn lõi v2).
- **Kho mẫu nghiên cứu nguồn ứng viên:** `.scratch/g2-leaf-v3-research/**` (gồm mẫu `bugwood_p1_bs`, `plantwild_v2_bs` dùng trực tiếp cho bài toán `bacterial_spot` v4).
- **Holdout & nguồn lõi lịch sử:** `infra/derived/{dinov3-colab-v1,dinov3-colab-v2,dinov2-next-test-v1,dinov3-field-v1,dinov2-external-v1,dinov2-field-v1,dinov2-field-v2}/**`, `.scratch/cnn-bigru-20261118/{manifests,colab-bundle,results/cnn-bigru-test-results.zip}`, `.scratch/g2-leaf-audit-20261128/**`, `.scratch/g2-leaf-candidate-audit/g2-dedup/**`, `.scratch/plantdoc-clean-v1/**`, `.scratch/plantdoc-diagnosis/**`.
- **Kết quả test đối chứng giữ lại:** toàn bộ `docs/progress/**`, `.scratch/g2-leaf-v3-20261129/colab_results/{g2-leaf-v3-test-results.zip,extracted/test/**}`, `.scratch/g2-leaf-v2-20261128/colab-results/{g2-leaf-v2-test-results.zip,extracted/test/**,extracted/verification-summary.json}`.

### C. Tài sản cần giữ cho kế hoạch train quả `g2-fruit-v3` (`docs/superpowers/plans/2026-11-26-g2-fruit-v3-train.md`)

- **Bundle chính thức v3:** `.scratch/g2-fruit-v3/bundle-final/{g2-fruit-data.zip,g2-fruit-test.zip,bundle-hashes.json}` (`KEEP_REUSE`; đã kiểm chứng lại bằng `docs/progress/2026-11-25-g2-fruit-v3/verify_v3.py` -> `OK: all v3 assertions passed`).
- **Bundle đo provisional & cache embedding:** `.scratch/g2-fruit-v3/bundle/**` (`KEEP_EVIDENCE`, tham chiếu bởi `verify_v3.py --provisional-bundle` ở Task 2 Step 4) và `.scratch/g2-fruit-v3/regroup-embeddings.pt` (`KEEP_REUSE`, mất ~50 phút CPU để tạo lại).
- **Raw nguồn quả & config v3:** `.scratch/g2-fruit/raw/**`, `.scratch/g2-fruit/tfdd-orig-check/**`, `.scratch/g2-fruit-v2/raw/**`, `infra/data/fruit-v3/**`.
- **Phụ thuộc v2 chờ hoàn tất upload Drive Task 3:** `.scratch/g2-fruit-v2/colab-results/train/F0/model/**` (model embedding cho `ai/fruit_regroup.py`), `.scratch/g2-fruit-v2/colab-results/g2-fruit-train-results.zip` và `g2-fruit-test-results.zip` (đối chiếu SHA ở Task 3 Step 2 trước khi dọn Drive), cùng toàn bộ kết quả test v1/v2.

### D. Ba nhóm tệp bất biến (`IMMUTABLE` — cấm sửa/xóa)

1. `C:\Users\admin\Downloads\test.rar` — SHA-256 `fe86e9ef230ec3842d47d4fc6cb9e757fa50c5a2737365614310f2e40e2086e2`
2. `docs/verification/2026-11-28-g2-review-gate.json` — SHA-256 `17f42609f8ef6c6fd192e981a5546d3493f2c278f3f345f5e60e1279b0430da7`
3. `.scratch/g2-leaf-audit-20261128/hash_screen_v3/` (`images.csv`, `pairs.csv`, `summary.json`)
