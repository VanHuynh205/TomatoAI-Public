# Báo cáo T7: G2-quả trên Colab T4 (run `g2-fruit-v1`)

Ngày chạy: 24/11/2026. Kết luận: **không promote**. F2 trượt điều kiện 2 của gate (recall từng lớp quả `>= 0.60`).

## Lineage

| Mục | Giá trị |
| --- | --- |
| registration.json | `fc27fe90ac9db6169dfb28308fd4d6bc52c7555717a8ea69e3e91c763d372814` |
| manifest.csv | `ff16670b061bb232f13f476df464cba48c7e098661a6c51718a088e75f901a6e` |
| g2-fruit-data.zip | `0e205c9281d7e799ed86aa7b9f62a66d6c0f7867f6a27ff3afde6598c4f04211` |
| g2-fruit-test.zip | `6b4d07b00a0f3d37bfeb061ff2b8a5fac551dbd98fc62f3cfc75d8463ebb20b9` |
| g2-fruit-code.zip | `9aac3149f402825f12a2e6f92c47f92c221081560733b3fde6564e3cbb5d2934` |
| g2-fruit-train-results.zip | `abc3b86999652a9ca69c36c93d2d1261c0ec5e85b7b0b79c75ac2a5a4f9a3667` (234824457 byte) |
| g2-fruit-test-results.zip | `fb85eedd507976f995a6169714035ec3e1230466417ce0301872b268fb66efdb` (14144899 byte) |
| frozen-model.json (F0) | `3f4b406d7a3f2c078092ad32398266db88884905b6cb6b146d4102b83daba1ea` |
| frozen-model.json (F2) | `7f2505abfdc6d0ba863f9ecc3a17c665d502dbe482064fd73fc0554cc89bb3a2` |

Môi trường: Tesla T4, Python 3.13.16, torch 2.14.1+cu130, Pillow 13.0.0. Hai zip kết quả lưu ở `.scratch/g2-fruit/colab-results/` với nhãn `KEEP_EVIDENCE`.

Bundle F0 và F2 được khóa trước khi mở test. SHA từng tệp khớp `frozen-model.json`. `validate_cnn_gru_export(require_trained=True, class_ids=None)` pass cho cả hai: 8 lớp, ảnh 288.

## Val (val_select, val_calib)

| | F0 (GAP) | F2 (Axial-BiGRU) |
| --- | --- | --- |
| Epoch chọn | 8, raw | 13, ema |
| Temperature | 0.9026 | 0.9023 |
| Threshold | 0.9389 | 0.9548 |
| Coverage in-domain val_calib (216 ảnh) | 0.852 | 0.852 |
| Lọt lớp âm val_calib (72 ảnh) | 0.000 | 0.000 |

## Test (626 dòng)

| Chỉ số | F0 | F2 |
| --- | --- | --- |
| macro_f1_fruit | 0.6688 | 0.7182 |
| coverage_in_domain | 0.7685 | 0.8276 |
| Accuracy trên ảnh được nhận | 0.9744 | 0.9643 |
| Lọt `not_tomato_fruit`, phần lá cà chua | 0/201 | 0/201 |
| Lọt `not_tomato_fruit`, nguồn khác (chỉ báo cáo) | 0/19 | 0/19 |

### Theo lớp

Recall là recall sau ngưỡng: dự đoán đúng lớp và được nhận. Top-1 thô là recall khi bỏ ngưỡng.

| Lớp | Support | Recall F0 | Recall F2 | Top-1 thô F2 | F1 F2 |
| --- | --- | --- | --- | --- | --- |
| fruit_blossom_end_rot | 52 | 0.404 | 0.750 | 0.827 | 0.848 |
| fruit_early_blight | 18 | 0.556 | **0.500** | 0.556 | 0.667 |
| fruit_healthy | 176 | 0.824 | 0.835 | 0.983 | 0.905 |
| fruit_late_blight | 22 | 0.227 | **0.227** | 0.955 | 0.286 |
| fruit_mold | 15 | 0.333 | **0.467** | 0.800 | 0.609 |
| fruit_sunburn | 7 | 0.571 | **0.571** | 0.714 | 0.727 |
| fruit_target_spot | 116 | 0.983 | 0.974 | 1.000 | 0.987 |

### Theo nguồn (lớp quả)

| Nguồn | Dòng | Coverage F0 | Acc. nhận F0 | Coverage F2 | Acc. nhận F2 |
| --- | --- | --- | --- | --- | --- |
| leaf_fruit_swtt5wy2pr | 186 | 0.978 | 0.978 | 0.946 | 0.946 |
| tom2024 | 124 | 0.782 | 0.782 | 0.879 | 0.871 |
| tfdd_v3 | 89 | 0.315 | 0.225 | 0.494 | 0.371 |
| yongbo_liu_v1 | 7 | 0.714 | 0.714 | 1.000 | 1.000 |

Mọi nguồn lớp âm (`leaf_fruit_a4_neg` 70, `rachin` 82, `plantvillage` 33, `ghana_ccmt` 16, `plantdoc_other_leaves` 13, `openimages_hands` 3, `soilclass` 3) có tỷ lệ lọt 0.0 ở cả hai mô hình.

## Parity CPU Windows

`fruit_colab.py parity` trên CPU Windows: `max_abs_logit_diff` là 6.199e-06 cho F0 và 5.245e-06 cho F2. Cả hai dưới ngưỡng 1e-4.

## Gate (chốt 24/11/2026, trước khi mở test)

| Điều kiện | F2 | Kết quả |
| --- | --- | --- |
| 1. macro_f1_fruit F2 `>=` F0 | 0.7182 `>=` 0.6688 | Đạt |
| 2. Recall từng lớp quả `>= 0.60` | early_blight 0.500, late_blight 0.227, mold 0.467, sunburn 0.571 | **Trượt** |
| 3. Lọt lá cà chua `<= 0.10` | 0/201 = 0.000 | Đạt |
| 4. coverage_in_domain `>= 0.70` | 0.8276 | Đạt |

Ngưỡng của gate giữ nguyên sau khi chạy eval.

## Quyết định

Không promote G2-quả `g2-fruit-v1`. Không tạo `ai/artifacts/g2-fruit-v1-f2/`, không viết `MODEL_CARD-fruit.md`. Phần đóng gói R7 dừng lại. App tiếp tục dùng bundle smoke từ T6 cho test.

## Nhận xét để thử lại (chưa làm)

- `fruit_late_blight` đạt top-1 thô 0.955 nhưng recall sau ngưỡng chỉ 0.227, precision 0.385. Lỗi tập trung ở `tfdd_v3`: 14/15 ảnh late_blight của nguồn này bị ngưỡng 0.9548 loại (`uncertain`), và 8 ảnh early_blight của nguồn này được nhận nhầm là late_blight. Accuracy trên ảnh được nhận của `tfdd_v3` chỉ 0.371.
- Bốn lớp trượt có support test nhỏ: 7 đến 22 ảnh. Mỗi ảnh đổi recall từ 4.5 đến 14 điểm phần trăm.
- F2 tốt hơn F0 ở macro-F1 (+0.049) và coverage (+0.059). Cả hai không nhận nhầm ảnh lớp âm nào.
- Lần train sau cần run_id mới và gate chốt lại trước khi mở test. Không đánh giá lại `g2-fruit-test.zip` với mô hình đã chỉnh theo số liệu test này.
