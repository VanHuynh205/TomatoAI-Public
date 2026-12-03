# Báo cáo Task 7: G2-Fruit v2

Ngày chạy: 25/11/2026. Run: `g2-fruit-v2`. Kết luận: **không promote F2**.

## Lineage và bằng chứng

| Mục | Giá trị |
| --- | --- |
| `registration.json` | `docs/progress/2026-11-24-g2-fruit-v2/registration.json` |
| `manifest.csv` | `7941c7a9983b6e09a3394dfa7b306ee053368396c6d8d3d03df0ce13c8deadfb` |
| `g2-fruit-data.zip` | `a7fc8276c80fd908e97bb2481e6e07fec1e329aafa7fbf897632205efcac645a` |
| `g2-fruit-test.zip` | `2fc0ebb5ad92f958a0712bdf55d5b2d535c30b42f010a852313ffd2db06e35b5` |
| `g2-fruit-code.zip` | `642535f5181b9e09a5015a8520e46fb87fa597cfacd81db8a90623d021c1f573` |
| `g2-fruit-train-results.zip` | `56b7e2e2994ba95b9d168e0ec99e2ffa48e40df162b63bd0dfef88d8c56f4832` (234821130 byte) |
| `g2-fruit-test-results.zip` | `a62c69ea7d67e79d07f6b0cd7bcabe2e2bb47b23ba75e8e77cd22877375ba0fa` (15543217 byte) |
| F0 frozen lock | `1bab8313a3f9d3056784230e45d2bbe75c57bb1aa4c67b260494717f5979b7d9` |
| F2 frozen lock | `827852c789ff1ea947bc9a3064e85f540e2d823d6bf79189503356872ede07fe` |
| Root frozen lock trong test ZIP | `33342fc47d6b82a23e08fb3c3b068e09f71b9f975d735155f7a6872d4f991395` |

Phase 1 đã được khóa trước holdout. Validator `validate_cnn_gru_export(..., require_trained=True, class_ids=None)` pass cho F0 và F2; mỗi model có 8 lớp, ảnh 288, `artifact_kind=trained`.

F0 dùng epoch 11/raw, threshold `0.979112211532496`. F2 dùng epoch 17/EMA, threshold `0.9661893141328359`; guardrail calibration pass.

## Test v2

Test ZIP có 4.840 dòng. Kiểm tra SHA từng dòng trong Colab đã chạy; local kiểm tra lại prediction CSV giữ nguyên sáu trường định danh đầu vào, metrics khớp hàm `fruit_metrics`, và ZIP không chứa symlink.

| Chỉ số | F0 | F2 |
| --- | ---: | ---: |
| `macro_f1_fruit` | 0.566770 | 0.536574 |
| `macro_group_recall_fruit` | 0.535466 | 0.558126 |
| `coverage_in_domain` | 0.588097 | 0.589381 |
| `accuracy_accepted_in_domain` | 0.803422 | 0.767526 |
| false accept lá cà chua | 0/141 | 0/141 |
| false accept `g2_nonleaf_neg` báo cáo | 0/28 | 0/28 |

### Theo lớp

Các giá trị `recall` là recall sau threshold. Gate dùng `group_recall`.

| Lớp | Nhóm test | Recall F0 | Group recall F0 | Recall F2 | Group recall F2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fruit_blossom_end_rot` | 827 | 0.590273 | 0.652114 | 0.520986 | 0.587321 |
| `fruit_early_blight` | 633 | 0.000666 | 0.000790 | 0.000666 | 0.000790 |
| `fruit_healthy` | 1,404 | 0.816789 | 0.822407 | 0.818121 | 0.822473 |
| `fruit_late_blight` | 18 | 0.259259 | 0.339506 | 0.296296 | 0.444444 |
| `fruit_mold` | 18 | 0.150000 | 0.148148 | 0.233333 | 0.251852 |
| `fruit_sunburn` | 5 | 0.833333 | 0.800000 | 0.833333 | 0.800000 |
| `fruit_target_spot` | 68 | 0.973333 | 0.985294 | 1.000000 | 1.000000 |

`fruit_early_blight` có group recall F2 thấp nhất (`0.000790`). Ba lớp khác cũng dưới `0.60`: blossom-end rot, late blight và mold. Coverage của cả hai mô hình dưới ngưỡng `0.70`.

## Parity CPU Windows

| Model | `max_abs_logit_diff` |
| --- | ---: |
| F0 | `4.053e-06` |
| F2 | `3.815e-06` |

Cả hai dưới `1e-4`.

## Gate v2

Ngưỡng đã chốt trước eval, theo `_bmad-output/initiative-g2-fruit/tickets/epic-fruit-model/epic-fruit-model.md`:

| Điều kiện | Kết quả | Trạng thái |
| --- | --- | --- |
| F2 macro-F1 `>=` F0 | `0.536574 < 0.566770` | Trượt |
| Group recall 7 lớp `>= 0.60` | F2: blossom `0.587321`, early `0.000790`, healthy `0.822473`, late `0.444444`, mold `0.251852`, sunburn `0.800000`, target spot `1.000000` | Trượt |
| Lá cà chua false accept `<= 0.10` | `0/141 = 0.000` | Đạt |
| Coverage in-domain `>= 0.70` | `0.589381` | Trượt |

Quyết định: **không promote**. Không chép F2 vào `ai/artifacts/`, không đổi bundle mặc định và không viết model card production. Giữ bundle smoke hiện tại cho app test. Giữ toàn bộ ZIP kết quả trong `.scratch/g2-fruit-v2/colab-results/` với nhãn `KEEP_EVIDENCE`.

## Ghi chú phục hồi checkpoint

Phiên trước mất best F2 epoch 13/EMA. Kiểm tra `last.pt` cho thấy bản còn trên Drive thực tế là epoch 11, best epoch 10/raw; cặp `last.pt` + `best-epoch-10-raw.pt` khớp SHA và được resume hợp lệ từ epoch 12. F0 được bỏ qua bằng frozen lock. Không dùng lại checkpoint epoch 14 thiếu best file.
