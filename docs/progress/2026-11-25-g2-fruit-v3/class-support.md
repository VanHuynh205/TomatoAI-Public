# Số nhóm theo lớp, G2-Fruit v3

Đếm component từ hai manifest của [bundle chính thức](../../../.scratch/g2-fruit-v3/bundle-final/bundle-hashes.json). Một component là các nhóm nối nhau qua group, SHA gốc/SHA crop hoặc đường dẫn. Lớp dương chỉ lấy test từ tom2024; âm bản đếm mọi nguồn test. Một component có thể thuộc nhiều nguồn hoặc domain, nên tổng theo nguồn/domain có thể lớn hơn số component duy nhất.

Sunburn chỉ xuất hiện trong [bundle đo](../../../.scratch/g2-fruit-v3/bundle/bundle-hashes.json): 16 nhóm train/val và 7 test, tất cả thuộc tom2024/field. Lớp này không có mặt trong bundle chính thức. Các lớp report-only vẫn được train nhưng không dùng làm cổng promote hoặc công bố accuracy trên UI. Test và train cùng nguồn tom2024; kết quả không đo khả năng chuyển nguồn.

| `class_id` | trainval | test | quyết định | cờ |
| --- | ---: | ---: | --- | --- |
| `fruit_blossom_end_rot` | 700 | 20 | active | domain_confounded |
| `fruit_early_blight` | 513 | 2 | report-only | domain_confounded |
| `fruit_healthy` | 1652 | 129 | active | — |
| `fruit_late_blight` | 91 | 11 | active | — |
| `fruit_mold` | 175 | 0 | report-only | domain_confounded |
| `fruit_sunburn` | 16 | 7 | deferred | provisional |
| `fruit_target_spot` | 443 | 0 | report-only | single_source, domain_confounded |
| `not_tomato_fruit` | 387 | 68 | active | domain_confounded |

## Nhóm theo nguồn

| Lớp | Nguồn | Train/val | Test |
| --- | --- | ---: | ---: |
| fruit_blossom_end_rot | roboflow_1501_v2 | 588 | 0 |
| fruit_blossom_end_rot | roboflow_tfdd9 | 62 | 0 |
| fruit_blossom_end_rot | tfdd_v3 | 3 | 0 |
| fruit_blossom_end_rot | tom2024 | 47 | 20 |
| fruit_early_blight | roboflow_1501_v2 | 510 | 0 |
| fruit_early_blight | tom2024 | 3 | 2 |
| fruit_healthy | leaf_fruit_swtt5wy2pr | 238 | 0 |
| fruit_healthy | roboflow_1501_v2 | 980 | 0 |
| fruit_healthy | roboflow_tfdd9 | 131 | 0 |
| fruit_healthy | tfdd_v3 | 17 | 0 |
| fruit_healthy | tom2024 | 300 | 129 |
| fruit_late_blight | roboflow_tfdd9 | 62 | 0 |
| fruit_late_blight | tfdd_v3 | 8 | 0 |
| fruit_late_blight | tom2024 | 25 | 11 |
| fruit_mold | roboflow_ripeness_rotten | 115 | 0 |
| fruit_mold | roboflow_tfdd9 | 49 | 0 |
| fruit_mold | tfdd_v3 | 5 | 0 |
| fruit_mold | yongbo_liu_v1 | 11 | 0 |
| fruit_target_spot | leaf_fruit_swtt5wy2pr | 443 | 0 |
| not_tomato_fruit | g2_leaf_neg | 180 | 23 |
| not_tomato_fruit | g2_nonleaf_neg | 69 | 20 |
| not_tomato_fruit | leaf_fruit_a4_neg | 138 | 25 |

## Domain của nhóm train/val

| Lớp | Domain | Nhóm | Tỷ lệ |
| --- | --- | ---: | ---: |
| fruit_blossom_end_rot | field | 50 | 7.14% |
| fruit_blossom_end_rot | other | 650 | 92.86% |
| fruit_early_blight | field | 3 | 0.58% |
| fruit_early_blight | other | 510 | 99.42% |
| fruit_healthy | field | 317 | 19.19% |
| fruit_healthy | other | 1349 | 81.66% |
| fruit_late_blight | field | 33 | 36.26% |
| fruit_late_blight | other | 62 | 68.13% |
| fruit_mold | controlled | 11 | 6.29% |
| fruit_mold | field | 5 | 2.86% |
| fruit_mold | other | 162 | 92.57% |
| fruit_target_spot | other | 443 | 100.00% |
| not_tomato_fruit | other | 387 | 100.00% |
