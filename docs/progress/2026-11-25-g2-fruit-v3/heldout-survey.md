# Khảo sát nguồn test giữ riêng cho G2-Fruit v3 (Task 8 Step 1)

Ngày: 26/11/2026. Người khảo sát: Claude, dùng tìm kiếm web và đọc trang dataset. Chưa tải bộ nào về.

## Tiêu chí nhận

Theo plan v3, Task 8 Step 1:

- License cho phép dùng để đánh giá và ghi công (CC BY, CC0 hoặc tương đương). License "© tác giả" hoặc không ghi thì loại.
- Ảnh thật của quả cà chua, không phải ảnh ghép, ảnh stock có watermark hay ảnh thu từ trang web khác.
- Nhãn bệnh theo từng lớp do chủ bộ dữ liệu gán.
- Khác tác giả, khác DOI và không phải bản sao của nguồn v1–v3.
- Có ảnh gốc chưa tăng cường, hoặc tách được ảnh gốc.

Lớp đích (`infra/data/fruit-v2/classes.json`): `fruit_blossom_end_rot`, `fruit_early_blight`, `fruit_healthy`, `fruit_late_blight`, `fruit_mold`, `fruit_sunburn`, `fruit_target_spot`, `not_tomato_fruit`.

## Kết quả

Không bộ nào đạt đủ tiêu chí cho một lớp bệnh. Chỉ có ảnh quả lành của Mendeley `xc94xbg239` là đạt có điều kiện.

| Bộ dữ liệu | Lớp quả liên quan | Quyết định | Lý do |
| --- | --- | --- | --- |
| TFDD, Mendeley `ktfnhjspjn` | nhiều lớp | loại | đã dùng (`tfdd_v3`) |
| Tomato Leaf and Fruit Disease, Mendeley `9jxvtgh325` | healthy, target spot | loại | cùng tác giả và 3.500 ảnh gốc với `leaf_fruit_swtt5wy2pr` |
| Multiclass Tomato Pathologies, Mendeley `xc94xbg239` (CC BY 4.0) | healthy | đạt có điều kiện cho healthy | quả chỉ chia Healthy/Infected; Healthy Fruit 1.025 ảnh dùng được nếu là ảnh thật và không trùng ảnh train |
| Tomato–Chilli–Papaya, Mendeley `m4mj2tjfj` v2 (CC BY 4.0) | — | loại | cà chua chỉ có nhãn "Disease Tomato" chung; khoảng 12% ảnh lấy từ internet |
| Tomato Disease Dataset, Mendeley `c2x8rynybg` (CC BY-NC 4.0) | mold | loại | đã dùng (`yongbo_liu_v1`) |
| Kaggle `profnourasemary/tomato-dataset` | nhiều lớp | loại | license "Contents © Original Authors" |
| Kaggle `razwansultan/tomato-disease-dataset-both-leaf-and-fruit` (MIT do người đăng gán) | anthracnose, blight, blossom, healthy, mold, spot… | loại | không ghi nguồn ảnh hay tác giả; bộ lớp trùng với `roboflow_tfdd9`, nhiều khả năng cùng ảnh |
| Roboflow `college-cvzq3/tomato-diseases-44okk` (550 ảnh) | — | loại | phân loại đa nhãn cho cả cây (lá và quả chung một nhãn), không có nhãn theo quả |
| Roboflow `tomato-disease-detection-fcgsf/tomato-fruit-disease-detection` v3 (1.902 ảnh gốc) | BER, healthy | loại | ảnh bìa mang logo UF/IFAS và tên tác giả, tức ảnh thu từ trang khác; trang chỉ ghi "Open Source", không có license gốc |
| Roboflow `datasetsnbu/disease-tomato-detectionv2` (1.650 ảnh gốc) | BER, healthy, sunscald | loại | ảnh bìa là ảnh stock có chữ quảng cáo; license gốc không rõ |
| Ultralytics `reham-elgmmal/tomato-blossom-end-rot` (1.908 ảnh) | BER | loại | trang không ghi license, lớp hay nguồn ảnh |
| SLIF-Tomato, Kaggle `romiyalgeorge/slif-tomato-dataset` | — | loại | chỉ có lá |

Đã tìm nhưng không thấy bộ ảnh quả: Hugging Face (các kết quả đều là ảnh lá hoặc QA), Zenodo, Figshare, IEEE DataPort. Chưa kiểm chi tiết: bộ phân đoạn bệnh "in-the-wild" trên PMC (`PMC12891534`); bộ này có thể chứa ảnh quả cà chua.

Hai bộ Roboflow `fcgsf` và `datasetsnbu` có lớp phù hợp nhưng gom ảnh từ internet, giống `roboflow_ripeness_rotten`. Có thể dùng làm test nếu adjudicate từng ảnh và loại ảnh có watermark như Task 6. Cách này vẫn trái tiêu chí "ảnh không thu từ trang khác", và ảnh internet dễ trùng với `roboflow_tfdd9` / `roboflow_ripeness_rotten`. Chỉ dùng khi người dùng chấp nhận rủi ro license.

## Số nhóm sau adjudication theo nguồn

Ước lượng từ cột `group` của bundle v2, sau khi bỏ `exclude` + `uncertain` của Task 6:

| Lớp | Nhóm theo nguồn |
| --- | --- |
| BER | `roboflow_1501_v2` 702, `tom2024` 92, `roboflow_tfdd9` 62, `tfdd_v3` 3 |
| early blight | `roboflow_1501_v2` 515, `tom2024` 5 |
| healthy | `roboflow_1501_v2` 1404, `tom2024` 467, `leaf_fruit_swtt5wy2pr` 248, `roboflow_tfdd9` 131, `tfdd_v3` 17 |
| late blight | `roboflow_tfdd9` 62, `tom2024` 55, `tfdd_v3` 8 |
| mold | `roboflow_ripeness_rotten` 107, `roboflow_tfdd9` 49, `yongbo_liu_v1` 11, `tfdd_v3` 5 |
| sunburn | `tom2024` 33 |
| target spot | `leaf_fruit_swtt5wy2pr` 450 |

## Phương án cho Task 8 Step 2 (người dùng chọn)

1. **Giữ riêng toàn bộ `tom2024` làm test.** Đây là ảnh vườn có nhãn theo lớp. Test có BER 92, healthy 467, late blight 55 nhóm. Sunburn chỉ có ở `tom2024`, nên lớp này mất dữ liệu train và phải chuyển deferred. Early blight chỉ có 5 nhóm, nên vẫn report-only. Train mất phần lớn ảnh vườn.
2. **Giữ riêng một phần nhóm của `tom2024`**, phần còn lại vẫn train. Giữ được sunburn, nhưng test cùng nguồn với train nên đo kém hơn khả năng tổng quát sang nguồn mới.
3. **Dùng Roboflow `fcgsf` / `datasetsnbu` làm test** sau khi adjudicate từng ảnh, kèm `xc94xbg239` cho healthy. Có ảnh BER, healthy, sunscald từ nguồn mới, nhưng chấp nhận rủi ro license và trùng ảnh internet.

Với cả ba phương án, early blight trên quả không có test đủ 10 nhóm từ nguồn ngoài 1501. Lớp này sẽ là report-only và `domain_confounded`.

**Quyết định (26/11/2026): phương án 2.** Test v3 là 30% số nhóm quả vật lý của `tom2024` trong từng lớp (`test_fraction: 0.3`). Chi tiết cài đặt ở plan v3, Task 8. Vì test cùng nguồn với train, kết quả test v3 không đo được khả năng tổng quát sang nguồn ảnh mới; báo cáo train v3 phải ghi điều này.
