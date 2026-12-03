# Kiểm toán dữ liệu quả cà chua đợt 1 (v1)

Trạng thái hiện tại: `LOCKED` (chốt ngày 22/11/2026). Nhóm đã tải đủ dữ liệu thô về `.scratch/g2-fruit/raw/`, hoàn tất rà soát giấy phép bên trong từng gói, duyệt thủ công ba thư mục mơ hồ của TOM2024, kiểm toán cảnh vật lý bằng SIFT và EXIF, dọn sạch thư mục tạm `DISPOSABLE` và khóa danh sách lớp tại [classes.json](../../../infra/data/fruit-v1/classes.json). Toàn bộ tệp giữ lại và tệp đã xóa trong `.scratch/g2-fruit/` được ghi nhận kèm kích thước và SHA-256 tại [scratch-inventory.csv](scratch-inventory.csv).

## Bốn nguồn dữ liệu đợt 1 và giấy phép

Đợt 1 dùng bốn kho từ Mendeley Data và Hugging Face theo cấu hình tại [sources.json](../../../infra/data/fruit-v1/sources.json). Các nguồn Roboflow nằm ngoài phạm vi đợt 1.

| `source_id` | Tên nguồn và tác giả chính | DOI | Định dạng và miền | Giấy phép xác minh từ gói tải về | Dữ liệu thực lưu trong `.scratch/g2-fruit/raw/` |
| --- | --- | --- | --- | --- | --- |
| `tfdd_v3` | TFDD v3 (Shraboni Biswas Naboni et al.) | `10.17632/ktfnhjspjn.3` | YOLO TXT (`yolo`), `field` | `CC BY 4.0` (`TFDD.zip` `data.yaml` và `TFDD_MetaData.csv`; không có tệp `LICENSE` riêng) | `1,368` tệp (`43,950,836` B): `682` ảnh 640x640 tăng cường 3x + `682` nhãn + `data.yaml`, `README.md`, `summary.csv`, `TFDD_MetaData.csv`. Bản `Raw Data.zip` (`288` ảnh gốc, `282` SHA-256 duy nhất, `377,465,489` B) giữ riêng ở `.scratch/g2-fruit/tfdd-orig-check/` |
| `yongbo_liu_v1` | Tomato Disease Dataset (Yongbo Liu et al.) | `10.17632/c2x8rynybg.1` | Pascal VOC XML (`voc`), `controlled` | `CC BY 4.0` trên Mendeley Data v1 và Hugging Face `README.md` (`license: cc-by-4.0`); bài báo Data in Brief Vol. 63, 112032 (2025) ghi `CC BY-NC 4.0` | `165` tệp (`476,856,943` B): `82` JPEG nhóm GrayMold + `82` XML VOC đã căn theo hướng EXIF (`52` hộp `GrayMold_Fruit` trên `46` SHA-256 duy nhất; bỏ `76` hộp lá) + `README.md` |
| `tom2024` | TOM2024 (Obed Appiah et al.) | `10.17632/3d4yg89rtr.1` | Thư mục (`folder`), `field` | `CC BY 4.0` (Hugging Face `README.md` YAML `license: cc-by-4.0`; Data in Brief Vol. 59, 111357, 2025) | `1,118` tệp (`10,002,171` B): `1,117` JPEG thuộc 5 thư mục quả của `crop_type == 'Tomato'` + `README.md` (lọc bỏ `515` hàng `alternaria-d` của Hành tây) |
| `leaf_fruit_swtt5wy2pr` | Tomato Leaf and Fruit Disease Image Dataset (Foysal Sheikh et al.) | `10.17632/swtt5wy2pr.1` | Thư mục (`folder`), `other` | `CC BY 4.0` (`README.pdf` V2 tháng 05/2026 Mục 8 và `MetaData (Raw Dataset).csv`) | `3,502` tệp (`840,040,035` B): `3,500` PNG RGB 512x512 không tăng cường trên nền giấy trắng A4 (`White (A4 paper)`) thuộc 7 thư mục + `README.pdf` + `MetaData (Raw Dataset).csv` |

Xung đột giấy phép ở nguồn Yongbo Liu (`yongbo_liu_v1`): kho Mendeley Data v1 (`10.17632/c2x8rynybg.1`) và YAML frontmatter trong `README.md` của kho Hugging Face (`Project-AgML/tomato_disease_detection`) đều ghi `CC BY 4.0`, trong khi bài báo Data in Brief mô tả bộ dữ liệu (Vol. 63, 112032, 2025, DOI `10.1016/j.dib.2025.112032`) ghi `CC BY-NC 4.0`. Nhóm giữ nguyên ghi chú xung đột này trong `sources.json` và sẽ ghi lại nguyên văn vào model card quả để người dùng rà soát nếu triển khai thương mại.

Khi phân phối trọng số hoặc tài liệu theo `CC BY 4.0`, hồ sơ ghi công nêu đầy đủ nhóm tác giả đã xác minh ở từng bộ dữ liệu, tên bộ dữ liệu, phiên bản hoặc DOI, liên kết `https://creativecommons.org/licenses/by/4.0/` và các biến đổi dữ liệu đã thực hiện (cắt khung bao, chuẩn hóa EXIF, lọc thư mục, đổi sang mã lớp `fruit_*`, ghép bốn nguồn).

## Ánh xạ lớp cuối cùng và kết quả duyệt TOM2024

| `source_id` | Nhãn hoặc thư mục nguồn | Mã lớp (`class_id`) | Ghi chú cập nhật từ kiểm toán |
| --- | --- | --- | --- |
| `tfdd_v3` | `Blossom_end_rot`, `Early_Blight`, `Healthy`, `Late_Blight`, `Mold` | `fruit_blossom_end_rot`, `fruit_early_blight`, `fruit_healthy`, `fruit_late_blight`, `fruit_mold` | `TFDD.zip` chứa bản tăng cường 3x; `46/49` tên ảnh gốc trong `Mold` là `Gray_Mold*.jpg` |
| `tfdd_v3` | `Anthracnose`, `Cracking`, `Fruitworm` | `fruit_anthracnose`, `fruit_cracking`, `fruit_fruitworm` (đã chuyển sang `deferred`) | Hoãn sang Wave 2 do dưới 30 ảnh gốc hoặc thiếu cảnh vật lý độc lập để chia 4 split |
| `yongbo_liu_v1` | `GrayMold_Fruit` | `fruit_mold` | Gộp từ `fruit_gray_mold` vào `fruit_mold` để tránh trùng nghĩa sinh học và shortcut 100% miền nhà kính |
| `tom2024` | `Healthy Fruit`, `Blossom_end_rot` | `fruit_healthy`, `fruit_blossom_end_rot` | Lọc trực tiếp từ hàng `crop_type == 'Tomato'` |
| `tom2024` | `Sunburn`, `Alternaria`, `Tomato_late_blight` | `fruit_sunburn`, `fruit_early_blight`, `fruit_late_blight` (qua review CSV) | Chỉ nạp ảnh có `decision == 'accept'` trong [tom2024-review.csv](../../../infra/data/fruit-v1/tom2024-review.csv) |
| `leaf_fruit_swtt5wy2pr` | `Healthy Fruits`, `Target Spot Fruits` | `fruit_healthy`, `fruit_target_spot` | Đổi khóa sang tên thư mục số nhiều thực tế trên đĩa; `domain` đặt là `other` (nền giấy A4) |

Tổng hợp duyệt thủ công [tom2024-review.csv](../../../infra/data/fruit-v1/tom2024-review.csv) trên toàn bộ `447` ảnh thuộc ba thư mục mơ hồ của TOM2024 cho kết quả `183` accept và `264` reject:

- `Alternaria` (`fruit_early_blight`): `84` accept (`83` `raw_sha256` duy nhất), `238` reject (chủ yếu lá/thân hoặc cắt quá hẹp).
- `Sunburn` (`fruit_sunburn`): `39` accept (`38` `raw_sha256` duy nhất), `12` reject (cháy sáng/mờ hoặc sai bệnh).
- `Tomato_late_blight` (`fruit_late_blight`): `60` accept (`59` `raw_sha256` duy nhất), `14` reject (lá/thân, ảnh mờ hoặc không có vết bệnh đặc trưng).

## Kết quả chạy `audit` cuối cùng (`.scratch/g2-fruit/audit-counts.md`)

Bảng dưới đây trích nguyên văn đầu ra của lệnh `.venv-dev/Scripts/python.exe -m ai.prepare_fruit audit --sources infra/data/fruit-v1/sources.json --out .scratch/g2-fruit` sau khi gộp `GrayMold_Fruit -> fruit_mold` (SHA-256 tệp: `3e08f14393aa08883fb479996e0db0b8b44d0b475011e566933c372596acacef`):

| class_id | leaf_fruit_swtt5wy2pr | tfdd_v3 | tom2024 | yongbo_liu_v1 | total |
| --- | --- | --- | --- | --- | --- |
| `fruit_anthracnose` | 0 | 61 | 0 | 0 | 61 |
| `fruit_blossom_end_rot` | 0 | 75 | 114 | 0 | 189 |
| `fruit_cracking` | 0 | 85 | 0 | 0 | 85 |
| `fruit_early_blight` | 0 | 49 | 83 | 0 | 132 |
| `fruit_fruitworm` | 0 | 145 | 0 | 0 | 145 |
| `fruit_healthy` | 499 | 61 | 530 | 0 | 1090 |
| `fruit_late_blight` | 0 | 92 | 59 | 0 | 151 |
| `fruit_mold` | 0 | 117 | 0 | 46 | 163 |
| `fruit_sunburn` | 0 | 0 | 38 | 0 | 38 |
| `fruit_target_spot` | 486 | 0 | 0 | 0 | 486 |

Lưu ý: cột `tfdd_v3` trong `audit-counts.md` đếm trên `682` ảnh đã xuất lại và tăng cường 3x từ Roboflow trong `TFDD.zip` (mỗi bản tăng cường có SHA-256 riêng), nên con số hiển thị lớn hơn số ảnh gốc trong `Raw Data.zip`. Để áp dụng đúng quy tắc `>= 30` ảnh gốc và ngăn rò rỉ theo quả/cảnh chụp, nhóm chạy thêm bước kiểm toán cảnh vật lý bằng SIFT và metadata EXIF.

## Kiểm toán cảnh vật lý (SIFT + EXIF) và danh sách lớp đã khóa

`/boost` `DeepInvestigator` đối chiếu `Raw Data.zip` (EXIF `iPhone 13` `DateTimeOriginal`), SIFT keypoint matching và kiểm tra trực quan để gom các góc chụp liên tiếp của cùng một quả vào đúng cảnh vật lý. Kết quả chốt 7 lớp quả hoạt động kèm lớp âm `not_tomato_fruit` (8 lớp trong `class_ids`) và chuyển 4 mã lớp sang `deferred` trong [classes.json](../../../infra/data/fruit-v1/classes.json):

| `class_id` | Trạng thái | Ảnh gốc (`orig` theo nguồn) | Cụm cảnh vật lý (`SIFT` / cảnh thực) | Ghi chú quyết định |
| --- | --- | --- | --- | --- |
| `fruit_blossom_end_rot` | Giữ (`class_ids`) | `145` (`31` TFDD + `114` TOM2024) | `93` (`3` TFDD + `90` TOM2024) | Đủ cảnh tách 4 split; TFDD là 3 cảnh vật lý |
| `fruit_early_blight` | Giữ (`class_ids`) | `103` (`20` TFDD + `83` TOM2024) | `69-70` (`2-3` TFDD + `67` TOM2024) | Đủ cảnh nhờ `83` ảnh đã duyệt từ TOM2024 |
| `fruit_healthy` | Giữ (`class_ids`) | `1,055` (`499` A4 + `26` TFDD + `530` TOM2024) | `~972-983` (`485` A4 + `19` TFDD + `479` TOM2024) | Cần giảm mẫu A4 khi train để tránh lệch trọng số miền `other` |
| `fruit_late_blight` | Giữ (`class_ids`) | `97` (`38` TFDD + `59` TOM2024) | `63` (`8` TFDD + `55` TOM2024) | Đủ cảnh thực địa ở cả hai nguồn |
| `fruit_mold` | Giữ (`class_ids`) | `95` (`49` TFDD + `46` Yongbo) | `24` (`5` TFDD + `19` Yongbo) | Gộp `GrayMold_Fruit` vào `fruit_mold`; xử lý split 5 cảnh TFDD ở Task 3 |
| `fruit_sunburn` | Giữ (`class_ids`) | `38` (`38` TOM2024) | `33` (`33` TOM2024) | Đủ ngưỡng `>= 30` ảnh gốc và cảnh vật lý |
| `fruit_target_spot` | Giữ (`class_ids`) | `486` (`486` A4) | `441-442` (`109` ngày `12/02/26` + `332` ngày `14/02/26`) | Hai đợt chụp khác ngày có 0 khớp SIFT chéo ngày |
| `not_tomato_fruit` | Giữ (`class_ids`, cuối) | Nạp ở Task 3 | Nạp ở Task 3 | Lớp âm gồm lá/phi lá G2 lá, lá A4 và tập field test |
| `fruit_anthracnose` | Hoãn (`deferred`) | `27` (`27` TFDD) | `8` (`9` cụm SIFT) | Dưới ngưỡng `30` ảnh gốc; `anthracnose18-21` trùng quả vật lý với `Cracking/Fruit_Cracking1-13` |
| `fruit_cracking` | Hoãn (`deferred`) | `35` (`35` TFDD) | `3` (1 cảnh trùng Anthracnose) | `35` ảnh gộp lại chỉ còn 3 cảnh vật lý, không chia được 4 split không rò rỉ |
| `fruit_fruitworm` | Hoãn (`deferred`) | `61` + `1068_jpg` aug-only | `9` | `1092.jpg` trùng SHA-256 với `Early Blight/IMG_3958.jpg`; giữ 3 cảnh test không còn đủ train/val |
| `fruit_gray_mold` | Gộp (`deferred`) | Xem `fruit_mold` | Xem `fruit_mold` | `46/49` tên ảnh TFDD `Mold` là `Gray_Mold*.jpg` (`48/49` cảnh là gray mold); gộp để tránh trùng nghĩa và shortcut 100% nhà kính so với thực địa |

## Kiểm kê `intake` và dọn `.scratch/g2-fruit/` (HITL Steps 5-6)

- `intake` (`.scratch/g2-fruit/raw-inventory.csv`): tổng cộng `6,153` tệp thường trên bốn nguồn (`1,370,849,985` byte), gồm `6,094` SHA-256 duy nhất và `0` trùng lặp SHA-256 chéo nguồn (`leaf_fruit_swtt5wy2pr`: `3,502` tệp / `840,040,035` B / `3,478` SHA; `tfdd_v3`: `1,368` tệp / `43,950,836` B / `1,367` SHA; `tom2024`: `1,118` tệp / `10,002,171` B / `1,084` SHA; `yongbo_liu_v1`: `165` tệp / `476,856,943` B / `165` SHA).
- Thư mục `.scratch/g2-fruit/tfdd-orig-check/` (`288` ảnh, `282` SHA-256 duy nhất, `377,465,489` B) được giữ nhãn `KEEP_REUSE` phục vụ gom nhóm cảnh vật lý và khôi phục ảnh crop sạch ở Task 3.
- Dọn thư mục tạm `DISPOSABLE` đã hoàn tất và ghi nhận trong [scratch-inventory.csv](scratch-inventory.csv): xóa `.scratch/g2-fruit/downloads/` (`18` tệp, giải phóng `4,382,353,839` byte), xóa `.scratch/g2-fruit/review-sheets/` (`36` tệp, giải phóng `53,982,853` byte), đồng thời gỡ `.venv/` thừa phát sinh ở gốc dự án trong Wave 1 (`182` tệp, giữ nguyên `.venv-dev/`). Cả 5 thư mục `KEEP_REUSE` và 2 tệp `KEEP_EVIDENCE` đều đã đối chiếu kích thước và SHA-256.

## Hướng dẫn thiết kế cho Task 3 (manifest, split và chống rò rỉ)

Các chốt dữ liệu sau được ghi nhận từ audit để triển khai trực tiếp trong Task 3 (không thay mã nguồn trong đợt audit này):

1. Chính sách holdout test: dùng `holdout_sources = set()` (không đưa toàn bộ `leaf_fruit_swtt5wy2pr` vào test); với `fruit_target_spot`, giữ riêng đợt chụp `Capture_Date == "12/02/26"` (`116` tệp / `109` cụm SIFT) làm tập test theo phiên ngày khác; với các lớp còn lại, khóa `15%` (tối thiểu `>= 3` cảnh vật lý mỗi lớp) vào test.
2. Gom nhóm và crop TFDD: nhóm theo cảnh vật lý (`EXIF DateTimeOriginal + SIFT` trên `Raw Data` cùng `14` tiền tố chưa ghép đều), ưu tiên lấy crop sạch từ `valid/`/`test/` hoặc phục hồi bằng homography thay vì crop xoay có viền đen từ `train/`, và xử lý chia `5` cảnh vật lý của `TFDD Mold` qua `build_three_way_split` để không rò rỉ giữa `train`, `val_select`, `val_calib` và `test`.
3. Cân bằng nền A4 (`other`): hạ mẫu `Healthy Fruits` A4 trong tập train xuống khoảng `100-150` cụm cảnh vì với toàn bộ tập gốc, hàm cân bằng `cnn_bigru_weights_strict` vẫn rút `43.1%-48.4%` lượt lấy mẫu vào miền `other`.
4. Tập âm `not_tomato_fruit`: lấy mẫu từ `infra/derived/dinov3-colab-v1/dinov3-colab-input.zip` (`9,423` dòng lá và phi lá), bổ sung `150-250` ảnh lá trên nền A4 từ `leaf_fruit_swtt5wy2pr` (nhóm theo `Capture_Date`) và tập `dinov2-field-v2/test.csv` để chặn model học vẹt nền giấy trắng A4.

## Kết quả build Task 3 (g2-fruit-v1)

Lệnh `ai.prepare_fruit build` (hạt giống `g2-fruit-v1`, khóa 8 lớp trong [classes.json](../../../infra/data/fruit-v1/classes.json)) xuất ra bộ dữ liệu Colab gồm `2,652` hàng ảnh PNG lossless (`2,184` nhóm vật lý), `leakage_pairs = 0` và `0` tệp `.pending`. Ba tệp đầu ra giữ nhãn `KEEP_EVIDENCE` trong [scratch-inventory.csv](scratch-inventory.csv):

| Tệp (`KEEP_EVIDENCE`) | Kích thước (byte) | `mtime_ns` | `SHA-256` | Nội dung |
| --- | ---: | ---: | --- | --- |
| `.scratch/g2-fruit/colab-bundle/g2-fruit-data.zip` | `573,802,374` | `1795352071108862900` | `0e205c9281d7e799ed86aa7b9f62a66d6c0f7867f6a27ff3afde6598c4f04211` | `2,026` PNG (`train = 1,444`, `val_select = 294`, `val_calib = 288`) và `manifest.csv` |
| `.scratch/g2-fruit/colab-bundle/g2-fruit-test.zip` | `184,698,320` | `1795352100312166500` | `6b4d07b00a0f3d37bfeb061ff2b8a5fac551dbd98fc62f3cfc75d8463ebb20b9` | `626` PNG (`test = 626`) và `test.csv` |
| `.scratch/g2-fruit/colab-bundle/bundle-hashes.json` | `5,061` | `1795352100547811100` | `ff27ccc8b0c747d140ef2b31ca98b9276361bc644418aa49d7488d6f0fdf7e4d` | Bảng đếm theo split/lớp/nguồn, SHA-256 và `leakage_pairs = 0` |

### Phân bố `split x class` (`rows / groups`)

Cả 8 lớp đều xuất hiện ở cả 4 split (`train`, `val_select`, `val_calib`, `test`), trong đó `fruit_mold` có ít nhóm nhất ở `test` (`4` nhóm vật lý).

| `class_id` | `train` | `val_select` | `val_calib` | `test` | Tổng |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fruit_blossom_end_rot` | `88/58` | `13/11` | `13/12` | `52/14` | `166/95` |
| `fruit_early_blight` | `63/42` | `12/9` | `9/9` | `18/10` | `102/70` |
| `fruit_healthy` | `471/419` | `118/109` | `122/108` | `176/146` | `887/782` |
| `fruit_late_blight` | `52/39` | `16/7` | `12/8` | `22/9` | `102/63` |
| `fruit_mold` | `68/16` | `10/2` | `8/3` | `15/4` | `101/25` |
| `fruit_sunburn` | `22/20` | `5/4` | `4/4` | `7/5` | `38/33` |
| `fruit_target_spot` | `274/255` | `48/45` | `48/40` | `116/110` | `486/450` |
| `not_tomato_fruit` | `406/345` | `72/58` | `72/55` | `220/208` | `770/666` |
| Tổng (`by_split`) | `1,444/1,194` | `294/245` | `288/239` | `626/506` | `2,652/2,184` |

### Phân bố `split x class x source` cho 7 lớp quả

| `class_id` | Nguồn (`domain`) | `train` | `val_select` | `val_calib` | `test` | Tổng |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fruit_blossom_end_rot` | `tfdd_v3` (`field`) | `19/2` | `0/0` | `0/0` | `33/1` | `52/3` |
| `fruit_blossom_end_rot` | `tom2024` (`field`) | `69/56` | `13/11` | `13/12` | `19/13` | `114/92` |
| `fruit_early_blight` | `tfdd_v3` (`field`) | `11/2` | `0/0` | `0/0` | `8/1` | `19/3` |
| `fruit_early_blight` | `tom2024` (`field`) | `52/40` | `12/9` | `9/9` | `10/9` | `83/67` |
| `fruit_healthy` | `leaf_fruit_swtt5wy2pr` (`other`) | `121/120` | `56/56` | `56/53` | `70/69` | `303/298` |
| `fruit_healthy` | `tfdd_v3` (`field`) | `19/6` | `3/2` | `7/3` | `25/6` | `54/17` |
| `fruit_healthy` | `tom2024` (`field`) | `331/293` | `59/51` | `59/52` | `81/71` | `530/467` |
| `fruit_late_blight` | `tfdd_v3` (`field`) | `14/3` | `9/1` | `5/2` | `15/2` | `43/8` |
| `fruit_late_blight` | `tom2024` (`field`) | `38/36` | `7/6` | `7/6` | `7/7` | `59/55` |
| `fruit_mold` | `tfdd_v3` (`field`) | `41/4` | `0/0` | `0/0` | `8/1` | `49/5` |
| `fruit_mold` | `yongbo_liu_v1` (`controlled`) | `27/12` | `10/2` | `8/3` | `7/3` | `52/20` |
| `fruit_sunburn` | `tom2024` (`field`) | `22/20` | `5/4` | `4/4` | `7/5` | `38/33` |
| `fruit_target_spot` | `leaf_fruit_swtt5wy2pr` (`other`) | `274/255` | `48/45` | `48/40` | `116/110` | `486/450` |

- `tfdd_v3` (`104` train / `12` val_select / `12` val_calib / `89` test): `_load_tfdd_recovered` khôi phục `217` crop sạch từ `163` ảnh gốc chuẩn hóa (`0` lỗi chiếu hộp biên), gồm `30` bản gốc ghép qua lật ngang `hflip=True`. Để tránh gộp nhầm tên ảnh giữa các lớp, `_load_tfdd_recovered` khóa bucket theo `(top_part, rf_prefix, label_tuple)` còn `build_rows` khóa theo `(source, class_id, posix_parent, rf_prefix)`, cô lập `15` tiền tố trùng tên chéo lớp và split (`1091..1123`); `_verify_sift_homography` đặt `cv2.setRNGSeed(0)` trước `cv2.findHomography` để giữ RANSAC tất định.
- `fruit_target_spot`: đợt chụp `14/02/26` (`274/255` train, `48/45` val_select, `48/40` val_calib) tách ngày khỏi đợt chụp `12/02/26` (`116/110` test, `0` ngày trùng).
- `fruit_healthy`: tùy chọn `--healthy-a4-train-cap 120` hạ mẫu `Healthy Fruits` A4 trong `train` xuống `120` nhóm (`121` hàng), giữ nguyên `val_select` (`56/56`), `val_calib` (`56/53`) và `test` (`70/69`).
- `fruit_mold` (lưu ý cho Task 6 và Task 7): cờ `--force-test-tfdd-mold` đưa `1` cảnh thực địa `tfdd_v3` (`8` ảnh) vào `test` cùng `7` ảnh (`3` nhóm) `yongbo_liu_v1` nhà kính. Vì `4` nhóm `tfdd_v3` còn lại dưới ngưỡng `< 6` trong `ai.cnn_gru_train.build_three_way_split`, hàm này dồn cả `4` nhóm (`41` ảnh) vào `train`, khiến `val_select` (`10/2`) và `val_calib` (`8/3`) của `fruit_mold` chỉ chứa `yongbo_liu_v1` (`controlled`). Trên `val_select`, `fruit_mold` vì vậy tính vào `tomato_macro_f1` (trọng số 20%) và không có support trong `source_macro_f1_nonlab` (trọng số 70%), còn `test` đánh giá đủ cả `field` (`8` ảnh) lẫn `controlled` (`7` ảnh).

### Cơ cấu lớp âm `not_tomato_fruit` (`770` hàng / `666` nhóm)

| Nguồn lớp âm | `train` | `val_select` | `val_calib` | `test` | Phạm vi ngày / ghi chú |
| --- | ---: | ---: | ---: | ---: | --- |
| `g2_leaf_neg` | `188/153` | `33/30` | `33/24` | `0/0` | Rút từ `dinov3-colab-input.zip` (loại `bapari_2025_v1` và `hossain_v1`) |
| `g2_nonleaf_neg` | `92/70` | `17/8` | `17/9` | `0/0` | Rút từ `dinov3-colab-input.zip` (lớp `not_tomato_leaf`) |
| `leaf_fruit_a4_neg` | `126/122` | `22/20` | `22/22` | `70/69` | Chia theo ngày chụp; `0` ngày trùng giữa train/val và test |
| `dinov2-field-v2/test.csv` | `0/0` | `0/0` | `0/0` | `150/139` | Chỉ vào `test`: `rachin=82/82`, `plantvillage=33/32`, `ghana_ccmt=16/6`, `plantdoc_other_leaves=13/13`, `openimages_hands=3/3`, `soilclass=3/3` |

Phân tầng ngày chụp của `leaf_fruit_a4_neg` tách rời giữa tập huấn luyện và tập kiểm thử:

- `train` / `val_select` / `val_calib`: `02/01/26` (`20/20` | `10/9` | `4/4`), `07/12/25` (`30/29` | `0/0` | `4/4`), `13/02/26` (`23/22` | `3/3` | `8/8`), `14/02/26` (`24/22` | `8/7` | `2/2`), `2/1/2026` (`29/29` | `1/1` | `4/4`).
- `test`: `06/12/25` (`24/23`), `11/02/26` (`23/23`), `16/02/26` (`23/23`).

### Kiểm tra chéo trọng số với `ai.cnn_gru_train.cnn_bigru_weights_strict`

`t3-real-build` giải nén `g2-fruit-data.zip` ra thư mục tạm ngoài workspace, kiểm tra `2,026` PNG qua `ai.cnn_gru_train._load_manifest_rows(..., verify_hashes=True, classes=fruit_classes)` rồi chạy `cnn_bigru_weights_strict` (`n_train = 1,444`, `samples = 1,856`, `total_cap = 1,904.15`, `sum(weights) = 1,856.000000`). Tỷ lệ lấy mẫu của miền `other` giảm xuống dưới mức `43%`:

- `field`: `616` hàng, cap `862.40`, tổng trọng số `862.400` (`46.47%` toàn cục / `60.32%` lớp quả).
- `other`: `395` hàng, cap `592.50`, tổng trọng số `544.350` (`29.33%` toàn cục / `38.07%` lớp quả).
- `negative`: `406` hàng, cap `426.30`, tổng trọng số `426.300` (`22.97%` toàn cục).
- `controlled`: `27` hàng, cap `22.95`, tổng trọng số `22.950` (`1.24%` toàn cục / `1.61%` lớp quả).
