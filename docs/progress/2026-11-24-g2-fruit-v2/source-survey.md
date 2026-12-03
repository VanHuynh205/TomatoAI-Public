# Khảo sát nguồn Roboflow Universe cho bộ phân loại quả cà chua v2

Ngày 24/11/2026. **Kết quả chính: không đọc được trang nào.** Mọi trang `universe.roboflow.com` trả HTTP 403 với WebFetch, ctx_index và trình duyệt tích hợp. Trình duyệt dừng ở màn hình "Just a moment..." (kiểm tra bot của Cloudflare). Theo quy tắc an toàn, không vượt CAPTCHA hay kiểm tra bot, nên không lấy được phiên bản mới nhất, giấy phép, số ảnh theo lớp hay thông tin tăng cường từ trang gốc. Các số dưới đây chỉ lấy từ danh mục `Downloads/dataset-benh-tren-qua-ca-chua.md` (cập nhật 20/11/2026), không phải từ trang Roboflow, và đều ở trạng thái "chưa xác minh". Cột giấy phép: chưa xác minh cho mọi dòng.

## Bảng ứng viên

| Ứng viên | URL | Phiên bản, giấy phép | Số ảnh (theo danh mục) | Tăng cường / bản raw | Lớp và ánh xạ sang 8 lớp của ta | Bối cảnh chụp | Rủi ro trùng | Vai trò đề xuất |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tomato Fruit Diseases Detection (9 lớp) | https://universe.roboflow.com/tomato-fruit-diseases/tomato-fruit-diseases-detection | chưa xác minh; giấy phép chưa xác minh | 549 trên trang, 1.319 ở v3 (chưa xác minh) | chưa xác minh (v3 lớn gấp 2,4 lần, có thể có tăng cường) | Mold -> fruit_mold; Blossom_End_Rot -> fruit_blossom_end_rot; Healthy_Tomato -> fruit_healthy; Late_Blight -> fruit_late_blight; Anthracnose, Catfaced, Fruit_Cracking, Spotted_Wilt_Virus, objects -> chưa ánh xạ. Số ảnh theo lớp: chưa xác minh | chưa xác minh | Cao với TFDD v3: cùng workspace `tomato-fruit-diseases`, tên gần giống, lớp trùng (Mold, Late_Blight, Blossom_End_Rot, Anthracnose, Cracking, Healthy). Có thể là bản mở rộng của TFDD | skip (hoặc train sau khi đối chiếu hash ảnh với TFDD v3) |
| Tomato Fruit Disease Detection (Mendoza) | https://universe.roboflow.com/tomato-disease-detection-fcgsf/tomato-fruit-disease-detection/dataset/4 | v4 (theo danh mục, chưa xác minh là mới nhất); giấy phép chưa xác minh | 1.136 gốc theo bài báo, 4.946 ở v4 | v4 gần chắc có tăng cường (~4,35 lần), chưa xác minh; bản raw chưa xác minh | Anthracnose, Bacterial_Spot, Spotted wilt Virus -> chưa ánh xạ; Blossom end rot -> fruit_blossom_end_rot; Healthy Tomato -> fruit_healthy. Không có lớp early/late blight, mold, sunburn | Tổng hợp từ web và bộ công khai (theo danh mục), không phải ảnh ruộng | Cao với 6 bản nhân bản (LPsD, kien, Ayes, apple, Thinh, rasyahakim) và với DIT_Kamatis2 (cùng workspace `tomato-disease-detection-fcgsf`). Nguồn web có thể trùng ảnh với TFDD | skip: thiếu lớp yếu, ảnh web, trùng cao |
| Bản nhân bản Mendoza (LPsD, kien, Ayes, apple, Thinh, rasyahakim) | xem danh mục mục 2, "Các bản có khả năng trùng ảnh" | chưa xác minh | chưa xác minh | chưa xác minh | cùng 5 lớp Mendoza; rasyahakim thêm `Non-Tomato` -> not_tomato_fruit (chưa xác minh) | chưa xác minh | Rất cao với Mendoza và nhau | skip (trừ rasyahakim nếu cần ảnh not_tomato; chưa kiểm) |
| Toma Thorough | https://universe.roboflow.com/ems-workspace/toma-thorough-1zkx6-julnk | chưa xác minh; giấy phép chưa xác minh | 2.886, gồm lá và quả (chưa xác minh) | chưa xác minh | Blight on Fruit -> mơ hồ (early hay late blight, không dùng được nếu không lọc từng ảnh); Blossom End Rot -> fruit_blossom_end_rot; Healthy Tomato -> fruit_healthy | chưa xác minh | chưa xác minh; lớp trùng với nhiều bộ khác | skip: nhãn blight không phân biệt early/late |
| TomatoFruitDiseasesDetection1501 | https://universe.roboflow.com/tomato-fruit-disease-detection/tomatofruitdiseasesdetection1501/dataset/2 | v2 RAW (theo danh mục); giấy phép chưa xác minh | 6.002 ở v2 RAW | RAW: không tăng cường khi xuất (theo danh mục, chưa xác minh) | Healthy -> fruit_healthy; Blossom End Rot -> fruit_blossom_end_rot; Early Blight -> fruit_early_blight; Anthracnose -> chưa ánh xạ. Số ảnh theo lớp chưa xác minh | chưa xác minh | Cao với DIT_Kamatis2 (cùng lớp, quy mô 6.000 gần bằng). Có thể là bản đã tăng cường từ nguồn nhỏ hơn dù ghi RAW; cần kiểm | train có điều kiện (nguồn duy nhất có Early Blight cỡ lớn), sau khi xác minh ảnh gốc |
| DIT_Kamatis2 | https://universe.roboflow.com/tomato-disease-detection-fcgsf/dit_kamatis2 | v1 (theo danh mục); giấy phép chưa xác minh | 6.000 ở v1 | chưa xác minh | cùng 4 lớp với 1501 | chưa xác minh | Rất cao với 1501; cùng workspace với Mendoza | skip: chọn một trong hai (1501 hoặc DIT_Kamatis2), không dùng cả hai |
| anthracnose_tomato (DSDG) | https://universe.roboflow.com/dsdg/anthracnose_tomato | chưa xác minh; giấy phép chưa xác minh | 861 trên trang | chưa xác minh | anthracnose -> chưa ánh xạ; mold -> fruit_mold; fruit_cracking, rotten, các mức chín -> chưa ánh xạ; `disease`/`Diseased` mơ hồ | chưa xác minh | chưa xác minh | train có điều kiện cho fruit_mold, sau khi xem mẫu ảnh |
| tomato detection ripeness + rotten | https://universe.roboflow.com/tomato-pkbye/tomato-detection-ripeness-rotten | chưa xác minh; giấy phép chưa xác minh | khoảng 3.400 | chưa xác minh | mold -> fruit_mold; rotten, 3 mức chín -> chưa ánh xạ (rotten không phải lớp của ta) | chưa xác minh | chưa xác minh | train có điều kiện cho fruit_mold, sau khi xem mẫu |

## Đề xuất

Vì không có số liệu xác thực, đề xuất dưới đây chỉ là hướng, cần kiểm lại khi tải được dữ liệu.

- **Train (v2):** giữ nguồn v1 (TFDD v3, TOM2024, Yongbo Liu, swtt5wy2pr). Thêm có điều kiện: TomatoFruitDiseasesDetection1501 v2 RAW (cho fruit_early_blight; chọn một trong hai bản 1501/DIT_Kamatis2), DSDG và `tomato detection ripeness + rotten` (cho fruit_mold). Lọc ảnh trùng bằng hash cảm nhận (pHash) với TFDD v3 trước khi gộp. Không có ứng viên nào trong danh sách cho fruit_late_blight, fruit_sunburn hay fruit_target_spot ngoài đồng; bản 9 lớp có Late_Blight nhưng trùng cao với TFDD.
- **Test:** không ứng viên nào đủ điều kiện "≥5 ảnh độc lập cho mỗi lớp trong 7 lớp quả, ít trùng, chụp ngoài đồng" theo thông tin hiện có. Mendoza và nhân bản là ảnh web, trùng cao; 1501/DIT_Kamatis2 thiếu 4 lớp. Test nên lấy từ ảnh tự chụp ở vườn Việt Nam (đợt chụp khác với train), như danh mục cũng khuyến nghị.
- **Lớp tập test từ các nguồn trên không thể phủ ≥5 ảnh độc lập (theo thông tin hiện có):** fruit_late_blight, fruit_sunburn, fruit_target_spot, fruit_mold (chỉ có thể, chưa xác minh), fruit_early_blight (chỉ từ 1501, không rõ độc lập). Chỉ fruit_healthy và fruit_blossom_end_rot có nhiều nguồn, nhưng vẫn chưa xác minh tính độc lập.

## Việc cần làm tiếp

Người dùng mở từng trang Roboflow bằng trình duyệt thật (qua kiểm tra bot) để ghi phiên bản, giấy phép, số ảnh theo lớp và có tăng cường hay không, hoặc dùng API/key của chính người dùng. Chưa bước nào trong tài liệu này dựa trên dữ liệu đã tải.

## Xác minh qua Chrome (24/11/2026)

Đọc trang tổng quan Roboflow Universe bằng Chrome của người dùng. Cả 7 dự án ghi `License: CC BY 4.0`. Số ảnh là số trang tổng quan hiển thị, chưa phải số ảnh gốc theo lớp.

| Dự án | Ảnh | Phiên bản | Lớp trên trang | Lớp của ta phủ được |
| --- | --- | --- | --- | --- |
| tomato-fruit-diseases/tomato-fruit-diseases-detection (9 lớp) | 549 | 3 | Mold, Anthracnose, Blossom_End_Rot, Catfaced, Fruit_Cracking, Healthy_Tomato, Late_Blight, objects, Spotted_Wilt_Virus | mold, blossom_end_rot, healthy, late_blight |
| tomato-fruit-disease-detection/tomatofruitdiseasesdetection1501 | 6k | 9 | Healthy, Anthracnose, Blossom End Rot, Early Blight | healthy, blossom_end_rot, early_blight |
| tomato-disease-detection-fcgsf/dit_kamatis2 | 6k | 2 | Healthy, Anthracnose, Blossom End Rot, Early Blight | như 1501, nghi trùng 1501 |
| tomato-disease-detection-fcgsf/tomato-fruit-disease-detection (Mendoza) | 1.9k | 4 | Anthracnose, Bacterial_Spot, Blossom end rot, Healthy Tomato, Spotted wilt Virus | healthy, blossom_end_rot |
| ems-workspace/toma-thorough | 2.9k | 3 | Blight on Fruit, Blight on Leaves, Blossom End Rot, Healthy Leaf, Healthy Tomato, Yellow Leaf Curl Virus, Yellow Shoulder | healthy, blossom_end_rot ("Blight on Fruit" không tách early/late) |
| dsdg/anthracnose_tomato | 861 | 3 | ripe, mold, anthracnose, disease, Diseased, fruit_cracking, half_ripe, rotten, unripe | mold |
| tomato-pkbye/tomato-detection-ripeness-rotten | 3.4k | 1 | ripe, mold, half_ripe, rotten, unripe | mold |

Không dự án nào có `fruit_sunburn` hoặc `fruit_target_spot`. `fruit_late_blight` chỉ có ở bộ 9 lớp. Bộ này nghi trùng TFDD v3, vì TFDD là dự án Roboflow `tomato-fruit-diseases-detection-uwa4c` cùng tên.

## Chốt theo ZIP YOLOv8 (24/11/2026)

Dùng luồng tải ZIP của [Roboflow Universe](https://docs.roboflow.com/datasets/universe/universe/download-a-universe-dataset.md) trong Chrome đã đăng nhập, không dùng API key. Đối chiếu `data.yaml` của đúng phiên bản với trang Roboflow. Cả sáu ZIP ghi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Các số dưới đây tính trên ZIP, chưa phải số cảnh độc lập hay phân bố split v2.

| Nguồn chính xác | Vai trò | Ảnh xuất | Hộp/đa giác dùng | Tiền xử lý và loại nhãn |
| --- | --- | ---: | --- | --- |
| [1501 v2 RAW](https://universe.roboflow.com/tomato-fruit-disease-detection/tomatofruitdiseasesdetection1501/dataset/2) | `test` | 6.002 | Blossom End Rot: 1.501; Early Blight: 1.501; Healthy: 1.501 | Auto-Orient, kéo giãn 1920×1920, trang phiên bản không ghi tăng cường. Dùng khung bao đa giác. Bỏ Anthracnose (lớp hoãn). Có 15 TXT rỗng. Ba mục `data.yaml` trùng từng byte; giữ một bản trên đĩa, ZIP gốc nguyên vẹn. |
| [Tomato Fruit Diseases Detection v3](https://universe.roboflow.com/tomato-fruit-diseases/tomato-fruit-diseases-detection/dataset/3) | `train` | 1.319 | Blossom_End_Rot: 321; Healthy_Tomato: 1.039; Late_Blight: 309; Mold: 304 | Auto-Orient, kéo giãn 640×640, tăng cường train 3×. Export có 8 nhãn, không có `objects` như trang tổng quan. Bỏ Anthracnose, Catfaced, Fruit_Cracking, Spotted_Wilt_Virus; kiểm trùng TFDD khi build. |
| [Ripeness + rotten v1](https://universe.roboflow.com/tomato-pkbye/tomato-detection-ripeness-rotten/dataset/1) | `train` | 8.396 | `mold`: 613 | Resize 640×640, tăng cường train 3×. Không suy `rotten` hay độ chín thành bệnh hoặc `healthy`. |
| DSDG [v2](https://universe.roboflow.com/dsdg/anthracnose_tomato/dataset/2), [v3](https://universe.roboflow.com/dsdg/anthracnose_tomato/dataset/3), [v4](https://universe.roboflow.com/dsdg/anthracnose_tomato/dataset/4) | `skip` sau đối chiếu | 334 / 79 / 286 | 0 | v2/v3 chỉ có `disease`; v4 có `anthracnose`, `disease`, `ripe`, `rotten`. Không export nào có `mold`. Giữ ZIP làm bằng chứng trong inventory, không giải nén vào nguồn build. |

Giữ quyết định bỏ DIT Kamatis2, Mendoza và Toma Thorough. `domain: other` cho ba nguồn bổ sung vì chưa có bằng chứng về nơi chụp. Không tìm thấy SHA JPEG gốc Roboflow nào trùng crop/original SHA đã ghi trong manifest v1; số này không loại trừ ảnh đã resize, nén lại, cắt hoặc lật. [Cấu hình nguồn](<../../../infra/data/fruit-v2/sources.json>) ghi lớp theo đúng thứ tự trong export và attribution theo phiên bản.
