# Kiểm toán dữ liệu G2 quả v2

Ngày chốt: 24/11/2026. Build và verifier Task 4 đã chạy trên workspace này. Chưa train hoặc mở test để chọn mô hình.

## Nguồn và quyết định

| source | role | class dùng | domain | license | dữ liệu giữ lại |
| --- | --- | --- | --- | --- | --- |
| [`roboflow_1501_v2`](https://universe.roboflow.com/tomato-fruit-disease-detection/tomatofruitdiseasesdetection1501/dataset/2) | `test` | blossom end rot, early blight, healthy | `other` | CC BY 4.0 | 4.503 crop, 1.501 mỗi lớp; cắt theo khung bao đa giác từ export RAW |
| [`roboflow_tfdd9`](https://universe.roboflow.com/tomato-fruit-diseases/tomato-fruit-diseases-detection/dataset/3) | `train` | blossom end rot, healthy, late blight, mold | `other` | CC BY 4.0 | 1.973 crop từ hộp YOLO sau lọc nhãn |
| [`roboflow_ripeness_rotten`](https://universe.roboflow.com/tomato-pkbye/tomato-detection-ripeness-rotten/dataset/1) | `train` | mold | `other` | CC BY 4.0 | 613 crop `mold`; bỏ nhãn độ chín và `rotten` |
| `tfdd_v3` | `train` | blossom end rot, early blight, healthy, late blight, mold | `field` | CC BY 4.0 | nguồn v1 giữ nguyên |
| `yongbo_liu_v1` | `train` | mold | `controlled` | CC BY 4.0 theo Mendeley/Hugging Face; bài báo ghi CC BY-NC 4.0 | nguồn v1 giữ nguyên; xung đột license cần rà trước phân phối thương mại |
| `tom2024` | `train` | blossom end rot, early blight, healthy, late blight, sunburn | `field` | CC BY 4.0 | nguồn v1 giữ nguyên |
| `leaf_fruit_swtt5wy2pr` | `train` | healthy, target spot | `other` | CC BY 4.0 | nguồn v1 giữ nguyên; cap healthy A4 trong train là 120 nhóm |

DSDG v2/v3/v4, DIT Kamatis2, Mendoza và Toma Thorough không vào build. DSDG không có nhãn `mold` trong export dùng được; các nhãn còn lại không đủ cơ sở để gán vào taxonomy 8 lớp.

[Cấu hình nguồn](<../../../infra/data/fruit-v2/sources.json>) lưu attribution theo phiên bản và các biến đổi đã làm. [Danh sách lớp](<../../../infra/data/fruit-v2/classes.json>) trùng từng byte với v1. Ba nguồn Roboflow mới dùng `other` vì chưa xác minh được điều kiện chụp. Xem [khảo sát ZIP](<source-survey.md#chốt-theo-zip-yolov8-24112026>) và [kiểm kê](<scratch-inventory.csv>) để đối chiếu 6 ZIP tải qua Chrome, 3 nguồn giải nén và các tệp đầu ra.

| Nguồn ảnh âm | License hoặc bằng chứng hiện có |
| --- | --- |
| `leaf_fruit_a4_neg` | CC BY 4.0 của [bộ ảnh lá và quả](<../2026-11-20-g2-fruit/audit.md#bốn-nguồn-dữ-liệu-đợt-1-và-giấy-phép>); 395 dòng |
| `g2_leaf_neg` | 502 dòng `see-source`, kế thừa từ [manifest G2 lá](<../../../infra/derived/dinov3-colab-v1/train-val.csv>); không suy ra một license chung |
| `g2_nonleaf_neg` | 201 dòng `see-source`, 33 dòng có attribution theo ảnh trong manifest; kế thừa từ [manifest G2 lá](<../../../infra/derived/dinov3-colab-v1/train-val.csv>) |
| `plantvillage` | Manifest kế thừa ghi `see-source`; [hồ sơ nguồn](<../../research/dinov2-field-sources.md#L14>) ghi CC BY-SA 3.0 theo thẻ publisher |
| `rachin`, `ghana_ccmt`, `plantdoc_other_leaves` | Manifest kế thừa ghi `see-source`; [hồ sơ nguồn](<../../research/dinov2-field-sources.md#L11-L13>) ghi CC BY 4.0 cho các bản dùng |
| `openimages_hands` | CC BY 2.0 theo metadata từng ảnh; ba dòng v1 giữ nguyên author, URL và box |
| `soilclass` | Ba dòng `see-source`, tham chiếu [SoilClass v1](https://data.mendeley.com/datasets/6mx34nshm4/1); chưa xác minh lại license trong đợt này |

Đối chiếu quyền theo ảnh trước khi phân phối dữ liệu, kể cả các dòng `see-source`.

## Build

Lượt build dùng Python 3.12.14, Pillow 13.0.0, `PYTHONHASHSEED=0` và OpenCV 5.0.0 với hai luồng. [Biên nhận build](<../../../.scratch/g2-fruit-v2/audit/build-dedupe.json>) lưu danh sách đối số. Khi cần tái chạy, khai báo đường dẫn mới trong kiểm kê trước khi chạy:

```powershell
$out = '.scratch/g2-fruit-v2/colab-bundle-rerun'
if (Test-Path -LiteralPath $out) { throw 'Choose a new output directory' }
$env:PYTHONHASHSEED = '0'
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv-dev\Scripts\python.exe -B -u -c 'import cv2, sys; from ai.prepare_fruit import main; cv2.setNumThreads(2); sys.exit(main(sys.argv[1:]))' build `
  --sources infra/data/fruit-v2/sources.json --classes infra/data/fruit-v2/classes.json `
  --out $out --seed g2-fruit-v2 `
  --v1-manifest .scratch/g2-fruit-v2/inputs/v1-manifest.csv `
  --v1-bundle-dir .scratch/g2-fruit/colab-bundle `
  --min-test-groups 5 --cross-source-dedupe --scene-cluster `
  --leaf-manifest infra/derived/dinov3-colab-v1/train-val.csv `
  --leaf-data-root infra/derived/dinov3-colab-v1/dinov3-colab-input.zip `
  --negative-limit 380 --a4-leaf-trainval-limit 170 --healthy-a4-train-cap 120 `
  --tfdd-raw-dir .scratch/g2-fruit/tfdd-orig-check
```

Với `--v1-bundle-dir`, pipeline kiểm receipt, hai manifest và SHA từng PNG trước khi nhập. Dòng đã có cùng danh tính giữ loader hiện tại; dòng còn thiếu lấy PNG từ ZIP cũ, không mã hóa lại. Pipeline nối nhóm v1 theo SHA crop/original trước khi chia. Bản CLI hiện tại chặn ghi đầu ra ngay vào thư mục bundle v1. Sau build, ba hash v1 vẫn trùng [bản chốt](<../2026-11-20-g2-fruit/audit.md#L94-L98>).

| split | rows | groups |
| --- | ---: | ---: |
| train | 3.860 | 1.933 |
| val_select | 795 | 392 |
| val_calib | 706 | 383 |
| test | 4.840 | 3.129 |
| tổng | 10.201 | 5.837 |

Test gồm 4.503 crop 1501 trên 4.492 ảnh xuất có SHA khác nhau, cộng 168 dòng quả và 169 dòng âm bù từ train/val v1. Cả 337 dòng bù khớp đủ `(class_id, source, sha256, original_sha256)`. Sau cap, healthy A4 có 122 dòng / 120 nhóm train; 70 dòng healthy A4 từng ở test v1 chuyển sang train 49, `val_select` 9, `val_calib` 12.

### Phân bố theo lớp và nguồn (dòng/nhóm)

| Lớp | Nguồn | `train` | `val_select` | `val_calib` | `test` |
| --- | --- | ---: | ---: | ---: | ---: |
| `fruit_blossom_end_rot` | `roboflow_1501_v2` | 0/0 | 0/0 | 0/0 | 1501/827 |
| `fruit_blossom_end_rot` | `roboflow_tfdd9` | 236/46 | 55/8 | 30/8 | 0/0 |
| `fruit_blossom_end_rot` | `tfdd_v3` | 13/1 | 33/1 | 6/1 | 0/0 |
| `fruit_blossom_end_rot` | `tom2024` | 86/68 | 13/12 | 15/12 | 0/0 |
| `fruit_early_blight` | `roboflow_1501_v2` | 0/0 | 0/0 | 0/0 | 1501/633 |
| `fruit_early_blight` | `tfdd_v3` | 10/1 | 8/1 | 1/1 | 0/0 |
| `fruit_early_blight` | `tom2024` | 59/49 | 13/9 | 11/9 | 0/0 |
| `fruit_healthy` | `leaf_fruit_swtt5wy2pr` | 122/120 | 66/64 | 64/64 | 0/0 |
| `fruit_healthy` | `roboflow_1501_v2` | 0/0 | 0/0 | 0/0 | 1501/1404 |
| `fruit_healthy` | `roboflow_tfdd9` | 773/97 | 162/17 | 104/17 | 0/0 |
| `fruit_healthy` | `tfdd_v3` | 42/13 | 5/2 | 7/2 | 0/0 |
| `fruit_healthy` | `tom2024` | 391/345 | 67/61 | 72/61 | 0/0 |
| `fruit_late_blight` | `roboflow_tfdd9` | 222/46 | 21/8 | 66/8 | 0/0 |
| `fruit_late_blight` | `tfdd_v3` | 19/5 | 1/1 | 14/1 | 9/1 |
| `fruit_late_blight` | `tom2024` | 30/28 | 5/5 | 6/5 | 18/17 |
| `fruit_mold` | `roboflow_ripeness_rotten` | 488/135 | 55/24 | 70/24 | 0/0 |
| `fruit_mold` | `roboflow_tfdd9` | 196/46 | 72/8 | 36/8 | 0/0 |
| `fruit_mold` | `tfdd_v3` | 8/2 | 18/1 | 8/1 | 15/1 |
| `fruit_mold` | `yongbo_liu_v1` | 3/1 | 2/1 | 2/1 | 45/17 |
| `fruit_sunburn` | `tom2024` | 25/21 | 4/4 | 3/3 | 6/5 |
| `fruit_target_spot` | `leaf_fruit_swtt5wy2pr` | 304/283 | 53/50 | 54/49 | 75/68 |
| `not_tomato_fruit` | `g2_leaf_neg` | 313/226 | 59/40 | 55/39 | 75/64 |
| `not_tomato_fruit` | `g2_nonleaf_neg` | 170/94 | 17/17 | 19/16 | 28/28 |
| `not_tomato_fruit` | `ghana_ccmt` | 8/4 | 5/1 | 3/1 | 0/0 |
| `not_tomato_fruit` | `leaf_fruit_a4_neg` | 246/233 | 41/41 | 42/41 | 66/64 |
| `not_tomato_fruit` | `openimages_hands` | 1/1 | 1/1 | 1/1 | 0/0 |
| `not_tomato_fruit` | `plantdoc_other_leaves` | 9/9 | 2/2 | 2/2 | 0/0 |
| `not_tomato_fruit` | `plantvillage` | 24/24 | 5/4 | 4/4 | 0/0 |
| `not_tomato_fruit` | `rachin` | 61/61 | 11/11 | 10/10 | 0/0 |
| `not_tomato_fruit` | `soilclass` | 1/1 | 1/1 | 1/1 | 0/0 |

Một nhóm có thể xuất hiện ở nhiều dòng của bảng trong cùng split, do chung ảnh gốc hoặc cảnh.

SHA-256:

| file | sha256 |
| --- | --- |
| `g2-fruit-data.zip` | `a7fc8276c80fd908e97bb2481e6e07fec1e329aafa7fbf897632205efcac645a` |
| `g2-fruit-test.zip` | `2fc0ebb5ad92f958a0712bdf55d5b2d535c30b42f010a852313ffd2db06e35b5` |
| `bundle-hashes.json` | `8c36126775bbfed3503f27db9b547d3296bfd1c4bef687fd8a5447ffad49eb27` |

`build-dedupe.json` ghi lại: 9.167 dòng qua gom cảnh SIFT, từ 7.781 xuống 5.067 tên nhóm trong 1.246,1 giây; dHash/SIFT xuyên nguồn kiểm 142 cặp, xác nhận 28 cặp, remap 28 nhóm và 127 dòng trong 134,2 giây. OpenCV 5.0.0 dùng 2 threads. Bucket 4 x 16 bit bảo đảm tìm cặp Hamming <= 3; cặp Hamming 4–6 có thể bị bỏ sót khi bit khác chạm cả bốn chunk.

## Kiểm chứng độc lập

Verifier [verify-task4.py](sdd/verify-task4.py) đọc receipt, kiểm member ZIP thường, manifest schema, SHA từng PNG, provenance, component nhóm và coverage val. Kết quả lưu trong [task4-verification.json](<../../../.scratch/g2-fruit-v2/audit/task4-verification.json>):

- `status: PASS`; kiểm đủ 2.652 ảnh v1 và 10.201 ảnh v2.
- Leakage giữa bốn split: `0` cho `group`, `sha256`, `original_sha256`, `path` và hợp SHA hai cột.
- V2 test giao test v1: `0` crop SHA, `0` original SHA, `0` union và `0` row.
- 626/626 identity test v1 xuất hiện đúng một lần trong train/val v2; không identity nào trở lại test.
- Mỗi lớp có ít nhất 5 component test độc lập. Có 27/27 tầng `(class, source)` đủ điều kiện có cả `val_select` và `val_calib`.
- Verifier ghi nhận v2 test giao train/val v1 ở 337 crop và 331 original SHA. Các giao này thuộc 337 dòng fallback đã chứng minh, không phải dòng test v1.
- Vừa thêm guard để từ chối component test trộn nguồn role-test với fallback. Fixture policy đạt 29/29; CLI fixture hợp lệ trả 0 và fixture sai số identity hoặc ZIP member reparse trả 2.

Hai ZIP v2 được đọc lại độc lập: 5.361 dòng data và 4.840 dòng test, SHA PNG đạt 10.201/10.201. Manifest hiện không có `normalized_sha256`, cả hai manifest đều vắng trường này.

## Giới hạn và bước tiếp

- Dedupe gần trùng dựa vào dHash rồi SIFT; giới hạn chunk ở trên vẫn còn. SHA không chứng minh hoàn toàn cảnh vật lý độc lập.
- `role=test` chỉ phủ ba lớp quả. Bốn lớp quả còn lại dùng fallback train/val v1, nên test v2 có phần kế thừa provenance cũ.
- License `yongbo_liu_v1` có xung đột giữa Mendeley/Hugging Face và bài báo. Chưa chốt quyền phân phối thương mại.
- E2E UI không áp dụng cho CLI/data build. Runner fixture tồn tại nhưng yêu cầu `TOMATO_E2E_SESSION_TOKEN`, biến này không có trong phiên; không chạy E2E.
- Task 5 Step 5 còn lại: cập nhật/gọi `fruit_colab.py build`, tạo registration/code/data parts/notebook v2 và smoke F2 CPU 1 epoch. Task 6 phải chốt gate trước eval; Task 7 mới mở Colab test.
