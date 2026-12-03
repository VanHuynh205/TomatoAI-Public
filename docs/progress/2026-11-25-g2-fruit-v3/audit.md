# Audit dữ liệu G2-Fruit v3, 26/11/2026

Dùng [bundle-final](../../../.scratch/g2-fruit-v3/bundle-final/bundle-hashes.json) cho bước lập kế hoạch train. Thư mục `bundle` là lần đo có sunburn, giữ làm bằng chứng; không dùng để train hoặc đánh giá. Chưa train, calibration, đánh giá độ chính xác hay đưa mô hình lên UI.

## Dữ liệu bàn giao

| File | Byte | SHA-256 |
| --- | ---: | --- |
| [ZIP train/val](../../../.scratch/g2-fruit-v3/bundle-final/g2-fruit-data.zip) | 3.051.013.691 | `2fb54f3995e6b37e44313687f8e117a248724e9c1ef2226610920354e71e8154` |
| [ZIP test](../../../.scratch/g2-fruit-v3/bundle-final/g2-fruit-test.zip) | 32.539.726 | `461d76d251a0868429be56ec4cacf1ec74ffe25cb61a964b21c7f37ce1fa41e1` |
| [Receipt](../../../.scratch/g2-fruit-v3/bundle-final/bundle-hashes.json) | 5.195 | `1855f75d1656e6e94a3a726703e783f945a84e248c5fddf6e48e132aa7c38cd4` |

8.373 dòng: train 5.973, val_select 1.073, val_calib 1.054, test 273. Trong test có 194 crop quả từ `tom2024` và 79 âm bản. Không có component chung giữa các split theo group, đường dẫn, SHA crop và SHA gốc (kể cả chéo hai cột SHA). Verifier đã băm lại cả hai ZIP và các member ảnh trong manifest, kiểm split/nguồn, số nhóm thực so với bảng quyết định, support của lớp hoãn trong bundle đo và kích thước crop. [Kết quả đầy đủ và bảng lớp × nguồn × split (dòng/nhóm)](verification-output.txt).

[Bảng support theo lớp, nguồn và domain](class-support.md): BER (20 nhóm test), healthy (129) và late blight (11) có đủ support để đưa vào cổng đánh giá sau này. Early blight (2), mold (0) và target spot (0) vẫn có trong bundle nhưng chỉ báo cáo riêng. Âm bản có 68 nhóm test. Sunburn nằm trong danh sách deferred: 16 nhóm train/val và 7 test trong bundle đo, không đủ 20 để giữ lớp. Các lớp có `domain_confounded` cần báo kết quả riêng: BER, EB, mold, target spot và âm bản. `other` là giá trị domain trong manifest, không nhất thiết là cùng điều kiện chụp.

## Gom nhóm và kiểm ảnh

[Biên bản duyệt cụm và cặp gần ngưỡng](regroup-review.md). Ngưỡng cuối: 1501 0.985, leaf 0.985, `tom2024` 0.96. Lần đo có 1.582 khóa override; bản chính thức bỏ 8 khóa chỉ thuộc sunburn và bổ sung liên kết thủ công cho 3 cặp cùng/có khả năng cùng quả (1.578 khóa). Cặp `tom2024` #3 từng nằm ở hai phía train/test trong lần đo, mặc dù các SHA không giao nhau. Đã đối chiếu độc lập trên ZIP cuối: cả ba cặp RF #13, leaf #6 và tom #3 đều chung group và nằm trong train. Kết quả không giao theo định danh chưa chứng minh không còn quả trùng ngoài thực tế.

Đã xem [24 crop early blight](../../../.scratch/g2-fruit-v3/bundle-crops/fruit_early_blight.png) và [24 crop BER](../../../.scratch/g2-fruit-v3/bundle-crops/fruit_blossom_end_rot.png), từ 48 component train khác nhau của `roboflow_1501_v2`, đối chiếu được qua [cells.csv](../../../.scratch/g2-fruit-v3/bundle-crops/cells.csv). Cả hai sheet đều cho thấy toàn quả và vùng tổn thương trong cùng khung; không thấy crop chỉ còn vết bệnh. Median cạnh ngắn trên toàn bộ dòng 1501: healthy **1.100 px**, EB **956 px** (86,9%), BER **1.014 px** (92,2%), đều vượt 80%. Không ảnh nào bị bỏ do `whitebg_failed` ở hai nguồn tách nền. Đây là kiểm crop, không xác nhận chẩn đoán lâm sàng hay mọi quả đều có nhãn đúng.

## Dòng/nhóm theo split

| Lớp | Nguồn | `train` | `val_select` | `val_calib` | `test` |
| --- | --- | ---: | ---: | ---: | ---: |
| `fruit_blossom_end_rot` | `roboflow_1501_v2` | 900/435 | 128/77 | 148/76 | 0/0 |
| `fruit_blossom_end_rot` | `roboflow_tfdd9` | 226/46 | 36/8 | 59/8 | 0/0 |
| `fruit_blossom_end_rot` | `tfdd_v3` | 13/1 | 6/1 | 33/1 | 0/0 |
| `fruit_blossom_end_rot` | `tom2024` | 44/35 | 7/6 | 9/6 | 24/20 |
| `fruit_early_blight` | `roboflow_1501_v2` | 966/378 | 174/66 | 137/66 | 0/0 |
| `fruit_early_blight` | `tom2024` | 1/1 | 1/1 | 1/1 | 3/2 |
| `fruit_healthy` | `leaf_fruit_swtt5wy2pr` | 139/120 | 64/59 | 60/59 | 0/0 |
| `fruit_healthy` | `roboflow_1501_v2` | 1112/725 | 224/128 | 165/127 | 0/0 |
| `fruit_healthy` | `roboflow_tfdd9` | 797/97 | 124/17 | 118/17 | 0/0 |
| `fruit_healthy` | `tfdd_v3` | 29/13 | 14/2 | 11/2 | 0/0 |
| `fruit_healthy` | `tom2024` | 269/222 | 48/39 | 54/39 | 156/129 |
| `fruit_late_blight` | `roboflow_tfdd9` | 232/46 | 28/8 | 49/8 | 0/0 |
| `fruit_late_blight` | `tfdd_v3` | 33/6 | 1/1 | 9/1 | 0/0 |
| `fruit_late_blight` | `tom2024` | 21/19 | 3/3 | 4/3 | 11/11 |
| `fruit_mold` | `roboflow_ripeness_rotten` | 235/85 | 51/15 | 45/15 | 0/0 |
| `fruit_mold` | `roboflow_tfdd9` | 194/36 | 32/7 | 12/6 | 0/0 |
| `fruit_mold` | `tfdd_v3` | 27/3 | 7/1 | 15/1 | 0/0 |
| `fruit_mold` | `yongbo_liu_v1` | 22/8 | 4/2 | 2/1 | 0/0 |
| `fruit_target_spot` | `leaf_fruit_swtt5wy2pr` | 354/328 | 66/58 | 66/57 | 0/0 |
| `not_tomato_fruit` | `g2_leaf_neg` | 172/133 | 28/24 | 28/23 | 26/23 |
| `not_tomato_fruit` | `g2_nonleaf_neg` | 79/51 | 9/9 | 11/9 | 27/20 |
| `not_tomato_fruit` | `leaf_fruit_a4_neg` | 108/102 | 18/18 | 18/18 | 26/25 |

## Adjudication và loại bỏ

Đầu vào chính thức có 943 khóa phải loại: 292 `exclude`, 651 `uncertain`. Một SHA quyết định cho toàn ảnh có thể loại nhiều crop. Tổng 1.070 dòng bị loại, trong đó 392 theo `exclude`, 678 theo `uncertain`. Đối chiếu từng lý do theo nguồn ở [receipt](../../../.scratch/g2-fruit-v3/bundle-final/bundle-hashes.json) và [kết quả duyệt nhãn](adjudication.md).

| Quyết định | Lý do | Dòng bị loại |
| --- | --- | ---: |
| exclude | calyx_only | 101 |
| exclude | license_unclear | 108 |
| exclude | multi_fruit | 72 |
| exclude | not_photo | 52 |
| exclude | not_eb_morphology | 58 |
| exclude | not_lb_morphology | 1 |
| uncertain | ber_secondary_or_unclear | 355 |
| uncertain | eb_lesion_unclear | 142 |
| uncertain | mold_not_visible | 143 |
| uncertain | possible_late_blight | 19 |
| uncertain | lb_unclear | 19 |

Không sửa bảng duyệt gốc khi hoãn sunburn. Bản [exclusion tom chỉ gồm lớp giữ lại](../../../infra/data/fruit-v3/build-inputs/tom2024-active-exclusions.csv) có SHA-256 `be5348b8c3eab4b5bfa1ff4fe17f9263c09eb776f20290b30c3abaebf303df2d`; [override chính thức](../../../infra/data/fruit-v3/build-inputs/group-overrides-without-sunburn.csv) có SHA-256 `f97f4d1670407649443a47c86041779cdd3927ba9cc41acdea39beef6cf6ace4`. Trước khi lọc đã kiểm 38 SHA sunburn trong nguồn tom không có SHA dùng cho lớp active nào khác.

## Cách tái tạo

Chạy từ gốc repo. Chọn thư mục mới và đăng ký inventory trước. Không ghi đè bundle đã kiểm; không truyền manifest hoặc ZIP của v1, không tải dữ liệu lên Colab.

```powershell
$out = '.scratch/g2-fruit-v3/bundle-final'
if (Test-Path $out) { throw 'Chọn thư mục mới; không ghi đè' }
$env:PYTHONHASHSEED='0'
$p='infra/data/fruit-v3'
$d='docs/progress/2026-11-25-g2-fruit-v3'
$ex = @(Get-ChildItem "$p/exclusions/*.csv" | Where-Object Name -ne 'tom2024-test-classes.csv' | ForEach-Object { '--exclusions', $_.FullName })
$ex += '--exclusions', "$p/build-inputs/tom2024-active-exclusions.csv"
.\.venv-dev\Scripts\python.exe -B -u -c 'import cv2,sys; from ai.prepare_fruit import main; cv2.setNumThreads(2); sys.exit(main(sys.argv[1:]))' build `
  --sources "$p/sources.json" --classes "$p/classes.json" --out $out --seed g2-fruit-v3 --min-test-groups 10 `
  --cross-source-dedupe --scene-cluster --leaf-manifest infra/derived/dinov3-colab-v1/train-val.csv `
  --leaf-data-root infra/derived/dinov3-colab-v1/dinov3-colab-input.zip --negative-limit 380 `
  --a4-leaf-trainval-limit 170 --healthy-a4-train-cap 120 --tfdd-raw-dir .scratch/g2-fruit/tfdd-orig-check `
  --group-overrides "$p/build-inputs/group-overrides-without-sunburn.csv" `
  --report-only-class fruit_early_blight --report-only-class fruit_mold --report-only-class fruit_target_spot @ex
.\.venv-dev\Scripts\python.exe -B -I "$d/verify_v3.py" $out --provisional-bundle .scratch/g2-fruit-v3/bundle @ex
```

## Giới hạn cho bước train

- Test là các nhóm giữ riêng của `tom2024`, cùng nguồn với train. Chưa có phép đo chuyển nguồn/vườn mới. Nhãn do AI duyệt ảnh, chưa được chuyên gia bệnh cây xác nhận. Late blight chỉ vừa đủ 11 nhóm; nên công bố support cùng kết quả khi đánh giá.
- EB có gần như toàn bộ train/val trong domain `other`; test chỉ có 2 nhóm. Không suy rộng kết quả EB từ ảnh studio sang ảnh vườn. Mold và target spot chưa có nhóm dương nào trong test này.
- Kiểm grouping theo hash/cảnh không phát hiện được mọi lần chụp lại với góc hoặc nhãn khác. Nhiều cặp review chưa đủ dấu hiệu để nhận dạng. Cache embedding chỉ dùng lại khi giữ nguyên mô hình, crop và hộp đã chọn.
- Không phát hành thương mại dựa trên audit này: nguồn Yongbo còn xung đột điều khoản và các nguồn tổng hợp cần giữ provenance, attribution và lịch sử lọc ảnh bên thứ ba. Không có thay đổi G2 lá, production hay UI.
