# Adjudication G2-Fruit v3 (Task 6)

Ngày: 26/11/2026. Người quyết định: `claude-visual` (Claude duyệt ảnh trên contact sheet). Không có người chuyên môn bệnh cây tham gia.

## Giới hạn cần đọc trước

- Đây là duyệt bằng mắt của AI trên ô ảnh 150 px, không phải giám định của chuyên gia. Quyết định dựa trên hình thái nhìn thấy, không có xét nghiệm.
- Mỗi ô là một ảnh gốc (`source`, `original_sha256`), lấy crop đầu tiên của ảnh đó. Quyết định áp cho mọi box của ảnh. Đã kiểm 11 ảnh nhiều box trong `eb-1501` và `mold-yongbo` có quyết định khác `keep`: các box còn lại cũng mơ hồ, nên giữ nguyên quyết định.
- `uncertain` được build xử lý như `exclude` (plan v3, dòng 19). Vì vậy tiêu chí `uncertain` rộng sẽ làm mất dữ liệu thật. Chỗ nào ranh giới, tôi nghiêng về `uncertain` cho EB và mold, nghiêng về `keep` cho BER khô.
- Nguồn chưa duyệt: BER của `tom2024`, `roboflow_tfdd9`, `tfdd_v3`; mold của `tfdd_v3`; late blight, healthy, sunburn, target spot. Plan v3 không đưa các gói này vào Task 6.

## Cách làm

Contact sheet sinh bằng [make_review_packs.py](make_review_packs.py) từ bundle v2 (`.scratch/g2-fruit-v2/colab-bundle`). Quyết định ghi tay theo sheet/ô trong [adjudication-decisions.txt](adjudication-decisions.txt). [write_exclusions.py](write_exclusions.py) ghép quyết định với `index.csv` của từng gói và ghi `infra/data/fruit-v3/exclusions/<gói>.csv`. CSV có cả dòng `keep` để kiểm lại; `load_exclusions` của Task 4 bỏ qua dòng `keep` và các cột `sheet,cell,reviewer`.

Lệnh tái tạo (từ gốc repo):

```powershell
.venv-dev\Scripts\python.exe -I docs\progress\2026-11-25-g2-fruit-v3\make_review_packs.py <packs_dir>
.venv-dev\Scripts\python.exe -I docs\progress\2026-11-25-g2-fruit-v3\write_exclusions.py <packs_dir> docs\progress\2026-11-25-g2-fruit-v3\adjudication-decisions.txt infra\data\fruit-v3\exclusions
```

## Tiêu chí đã dùng

| Gói | `exclude` | `uncertain` |
| --- | --- | --- |
| `eb-1501` | `calyx_only`: vùng gán nhãn chỉ là đài hoa khô, không thấy vết bệnh | `eb_lesion_unclear`: đài hoa che vết bệnh, vết nứt/lỗ thủng, mờ, dải quá hẹp |
| `eb-tom2024` (gồm `tom2024`, `tfdd_v3`) | `not_eb_morphology`: chỉ có đốm nhỏ, nổi, không vòng đồng tâm | `eb_lesion_unclear`: đốm lớn hơn nhưng không rõ vòng; `possible_late_blight`: 19 ảnh `tfdd_v3` là cùng hai quả thối nâu toàn bộ |
| `ber-1501` | — | `ber_secondary_or_unclear`: chỉ có sẹo đầu hoa trắng, mảng nhạt lan tỏa, sợi/lông trắng nghi nấm thứ cấp, vết dạng ren, dải quá hẹp hoặc mờ |
| `mold-roboflow`, `mold-yongbo` | `license_unclear` (watermark iStock, Getty, Shutterstock, Alamy, Dreamstime, Bigstock, 123RF, chữ ký tác giả), `multi_fruit` (crop chứa nhiều quả), `not_photo` (ảnh ghép "Before/After", crop quá nhỏ hoặc nhòe không nhận ra quả) | `mold_not_visible`: quả nâu/nhăn/nứt không thấy mốc, vết vòng đồng tâm giống bệnh khác, quả cắt đôi, mốc chỉ ở đài hoa còn quả trông lành |

Với BER, tiêu chí được chỉnh sau khi xem gói đầy đủ: vết nhạt màu xám khô có viền sẫm được giữ vì đó là vết BER đã khô. Lượt duyệt mẫu 120 ảnh dùng tiêu chí chặt hơn (mọi mảng nhạt đều `uncertain`).

## Kết quả

| Gói | Ảnh | keep | exclude | uncertain | Loại bỏ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eb-1501` | 1492 | 1277 | 101 | 114 | 14,4% |
| `eb-tom2024` | 102 | 6 | 58 | 38 | 94,1% |
| `ber-1501` | 1500 | 1175 | 0 | 325 | 21,7% |
| `mold-roboflow` | 712 | 476 | 129 | 107 | 33,1% |
| `mold-yongbo` | 46 | 28 | 0 | 18 | 39,1% |

Chi tiết theo nguồn: `eb-tom2024` gồm `tom2024` 6 keep / 58 exclude / 19 uncertain và `tfdd_v3` 19 uncertain. `mold-roboflow` gồm `roboflow_ripeness_rotten` 297 / 94 / 89 và `roboflow_tfdd9` 179 / 35 / 18.

`eb-1501`: 101 ảnh chỉ có đài hoa là 6,8% số ảnh EB của nguồn này, cao hơn mức tối thiểu 3,8% ước lượng trong báo cáo dữ liệu.

Quy tắc mở rộng BER (plan Task 6 Step 3): mẫu 120 ảnh có 32 `uncertain` (26,7%, trên ngưỡng 10%), nên đã duyệt toàn bộ 1500 ảnh. So mẫu với lượt đầy đủ trên cùng 120 ảnh: 108 ảnh trùng quyết định (90%). 10 ảnh từ `uncertain` thành `keep` do tiêu chí BER nới ra, 2 ảnh từ `keep` thành `uncertain`. Không ghi CSV riêng cho mẫu vì mọi ảnh mẫu đều nằm trong `ber-1501.csv`.

## Ảnh hưởng tới số nhóm (ước lượng từ nhóm v2)

Đếm theo cột `group` của bundle v2, trước và sau khi bỏ `exclude` + `uncertain`. Build v3 sẽ gom nhóm lại (Task 3, Task 7), nên số thật sẽ khác.

| Lớp | Nguồn | Nhóm trước | Nhóm sau |
| --- | --- | ---: | ---: |
| early blight | `roboflow_1501_v2` | 633 | 515 |
| early blight | `tom2024` | 67 | 5 |
| early blight | `tfdd_v3` | 3 | 0 |
| BER | `roboflow_1501_v2` | 827 | 702 |
| mold | `roboflow_ripeness_rotten` | 183 | 107 |
| mold | `roboflow_tfdd9` | 62 | 49 |
| mold | `yongbo_liu_v1` | 20 | 11 |

Hệ quả quan trọng nhất: sau adjudication, early blight còn khoảng 520 nhóm, trong đó 515 nhóm (99%) đến từ ảnh studio nền trắng của 1501. Lớp này sẽ bị gắn cờ `domain_confounded` (ngưỡng 90%) và không có ảnh đồng ruộng nào đủ để test. Muốn model nhận ra EB ngoài studio thì phải bổ sung ảnh EB trên quả từ nguồn khác; adjudication không tự sửa được chuyện này.

Hầu hết ảnh EB của `tom2024` là quả xanh có nhiều đốm nhỏ, nổi, không vòng. Hình thái đó gần với đốm vi khuẩn hơn là early blight. Kết luận này cần người chuyên môn xác nhận trước khi dùng để nói về chất lượng nhãn của bộ TOM2024.

## `tom2024`: các lớp dùng làm test (plan Task 8 Step 6)

Duyệt ngày 26/11/2026, người quyết định `claude-visual`, cùng giới hạn như các gói trên: không có người chuyên môn bệnh cây. Gói sinh bằng `python -m ai.fruit_review_sheets --source tom2024` với cấu hình v3, nên mỗi ô là đúng crop build v3 sẽ ghi. Khóa có `box_index`. File: `infra/data/fruit-v3/exclusions/tom2024-test-classes.csv`; cột `sheet` ghi `<lớp>:<số sheet>` để phân biệt các gói.

| Lớp | Phạm vi | Ô | keep | exclude | uncertain | Tỉ lệ bỏ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BER | toàn bộ | 114 | 84 | 0 | 30 | 26,3% |
| late blight | toàn bộ | 59 | 39 | 1 | 19 | 33,9% |
| sunburn | toàn bộ | 38 | 32 | 0 | 6 | 15,8% |
| healthy | mẫu 60 nhóm | 60 | 57 | 3 | 0 | 5,0% |

Healthy bỏ 5%, dưới ngưỡng 10%, nên không duyệt toàn bộ. Ba ô bị loại là crop chứa hai hoặc ba quả lớn (`multi_fruit`).

Lý do bỏ chính:

- BER: mảng nhạt nhăn không có vết sẫm (giống cháy nắng hoặc BER đã khô hẳn), vết nằm ở đầu cuống ngay dưới đài hoa (không phải đầu hoa), mảng nâu nhờn trên quả xanh (gần mốc sương hơn), lông trắng nghi nấm thứ cấp, crop mờ hoặc quá nhỏ.
- Late blight: quả đã thối, nhăn hoặc lộ đài hoa, vết nứt sần, nhiều quả bị cành che, ảnh mờ. Một ô có lớp mốc xám rõ nên `exclude` / `not_lb_morphology`.
- Sunburn: quả nhạt màu đều, không thấy mảng cháy riêng; một ô có nhiều chấm nâu trên mảng nhạt.

Hệ quả cho test: tỉ lệ bỏ cao ở BER và late blight làm giảm số nhóm test của hai lớp này so với ước lượng trong plan. Số nhóm thật tính ở `class-support.md` sau khi build gom nhóm.
