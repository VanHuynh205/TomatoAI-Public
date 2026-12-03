# Hướng dẫn adjudication G2-Fruit v3

Áp dụng cho mọi gói review sinh bằng `python -m ai.fruit_review_sheets`. Mỗi ô trên `sheet-NNN.png` có nhãn `<sheet>-<cell>`, khớp một dòng trong `review.csv`. Ô là đúng crop mà build v3 sẽ ghi.

## Cách điền `review.csv`

- `decision`: chỉ một trong `keep`, `exclude`, `uncertain`. Build xử lý `uncertain` như `exclude` và đếm riêng.
- `reason`: bắt buộc khi `exclude` hoặc `uncertain`. Dùng mã ở các mục dưới, không tự đặt mã mới nếu đã có mã phù hợp.
- `reviewer`: tên người quyết định. Nếu không có người chuyên môn bệnh cây, ghi `nhom` (hoặc `claude-visual` khi Claude duyệt), và ghi giới hạn này vào `adjudication.md`.
- Không đổi nhãn. Ảnh sai lớp thì `exclude`, không chuyển sang lớp khác.
- Chép file đã điền sang `infra/data/fruit-v3/exclusions/<gói>.csv`. `load_exclusions` báo lỗi nếu còn dòng chưa có `decision`.

## Early blight (`fruit_early_blight`)

Ảnh tham chiếu: [A_test_EB_1501.png](../../research/2026-11-25-g2-fruit-crop-review/A_test_EB_1501.png) (1501, studio), [D_train_EB_field.png](../../research/2026-11-25-g2-fruit-crop-review/D_train_EB_field.png) (ảnh vườn), [J_fruitbox_eb_fails.png](../../research/2026-11-25-g2-fruit-crop-review/J_fruitbox_eb_fails.png).

- `keep`: vết lõm sẫm, khô, thường có vòng đồng tâm, thường gần cuống (mô tả của UC IPM).
- `exclude` / `calyx_only`: chỉ thấy đài hoa khô, không thấy vết bệnh trên quả.
- `exclude` / `not_eb_morphology`: chỉ có đốm nhỏ, nổi, không vòng (gần đốm vi khuẩn hơn).
- `uncertain` / `eb_lesion_unclear`: đài hoa che vết, vết nứt hoặc lỗ thủng, ảnh mờ, crop quá hẹp.

## Thối đuôi quả (`fruit_blossom_end_rot`)

Ảnh tham chiếu: [B_test_BER_1501.png](../../research/2026-11-25-g2-fruit-crop-review/B_test_BER_1501.png), [E_train_BER_rf.png](../../research/2026-11-25-g2-fruit-crop-review/E_train_BER_rf.png), [F_train_BER_tom.png](../../research/2026-11-25-g2-fruit-crop-review/F_train_BER_tom.png).

- `keep`: vết sẫm ở đầu hoa hoặc thân quả, không có mốc. Vết xám nhạt, khô, có viền sẫm cũng là BER đã khô, giữ.
- `uncertain` / `ber_secondary_or_unclear`: chỉ có sẹo đầu hoa trắng không có vết sẫm, mảng nhạt lan tỏa, sợi hoặc lông trắng nghi nấm thứ cấp, crop quá nhỏ hoặc nhòe.

## Mốc (`fruit_mold`)

Ảnh tham chiếu: [G_train_MOLD_rf.png](../../research/2026-11-25-g2-fruit-crop-review/G_train_MOLD_rf.png).

- `keep`: thấy rõ lớp mốc (xám, trắng, xanh) trên quả.
- `exclude` / `license_unclear`: watermark hoặc ảnh stock (iStock, Getty, Shutterstock, Alamy, Dreamstime, Bigstock, 123RF, chữ ký tác giả).
- `exclude` / `multi_fruit`: crop chứa hơn một quả mà không rõ quả nào bệnh.
- `exclude` / `not_photo`: hình vẽ, ảnh ghép "Before/After", crop quá nhỏ hoặc nhòe không nhận ra quả.
- `uncertain` / `mold_not_visible`: quả nâu, nhăn hoặc nứt nhưng không thấy mốc; vết vòng đồng tâm giống bệnh khác; quả cắt đôi; mốc chỉ ở đài hoa.

## Mốc sương (`fruit_late_blight`)

Dùng cho Task 8 Step 6 (`tom2024`).

- `keep`: mảng nâu sẫm hoặc nâu ô liu, bóng nhờn, cứng, thường ở vai quả, bề mặt còn nguyên.
- `uncertain` / `lb_unclear`: vết nâu nhỏ không rõ hình dạng, ảnh mờ.
- `exclude` / `not_lb_morphology`: vết rõ ràng là bệnh khác (vòng đồng tâm lõm kiểu early blight, vết đầu hoa kiểu BER, mốc xám).

## Cháy nắng (`fruit_sunburn`)

Dùng cho Task 8 Step 6 (`tom2024`).

- `keep`: mảng trắng, vàng nhạt hoặc da giấy ở phía quả hướng nắng, không có mốc.
- `uncertain` / `sunburn_unclear`: mảng nhạt nhưng không rõ do nắng hay do chín không đều.
- `exclude` / `not_sunburn_morphology`: vết sẫm, lõm hoặc có mốc.

## Quả lành (`fruit_healthy`)

Ảnh tham chiếu: [C_test_HEAL_1501.png](../../research/2026-11-25-g2-fruit-crop-review/C_test_HEAL_1501.png).

- `keep`: không có vết bệnh nhìn thấy. Màu xanh, chín dở, chín đều hợp lệ.
- `exclude` / `visible_lesion`: thấy vết bệnh hoặc mốc.
- `exclude` / `multi_fruit`: crop chứa nhiều quả chiếm phần lớn khung.
