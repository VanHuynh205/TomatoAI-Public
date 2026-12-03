# Duyệt nhóm quả, 26/11/2026

Kết quả ở đây đếm cụm embedding theo (nguồn, lớp), chưa gộp theo cảnh SIFT, hash hay ảnh trùng xuyên nguồn. Đếm nhóm dùng cho chia tập phải lấy từ manifest sau build.

| Nguồn | Ngưỡng cuối | Ảnh trong cụm không đơn | Cụm không đơn | Cụm lớn nhất |
| --- | ---: | ---: | ---: | ---: |
| `roboflow_1501_v2` | 0.985 | 1.331 | 471 | 39 |
| `leaf_fruit_swtt5wy2pr` | 0.985 | 101 | 47 | 6 |
| `tom2024` | 0.96 | 150 | 60 | 9 |

Nguồn leaf ở 0.98 có 65 ảnh trong cùng một cụm healthy. Lượt quét cũ chia 499 ảnh thành 252 ảnh có nhãn trong manifest v2 và 247 ảnh không khớp manifest nên không thấy chuỗi nối hai phần. Ở nấc 0.985, nhóm lớn nhất còn 6. Không thay đổi ngưỡng hai nguồn còn lại. CSV đầu vào lần build đo có SHA-256 `78d44501c22e6328e686172ce4fb0096902959d75da1a2ab77d054e607607fcd`.

## Kết quả xem ảnh

Số cặp tính theo ID trong `pairs.csv`, bắt đầu từ 0. Phải tra (source, SHA) trong `review.csv` để tìm ô: một ảnh xuất hiện trong hai cặp chỉ có một ô trên sheet. Ô phản quang của đèn studio chưa đủ để nhận cùng quả; căn cứ là tổ hợp vết riêng, đài hoa và hình dạng.

| Gói | Cùng hoặc có khả năng cùng | Khác hoặc có khả năng khác | Chưa rõ |
| --- | --- | --- | --- |
| [Mẫu chung](../../../.scratch/g2-fruit-v3/regroup-accepted-review/candidate/regroup-final/near-pairs/pairs.csv) (19 RF, 1 leaf) | 13 | 1, 2, 3, 4, 5, 8, 10, 11, 16, 18 | 0, 6, 7, 9, 12, 14, 15, 17, 19 |
| [Leaf 0.985](../../../.scratch/g2-fruit-v3/regroup-accepted-review/leaf-0985/near-pairs/pairs.csv) | 6 | 5, 7, 9, 10, 12, 14, 17 | 0, 1, 2, 3, 4, 8, 11, 13, 15, 16, 18, 19 |
| [tom2024 0.96](../../../.scratch/g2-fruit-v3/regroup-accepted-review/tom-096/near-pairs/pairs.csv) | 3 | 4, 8, 16, 17, 19 | 0, 1, 2, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 18 |

- RF #13: cùng vết BER sẫm có đầu nhọn, cùng vết cọ nhạt và các chấm phía trên; đài hoa cũng khớp khi đổi góc. Leaf #6: vết bầu dục tối nhạt màu ở mép trên, đài hoa phía đối diện. Tom #3: quả xanh có múi, cuống dựng và lá đài cong trên nền đất. Ba cặp này không chung cụm embedding. Kiểm tra split sau các bước gộp còn lại trước khi dùng bundle.
- Mẫu chung gồm 20 cụm (53 ô, 2–5 ảnh/cụm), không thấy cặp gộp sai rõ ràng. Hai cụm chưa rõ: RF `2-13/2-14`, tom `2-23/3-0`. Mẫu không chứa cụm lớn nhất của bất kỳ nguồn nào.
- Riêng leaf sau lần sửa, 12/20 cụm có dấu hiệu cùng quả, 8 chưa rõ; không có cụm nào cho thấy hai quả khác nhau rõ ràng. Trong gói cặp, cosine từ 0.9154 đến 0.9618: không cặp nào sát 0.985 trong khoảng 0.005. Ngưỡng chưa chứng minh đã nhận đủ các góc chụp.
- Bổ sung mẫu riêng cho tom vì mẫu chung không có ảnh từ nguồn test. 14/20 cặp tom chưa đủ dấu hiệu nhận dạng trên thumbnail. Kể cả khi không trùng SHA hay component giữa các split, vẫn có thể sót những góc chụp của cùng quả.

Đối chiếu manifest lần đo: hai đầu RF #13 và leaf #6 đều ở train nhưng mang ID nhóm khác nhau; tom #3 có một ảnh train và một ảnh test. Lần build đo không được dùng để đánh giá. Trong override cho lần build chính thức, nối cả hai đầu và các thành viên đang liên thông của ba cặp trước khi chia lại với cùng seed, không đổi nhãn. Kích thước sau nối: RF #13 = 4, leaf #6 = 2, tom #3 = 3. Kiểm lại group và split trên ZIP cuối.

Không có gói nào có hơn 2/20 cặp xác nhận cùng quả, nên không hạ ngưỡng 0.02. Không dùng dự đoán lớp, chọn mô hình hoặc đo độ chính xác trên test ở bước này.
