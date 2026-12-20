---
name: Tomato Desktop
description: Sổ tay đối chiếu ảnh lá cà chua và đọc hướng dẫn chăm sóc có nguồn.
colors:
  paper: "#f5f1e6"
  sheet: "#fffcf3"
  field: "#ecefe0"
  ink: "#262b20"
  muted: "#575c49"
  line: "#ccceba"
  line-strong: "#7b856c"
  green: "#314b2d"
  green-deep: "#233d23"
  tomato: "#9b392a"
  caution: "#724719"
  focus: "#126b92"
  error: "#842d29"
  error-background: "#f7e5dc"
typography:
  headline:
    fontFamily: 'Cambria, "Times New Roman", serif'
    fontSize: "clamp(2rem, 3.6vw, 3rem)"
    fontWeight: 400
    lineHeight: 1.08
    letterSpacing: "-0.03em"
  title:
    fontFamily: 'Cambria, "Times New Roman", serif'
    fontSize: "clamp(1.55rem, 2.6vw, 2rem)"
    fontWeight: 400
    lineHeight: 1.18
  body:
    fontFamily: '"Segoe UI", system-ui, sans-serif'
    lineHeight: 1.55
  secondary:
    fontSize: "0.875rem"
rounded:
  sheet: "0 0 13px 13px"
  picker: "8px"
  button: "7px"
components:
  button-primary:
    backgroundColor: "{colors.green}"
    textColor: "#fffdf5"
    rounded: "{rounded.button}"
    width: "100%"
  file-picker:
    backgroundColor: "#f7f7ec"
    textColor: "{colors.green-deep}"
    rounded: "{rounded.picker}"
  reading-panel:
    backgroundColor: "{colors.sheet}"
    rounded: "{rounded.sheet}"
  error-message:
    backgroundColor: "{colors.error-background}"
    textColor: "{colors.error}"
    rounded: "{rounded.button}"
---

# Sổ tay cà chua

Giao diện đặt ảnh người dùng cạnh trang đối chiếu, theo cách bố trí của một sổ tay thực địa. Nền giấy ấm và đường kẻ mảnh tách các phần. Cambria dùng cho tên trang, tên vùng và kết quả nhận diện. Segoe UI dùng cho thao tác, hướng dẫn và dữ liệu nguồn. Các phông chữ lấy từ hệ thống.

## Bố cục

Tiêu đề “Sổ tay cà chua” và lời giới thiệu nằm cùng hàng khi đủ chỗ. Khung rộng tối đa 74rem. Cột ảnh nền xanh xô thơm bám cách mép trên 1rem khi cửa sổ rộng từ 761px và cao từ 700px. Ở 760px trở xuống, cột đọc nằm dưới cột ảnh. Đoạn văn và danh sách rộng tối đa 69ch. Các nhóm nội dung cách nhau bằng khoảng trắng và đường kẻ mảnh. Biểu tượng SVG nội tuyến dùng nét tròn 1,75px.

## Chọn ảnh và đọc kết quả

- Chọn hoặc thả ảnh vào vùng nét đứt. Vùng này đổi nền và viền khi kéo ảnh vào. Nếu tệp bị từ chối, giao diện giữ ảnh và kết quả trước đó. Tab từ ô chọn ảnh đi thẳng tới nút Nhận diện cao tối thiểu 48px.
- Huy hiệu bên cạnh tên kết quả cho biết nhóm bệnh, sâu hại, lá khỏe hoặc chưa rõ. Thanh xanh đơn sắc biểu thị điểm xếp hạng nhãn của mô hình. Cảnh báo của mô hình luôn hiện bên ngoài bảng điểm thu gọn.
- Thẻ chăm sóc chỉ hiện khi mã lớp và phiên bản tri thức khớp với kết quả. Nếu lệch, giao diện báo lỗi và giữ kết quả nhận diện.

## Thẻ chăm sóc

Sáu liên kết dẫn tới dấu hiệu, ba nhóm việc chăm sóc, thuốc và nguồn. Nút Mở tất cả hoặc Thu gọn nằm ngoài thanh điều hướng và chỉ tác động tới ba nhóm việc. Cắt tỉa và vệ sinh mở sẵn, gồm cả hướng dẫn chung có nhãn riêng. Dinh dưỡng và IPM mở sẵn khi từng nhóm có đúng một việc. Chọn liên kết sẽ mở nhóm trước khi chuyển tiêu điểm và cuộn.

Dấu hiệu, cảnh báo kiểm nhãn và thời gian cách ly (PHI), giới hạn và danh sách nguồn luôn hiện. Mỗi mục thuốc ghi trạng thái PHI. Chỉ mục đã đối chiếu nhãn mới hiện số ngày. Tab từ tiêu đề Nguồn tham khảo đi thẳng tới liên kết đầu tiên. Mỗi nguồn có phạm vi địa lý, huy hiệu VN hoặc Quốc tế khi có dữ liệu và phần quyền sử dụng mở riêng.

## Chuyển động và bàn phím

GSAP đưa ảnh xem trước vào trong 240ms. Phần tên kết quả và điểm xuất hiện theo thứ tự trong khoảng 320ms, lấy ý tưởng từ Animated Content của React Bits và kích hoạt khi có dữ liệu mới. Trạng thái xử lý có chấm nháy tối đa hai nhịp đi cùng thông báo chữ.

Khi người dùng chọn một mục hoặc nguồn trong thẻ chăm sóc, tiêu điểm chuyển đến đích và Lenis cuộn tới đó trong 320ms. GSAP ticker điều khiển vòng khung hình của Lenis trong lúc cuộn và được tháo khi hoàn tất hoặc bị ngắt. Cuộn bằng lăn chuột và chạm dùng hành vi trình duyệt. Khi bật giảm chuyển động, ảnh và kết quả hiển thị ngay, liên kết cuộn tức thì và chấm trạng thái đứng yên. Viền tiêu điểm 3px phục vụ thao tác bàn phím, kể cả trên vùng chọn ảnh.

Các thư viện chạy từ gói cục bộ. Nội dung, nguồn và trạng thái có thể đọc khi chuyển động kết thúc hoặc bị tắt.

Nguồn tham khảo về chuyển động: [React Bits Animated Content](https://reactbits.dev/animations/animated-content), [GSAP matchMedia](https://gsap.com/docs/v3/GSAP/gsap.matchMedia/), [Lenis](https://github.com/darkroomengineering/lenis#readme).
