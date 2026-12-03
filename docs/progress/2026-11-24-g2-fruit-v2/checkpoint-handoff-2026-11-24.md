# G2-Fruit v2 — checkpoint handoff

**Thời điểm:** 24/11/2026, khoảng 23:18 UTC+7  
**Run:** `g2-fruit-v2`  
**Notebook:** `ai/notebooks/g2-fruit-v2-colab.ipynb`  
**Colab Drive ID:** `1-Kh2wNaaCtuX858uMzSRXxTcEs0AghtS`  
**Drive folder:** `MyDrive/TomatoAI/g2-fruit-v2/`

## Input đã staging

| Tệp | Bytes | SHA-256 |
|---|---:|---|
| `g2-fruit-code.zip` | 61,239 | `642535f5181b9e09a5015a8520e46fb87fa597cfacd81db8a90623d021c1f573` |
| `g2-fruit-data.zip` | 1,004,460,248 | `a7fc8276c80fd908e97bb2481e6e07fec1e329aafa7fbf897632205efcac645a` |
| `g2-fruit-test.zip` | 1,426,169,642 | `2fc0ebb5ad92f958a0712bdf55d5b2d535c30b42f010a852313ffd2db06e35b5` |

Upload cell đã in `ARCHIVE_READY` cho data/test và `UPLOAD_ALL_VERIFIED` cho code sau khi copy từ Drive. Không cần upload lại ba ZIP.

## Train đã chạy

- Preflight pass trên Tesla T4, 15.6 GB VRAM, Python 3.13.16, torch `2.14.1+cu130`.
- F0: đủ 22/22 epoch; best epoch 11/raw; temperature `0.874377`; threshold `0.979112`; guardrail val pass.
- F2: checkpoint cuối được ghi ở epoch 14/22, `global_step=2183`; best epoch 13/EMA; `best_s_select=0.904693`; không thấy lỗi trong output Colab.
- Drive đã có `F2/last.pt` khoảng 469.2 MB và `F2/history.json` khoảng 7 KB. F0 cũng đã có `last.pt`, `history.json` và best checkpoint.
- Colab hết hạn mức miễn phí; runtime không còn GPU. Không chạy eval.

## Chưa hoàn thành

- Chưa có marker `G2_FRUIT_PHASE1_FROZEN`.
- Chưa tạo hoặc tải `g2-fruit-train-results.zip` về `.scratch/g2-fruit-v2/colab-results/`.
- Chưa chạy cell eval; chưa mở test v2; chưa có `G2_FRUIT_PHASE2_DONE`.
- Chưa chạy validator, parity hoặc gate promote/no-promote.

## Cảnh báo resume

Lần kiểm tra Drive sau khi runtime hết chỉ thấy `F2/last.pt` và `F2/history.json`; tìm kiếm Drive chưa thấy `best-epoch-13-ema.pt`. Code train yêu cầu file best được `last.pt` tham chiếu và kiểm SHA trước khi `--resume`. Vì vậy chưa tuyên bố checkpoint F2 resume đã hợp lệ.

Khi mở phiên sau:

1. Mount đúng Drive.
2. Kiểm tra `F2/last.pt`, `F2/history.json` và `F2/best-epoch-13-ema.pt` (hoặc file best mà `last.pt` tham chiếu).
3. Nếu best file tồn tại và SHA khớp, chạy preflight → upload cell → train cell. Cell train sẽ dùng `--resume`; không train lại các epoch đã ghi.
4. Nếu best file thiếu, kiểm tra Thùng rác/lịch sử Drive trước khi chạy. Không tự tạo best giả từ `last.pt`.
5. Chỉ sau khi có `G2_FRUIT_PHASE1_FROZEN` và kiểm SHA/frozen/export mới chạy eval.

## Dùng tài khoản Colab khác

Có thể dùng tài khoản Colab khác mà không tải lại dữ liệu:

- Chia sẻ thư mục `TomatoAI/g2-fruit-v2/` cho tài khoản mới với quyền Editor, rồi mount Drive của tài khoản mới.
- Notebook hiện trỏ cứng tới `/content/drive/MyDrive/TomatoAI/g2-fruit-v2/`. Nếu thư mục xuất hiện dưới `Shared drives` hoặc `Shared with me`, cần tạo shortcut vào `MyDrive/TomatoAI/g2-fruit-v2/` hoặc sửa biến `drive_dir` trong cell upload/train cho đúng đường dẫn.
- Cách an toàn nhất là giữ nguyên thư mục gốc, chia sẻ quyền Editor và không tạo bản copy thứ hai của ZIP/checkpoint. Copy toàn bộ sang Drive mới cũng được nhưng cần thêm dung lượng và phải kiểm SHA lại.
