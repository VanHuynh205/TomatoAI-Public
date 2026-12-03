# Checkpoint G2-Fruit v3, 26/11/2026 16:40

**Đã đóng sau lần build cuối ngày 26/11.** Phần dưới là trạng thái lịch sử lúc 16:40; không chạy lại các lệnh này trên đầu ra hiện tại. Task 7–9 và review cuối đã có [audit, SHA và lệnh tái tạo](audit.md), [bảng support](class-support.md) và [ledger](progress.md). Bundle chính thức nằm ở `.scratch/g2-fruit-v3/bundle-final`; `.scratch/g2-fruit-v3/bundle` chỉ là lần đo có sunburn.

Plan: `docs/superpowers/plans/2026-11-25-g2-fruit-v3-data.md`. Chi tiết từng bước và mọi ruling ở `progress.md` cùng thư mục (ledger). File này tóm tắt để tiếp tục.

## Trạng thái từng task

| Task | Trạng thái |
| --- | --- |
| 1. `ai/fruit_crop.py` (tách quả khỏi nền trắng) | Xong, 5 test |
| 2. Cấu hình `crop` + `infra/data/fruit-v3/{sources,classes}.json` | Xong, audit exit 0 |
| 3. `collect_fruit_records`, crop toàn quả trong build | Xong |
| 4. `--exclusions`, `--group-overrides` trong build | Xong |
| 5. `ai/fruit_review_sheets.py` + `adjudication-guide.md` | Xong |
| 6. Adjudication 1501/tom2024/mold | Xong (phiên trước) |
| 7. Gom ảnh cùng quả bằng embedding (`ai/fruit_regroup.py`) | Code xong. Lần chạy cuối ĐANG CHẠY nền lúc tạo checkpoint |
| 8. Test = 30% nhóm `tom2024` | Code xong + test; config xong; adjudication tom2024 xong. Còn Step 7–9 (đếm nhóm, `class-support.md`, `domain_confounded`) |
| 9. Build bundle v3, `verify_v3.py`, `audit.md` | `verify_v3.py` đã viết, chưa chạy. Chưa build |
| Final review | Chưa làm |

Kiểm tra cuối cùng đã chạy: `pytest tests/ai/test_prepare_fruit.py tests/ai/test_fruit_crop.py tests/ai/test_fruit_review_sheets.py tests/ai/test_fruit_regroup.py tests/ai/test_cnn_gru_inference.py` → 134 passed, 1 skipped; ruff và mypy sạch trên file đã sửa. Sau đó chỉ thêm `--embedding-cache` và `--source-threshold` vào `ai/fruit_regroup.py` (ruff, mypy sạch; chưa chạy lại pytest).

## Việc đang chạy

Lệnh regroup cuối, ngưỡng theo nguồn (`tom2024` 0.96, `leaf_fruit_swtt5wy2pr` 0.98, `roboflow_1501_v2` 0.985). Bước thu thập ảnh mất khoảng 30 phút; embedding lấy từ cache nên nhanh. Kết quả ghi vào scratchpad của phiên Claude:

- `C:\Users\admin\AppData\Local\Temp\claude\0478258eb2a80c92\68011ebb-80ff-48db-ac1c-31c2482546d2\scratchpad\overrides-final.csv`
- `...\scratchpad\regroup-final\` (gói review `clusters/`, `near-pairs/`)
- `...\scratchpad\regroup-final.out` (dòng JSON tóm tắt)

Scratchpad có thể bị xóa khi khởi động lại máy. Nếu file trên không còn hoặc `regroup-final.out` rỗng, chạy lại (PowerShell, từ gốc repo):

```powershell
$ex = (Get-ChildItem infra/data/fruit-v3/exclusions/*.csv | ForEach-Object { '--exclusions', $_.FullName })
.\.venv-dev\Scripts\python.exe -m ai.fruit_regroup --model-dir .scratch/g2-fruit-v2/colab-results/train/F0/model --sources infra/data/fruit-v3/sources.json --classes infra/data/fruit-v3/classes.json --base-dir . --source roboflow_1501_v2 --source leaf_fruit_swtt5wy2pr --source tom2024 @ex --threshold 0.96 --source-threshold roboflow_1501_v2=0.985 --source-threshold leaf_fruit_swtt5wy2pr=0.98 --source-threshold tom2024=0.96 --out .scratch/g2-fruit-v3/overrides-final.csv --review-dir .scratch/g2-fruit-v3/regroup-final --embedding-cache .scratch/g2-fruit-v3/regroup-embeddings.pt
```

(Nếu ghi vào `.scratch/`, thêm dòng inventory cho `overrides-final.csv` và `regroup-final/**` trước khi chạy.)

## Cảnh báo

- `infra/data/fruit-v3/group-overrides.csv` hiện là kết quả lần 1 (ngưỡng 0.92) và SAI: gom nối chuỗi, 1501 healthy 1500 ảnh còn 6 nhóm. Không build với file này. Ghi đè bằng `overrides-final.csv` sau khi duyệt.
- `regroup-embeddings.pt` (19 MB, `.scratch/g2-fruit-v3/`) là cache embedding F0, nhãn `KEEP_REUSE`. Tạo lại mất khoảng 50 phút CPU.
- Lớp sunburn: khoảng 28 nhóm sau adjudication. Với `test_fraction 0.3` chỉ được khoảng 8 nhóm test (< 10) và khoảng 20 nhóm train. Không tỉ lệ nào trong 0,25–0,4 cho đồng thời ≥ 10 test và ≥ 20 train (cần ≥ 30 nhóm). Dự kiến: sunburn là report-only. Plan Step 8 yêu cầu hỏi người dùng nếu đổi tỉ lệ giúp được; ở đây không giúp được nên không cần hỏi, trừ khi số thật khác.

## Việc tiếp theo, theo thứ tự

1. **Task 7 Step 6.** Đọc `regroup-final.out`: số nhóm sau gom theo (nguồn, lớp) phải gần bảng quét trong `progress.md` (ví dụ 1501 healthy khoảng 1022, tom2024 healthy khoảng 452). Xem `regroup-final/clusters/sheet-*.png` và `near-pairs/sheet-*.png` (`pairs.csv` có cosine). Nếu ổn, chép `overrides-final.csv` đè lên `infra/data/fruit-v3/group-overrides.csv`. Ghi ledger dòng `Task 7: complete`.
2. **Task 8 Step 7–9.** Cách làm đã chốt (chưa ghi ledger): chạy build Task 9 Step 1 một lần, thêm `--report-only-class` cho mọi lớp bệnh. Cờ report-only chỉ bỏ qua bước kiểm số nhóm test, không đổi nội dung bundle. Đếm nhóm từ manifest bundle, viết `class-support.md` (bảng `| \`class_id\` | trainval | test | quyết định | cờ |` — `verify_v3.py` đọc cột thứ 3 làm số nhóm test của `tom2024`), thêm bảng `(class_id, domain)` và cờ `domain_confounded` (>90%). Nếu lớp nào < 20 nhóm train/val thì chuyển vào `deferred` của `classes.json` và build lại. Ghi ruling này vào ledger.
3. **Task 9.** Chạy `.venv-dev/Scripts/python.exe -I docs/progress/2026-11-25-g2-fruit-v3/verify_v3.py .scratch/g2-fruit-v3/bundle`; sinh contact sheet (Step 4); viết `audit.md` (Step 5); cập nhật `docs/research/2026-11-25-g2-fruit-improvement-data.md`.
4. **Final review** theo `superpowers:executing-plans` (tự review, không có subagent), rồi báo cáo "Rulings I made" và "Deferred minors" từ ledger.

## File đã tạo hoặc sửa trong phiên 26/11

- Code: `ai/fruit_crop.py`, `ai/fruit_review_sheets.py`, `ai/fruit_regroup.py`, `ai/prepare_fruit.py`, `ai/cnn_gru_inference.py` (`embed`).
- Test: `tests/ai/test_fruit_crop.py`, `tests/ai/test_fruit_review_sheets.py`, `tests/ai/test_fruit_regroup.py`, `tests/ai/test_prepare_fruit.py`, `tests/ai/test_cnn_gru_inference.py`.
- Dữ liệu: `infra/data/fruit-v3/sources.json` (`test_fraction 0.3` cho `tom2024`), `classes.json`, `exclusions/tom2024-test-classes.csv` (mới), `group-overrides.csv` (sai, xem trên).
- Tài liệu: `progress.md`, `adjudication.md` (mục tom2024), `adjudication-guide.md`, `heldout-survey.md`, `scratch-inventory.csv`, `verify_v3.py`, `sweep_regroup.py`, file này.
