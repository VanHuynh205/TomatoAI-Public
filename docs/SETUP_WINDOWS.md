# Cài Tomato Desktop trên Windows x64

Ứng dụng dùng **G2-Leaf v4 (`G2_v4_B_fresh384`, ConvNeXt-Tiny + Axial-BiGRU, `384 px`)** trên CPU. Cài Microsoft Edge WebView2 Evergreen Runtime và .NET Framework 4.6.2 trở lên trước khi mở ứng dụng. [WebView2 Evergreen](https://developer.microsoft.com/en-us/microsoft-edge/webview2/)

## Thay đổi setup so với bản `v0.1.0`

- **Đường dẫn bundle mặc định mới:** `ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/` (thay cho `ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/`).
- **Tệp tải trọng số mới:** `TomatoDesktop-G2-v4-model.zip` tại [Release `v0.3.0-g2-leaf-v4-care-v1.1`](https://github.com/VanHuynh205/TomatoAI-Public/releases/tag/v0.3.0-g2-leaf-v4-care-v1.1).
- **Nhãn hiển thị trên giao diện:** `G2 · 30/11/2026` (ảnh đầu vào `384 px`, ngưỡng `0.7506`, nhiệt độ `1.4411`).
- Các yêu cầu nền tảng (`uv`, CPython `3.12.14` x64, Node.js `26+`, WebView2 Evergreen, `desktop/requirements-runtime-cpu.lock`) **giữ nguyên như trước**.

## Chạy từ mã nguồn

Cài `uv` để lấy CPython 3.12.14 x64 và dependency CPU theo lockfile. [Hướng dẫn cài uv](https://docs.astral.sh/uv/getting-started/installation/)

```powershell
git clone https://github.com/VanHuynh205/TomatoAI-Public.git
Set-Location TomatoAI-Public
```

Tải `TomatoDesktop-G2-v4-model.zip` cùng `SHA256SUMS.txt` từ [Release `v0.3.0-g2-leaf-v4-care-v1.1`](https://github.com/VanHuynh205/TomatoAI-Public/releases/tag/v0.3.0-g2-leaf-v4-care-v1.1). Kiểm tra checksum bằng `Get-FileHash .\TomatoDesktop-G2-v4-model.zip -Algorithm SHA256`, sau đó giải nén ZIP vào **gốc repo** để đặt đủ ba tệp trong thư mục sau:

```text
ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/
  cnn-gru-release.json
  leaf-classifier.json
  model.safetensors
```

```powershell
./Start.ps1
# Kiểm môi trường và bundle đã cài, rồi thoát.
./Start.ps1 -CheckOnly
```

Bootstrap dùng `.venv-runtime` và giao diện đã build trong `frontend/dist/`. Nếu máy giới hạn chạy PowerShell script, các lệnh sau cài cùng lock và mở app:

```powershell
uv venv .venv-runtime --python 3.12.14
uv pip sync --python .venv-runtime/Scripts/python.exe --torch-backend cpu desktop/requirements-runtime-cpu.lock
& ./.venv-runtime/Scripts/python.exe -m desktop
```

Nếu báo thiếu bundle, kiểm tra đường dẫn `ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384/` và đủ 3 tệp. Nếu lỗi xác thực checksum, tải lại ZIP đúng phiên bản. Nếu báo thiếu WebView2, cài Evergreen Runtime rồi chạy lại.

## Chạy app có sẵn

1. Tải `TomatoDesktop-Windows-x64-g2-v4.zip` và `SHA256SUMS.txt` từ [Release `v0.3.0-g2-leaf-v4-care-v1.1`](https://github.com/VanHuynh205/TomatoAI-Public/releases/tag/v0.3.0-g2-leaf-v4-care-v1.1).
2. Chạy `Get-FileHash .\TomatoDesktop-Windows-x64-g2-v4.zip -Algorithm SHA256`. Chuỗi băm phải trùng dòng mang cùng tên ZIP trong `SHA256SUMS.txt`.
3. Giải nén toàn bộ ZIP và mở `TomatoDesktop\TomatoDesktop.exe`. Giữ `_internal/` và `release-manifest.json` cùng thư mục với EXE.
4. Chọn ảnh JPEG, PNG, WebP hoặc BMP rồi bấm **Nhận diện**. Ứng dụng hiển thị nhãn mô hình `G2 · 30/11/2026` (`G2_v4_B_fresh384`, `384 px`) và tri thức `care-v1.1`. Kết quả dưới ngưỡng hiển thị gợi ý cần đối chiếu (chỉ mở thẻ chăm sóc khi người dùng chủ động bấm).

Windows có thể hiện cảnh báo nếu EXE chưa ký Authenticode. Đối chiếu nguồn tải và checksum trước khi quyết định chạy. Máy đã có WebView2 Evergreen có thể suy luận offline; các liên kết nguồn chăm sóc mở qua trình duyệt ngoài.

## Phát triển và kiểm thử

Dùng Node.js 26 trở lên cho frontend. Duy trì môi trường phát triển riêng với runtime:

```powershell
uv venv .venv-dev --python 3.12.14
uv pip sync --python .venv-dev/Scripts/python.exe --torch-backend cpu desktop/requirements-runtime-cpu.lock
uv pip install --python .venv-dev/Scripts/python.exe pytest ruff mypy opencv-python==5.0.0.93 transformers==4.57.6
npm --prefix frontend ci
npm --prefix frontend run typecheck
npm --prefix frontend run api:check
npm --prefix frontend test
npm --prefix frontend run build
& ./.venv-dev/Scripts/python.exe -m pytest tests/test_public_release.py backend/tests desktop/tests
```

E2E Chromium dùng fixture cục bộ và khởi động máy chủ ở `127.0.0.1:8765`:

```powershell
$env:TOMATO_E2E_SESSION_TOKEN = [guid]::NewGuid().ToString('N')
$env:TOMATO_E2E_PYTHON = (Resolve-Path .venv-dev/Scripts/python.exe).Path
Push-Location frontend
npx --no-install @e2e-dev/web install chromium
npx --no-install e2e run
Pop-Location
```

Chạy E2E với model thật `G2_v4_B_fresh384` (sau khi đã giải nén `TomatoDesktop-G2-v4-model.zip`):

```powershell
$env:TOMATO_E2E_SESSION_TOKEN = [guid]::NewGuid().ToString('N')
$env:TOMATO_E2E_PYTHON = (Resolve-Path .venv-dev/Scripts/python.exe).Path
$env:TOMATO_E2E_MODEL_DIR = (Resolve-Path ai/artifacts/g2-leaf-v4-20261130-g2_v4_b_fresh384).Path
$env:TOMATO_E2E_REQUIRE_TRAINED = "1"
$env:TOMATO_E2E_LEAF_IMAGE = 'D:\anh-kiem-thu\la-khoe.jpg'
$env:TOMATO_E2E_LEAF_CLASS_ID = 'healthy'
$env:TOMATO_E2E_NON_LEAF_IMAGE = 'D:\anh-kiem-thu\khong-phai-la.jpg'
$env:TOMATO_E2E_LOW_LEAF_IMAGE = 'D:\anh-kiem-thu\moc-suong-diem-thap.jpg'
Push-Location frontend
npx --no-install e2e run --config e2e.cnn-gru.config.ts
Pop-Location
```

Repo không kèm ảnh kiểm thử thật vì chưa có quyền phân phối lại, nên cần tự chuẩn bị ba ảnh JPEG, PNG, WebP hoặc BMP:

- `TOMATO_E2E_LEAF_IMAGE`: ảnh lá mà model trả nhãn vượt ngưỡng; `TOMATO_E2E_LEAF_CLASS_ID` là mã lớp của ảnh này.
- `TOMATO_E2E_NON_LEAF_IMAGE`: ảnh mà model xếp `not_tomato_leaf` cao nhất, tức ứng dụng hiện "Chưa đủ cơ sở xác định".
- `TOMATO_E2E_LOW_LEAF_IMAGE`: ảnh lá mốc sương mà model xếp `late_blight` cao nhất nhưng dưới ngưỡng `0.7506`.

## Huấn luyện thêm và chạy benchmark trên máy mới

Kho mã nguồn chứa đầy đủ công cụ huấn luyện, hiệu chuẩn, đóng gói Colab và đánh giá độ chính xác cho G2-Leaf (`v1`–`v4.2`) và G2-Fruit. Dữ liệu ảnh gốc từ các bộ bên thứ ba không lưu trực tiếp trong Git (xem [DATASET_ATTRIBUTIONS.md](../DATASET_ATTRIBUTIONS.md) và `docs/progress/2026-12-01-g2-leaf-v4-1/wave2-accepted-datasets.md` để tải đúng nguồn).

> **Lưu ý lưu trữ lịch sử (`v0.3.0`):** Từ `v0.3.0`, kho đã gỡ các module model cũ (`B0`/`ResNet50`/`DINO`/`YOLO`) khỏi `ai/`. Các script Colab, đánh giá và đóng gói lịch sử dưới `docs/progress/2026-11-30-g2-leaf-v4/`, `docs/progress/2026-12-01-g2-leaf-v4-1/` và `docs/progress/2026-12-03-g2-leaf-v4-2/` (cùng hàm băm `ai/data.py` cũ trong `ai/g2_leaf_geometry.py`) được giữ lại để tham chiếu và yêu cầu checkout commit trước khi dọn (`git checkout 701b220`, tag `v0.2.0-g2-leaf-v4-fresh384`) để chạy lại nguyên trạng. Luồng G2 đang hoạt động nằm tại `ai/cnn_gru_train.py`, `ai/cnn_gru_model.py`, `ai/cnn_gru_inference.py`, `ai/calibration.py`, `ai/g2_leaf_screen.py` và `ai/bundle_io.py`.

1. **Cài thêm công cụ kiểm thử AI cục bộ** (trên `.venv-dev` đã cài ở trên):
   ```powershell
   & ./.venv-dev/Scripts/python.exe -m pytest tests/ai/test_cnn_gru_inference.py tests/ai/test_cnn_gru_model.py tests/ai/test_calibration.py
   ```
2. **Huấn luyện mới hoặc tinh chỉnh tiếp (Colab L4/A100 hoặc GPU cục bộ):**
   - Trainer chính: `ai/cnn_gru_train.py`, kiến trúc `ai/cnn_gru_model.py`, hiệu chuẩn `ai/calibration.py`.
   - Notebook & cấu hình tái lập theo từng thế hệ:
     - G2-Leaf v4 (`G2_v4_B_fresh384`): `docs/progress/2026-11-30-g2-leaf-v4/g2-leaf-v4-colab.ipynb`, `registration-v4.json`, `colab_cells_v4.py`.
     - G2-Leaf v4.1: `docs/progress/2026-12-01-g2-leaf-v4-1/g2-leaf-v4-1-colab.ipynb`, `registration-v4-1.json`, `wave1-retro-lessons.md`.
     - G2-Leaf v4.2 pilot: `docs/progress/2026-12-03-g2-leaf-v4-2/g2-leaf-v4-2-pilot-colab.ipynb`, `registration-v4-2.json`.
3. **Đo độ chính xác và benchmark model sau khi train:**
   - Tổng hợp chỉ số đối chiếu: [docs/experiments/g2-leaf-v4-benchmark-2026-12-03.md](experiments/g2-leaf-v4-benchmark-2026-12-03.md).
   - Các script dưới `docs/progress/` import những module đã gỡ khỏi `main` (`ai/dinov3_field.py`, `ai/dinov3_inference.py`, `ai/evaluate.py`...). Tạo một bản làm việc riêng ở commit còn đủ module. Với phép đo v4, chép thêm evaluator đã sửa từ `main`, vì bản ở commit cũ tính nhầm chỉ số nhện ([đính chính](progress/2026-11-30-g2-leaf-v4/errata-2026-12-24.md)):
     ```powershell
     git worktree add ../TomatoAI-701b220 701b220
     Copy-Item docs/progress/2026-11-30-g2-leaf-v4/eval_v4_diag_ep30.py ../TomatoAI-701b220/docs/progress/2026-11-30-g2-leaf-v4/
     Set-Location ../TomatoAI-701b220
     ```
     Bỏ dòng `Copy-Item` nếu muốn chạy lại nguyên trạng.
   - Repo không kèm các đầu vào sau; cần chuẩn bị rồi sửa hằng đường dẫn ở đầu script nếu đặt chỗ khác: checkpoint `last.pt`, tập ảnh `test.rar`, các manifest trong `.scratch/`, `docs/progress/2026-11-26-g2-leaf-webtest/g2_preds_tagged.csv` và `infra/derived/dinov2-next-test-v1/slif-bacterial-photo-intake.csv`. Chỉ nạp checkpoint từ nguồn tin cậy; SHA-256 của `last.pt` v4 là `462e013cff6335272bb7881c4c0ca140f88875342ba7719206cc8c1c67e36c28`.
   - Bộ script đánh giá:
     - `ai/g2_leaf_screen.py` và `ai/g2_leaf_audit.py` (sàng lọc và kiểm định dữ liệu G2-Leaf).
     - `docs/progress/2026-11-30-g2-leaf-v4/eval_v4_diag_ep30.py` (đánh giá 7 tập holdout + đo độ trễ CPU).
     - `docs/progress/2026-12-01-g2-leaf-v4-1/eval_v4_1_benchmark.py` và `eval_v4_1_hold_diag.py` (chấm điểm guardrail và sàn tụt lùi cứng).
     - `docs/progress/2026-12-03-g2-leaf-v4-2/eval_v4_2_pilot_gate.py` và `eval_v4_2_fresh_baselines.py` (đánh giá 2-view FP32 trên `val_select`, `eval-fresh` và hiệu chuẩn kép).

## Đóng gói Windows onedir

```powershell
uv pip install --python .venv-runtime/Scripts/python.exe --no-deps --no-build-isolation .
& ./.venv-runtime/Scripts/python.exe -m PyInstaller desktop/app.spec
# Với model đạt guardrail_passed: true:
& ./.venv-runtime/Scripts/python.exe -m desktop.release build-manifest --directory dist/TomatoDesktop
# Với model exploratory_hold: true (như G2_v4_B_fresh384):
& ./.venv-runtime/Scripts/python.exe -m desktop.release build-manifest --directory dist/TomatoDesktop --allow-exploratory-hold
& ./.venv-runtime/Scripts/python.exe -m desktop.release verify --directory dist/TomatoDesktop
```
