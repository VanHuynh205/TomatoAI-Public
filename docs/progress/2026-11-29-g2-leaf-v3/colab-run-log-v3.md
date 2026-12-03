# Nhật Ký Huấn Luyện Google Colab Pro L4 — G2-Leaf v3 (`g2-leaf-v3-20261129`)

## 1. Thông tin phiên chạy & Preflight

- **Run ID:** `g2-leaf-v3-20261129`
- **Notebook:** [g2-leaf-v3-colab.ipynb](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/g2-leaf-v3-colab.ipynb)
- **Thời gian thực thi (UTC+7):**
  - Bắt đầu Cell 1 Preflight trên `NVIDIA L4`: `2026-11-30 13:43` (`checked_utc: 2026-11-30T06:43:33.185826+00:00`, `run_nonce: 9932923b14e2b216`)
  - Hoàn tất Cell 2 Staging (`UPLOAD_ALL_VERIFIED`): `2026-11-30 13:47`
  - Hoàn tất L4 Pilot (`G2_LEAF_V3_PILOT_DONE`): `2026-11-30 14:10`
  - Hoàn tất Phase 1 Full (`G2_LEAF_V3_PHASE1_FROZEN`): `2026-11-30 ~18:05`
  - Hoàn tất Phase 2 Holdout & Parity (`G2_LEAF_V3_PHASE2_DONE`): `2026-11-30 ~18:09`
  - Ngắt kết nối và xóa runtime Colab L4 (`Ngắt kết nối và xoá thời gian chạy` → `Có`): `2026-11-30 18:11`
- **Phần cứng & môi trường (Cell 1 `G2_LEAF_V3_PREFLIGHT`):**
  - GPU: `NVIDIA L4` (`23.659.151.360 B` ≈ `22,03 GiB` VRAM)
  - Đĩa trống `/content`: `252.951.420.928 B` ≈ `235,58 GiB` (`>= 28 GiB`)
  - Python: `3.13.16`, PyTorch: `2.14.1+cu130`, torchvision: `0.29.1+cu130`, Pillow: `13.0.0` (cài cô lập tại `/content/g2-leaf-v3-run/runtime-deps`), safetensors: `0.8.0`, NumPy: `2.4.6`
- **Xác minh gói đầu vào (Cell 2 `UPLOAD_ALL_VERIFIED`):**
  - `g2-leaf-v3-data.zip`: `6.847.266.558 B`, SHA-256 `74e54695d0a88892565594ad101d1cd762de8b25ce02edfce9615d1ab0ce89eb`
  - `g2-leaf-v3-holdout.zip`: `203.602.807 B`, SHA-256 `ec75fdd47a023a8f0cdc619a655ec584029fafa28aac08532e9fc8ea0eaa8f15`
  - `g2-leaf-v3-code.zip` (bản vá `model_version <= 64` ký tự, đồng bộ lên `/content/` & Drive và kiểm khớp `SYNC_OK`): `2.144.816 B`, SHA-256 `432f1488461fa1b9bda0adead29c23856bc4a235ac1d3f057e15490c087fc5e8`
  - `registration-v3.json`: `7.337 B`, SHA-256 `a09753af8188e4397c0037c1f31bc4607da4abc3f8e1028e5b05cf5853f16e15`

## 2. Kết quả L4 Pilot (`PILOT_MODE = True`)

| Nhánh | Resolution | Epoch pilot | `stage1` | `epoch_seconds` | `peak_cuda_allocated_mib` | `peak_cuda_reserved_mib` | Ghi chú |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `G2_v3_A_cont` | `288 px` | `1` | `true` | `198,045` | `1.698,95` | `2.892,0` | Không OOM |
| `G2_v3_A_cont` | `288 px` | `2` | `false` | `219,938` | `2.513,46` | `4.316,0` | Đạt ngưỡng `<= 22.500 MiB` |
| `G2_v3_B_recipe` | `384 px` | `1` | `true` | `259,154` | `1.817,41` | `3.550,0` | Khớp `pretrained_sha256` |
| `G2_v3_B_recipe` | `384 px` | `2` | `true` | `249,191` | `1.817,41` | `3.550,0` | Không OOM |
| `G2_v3_B_recipe` | `384 px` | `3` | `false` | `266,186` | `4.114,84` | `5.660,0` | Đạt ngưỡng `<= 22.500 MiB`, giữ `bs=32 / grad_accum=1` |

Dự toán thời gian từ pilot: `~3,45 giờ` (~`8,27 CU` ở mức bảo thủ `2,4 CU/giờ`, nằm trong trần `15,0 CU` đã duyệt).

## 3. Sự cố trong phiên & biện pháp xử lý

1. **Lỗi `ValueError: invalid CNN-GRU model_version` ở cuối Nhánh A (sau khi đã train xong `16/16` epoch):**
   - `ai/artifacts.py` giới hạn `model_version <= 64` ký tự, còn `_resolve_registration_experiment` trong [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py) ghép `run_id-exp_id-name` thành `68` ký tự (Nhánh A) và `72` ký tự (Nhánh B).
   - Đã vá [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py) rút gọn an toàn sang `run_id-exp_id` (`32`/`34` ký tự) khi vượt 64 ký tự, kiểm tra fail-fast ngay đầu `train_cnn_gru`, và cho phép `--resume` sạch từ `last.pt` cũ khi chỉ khác đúng hậu tố `model_version` quá độ dài. Đã kiểm chứng `58/58` pytest, `ruff` 0, `mypy --strict` 0, đóng gói lại riêng `g2-leaf-v3-code.zip` (`432f1488...`), đồng bộ lên Colab & Drive và `--resume` xuất calibration Nhánh A mà không phải train lại 16 epoch.
2. **Cổng dừng `guardrail_passed` của Nhánh A (`f1_nonlab_bs < 0,55`):**
   - Trên `val_select`, Nhánh A đạt `recall_nonlab_healthy = 0,9277–0,9745` (`>= 0,82`) và `recall_negative = 0,9600–0,9714` (`>= 0,92`), nhưng `f1_nonlab_bs` (trên 25 mẫu non-lab: 21 `bapari_2025_v1` + 4 `plantdoc`) chỉ đạt đỉnh `0,1081` (Epoch 2 `ema`) và `0,0` tại `best_epoch = 4`.
   - Sau khi báo cáo đầy đủ số liệu `history.json`, người dùng đã phê duyệt bật `ALLOW_CONTINUE_ON_A_GUARDRAIL_FAIL = True` (giữ nguyên `ALLOW_LOW_NEG_REJECTION = False`) để tiếp tục chạy Nhánh B (`G2_v3_B_recipe`).

## 4. Kết quả Phase 1 (Full Train + Calibrate + Freeze)

| Chỉ số | Nhánh A (`G2_v3_A_cont`) | Nhánh B (`G2_v3_B_recipe`) |
| --- | --- | --- |
| `model_version` | `g2-leaf-v3-20261129-g2_v3_a_cont` | `g2-leaf-v3-20261129-g2_v3_b_recipe` |
| `epochs` hoàn tất | `16/16` | `30/30` |
| `best_epoch` (`selected_variant`) | `4` (`raw`) | `22` (`raw`) |
| `best_s_select` (`val_select` v3) | `0,762694` | `0,789426` |
| `train_loss` (epoch cuối) | `0,134930` (ep 16) | `0,203613` (ep 30) |
| `peak_cuda_reserved_mib` | `4.316,0` | `5.660,0` |
| `guardrail_passed` | `false` | `false` |
| `temperature` (`T`) | `1,139201` | `1,026351` |
| `threshold` | `0,849686` | `0,822870` |
| `negative_rejection_rate` (`>= 0,95`) | `0,994764` (đạt) | `0,979058` (đạt) |

- **Khóa Phase 1:** `G2_LEAF_V3_PHASE1_FROZEN g2-leaf-v3-train-results.zip 8af939e8521a743b4a2b09da34ddbf70504099c4a3ed92c0892081e70a3fedd8`

## 5. Kết quả Phase 2 (Holdout Eval & FP32 CPU/GPU Parity)

- **Cell 4 hoàn tất không lỗi (`errors: []`):**
  - Đã kiểm toàn bộ `phase1-frozen-lock.json`, `calibration_sha256`, `negative_rejection_rate_at_threshold >= 0,95`, suy luận 4 tập holdout trong `g2-leaf-v3-holdout.zip` (`legacy`, `external`, `plantdisease`, `new_unseen_holdout`) và kiểm định parity FP32 CPU vs GPU (`max_abs_diff < 1e-5` trên 5 ảnh PNG không nén, ghi chi tiết trong `parity-png-fp32.json` bên trong gói kết quả).
- **Khóa Phase 2:** `G2_LEAF_V3_PHASE2_DONE g2-leaf-v3-test-results.zip 3c0c14569b5050bd7ad6e808d1aef68cec385af514b5de29e5b8840c6870a752`

## 6. Trạng thái runtime & bước kế tiếp (Task 10)

- **Runtime Colab L4:** đã ngắt kết nối và xóa hoàn toàn lúc `2026-11-30 18:11` (UTC+7); phiên `agent-browser` đã đóng sạch.
- **Tệp cần tải về cục bộ cho Task 10** (từ `MyDrive/TomatoAI/g2-leaf-v3-20261129/` vào `.scratch/g2-leaf-v3-20261129/colab-results/`):
  1. `g2-leaf-v3-train-results.zip` (`sha256: 8af939e8521a743b4a2b09da34ddbf70504099c4a3ed92c0892081e70a3fedd8`)
  2. `g2-leaf-v3-test-results.zip` (`sha256: 3c0c14569b5050bd7ad6e808d1aef68cec385af514b5de29e5b8840c6870a752`)
- **Chưa chạy (thuộc Task 10):** benchmark đối chứng cục bộ 6 tập test (gồm `slif` 21 ảnh và `test.rar` 229 ảnh chỉ-đọc, lát cắt sạch chưa phơi nhiễm cho Nhánh A), đo độ trễ CPU 2-view TTA, xét Promotion Gate, và E2E desktop/browser trước khi quyết định có thay `ai/artifacts/` hay giữ v2.
