# G2-Leaf v2 Colab Training Bundle (`g2-leaf-v2-20261128`)

Tài liệu đóng gói và vận hành huấn luyện đối chứng A/B trên Colab GPU cho mô hình nhận diện bệnh lá cà chua 9 lớp (`G2_v2_base` vs `G2_v2_full`).

## 1. Tập dữ liệu đã khóa trong bundle

| Tập | Số ảnh / dòng | Split / Vai trò | Nguồn SHA-256 manifest |
| --- | --- | --- | --- |
| `G2_v2_base` (`train-val-calib-baseline.csv`) | `9,210` | `train=6,929`, `val_select=1,201`, `val_calib=1,080` | `4012d3189a10a36222690a053bf0e078c42c98d20fc01f4d12d53b5960dcae64` |
| `G2_v2_full` (`train-val-calib-v2.csv`) | `17,402` | `train=13,206`, `val_select=2,192`, `val_calib=2,004` | `8e6d76dbb26b23272ba003a3e0d5b14d107cb1a9214c84ab0b6e5c93165ac0ee` |
| Holdout `legacy` (`legacy/test.csv`) | `2,647` | Đánh giá sau khi khóa model | `721ab09d690a3ed12aaf06c1c8c3d55e06cef6e480211e003d750b1968bbbe47` |
| Holdout `external` (`external/test.csv`) | `460` | Đánh giá Taiwan Tomato + TOM2024 | `09e46e7668f421a613ddc83b99c5d813da290b11c69ac406d59dd1ad786bb8a0` |
| Holdout `plantdisease` (`plantdisease/test.csv`) | `210` | Unseen `PlantDiseaseSet-Tomato` (`healthy=119`, `late_blight=91`) | `85557b04eebe07126a89c0bec58aec4795934c8e799115a51cb8ca25bb3d6650` |

## 2. Cấu hình thí nghiệm (`registration-v2.json`)

Cả `G2_v2_base` (manifest nền đã làm sạch) và `G2_v2_full` (nền + `fieldplant`, `wur`, `sheikh`, `tlid`) dùng cùng kiến trúc và lịch học:

- Kiến trúc: `convnext_tiny` + `axial BiGRU` (`proj_dim=512`, `hidden_dim=256`, `input_size=288`)
- Khởi tạo: `https://dl.fbaipublicfiles.com/convnext/convnext_tiny_22k_1k_384.pth`
- Lịch học: `epochs=36`, `cooldown_epochs=6`, `samples_per_epoch=7200`, `batch_size=32`, `steps_per_epoch=225`, `total_steps=8100`
- Optimizer & Regularization: `head_peak_lr=8e-4`, `head_main_lr=3e-4`, `backbone_lrs={"stage4": 5e-5, "stage3": 2e-5, "stage2": 8e-6}`, `weight_decay=0.05`, `label_smoothing=0.02`, `mixstyle=true` (`p=0.35`, `alpha=0.1`), `stochastic_depth=0.15`, `freeze_bn_eval=false`
- EMA & Calibration: `ema_start_epoch=4`, `ema_max_decay=0.995`, `target_coverage=0.85`
- Toàn vẹn dữ liệu: chạy `ai.cnn_gru_train --verify-hashes` để kiểm tra SHA-256 của từng ảnh trước khi nạp vào DataLoader.

## 3. Staging lên Google Drive & chạy Colab

1. Upload toàn bộ 6 tệp trong `.scratch/g2-leaf-v2-20261128/drive-staging/g2-leaf-v2-20261128/` lên Google Drive tại:
   `MyDrive/TomatoAI/g2-leaf-v2-20261128/`
   - `g2-leaf-v2-data.zip` (`1,347,475,032` B, SHA-256 `b2a17f90002d6091f07ad8edd1fc98ef2f58d42edb0b5994988de00210c90f3c`)
   - `g2-leaf-v2-holdout.zip` (`53,778,850` B, SHA-256 `056d6bbf20df430d448842504bef2c2826568c94facdfca873e440eebbcae513`)
   - `g2-leaf-v2-code.zip` (`3,819,008` B, SHA-256 `2f88f97ee62f6763c33eccbdf9b0c4df6eeaafc8e13b4662430e772e14894dd2`)
   - `registration-v2.json` (`754e6e1c7db0bd1a2111fb556925c5a482b0659d5bdf5efea6162383272f2635`)
   - `bundle-hashes.json` (`ad82c53ac09da655c005b1e0569f8bfee0baf94dd3bd1ccaaced61aa89df915c`)
   - `manifest-parts.json` (`fc33a5f28a5949ba2669574813527e9cfe29ce68b616dec6de7edd257f29de44`)
   Nếu không dùng Drive, có thể upload các phần `<=50 MiB` trong `.scratch/g2-leaf-v2-20261128/bundle/parts/` qua cell upload.
2. Mở [g2-leaf-v2-colab.ipynb](g2-leaf-v2-colab.ipynb) trên Google Colab (runtime GPU), mount Google Drive vào `/content/drive`.
3. Chạy lần lượt các cell:
   - Cell 1 (Preflight): kiểm tra GPU, dung lượng `/content` (>= 6 GiB), cài `Pillow==13.0.0` vào `runtime-deps`.
   - Cell 2 (Upload/Stage): chép các gói từ Drive sang SSD cục bộ `/content` và xác minh byte + SHA-256.
   - Cell 3 (Train & Freeze): giải nén dữ liệu sang `/content/g2-leaf-v2-run/data`, chạy `G2_v2_base` rồi `G2_v2_full` với `--verify-hashes`, mirror checkpoint sang Drive, khóa `frozen-model.json` và xuất `g2-leaf-v2-train-results.zip`.
   - Cell 4 (Holdout Eval): chỉ chạy sau khi đã chốt gate đánh giá; kiểm tra khóa `frozen-model.json`, đánh giá `legacy`, `external`, `plantdisease`, kiểm tra parity CPU/GPU FP32 (`< 1e-5`) và xuất `g2-leaf-v2-test-results.zip`.

## 4. Tái tạo gói & kiểm tra nội bộ

```powershell
.venv-dev\Scripts\python.exe docs/progress/2026-11-28-g2-leaf-v2/package_v2.py --smoke-steps 2
```

- Smoke CPU 2 bước (`verify_hashes=True`, `27` ảnh lấy trực tiếp từ `g2-leaf-v2-data.zip`, `convnext_tiny` + `BiGRU`, `MixStyle`, `EMA`) hoàn tất (`status=completed`, xuất đủ 3 tệp bundle và kiểm qua `validate_cnn_gru_export`).
- Bộ test `tests/ai/test_cnn_gru_{train,model,inference,colab}.py`: `50 passed`, `ruff check` sạch, `mypy --follow-imports=silent` sạch.

## 5. Kết quả sau huấn luyện & định hướng tiếp theo

- [Báo cáo đánh giá Colab & kiểm chứng nội bộ](colab-eval-report.md) · [Nhật ký chạy Colab](colab-run-log.md)
- [Bảng so sánh 6 model trên 5 bộ test](all-models-comparison.md) · [Dữ liệu JSON](all-models-benchmark.json)
- [Ưu tiên dữ liệu bệnh cần train thêm cho vòng tiếp theo](next-train-disease-priorities.md)
