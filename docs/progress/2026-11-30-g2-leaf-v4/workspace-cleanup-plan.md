# Kế hoạch Dọn dẹp Workspace (Read-Only Audit) — G2-Leaf v4

- **Ngày kiểm toán:** 2026-12-01
- **Chế độ thực hiện:** `READ_ONLY_AUDIT` — **KHÔNG xóa bất kỳ file hay thư mục nào** trong đợt kiểm toán này.
- **Tệp kiểm kê chi tiết:** `docs/progress/2026-11-30-g2-leaf-v4/workspace-cleanup-inventory.json`
- **Phạm vi:** Toàn bộ `.scratch/` (`58.018 GB`) + các thư mục cốt lõi, pin bất biến và thư mục tạm/cache ở gốc dự án (trừ `.venv-dev/` được bảo vệ theo Quy tắc 9).

---

## 1. Tóm tắt tổng quan theo nhãn phân loại

### 1.1. Riêng thư mục `.scratch/` (tổng `58.018 GB`)

| Nhãn phân loại | Nhãn AGENTS.md | Số mục | Dung lượng (GB) | Số file thường | Reparse points | Hành động |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **`SAFE_DELETE`** | `DISPOSABLE` | 8 | **23.852 GB** | 7,048 | **0** | Có thể xóa an toàn sau khi duyệt |
| `KEEP_IMMUTABLE` | `KEEP_REUSE` | 1 | 0.019 GB | 3 | 0 | Giữ cố định (pin bất biến) |
| `KEEP_REUSE` | `KEEP_REUSE` | 18 | 22.194 GB | 57,021 | 0 | Giữ cho v4.1, G2 Fruit & 4 model |
| `KEEP_EVIDENCE` | `KEEP_EVIDENCE` | 8 | 0.266 GB | 111 | 0 | Giữ bằng chứng & test gate |
| `REVIEW_REQUIRED` | `REVIEW_REQUIRED` | 11 | 11.687 GB | 1,164 | **5** | **KHÔNG xóa** khi chưa duyệt riêng |
| **Tổng `.scratch/`** | — | **46** | **58.018 GB** | **65,347** | **5** | — |

### 1.2. Toàn bộ workspace đã kiểm toán (gồm `.scratch/` + thư mục gốc + pin ngoài)

| Nhãn phân loại | Số mục | Dung lượng (GB) | Số file thường | Reparse points |
| --- | ---: | ---: | ---: | ---: |
| **`SAFE_DELETE`** (100% trong `.scratch/`) | 8 | **23.852 GB** | 7,048 | 0 |
| `KEEP_IMMUTABLE` (code, `ai/artifacts`, `infra`, `library`, pin) | 17 | 12.010 GB | 32,681 | 0 |
| `KEEP_REUSE` (4 model, G2 Fruit, sources, manifests, `bg_pool`, `v2/bundle`) | 18 | 22.194 GB | 57,021 | 0 |
| `KEEP_EVIDENCE` (`docs/`, QA sheets, receipts, test-referenced artifacts) | 9 | 0.430 GB | 1,881 | 0 |
| `REVIEW_REQUIRED` (cần người dùng duyệt riêng) | 19 | 11.745 GB | 1,744 | 5 |

---

## 2. Bốn phát hiện an toàn quan trọng từ đóng bao tham chiếu & quét reparse point

Các phát hiện này giải thích vì sao một số mục thường bị coi là rác lại **KHÔNG được đánh dấu `SAFE_DELETE`**:

1. **`.scratch/g2-leaf-v2-20261128/bundle/` (`1.405 GB`) → BẮT BUỘC `KEEP_REUSE` (KHÔNG xóa):**
   - Trong `17,665` ảnh của `train-val-calib-v4.csv`, có `9,216` ảnh tồn tại dạng file rời (`6,907` ở `v3/sources`, `1,330` ở `v4/qa`, `979` ở `v2/sources`), còn **`8,449` ảnh gốc** (`plantvillage`, `plantcity`, `ghana_ccmt`, `plantdoc_other_leaves`, `hossain_v1`, `plantdoc`, `imtiaz`, `openimages_hands`) **không có `local_path` trên ổ đĩa rời**.
   - Kiểm chứng SHA-256 tự động xác nhận `g2-leaf-v2-data.zip` (`1.347 GB`) chứa đủ **`8,449 / 8,449` ảnh khớp SHA-256 100%**, và `g2-leaf-v2-holdout.zip` (`53.78 MB`) chứa đủ `3,320 / 3,320` mục khớp từng byte của 3 bộ holdout nền (`legacy`, `external`, `plantdisease`). Giữ `v2/bundle/` giúp bảo toàn bản gốc gọn nhất chỉ `1.405 GB`.
2. **`.scratch/g2-leaf-v3-20261129/bundle/` (`7.053 GB`) → `REVIEW_REQUIRED` (chưa xóa ngay):**
   - `docs/progress/2026-11-30-g2-leaf-v4/package_v4.py` đang gán cứng `V3_DATA_ZIP` (`6.847 GB`) và `V3_HOLDOUT_ZIP` (`0.204 GB`).
   - Toàn bộ nội dung của `v3/bundle/` đều có thể tái tạo từ `v2/bundle/` + `v3/sources/` + `v3/manifests/`. Nếu giai đoạn v4.1 chuyển sang đọc ảnh nền từ `v2/bundle/`, người dùng có thể duyệt xóa `v3/bundle/` sau để giải phóng thêm **`7.053 GB`**.
3. **5 Windows NTFS Junctions trong 4 thư mục "0 file" → `REVIEW_REQUIRED` (CẤM xóa đệ quy):**
   - `.scratch/retrain-20261107` (1 junction), `.scratch/yolo-image` (1 junction), `.scratch/yolo-task2` (2 junctions), `.scratch/yolo-task3` (1 junction) đều chứa reparse point `.../test_junction_escape_is_exclud0/source/linked` sinh ra từ pytest cũ.
   - Theo `AGENTS.md` (*"Giữ reparse point và bỏ qua đích của nó"*) và tiêu chuẩn `0 reparse points`, cả 4 thư mục này **không được đánh dấu `SAFE_DELETE`**. Riêng `.scratch/cnn-bigru-20261118/smoke-temp/` trống hoàn toàn (`0` file, `0` dir, `0` reparse point) nên mới là `SAFE_DELETE`.
4. **Giữ `bundle-hashes.json` (`2.0 KB`) và `smoke/G2_v4_B_fresh384/model/` (`111.5 MB`) làm `KEEP_EVIDENCE`:**
   - `tests/ai/test_v4_phase3_packaging.py` kiểm tra trực tiếp `.scratch/g2-leaf-v4-20261130/bundle/bundle-hashes.json` (dòng 288) và `.scratch/g2-leaf-v4-20261130/smoke/G2_v4_B_fresh384/model/` (dòng 312). Giữ lại 2 phần này giúp `pytest tests/ai/test_v4_phase3_packaging.py` tiếp tục xanh 100%, trong khi vẫn giải phóng được `14.682 GB` ở `v4/bundle/` và `597.8 MB` ở `v4/smoke/`.

---

## 3. Danh sách `SAFE_DELETE` (23.852 GB — 7,048 file — 0 tham chiếu — 0 reparse point)

Tất cả các mục dưới đây đều nằm trong `.scratch/`, đã xác minh `0` tham chiếu đọc, `0` reparse point và tái tạo được 100%:

| Đường dẫn trong `.scratch/` | Dung lượng (GB) | Số file | Reparse | Lý do an toàn |
| --- | ---: | ---: | ---: | --- |
| `.scratch/g2-leaf-v4-20261130/bundle` *(trừ `bundle-hashes.json`)* | **14.682 GB** | 145 | 0 | Gồm `g2-leaf-v4-{data,holdout,code}.zip` + 142 file `parts/` (`7.340 GB`). Tái tạo bằng `package_v4.py`. |
| `.scratch/g2-leaf-v4-20261130/drive-staging` | **7.343 GB** | 7 | 0 | Bản sao trùng hoàn toàn để upload lên Google Drive; không script nào đọc. |
| `.scratch/g2-leaf-v4-20261130/diag_holdout_extract` | **1.229 GB** | 6,786 | 0 | Thư mục giải nén tạm (`holdout/`, `val_data/`, `test_rar/`) cho `eval_v4_diag_ep30.py`. |
| `.scratch/g2-leaf-v4-20261130/smoke/G2_v4_B_fresh384/*.pt` | **0.556 GB** | 2 | 0 | 2 checkpoint smoke test (`last.pt` `444.1 MB`, `best-epoch-2-raw.pt` `111.5 MB`). |
| `.scratch/g2-leaf-v4-20261130/smoke/data` | **0.042 GB** | 98 | 0 | Tập ảnh con tạm cho CPU smoke test. |
| `.scratch/g2-leaf-v4-20261130/diag_ep30_ema/logits_*.npy` | **0.0005 GB** | 9 | 0 | 9 file cache logits `.npy` tái tính được từ model đã lưu. |
| `.scratch/g2-leaf-v4-20261130/smoke/smoke-manifest-v4.csv` | **0.0001 GB** | 1 | 0 | Manifest tạm của CPU smoke test. |
| `.scratch/cnn-bigru-20261118/smoke-temp` | **0.000 GB** | 0 | 0 | Thư mục rỗng hoàn toàn (`0` file, `0` dir, `0` reparse point). |
| **Tổng `SAFE_DELETE`** | **23.852 GB** | **7,048** | **0** | — |

---

## 4. Các nhóm `KEEP` bắt buộc (KHÔNG ĐƯỢC XÓA)

### 4.1. 4 mô hình được bảo toàn & pin bất biến (`KEEP_IMMUTABLE` / `KEEP_REUSE`)

| Nhóm bảo toàn | Đường dẫn | Nhãn | Dung lượng (GB) | Số file |
| --- | --- | --- | ---: | ---: |
| Model production gốc (Rule 1) | `ai/artifacts` | `KEEP_IMMUTABLE` | 0.123 GB | 3 |
| `G2_v2_full` & `G2_v2_base` (Rule 2) | `.scratch/g2-leaf-v2-20261128/colab-results` | `KEEP_REUSE` | 0.133 GB | 38 |
| `G2_v3_B_recipe` (Rule 3) | `.scratch/g2-leaf-v3-20261129/colab_results` | `KEEP_REUSE` | 0.134 GB | 43 |
| `G2_v4_B_fresh384` ep30 EMA (Rule 4) | `.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema` | `KEEP_REUSE` | 0.616 GB | 9 |
| Pin bất biến 1 (Rule 8) | `.scratch/g2-leaf-audit-20261128/hash_screen_v3` | `KEEP_IMMUTABLE` | 0.019 GB | 3 |
| Pin bất biến 2 (Rule 8) | `docs/verification/2026-11-28-g2-review-gate.json` | `KEEP_IMMUTABLE` | 0.000 GB | 1 |
| Pin bất biến 3 (Rule 8) | `C:/Users/admin/Downloads/test.rar` | `KEEP_IMMUTABLE` | 0.0698 GB | 1 |

### 4.2. Toàn bộ G2 Fruit (Rule 5) & dữ liệu tái sử dụng v4.1 (Rule 7)

| Đường dẫn | Nhãn | Dung lượng (GB) | Số file | Vai trò |
| --- | --- | ---: | ---: | --- |
| `.scratch/g2-fruit` | `KEEP_REUSE` | 1.777 GB | 6,480 | Rule 5 — G2 Fruit v1 |
| `.scratch/g2-fruit-v2` | `KEEP_REUSE` | 3.001 GB | 31,494 | Rule 5 — G2 Fruit v2 |
| `.scratch/g2-fruit-v3` | `KEEP_REUSE` | 6.207 GB | 55 | Rule 5 — G2 Fruit v3 |
| `.scratch/g2-leaf-v3-20261129/sources` | `KEEP_REUSE` | 6.912 GB | 8,396 | 6,907 ảnh trong v4 + 211 UAE holdout |
| `.scratch/g2-leaf-v2-20261128/bundle` | `KEEP_REUSE` | 1.405 GB | 5 | Bản gọn nhất chứa 8,449 ảnh gốc + 3 holdout nền |
| `.scratch/g2-leaf-v2-20261128/sources` | `KEEP_REUSE` | 1.188 GB | 8,437 | 979 ảnh trong `train-val-calib-v4.csv` |
| `.scratch/g2-leaf-v4-20261130/qa` | `KEEP_REUSE` | 0.525 GB | 1,454 | 1,330 ảnh v4 + 15 ảnh `ylcv-clean-holdout` |
| `.scratch/g2-leaf-v3-20261129/bg_pool` | `KEEP_REUSE` | 0.081 GB | 557 | 557 ảnh nền cho compositing |
| `.scratch/g2-leaf-audit-20261128` *(trừ `hash_screen_v3`)* | `KEEP_REUSE` | 0.075 GB | 12 | Dedup & geometry screens |
| Manifests & hash screens (`v2`, `v3`, `v4`) | `KEEP_REUSE` | 0.136 GB | 41 | Toàn bộ CSV, dedup index, historical closures |
| Bằng chứng `.scratch` (`triage_sheets`, `smoke/model`, `diag/*.json`, `bundle-hashes.json`, `plantdoc-*`, `candidate-audit`) | `KEEP_EVIDENCE` | 0.266 GB | 111 | Bằng chứng QA & khớp test suite |
| `docs/`, `ai/`, `backend/`, `frontend/`, `desktop/`, `tests/`, `infra/`, `library/`, configs | `KEEP_IMMUTABLE` / `KEEP_EVIDENCE` | 11.964 GB | 34,421 | Rule 6 & Rule 9 (ngoài ra `.venv-dev/` luôn giữ) |

---

## 5. Danh sách `REVIEW_REQUIRED` — KHÔNG XÓA KHI CHƯA DUYỆT RIÊNG (`11.745 GB`)

| Đường dẫn | Dung lượng (GB) | Số file | Reparse | Lý do cần duyệt riêng |
| --- | ---: | ---: | ---: | --- |
| `.scratch/g2-leaf-v3-20261129/bundle` | **7.053 GB** | 5 | 0 | Được `package_v4.py` tham chiếu trực tiếp (`V3_DATA_ZIP`, `V3_HOLDOUT_ZIP`). Có thể xóa sau nếu v4.1 chuyển sang đọc từ `v2/bundle`. |
| `.scratch/g2-leaf-v3-20261129/raw` | **4.398 GB** | 785 | 0 | Các file ZIP nguồn thô (SciDB, Barak Valley, Yeesi, UAE, Potato) — có thể cần khai thác thêm cho v4.1. |
| `.scratch/g2-leaf-v3-research` | 0.146 GB | 192 | 0 | Mẫu & contact sheets nghiên cứu v3. |
| `.scratch/g2-leaf-v4-research` | 0.052 GB | 132 | 0 | Mẫu & contact sheets nghiên cứu v4. |
| `.scratch/cnn-bigru-20261118` *(trừ `smoke-temp`)* | 0.036 GB | 7 | 0 | Hiện vật lịch sử CNN-BiGRU v1 (`manifests/` có tham chiếu từ `colab_package.py`). |
| `.scratch/g2-leaf-v3-20261129/sdd` | 0.002 GB | 42 | 0 | Snapshot SDD nhỏ của đợt v3. |
| `.scratch/m7-oracle-regression.py` | 0.000 GB | 1 | 0 | Script hồi quy lẻ trong `.scratch/`. |
| `.scratch/{retrain-20261107,yolo-image,yolo-task2,yolo-task3}` | 0.000 GB | 0 | **5** | **Chứa 5 Windows NTFS junctions** — cấm xóa đệ quy theo `AGENTS.md`. |
| Thư mục gốc ngoài `.scratch/`: `.mypy_cache` (`52 MB`), `TomatoAI-Public` (`5 MB`), `tomato_desktop.egg-info` (`1 MB`), `dsh-bundles`, `word-setup-20261113`, `outputs`, `.pytest_cache`, `.ruff_cache` | 0.058 GB | 580 | 0 | Nằm ngoài `.scratch/` nên không thuộc diện `SAFE_DELETE` tự động. |

---

## 6. Quy trình thực thi an toàn (khi người dùng chấp thuận dọn)

1. Chỉ xóa các mục có nhãn `SAFE_DELETE` (tổng **`23.852 GB`**, `7,048` file, `0` reparse point) trong `workspace-cleanup-inventory.json`.
2. Khi thực thi, kiểm tra từng file thường có đường dẫn tuyệt đối nằm trong `.scratch/` và kiểm tra mọi thư mục cha không phải reparse point trước khi `unlink()`.
3. Không chạm vào `bundle-hashes.json`, `smoke/G2_v4_B_fresh384/model/`, `v2/bundle/`, `v3/bundle/`, 4 thư mục chứa NTFS junction, hay bất kỳ mục `KEEP_*` / `REVIEW_REQUIRED` nào.
4. Sau khi dọn, chạy lại xác minh:
   - `.venv-dev\Scripts\python.exe -m pytest tests/ai/test_v4_phase3_packaging.py tests/ai/test_v4_manifest_gate.py`
   - Kiểm tra sự tồn tại và SHA-256 của 4 model + 3 pin bất biến (`test.rar`, `2026-11-28-g2-review-gate.json`, `hash_screen_v3/`).

---

## 7. Execution Receipt (2026-12-01)

- **Thời điểm thực thi (UTC):** `2026-12-01T11:04:15.293565+00:00`
- **Tổng số file thường đã xóa:** **7,048** (khớp 100% kế hoạch `SAFE_DELETE`)
- **Tổng số thư mục rỗng đã gỡ (`os.rmdir` bottom-up):** **1,027**
- **Tổng dung lượng đã giải phóng:** **`23,851,713,055` bytes (`23.851713 GB` / `22.2136 GiB`)**
- **Số reparse point bị chạm:** **0** (kiểm tra `is_relative_to(.scratch)`, `!is_symlink`, `!isjunction`, `!(st_file_attributes & 0x400)`, `S_ISREG` trên từng file và từng thư mục cha trước khi xóa)

### 7.1. Chi tiết từng mục `SAFE_DELETE` đã thực thi

| # | Mục tiêu | Số file đã xóa | Số thư mục đã gỡ | Dung lượng giải phóng (bytes) | GB |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `.scratch/g2-leaf-v4-20261130/bundle` *(trừ `bundle-hashes.json`)* | 145 | 1 | 14,682,369,414 | 14.6824 |
| 1 | `.scratch/g2-leaf-v4-20261130/drive-staging` | 7 | 2 | 7,342,502,934 | 7.3425 |
| 2 | `.scratch/g2-leaf-v4-20261130/diag_holdout_extract` | 6,786 | 938 | 1,228,505,259 | 1.2285 |
| 3 | `.scratch/g2-leaf-v4-20261130/diag_ep30_ema/logits_*.npy` | 9 | 0 | 490,752 | 0.0005 |
| 4 | `.scratch/g2-leaf-v4-20261130/smoke/data` | 98 | 85 | 42,164,258 | 0.0422 |
| 5 | `.scratch/g2-leaf-v4-20261130/smoke/smoke-manifest-v4.csv` | 1 | 0 | 63,137 | 0.0001 |
| 6 | `.scratch/g2-leaf-v4-20261130/smoke/G2_v4_B_fresh384/*.pt` | 2 | 0 | 555,617,301 | 0.5556 |
| 7 | `.scratch/cnn-bigru-20261118/smoke-temp` | 0 | 1 | 0 | 0.0000 |
| **Tổng** | **8 mục `SAFE_DELETE`** | **7,048** | **1,027** | **23,851,713,055** | **23.8517** |

### 7.2. Kết quả xác minh sau khi dọn (Post-Deletion Verification)

1. **SHA-256 4 mô hình bảo toàn, bằng chứng & 3 pin bất biến (12/12 PASS):**
   - `ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/model.safetensors`: `85e0450a49a95f77e640a9e1ff63d8d9dc4befb5fe8bcd8674caa16d316a1a9e`
   - `.scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_full/model/model.safetensors`: `6ad532e6b4eaba992a436dbd92e5288c725be8ad05a96f5c4982146cdb279572`
   - `.scratch/g2-leaf-v3-20261129/colab_results/extracted/train/G2_v3_B_recipe/model/model.safetensors`: `a81ae45766799502c79e83f3d78ea8f92820fc70282bb64c070f053038114c0c`
   - `.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/model/model.safetensors`: `507b80c758f119bd17c5d6890d943f77b76c229f8101ebc76b04af48679851f2`
   - `.scratch/g2-leaf-v4-20261130/bundle/bundle-hashes.json`: `d2adecc618476a11b756c8bf66505f3d335e380bea6c747559bf3cd35f3688d0`
   - `.scratch/g2-leaf-v4-20261130/smoke/G2_v4_B_fresh384/smoke-receipt.json`: `19b11b831e4dc864d36fc63fbe7db6ce7bc41adbf6fc34453eb34d70c9c9a863`
   - `.scratch/g2-leaf-v4-20261130/smoke/G2_v4_B_fresh384/model/model.safetensors`: `c71dcae9c9fe07956907a9f99dd1c998ee6664f863ead99c4c93c7771e59f21a`
   - `C:/Users/admin/Downloads/test.rar`: `fe86e9ef230ec3842d47d4fc6cb9e757fa50c5a2737365614310f2e40e2086e2`
   - `docs/verification/2026-11-28-g2-review-gate.json`: `17f42609f8ef6c6fd192e981a5546d3493f2c278f3f345f5e60e1279b0430da7`
   - `.scratch/g2-leaf-audit-20261128/hash_screen_v3/{images.csv,pairs.csv,summary.json}`: `032ae6ba...`, `d9349591...`, `4bf7e46c...` (3/3 PASS)
2. **`validate_cnn_gru_export(require_trained=True)` (3/3 PASS):**
   - `G2_v2_full/model` → `g2-leaf-v2-20261128-g2_v2_full-convnext_tiny_axial_bigru_full`
   - `G2_v3_B_recipe/model` → `g2-leaf-v3-20261129-g2_v3_b_recipe`
   - `preserved_v4_ep30_ema/model` → `g2-leaf-v4-20261130-g2_v4_b_fresh384-diag-ep30-ema`
3. **3 thư mục G2 Fruit nguyên vẹn (3/3 PASS):** `.scratch/g2-fruit` (`6,480` files), `.scratch/g2-fruit-v2` (`31,494` files), `.scratch/g2-fruit-v3` (`55` files).
4. **3 file JSON Astra #9 còn nguyên trong `diag_ep30_ema/`:** `val_calib_hard_oos_by_bucket.json`, `val_select_pair_confusion.json`, `val_select_per_source_report.json`.
5. **Pytest:** `.venv-dev\Scripts\python.exe -m pytest tests/ai/test_v4_phase3_packaging.py tests/ai/test_v4_manifest_gate.py -q` → **`20 passed in 67.51s (0:01:07)`**.
