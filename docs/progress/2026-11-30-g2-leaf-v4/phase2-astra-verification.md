# Kiểm Chứng Độc Lập 12 Phát Hiện Phản Biện Astra Round 1 (Phase 2 — G2-Leaf v4)

**Phạm vi kiểm chứng:** Đối chiếu trực tiếp 12 phát hiện trong [phase2-astra-round1.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/phase2-astra-round1.md) với mã nguồn thực tế ([ai/calibration.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/calibration.py), [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py)), bộ test ([tests/ai/test_calibration.py](file:///c:/Users/admin/code/DoAnCN_CaChua/tests/ai/test_calibration.py), [tests/ai/test_cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/tests/ai/test_cnn_gru_train.py)), kịch bản Colab tiền nhiệm ([colab_cells_v3.py](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/colab_cells_v3.py), [registration-v3.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-29-g2-leaf-v3/registration-v3.json)) và kế hoạch chốt ([2026-11-30-g2-leaf-v4-colab-training.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-11-30-g2-leaf-v4-colab-training.md)). Mọi phản ví dụ toán học và nhánh lỗi đều được chạy xác nhận bằng `.venv-dev\Scripts\python.exe`.

**Kết luận tổng hợp:**
- **10/12 phát hiện** đúng hoàn toàn (`ĐÚNG_CHẤP_NHẬN`): `#1`, `#2`, `#3`, `#4`, `#6`, `#7`, `#8`, `#10`, `#11`, `#12`.
- **2/12 phát hiện** đúng về hành vi hiện tại nhưng cần phân định phạm vi (`ĐÚNG_MỘT_PHẦN_ĐIỀU_CHỈNH`): `#5` (giữ mặc định `all_in_domain` để tương thích ngược v2/fruit, khóa `nonlab_in_domain` ở `registration-v4.json` Phase 3 + bổ sung fixture test ở Phase 2) và `#9` (chính Astra cũng xếp là đầu việc Phase 3 trong evaluator/packager, không nhét vào `ai/cnn_gru_train.py`).
- **0/12 phát hiện** bị bác bỏ hoàn toàn (`SAI_BÁC_BỎ`).
- **Tác động lên Phase 2 trước khi sang Phase 3:** Cần triển khai **11 hạng mục tối giản (`FIX_IN_PHASE2_NOW`)** — gồm 8 sửa đổi mã nguồn gọn (`#1`, `#2`, `#3`, `#4`, `#6`, `#8`, `#10`, `#11`) và 3 bổ sung test hồi quy (`#5` fixture, `#7`, `#12`), không phá tương thích ngược.

---

## 1. Bảng Tổng Hợp Kiểm Chứng 12 Phát Hiện (`#1`–`#12`)

| # | Mức độ | Tóm tắt cáo buộc của Astra & vị trí trích dẫn | Bằng chứng kiểm chứng mã nguồn & thực thi Python | Phán quyết | Phạm vi hành động |
|---:|---|---|---|---|---|
| **1** | `CRITICAL` | `HOLD` (`INFEASIBLE_BOTH` hoặc `NO_COOLDOWN_GUARDRAIL_CHECKPOINT`) không xóa `model/`, `frozen-model.json` và mục cũ trong `frozen-models.json`; chiều ngược `HOLD -> OK` không xóa `selection-hold.json`. (`ai/cnn_gru_train.py:1365,1443,1465,1477,3070`) | **Xác nhận.** Chạy thực tế `calibrate_and_export` `OK -> HOLD` trên cùng `output_dir`: sau `INFEASIBLE_BOTH`, `model_exists=True`, `frozen_model_exists=True`, `frozen_models_exists=True`. Tại dòng `3070`, `NO_COOLDOWN_GUARDRAIL_CHECKPOINT` cũng không gỡ bundle/calibration cũ. Tại dòng `1443–1478`, nhánh `OK` không `unlink("selection-hold.json")`. Hai test hiện tại (`test_cnn_gru_train.py:2616,2734`) đều dùng thư mục mới. | `ĐÚNG_CHẤP_NHẬN` | `FIX_IN_PHASE2_NOW` |
| **2** | `IMPORTANT` | CLI `main()` bỏ qua dict trả về của `train_cnn_gru()` ở cả 2 nhánh (`ai/cnn_gru_train.py:3230,3244`), nên trả mã thoát `0` ngay cả khi `status == "HOLD"`. | **Xác nhận.** `colab_cells_v3.py:361-390` (Pilot) và `482-516` (Full Train) chạy `python -u -m ai.cnn_gru_train` qua `subprocess.Popen`, chỉ kiểm `if rc: raise CalledProcessError` rồi đọc thẳng `out_dir / "model"`. Kết hợp `#1`, exit code `0` khi `HOLD` sẽ đi thẳng tới bước đóng băng bundle cũ. | `ĐÚNG_CHẤP_NHẬN` | `FIX_IN_PHASE2_NOW` (exit code `2` trong `main()`) + `DEFER_TO_PHASE3` (kiểm trạng thái tường minh trong `colab_cells_v4.py`) |
| **3** | `IMPORTANT` | Khi coverage mục tiêu bất khả thi sau negative-class rejection (ví dụ >20% trọng lượng in-domain có raw argmax là lớp âm), `select_coverage_threshold` (`ai/calibration.py:182`) và `select_weighted_coverage_threshold` (`ai/calibration.py:277`) ném `ValueError("...unattainable...")` trước nhánh `min_neg_rejection` (`ai/cnn_gru_train.py:1334`), làm crash thay vì ghi `INFEASIBLE_BOTH` + `HOLD`. | **Xác nhận.** Chạy Python với 25% mẫu in-domain có raw argmax là lớp âm, `target_coverage=0.80`, `min_neg_rejection=0.96`: `calibrate_and_export` ném `ValueError: Requested coverage is unattainable after negative-class rejection` thay vì ghi `calibration.json` trạng thái `INFEASIBLE_BOTH`. | `ĐÚNG_CHẤP_NHẬN` | `FIX_IN_PHASE2_NOW` |
| **4** | `IMPORTANT` | Làm tròn trọng số `per_src / len(positions)` bằng float (`ai/cnn_gru_train.py:1214-1218`) trước khi đổi sang `Fraction(str(float(w)))` (`ai/calibration.py:267`) tạo thiếu hụt hữu tỉ đúng `1/62500000000000000` ở ví dụ 5 nguồn non-lab (`4×6 + 1×1`), khiến `tau_cov` tụt xuống mẫu thứ 25 và tạo `INFEASIBLE_BOTH` giả. | **Xác nhận chính xác từng chữ số.** Chạy Python: `0.2/6 = 0.03333333333333333`, `target - sum_24 = Fraction(1, 62500000000000000)`, `select_weighted_coverage_threshold` trả `0.5` thay vì `0.9`. Chạy `calibrate_and_export` đầy đủ với 1 mẫu âm có score nằm giữa 24 mẫu đầu và mẫu thứ 25 -> trả `INFEASIBLE_BOTH` dù tồn tại khoảng khả thi thực đạt đúng `4/5 = 0.80` coverage và `1.0` NegRej. | `ĐÚNG_CHẤP_NHẬN` | `FIX_IN_PHASE2_NOW` |
| **5** | `IMPORTANT` | Mặc định `threshold_scope="all_in_domain"` (`ai/cnn_gru_train.py:1111,2251,2349`); nếu thiếu trong registration, 80 controlled nhận + 20 non-lab loại vẫn cho `in_domain_coverage=0.80`, `weighted_nonlab_coverage=0.0` và ghi `OK`. | **Xác nhận hành vi, nhưng KHÔNG đổi default trong `ai/`.** Chạy Python xác nhận default `all_in_domain` trả `OK` với `in_cov=0.8, weighted_nonlab=0.0`. Tuy nhiên đổi default thành `nonlab_in_domain` sẽ phá tương thích ngược mọi caller v2/fruit không truyền `val_calib_domains` (dòng `1158` ném `ValueError`). `registration-v3.json:52,115,187` đã khóa tường minh `"threshold_scope": "nonlab_in_domain"`. | `ĐÚNG_MỘT_PHẦN_ĐIỀU_CHỈNH` | `DEFER_TO_PHASE3` (khóa `threshold_scope="nonlab_in_domain"` trong `registration-v4.json` & preflight) + `FIX_IN_PHASE2_NOW` (chỉ thêm fixture test đối lập coverage trong `tests/ai/test_cnn_gru_train.py`) |
| **6** | `IMPORTANT` | `_mirror_checkpoint_to_drive` (`ai/cnn_gru_train.py:1965-1982`) chỉ kiểm tệp best tồn tại (không so SHA), chỉ chạy trong vòng epoch (nếu copy `last.pt` lỗi ở epoch cuối thì resume local bỏ qua vòng epoch và Drive kẹt ở epoch cũ), và không đồng bộ 2 trạng thái `HOLD` lên Drive. | **Xác nhận.** Đọc `ai/cnn_gru_train.py:1972-1981`, `3014-3017`, `3052-3150`: đúng toàn bộ 4 ý. Khi `start_epoch > target_end_epoch`, vòng lặp `range` rỗng nên `_mirror_checkpoint_to_drive` không bao giờ chạy lại; và 2 nhánh `HOLD` (`3070`, `3124`) không đẩy `selection-hold.json` / `calibration.json` và không dọn bundle cũ trên `drive_dir`. | `ĐÚNG_CHẤP_NHẬN` | `FIX_IN_PHASE2_NOW` (gia cố `_mirror_checkpoint_to_drive`, gọi lại sau vòng lặp, đồng bộ & dọn Drive khi `HOLD`) + `DEFER_TO_PHASE3` (kiểm hash khi restore từ Drive trong `colab_cells_v4.py`) |
| **7** | `IMPORTANT` | Không thấy bug trong logic resume, nhưng test `test_select_cooldown_only_validation_pause_resume_and_select` (`test_cnn_gru_train.py:2555-2607`) dừng ở epoch `2/4` (trước cooldown) và chỉ kiểm `best_epoch in (3, 4)`, chưa phủ resume giữa 2 epoch cooldown từ bản Drive. | **Xác nhận.** Logic resume (`ai/cnn_gru_train.py:2588-2602,2722-2733,2942-2952`) đúng; khoảng trống hoàn toàn nằm ở unit test (`stop_after_epoch=2` trước cooldown 3–4). | `ĐÚNG_CHẤP_NHẬN` | `FIX_IN_PHASE2_NOW` (thêm unit test hồi quy resume cooldown→cooldown từ bản Drive ở cả 2 chiều kém hơn / tốt hơn) |
| **8** | `IMPORTANT` | `guardrail_thresholds={}` đi vào nhánh `else` (`ai/cnn_gru_train.py:890-909`), `all(...)` trên dict rỗng trả `True`, vô hiệu hóa mọi sàn metric khi `support_ok=True`. | **Xác nhận.** Chạy Python: `selection_key(bad_metrics_all_zero, guardrail_thresholds={}, min_bs_support=25)` trả `(True, 0.5, 0.0, 0.0)` trong khi `None` trả `(False, ...)`. Kiểm tra toàn repo: **0 caller và 0 test** truyền `{}`. Chặn fail-closed dict rỗng ngay trong `selection_key` an toàn 100%. | `ĐÚNG_CHẤP_NHẬN` | `FIX_IN_PHASE2_NOW` (fail-closed `if not guardrail_thresholds: raise ValueError(...)` trong `selection_key` + test) + `DEFER_TO_PHASE3` (preflight xác minh đủ khóa v4) |
| **9** | `IMPORTANT` | `_compute_val_select_metrics` và `calibrate_and_export` chỉ xuất metric tổng hợp, chưa có TP/FP/FN theo nguồn, nhầm hai chiều `BS–SM`/`SLS–EB`, và NegRej theo `F/S/M/X`. | **Xác nhận đúng thực tế nhưng đúng phạm vi Phase 3.** Kế hoạch chốt ([2026-11-30-g2-leaf-v4-colab-training.md:181](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/superpowers/plans/2026-11-30-g2-leaf-v4-colab-training.md#L181)) đặt rõ 3 báo cáo này ở Phase 3 (Cell 3 / evaluator). Chính Astra cũng ghi *"Đây là đầu việc Phase 3: có thể làm trong evaluator hoặc packager"*. Không nên phình `ai/cnn_gru_train.py`. | `ĐÚNG_MỘT_PHẦN_ĐIỀU_CHỈNH` | `DEFER_TO_PHASE3` (tính từ dự đoán từng hàng của checkpoint đã khóa trong `colab_cells_v4.py` / `eval_v4_benchmark.py`, kiểm chứng trên CPU smoke trước khi chạy L4) |
| **10** | `MINOR` | Payload `paused` (`ai/cnn_gru_train.py:3054-3060`) trả `selected_variant="raw"` khi chưa có best (`best_key is None`), trái với log stdout (`3038` ghi `null`); và nếu `last.pt` đã vượt `stop_after_epoch` thì vòng lặp rỗng nhưng payload vẫn báo `epoch=target_end_epoch` thay vì epoch thực tế của `history`. | **Xác nhận.** Đọc `ai/cnn_gru_train.py:2568-2569,2737-2740,3038,3053-3061`. Kiểm tra toàn `tests/ai/test_cnn_gru_train.py`: không có test nào phụ thuộc `paused["selected_variant"] == "raw"` khi chưa có best. Sửa chỉ tốn 2 dòng. | `ĐÚNG_CHẤP_NHẬN` | `FIX_IN_PHASE2_NOW` |
| **11** | `MINOR` | Phép kiểm `abs(sum(float(v) ...) - 1.0) > 1e-6` (`ai/cnn_gru_train.py:399`) bất đối xứng ở biên thập phân `1e-6`: `{0.6, 0.2, 0.199999}` cho `1.0000000000287557e-6` (từ chối), `{0.6, 0.2, 0.200001}` cho `9.999999999177334e-7` (nhận). Test `2434` chưa kiểm tỷ lệ rút thực tế theo domain. | **Xác nhận chính xác từng chữ số.** Chạy Python tái hiện đúng sai số `1.0000000000287557e-06` (bị `ValueError`) và `9.999999999177334e-07` (được nhận). Sửa bằng `Fraction` chỉ tốn 1 dòng. | `ĐÚNG_CHẤP_NHẬN` | `FIX_IN_PHASE2_NOW` |
| **12** | `MINOR` | Test wiring `bg_composite_prob` (`test_cnn_gru_train.py:2372-2396`) chạy `train_cnn_gru` với default `aug_profile="v2"` và `bg_pool_dir=None`, nhánh vốn return sớm tại `ai/cnn_gru_train.py:1581` không bao giờ gọi `_composite_background`. | **Xác nhận.** Mã sản xuất (`1592`, `1742-1748`) đúng; chỉ thiếu test trực tiếp `_CnnGruTrainTransform(aug_profile="v3_field", ...)` đếm lời gọi `_composite_background` tại `p=0`, `p=1`, `cooldown=True`, `is_controlled=False`. | `ĐÚNG_CHẤP_NHẬN` | `FIX_IN_PHASE2_NOW` (chỉ thêm unit test) |

---

## 2. Đặc Tả Sửa Tối Giản (`ponytail`) Cho Các Hạng Mục `FIX_IN_PHASE2_NOW`

Nguyên tắc bắt buộc cho `DeepCoder`: áp dụng TDD (Red → Green → Verify), không thêm dependency mới, không sửa `ai/cnn_gru_inference.py`, không thay đổi schema 3 tệp export (`leaf-classifier.json`, `model.safetensors`, `cnn-gru-release.json`) và giữ 100% tương thích ngược cho caller v2/v3/fruit.

### Fix #1 — Dọn bundle/sổ cũ khi `HOLD` và dọn `selection-hold.json` khi `OK`
- **File:** [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py)
- **Thay đổi tối thiểu (~20 LOC):**
  1. Thêm helper nội bộ `_purge_exported_bundle(output_dir: Path, *, model_version: str, frozen_models_path: Path | None = None) -> None`:
     - Xóa `output_dir / "model"` bằng `shutil.rmtree(..., ignore_errors=True)` nếu tồn tại.
     - Xóa `output_dir / "frozen-model.json"` (`unlink(missing_ok=True)`).
     - Với `models_lock_path = frozen_models_path if frozen_models_path is not None else output_dir / "frozen-models.json"`: chỉ xử lý khi là file hợp lệ chứa `models: dict` **và có sẵn khóa `model_version`** (tránh ghi không cần thiết vào sổ dùng chung). Khi có khóa thì `pop(model_version, None)`; nếu `frozen_models_path is None` và `existing["models"]` rỗng sau khi pop thì `models_lock_path.unlink(missing_ok=True)`, ngược lại ghi đè nguyên tử `_write_json_atomic(models_lock_path, existing)` để **giữ nguyên mọi mục của model khác**.
  2. Gọi `_purge_exported_bundle(...)` tại:
     - Nhánh `INFEASIBLE_BOTH` trong `calibrate_and_export` (cả nhánh `COVERAGE_UNATTAINABLE` lẫn `not feasible`), kèm `(output_dir / "selection-hold.json").unlink(missing_ok=True)`.
     - Nhánh `NO_COOLDOWN_GUARDRAIL_CHECKPOINT` trong `train_cnn_gru`, kèm `(output_dir / "calibration.json").unlink(missing_ok=True)`; giữ nguyên đúng 4 khóa của `selection-hold.json` (`status`, `reason`, `epochs`, `cooldown_epochs`).
  3. Tại nhánh export thành công của `calibrate_and_export`, thêm `(output_dir / "selection-hold.json").unlink(missing_ok=True)`.
- **Tests:** Kiểm 2 chiều trên cùng `output_dir`:
  - `OK -> HOLD` (cả `NO_COOLDOWN_GUARDRAIL_CHECKPOINT` lẫn `INFEASIBLE_BOTH`) với `frozen_models_path` dùng chung chứa sẵn 1 model khác (`other-model-v1`): xác nhận `model/`, `frozen-model.json` bị xóa, `model_version` hiện tại bị gỡ khỏi sổ chung, `other-model-v1` còn nguyên vẹn.
  - `HOLD -> OK`: tạo sẵn `selection-hold.json`, chạy export `OK`, xác nhận `selection-hold.json` đã bị gỡ.

### Fix #2 — Mã thoát khác 0 cho CLI `main()` khi `HOLD`
- **File:** [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py) (`main()`, dòng `3222–3274`)
- **Thay đổi tối thiểu (~6 LOC):**
  - Lưu `result = train_cnn_gru(...)` ở cả 2 nhánh (`--registration` và trực tiếp).
  - Nếu `result.get("status") == "HOLD"`: gọi `raise SystemExit(2)`.
  - Giữ exit code `0` cho `completed` và `paused` (không phá Pilot `--stop-after-epoch` hay test CLI cũ).
- **Tests:** Gọi `main()` (qua `monkeypatch.setattr(sys, "argv", ...)`) trong trường hợp `HOLD` (cả 2 lý do) xác nhận `SystemExit` với `code == 2`, và xác nhận `paused` / `completed` thoát bình thường (code `0`).

### Fix #3 — Coverage bất khả thi ghi `INFEASIBLE_BOTH` + `HOLD` khi bật `min_neg_rejection`
- **File:** [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py) (`calibrate_and_export`, dòng `1240–1377`)
- **Giữ nguyên:** [ai/calibration.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/calibration.py) vẫn ném `ValueError("Requested coverage is unattainable after negative-class rejection")` để tương thích 100% với `tests/ai/test_calibration.py:215`.
- **Thay đổi tối thiểu (~25 LOC):**
  - Bọc lời gọi `select_weighted_coverage_threshold` / `select_coverage_threshold` (dòng `1244–1258`) trong `try ... except ValueError as err:`:
    - Chỉ bắt khi `min_neg_rejection is not None and "unattainable" in str(err)` (mọi lỗi đầu vào khác như logits sai, thiếu mẫu âm/dương, `nonlab_mask` rỗng hoặc khi `min_neg_rejection is None` vẫn `raise` nguyên trạng).
    - Khi bắt được: tính `tau_neg = select_negative_rejection_threshold(...)` và `rc_curve = risk_coverage_summary(...)`, gọi `_purge_exported_bundle(...)`, xóa `selection-hold.json` cũ, ghi `calibration.json` với `calibration_status="INFEASIBLE_BOTH"`, `hold=True`, `hold_detail="COVERAGE_UNATTAINABLE"`, `threshold=None`, `tau_cov=None`, `tau_neg=float(tau_neg) if tau_neg is not None else None`, `feasible_interval=None`, `in_domain_coverage=None`, `weighted_nonlab_coverage=None`, `per_source_coverage={}`, `negative_false_accept_rate=None`, `negative_rejection_rate=None`, `negative_rejection_rate_at_threshold=None`, `min_neg_rejection=float(min_neg_rejection)`, `risk_coverage_curve=rc_curve`, rồi `return calibration_summary`.
  - `train_cnn_gru:3124-3149` đã dùng `calibration.get("tau_cov")` nên tự động trả `status="HOLD", hold_reason="INFEASIBLE_BOTH"` mà không cần sửa thêm.
- **Tests:** Kiểm `calibrate_and_export` (cả `all_in_domain` lẫn `nonlab_in_domain`) khi >20% trọng lượng in-domain có raw argmax âm: trả `INFEASIBLE_BOTH`, `tau_cov=None`, `hold=True`, không tạo `model/`. Kiểm `min_neg_rejection=None` và slice `nonlab` rỗng vẫn ném `ValueError`.

### Fix #4 — Tính trọng số cân bằng theo nguồn bằng `Fraction` chính xác
- **Files:** [ai/calibration.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/calibration.py) (`select_weighted_coverage_threshold`, dòng `246–277`), [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py) (`calibrate_and_export`, dòng `1205–1354`)
- **Thay đổi tối thiểu (~15 LOC):**
  1. Trong `ai/calibration.py`:
     - Mở rộng chú thích kiểu `sample_weights` thành `ArrayLike | Sequence[Real]` trên `_validated_weights` và `ArrayLike | Sequence[Real] | None = None` trên `select_weighted_coverage_threshold` để đạt `mypy --strict` khi truyền `list[Fraction]`.
     - Chụp `raw_weights = np.asarray(sample_weights, dtype=object)` **trước** khi gọi `_validated_weights` (vốn trả `NDArray[np.float64]`), cắt `raw_weights = raw_weights[mask]` song song `values[mask]` khi có `include_mask`, rồi tạo `frac_weights = [w if isinstance(w, Fraction) else Fraction(str(float(w))) for w in raw_weights]`.
  2. Trong `ai/cnn_gru_train.py:calibrate_and_export`:
     - Tạo song song `nonlab_exact_w: list[Fraction]` với `Fraction(1, len(by_src) * len(positions))` (khi có `in_sources`) hoặc `Fraction(1, len(nonlab_pos))` (khi không có `in_sources`), truyền `sample_weights=nonlab_exact_w` vào `select_weighted_coverage_threshold`.
     - So sánh khả thi bằng `Fraction` chính xác trên cả 3 nhánh (`nonlab_in_domain` có/không `in_sources`, và `all_in_domain`): `neg_rejection_frac >= Fraction(str(float(min_neg_rejection)))` và `active_cov_frac >= Fraction(str(float(target_coverage)))`, loại bỏ sai số bù `- 1e-12`.
- **Tests:** Thêm đúng phản ví dụ 5 nguồn (`4×6 + 1×1`) ở cả `tests/ai/test_calibration.py` (truyền `Fraction(1, 30)` × 24 + `Fraction(1, 5)`) và `tests/ai/test_cnn_gru_train.py` (`calibrate_and_export` với 1 mẫu âm có score nằm giữa 24 mẫu đầu và mẫu thứ 25 -> khẳng định kết quả là `OK`, `tau_cov` giữ ở mức 24 mẫu đầu, `weighted_nonlab_coverage == 0.8`).

### Fix #6 — Gia cố Drive mirror (so SHA, đồng bộ lại sau vòng lặp, mirror khi `HOLD`)
- **File:** [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py) (`_mirror_checkpoint_to_drive`, dòng `1965–1982`; `train_cnn_gru`, dòng `3052–3150`)
- **Thay đổi tối thiểu (~20 LOC):**
  1. Trong `_mirror_checkpoint_to_drive`: kiểm cả SHA-256 của `best_file` với `drive_dir / best_file.name` (copy lại nếu thiếu hoặc khác SHA); sau khi copy `best_file`, `last.pt`, `history.json`, quét `drive_dir.glob("best-epoch-*.pt")` và xóa mọi tệp có `.name != (best_file.name if best_file is not None else "")`.
  2. Ngay sau vòng lặp epoch, nếu `drive_dir is not None` và `(output_dir / "last.pt").is_file()`: gọi `_mirror_checkpoint_to_drive(drive_dir, output_dir, best_file, None)` để khi resume từ local với 0 epoch còn lại (do lỗi I/O Drive ở epoch cuối), Drive vẫn được đồng bộ đủ `best`, `last.pt`, `history.json` và dọn tệp best cũ.
  3. Tại 2 nhánh `HOLD`, nếu `drive_dir is not None`: gọi `_purge_exported_bundle(drive_dir, model_version=model_version)` (xóa `drive_dir / "model"`, `drive_dir / "frozen-model.json"` và gỡ `model_version` khỏi `drive_dir / "frozen-models.json"` nếu có), xóa file hold/calib ngược lại (`calibration.json` hoặc `selection-hold.json`), và `_atomic_copy` tệp biên bản `selection-hold.json` (hoặc `calibration.json`) lên `drive_dir`.
- **Tests:** Monkeypatch `_atomic_copy` lỗi khi copy `last.pt` ở epoch cuối -> resume từ local -> xác nhận Drive nhận đủ `last.pt`, `best`, `history.json` khớp SHA; kiểm tra `HOLD` xóa `drive_dir/model` cũ và đẩy `selection-hold.json` / `calibration.json` lên Drive.

### Fix #8 — Chặn fail-closed `guardrail_thresholds={}` (kèm kiểm sớm ở `train_cnn_gru`)
- **File:** [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py) (`_validate_guardrail_thresholds`, `selection_key`, `train_cnn_gru`)
- **Thay đổi tối thiểu (~10 LOC):**
  - Tách helper `_validate_guardrail_thresholds(guardrail_thresholds)` kiểm non-empty dict, khóa hợp lệ trong `_GUARDRAIL_METRIC_MAP`, giá trị số hữu hạn không phải `bool`; gọi ở cả `selection_key` lẫn đầu `train_cnn_gru` để fail-closed ngay trước epoch 1.
- **Tests:** Kiểm `selection_key(m, guardrail_thresholds={}, min_bs_support=25)` và `train_cnn_gru(..., guardrail_thresholds={})` ném `ValueError` ngay lập tức, và kiểm 1 epoch đủ `support_nonlab_bs=25` nhưng trượt `f1_nonlab_bs` hoặc `recall_negative` trả `guardrail_passed=False`.

### Fix #10 — Chuẩn hóa `epoch` và `selected_variant` trong payload `paused`
- **File:** [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py) (`train_cnn_gru`, dòng `3053–3061`)
- **Thay đổi tối thiểu (~2 LOC):**
  - `"epoch": int(history[-1]["epoch"]) if history else 0`
  - `"selected_variant": selected_variant if best_key is not None else None`
- **Tests:** Kiểm Pilot `stop_after_epoch=2` trước cooldown trả `selected_variant is None`; kiểm resume từ `last.pt` ở epoch 4 với `stop_after_epoch=2` trả `epoch == 4` (khớp `history[-1]["epoch"]`).

### Fix #11 — Kiểm tổng `domain_shares` đối xứng bằng `Fraction`
- **File:** [ai/cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py) (`cnn_bigru_weights_strict`, dòng `399`)
- **Thay đổi tối thiểu (~2 LOC):**
  - Đổi dòng `399` thành:
    ```python
    if abs(sum((Fraction(str(float(v))) for v in domain_shares.values()), Fraction(0)) - Fraction(1)) > Fraction(1, 1_000_000):
    ```
- **Tests:** Kiểm cả `{0.6, 0.2, 0.199999}` và `{0.6, 0.2, 0.200001}` đều được chấp nhận, `{0.6, 0.2, 0.199998}` bị từ chối; và kiểm tỷ lệ tổng trọng số thực tế theo từng domain trong trường hợp chưa chạm cap khớp `custom_shares`.

### Fix #5 (Test), #7 (Test), #12 (Test) — Bổ sung 3 unit test hồi quy
- **File:** [tests/ai/test_cnn_gru_train.py](file:///c:/Users/admin/code/DoAnCN_CaChua/tests/ai/test_cnn_gru_train.py)
  1. **`#5` fixture đối lập coverage:** Tạo dữ liệu có 80 controlled nhận + 20 non-lab loại, xác nhận `threshold_scope="nonlab_in_domain"` + `min_neg_rejection=0.96` trả `INFEASIBLE_BOTH` (`tau_cov=None`) trong khi `all_in_domain` trả `OK`.
  2. **`#7` resume cooldown → cooldown từ bản Drive:** `epochs=4, cooldown_epochs=2, select_cooldown_only=True`, dừng ở epoch `3`, copy từ `drive_dir` sang thư mục mới, resume sang epoch `4` với 2 kịch bản: (a) ép epoch 4 kém hơn -> giữ nguyên `best_epoch=3`, khớp `best_key`/`variant`/SHA với chạy liền mạch; (b) ép epoch 4 tốt hơn -> đổi sang `best-epoch-4-*.pt` và xóa `best-epoch-3-*.pt` ở cả local lẫn Drive.
  3. **`#12` `bg_composite_prob` trên `v3_field`:** Test trực tiếp `_CnnGruTrainTransform(aug_profile="v3_field", bg_pool_paths=[...], bg_composite_prob=...)` với monkeypatch đếm lời gọi `_composite_background`: `p=0.0` gọi `0` lần, `p=1.0` trên `is_controlled=True, cooldown=False` gọi `1` lần, `cooldown=True` gọi `0` lần, `is_controlled=False` gọi `0` lần.

---

## 3. Hạng Mục Chuyển Sang Phase 3 (`DEFER_TO_PHASE3`)

1. **`#5` (khóa registration):** Đặt tường minh `"threshold_scope": "nonlab_in_domain"` trong `registration-v4.json` và xác nhận ở preflight `package_v4.py` / `colab_cells_v4.py`.
2. **`#2` (Colab cell):** Trong `colab_cells_v4.py`, bắt riêng mã thoát `2` (hoặc kiểm trạng thái `completed` vs `paused` vs `HOLD`) trước khi chạy bước freeze/eval, và xác nhận hàng history epoch `3` của Pilot có `stage1=false`.
3. **`#6` (Drive restore):** Khi restore checkpoint từ Drive trong `colab_cells_v4.py`, đối chiếu SHA-256 của `best-epoch-*.pt` so với `last.pt["artifacts"]`.
4. **`#8` (preflight v4):** Kiểm đủ bộ khóa và giá trị `guardrail_thresholds` đã đăng ký cho v4 trước khi bấm chạy L4.
5. **`#9` (3 báo cáo phân tích full train):** Triển khai tính TP/FP/FN theo nguồn `val_select`, ma trận nhầm 2 chiều `BS–SM` & `SLS–EB`, và NegRej `val_calib` theo từng bucket `F/S/M/X` từ dự đoán từng hàng của checkpoint đã khóa trong `colab_cells_v4.py` / `eval_v4_benchmark.py`, và chạy kiểm chứng trên CPU smoke test trước khi chạy L4 30 epoch.
