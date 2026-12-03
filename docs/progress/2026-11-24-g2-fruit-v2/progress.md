# SDD ledger — plan: docs/superpowers/plans/2026-11-24-g2-fruit-v2.md

Spec: `docs/progress/2026-11-20-g2-fruit/report.md`, `_bmad-output/initiative-g2-fruit/tickets/epic-fruit-model/epic-fruit-model.md`. Phương thức chạy: Subagent-driven (người dùng chọn 24/11/2026).

Ruling: không có git nên workspace đặt ở `docs/progress/2026-11-24-g2-fruit-v2/sdd/`. Trước mỗi task chụp bản sao các tệp sẽ đụng tới vào `sdd/base-N/`. Review package là `diff -ruN` giữa base và bản hiện tại. Bước "commit" bỏ qua — vì repo không có git — nếu sai: không có lịch sử thay đổi, phải dựa vào snapshot base.

## Pre-flight

| Cặp / task | Sinh ra ↔ dùng | Phát hiện | Ruling |
| --- | --- | --- | --- |
| T1 ↔ T3 | T1 sinh `role` trong `sources.json`; T3 thêm cờ `--test-source` | Không task nào đọc `role` khi build; hai nguồn sự thật cho tập test | `run_build` lấy `test_sources` từ các nguồn có `role == "test"`. Không thêm cờ `--test-source`. Lệnh Task 4 bỏ cờ này — một nguồn sự thật — nếu sai: phải thêm cờ CLI sau |
| T2 ↔ T3 | T2 gộp group; T3 khóa test theo thành phần | Khớp: T2 chạy trước `build_rows` | — |
| T3 | `min_test_groups` mặc định 5 | Không rõ có áp cho đường v1 | Chỉ kiểm khi `test_sources` khác rỗng; đường v1 không đổi — nếu sai: v1 build sẽ vỡ |
| T3 ↔ T4 | T3 sinh `report_only_classes` | Khớp CLI `--report-only-class` | — |
| T5 | `fruit_metrics` trích từ `_EVAL_SCRIPT` (chuỗi chạy trên Colab) | Test không gọi được hàm nằm trong chuỗi | `fruit_metrics` là hàm Python thật trong `fruit_colab.py`; `_EVAL_SCRIPT` nhúng mã nguồn của nó bằng `inspect.getsource` — nếu sai: cell eval lệch hàm đã test |
| T5 ↔ T4 | T5 Step 5 cần dữ liệu T4 | T4 cần người dùng tải nguồn (T1 Step 2 HITL) | Chạy T1 (code + khảo sát), T2, T3, T5 Step 1–4 trước; dừng ở T1 Step 2 chờ người dùng — vì đây là việc chỉ người dùng làm được — nếu sai: không |
| T1 | Test `role` và sửa config | Tự nhất quán | — |
| T2 | `dhash64`, `cross_source_duplicate_groups` | Tự nhất quán; cần gọi trong `run_build` | — |
| T6, T7 | HITL | Không có code | — |

## Tasks
- T1 Step 1 (khảo sát): subagent không đọc được trang Roboflow nào (Cloudflare 403). `source-survey.md` có 8 ứng viên, mọi license/version/số theo lớp là "chưa xác minh". Đề xuất sơ bộ: không ứng viên nào đủ làm nguồn test. Việc tiếp: đọc lại các trang qua Chrome thật của người dùng (agent-browser); gặp CAPTCHA thì dừng, để người dùng tự mở.
- Task 1: complete (code Step 3–6; snapshot base-1, review clean, 2 Minor bỏ qua). Step 2 HITL còn chờ.
- T1 khảo sát xác minh qua Chrome: 7 dự án đều CC BY 4.0. Không nguồn mới nào có sunburn/target_spot; late_blight chỉ có ở bộ 9 lớp (nghi trùng TFDD). Test v2 thuần nguồn mới không phủ đủ 7 lớp → cần người dùng quyết; Task 3 giữ lại tới khi có quyết định.
- Quyết định người dùng 24/11: test v2 = nguồn role=test + bù nhóm train/val v1 chưa từng ở test v1 cho lớp thiếu. Plan Task 3/4 đã sửa theo; brief task-3 tạo lại.
- Task 2: review 1 — 2 Important (remap không gate làm v1 có thể đổi; bucket 16 bit đầu bỏ sót cặp gần trùng). Ruling: nhận cả hai. Bỏ shortcut bucket 16 bit đầu đã duyệt trước đó, vì Review Focus #1 (ảnh trùng phải ra khỏi test) là ràng buộc chính — nếu sai: tốn thêm thời gian so SIFT.
- Task 2: minor (deferred): giải mã ảnh thêm một lần cho dHash; hiệu năng chưa đo trên dữ liệu thật.
- Task 2: minor (deferred → Task 3): tên `--forced-test-group` lấy trước bước remap nên có thể lệch tên group.
- Task 2: minor (deferred): test dHash phía âm dùng gradient lật, không phải hai ảnh có texture khác nhau.
- Task 2: fix round 1/5 (2 addressed, 0 open). Task 2: complete (snapshot base-2 → hiện tại, review clean sau fix). Plan Task 4 thêm --cross-source-dedupe.
- Task 3 (báo cáo implementer): chế độ nguồn test từ chối mọi cờ khóa test cũ (--forced-test-group, --target-spot-test-date, --force-test-tfdd-mold, --a4-leaf-test-limit, --test-negative-limit); âm test v2 đến từ bước bù (nhóm âm train/val v1). Ruling: chấp nhận; Task 4 sửa lệnh build theo — một cơ chế khóa test duy nhất — nếu sai: âm test chỉ gồm âm v1 train/val, không có âm mới.
- Task 3: complete (snapshot base-3 → hiện tại, review clean, 5 minor deferred).
- Task 3: minor (deferred): `score()` trong `stratified_three_way_split` cộng float trên `set` → có thể khác bit giữa các tiến trình (PYTHONHASHSEED); nên `sorted()`.
- Task 3: minor (deferred): chưa có assert sau khóa rằng không dòng test nào có SHA thuộc `never_test_shas` (ràng buộc 626 dòng test v1).
- Task 3: minor (deferred): lock/leakage không nối theo `normalized_sha256`; chống trùng gần dựa vào `--cross-source-dedupe`.
- Task 3: minor (deferred): `read_v1_test_shas` mở `utf-8` không phải `utf-8-sig`.
- Task 3: minor (deferred): lỗi khi truyền cờ khóa test cũ ở chế độ v2 không nêu tên cờ.
- Ruling: Task 4 ghi data/test zip vào .scratch/g2-fruit-v2/colab-bundle/ (giống quy ước v1, fruit_colab build đọc BUNDLE_DIR) — tránh thêm hằng đường dẫn — nếu sai: chép tay zip.
- Task 5 Step 1–4: complete (snapshot base-5 → hiện tại, review clean). Step 5 (build gói, smoke) chờ dữ liệu Task 4.
- Task 5: minor (deferred): `fruit_colab.py` và `tests/ai/test_fruit_colab.py` bị đổi LF → CRLF; không lọt vào chuỗi render (đã kiểm), chỉ gây nhiễu diff.
- Task 5: minor (deferred): test chưa so `by_source` và các trường cũ với code inline trước đây.
- Mốc dừng ban đầu (HITL Task 1 Step 2): chờ người dùng chốt vai trò nguồn Roboflow và tải export YOLO. Phiên tiếp tục theo yêu cầu dùng Chrome đã đăng nhập.

## Tiếp tục Task 1 Step 2 và Task 4 — 24/11/2026

- Task 1 Step 2/6: tải và đối chiếu 6 ZIP YOLOv8, giải nén 3 nguồn có nhãn dùng được (15.717 cặp ảnh/TXT, 31.443 tệp đã qua CRC). `roboflow_1501_v2=test`; `roboflow_tfdd9` và `roboflow_ripeness_rotten=train`; giữ 4 nguồn v1. Xem [source-survey.md](<source-survey.md#chốt-theo-zip-yolov8-24112026>) và [scratch-inventory.csv](<scratch-inventory.csv>). `classes.json` v2 trùng byte với v1.
- Ruling: DSDG chuyển `skip` — cả v2/v3/v4 không có `mold` trong export; nhãn `disease`, `rotten` và độ chín không đủ để gán bệnh hoặc khỏe — chi phí: mất nguồn DSDG dự kiến, Mold bổ sung từ hai nguồn còn lại.
- Ruling: 1501 dùng `yolo_polygon: true` — ZIP cung cấp polygon, không phải 5 trường YOLO detection; cắt theo khung bao và giữ mặc định 5 trường cho v1 — giới hạn: không dùng mặt nạ để huấn luyện; crop có thể chứa nền. Audit bỏ nhãn YOLO không ánh xạ và đóng crop ngay theo ảnh, không sửa dữ liệu thô.
- Task 1: `intake` và `audit` exit `0`; tạo [raw-inventory.csv](<../../../.scratch/g2-fruit-v2/raw-inventory.csv>) và [audit-counts.md](<../../../.scratch/g2-fruit-v2/audit-counts.md>). `audit` đếm SHA ảnh, chưa phải cảnh của tập test. Parser regression: `88 passed, 1 skipped`; `ruff check` sạch; 682 label file/825 tuple TFDD v1 khớp snapshot.
- Ruling: Task 4 phải có zero SHA giao với **test v1**, và chỉ chấp nhận giao với train/val v1 khi có bằng chứng nhóm bù — yêu cầu zero với mọi dòng v1 trong Step 2 mâu thuẫn trực tiếp với quyết định bù từ v1 ở Task 3/4 — giới hạn: nhóm bù không phải dữ liệu mới hoàn toàn. Cả 2.652 dòng v1 được hợp nhất từ hai ZIP đã đối chiếu SHA để kiểm tra; không sửa ZIP v1.
- Task 4: dừng preflight đo chi phí sau khi vào gom cảnh SIFT, chưa tạo ZIP. Review xác nhận hai thiếu sót: nhánh khóa nguồn test không kiểm `never_test_shas`; nhánh bù chấp nhận ảnh train mới dù không có trong train/val v1. Lệnh v2 cũ cũng không nạp 220 ảnh âm test v1.
- Bản build chính thức dùng `--v1-bundle-dir` cùng CSV hợp nhất. Loader đối chiếu receipt, hai manifest ZIP và SHA của từng PNG; tái dùng dòng trùng danh tính, bổ sung PNG còn thiếu không mã hóa lại, nối alias nhóm v1 trước khi chia và giữ các nhóm healthy A4 chứa dòng test v1 khi áp cap. Nhánh v1 không dùng cờ này. Dòng bù chỉ được chọn nếu cả thành phần khớp `(class_id, source, sha256, original_sha256)` trong train/val v1; role-test mới không được giao SHA với v1. Dedupe nối SHA crop/original chung không gian để tránh lọt giao hai cột.
- Build chính thức exit `0`: 10.201 dòng (`train 3.860`, `val_select 795`, `val_calib 706`, `test 4.840`), `leakage_pairs=0`. SHA ZIP: data `a7fc8276c80fd908e97bb2481e6e07fec1e329aafa7fbf897632205efcac645a`; test `2fc0ebb5ad92f958a0712bdf55d5b2d535c30b42f010a852313ffd2db06e35b5`; receipt `8c36126775bbfed3503f27db9b547d3296bfd1c4bef687fd8a5447ffad49eb27`.
- Dedupe evidence: physical-scene clustering `9.167` bản ghi → `5.067` tên nhóm trong `1.246,1s`; cross-source dHash/SIFT `142` cặp kiểm SIFT, `28` cặp xác nhận, `28` nhóm remap / `127` dòng ảnh hưởng trong `134,2s`; OpenCV 5.0.0, 2 threads. Giới hạn đã ghi trong Task 2: bucket 4×16-bit có thể bỏ sót Hamming 4–6 khi bit khác chạm cả 4 chunk.
- [Verifier](<sdd/verify-task4.py>) exit `0`, status `PASS`: kiểm `10.201` PNG, `0` collision group/SHA/original/path/union, v2-test vs v1-test `0` trên crop/original/union/rows, `626/626` dòng test v1 đi vào train/val đúng một lần, `27/27` tầng val đủ hai tập, và mỗi 8 lớp có ít nhất 5 component test. V2-test giao train/val v1 ở `337` crop / `331` original là các fallback đã chứng minh, không phải giao test v1. Report SHA `5b375582a43680cf5bc6f4d6aff664ac7652add0a2461efaa8423b6e71ec4362`.
- Test provenance: `4.503` dòng 1501 mới (1.501 BER, 1.501 early blight, 1.501 healthy), `168` dòng quả bù (late blight 27, mold 60, sunburn 6, target spot 75), `169` dòng âm bù (lá G2 75, phi lá G2 28, lá A4 66). Cả `337` dòng bù khớp danh tính train/val v1.
- Fixture kiểm policy: `29/29`; CLI trả exit 2 khi sai số dòng hoặc đọc metadata ZIP bất hợp lệ.
- DSH `desktop`: Context Mode 2.2.1 nối MCP stdio và chạy `ctx_execute` trong đúng workspace; dùng adapter `opencode` để nhận cwd vì upstream không có `dsh`; chưa cài hook OpenCode. Claude-Mem 16.0.1 local worker chạy, `mem_search` và `mem_context` đọc được dữ liệu cũ, không bật ingest/summarize của DSH. Không thay mô hình, không khởi động trình duyệt cloud.
- Task 4: complete, build và verifier PASS. Còn lại trong kế hoạch: Task 5 Step 5 (đóng gói Colab v2 và smoke F2 CPU 1 epoch), sau đó Task 6 HITL chốt gate trước khi mở eval, rồi Task 7 chạy Colab và quyết định promote.

## Task 5 Step 5 — 24/11/2026

Skill: `superpowers:executing-plans`, `superpowers:systematic-debugging` (smoke trượt hiệu chuẩn), `superpowers:verification-before-completion`, context-mode cho output lớn, claude-mem lưu work state.

- Kiểm lại Task 4 trước khi làm: `verify-task4.py --root .` exit `0`, `PASS`; SHA data/test zip khớp ledger.
- Trước build: `pytest tests/ai/test_fruit_colab.py` `11 passed`; `ruff check` và `mypy --follow-imports=silent` sạch.
- `fruit_colab.py build` exit `0`. `registration.json` SHA-256 `692a9b4dbda492c19602d53a4d0dce63518a6776e423a44f8efff58622911f51`: `run_id = seed = g2-fruit-v2`, `n_train = 3.860`, `samples_per_epoch = 4.992`, `steps_per_epoch = 156`, `total_steps = 3.432` cho F0 và F2; sampler nhận capacity. `inputs_sha256` khớp `manifest.csv` trong data zip và hai zip. `counts` chỉ có train/val vì manifest lấy từ data zip, giống v1.
- Code zip `g2-fruit-code.zip` SHA-256 `642535f5181b9e09a5015a8520e46fb87fa597cfacd81db8a90623d021c1f573`: 14/14 hash nội bộ khớp, `registration.json` trong zip trùng bản ngoài.
- Part: data 20, test 28, mỗi part `<= 50 MiB`, ghép lại khớp SHA zip gốc. Notebook `ai/notebooks/g2-fruit-v2-colab.ipynb`: 4 cell code compile được, chứa SHA code zip, `WORKDIR /content/g2-fruit-v2-run`, không còn `"g2-fruit-v1"`.
- Smoke lần 1 (F2, CPU, `epochs = 1`, `samples = 64`, không pretrained, `artifact_kind = "fixture"`): train 2 step xong, rồi `ValueError: Requested coverage is unattainable after negative-class rejection`. Nguyên nhân: model ngẫu nhiên 2 step chọn `not_tomato_fruit` làm top-1 cho quá nhiều dòng in-domain của `val_calib`; lần 2 đo được `negative_rejection_rate 0.766`. Guard đúng, không sửa code.
- Ruling: smoke dùng `target_coverage = 0.5` chỉ cho bundle fixture; `registration.json` giữ `0.85` — smoke kiểm đường ống, không kiểm chất lượng; v1 qua được ở 0,85 là do may với trọng số ngẫu nhiên — nếu sai: model F2 thật trên Colab vẫn có thể trượt guard này sau 22 epoch nếu dự đoán âm cho hơn 15% `val_calib` in-domain; khi đó export thất bại, không ra bundle sai.
- Smoke lần 2 exit `0`, `status completed` sau 275,9 s: `temperature 2.047`, `threshold 0.1597`; `validate_cnn_gru_export(smoke-bundle, class_ids=None)` trả 8 lớp quả, `artifact_kind = "fixture"`; `CnnGruPredictor(..., class_ids=None).predict` chạy được. Bundle ở `.scratch/g2-fruit-v2/smoke-bundle/`.
- Inventory: 63 dòng `created` thay 4 dòng `planned` (code zip, 49 tệp part, 3 tệp bundle, tệp train smoke, 1 dòng tổng cho 5.362 tệp data giải nén).
- Task 5: complete. Tiếp theo: Task 6 HITL, người dùng chốt gate v2 trước khi chạy cell eval.
- Dữ kiện cho gate (đọc từ `test.csv` của test zip, không có dự đoán): nhóm test theo lớp: BER 827, early blight 633, healthy 1.404, late blight 18, mold 18, sunburn 5 (6 dòng), target spot 68, `not_tomato_fruit` 156. Âm: `g2_leaf_neg` 75 dòng, `leaf_fruit_a4_neg` 66, `g2_nonleaf_neg` 28. Bốn nguồn lá của điều kiện 3 trong gate v1 không có trong test v2.

## Task 6 — 24/11/2026

- Người dùng chốt gate v2 "như đề xuất" (24/11/2026), trước khi chạy cell eval. Decision v2 ghi vào `_bmad-output/initiative-g2-fruit/tickets/epic-fruit-model/epic-fruit-model.md`, giữ Decision v1. Test zip v2 SHA-256 `2fc0ebb5ad92f958a0712bdf55d5b2d535c30b42f010a852313ffd2db06e35b5`.
- Điều kiện 3 dùng `g2_leaf_neg` + `leaf_fruit_a4_neg` (141 dòng); `g2_nonleaf_neg` chỉ báo cáo. Cả 7 lớp quả có `test_groups >= 5`, sunburn đúng 5.
- Task 6: complete. Tiếp theo: Task 7 (Colab T4: preflight, upload, train F0/F2, đối chiếu frozen, rồi eval, parity, report).

## Task 7 Step 1 — phiên 1 (24/11/2026)

Skill: `agent-browser` (`--auto-connect` vào Chrome của người dùng, session `g2fruit-3ddf290a998c`), `superpowers:executing-plans`, `superpowers:verification-before-completion`.

- Notebook `g2-fruit-v2-colab.ipynb` tải lên Colab (Drive id `1-Kh2wNaaCtuX858uMzSRXxTcEs0AghtS`). Preflight `CNN_GRU_PREFLIGHT`: Tesla T4 15,6 GB, đĩa trống 120,8 GB, torch 2.14.1+cu130, Python 3.13.16, `run_nonce 6bb206547b27453a`.
- Upload qua `files.upload` đo được ~2,6 phút/part 50 MiB; sau ~38 phút mới xong 15/49 tệp. Ước tính tổng GPU cần ~4 giờ (upload ~2 giờ + train F0/F2 ~2 giờ 20 theo tỷ lệ 4.992/1.856 samples so với v1 52 phút + eval), quota còn ~2 giờ.
- Quyết định người dùng: dừng upload, ngắt runtime ("Ngắt kết nối và xoá thời gian chạy"), đưa 3 zip lên `MyDrive/TomatoAI/g2-fruit-v2/` (tạo mới; trước đó chưa có thư mục `TomatoAI`). Cell upload chép thẳng từ Drive khi kích thước và SHA khớp; cell train có `--drive-dir` nên resume được giữa các phiên.
- Drive upload: code zip xong; data zip và test zip đang tải. Drive dùng 10,95/15 GB trước khi tải; 3 zip chiếm 2,43 GB.
- Rủi ro: checkpoint đồng bộ lên Drive mỗi epoch (`last.pt` ~271 MB, best ~124 MB mỗi experiment). Nếu Drive mount đẩy bản bị ghi đè vào Thùng rác thì quota có thể đầy giữa chừng; cần theo dõi dung lượng và dọn Thùng rác khi train.
- Drive upload xong: `MyDrive/TomatoAI/g2-fruit-v2/` có `g2-fruit-code.zip` 60 KB, `g2-fruit-data.zip` 957,9 MB, `g2-fruit-test.zip` 1,33 GB (khớp kích thước local); SHA do `copy_from_drive` của cell upload kiểm khi chạy. Drive còn ~1,79 GB trống (13,21/15 GB). Cách upload: bấm "Mới > Tải tệp lên" rồi `agent-browser upload` vào input Drive vừa tạo; drop giả lập bị Drive bỏ qua.
- Chưa train, chưa eval. Phiên sau: mount Drive, chạy preflight → upload (chép từ Drive) → train; checkpoint F0/F2 cần thêm khoảng 0,8–1 GB trên Drive.

## Task 7 Step 1 — phiên 2 (24/11/2026)

- `agent-browser` dùng lại Chrome đã đăng nhập và notebook v2. Preflight mới in `CNN_GRU_PREFLIGHT` lúc 21:16:36 (UTC+7), Tesla T4. Nút file Colab thêm ô `drive.mount('/content/drive')`. Lần upload trước khi cấp quyền Drive chuyển sang `UPLOAD_PART_WAIT`; ngắt ô bằng `KeyboardInterrupt`, chạy ô mount tới `Mounted at /content/drive` rồi mới chạy lại upload.
- Upload Drive-first in hai dòng `ARCHIVE_READY`: data `1004460248` byte / `a7fc8276c80fd908e97bb2481e6e07fec1e329aafa7fbf897632205efcac645a`, test `1426169642` byte / `2fc0ebb5ad92f958a0712bdf55d5b2d535c30b42f010a852313ffd2db06e35b5`; `UPLOAD_ALL_VERIFIED` code `61239` byte / `642535f5181b9e09a5015a8520e46fb87fa597cfacd81db8a90623d021c1f573`. Không tải lại từ máy.
- Bấm chạy train lúc 21:29:39 (UTC+7). Output train xác nhận F0 epoch 1/22, `global_step=156`, `train_loss=1.305607`. Train chạy tuần tự F0, F2 (22 epoch mỗi model). Mỗi epoch đồng bộ checkpoint trước khi in `CNN_GRU_EPOCH`. Chưa có SHA `G2_FRUIT_PHASE1_FROZEN`; chưa chạy eval.
- Drive đã hiện `F0/last.pt` (422,9 MB), `history.json` và best checkpoint (106,2 MB). Dung lượng lên 14,35/15 GB; Thùng rác có các best checkpoint F0 bị thay thế. Người dùng duyệt dọn sạch Thùng rác và xác nhận phạm vi xoá vĩnh viễn; đã bấm xác nhận lúc khoảng 22:12 (UTC+7). Chỉ số dung lượng Drive đọc lại: 13,77/15 GB.
- Mốc 22:14 (UTC+7): F0 epoch 17/22, `global_step=2651`, best epoch 11, `best_s_select=0.889058`. Colab báo thời lượng runtime hữu hạn; giữ `last.pt` và dùng resume nếu phiên hết trước khi chạy xong F2. Chưa có ZIP kết quả v2 trên máy.
- Mốc 22:28: F0 đủ 22 epoch, `CNN_GRU_CALIBRATED` chọn epoch 11/raw, temperature `0.874377`, threshold `0.979112`, guardrail val đạt. F2 bắt đầu ngay sau F0. Mốc 22:48: F2 đã đồng bộ epoch 8/22, `global_step=1247`, best epoch 8/raw, `best_s_select=0.887917`. Colab báo hết hạn mức miễn phí ngày nhưng runtime vẫn thực thi; chưa chạy eval và chưa có marker Phase 1.
- Mốc 23:01: F2 đã đồng bộ epoch 13/22, `global_step=2027`, best epoch 13/EMA, `best_s_select=0.904693`. Nếu runtime bị ngắt, cell train sẽ resume từ `F2/last.pt`; không cần train lại F0 hoặc các epoch F2 đã ghi.
- Mốc chốt 23:08–23:14: quota Colab hết; runtime đã rời trạng thái GPU nhưng notebook còn output. Xác minh cuối: F0 `22/22`, F2 `epoch=14/22`, `global_step=2183`, best epoch 13/EMA, `best_s_select=0.904693`; không có lỗi, chưa có `G2_FRUIT_PHASE1_FROZEN`, chưa eval.
- Trên Drive, `g2-fruit-v2/F2` có `last.pt` 469,2 MB và `history.json` 7 KB, sửa lúc 23:04. Danh sách lúc kiểm tra chưa hiện `best-epoch-13-ema.pt`. Chưa xác nhận resume: `cnn_gru_train.py` yêu cầu best checkpoint đúng tên và SHA trong `last.pt`; đang kiểm tra file đó và trạng thái frozen của F0. Drive báo 14,86/15 GB.

## Task 7 Step 1 — phiên 3 (25/11/2026)

- Log cũ ghi F2 tới epoch 14, nhưng `torch.load(..., weights_only=True)` trên bản `F2/last.pt` thực tế của Drive cho epoch 11, bước 1.715, SHA-256 `bd3d3a2bf5e1eb563129d1c46d2af82528f4649fe94057868a0201a0380523dd`. Không tìm thấy `best-epoch-13-ema.pt` trong thư mục F2 hoặc Thùng rác. Khôi phục đúng tệp `F2/best-epoch-10-raw.pt` từ Thùng rác; SHA-256 `3fa36b6e2e4d3cddd1eccf44be4999beaefaaa17a64701273cc698eebc6aed85` khớp `last.pt`, và epoch, variant, selection key đều khớp. Mốc resume: epoch 12/22.
- F0: đối chiếu SHA của cả ba tệp export với khóa riêng trên Drive, khớp cả ba; khóa F0 SHA-256 `1bab8313a3f9d3056784230e45d2bbe75c57bb1aa4c67b260494717f5979b7d9`. Giữ F0 và giữ nguyên đăng ký, dữ liệu, gate v2.
- Preflight mới (`2026-11-25T04:31:29Z`) nhận Tesla T4; mount và staging đã kiểm lại SHA cả ba ZIP. Colab báo `T4 RAM cao cấp` và 79,57 đơn vị điện toán. Chưa bấm cell train hoặc eval trong phiên này; cần xác nhận trước khi dùng đơn vị điện toán cho train.
- Goal DSH vẫn `paused`: công cụ trả `the model cannot resume a paused goal; the user must resume it`. Không tạo goal thay thế vì goal cũ vẫn tồn tại.
- Người dùng cho phép dùng đơn vị điện toán hiện có, không mua thêm. Bấm train lúc khoảng 11:46:35 (UTC+7). Notebook in `G2_FRUIT_SKIP_FROZEN F0`, rồi in epoch đầu tiên của phiên là F2 epoch 12/22, bước 1.871, loss `0.156425`. Đây là resume từ epoch 11, không train lại từ đầu.
- Lúc 12:04:26, F2 hoàn tất 22/22 epoch, `global_step=3430`, chọn epoch 17/EMA, `best_s_select=0.907317`; temperature `0.925564`, threshold `0.966189`, tỷ lệ từ chối lớp âm ở calibration 1,0. `G2_FRUIT_PHASE1_FROZEN` báo SHA-256 `56b7e2e2994ba95b9d168e0ec99e2ffa48e40df162b63bd0dfef88d8c56f4832`.
- ZIP train v2 local có 234.821.130 byte, SHA khớp marker. Kiểm đủ 15 mục, SHA của 6 tệp model, khóa root và hai khóa riêng, SHA registration/manifest. `validate_cnn_gru_export(require_trained=True, class_ids=None)` pass cả F0/F2, cùng 8 lớp và kích thước ảnh 288. Sau kiểm chứng mới bấm ô eval v2.
- Lúc 12:15, Colab in `G2_FRUIT_PHASE2_DONE` với SHA-256 `a62c69ea7d67e79d07f6b0cd7bcabe2e2bb47b23ba75e8e77cd22877375ba0fa`; ZIP test local có 15.543.217 byte và SHA khớp. Đối chiếu khóa frozen giữa hai ZIP, định danh 4.840 dòng prediction mỗi model với manifest test v2 và tính lại metrics từ hai CSV.
- Parity CPU Windows: F0 `4.053e-06`, F2 `3.815e-06`, cùng đạt `<= 1e-4`. Kết luận Task 7: không promote. F2 trượt macro-F1 (`0.536574 < 0.566770`), group recall (4/7 lớp dưới `0.60`) và coverage (`0.589381 < 0.70`). Điều kiện nhận nhầm lá đạt (`0/141`). Giữ bundle smoke cho app test; kết quả và bảng từng lớp ở [report.md](report.md).
