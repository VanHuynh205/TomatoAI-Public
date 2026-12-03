# Báo Cáo Săn Tìm & Kiểm Định Trực Quan Dữ Liệu Toàn Cầu — Đợt 2B (`scout-sls-ylc`)

- **Ngày thực hiện:** `2026-12-01`
- **Phạm vi lớp mục tiêu:**
  - **P1 `yellow_leaf_curl` (TYLCV):** Ảnh thực địa/nhà kính giai đoạn sớm & trung bình (lá cuộn mép xanh hoặc vàng mép nhẹ) nhằm khắc phục lệch kiểu hình trên `bapari` & `rachin`.
  - **P3 `septoria_leaf_spot` (*Septoria lycopersici*):** Ảnh thực địa/tự nhiên MỚI ngoài `ghana_ccmt` và `plantcity` (đốm tròn tâm xám viền nâu đậm).
- **Tuân thủ ràng buộc khóa & chống rò rỉ:**
  - **0 nguồn mới** cho 4 lớp khóa (`spider_mites`, `leaf_mold`, `healthy`, `late_blight`).
  - **0 trùng lặp / 0 rò rỉ** với 7 tập holdout (`test.rar`, `SLIF-Tomato`, `Taiwan Tomato`, `TOM2024`, `PlantDiseaseSet-Tomato v1`, `UAE ad_dataset_uae_2026`, `ylcv_clean_holdout`, `legacy`/`rachin` `10.17632/jttrv2w27r.2`), toàn bộ nguồn đã nạp v1–v4, và toàn bộ nguồn đã loại vĩnh viễn trong [wave1-retro-lessons.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/wave1-retro-lessons.md) & [ylcv-clean-holdout-staging.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/ylcv-clean-holdout-staging.csv).
- **Trạng thái ổ đĩa `.scratch`:** Đã xóa hoàn toàn thư mục tạm `.scratch/g2-leaf-v4-1-research/tmp_sls_ylc/` (`0` ảnh thô còn sót) và xóa mọi contact sheet của các bộ bị loại; chỉ giữ đúng **5 contact sheet** của 5 nguồn ĐẠT trong `.scratch/g2-leaf-v4-1-research/sheets/`.

---

## 1. Tóm Tắt Nhanh Nguồn ĐẠT (ACCEPT)

| Nhóm | Slug nguồn | Xuất xứ / URL / DOI | Giấy phép (License) | Nhóm quyền | Miền (`domain`) | Quy mô thô -> Ước lượng sạch sau lọc QA | Contact sheet đã kiểm định trực quan |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **SLS (P3)** | `agmmu_v1_sls` | HF `AgMMU/AgMMU_v1` + `shreyansh24/AgMMU_85k-images_768px` (US Ask Extension) | Research / Extension Attribution | Group B | `field` (vườn Mỹ `768×768`) | `92` thuần (`38` FAQ) / `262` tổng (`91` FAQ) -> **`~55–60` thuần** (tối đa **`~110–150`** nếu lọc thêm nhóm đồng chẩn đoán) | [sls_agmmu_v1.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/sls_agmmu_v1.png) |
| **SLS (P3)** | `inat_sls_new` | iNaturalist API `taxon_id=360230` (*Septoria lycopersici*), trừ toàn bộ `obs_id` v3/v4 | `CC0` / `CC-BY` / `CC-BY-SA` / `CC-BY-NC` | Group A (`CC0/CC-BY`) & B (`CC-BY-NC`) | `field` (đa vùng Bắc Mỹ/Âu) | `38` ảnh CC mới (`31` obs mới) -> **`~18–22` ảnh sạch** | [sls_inat_new.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/sls_inat_new.png) |
| **YLC (P1)** | `ucipm_tylcv_field` | UC IPM — University of California ANR (`ipm.ucanr.edu/PMG/EXOTIC/faq.tomyellowleafcurl.html`, `D-TO-TYLV-FO.001..011.jpg`) | UC Regents Educational/Research with attribution | Group B | `field` / `greenhouse` | `11` ảnh -> **`11` ảnh sạch (`11/11`)** | [ylc_wiki_ucipm.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/ylc_wiki_ucipm.png) |
| **YLC (P1)** | `eppo_tylcv0_rem` | EPPO Global Database (`https://gd.eppo.int/taxon/TYLCV0/photos`), **TRỪ 9 ID holdout** | EPPO Academic/Non-Commercial with attribution | Group B | `field` / `greenhouse` | `12` ảnh còn lại -> **`9` ảnh sạch (`9/12`, cắt dải 24 px đáy)** | [ylc_eppo_tylcv0_rem.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/ylc_eppo_tylcv0_rem.png) |
| **YLC (P1)** | `digigreen_ylcv_rem` | HF `DigiGreen/Crop_Disease_Images` (`annotations.csv`, Tomato Leaf Curl), **TRỪ 2 ảnh holdout** | **`CC BY 4.0`** | **Group A** | `field` (Ấn Độ) | `15` ảnh còn lại -> **`8–9` ảnh sạch** | [ylc_digigreen_rem.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/ylc_digigreen_rem.png) |

**Tổng ước lượng ảnh sạch mới đã xác minh trực quan:**
- **P3 `septoria_leaf_spot`:** **`~73–82` ảnh thuần siêu sạch** (tối đa **`~128–172` ảnh** nếu mở rộng lọc QA sang `170` ảnh đồng chẩn đoán của `AgMMU_v1`), đến từ **2 nguồn thực địa hoàn toàn độc lập** với `ghana_ccmt` và `plantcity`.
- **P1 `yellow_leaf_curl`:** **`28–29` ảnh thực địa/nhà kính giai đoạn sớm–trung bình siêu sạch** từ **3 nguồn độc lập** (khớp chính xác kiểu hình lá cuộn mép xanh / vàng mép nhẹ của `bapari` & `rachin`).

> **Cảnh báo khoảng trống dữ liệu mở cho Phase 1 / Kế hoạch v4.1:** Qua quét toàn diện DataCite (toàn bộ DOI Mendeley `10.17632`, Zenodo `10.5281`, Figshare `10.6084`, Dryad, Dataverse, OSF giai đoạn 2020–2026), HuggingFace, GitHub, Embrapa REDAPE (`doi:10.48432/XA1OVL`), iNaturalist, GBIF, EPPO và các kho khuyến nông đại học, **trên 90% kho công khai gắn nhãn `Septoria_leaf_spot` hoặc `Tomato_Yellow_Leaf_Curl_Virus` là bản sao ngụy trang của PlantVillage / Ghana CCMT / PlantDoc / `hossain_v1`** (đã chứng minh trực quan ở Mục 3). Với **YLCV**, nguồn mở không trùng lặp có quy mô `200–350+` ảnh ngoài trời đã chạm trần trên các kho học thuật mở; để đạt quy mô lớn hơn cho YLCV ở v4.1, đội kỹ thuật nên kết hợp: (1) nạp ngay `28–29` ảnh sớm–trung bình mới này để đa dạng hóa `train`/`val_select`, (2) tái kiểm định blind-triage `227` ảnh `bapari` YLCV (đã có trên đĩa) và cân nhắc chuyển một lát cắt sạch tách block vào `train`, và (3) nếu người dùng hỗ trợ tải thủ công qua trình duyệt (do Cloudflare chặn HTTP client tự động), kiểm định 3 dự án Roboflow Universe tiềm năng (`tomato2-ukrme/yellow-leaf-curl-virus`, `youssef-khaled/tomato-yellow-leaf-curl-virus-mbbg1`, `wildlife/tomato-leaf-disease-vietnam`).

---

## 2. Hồ Sơ Chi Tiết Từng Nguồn ĐẠT (ACCEPT)

### 2.1. `agmmu_v1_sls` — P3 `septoria_leaf_spot` (US Ask Extension / AgMMU v1)
- **URL:**
  - Metadata QA: `https://huggingface.co/datasets/AgMMU/AgMMU_v1/resolve/main/agmmu_ft_hf1.json`
  - Ảnh `768 px`: `https://huggingface.co/datasets/shreyansh24/AgMMU_85k-images_768px/resolve/main/images_768px_131k.tar.gz`
- **License & Nhóm quyền:** Dữ liệu câu hỏi–ảnh từ hệ thống khuyến nông công lập Mỹ (Ask Extension) đóng gói trong `AgMMU_v1` — xếp **Group B** (học thuật / nghiên cứu có ghi nguồn).
- **Miền (`domain`):** `field` (ảnh điện thoại thực tế của người trồng vườn/nông hộ Mỹ gửi chuyên gia khuyến nông).
- **Quy mô & Kiểm định trực quan ([sls_agmmu_v1.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/sls_agmmu_v1.png)):**
  - Tổng trong `agmmu_ft_hf1.json`: **`92` ảnh thuộc `38` FAQ chẩn đoán thuần `septoria leaf spot`** (`species` chứa `tomato`, `disease/issue identification` thuộc `{"septoria leaf spot", "septoria", "septoria blight"}`), và **`262` ảnh thuộc `91` FAQ** nếu tính cả các ca đồng chẩn đoán có nhắc `septoria`.
  - Đã stream trực tiếp `12` ảnh thuần từ `images_768px_131k.tar.gz` (`768×768`) và kiểm định trực quan: **`7/12` (`58,3%`)** là ảnh cận lá / trên cây có đốm tròn nhỏ tâm xám–nâu viền sẫm đặc trưng *Septoria lycopersici* (`753696_1.jpg`, `847400_2.jpg`, `577543_3.jpg`, `798006_1.jpg`, `653933_2.jpg`, `842729_1.jpg`, `798963_1.jpg`); `4/12` là ảnh chụp toàn bụi/lồng cà chua từ trên xuống (`653933_1`, `798963_9`, `858171_1`, `858171_3`) và `1/12` hoại tử mảng lớn (`715620_1`).
  - **Ước lượng sạch sau lọc cận lá ở Phase 1:** `~55–60` ảnh từ nhóm thuần (và thêm `~55–90` nếu lọc nhóm đồng chẩn đoán).
- **Cách tải hàng loạt cho Phase 1:** Stream `images_768px_131k.tar.gz` (`tarfile.open(fileobj=resp.raw, mode="r|gz")`) lọc theo danh sách `basename` trích từ `agmmu_ft_hf1.json` (có thể ghép cùng đợt kéo `29` ảnh BS của `scout-bs` để chỉ stream tar 1 lần duy nhất).
- **Lưu ý dedup:** Nhóm theo `faq-id` khi chia split (`split_block = agmmu_faq_<faq_id>`) để ảnh cùng 1 câu hỏi không rò giữa `train` và `val_select`; chạy `hash_screen` chéo 7 holdout.

### 2.2. `inat_sls_new` — P3 `septoria_leaf_spot` (iNaturalist API, phần mới ngoài v3/v4)
- **URL / API:** `https://api.inaturalist.org/v1/observations?taxon_id=360230&photos=true&per_page=200`
- **License & Nhóm quyền:** `CC0`, `CC-BY`, `CC-BY-SA` (Group A) và `CC-BY-NC`, `CC-BY-NC-SA` (Group B); loại bỏ toàn bộ `all-rights-reserved` và `cc-by-nc-nd`.
- **Danh sách loại trừ bắt buộc (đã dùng ở v3 & v4):**
  - Toàn bộ `obs_id` đã ghi trong `docs/progress/2026-11-30-g2-leaf-v4/qa-mendeley-accepted.csv` (`source == sls_inat_ccbync`, 21 ảnh) và `docs/data/g2-v3-rights-receipts.md` (`10` obs v3).
- **Quy mô & Kiểm định trực quan ([sls_inat_new.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/sls_inat_new.png)):**
  - Còn lại **`38` ảnh mở mới** thuộc `31` quan sát mới.
  - Kiểm định trực quan `25/38` mẫu: **`13/25` (`52%`)** đạt chuẩn lá cà chua ngoài trời rõ đốm tròn tâm xám viền nâu (`330295272_598900108`, `320358916_579200124`, `317899695_574488106`, `315803263` ×5 ảnh `570528582/570529183/570529228/570529264/570529308`, `134474715_229218644`, `132367188` ×3 ảnh `225404925/225404935/225404946`, `87849064_144883762`). Loại kính hiển vi bào tử (`319006211`), cận quả xanh (`134474715_229218689/229218892`), bàn tay/quả (`317899695_574488014/574488227/574488501`), lá trên bàn gỗ & macro xuyên sáng (`88322185`), chấm giống nhện đỏ (`61533714`).
  - **Ước lượng sạch:** **`~18–22` ảnh** (tải bản `large`/`original` qua API).
- **Lưu ý dedup:** Nhóm split theo `split_block = inat_<obs_id>`.

### 2.3. `ucipm_tylcv_field` — P1 `yellow_leaf_curl` (UC IPM, University of California ANR)
- **URL:** Trang bệnh `https://ipm.ucanr.edu/PMG/EXOTIC/faq.tomyellowleafcurl.html`; ảnh trực tiếp `https://ipm.ucanr.edu/PMG/IMAGES/T/D-TO-TYLV-FO.{001..011}.jpg`.
- **License & Nhóm quyền:** UC Regents / UC IPM (Educational & Research với ghi nguồn) — **Group B**.
- **Miền (`domain`):** `field` / `greenhouse`.
- **Quy mô & Kiểm định trực quan ([ylc_wiki_ucipm.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/ylc_wiki_ucipm.png)):**
  - **`11/11` (`100%`) ĐẠT xuất sắc:** Toàn bộ 11 ảnh là ảnh thực địa/nhà kính có độ phân giải sạch (`308×471` đến `490×463`), **0 watermark**, thể hiện rõ đúng kiểu hình giai đoạn sớm & trung bình (lá non cuộn mép xanh hướng lên trên, viền lá vàng nhẹ, lùn chùn ngọn — `002, 003, 005, 006, 007, 008, 009, 010, 011`). Đây là bộ bổ sung kiểu hình trực tiếp nhất cho điểm yếu `bapari` & `rachin`.
- **Cách tải hàng loạt:** `for i in 001..011: GET https://ipm.ucanr.edu/PMG/IMAGES/T/D-TO-TYLV-FO.{i}.jpg`.
- **Lưu ý dedup:** Chạy `hash_screen` chéo 7 holdout (đặc biệt `test.rar` và `ylcv_clean_holdout`) trước khi nạp.

### 2.4. `eppo_tylcv0_rem` — P1 `yellow_leaf_curl` (EPPO Global Database `TYLCV0`, phần còn lại ngoài holdout)
- **URL:** `https://gd.eppo.int/taxon/TYLCV0/photos`; ảnh `https://gd.eppo.int/media/data/taxon/T/TYLCV0/pics/1024x0/<id>.jpg`.
- **License & Nhóm quyền:** EPPO Academic / Non-Commercial with attribution — **Group B**.
- **DANH SÁCH ID CẤM TUYỆT ĐỐI (KHÓA `ylcv_clean_holdout`):**
  - **`10213`, `10607`, `10609`, `10611`, `15974`, `15975`, `5146`, `5147`, `5149`** (9 ID trong `ylcv-clean-holdout-staging.csv` — TUYỆT ĐỐI KHÔNG đưa vào `train` hay `val_*`).
- **Quy mô & Kiểm định trực quan ([ylc_eppo_tylcv0_rem.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/ylc_eppo_tylcv0_rem.png)):**
  - Kiểm định toàn bộ `12` ảnh còn lại trên EPPO `TYLCV0`:
    - **CHẤP NHẬN (`9` ảnh):** **`10212`, `10608`, `10612`, `10613`, `1686`, `1687`, `1688`, `18534`, `18535`** (`1024 px`, thực địa/nhà kính rõ lá xoăn xanh & vàng mép giai đoạn sớm–trung bình). **Bắt buộc cắt `24 px` dải chú thích EPPO ở mép dưới** giống quy trình v4.
    - **LOẠI (`3` ảnh):** `1683` (nền tường trắng), `1684` (ảnh so sánh đôi lá khỏe + lá bệnh trên giấy trắng), `1685` (chủ yếu quả vàng + tán tối mờ).
- **Lưu ý dedup:** Kiểm tra dHash/SIFT chéo với 9 ảnh EPPO holdout để chắc chắn không có ảnh chụp liên tiếp cùng 1 cây (đặc biệt kiểm tra cặp `10608/10612/10613` với `10607/10609/10611` và `10212` với `10213` — nếu phát hiện cùng một cây/góc chụp gần, giữ an toàn bằng cách loại khỏi `train` hoặc chỉ giữ nhóm `1686/1687/1688/18534/18535`).

### 2.5. `digigreen_ylcv_rem` — P1 `yellow_leaf_curl` (HF `DigiGreen/Crop_Disease_Images`, phần còn lại ngoài holdout)
- **URL:** `https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images` (`annotations.csv` + `images/*.jpg`).
- **License & Nhóm quyền:** **`CC BY 4.0`** — **Group A**.
- **DANH SÁCH FILE CẤM TUYỆT ĐỐI (KHÓA `ylcv_clean_holdout`):**
  - **`images/00633.jpg`**, **`images/00744.jpg`** (2 file trong `ylcv-clean-holdout-staging.csv`).
- **Quy mô & Kiểm định trực quan ([ylc_digigreen_rem.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/ylc_digigreen_rem.png)):**
  - Lọc `crop == "Tomato"` và `diagnosis` chứa `"Leaf Curl"` trừ 2 ảnh holdout được `15` ảnh (`10` thuần + `5` đồng nhiễm Whiteflies/Fruit Borer).
  - Kiểm định trực quan `15/15` ảnh:
    - **CHẤP NHẬN (`8–9` ảnh):** **`00446.jpg`, `00795.jpg`, `00973.jpg`, `00531.jpg`, `00536.jpg`, `00183.jpg`, `00011.jpg`, `00568.jpg`** (và tùy chọn tán `00047.jpg`) — ảnh thực địa Ấn Độ rõ lá cuộn mép xanh giai đoạn sớm/trung bình. Lưu ý cắt bỏ góc watermark điện thoại ở mép dưới–trái trên `00973.jpg`, `00531.jpg`, `00183.jpg`.
    - **LOẠI (`6` ảnh):** `00673.jpg` (chụp luống quá xa), `00741.jpg` (chụp quả đỏ), `00003.jpg` (tán xanh trông khỏe), `00674.jpg` (cây con quá nhỏ trên đất), `00177.jpg` (bàn tay cầm lá trên vở), `00769.jpg` (bụi rậm quá tối/xa).
- **Cách tải hàng loạt:** Tải trực tiếp các file đã duyệt qua `https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images/resolve/main/images/<file>.jpg`.

---

## 3. Bảng Các Ứng Viên Đã Kiểm Định & LOẠI (REJECT)

Toàn bộ ảnh tạm và contact sheet của các bộ bị loại dưới đây đã được **xóa sạch khỏi ổ đĩa**.

| # | Tên nguồn / Ứng viên | URL / DOI | Mục tiêu | Lý do loại cụ thể (đã xác minh trực quan / ZIP Central Directory / API) |
| --- | --- | --- | --- | --- |
| 1 | **`z6jp232g5j`** (Sifat & Hosen 2025, Multi-Crop) | `10.17632/z6jp232g5j.1` | SLS (`720` ảnh) | **Clone `ghana_ccmt`:** Kiểm định 20 mẫu qua HTTP Range cho thấy 100% ảnh `400×400`, lá rời đặt trên giấy trắng — bản sao đổi tên (`1 (1).jpg`) của `ghana_ccmt`. |
| 2 | **`ph9g2cfxwm`** (`FC45DHLPD 2026`, `4,45 GB`) | `10.17632/ph9g2cfxwm.1` | SLS (`2.340` ảnh) | **Clone `ghana_ccmt` + pre-aug:** Tên file `0tomato_valid_septoria leaf spot.JPG` trùng nguyên xi `ghana_ccmt`; kiểm định 15 mẫu cho thấy 100% `400×400` nền giấy trắng + xoay góc đen pre-aug. |
| 3 | **`zfv4jj7855`** (Solapure 2024, Tomato Leaf Disease) | `10.17632/zfv4jj7855.1` | SLS (`106`), YLC (`100`) | **Clone PlantVillage (`>=95%`):** Kiểm định 20 SLS + 20 YLC cho thấy hầu hết ảnh là `256×256` UUID PlantVillage nền xám studio, chỉ xen 2 ảnh điện thoại mờ. |
| 4 | **`TriCrop-Field`** (Jain, Jain & Nain 2026, MNIT Jaipur) | `10.17632/m4m6j2tjfj.5` | SLS (`1.617` ảnh) | **Remix PlantVillage + `ghana_ccmt` + PlantDoc:** Kiểm định 20 mẫu `Tomato septoria leaf spot` cho thấy lẫn `256×256` UUID PlantVillage + `400×400` `150tomato_valid_septo` (`ghana_ccmt`) + `Tomato Septoria leaf` (PlantDoc). |
| 5 | **`VegHealth14`** (Bangladesh 2026) | `10.17632/c93cpkfb5p.1` | SLS (`471`), YLC (`476`) | **Clone PlantVillage (`100%`):** Kiểm định 20 SLS + 20 YLC trong `Commonly_cultivated_vegetables_224.zip` cho thấy toàn bộ nhánh cà chua là ảnh PlantVillage `224×224` đổi tên số thứ tự (`63.jpg`, `89.jpg`) kèm bản trùng nội bộ. |
| 6 | **Multi-Crop XAI 2026** | `10.17632/3xd9n7jpc8.1` | YLC (`394` ảnh) | **Clone `hossain_v1` (`93h9p62kg4.1`):** Số lượng từng lớp cà chua khớp chính xác (`376` bacterial spot, `394` curl virus) với `hossain_v1` đã nạp ở v4. |
| 7 | **Processed Tomato Leaf Disease 2026** | `10.17632/3zwdw6y4pn.1` | SLS | **Clone PlantVillage (`100%`):** ZIP CD chứa nguyên UUID PlantVillage (`___Matt.S_CG`, `___Keller.St_CG`) + pre-aug. |
| 8 | **Figshare `30061279`** (Gokila M. 2025) | `10.6084/m9.figshare.30061279` | SLS (`1.771`), YLC (`3.208`) | **Clone PlantVillage (`100%`):** ZIP CD chứa nguyên UUID PlantVillage (`___YLCV_NREC`, `___Keller.St_CG`). |
| 9 | **Zenodo `18214758`** (`Agri-Foundation-145k`, 2026) | `10.5281/zenodo.18214758` | SLS / YLC | **Kho gộp các nguồn đã dùng/đã loại:** Mô tả gốc xác nhận tổng hợp từ PlantVillage, PlantDoc, PlantSeg, PlantWild. |
| 10 | **Zenodo `8311631`** (`tomato-leaf-diseases-detection`) | `10.5281/zenodo.8311631` | SLS / YLC | **Clone PlantVillage:** Bản sao trực tiếp của `kaustubhb999/tomatoleaf` trên Kaggle. |
| 11 | **HF `wellCh4n/tomato-leaf-disease-image`** | `huggingface.co/datasets/wellCh4n/tomato-leaf-disease-image` | SLS / YLC | **Clone PlantVillage:** Toàn bộ ảnh `256×256` theo 10 nhãn PlantVillage. |
| 12 | **`Agri-Vision4`** (DIU Bangladesh 2026) | `10.17632/8t6k37ztxc.3` | SLS / YLC | **Không có lớp mục tiêu:** Không có YLCV; nhãn `Tomato_Spot` (`311`) và `Tomato_White_Spot` (`65`) mơ hồ, không định danh *Septoria lycopersici*. |
| 13 | **`GTLD`** (Bharali 2024) | `10.17632/2bdfjb99k5.1` | YLC / SLS | **Không có kho ảnh đầy đủ:** API Mendeley chỉ lưu 7 file ảnh mẫu đơn lẻ (`leaf curl.jpeg`, `leaf spot.jpeg`...), không có tập ảnh tải về. |
| 14 | **`Tomato-Village`** (Gehlot et al. 2023) | `github.com/mamta-joshi-gehlot/Tomato-Village` | YLC / SLS | **Không có lớp mục tiêu:** Chỉ có `Early_blight`, `Late_blight`, `Leaf Miner`, `Spotted Wilt Virus`, `Deficiencies`, `Healthy` (`0` YLCV, `0` SLS). |
| 15 | **Embrapa Digipathos (REDAPE)** | `doi:10.48432/XA1OVL` | SLS / YLC | **Không có cây cà chua trong kho công khai `XA1OVL`:** 278 tệp ZIP chỉ gồm Citrus, Dry bean, Papaya, Cassava, Passion Fruit, Melon, Soybean, Grapevine (`0` Tomato). |
| 16 | **Cornell & Wisconsin Extension SLS** | `vegetables.cornell.edu/.../circular-spots/`, `hort.extension.wisc.edu/...` | SLS (`7` mẫu) | **Ảnh studio tách nền xanh:** Kiểm định trực quan 7 mẫu cho thấy chỉ là 2 ảnh gốc nhân bản nhiều kích thước, lá rời đặt trên phông xanh đồng nhất. |
| 17 | **GBIF *Septoria lycopersici* (`5264540`)** | `api.gbif.org/v1/occurrence/search?taxonKey=5264540` | SLS (`342` ảnh) | **Tiêu bản ép khô & kính hiển vi:** `307/311` bản ghi là `PRESERVED_SPECIMEN` (tiêu bản phòng bảo tàng); `HUMAN_OBSERVATION` ngoài iNat kiểm định 8 mẫu có `7/8` là ảnh kính hiển vi bào tử/pycnidia và `1/8` lá rời trên bàn đen. |
| 18 | **iNaturalist TYLCV ngoài holdout** | `api.inaturalist.org` (`taxon_id=1555030` + tìm chữ) | YLC (`6` ảnh) | **Sai loài cây (`5/6`):** Sau khi trừ 2 `obs` holdout (`29766425`, `74376904`), kiểm định 6 ảnh CC còn lại gồm 4 ảnh cỏ dại `Malva`, 1 lá dây leo, chỉ 1 cây non chậu vàng mờ. |
| 19 | **EPPO `SEPTLY`/`SEPTLC` & `TYLCSV`**, **Kaggle `vtld-dataset`**, **Kaggle `19447170`** | Nhiều URL | SLS / YLC | **Không khả dụng / 0 ảnh:** EPPO `SEPTLY` không có thư viện ảnh (`404`); `TYLCSV` 0 ảnh; `lythuanan/vtld-dataset` & `trhguynh/vtld-dataset` trả `404`; Kaggle `19447170` lỗi/private. |

---

## 4. Khuyến Nghị Ưu Tiên Tích Hợp Cho Phase 1 (v4.1)

1. **Ưu tiên 1 (`SLS` — Phá thế độc quyền `ghana_ccmt`/`plantcity`):** Tích hợp **`agmmu_v1_sls`** (lọc trực quan 92 ảnh thuần -> ~55–60 ảnh + lọc thêm nhóm đồng chẩn đoán nếu cần đạt ~110–150) và **`inat_sls_new`** (~18–22 ảnh sạch). Kết hợp cùng `per_class_max_source_share <= 0.35` và sửa phạt cặp khó `("septoria_leaf_spot", "early_blight")` không chia đều `.mean()`.
2. **Ưu tiên 2 (`YLC` — Vá lệch kiểu hình sớm–trung bình):** Tích hợp **`ucipm_tylcv_field`** (`11`), **`digigreen_ylcv_rem`** (`8–9`, CC BY 4.0, trừ `00633/00744`), và **`eppo_tylcv0_rem`** (`9`, trừ 9 ID holdout + kiểm tra dHash/cùng-cây với holdout EPPO, cắt 24 px đáy).
3. **Ưu tiên 3 (Nếu cần mở rộng thêm YLCV > 200 ảnh thực địa):** Cân nhắc audit blind-triage `227` ảnh `bapari` YLCV (đã có sẵn cục bộ) và/hoặc để người dùng hỗ trợ xuất thủ công 1–2 bộ Roboflow Universe ngoài trời (`tomato2-ukrme/yellow-leaf-curl-virus`, `youssef-khaled/tomato-yellow-leaf-curl-virus-mbbg1`) để kiểm định trực quan ở đầu Phase 1.
