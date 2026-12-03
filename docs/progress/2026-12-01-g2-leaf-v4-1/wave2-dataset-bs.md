# Báo Cáo Đợt 2A (`scout-bs`): Săn Tìm & Kiểm Định Trực Quan Nguồn Dữ Liệu Mới Cho `bacterial_spot` (P0)

- **Ngày thực hiện:** `2026-12-01`
- **Phụ trách:** `scout-bs` (Đợt 2A — `G2-Leaf v4.1`)
- **Mục tiêu:** Săn tìm các nguồn ảnh thực địa/nhà kính **MỚI, độc lập** ngoài `plantcity` và `PlantVillage` cho lớp P0 **`bacterial_spot`** (*Xanthomonas* spp. trên lá cà chua *Solanum lycopersicum*), tuyệt đối tuân thủ **Blocklist 7 holdout** và danh mục nguồn đã nạp/đã loại ở [wave1-retro-lessons.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/wave1-retro-lessons.md).
- **Phạm vi khóa lớp:** `0` nguồn mới cho 4 lớp khóa (`spider_mites`, `leaf_mold`, `healthy`, `late_blight`).

---

## 1. Tóm Tắt Điều Hành & Cảnh Báo Khoảng Trống Dữ Liệu Mở

Qua rà soát diện rộng trên **33 ứng viên** (DataCite toàn cầu cho Mendeley Data/Zenodo/Figshare/4TU/Dataverse/ScienceDB, HuggingFace Datasets, GitHub, Google Drive, Embrapa Redape, EPPO Global Database, iNaturalist API, GBIF API, Wikimedia Commons, và các trang Khuyến nông Đại học Bắc Mỹ) kèm **kiểm định trực quan (Visual QA)** trực tiếp trên contact sheet:

1. **Số nguồn MỚI ĐẠT (ACCEPT): `2` nguồn độc lập (`27` ảnh lá cà chua thực địa/nhà kính siêu sạch, 100% xuất xứ Bắc Mỹ — hoàn toàn độc lập với 7 tập holdout châu Á/châu Phi/UAE):**
   - **`agmmu_v1_extension`** (`AgMMU/AgMMU_v1` — USDA Cooperative Extension / Ask Extension): **`22` ảnh** lá cà chua trên cây có đốm vi khuẩn đã được chuyên gia khuyến nông chẩn đoán, lọc thủ công từ `71` ảnh thô thuộc `20` FAQ trên 2 contact sheet (`bs_agmmu_extension.png`, `bs_agmmu_extension_extra.png`).
   - **`us_extension_bs_galleries`** (NC State Extension + UW-Madison Horticulture): **`5` ảnh** cận lá cà chua đốm vi khuẩn (mặt trên & mặt dưới lá, thực địa/nhà kính) xác nhận bởi nhà bệnh học thực vật (`bs_us_extension_galleries.png`).
2. **Giải quyết dứt điểm cả 3 nguồn treo ở mục 4(d) #12:**
   - `agmmu_v1_extension`: **ACCEPT** (`22` ảnh sạch sau lọc quả/ớt/đậu/dưa/collage).
   - `fc45dhlpd_2026` (`10.17632/ph9g2cfxwm.1`): **REJECT** (`0` ảnh Tomato BS trong cả 45 thư mục ZIP; remix CCMT/pre-aug).
   - `10.17632/z6jp232g5j.1` (Sifat & Hosen 2025): **REJECT** (`0` ảnh Tomato BS; chỉ có Septoria/Verticillium/Healthy).
3. **Chặn sớm 2 nguồn rò rỉ holdout nguy hiểm (`Taiwan Tomato`, `legacy:rachin`) & hàng loạt clone PV/PlantDoc/cutout:**
   - Phát hiện trực quan `CDDM-images.zip` (`UnicomAI/UnicomBenchmark` ECCV 2024, `5.784` BS) chứa **rò rỉ holdout `Taiwan Tomato`** (lá rời nền đỏ `plant_15619/15811/16195.jpg`) + PlantVillage `256×256` -> **LOẠI NGAY**.
   - Phát hiện `VegHealth14` (`c93cpkfb5p.1`), `3xd9n7jpc8.1` (`hossain_v1` clone), `Agri-Vision4` (`8t6k37ztxc.3`, 100% Photoroom nền đen), `MGP2-YOLO` (`DataSet_10.zip`, PlantDoc + PV + `.rf.` xoay góc đen), `RKIzmailov`/`Effi-YOLOv8` (trùng `imtiaz`) -> **LOẠI NGAY**.
4. **Cảnh báo trung thực về khoảng trống nguồn mở toàn cầu (`2` nguồn / `27` ảnh < ngưỡng kỳ vọng `3–6` nguồn / `350–600+` ảnh):**
   - Thực tế kiểm chứng cho thấy các kho dữ liệu mở công khai (Mendeley, Zenodo, Figshare, HuggingFace, GitHub, iNaturalist, EPPO, GBIF) **không còn bộ dữ liệu `bacterial_spot` thực địa quy mô lớn (`>= 100` ảnh) sạch nào** ngoài những bộ đã nạp (`plantcity`, `scidb_multimodal_tomato_2026`, `imtiaz`, `hossain_v1`, `bapari_2025_v1`, `plantdoc`, `plantseg_v7`) và 7 tập holdout (`SLIF`, `Taiwan`, `UAE`, `rachin`, `test.rar`).
   - **Khuyến nghị chiến lược cho v4.1 (không ép nạp dữ liệu bẩn):**
     1. **Ưu tiên đưa `22–27` ảnh Bắc Mỹ siêu sạch mới này vào `val_select` non-lab BS** (thay thế/pha loãng tỷ trọng `84%` của `bapari_2025_v1` nhiễu nhãn — nguyên nhân trực tiếp gây `G2_LEAF_V4_HOLD`).
     2. **Mở khóa nguồn BS nhà kính sạch sẵn có trong `train` bằng sửa thuật toán (Đợt 1 mục 5.1–5.2):** mở trần `per-class greenhouse cap` riêng cho `bacterial_spot` để `scidb_multimodal_tomato_2026` (`230` ảnh sạch) không còn bị bóp ở `103,5` draws/epoch (`16,2%`), kết hợp sửa `hard_pairs` không loãng `.mean()` cho `(BS, SM)` và `(BS, EB)`.
     3. **Tùy chọn mở rộng ở Phase 1 nếu có khóa API Roboflow:** Roboflow Universe (`universe.roboflow.com`) chặn truy cập tự động bằng HTTP 403 nên không thể kiểm định trực quan trong đợt này; nếu người dùng cung cấp API key hợp lệ ở Phase 1, có thể tải chính thức các dự án YOLO thực địa (khử `.rf.`, lọc dHash 7 holdout + Visual QA) để bổ sung thêm cho `train`.

---

## 2. Danh Sách Nguồn ĐẠT (ACCEPT) Đã Kiểm Định Trực Quan

### 2.1. `agmmu_v1_extension` — USDA Cooperative Extension (AgMMU v1 / Ask Extension)

- **Tên nguồn:** `AgMMU_v1` (`agmmu_ft_hf1.json` + ảnh gốc từ Ask Extension USDA Cooperative Extension)
- **URL / DOI:**
  - Metadata: `https://huggingface.co/datasets/AgMMU/AgMMU_v1` (`agmmu_ft_hf1.json`)
  - Kho ảnh nén (dự phòng): `https://huggingface.co/datasets/shreyansh24/AgMMU_85k-images_768px`
  - Trang hỏi đáp gốc: `https://ask.extension.org/kb/faq.php?id=<faq_id>`
- **Giấy phép (License):** `cc` (Creative Commons khai báo trên HuggingFace `AgMMU/AgMMU_v1`; phân nhóm **Group B** giống `sls_agmmu_v1`)
- **Miền (Domain):** `field` (vườn hộ gia đình & nông trại Mỹ, ảnh người trồng chụp thực tế trên cây, ánh sáng tự nhiên, đa dạng máy ảnh điện thoại)
- **Số ảnh ước tính / thực đạt:** **`22` ảnh sạch đã kiểm định từng ảnh** (từ `71` ảnh ứng viên thuộc `20` FAQ liên quan `tomato` + `bacterial spot` / `bacterial leaf spot`)
- **Contact sheets giữ lại (`KEEP_EVIDENCE`):**
  - [bs_agmmu_extension.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/bs_agmmu_extension.png) (`29` ảnh thuộc `9` FAQ đợt 1 -> **`13/29` ĐẠT**)
  - [bs_agmmu_extension_extra.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/bs_agmmu_extension_extra.png) (`42` ảnh thuộc `11` FAQ đợt 2 -> **`9/42` ĐẠT**)
- **Nhận xét kiểm định trực quan (trên đủ `71/71` ảnh):**
  - **Đạt chuẩn (`22` ảnh giữ nguyên danh sách ID dưới đây):** Đúng lá cà chua trên cây/ngoài vườn, thấy rõ đốm vi khuẩn nâu đen góc cạnh/ướt có viền vàng (`faq653355_2/3`, `faq801546_3`, `faq764267_1/2`), mặt dưới lá (`faq657876_4/5`, `faq870435_2`), không watermark, không tách nền trắng.
  - **Danh sách `22` ảnh giữ lại (từ `8` FAQ độc lập):**
    - Từ `bs_agmmu_extension.png` (`13` ảnh): `faq870435_1, 2, 3`; `faq801546_1, 2, 3`; `faq762974_1`; `faq662971_2, 4, 6`; `faq653355_1, 2, 3`.
    - Từ `bs_agmmu_extension_extra.png` (`9` ảnh): `faq764267_1, 2`; `faq752073_1, 2`; `faq657876_3, 4, 5, 6, 8`.
  - **Đã loại dứt khoát (`49` ảnh):** Quả cà chua (`faq874573`, `faq846760`, `faq756785_3/5/6`, `faq715061`), collage 4 khung (`faq795718_1`), lá ớt mép nguyên (`faq756785_1/2/4`, `faq657876_7/9/10/11/12`, `faq832851`, `faq651254`), đậu/dưa (`faq843970`, `faq843722`, `faq763340`), chai thuốc (`faq752073_3`), cây con chết rạp/phù nề (`faq631897`), gốc đất (`faq662971_3`).
- **Cách tải cho Phase 1:** Tải trực tiếp đúng `8` trang FAQ (`870435, 801546, 762974, 662971, 653355, 764267, 752073, 657876`) bằng `requests.Session()` từ `https://ask.extension.org/kb/faq.php?id=<id>` rồi lấy đúng chỉ số ảnh `/file.php?...` đã kiểm định (không cần tải tệp `26,6 GB` của `shreyansh24/AgMMU_85k-images_768px`).
- **Lưu ý dedup & phân chia split:** Khóa nguyên từng `faq_id` vào cùng 1 split (không chia ảnh cùng 1 FAQ giữa `train` và `val_select`), chạy `hash_screen` (SHA-256 + dHash128 8 hướng + SIFT/RANSAC) chống trùng với 7 holdout (đặc biệt `test.rar`). **Khuyến nghị đặt phần lớn hoặc toàn bộ vào `val_select` non-lab BS** để sửa thước đo `f1_nonlab_bs`.

### 2.2. `us_extension_bs_galleries` — Thư Viện Chẩn Đoán Khuyến Nông Đại Học Mỹ (NC State & UW-Madison)

- **Tên nguồn:** NC State Extension (`Bacterial Spot of Pepper and Tomato`) & University of Wisconsin-Madison Horticulture (`Bacterial Spot of Tomato`)
- **URL:**
  - `https://content.ces.ncsu.edu/bacterial-spot-of-pepper-and-tomato`
  - `https://hort.extension.wisc.edu/articles/bacterial-spot-of-tomato/`
- **Giấy phép (License):** Tư liệu giáo dục/khuyến nông công lập đại học Mỹ (phân nhóm **Group B — academic/non-commercial**, lưu đầy đủ nguồn trích dẫn & URL từng ảnh trong `source-register.md`).
- **Miền (Domain):** `field` / `greenhouse` (ảnh chẩn đoán chuẩn của chuyên gia bệnh học thực vật trên lá cà chua nguyên cây).
- **Số ảnh ước tính / thực đạt:** **`5` ảnh sạch đã kiểm định từng ảnh** (từ `10` ảnh ứng viên trên trang khuyến nông; đã loại `5` ảnh quả cà chua ở Wisconsin & Cornell).
- **Contact sheet giữ lại (`KEEP_EVIDENCE`):**
  - [bs_us_extension_galleries.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/bs_us_extension_galleries.png) (`5/5` đạt sau lọc quả)
- **Nhận xét kiểm định trực quan (`5/5` ảnh đạt):**
  - `ncsu_trt12` (`Trt12_vMfiDxw.JPG`) & `ncsu_trt18` (`Trt18.JPG`): cận mặt dưới lá cà chua nhà kính có hàng loạt đốm vi khuẩn nhỏ đặc trưng.
  - `ncsu_kj7082` (`K_Johnson_7082.JPG`) & `ncsu_0036` (`IMG_0036_XL2NBYs.JPG`): mặt trên lá & tán lá cà chua trên cây ngoài vườn/nhà kính có đốm nâu viền vàng.
  - `wisc_2` (`Bacterial-spot-on-tomato-leaves-e1721249493890.jpg`): lá cà chua thực địa có đốm vi khuẩn thủng lỗ; lưu ý cắt bỏ viền xanh mảnh `~4 px` ở mép ảnh trước khi nạp.
- **Cách tải cho Phase 1:** Tải trực tiếp 5 URL tĩnh đã xác minh:
  - `https://content.ces.ncsu.edu/media/images/Trt12_vMfiDxw.JPG`
  - `https://content.ces.ncsu.edu/media/images/Trt18.JPG`
  - `https://content.ces.ncsu.edu/media/images/K_Johnson_7082.JPG`
  - `https://content.ces.ncsu.edu/media/images/IMG_0036_XL2NBYs.JPG`
  - `https://hort.extension.wisc.edu/files/2017/03/Bacterial-spot-on-tomato-leaves-e1721249493890.jpg`
- **Lưu ý dedup:** Bắt buộc chạy `dHash128` 8 hướng + SIFT/RANSAC với `test.rar` và `plantdoc` vì một số ảnh khuyến nông Mỹ thường xuất hiện trên web.

---

## 3. Bảng Nguồn Đã Loại (31 Ứng Viên Đã Kiểm Chứng)

Toàn bộ ảnh thô và contact sheet của các bộ bị loại đã được **xóa sạch khỏi ổ đĩa**.

| # | Tên nguồn / Kho | DOI / URL | Hình thức kiểm tra | Lý do loại bỏ cụ thể |
| --- | --- | --- | --- | --- |
| 1 | **`fc45dhlpd_2026`** *(treo #12d)* | `10.17632/ph9g2cfxwm.1` | Remote ZIP CD (`47.981` entries, `45` thư mục) | **`0` ảnh Tomato BS** (chỉ có `healthy_tomato` 500, `leaf blight_tomato` 1309, `septoria leaf spot_tomato` 2340; remix CCMT + pre-aug `augmented_*`). |
| 2 | **Sifat & Hosen 2025** *(treo #12d)* | `10.17632/z6jp232g5j.1` | Remote ZIP CD (`6.891` entries) | **`0` ảnh Tomato BS** (chỉ có `Tomato septoria leaf spot` 720, `verticulium wilt` 673, `healthy` 466; remix CCMT). |
| 3 | **`CDDM` (`CDDMBench` ECCV 2024)** | `UnicomAI/UnicomBenchmark` (GDrive `1kfB3z...`) | Remote ZIP CD (`5.784` BS) + **Visual QA `30` ảnh** | **RÒ RỈ HOLDOUT `Taiwan Tomato`** (lá rời nền đỏ `plant_15619/15811/16195.jpg`) + `26/30` là PlantVillage `256×256` nền xám + PlantDoc. |
| 4 | **`VegHealth14` (2026)** | `10.17632/c93cpkfb5p.1` | Remote ZIP CD (`460` BS) + **Visual QA `24` ảnh** | `20/24` là clone **PlantVillage `224×224`** nền xám + `2/24` là ảnh timestamp `2024/7/21 15:15` trùng **`scidb_multimodal_tomato_2026`**. |
| 5 | **Multi-Crop XAI (2026)** | `10.17632/3xd9n7jpc8.1` | Remote ZIP CD (`376` BS) + **Visual QA `18` ảnh** | `18/18` là lá rời đặt trên giấy trắng (`480×360`), khớp chính xác số lượng `376` BS / `394` YLC = **clone `hossain_v1` (`93h9p62kg4.1`)**. |
| 6 | **`Agri-Vision4` (2026)** | `10.17632/8t6k37ztxc.3` | Remote ZIP CD (`311` `Tomato/Spot`) + **Visual QA `24` ảnh** | `24/24` là ảnh **cắt tách nền đen Photoroom/removebg** (anti-pattern như `tlid_v2`/`SFLD`), nhãn chỉ ghi chung `Spot`. |
| 7 | **`MGP2-YOLO` (`DataSet_10.zip`)** | `github.com/muyu-handsome/MGP2-YOLO-Tomato-Disease` | Remote ZIP CD (`14.494` ảnh) + **Visual QA `6` ảnh BS** | Remix PlantVillage UUID + PlantDoc (`Figure-1-6`, `Jeter-20Mtn-20Farm`) + **Roboflow `.rf.` xoay góc đen** cả 4 góc. |
| 8 | **`EPPO Xanthomonas`** | `gd.eppo.int/taxon/{XANTVE,XANTGA,XANTEU,XANTPF}/photos` | **Visual QA `44/44` ảnh** | `36/44` (`82%`) là quả cà chua hoặc lá ớt (*Capsicum*); chỉ `2` ảnh lá cà chua trên cây (`XANTPF_3182, 3679`), mọi ảnh đều có thanh bản quyền đen đáy ảnh. |
| 9 | **`iNaturalist Xanthomonas`** | iNat API (`1025191, 1683937, 1462164`) | **Visual QA `17/17` ảnh CC** | Quả cà chua (`obs 405279496`), cây ớt (`318314684`), cỏ ba lá *Trifolium* (`170964556`); chỉ duy nhất `1` ảnh lá cà chua (`obs 20774330`). |
| 10 | **GBIF & Wikimedia Commons** | GBIF API / Commons API | API search `Xanthomonas` spp. | GBIF chỉ `0–3` ảnh/loài; Wikimedia Commons chủ yếu là tài liệu PDF cũ hoặc ảnh ớt. |
| 11 | **`RKIzmailov` & `Effi-YOLOv8`** | GitHub `RKIzmailov/...`, `radiuson/Effi-YOLOv8` | `data.yaml` + filename audit | Cả 2 đều là `sylhet-agricultural-university/tomato-leaf-diseases-detect` v3 = **trùng bộ `imtiaz` (`bpfd9cns5g.2`) đã nạp**. |
| 12 | **`TriCrop-Field` (2026)** | `10.17632/m4m6j2tjfj.5` | Remote ZIP CD (`20` thư mục) | **`0` ảnh Tomato BS** (chỉ có `Chili Bacterial Spot` là PV `.rf.`, cà chua chỉ có Healthy/Septoria/Verticillium). |
| 13 | **`Tomato-Village`** | `github.com/mamta-joshi-gehlot/Tomato-Village` | GitHub API `Variant-a/train` | **`0` ảnh Bacterial Spot** (8 lớp: EB, HLT, LB, Leaf Miner, 3 thiếu dinh dưỡng, Spotted Wilt). |
| 14 | **Solapure 2024** | `10.17632/zfv4jj7855.1` | Remote ZIP CD (`108` BS) | 100% **PlantVillage clone** (`01a3cf3f-...___GCREC_Bact.Sp 3396.JPG`). |
| 15 | **Tomato Leaf Damage Progression** | `10.17632/s96sc8sh6y.1` | Mendeley API | **`0` ảnh Bacterial Spot** (chỉ có Fusarium, Leaf Miner, Early Blight) + Roboflow `.rf.` pre-aug. |
| 16 | **Processed Tomato Leaf (2026)** | `10.17632/3zwdw6y4pn.1` | Mendeley API | Mô tả xác nhận dẫn xuất từ **PlantVillage**. |
| 17 | **`GTLD` (2024)** | `10.17632/2bdfjb99k5.1` | Mendeley API | Chỉ đăng `7` ảnh mẫu minh họa (`1` ảnh/lớp), không có kho ZIP đầy đủ; lớp chỉ ghi chung `leaf spot`. |
| 18 | **Tomato leaf image (2020)** | `10.17632/369cky7n39.1` | Mendeley API (`303` file) | **`0` ảnh BS** (chỉ có `hhqy` YLCV 111, `huaye` Mosaic 110, `healthy` 82). |
| 19 | **National Predictive Analytics** | `10.17632/ztncd79yhk.1` | Mendeley API | Chỉ có `1` tệp bảng `Data.csv` (`27 KB`), không có ảnh. |
| 20 | **Maharashtra Tomato (2020)** | `10.17632/rv3kxfv47y.1` | Mendeley API (`Real world data.7z`) | Mô tả xác nhận đặt giấy trắng phía sau lá ("keeping paper in background") — miền controlled/giấy trắng, không phải thực địa trên cây. |
| 21 | **Plant leaf diseases Dataset** | `10.6084/m9.figshare.30061279` | Remote ZIP CD (`19.028` entries) | 100% **PlantVillage clone** (`___JR_B.Spot`, `2.127` Tomato BS). |
| 22 | **tomato-leaf-diseases-detection** | `10.5281/zenodo.8311631` | Zenodo API | Mirror của `kaggle: kaustubhb999/tomatoleaf` = **PlantVillage clone**. |
| 23 | **Embrapa PDDB (Digipathos)** | `doi:10.48432/XA1OVL` (Redape) | Dataverse API (`278` file ZIP) | **`0` ảnh Tomato** (16 cây trồng khác, không có cà chua). |
| 24 | **`DigiGreen/Crop_Disease_Images`** | HF `DigiGreen/Crop_Disease_Images` | HF datasets-server (`1.026` dòng) | **`0` ảnh Bacterial Spot** (chỉ có `2` ca `Bacterial Wilt`, không có BS). |
| 25 | **`Agri-LLaVA` (HF)** | HF `Agri-LLaVA-Anonymous/...` | Toàn bộ `agri_llava_instruction_tuning.json` (`6.160` dòng) | **`0` ảnh Tomato Bacterial Spot**. |
| 26 | **`EGOISTyrh/mvpdr-plant-disease`** | HF `EGOISTyrh/mvpdr-plant-disease` | HF API + README | Chính là **`PlantWild`** (đã thuộc Blocklist loại vĩnh viễn vì rò `test.rar` & trùng `plantseg_v7`). |
| 27 | **4 kho HF PV/PlantDoc clone mới** | `lorenzoxi`, `shreemunale`, `artup1`, `wellCh4n` | HF API + filename check | Trùng `17.999` tệp với `Rajesh2058k` (PV + PlantDoc) / 10 lớp chuẩn PV. |
| 28 | **`bf369/BeejX` & `LibreYOLO/nsdsr`** | HF API / `data.yaml` | HF API | Không có lớp Tomato Bacterial Spot (`nsdsr` chỉ có `mildew/rose`). |
| 29 | **`UmairPirzada` / `ashishmotwani`** | GitHub / Kaggle `ashishmotwani/tomato` | README | Trộn PlantVillage + **`Taiwan Tomato` holdout** (cấm rò rỉ). |
| 30 | **`zongbaoshu` & `DivyaSudagoni`** | GitHub README | README | Trộn **PlantDoc** + **PlantVillage** + Roboflow pre-aug. |
| 31 | **`PD40-Dataset` & `PDD271`** | GitHub `wfcyliyuheng-dev/PD40`, `liuxindazz/PDD271` | README + GDrive CD | `PD40` khóa trên Baidu Netdisk không có license, cấu trúc 10 lớp giống PV; `PDD271` chỉ mở mẫu thư mục số `0..270` không có bảng ánh xạ tên lớp. |

*(Ngoài ra đã xác nhận và tránh tuyệt đối: `10.17632/jttrv2w27r.2` = holdout `legacy:rachin`; `10.17632/kt64b2kh89` = `tlid_v2` đã loại vĩnh viễn; `10.5281/zenodo.24544438/24544439` = holdout `plantdisease`.)*

---

## 4. Xác Nhận Dọn Sạch Ổ Đĩa `.scratch`

- Đã xóa sạch toàn bộ thư mục tạm `.scratch/g2-leaf-v4-1-research/tmp_bs/` (`0` tệp ảnh thô sót lại) và xóa toàn bộ contact sheet của các bộ bị loại (`bs_eppo_xanthomonas.png`, `bs_veghealth14.png`, `bs_agrivision4.png`, `bs_mendeley_3xd9n7jpc8.png`, `bs_mgp2_yolo.png`, `bs_cddm_eccv24.png`, `bs_inat_xanthomonas.png`).
- Chỉ giữ lại đúng **3 contact sheet** (`KEEP_EVIDENCE`) của 2 nguồn ĐẠT trong `.scratch/g2-leaf-v4-1-research/sheets/`:
  1. `sheets/bs_agmmu_extension.png`
  2. `sheets/bs_agmmu_extension_extra.png`
  3. `sheets/bs_us_extension_galleries.png`
