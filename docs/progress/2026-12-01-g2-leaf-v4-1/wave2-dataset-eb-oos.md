# Đợt 2C (`scout-eb-oos`): Báo Cáo Săn Tìm & Kiểm Định Trực Quan Dataset Mới Cho `early_blight` Biên & Hard OOS (`M` / `X`)

- **Ngày thực hiện:** `2026-12-01`
- **Phạm vi:**
  1. **P2 biên `early_blight` (*Alternaria solani* / *Alternaria tomatophila*):** Ảnh thực địa cận cảnh **rõ vòng đồng tâm (target-spot concentric rings)** ngoài vườn (mục tiêu `100–200` ảnh sạch) nhằm sắc nét hóa biên `EB` vs `SLS/BS` và kéo `test.rar EB fp` từ `27 → <= 18`.
  2. **Hard OOS Bucket `M`:** Lá cây **KHÁC** bị bệnh đốm ngoài vườn gần họ Cà (khoai tây, đậu, dưa leo, cần tây, củ cải đường/ớt) chưa có trong 16 kho âm tính v4 (mục tiêu `150–250+` ảnh mới, tách nguồn độc lập cho cả `train_only` và `val_calib_only`).
  3. **Hard OOS Bucket `X`:** Ảnh thực địa nông nghiệp hỗn hợp (cỏ dại, đất, cành khô, thân/quả/hoa cây họ Cà dại, bàn tay, tạp cảnh không phải cận cảnh lá cà chua hợp lệ; mục tiêu `150–250+` ảnh mới, tách nguồn độc lập cho `train_only` và `val_calib_only`).
- **Ràng buộc tuân thủ tuyệt đối:**
  - **0 nguồn** cho 4 lớp khóa (`spider_mites`, `leaf_mold`, `healthy`, `late_blight`).
  - **0 trùng lặp / 0 rò rỉ** với 7 tập holdout, `docs/data/source-register.md`, `qa-hard-oos-accepted.csv`, và Blocklist Đợt 1 ([wave1-retro-lessons.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/wave1-retro-lessons.md#L107-L170)).
  - **100% ứng viên** đều được dựng contact sheet và kiểm định trực tiếp bằng mắt (`read_file`); xóa sạch toàn bộ ảnh thô tạm (`.scratch/g2-leaf-v4-1-research/tmp_eb_oos/` đã xóa hoàn toàn).

---

## 1. Bảng Tổng Hợp Các Nguồn ĐẠT (6 Nguồn Độc Lập)

| Nhóm | Tên nguồn (`slug`) | Xuất xứ / DOI / URL sơ cấp | Giấy phép | Miền | Quy mô kho & Ước lượng ảnh sạch dùng được | Vai trò khuyến nghị Phase 1 | Contact Sheet Bằng Chứng (`KEEP_EVIDENCE`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **P2 `early_blight`** | `inat_alternaria_eb` | iNaturalist API (`Alternaria tomatophila` + `Alternaria solani`) — `https://api.inaturalist.org/v1/observations` | `CC0` (`5`), `CC BY` (`51`), `CC BY-NC` (`186`) *(Group A + B)* | `field` | `77` obs / `242` ảnh mở -> **`~110–140` ảnh sạch** rõ vòng đồng tâm sau lọc ảnh kính hiển vi/quả/khoai tây | `train` (`~95–120`) + có thể tách obs độc lập sang `val_select` | [eb_inat_alternaria.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/eb_inat_alternaria.png) |
| **Hard OOS `M`** | `shabrina_potato_field_2024` | Shabrina et al. (2024), *Data in Brief* — Mendeley `10.17632/ptz377bwb8.1` / HF `https://huggingface.co/datasets/Project-AgML/potato_leaf_disease_classification` | `CC BY 4.0` *(Group A)* | `field` (Indonesia) | `3.076` ảnh `1500×1500` (gồm **`748` Fungi + `347` Phytophthora + `569` Bacteria = `1.664` lá khoai tây bệnh đốm thực địa**) -> rút **`150–250` ảnh** | `train_only` (`150–200` ảnh từ `Fungi`/`Phytophthora`/`Bacteria`) | [oos_m_agml_potato_field.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/oos_m_agml_potato_field.png) |
| **Hard OOS `M`** | `makerere_ibean_field` | Makerere AI Lab (Uganda) — HF `https://huggingface.co/datasets/AI-Lab-Makerere/beans` | `MIT` *(Group A)* | `field` (Uganda) | `1.296` ảnh (gồm **`432` `angular_leaf_spot` + `436` `bean_rust` = `868` lá đậu đốm thực địa**) -> rút **`150–250` ảnh** | `train_only` (`120–160`) HOẶC dành toàn bộ `60–80` làm **`val_calib_only` độc lập 100%** | [oos_m_makerere_beans.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/oos_m_makerere_beans.png) |
| **Hard OOS `M`** | `inat_nontomato_leaf_spots` | iNaturalist API (`Cercospora beticola`, `Pseudoperonospora cubensis`, `Septoria apiicola`, `Pseudocercospora griseola`, `Cercospora capsici`, `Alternaria cucumerina`) | `CC0 / CC BY / CC BY-SA / CC BY-NC` *(Group A + B)* | `field` (toàn cầu) | `363+` obs / `~600+` ảnh mở -> rút **`150–200` ảnh sạch** (cực khó: cần tây `Septoria apiicola` lá xẻ thùy + dưa leo `Pseudoperonospora` + cải đường `Cercospora`) | Tách theo loài: `C. beticola` + `P. griseola` vào `train_only` (`100–120`); `S. apiicola` + `P. cubensis` vào **`val_calib_only` (`50–70`)** | [oos_m_inat_nontomato_spots.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/oos_m_inat_nontomato_spots.png) |
| **Hard OOS `X`** | `deepweeds_field` | Olsen et al. (2019), *Scientific Reports* — Zenodo `10.5281/zenodo.7939060` / HF `https://huggingface.co/datasets/Project-AgML/DeepWeeds_classification` | `CC BY 4.0` / `Apache-2.0` *(Group A)* | `field` (Úc) | `17.509` ảnh thực địa cỏ dại/đất/cành khô/sỏi (`256×256` RGB, 8 loài cỏ + lớp nền) -> rút phân tầng **`150–250` ảnh** | `train_only` (`150–200` ảnh phân tầng 9 lớp) | [oos_x_deepweeds.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/oos_x_deepweeds.png) |
| **Hard OOS `X`** | `inat_solanaceae_weeds` | iNaturalist API (`Solanum nigrum`, `Solanum dulcamara`, `Datura stramonium`, `Amaranthus retroflexus` — `quality_grade=research`) | `CC0 / CC BY / CC BY-SA` *(100% Group A)* | `field` (toàn cầu) | `200.000+` obs research-grade -> rút **`180–250` ảnh** (thân, quả mọng, hoa, bàn tay, cỏ dại họ Cà gần cà chua) | Tách tuyệt đối theo loài: `S. nigrum` + `A. retroflexus` vào `train_only` (`100–150`); `S. dulcamara` + `D. stramonium` vào **`val_calib_only` (`60–80`)** | [oos_x_inat_solanaceae_weeds.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/oos_x_inat_solanaceae_weeds.png) |

**Tổng nguồn lực mới đạt chuẩn:**
- **P2 `early_blight` (vòng đồng tâm sắc nét):** **`~110–140` ảnh sạch** (đạt mục tiêu `100–200`; lưu ý đã mạnh tay loại mọi nguồn mờ/đốm nhỏ không rõ vòng đồng tâm để tránh phản tác dụng làm tăng `EB fp`).
- **Hard OOS Bucket `M`:** **`~450–700+` ảnh khả dụng** từ **3 nguồn hoàn toàn độc lập** (vượt xa mục tiêu `150–250+`, đảm bảo tách nguồn độc lập 100% giữa `train_only` và `val_calib_only`).
- **Hard OOS Bucket `X`:** **`~330–500+` ảnh khả dụng** từ **2 nguồn hoàn toàn độc lập** (vượt xa mục tiêu `150–250+`, đảm bảo tách nguồn/loài độc lập 100% giữa `train_only` và `val_calib_only`).

---

## 2. Chi Tiết Kiểm Định Trực Quan & Hướng Dẫn Tải Hàng Loạt (Phase 1)

### 2.1. P2 `early_blight` — `inat_alternaria_eb`
- **Nguồn & Truy vấn:** iNaturalist API v1, chỉ truy vấn ở cấp loài **`Alternaria tomatophila`** (`15` obs, `37` ảnh mở) và **`Alternaria solani`** (`62` obs, `205` ảnh mở). Tổng **`77` obs / `242` ảnh** (`CC0: 5`, `CC BY: 51`, `CC BY-NC: 186`).
- **Đánh giá trực quan (trên `30` ảnh đại diện tại [eb_inat_alternaria.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/eb_inat_alternaria.png)):**
  - **~22/30 (~73%)** là cận cảnh lá cà chua ngoài vườn với **vòng đồng tâm (bullseye target-spot rings) cực kỳ rõ nét** và quầng vàng đặc trưng (`tom_375173434`, `tom_375173242`, `tom_375172673`, `tom_297249482`, `tom_292082280`, `tom_242389731`, `tom_240293045`, `sol_401344795`, `sol_401228814`, `sol_399363471`, `sol_399363407`). Không watermark, phông nền vườn/đất/bàn tay tự nhiên.
  - **Lưu ý lọc bắt buộc ở Phase 1 (~25–30% nhiễu cục bộ):** Phải chạy Visual QA toàn bộ `242` ảnh để loại ảnh bào tử kính hiển vi (`tom_317177599`, `sol_389040900`), ảnh quả (`sol_408232422`), ảnh cánh đồng xa (`sol_408899934`), ảnh chậu cây non (`sol_394397954`), và kiểm tra tách lá khoai tây nếu có trong nhánh `Alternaria solani`.
  - **Lưu ý chống trùng (dedup):** Trong v4 có `1` ảnh EB từ `inat_pathogens_open`; bắt buộc đối chiếu `obs_id` + SHA-256 + `dHash128` (8 hướng) với `train-val-calib-v4.csv` và 7 holdout. **TUYỆT ĐỐI KHÔNG** mở rộng lên cấp chi `Alternaria` (đã kiểm định và loại ở mục 3 vì dính nhiều đốm nhỏ kiểu Septoria).
- **Cách tải hàng loạt cho Phase 1:**
  ```python
  # GET https://api.inaturalist.org/v1/observations
  # params: taxon_name in ["Alternaria tomatophila", "Alternaria solani"],
  #         photos="true", photo_license="cc0,cc-by,cc-by-sa,cc-by-nc", per_page=200
  # Lưu ý: tải URL size "large" (thay "square" -> "large"), khóa group = f"inat_obs_{obs_id}".
  ```

### 2.2. Hard OOS Bucket `M` — `shabrina_potato_field_2024`
- **Nguồn & Xuất xứ:** Shabrina et al. (2024), *"A novel dataset of potato leaf disease in uncontrolled environment"*, *Data in Brief* 52:109955. DOI gốc Mendeley `10.17632/ptz377bwb8.1`, mirror chuẩn trên HuggingFace `Project-AgML/potato_leaf_disease_classification`. Giấy phép **`CC BY 4.0`**.
- **Đánh giá trực quan (trên `24` ảnh đại diện tại [oos_m_agml_potato_field.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/oos_m_agml_potato_field.png)):**
  - **24/24 (100%) ĐẠT:** Ảnh độ phân giải rất cao (`1500×1500`), chụp trực tiếp ngoài ruộng khoai tây tại Indonesia trên nền màng phủ nilon/đất, có bàn tay người cầm lá. Các lớp `Fungi` (`748`), `Phytopthora` (`347`), `Bacteria` (`569`) có vết đốm nâu/cháy lá trên lá họ Cà cực kỳ giống bệnh cà chua — là Hard Negative `M` lý tưởng nhất.
  - **Độc lập hoàn toàn** với `potato_bari_2026` (Bangladesh) và `potato_stagewise_lb_2026` đã có ở v4.
- **Cách tải hàng loạt cho Phase 1:**
  ```python
  from datasets import load_dataset
  ds = load_dataset("Project-AgML/potato_leaf_disease_classification", split="train")
  # Lọc label in {0: Bacteria, 1: Fungi, 5: Phytopthora}, rút mẫu phân tầng 150-250 ảnh (không lấy Healthy).
  ```

### 2.3. Hard OOS Bucket `M` — `makerere_ibean_field`
- **Nguồn & Xuất xứ:** Makerere AI Lab (Uganda), bộ iBean chính thức trên HuggingFace `AI-Lab-Makerere/beans`. Giấy phép **`MIT`**.
- **Đánh giá trực quan (trên `24` ảnh đại diện tại [oos_m_makerere_beans.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/oos_m_makerere_beans.png)):**
  - **24/24 (100%) ĐẠT:** Ảnh điện thoại thực địa ngoài ruộng đất đỏ Uganda, cận cảnh lá đậu mắc **`angular_leaf_spot`** (`432` ảnh) và **`bean_rust`** (`436` ảnh), nhiều ảnh có bàn tay cầm lá, không nền trắng, không watermark.
  - **Chưa từng xuất hiện** trong 16 kho âm tính v4 và 7 holdout.
- **Cách tải hàng loạt cho Phase 1:**
  ```python
  from datasets import load_dataset
  ds = load_dataset("AI-Lab-Makerere/beans", split="train")
  # Lọc labels in {0: angular_leaf_spot, 1: bean_rust} (868 ảnh tổng cả train+val+test).
  ```

### 2.4. Hard OOS Bucket `M` — `inat_nontomato_leaf_spots`
- **Nguồn & Truy vấn:** iNaturalist API v1 cho 6 tác nhân đốm lá trên cây **ngoài cà chua**: `Cercospora beticola` (`242` obs), `Pseudoperonospora cubensis` (`52` obs, dưa leo), `Septoria apiicola` (`37` obs, cần tây), `Pseudocercospora griseola` (`18` obs, đậu), `Cercospora capsici` (`8` obs, ớt), `Alternaria cucumerina` (`6` obs, bầu bí). Tổng `363+` obs / `~600+` ảnh giấy phép `CC0/CC BY/CC BY-SA/CC BY-NC`.
- **Đánh giá trực quan (trên `24` ảnh đại diện tại [oos_m_inat_nontomato_spots.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/oos_m_inat_nontomato_spots.png)):**
  - **23/24 (95,8%) ĐẠT:** Đặc biệt xuất sắc ở nhánh **`Septoria apiicola`** (lá cần tây xẻ thùy bị đốm nâu cực giống lá cà chua) và **`Cercospora beticola`** (đốm tròn tâm xám viền tím/nâu dễ gây nhầm `SLS`/`BS`), cùng lá dưa leo giàn lưới (`Pseudoperonospora cubensis`).
  - **Lưu ý lọc Phase 1:** Loại ~4% ảnh kính hiển vi (`bean_als_319006216`) và khóa nhóm theo `obs_id`. Tách loài riêng (`S. apiicola` + `P. cubensis`) cho `val_calib_only` để không trùng loài với `train_only`.
- **Cách tải hàng loạt cho Phase 1:**
  ```python
  # GET https://api.inaturalist.org/v1/observations
  # params: taxon_name in [...], photos="true", photo_license="cc0,cc-by,cc-by-sa,cc-by-nc", per_page=200
  ```

### 2.5. Hard OOS Bucket `X` — `deepweeds_field`
- **Nguồn & Xuất xứ:** Olsen et al. (2019), *Scientific Reports* 9:2058 — Zenodo `10.5281/zenodo.7939060` (`images.zip`, `491,5 MB`, `Apache-2.0` / `CC BY 4.0`) & HuggingFace `Project-AgML/DeepWeeds_classification`.
- **Đánh giá trực quan (trên `24` ảnh đại diện tại [oos_x_deepweeds.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/oos_x_deepweeds.png)):**
  - **24/24 (100%) ĐẠT:** Ảnh chụp thực địa ngoài đồng cỏ/ruộng Úc góc nhìn thẳng xuống lẫn cỏ dại, đất cát, sỏi đá, cành khô, lá rụng (`17.509` ảnh, `256×256` RGB). Không có lá cà chua, không watermark.
- **Cách tải hàng loạt cho Phase 1:**
  ```python
  from datasets import load_dataset
  ds = load_dataset("Project-AgML/DeepWeeds_classification", split="train")
  # Rút phân tầng 20-30 ảnh mỗi lớp (9 lớp) -> 180-250 ảnh vào train_only.
  ```

### 2.6. Hard OOS Bucket `X` — `inat_solanaceae_weeds`
- **Nguồn & Truy vấn:** iNaturalist API v1, `quality_grade=research`, chỉ giấy phép **Group A** (`cc0,cc-by,cc-by-sa`), 4 loài cỏ dại / cây họ Cà dại mọc lẫn vườn rau: `Solanum nigrum` (`50.621` obs), `Solanum dulcamara` (`100.278` obs), `Datura stramonium` (`30.855` obs), `Amaranthus retroflexus` (`25.000+` obs).
- **Đánh giá trực quan (trên `24` ảnh đại diện tại [oos_x_inat_solanaceae_weeds.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-research/sheets/oos_x_inat_solanaceae_weeds.png)):**
  - **24/24 (100%) ĐẠT:** Cực kỳ sắc nét, ngoài vườn/hàng rào/đất sỏi thực tế, có bàn tay cầm cành (`snig_59994619`, `amar_312225209`), thân/hoa/quả mọng/tán cây họ Cà dại rất gần ngoại hình vườn cà chua nhưng **0% lá cà chua**.
  - **Độc lập hoàn toàn** với `inat_hard_oos_distractors` v4 (vốn dùng ớt, cà tím, dưa leo, đậu, húng quế, bạc hà).
- **Cách tải hàng loạt cho Phase 1:**
  ```python
  # GET https://api.inaturalist.org/v1/observations
  # params: taxon_name in ["Solanum nigrum", "Solanum dulcamara", "Datura stramonium", "Amaranthus retroflexus"],
  #         quality_grade="research", photos="true", photo_license="cc0,cc-by,cc-by-sa", per_page=100
  ```

---

## 3. Bảng Các Nguồn Đã Khảo Sát Nhưng Bị LOẠI (Đã Xóa Sạch Mẫu Tạm & Sheet)

| # | Tên nguồn / Ứng viên | URL / DOI | Nhóm mục tiêu | Lý do loại bỏ đã xác minh |
| --- | --- | --- | --- | --- |
| 1 | **`EPPO ALTESO`** | `https://gd.eppo.int/taxon/ALTESO/photos` | P2 `early_blight` | Kiểm định 24/28 ảnh: đa số là quả thối, củ khoai tây, bào tử kính hiển vi hoặc lá khoai tây; **24/24 có thanh watermark EPPO** góc phải dưới; chỉ ~3 ảnh lá cà chua. |
| 2 | **`Wikimedia Category:Alternaria solani`** | `commons.wikimedia.org/wiki/Category:Alternaria_solani` | P2 `early_blight` | Kiểm định 14/14 ảnh: 4 ảnh quả, 2 hình vẽ cổ, 2 ảnh dính watermark Bugwood (`UGA1233052`/`UGA1234123`), 3 lá khoai tây; chỉ còn ~3 lá cà chua (2 ảnh đã có trong `wikimedia_tomato_p3p5` v3). |
| 3 | **`Mendeley zfv4jj7855.v1`** (*Tomato Leaf Disease Dataset*, Solapure 2024) | `10.17632/zfv4jj7855.1` (`CC BY-SA 4.0`) | P2 `early_blight` | Kiểm định 24/298 ảnh `Tomato___Early_blight`: **0/24 có vòng đồng tâm rõ nét**; lẫn nhiều lá gần khỏe mạnh, vàng gân thiếu dinh dưỡng, chụp tán xa, và dính timestamp WhatsApp (`2024/7/25`). Nạp vào sẽ làm nặng thêm `EB fp`. |
| 4 | **`potatomato_2026` nhánh EB** (*AgroGuard Raw Google Search*) | `10.17632/354fsxwccb.1` (`CC BY 4.0`) | P2 `early_blight` | Kiểm định 24/105 ảnh `Tomato Early Blight Leaf - Google Search`: ảnh thumbnail nhỏ (`69×46`–`273×184`), trùng lặp nội bộ, dính watermark Bugwood (`1573858`) và logo `UF`, collage ghép, và **nhiễu nhãn đốm nhỏ kiểu Septoria/BS** (nguy cơ cao rò `test.rar` / làm tăng `EB fp`). |
| 5 | **`iNaturalist Alternaria` (cấp chi `q=tomato`)** | `api.inaturalist.org` (`taxon=Alternaria`, `q=tomato`) | P2 `early_blight` | Kiểm định 24 ảnh ngoài `A. solani`/`A. tomatophila`: đa số là đốm đen li ti giống Septoria/BS, ảnh quả trên bếp, ảnh kính hiển vi; chỉ ~3/24 có vòng đồng tâm -> loại để giữ biên EB tinh khiết. |
| 6 | **`GitHub DADLPTL`** (`som832832/...`) | `github.com/som832832/-Alternaria-Disease-andLeafminer-Pest-on-Tomato-Leaves-DADLPTL-dataset-` | P2 `early_blight` | **Không có file `LICENSE`** (`license: None`) và ảnh đồng nhiễm sâu vẽ bùa (`Leafminer`) + `Alternaria` không tách riêng nhãn EB thuần. |
| 7 | **`Mendeley wzc6r6w5w5.v3`** (*Chili Leaf Disease Smartphone*) | `10.17632/wzc6r6w5w5.3` (`CC BY 4.0`) | Hard OOS `M` | Mô tả ghi chụp ruộng nhưng kiểm định 24/714 ảnh (`Cercospora` + `Anthracnose`) cho thấy **24/24 (100%) là lá bứt rời đặt trên giấy trắng phẳng** (vi phạm yêu cầu ảnh thực địa). |
| 8 | **`Mendeley tm3v4zmh7c.1`** (*Chilli Leaf Disease 8.814*) | `10.17632/tm3v4zmh7c.1` (`CC BY 4.0`) | Hard OOS `M` | Kiểm định 24/3.527 ảnh (`Bacterial_Spot` + `Cercospora_Leaf_Spot`): **24/24 (100%) bị tẩy nền trắng hoàn toàn (white cutout)** — bị cấm tuyệt đối theo bài học `tlid_v2`/`SFLD`. |
| 9 | **`Wikimedia Category:Vegetable gardens` + `Category:Mulch`** | `commons.wikimedia.org` | Hard OOS `X` | Kiểm định 24 ảnh: ~25% nhiễu ngoài phạm vi (biển chữ triển lãm, trẻ em trên sân chơi, tòa nhà cắm cờ, xe xúc, nhóm người). Loại vì đã có `deepweeds_field` và `inat_solanaceae_weeds` sạch `24/24`. |
| 10 | **`Mendeley s96sc8sh6y.1` / `ph9g2cfxwm.1` / `z6jp232g5j.1` / `Project-AgML/tomato_disease_detection`** | Mendeley / HF | P2 `early_blight` | `s96sc8sh6y.1` trả `size: 0` (không có tệp trên Mendeley API); `ph9g2cfxwm.1` chứa ảnh pre-aug (`augmented_*`) & PlantVillage remix; `z6jp232g5j.1` không có lớp Tomato Early Blight (CCMT remix); `Project-AgML/tomato_disease_detection` là bản sao `sichuan` (đã Blocklist, không có EB). |

---

## 4. Xác Minh Sạch Đĩa `.scratch` & Sẵn Sàng Cho `@wave2-verifier`

- **Thư mục tạm ảnh thô:** `.scratch/g2-leaf-v4-1-research/tmp_eb_oos/` -> **Đã xóa hoàn toàn (`exists == False`, `0` ảnh thô còn sót)**.
- **6 contact sheet bằng chứng (`KEEP_EVIDENCE`) đang giữ tại `.scratch/g2-leaf-v4-1-research/sheets/`:**
  1. `eb_inat_alternaria.png` (`2.458.454` bytes)
  2. `oos_m_agml_potato_field.png` (`2.621.899` bytes)
  3. `oos_m_inat_nontomato_spots.png` (`2.017.152` bytes)
  4. `oos_m_makerere_beans.png` (`2.885.174` bytes)
  5. `oos_x_deepweeds.png` (`3.499.958` bytes)
  6. `oos_x_inat_solanaceae_weeds.png` (`2.073.882` bytes)
