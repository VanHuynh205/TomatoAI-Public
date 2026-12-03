# Phase B1 Scout Report (`scout-academic-open`) — Open Academic & Research Repositories

- **Date:** `2026-12-03`
- **Owner:** `scout-academic-open` (`G2-Leaf v4.2` Phase B1)
- **Scope:** Public academic/research APIs (`DataCite`, `Zenodo`, `Figshare`, `Harvard Dataverse`, `Dryad`, `OSF`, `4TU`, `Mendeley Data`, `ScienceDB`, `USDA Ag Data Commons`, `HuggingFace`, `GitHub`, `iNaturalist`) and web search for:
  - **Goal 1 (P0):** Brand-new, non-clone whole-leaf field/greenhouse Tomato Bacterial Spot (`bacterial_spot`, `>=20` images).
  - **Goal 2 (P1):** Fresh unseen-source field non-BS tomato lookalikes + hard field negatives (`>=100` each of `healthy`, `not_tomato_leaf`, `late_blight`, `leaf_mold`, plus `EB`/`SLS`/`SM`/`YLC`).
- **Manifest CSV:** [candidates-academic-open.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/candidates-academic-open.csv) (`1,115` rows)

---

## 1. Executive Summary & Honest Goal 1 Verdict

1. **Goal 1 (P0 — Whole-Leaf Field `bacterial_spot`): `0` brand-new clean sources (`>=20` images) found in open academic repositories.**
   - Across `239` unique API hits (DataCite, Zenodo, Figshare, Dataverse, Dryad, HuggingFace, GitHub) plus targeted 2024–2026 Mendeley/ScienceDB/USDA ADC/web sweeps, every newly surfaced BS candidate either belonged to a locked holdout (`Figshare 31145998` = UAE `new_unseen_holdout`; `Zenodo 24544438/39` = `plantdisease`; `Zenodo 15095408/09` = `Taiwan`), was already in v4/v4.1 (`Mendeley 74zvtzx9pr.1` = `bapari_2025_v1`; `ScienceDB j00001.01797` = `scidb_multimodal_tomato_2026`), was a PlantVillage/Roboflow `.rf.` clone (`Zenodo 20004230`, `Zenodo 23941775`, `Zenodo 21383493`, 4 HF repos), or failed Visual QA due to detached white-paper/black-cloth leaves and web thumbnails (`Mendeley 4wz7zbk635.3`, `GitHub m-hasheminejad/BaSPaC`).
   - Quality standards were **not** lowered to force-accept noisy or studio-cutout BS data.
2. **Goal 2 (P1 — Fresh Source-Disjoint Dev Lookalikes): `3` brand-new unseen sources accepted (`1,115` visually QA'd whole-leaf field images).**
   - **`healthy`:** `457` (`>=100` quota **MET**) — `barak_valley_assam_2026`.
   - **`not_tomato_leaf`:** `240` (`>=100` quota **MET**, zero `Septoria apiicola`/`Pseudoperonospora cubensis`) — `khetleaf_gujarat_2026`.
   - **`late_blight`:** `151` (`>=100` quota **MET**) — `barak_valley_assam_2026`.
   - **`early_blight`:** `213` — `barak_valley_assam_2026`.
   - **`leaf_mold`:** `54` — `inat_fulvia_fulva_lm` (strictly excluding microscope spores, detached leaves, canopy, and dead stems; `pakistan_tomato_2026` was rejected after Visual QA caught `scidb_multimodal_tomato_2026` timestamp leakage `2024/7/21..25`).

---

## 2. Accepted Sources (`3` Sources, `1,115` Staged Images)

| `source_slug` | Repository / DOI | License | Domain | `BS` | `HLT` | `LB` | `EB` | `LM` | `NEG` | **Total** | Visual QA Contact Sheet (`KEEP_EVIDENCE`) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `barak_valley_assam_2026` | Zenodo `10.5281/zenodo.23969986` (Nov 2026, Assam, India) | `CC-BY-4.0` | `field` | 0 | 457 | 151 | 213 | 0 | 0 | **821** | [acad_barak_valley_assam_2026.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-2-20261203/sheets/acad_barak_valley_assam_2026.png) |
| `khetleaf_gujarat_2026` | Zenodo `10.5281/zenodo.22937994` (Sep 2026, Gujarat, India) | `CC-BY-4.0` | `field` | 0 | 0 | 0 | 0 | 0 | 240 | **240** | [acad_khetleaf_gujarat_2026.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-2-20261203/sheets/acad_khetleaf_gujarat_2026.png) |
| `inat_fulvia_fulva_lm` | iNaturalist `taxon_id=1587947` (*Fulvia fulva*, 15 obs) | `CC0 / CC-BY / CC-BY-SA / CC-BY-NC` | `field` | 0 | 0 | 0 | 0 | 54 | 0 | **54** | [acad_inat_fulvia_fulva_lm.png](file:///c:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-2-20261203/sheets/acad_inat_fulvia_fulva_lm.png) |
| **Total** | — | — | — | **0** | **457** | **151** | **213** | **54** | **240** | **1,115** | `3` sheets kept |

### Visual QA Filtering Notes
- **`barak_valley_assam_2026`:** All 36 sampled tiles (`12` each of `healthy`, `late_blight`, `early_blight`) confirmed as crisp on-plant whole tomato leaves in open fields (`Sarjad`, `Sonai`, `tukargram` sites preserved in `session_group`); excluded `leaf_miner` (`303` images, outside TomatoAI 9-class taxonomy) and `5` images with `min(w, h) < 128`.
- **`khetleaf_gujarat_2026`:** Stratified `240` on-plant field leaf images across 11 classes of 6 non-tomato crops (Brinjal, Castor Bean, Cotton, Indian Flat Beans, Long Bean, Okra). Visual QA caught detached beige-table leaves in `Okra_Virus` (tiles `#33–#34`) -> `Okra_Virus` strictly excluded.
- **`inat_fulvia_fulva_lm`:** Inspected all `84/84` CC-licensed photos from `20` observations; kept `54` on-plant whole-leaf field/greenhouse photos across `15` observations (`session_group = inat_obs_<obs_id>`), strictly excluding microscope spores (`#28–31, #46–48, #58, #68, #75, #80, #82, #84`), detached leaves (`#10–13, #36, #40–43`), possible powdery mildew (`#14–15`), canopy rows (`#9, #33`), and dead stems (`#20–21, #34–35`).

---

## 3. Rejected Candidates Table (`20` Checked & Rejected)

| # | Candidate / Repo | DOI / URL | Screening Method | Rejection Reason |
| --- | --- | --- | --- | --- |
| 1 | **AD Dataset (Abu Dhabi, 2025)** | `10.6084/m9.figshare.31145998.v2` | Figshare API metadata | **LOCKED HOLDOUT (`new_unseen_holdout` / UAE)** — blocked before download. |
| 2 | **PlantDiseaseSet-Tomato** | `10.5281/zenodo.24544438/24544439` | DataCite / Zenodo API | **LOCKED HOLDOUT (`plantdisease`)** — blocked before download. |
| 3 | **Taiwan Tomato Leaves Dataset** | `10.5281/zenodo.15095408/15095409` | DataCite API | **LOCKED HOLDOUT (`external/Taiwan`)** — blocked before download. |
| 4 | **Nazirpur Bangladesh Tomato (2025)** | `10.17632/74zvtzx9pr.1` | Mendeley API | Already ingested in v4/v4.1 as `bapari_2025_v1`. |
| 5 | **Multimodal tomato disease dataset** | `10.57760/sciencedb.j00001.01797` | DataCite API | Already ingested in v4/v4.1 as `scidb_multimodal_tomato_2026`. |
| 6 | **Tomato Leaf Disease Pakistan (2026)** | `10.17632/3mbnb82mxd.2` | Remote ZIP CD + **Visual QA (`66` tiles)** | **Leakage & label noise:** `IMG-20240724/27/28-WA*` in `Tomato_mold_leaf` carry `2024/7/21..25` timestamps stolen from `scidb_multimodal_tomato_2026`; mixed PlantDoc/web filenames (`BlackLeafMold2.jpg`); cross-class duplicate (`LB #12 == EB #18`). |
| 7 | **Sikkim Solanaceae V1 (2026)** | `10.17632/4wz7zbk635.3` | Remote ZIP CD + **Visual QA (`48` tiles)** | Only `4` BS images; ~90% of tomato tiles are **detached leaves on white paper / gray cloth**. |
| 8 | **BaSPaC (`m-hasheminejad/BaSPaC`)** | `github.com/m-hasheminejad/BaSPaC` | GitHub tree + **Visual QA (`34` orig BS)** | Dark-cloth studio detached leaves + tiny Google-scraped thumbnails (`images (5).jpg`); mixed/unverified provenance. |
| 9 | **Tomato Leaf & Fruit Bangladesh (2026)** | `10.17632/swtt5wy2pr.1` & `9jxvtgh325.1` | `MetaData (Raw Dataset).csv` | Metadata explicitly confirms `Background = White (A4 paper)` (detached leaves); `0` BS. |
| 10 | **Tomato YOLO (Pooja Sharma, 2026)** | `10.5281/zenodo.20004230` | Remote ZIP CD (`46,527` entries) | 100% **PlantVillage + Roboflow `.rf.` clone** (`___RS_HL`, `___Matt_S_CG`). |
| 11 | **Annotated Plant Leaf Korea (2026)** | `10.5281/zenodo.23941775` | `.xlsx` filename audit | **PlantVillage clone** (`___JR_B.Spot`, `___NREC_B.Spot`). |
| 12 | **PhytoScope (2026)** | `10.5281/zenodo.21383493` | Remote ZIP CD (`41,773` entries) | **PlantVillage + Roboflow `.rf.` clone**. |
| 13 | **SFLD Solanaceae (2026)** | `10.17632/sd5m3mgvvx.1` | Mendeley API | Known Photoroom black-cutout anti-pattern (`SFLD`). |
| 14 | **ScienceDB Tomato Leaf Disease (2025)** | `10.57760/sciencedb.agriculture.00246` | DataCite metadata | Pre-augmented YOLO (`10°` rotation, flips, brightness/contrast/hue/Gaussian noise); unverified raw origin. |
| 15 | **DADLPTL Iran (2025)** | `10.5281/zenodo.17273189` | Sample figure inspection (`Figure 1/2`) | Detached leaves co-infected with Alternaria + Leafminer (`0` BS). |
| 16 | **USDA ADC Mini T-REX (2025)** | `10.15482/USDA.ADC/26046271.v1` | Figshare/USDA API | Growth-bed RGBD phenotyping of seedlings/transplants; no BS/lookalike disease class labels. |
| 17 | **USDA ADC Hyperspectral BS (2024)** | `10.15482/USDA.ADC/26046328.v2` | Figshare/USDA API | `16.5 GB` controlled hyperspectral (HSI) lab data, not whole-leaf field RGB. |
| 18 | **TomatoPataQA (2026)** | `10.17632/9tnkrcpy59.2` | Mendeley API + Remote ZIP CD | `0` BS; benchmark is 68% lab + 32% white paper; `test_wild` provenance unverified remix. |
| 19 | **Project-AgML Greenhouse (HF)** | `HF: Project-AgML/tomato_disease_detection_greenhouse` | HF API + README | `0` BS; mixes TYLCV + ToCV under `viral_*` + gray mold + bacterial wilt. |
| 20 | **4 HF Tomato PV Clones** | `BuiTu07/tomato-leaf-disease-nckh`, `Project-AgML/tomato_leaf_disease`, `Rouaaaa/...`, `steward768320/...` | HF API + file listing | Standard 10-class PlantVillage clones (`___GH_HL`, `___RS_Late.B`). |

---

## 4. `.scratch` Cleanup Verification

- `c:\Users\admin\code\DoAnCN_CaChua\.scratch\g2-leaf-v4-2-20261203\tmp_acad\`: **cleaned (`0` files remaining)** — all downloaded ZIPs (`barak_valley_assam.zip`, `khetleaf_v1.zip`, `pakistan_tomato_2026.zip`, `sikkim_solanaceae.zip`), temporary images, and helper scripts deleted.
- Rejected contact sheets (`acad_sikkim_solanaceae_tomato.png`, `acad_pakistan_tomato_2026_lm.png`, `acad_pakistan_tomato_2026_other.png`, `acad_baspac_field_bs.png`) deleted.
- Preserved only the `3` `KEEP_EVIDENCE` contact sheets (`acad_barak_valley_assam_2026.png`, `acad_khetleaf_gujarat_2026.png`, `acad_inat_fulvia_fulva_lm.png`) and the `1,115` staged images under `accepted/acad/`.
