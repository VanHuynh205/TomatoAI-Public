# Phase B1 Scout Report (`scout-extension-ipm`): Plant Pathology & University Extension Archives

- **Date:** `2026-12-03`
- **Owner:** `scout-extension-ipm` (TomatoAI G2-Leaf v4.2 Phase B1)
- **Manifest CSV:** [candidates-extension-ipm.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/candidates-extension-ipm.csv)
- **Staged Images Root:** `.scratch/g2-leaf-v4-2-20261203/accepted/ext/` (`105` visually verified whole-leaf field/greenhouse tomato images; `tmp_ext/` deleted)

---

## 1. Executive Summary & Honest Yield Note

Across **563 candidate images** visually inspected on **21 numbered contact sheets** from Bugwood/IPM Images (`api.bugwood.org`), University & Gov Extension diagnostic galleries (UF/IFAS EDIS, UC IPM, Clemson HGIC, UMD Extension, OSU PNW Handbooks, UW-Madison, Purdue VegCropsHotline, Rutgers Plant & Pest Advisory, UConn IPM), and disjoint `AgMMU_v1` tomato FAQs:

- **Accepted Total:** **`105`** clean, expert-confirmed, whole-leaf on-plant field/greenhouse tomato images across **5 source slugs**.
- **`bacterial_spot` (*Xanthomonas* spp. on tomato):** **`16` images** across **3 independent expert archives** (`bugwood_ipm` `10`, `uf_ifas_edis` `4`, `uc_ipm` `2`; `6` independent photographer/gallery sessions) — strictly disjoint from Wave 2's 8 `agmmu_v1_extension` FAQs and 5 NCSU/UW-Madison images.
- **Co-occurring Lookalikes:** **`89` images** across all 7 non-BS classes (`early_blight` `31`, `yellow_leaf_curl` `24`, `leaf_mold` `14`, `late_blight` `9`, `septoria_leaf_spot` `6`, `healthy` `4`, `spider_mites` `1`).
- **Honest Note on BS Archive Yield (`16 < 20`):** Public plant pathology & university extension archives contain far more *Capsicum* (pepper), fruit-scab, petri-dish culture, and detached-studio *Xanthomonas* photos than on-plant whole tomato leaves (e.g., `120/130` Bugwood *Xanthomonas* images were pepper, begonia, maple, fruit, studio cutouts, cultures, or exact duplicates). `AgMMU_v1` (`45,096` entries) was verified to have **`0` unmined** tomato bacterial spot FAQs beyond the 19 already checked in Wave 2. Visual quality was never lowered to inflate counts.

---

## 2. Accepted Counts by Source & Class

| `source_slug` | `bacterial_spot` | `early_blight` | `septoria_leaf_spot` | `late_blight` | `leaf_mold` | `spider_mites` | `yellow_leaf_curl` | `healthy` | **Total** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bugwood_ipm` | **10** | 18 | 3 | 8 | 14 | 0 | 15 | 4 | **72** |
| `uf_ifas_edis` | **4** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **4** |
| `uc_ipm` | **2** | 0 | 0 | 0 | 0 | 0 | 9 | 0 | **11** |
| `us_ext_diag_galleries` | 0 | 1 | 1 | 1 | 0 | 1 | 0 | 0 | **4** |
| `agmmu_v1_lookalikes` | 0 | 12 | 2 | 0 | 0 | 0 | 0 | 0 | **14** |
| **Total** | **16** | **31** | **6** | **9** | **14** | **1** | **24** | **4** | **105** |

### Session-Group Integrity Notes
- `bugwood_ipm`: Grouped by `bugwood_<class>_<photographer>` (e.g., `bugwood_bacterial_spot_edward_sikora`, `bugwood_bacterial_spot_david_b_langston`, `bugwood_bacterial_spot_florida_division_of_plant`, `bugwood_bacterial_spot_howard_f_schwartz`). Note that UMD `#043` (early blight, Photo: Gerald Holmes) shares `session_group=bugwood_early_blight_gerald_holmes` to prevent cross-split photographer leakage.
- `uf_ifas_edis`: Single publication gallery `uf_edis_pp353` (UF/IFAS EDIS PP353, Figures 1–4).
- `uc_ipm`: Separate gallery groups `ucipm_bs_fo` and `ucipm_ylcv_fo`.
- `agmmu_v1_lookalikes`: Locked per `agmmu_faq_<faq_id>` across 7 FAQs (`834687, 837929, 838736, 843822, 856928, 870387, 873743`), 100% disjoint from Wave 2's 8 BS FAQs (`870435, 801546, 762974, 662971, 653355, 764267, 752073, 657876`).

---

## 3. Visual QA Contact Sheets (`KEEP_EVIDENCE`)

All 21 contact sheets under `.scratch/g2-leaf-v4-2-20261203/sheets/` were visually inspected with `read_file`:

- **Bugwood / IPM Images (`bugwood_ipm`):**
  - `ext_bugwood_bs_p1.png` .. `ext_bugwood_bs_p4.png` (`130` inspected -> `10` ACCEPT)
  - `ext_bugwood_early_blight_p1.png`, `ext_bugwood_early_blight_p2.png` (`72` inspected -> `18` ACCEPT)
  - `ext_bugwood_septoria_all_p1.png` (`32` inspected -> `3` ACCEPT)
  - `ext_bugwood_late_blight_p1.png`, `ext_bugwood_late_blight_p2.png` (`48` inspected -> `8` ACCEPT)
  - `ext_bugwood_leaf_mold_p1.png`, `ext_bugwood_leaf_mold_p2.png` (`53` inspected -> `14` ACCEPT)
  - `ext_bugwood_yellow_leaf_curl_p1.png` (`34` inspected -> `15` ACCEPT)
  - `ext_bugwood_healthy_p1.png`, `ext_bugwood_healthy_p2.png` (`48` inspected -> `4` ACCEPT)
- **University Extension Galleries:**
  - `ext_ucipm_foliage.png` (`17` inspected -> `11` ACCEPT: `2` BS + `9` YLCV)
  - `ext_uni_galleries_p1.png` .. `ext_uni_galleries_p3.png` (`80` inspected -> `7` ACCEPT: `4` UF/IFAS BS + `1` Clemson SLS + `1` UMD EB + `1` UMD SM)
  - `ext_uni_wave2_p1.png` (`15` inspected -> `1` ACCEPT: `1` OSU PNW Late Blight)
- **Disjoint `AgMMU_v1` Lookalikes:**
  - `ext_agmmu_look_p1.png`, `ext_agmmu_look_p2.png` (`32` inspected -> `14` ACCEPT: `12` EB + `2` SLS)

---

## 4. Major Rejections & Access Notes

- **Bugwood / IPM Images (`345/417` rejected):** Rejected all *Capsicum* (pepper) plants/leaves, Begonia/carrot/maple/bean *Xanthomonas* hosts (`sub_id=18661`), potato *Alternaria*/*Phytophthora* fields & smooth oval potato leaflets, fruit-only shots, detached studio/paper/ruler leaves, microscope/petri-dish cultures, packinghouse scenes, and exact Bugwood re-uploads (`5384506/5384507` duplicating `5260022/5260027`; `5266010/5384670/5384671` duplicating `5265047/5266011`).
- **UC IPM (`6/17` rejected):** Rejected `D-TO-XCAM-FO.003`, `D-TO-PINF-FO.002/007/008`, and `I-AC-TURT-FO.001/002` due to embedded copyright text watermarks (`© 2020 Regents, University of California`).
- **UMD Extension:** Rejected `#044` (`HGIC-veg-tomato-bacterial-speck-600.jpg`, *Pseudomonas* bacterial speck, not *Xanthomonas* bacterial spot), `#041` (cold injury), `#042` (detached on bench), and all fruit/pest/wilted-canopy shots.
- **Purdue VegCropsHotline, Rutgers PPA, UW-Madison lookalikes, UConn IPM:** Rejected fruit-only, multi-panel collages, non-tomato crops, maps, and detached blue-studio leaves.
- **HTTP 403/404/Timeout Blocked Extensions:** UMN Extension (`403`), UMass (`403`), OSU VegNet (`403`), UGA (`403`), QLD DAF (`403`), TAMU (`403`), Cornell VMDO (`404`), Penn State (`404`), MoBot & NCSU lookalike pages (TLS/timeout).
- **Cleanup:** `.scratch/g2-leaf-v4-2-20261203/tmp_ext/` completely deleted (`0` temporary files remaining).
