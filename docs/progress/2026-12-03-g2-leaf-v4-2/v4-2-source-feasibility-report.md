# G2-Leaf v4.2 Phase B1 Source Feasibility & Screening Report

- **Date:** `2026-12-03`
- **Owner:** `v42-screener-verifier`
- **Verdict:** **`QUOTA_SHORTAGE`**
- **Machine-Readable Report:** [v4-2-source-feasibility-report.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/v4-2-source-feasibility-report.json)
- **Screener Script:** [screen_v4_2_candidates.py](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/screen_v4_2_candidates.py) (`ruff check`: 0 errors; `--self-test`: PASS)
- **Scratch Inventory:** [scratch-inventory-v4-2.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/scratch-inventory-v4-2.json) (`1,244` kept files inventoried with `size_bytes`, `mtime_utc`, `sha256`; `tmp_*` dirs clean = `0` leftover temp files)

---

## 1. Verdict Summary

Phase B1 scouting across all three tracks (`scout-extension-ipm`, `scout-academic-open`, `scout-roboflow-wholeleaf`) submitted **`1,220`** candidate images. Automated leakage, duplicate, provenance, and integrity screening against all **`3,793`** locked holdout items (`holdout-reference-lock-v4-1.json`, byte SHA-256 + pixel SHA-256 + 8-orientation `dHash128 <= 6` hard block / `<= 10` review flag + `hard_blocks`) and **`42,521`** unique SHA-256 hashes from `train-val-calib-v4.csv` (`17,665` rows) + `train-val-calib-v4-1.csv` (`18,731` rows) produced:

- **Submitted:** `1,220` (`ext`: `105`, `acad`: `1,115`, `rf`: `0`)
- **Accepted Clean:** **`390`** (`review_flagged`: `0`)
- **Rejected:** **`830`**
  - **`821/821`** of `barak_valley_assam_2026` (`10.5281/zenodo.23969986`) rejected: **`820`** exact SHA-256 matches against `train-val-calib-v4.csv:train:barak_valley_tomato_2026` + **`1`** `decode_error`. This dataset is already in v4 `train` and cannot be used as a fresh dev source.
  - **`4`** holdout leaks in `bugwood_ipm` lookalikes (`002_1234080.jpg` -> `legacy:11442` byte+dHash d1; `015_1573855.jpg` -> `legacy:11446` dHash d4; `017_1573857.jpg` -> `rar:12880` dHash d1; `032_5487925.jpg` -> `rar:12953` dHash d0).
  - **`2`** within-batch near-duplicates in `bugwood_ipm` YLCV (`012_5077048.jpg` d1 of `005_1265082.jpg`; `013_5077049.jpg` d2 of `009_1265086.jpg`).
  - **`3`** v4/v4.1 manifest duplicates in extension lookalikes (`uc_ipm` `D-TO-TYLV-FO_008/009` already in `train-val-calib-v4-1.csv:val_select:ucipm_tylcv_field`; `us_ext_diag_galleries` `003_pnw_late_blight.jpg` already in `train-val-calib-v4.csv:train:plantdoc`).
- **Immutable Pins:** **4/4 VERIFIED UNTOUCHED** (`ai/cnn_gru_inference.py`, `model.safetensors`, `C:/Users/admin/Downloads/test.rar`, `docs/verification/2026-11-28-g2-review-gate.json`).
- **Visual QA Spot-Check:** Verified contact sheets (`acad_barak_valley_assam_2026.png`, `acad_khetleaf_gujarat_2026.png`, `acad_inat_fulvia_fulva_lm.png`, `ext_bugwood_bs_p1.png`, `ext_ucipm_foliage.png`, `ext_uni_galleries_p1.png`). Confirmed all `16` accepted `bacterial_spot` images are clean whole-leaf on-plant tomato photos (zero pepper, fruit, studio cutouts, or watermarks) and `0` microscopy/macro shots slipped into the `54` accepted `inat_fulvia_fulva_lm` rows.

---

## 2. Clean Accepted Inventory by Source (`390` Images)

| `source_slug` | Scout | Sessions | `BS` | `EB` | `SLS` | `LB` | `LM` | `SM` | `YLC` | `HLT` | `NEG` | **Clean Total** | Dev Source (`>=20 BS + lookalikes`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `bugwood_ipm` | `ext` | 21 | **10** | 15 | 3 | 8 | 13 | 0 | 13 | 4 | 0 | **66** | No (`BS=10 < 20`) |
| `uf_ifas_edis` | `ext` | 1 | **4** | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **4** | No (`BS=4 < 20`) |
| `uc_ipm` | `ext` | 2 | **2** | 0 | 0 | 0 | 0 | 0 | 7 | 0 | 0 | **9** | No (`BS=2 < 20`) |
| `agmmu_v1_lookalikes` | `ext` | 7 | 0 | 12 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | **14** | No (`BS=0`) |
| `us_ext_diag_galleries` | `ext` | 3 | 0 | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | **3** | No (`BS=0`) |
| `inat_fulvia_fulva_lm` | `acad` | 16 | 0 | 0 | 0 | 0 | 54 | 0 | 0 | 0 | 0 | **54** | No (`BS=0`) |
| `khetleaf_gujarat_2026` | `acad` | 11 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 240 | **240** | No (`BS=0`) |
| `barak_valley_assam_2026` | `acad` | — | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** *(821/821 rej)* | Rejected (`v4 train` dup) |
| **Total Clean** | — | — | **16** | **28** | **6** | **8** | **67** | **1** | **20** | **4** | **240** | **390** | **0 / 3** |

---

## 3. Astra High Step 4 Quota Feasibility Breakdown

| Step 4 Requirement | Target | Achieved (Clean) | Gap | Status |
| --- | --- | --- | --- | :---: |
| Fresh dev sources with `>= 20` BS + non-BS lookalikes | `>= 3` sources | `0` sources | **`-3` sources** | **FAIL** |
| Disjoint treatment train field BS arm (`~93.5` draws/epoch) | `>= 94` images | `16` images *(if all 3 BS sources used)* | **`-78` images** | **FAIL** |
| Fresh dev `not_tomato_leaf` | `>= 100` | `240` | `0` | **MET** |
| Fresh dev `leaf_mold` | `>= 100` | `67` | **`-33`** | **FAIL** |
| Fresh dev `late_blight` | `>= 100` | `8` | **`-92`** | **FAIL** |
| Fresh dev `healthy` | `>= 100` | `4` | **`-96`** | **FAIL** |
| Fresh dev presence (`EB`, `SLS`, `SM`, `YLC`) | `> 0` each | `EB=28, SLS=6, SM=1, YLC=20` | `0` missing | **MET** *(sparse)* |

### Key Blockers Explaining `QUOTA_SHORTAGE`
1. **Public open-academic & extension archives lack clean whole-leaf field Tomato Bacterial Spot (`Xanthomonas` spp.):**
   - `scout-academic-open` audited `239` API hits across DataCite, Zenodo, Figshare, Dataverse, Dryad, Mendeley, ScienceDB, USDA ADC, HuggingFace, GitHub, and iNaturalist and found **`0`** brand-new clean whole-leaf BS datasets (`>=20` images). Every candidate was a locked holdout, already in v4/v4.1, a PlantVillage/`.rf.` clone, or detached studio/white-paper leaves.
   - `scout-extension-ipm` inspected `563` expert photos across Bugwood/IPM Images, 9 university extension galleries, and `AgMMU_v1` (`45,096` rows) and yielded **`16`** clean whole-leaf tomato BS images (`bugwood_ipm` 10, `uf_ifas_edis` 4, `uc_ipm` 2).
2. **Roboflow Universe & Kaggle were portal-gated:**
   - `scout-roboflow-wholeleaf` closed with `0` rows after `universe.roboflow.com` triggered a Cloudflare Turnstile challenge (`Ray ID: a63c430efec984e8`) and `kaggle.com` required user sign-in (obeying anti-CAPTCHA policy without bypass).
3. **`barak_valley_assam_2026` was already ingested in v4 `train`:**
   - Removing those `821` duplicates eliminated the apparent `healthy` (`457`), `late_blight` (`151`), and `early_blight` (`213`) surplus, leaving only `khetleaf_gujarat_2026` (`240` `not_tomato_leaf`) meeting its `>= 100` dev quota.

---

## 4. `.scratch` Cleanup & Inventory Verification

- `tmp_ext/`, `tmp_acad/`, `tmp_rf/`: **0 leftover files** (`tmp_dirs_clean: true`).
- `accepted/**` (`KEEP_REUSE`): `1,220` files inventoried with exact `size_bytes`, `mtime_utc`, and `sha256` (note: the `821` rejected `barak_valley_assam_2026` files and `9` rejected `ext` files remain under `accepted/` untouched by this verifier because `accepted/acad/` and `accepted/ext/` are scout-owned; coordinator may delete them as `DISPOSABLE` if desired).
- `sheets/**` (`KEEP_EVIDENCE`): `24` PNG contact sheets inventoried (`3` `acad_*.png`, `21` `ext_*.png`).
- Reparse points skipped: `0`.
