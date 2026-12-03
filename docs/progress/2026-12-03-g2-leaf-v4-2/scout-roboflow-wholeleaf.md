# Scout Report: Roboflow Universe & Kaggle Whole-Leaf Tomato Field Search (`G2-Leaf v4.2`, Phase B1)

- **Agent:** `scout-roboflow-wholeleaf`
- **Date:** `2026-12-03`
- **Verdict:** **`0` accepted projects / `0` candidate images** (blocked by Cloudflare Turnstile on `universe.roboflow.com` and login gate on `www.kaggle.com`; closed cleanly per coordinator instruction `#98`).
- **Candidate CSV:** [candidates-roboflow-wholeleaf.csv](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/candidates-roboflow-wholeleaf.csv) (`0` data rows, exact header).

---

## 1. Prior Wave 2 Exclusion List Reviewed

Reviewed [wave2-roboflow-field-collection.md](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/wave2-roboflow-field-collection.md) prior to probing:
- `42` previously rejected Roboflow projects (22 PlantVillage clones, 5 PlantDoc clones, 4 wrong-target fruit/pepper/generic-label projects, 2 mixed PV/watermark projects, 2 rejected after ZIP QA).
- `2` previously accepted v4.1 projects excluded from v4.2 whole-leaf scope: `tomatoyolo12_crops` (tight single-lesion/leaf bounding-box crops) and `ict_designed` (`yellow_leaf_curl` only).

---

## 2. Portal Access & Blocking Evidence

Connected to existing `browser-harness` daemon (`BH_REQUIRE_EXISTING_DAEMON=1`, Chrome PID `11928`, `127.0.0.1:9222`; Colab tab `8490BC6C7989599A2FE0702FF3B2C936` untouched):

| Portal | URL Probed | Status | Exact Evidence | Action Taken |
| --- | --- | --- | --- | --- |
| **Roboflow Universe** | `https://universe.roboflow.com/search?q=tomato+bacterial+spot` | **BLOCKED (Cloudflare Turnstile)** | Page title `Chờ một chút...`; body: `Thực hiện xác minh bảo mật` / `Hiệu suất và Tính bảo mật của Cloudflare`, Ray ID `a63c430efec984e8` (tab `3C3B16D6B91A9C86DB2E0992C87A25F5`). | Stopped immediately without clicking, waiting out, or bypassing CAPTCHA/anti-bot check. Reported `@coordinator [blocked]`. |
| **Kaggle Datasets** | `https://www.kaggle.com/datasets?search=tomato+bacterial+spot+field` | **BLOCKED (Not Signed In)** | Header shows `Login` / `Sign Up` (tab `738752BC33499FD934220144877B211C`). Public search returned 8 results (mostly PlantVillage/PlantDoc/multi-crop compilations such as `SLIF-Tomato`, `PlantDoc Augmented`, `CropDG`, `PlantVillage YOLOv8`), but dataset downloads are login-gated. | Did not attempt unauthorized login or download. Closed out cleanly per coordinator instruction `#98`. |

---

## 3. Accepted & Rejected Projects Table

### Accepted (`0`)

| `source_slug` | Portal | License | Domain | Classes | Accepted Count | Local Path | Contact Sheet |
| --- | --- | --- | --- | --- | --- | --- | --- |
| *(none)* | — | — | — | — | `0` | — | — |

### Blocked / Not Downloaded (`2` Portals)

| Portal / Target | Reason |
| --- | --- |
| `universe.roboflow.com` (all 6 planned queries) | Cloudflare Turnstile anti-bot challenge (`Ray ID: a63c430efec984e8`); no bypass attempted. |
| `www.kaggle.com/datasets` (8 search hits for `tomato bacterial spot field`) | Chrome session not logged into Kaggle; downloads require authentication. |

---

## 4. `.scratch` Cleanup Verification

- `.scratch/g2-leaf-v4-2-20261203/tmp_rf/`: `0` files (nothing downloaded).
- `.scratch/g2-leaf-v4-2-20261203/accepted/rf/`: `0` files.
- `.scratch/g2-leaf-v4-2-20261203/sheets/rf_*.png`: `0` files.
