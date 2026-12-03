# SDD ledger — plan: docs/superpowers/plans/2026-11-30-g2-leaf-v4-colab-training.md

## Context & Rulings
- Workspace has no `.git` repository (`Global Constraints`): track exact artifacts and SHA-256 digests in `docs/progress/2026-11-30-g2-leaf-v4/bundle-inventory.json` (declared before any writes to `.scratch/g2-leaf-v4-20261130/`).
- Python toolchain: `.venv-dev\Scripts\python.exe`, `.venv-dev\Scripts\pytest.exe`, `.venv-dev\Scripts\ruff.exe`, `.venv-dev\Scripts\mypy.exe`.
- User Phase 0 Sign-Offs (`docs/progress/2026-11-30-g2-leaf-v4/user-signoff-v4.json`):
  - **Q1:** User manually downloaded all 6 ScienceDB/Mendeley archives in `C:\Users\admin\Downloads\` -> target `v4-full` (promotion-eligible if BS non-lab `val_select >= 45`, `>= 3` sources, `< 50%`/source; otherwise fail-closed to `v4-core` exploratory with `promotion_eligible: false`).
  - **Q2:** `license_scope = "group_b_academic"` (same thesis/team GitHub attribution policy as v3).
  - **Q3:** `hard_oos_approved = true` (`400–600` Hard OOS `F/S/M/X`; fruit strictly from `train` split of `g2-fruit-v3`; independent `val_calib` source; `0` tomato leaf blades).
  - **Q4:** Single track `G2_v4_B_fresh384`, `colab_gpu = "NVIDIA L4"`, `colab_budget_planned_cu = 5.33`, `colab_budget_cap_cu = 6.5`.

## Manually Downloaded Archives (Read-Only Pin, Phase 0)

| Source ID | Filename | Bytes | SHA-256 | DOI | License |
| --- | --- | ---: | --- | --- | --- |
| `scidb_tomato_5_15cm_2025` | `data.zip` | 759,904,936 | `b7d02fb56a6e93d6ad5e97445fe5ad121bea5c0d32295fb1a329f6e2eb7add5a` | `10.57760/sciencedb.agriculture.00286` | `CC BY 4.0` |
| `scidb_tomato_yolo_2025` | `data_merged.zip` | 1,479,093,899 | `87d51c64b1e7ea5129a34d8b3b4bc66f98c42483a92f606038373576bab31f02` | `10.57760/sciencedb.agriculture.00246` | `CC0-1.0` |
| `hossain_v1` | `Tomato leaf diseases.zip` | 372,798,614 | `9d45c4063f796ce85afe312028c40ea9f2f5efc5f14fd33c52d5bbaee430c2cf` | `10.17632/93h9p62kg4.1` | `CC BY 4.0` |
| `bapari_2025_v1` | `A High-Resolution Image Dataset of Tomato (Solanum.zip` | 777,255,074 | `f1ce0869ca64772e23e4ec9316f52f8b7ab397aaf17510305942533d7b322e97` | `10.17632/74zvtzx9pr.1` | `CC BY 4.0` |
| `potatomato_2026` | `Pota-Toma-To  leaf disease images dataset.zip` | 68,109,444 | `b55e54568b54f0d9e45e40d101a858adfb0b49d0b2985d9dfa18b5a80b7a02da` | `10.17632/354fsxwccb.1` | `CC BY 4.0` |
| `tomatopataqa_wild` | `TomatoPataQA A Bangla Visual Question Answering Da.zip` | 965,976,008 | `9b5b859036a736376e6226549147fdc3b6bf7a83af456a3dcd9c0976cfa8081b` | `10.17632/9tnkrcpy59.2` | Group B (Mendeley) |

## Immutable Baselines Verified (Phase 0)

- `C:\Users\admin\Downloads\test.rar`: `69,836,010` B, SHA-256 `fe86e9ef230ec3842d47d4fc6cb9e757fa50c5a2737365614310f2e40e2086e2` (MATCH).
- `docs/verification/2026-11-28-g2-review-gate.json`: `4,811` B, SHA-256 `17f42609f8ef6c6fd192e981a5546d3493f2c278f3f345f5e60e1279b0430da7` (MATCH).
- `.scratch/g2-leaf-audit-20261128/hash_screen_v3/`:
  - `images.csv`: `17,846,488` B, SHA-256 `032ae6ba882084ead3d3a9e1a07304bc61d3e37deb1146e59e258e771304f678`
  - `pairs.csv`: `865,579` B, SHA-256 `d9349591bf04c1c0a09189dc853cd4a82809895b0022e3b1bdb951df155b6d6e`
  - `summary.json`: `6,376` B, SHA-256 `4bf7e46c6ca44a4206a28852928234e71ddc6a968f1b0b4ad3c97b0eddb1877a`

## Progress

- [x] **Phase 0 (`@p0-setup`):** Complete — hashed all 6 manual archives + verified all 3 immutable baselines; wrote `user-signoff-v4.json`, `bundle-inventory.json` (`rules_declared_before_scratch_writes=true`, 0 writes to `.scratch/g2-leaf-v4-20261130/`), and `sdd-ledger.md`.
- [x] **Phase 1 (`@qa-scidb`, `@qa-mendeley`, `@qa-hard-oos`, `@dedup-manifest`):** Complete —
  - `hash_screen_v5` (`.scratch/g2-leaf-v4-20261130/hash_screen_v5/`): indexed all 7 protected holdouts (`legacy=2647`, `external=460`, `plantdisease=210`, `slif=21`, `rar=229`, `new_unseen_holdout=211`, `ylcv_clean_holdout=15`); `ylcv_clean_holdout_leaks=0`; screened 1,377 v4 candidates (hash + dHash128 8-orientation + 595 SIFT/RANSAC queries -> 12 geometric pairs); dropped 47 (`11` holdout collisions, `10` v3 duplicates, `17` internal duplicates, `9` `MAX_PIXELS` decode failures); accepted `1,330`; `ZERO_HOLDOUT_COLLISIONS=true`, `MISSING_ATTRIBUTION=0`.
  - `train-val-calib-v4.csv` (`17,665` rows: `train=14,658`, `val_select=1,506`, `val_calib=1,501`; SHA-256 `f3603f41c69c3948489bcfd48288cdec40aeb765fef7bdbff86412502fd0cd8a`), `ylcv-clean-holdout.csv` (`15` rows; SHA-256 `42404612dc6d50e870405d1088a72607d22cdc613579b453aee9818ea0e56b92`), `split-lock-v4-report.json`, and `docs/verification/2026-11-30-g2-v4-review-gate.json`.
  - Mode Gate (fail-closed): `run_mode="v4-core"`, `promotion_eligible=false`, `min_bs_support=25` (`val_select` non-lab: `BS=25`, `LB=35`, `YLC=123`); Hard OOS `val_calib=136` (`F=33, S=24, M=36, X=43`); Sampler `max(|delta|)=0.0` (<= 0.05) across all 9 classes at `640.0` draws/class.
  - `bundle-inventory.json`: `1,461` entries (`KEEP_REUSE=1,399`, `KEEP_EVIDENCE=62`), `0` reparse points.
  - Verification: `pytest tests/ai/test_v4_manifest_gate.py`, `ruff check`, `mypy --strict` all PASS (0 errors).
- [x] **Phase 2 (`ai/cnn_gru_train.py`, `ai/calibration.py` + Astra R1/R2 review):** Complete —
  - Implemented 4 v4 hooks (`bg_composite_prob`, `sampler_domain_shares`, `select_cooldown_only`, `min_neg_rejection` + `select_negative_rejection_threshold`) and closed all Codex CLI Astra High Round 1 & Round 2 findings:
    - R1: exact `Fraction` weighted coverage, `INFEASIBLE_BOTH` fail-closed HOLD & stale bundle purge, `drive_dir` mirror recovery/sync, cooldown-to-cooldown resume parity, strict `guardrail_thresholds` & `sampler_domain_shares` validation, CLI exit code `2` on `HOLD`.
    - R2 (4 final edge-case closures via TDD RED->GREEN): (1) removed `ignore_errors=True` from `shutil.rmtree(export_dir)` in `_purge_exported_bundle` so OS delete failures fail loud; (2) synced fresh `OK` `calibration.json` to `drive_dir` via `_atomic_copy` on `completed` runs to overwrite stale `INFEASIBLE_BOTH` Drive files; (3) added continuous 4-epoch baseline vs cooldown->cooldown resume parity assertion (`best_epoch`, `selected_variant`, `best_key`, `best_file` SHA-256); (4) rejected negative exact `Real` weights (`v < 0`) in `_validated_weights` before `float64` cast so underflowing negative `Fraction(-1, 10**400)` raises `ValueError`.
  - Evidence pinned in `docs/verification/2026-11-30-g2-v4-review-gate.json` (`gates.phase2_hooks = "pass"`, `status = "phase2_hooks_verified_ready_for_phase3"`): `ai/calibration.py` (`4ff19c79...`), `ai/cnn_gru_train.py` (`ea57723c...`), `phase2-astra-round1.md`, `phase2-astra-verification.md`, `phase2-astra-round2.md`.
  - Verified `ai/cnn_gru_inference.py`, `ai/artifacts/`, and all 3 immutable baselines (`test.rar`, `2026-11-28-g2-review-gate.json`, `hash_screen_v3/`) remain untouched.
- [ ] **Phase 3:** Colab packaging, Pilot 3 ep, Train 30 ep, `phase1-frozen-lock.json`, Holdout & Parity.
- [ ] **Phase 4:** Local 7-set evaluation, Promotion Gate 10/10, and E2E verification.

## Phase 3: Packaging, Colab Notebook & 2-Step CPU Smoke Test (Local Complete)
- **Updated (UTC):** `2026-12-01T01:18:20.953158+00:00`
- **Status:** `phase3_packaged_and_smoke_verified_ready_for_colab` (`v4-core`, single track `G2_v4_B_fresh384`).
- **`registration-v4.json`:** SHA-256 `2a4c769df62f4cd89d0e0d1656b9f5d85ea6b0acbd079c4f854616c696477df0` (7 holdouts + 3 slices `136/121/459` pinned).
- **`g2-leaf-v4-colab.ipynb`:** SHA-256 `20ae4db890d0181b89f1e6301eb11457ab5b87360e9c5ec7dd7b15c94f3f19cd` (`88,327` B, 4 cells incl. Astra `#2/#5/#6/#8/#9`).
- **`bundle-hashes.json`:** SHA-256 `d2adecc618476a11b756c8bf66505f3d335e380bea6c747559bf3cd35f3688d0` (`data.zip` 7.13 GB / 137 parts, `holdout.zip` 207 MB / 4 parts, `code.zip` 2.27 MB).
- **2-Step CPU Smoke Test:** `smoke-receipt.json` SHA-256 `19b11b831e4dc864d36fc63fbe7db6ce7bc41adbf6fc34453eb34d70c9c9a863` (`validate_cnn_gru_export(require_trained=True)` PASS, `CnnGruPredictor.predict()` PASS).
- **Drive Staging:** `.scratch/g2-leaf-v4-20261130/drive-staging/g2-leaf-v4-20261130/` (7 files ready for `MyDrive/TomatoAI/g2-leaf-v4-20261130/`).
