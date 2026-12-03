# G2-Leaf v4.2 Option (c) Single-Variable Pilot Plan

- **Run ID:** `g2-leaf-v4-2-20261203`
- **Run Mode:** `v4-2-option-c-pilot`
- **Promotion Eligible:** `false` (exploratory pilot only; never touches `ai/artifacts/` or production pins)
- **Registration:** [registration-v4-2.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/registration-v4-2.json)
- **Contract Tests:** [test_v4_2_option_c_contract.py](file:///c:/Users/admin/code/DoAnCN_CaChua/tests/ai/test_v4_2_option_c_contract.py)
- **Fresh Baselines:** [v4-2-fresh-baselines.json](file:///c:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-03-g2-leaf-v4-2/v4-2-fresh-baselines.json)
- **Trainer Code Edits:** **0** (`ai/cnn_gru_train.py` and `ai/cnn_gru_inference.py` remain frozen)

---

## 1. Single-Variable Hypothesis

In v4.1, simultaneous changes to training data (`+933` rows), sampler domain shares, per-class caps, background compositing, and hard-pair loss confounded attribution and introduced regressions on non-BS slices. Meanwhile, Phase B1 scouting confirmed a `QUOTA_SHORTAGE` for brand-new whole-leaf field `bacterial_spot` (`16` clean fresh images total), ruling out a data-driven fix.

**Option (c) Falsifiable Question:** Restoring 100% of v4's proven recipe (`G2_v4_B_fresh384` data, sampler, augmentation, and optimization on the exact `14,658`-row v4 `train` split), does replacing v4's 6-pair `concat_mean(0.08)` hard-pair loss with the Option 2b 9-pair `batch_mean` hard-pair loss recipe (`G2_v4_2_treat_bs_loss`) improve `bacterial_spot` performance on `val_select` (`29` non-lab BS) and fresh `eval-fresh-v4-2-supp.csv` (`16` BS) under all non-regression guardrails? *(Attribution note: the 4 non-BS baseline pairs are scale-matched at `0.12` vs Control's `0.1263` Jensen-adjusted `batch_mean` equivalent, but attribution still remains the complete 9-pair `batch_mean` recipe vs Control's 6-pair `concat_mean(0.08)` because `batch_mean` removes `1/N_pen` variance.)*

---

## 2. Exact Control vs Treatment Diff

Both arms train on `manifests/train-val-calib-v4-2.csv` (`train=14,658`, `val_select=1,493`, `val_calib=1,592`) with identical seed, architecture (`convnext_tiny` + axial BiGRU head, `384px`, `epochs=30`, `pilot_epochs=8`, `stage1_epochs=2`, `cooldown_epochs=6`, `ema_start_epoch=4`, `samples_per_epoch=5760`, `batch_size=32`, `bg_composite_prob=0.25`, `mixstyle_p=0.35`, `cutmix_prob=0.10`, `label_smoothing=0.04`, `cooldown_label_smoothing=0.01`) and **identical sampler weights** (`max_abs_diff == 0.0` across all `14,658` train rows, matching v4 `G2_v4_B_fresh384`).

| Parameter | `G2_v4_2_ctrl_v4base` (Control) | `G2_v4_2_treat_bs_loss` (Treatment — Option 2b) |
| --- | --- | --- |
| `hard_pair_weight` | `0.08` | `0.0` |
| `hard_pair_reduction` | `"concat_mean"` | `"batch_mean"` |
| `hard_pairs` | 6 v4 pairs (`LB↔EB`, `BS↔SLS`, `EB↔BS`) | 9 directed pairs (`LB↔EB`, `BS↔SLS`, `EB↔BS`, `BS→SM`, `BS→HLT`, `BS→LB`) |
| `hard_pair_weights` | `null` (uniform `0.08`) | `[0.12, 0.12, 0.20, 0.12, 0.12, 0.20, 0.12, 0.12, 0.12]` |
| All other resolved config keys | Identical | Identical |
| Sampler weights (`cnn_bigru_weights_strict`) | Exact v4 weights | Exact v4 weights (`max_abs_diff = 0.0`) |

Under Option 2b, the 4 non-BS baseline pairs (`LB→EB`, `EB→LB`, `SLS→BS`, `EB→BS`) are scale-matched at `0.12` against Control's `0.1263` Jensen-adjusted `batch_mean` equivalent, while the 5 BS-outgoing terms (`BS→SLS: 0.20`, `BS→EB: 0.20`, `BS→SM: 0.12`, `BS→HLT: 0.12`, `BS→LB: 0.12`) sum to `0.76` and are safeguarded by `EB→BS: 0.12`, `SLS→BS: 0.12`, and the epoch-8 FP caps.

---

## 3. Predeclared `epoch 8 EMA` Pilot GO / NO-GO Gates

Both arms run to epoch 8 via explicit CLI flags **`--stop-after-epoch 8 --verify-hashes`** (mandatory because `ai/cnn_gru_train.py` does not read `pilot_epochs` or `verify_hashes` from JSON; `ema_start_epoch = 4` yields **900 step-level EMA updates** across epochs 4–8 with `ema_decay = 0.9901`) and are scored via a standalone 2-view horizontal-flip FP32 evaluator on `last.pt["ema_model"]` at matched **`epoch 8 EMA`** before spending CU on epochs 9–30.

### Primary Gain Gate (MUST PASS BOTH)
1. **`val_select` (`1,493` rows, `29` non-lab BS):** Treatment `bs_nonlab_f1` improves by `>= +0.03` over Control (or `>= +2` non-lab BS TP with non-decreasing BS precision).
2. **Fresh `eval-fresh-v4-2-supp.csv` (`342` strictly unseen rows, reported separately from `val_select`):**
   - **Non-decreasing recall on BOTH pooled `16` BS (`>= Control`) AND `6` `clean_zero_stamp` BS (`>= Control`; any drop on `clean_zero_stamp` vetoes GO).**
   - **Gain requirement:** Either strictly higher BS recall (`>= +1` TP) OR (if recall ties) mean BS margin gain `>= +0.25` over Control across the `16` fresh BS images (with `6` `clean_zero_stamp` and `10` `corner_id_stamp` reported separately).
   - **Fresh BS FP cap:** Treatment fresh BS false positives must not exceed `Control + 3` (`v4` baseline has `13` fresh BS FPs).

### Non-Regression Guardrails (Treatment vs Control at `epoch 8 EMA`)
- `healthy` non-lab recall (`val_select`): no drop `> 2.0 pp` vs Control (and `>= 0.82` floor).
- `not_tomato_leaf` raw recall: no drop `> 1.5 pp` on `val_select` AND no drop `> 2.0 pp` on fresh `240` KhetLeaf (`eval-fresh-v4-2-supp.csv`).
- `late_blight` (`n=91` overall `val_select`) & `leaf_mold` (`n=220` overall `val_select`) recall: no drop `> 2.0 pp` on overall `val_select` (non-lab sub-slices also logged), and no drop `> 2` images on fresh `leaf_mold` (`41`) or `late_blight` (`8`).
- `early_blight` false positives: Treatment EB-FP count on full `val_select` (`1,493` rows, with `fp_nonlab_eb` also logged) must not exceed `Control + 3`.

### Decision Rule & Intermediate Epoch-16 Check
- **GO (resume to epoch 16, then 30):** Primary Gain Gate passes AND all Non-Regression Guardrails pass. Because both `v4` and `v4.1` decayed in BS F1 after epoch 8, resuming past epoch 8 MUST include an intermediate **`epoch 16 EMA`** check (keeping the exact same absolute `--data` unpack path on Colab for `--resume` parity) before completing epochs 17–30.
- **NO-GO (stop at epoch 8):** Either BS fails to improve on `val_select`/fresh BS OR `clean_zero_stamp` recall drops OR any guardrail regresses beyond tolerance. Stop immediately and preserve remaining Colab CU.

---

## 4. Colab L4 Compute Budget & Lightweight Packaging

- **Zero 7 GB re-upload:** `17,743/17,743` rows of `train-val-calib-v4-2.csv`, `55/55` rows of `oos-stress-inat-spots.csv`, and `557/557` `bg_pool/` files match `g2-leaf-v4-1-data.zip` (`7,292,633,683` B, `sha256=5aee9a1f7db636837b18a0f34d672a335d2696605ecc3c17e2b5f8afe5181d6b`) already on Drive (`0` missing, `0` SHA-256 mismatch).
- **Phase C2 Deliverables:**
  - `package_v4_2_overlay.py`: verifies `g2-leaf-v4-1-data.zip` integrity, member SHA-256 parity (`17,743` + `55` rows), and `557` `bg_pool/` images, then builds and stages `g2-leaf-v4-2-overlay.zip` (`13` frozen `ai/` files + `registration-v4-2.json` + 3 v4.2 CSVs + `bundle-hashes.json`).
  - `eval_v4_2_pilot_gate.py`: standalone 2-view horizontal-flip FP32 evaluator + GO/NO-GO gate verdict generator for matched `epoch 8 EMA` / `epoch 16 EMA` checks (scores `val_select`, `eval-fresh-v4-2-supp.csv`, and dual `val_calib` + `oos_stress_55`).
  - `colab_cells_v4_2.py` & `g2-leaf-v4-2-pilot-colab.ipynb`: 3-cell stage-gated (`pilot_ep8` / `mid_ep16` / `full_ep30`) Colab L4 runner with fixed `/content/g2-leaf-v4-2-run/data` path, live-streamed `train.log`, Drive mirroring, and CUDA FP32 logit export (zero holdout cells or references).
- Per epoch: `5,760` samples / batch `32` = `180` steps/epoch at `384px` (`convnext_tiny` + axial BiGRU).
- Per 8-epoch pilot arm: `1,440` steps + `val_select` eval ≈ `2,224.689s` (historical v4 epochs 1–8) ≈ `1.48 CU` on Colab L4 at `2.4 CU/hr`.
- **Total Phase C2 pilot (Control + Treatment):** **`~3.0–3.2 CU`** (`2,224.689s × 2` arms @ `2.4 CU/hr` = `2.97 CU` train/val + setup, Drive mirror, and GPU FP32 logit export).
- Only if the `epoch 8 EMA` GO gate passes do we spend additional CU on the epoch-16 check and epochs 17–30.

---

## 5. Strict 7-Holdout Isolation & Dual Calibration Policy

- **Zero Holdout Leakage:** All `3,793` locked holdout images (`legacy=2,647`, `external=460`, `plantdisease=210`, `new_unseen_holdout=211`, `ylcv_clean_holdout=15`, `slif=21`, `test_rar=229` pinned in `holdout-reference-lock-v4-1.json`) are strictly untouched during Phase C1/C2 pilot selection and have `0` SHA-256 overlap with `train-val-calib-v4-2.csv`, `oos-stress-inat-spots.csv`, and `eval-fresh-v4-2-supp.csv`.
- **Dual Calibration Reference:** Because `55` iNat fungal-spot OOS images (`Septoria apiicola` `28` + `Pseudoperonospora cubensis` `27`) were moved from `val_calib` (`1,647 → 1,592`) into `oos-stress-inat-spots.csv`, all calibration comparisons report BOTH `original_1647` and `revised_1592` (`T`, `tau_neg`, `tau_cov`, `gap`) alongside `oos_stress_55` raw TP and rejection at both thresholds.
