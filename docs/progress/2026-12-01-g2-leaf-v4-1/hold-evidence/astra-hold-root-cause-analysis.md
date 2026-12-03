<!-- Verified Codex CLI Review Header
Model: gpt-6.2-astra
Reasoning effort: high
Service tier: default (non-Fast)
Sandbox: read-only
Session ID: 01a2371f-b52e-7692-bf0d-f973804bbd3a
-->

**Keep `HOLD`. Download the epoch-30 `last.pt` and run one local exploratory diagnostic before changing v4.2.** The selection decision reproduces exactly. Epoch-30 EMA found **2 of 29** true non-lab bacterial spot (BS) cases and called **23 other tomato leaves** BS. That establishes a recognition failure on `val_select`. The aggregate cannot identify which sources supplied the two successes or predict performance on Taiwan, UAE, SLIF, or `test_rar`. [Epoch-30 history](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/hold-evidence/history.json:1741) · [HOLD record](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/hold-evidence/selection-hold.json:2)

## 1. Why BS failed

**One correction changes the cooldown interpretation.** Across 30 raw and 27 EMA evaluations, the all-run BS F1 peak was **0.28125 at epoch 8 raw**. Epoch 5’s **0.18462** was the **EMA-only** peak. Even the strongest raw checkpoint missed 20 of 29 BS cases. Removing the cooldown restriction would have yielded zero qualifying checkpoints. [Epoch 5](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/hold-evidence/history.json:191) · [Epoch 8](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/hold-evidence/history.json:377)

| v4.1 checkpoint | True BS | Predicted BS | TP | FP | FN | BS F1 |
|---|---:|---:|---:|---:|---:|---:|
| Epoch 8 raw, all-run peak | 29 | 35 | 9 | 26 | 20 | 0.28125 |
| Epoch 26 EMA, cooldown peak | 29 | 28 | 4 | 24 | 25 | 0.14035 |
| Epoch 30 EMA, diagnostic checkpoint | 29 | 25 | 2 | 23 | 27 | 0.07407 |

At epoch 30 the model made almost as many BS calls as there were BS cases, but only two calls landed on the right images. Even eliminating all 23 false positives while retaining those two hits would give F1 **0.129**. Improving precision alone cannot recover the 0.55 floor. [Epoch 26](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/hold-evidence/history.json:1493) · [BS metric implementation](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:1193)

### Data and split

The strongest evidenced explanation is the mismatch between **which sources taught BS** and **which sources tested it**. Counts below come from the actual manifest. The expected draws come from rerunning the project sampler on both manifests.

| v4.1 train BS domain | Sources and image counts | Images | Expected BS draws/epoch, v4 → v4.1 |
|---|---|---:|---:|
| Controlled | `hossain_v1` 376, `plantvillage` 314, `plantseg_v7` 2 | 692 | 292.43 → 100.86 |
| Field | `plantcity` 399, `tomatoyolo12_crops` 123, `imtiaz` 5 | 527 | 187.07 → 267.84 |
| Greenhouse | `scidb_multimodal_tomato_2026` 230 | 230 | 103.50 → 214.30 |
| Web, sampled as `other` | `plantdoc` 38 | 38 | 57.00 → 57.00 |
| **Total** | **8 sources** | **1,487** | **640.00 → 640.00** |

The entire increase from **1,364 to 1,487 train BS images** came from 123 Roboflow crops. The manifest assigns all 123 to one `train_cohort` group. There were **zero iNaturalist BS training rows and zero BS training rows from either extension source**. iNaturalist additions for EB, Septoria, and negatives cannot be counted as BS exposure. [Manifest, Roboflow cohort](C:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-20261201/manifests/train-val-calib-v4-1.csv:18367) · [Class/domain/source audit](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/split-lock-v4-1-report.json:599)

On `val_select`, 55 controlled PlantVillage BS images sit outside the non-lab metric. Of the 29 that count, **21 came from eight AgMMU Ask Extension FAQ groups**, **four from one US extension gallery group**, and **four from PlantDoc**. Thus **25/29** positives came from BS sources absent in training. The 29 images also represent fewer than 29 independent acquisition groups. The registration explicitly calls this split `exploratory_29_clean` and sets `promotion_eligible: false`. [FAQ and gallery rows](C:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-20261201/manifests/train-val-calib-v4-1.csv:17536) · [Registered source counts](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/registration-v4-1.json:42)

**AgMMU dominance explains why the score may travel poorly. It cannot explain away all 27 misses.** Even if both successes were outside AgMMU, the model still missed at least **6/8** non-AgMMU images. Conversely, even if both were AgMMU, it missed at least **19/21** FAQ images. Source-level predictions are needed to distinguish PlantDoc failure from gallery failure.

Bapari removal changed the measuring instrument. V4 had **21 Bapari + 4 PlantDoc** non-lab selection positives. Project visual QA documented substantial ambiguity among the 21 Bapari labels. V4.1 removed those 21 and five Bapari calibration positives. There were **zero Bapari BS train rows in either version**. The removal changed selection and calibration evidence, not BS training exposure. Only seven non-lab calibration BS positives remain, all PlantDoc. [V4 label audit](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/wave1-v4-error-audit.md:134) · [Removal count](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/split-lock-v4-1-report.json:390) · [Calibration composition](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/registration-v4-1.json:36)

### Sampler, loss, and cooldown

- **The sampler delivered the intended increase in non-lab BS exposure.** Recomputing its audit reproduced the saved audit exactly. Non-lab BS rose from **347.57/640 to 539.14/640 expected draws**. With registered domain targets of 58% field, 12% greenhouse, 22% controlled, and 8% other, the effective BS shares were **41.85%, 33.48%, 15.76%, and 8.91%** respectively. PlantCity and Roboflow each received 129.92 field draws, while IMTIAZ received eight. The BS greenhouse and controlled maxima were 36% and 30%. The 35% source cap operates within a multi-source domain, permits redistribution, and can relax when capacity is exhausted. It does not guarantee source diversity. The remaining problem is visible in the allocations: three sources account for **474.14/640** expected BS draws, and neither extension source appears. These are expected draws under sampling with replacement. [Registered caps and shares](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/registration-v4-1.json:1372) · [Sampler redistribution](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:784) · [Recomputed audit reference](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/split-lock-v4-1-report.json:521)
- **The hard-pair loss was active.** `hard_pair_weight=0.0` coexists with explicit per-pair weights. On true BS rows, the loss penalizes Septoria probability at **0.10**, EB at **0.08**, and spider mites at **0.08**. Reverse EB→BS and Septoria→BS penalties also apply. V4.1 sums the directed penalties and divides by the full batch size. V4 used `0.08` times the mean over concatenated matching terms, so the coefficients are not directly comparable. The loss does not specifically penalize BS→healthy or BS→late blight beyond cross-entropy. Both errors occurred in v4. Whether either dominates v4.1 remains unknown. [Registered pair order and weights](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/registration-v4-1.json:1417) · [Loss arithmetic](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:948)
- **Background compositing had limited reach.** The BS probability of **0.35** applies to an *attempt* on eligible controlled images before cooldown. With 100.86 expected controlled BS draws, that gives roughly **35 attempts per main-training epoch** before mask failures. It does not apply to the 123 field crops. The logged swap counts aggregate all classes. Cross-domain MixStyle used `p=0.35`, `alpha=0.12`. Cooldown disabled MixStyle, compositing, and CutMix, and reduced smoothing from 0.04 to 0.01. BS was already weak at epoch 24 EMA (**0.1091**), briefly recovered to **0.1404** at epoch 26, then fell to **0.0741** at epoch 30. The history supports late deterioration. It cannot assign that deterioration to one of several simultaneous recipe changes. [Augmentation registration](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/registration-v4-1.json:1355) · [Compositing eligibility](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:2184) · [Cooldown switch](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:3385)

### Metric and selection code

**I found no arithmetic, label-order, or selection bug explaining the HOLD.** The local trainer and registration were byte-identical to their copies inside the v4.1 code ZIP. Validation uses an unshuffled loader, averages original and horizontal-flip logits in FP32, and takes the class-order argmax. BS F1 uses all **873 non-controlled, ground-truth tomato rows** as its evaluation population. It includes BS predictions on other tomato classes as false positives. Controlled rows and ground-truth negatives are excluded by definition. Calibration and rejection thresholds never enter this calculation. [Loader](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:3293) · [TTA](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:1325) · [Metric mask and denominator](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:1177) · [Raw and EMA evaluation](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:3537)

I replayed the saved cooldown metrics through the project’s `selection_key`. **0/12 passed.** All 12 passed support, healthy recall, and negative recall. All 12 failed BS F1. EB was log-only. The pilot’s 4,114.84 MiB and 4.9511 projected CU were an epoch-3 resource check. The saved HOLD was the expected epoch-30 model-selection result. [Thresholds](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/registration-v4-1.json:1463) · [Ranker](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:1133) · [Checkpoint eligibility](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:3579) · [Pilot evidence](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/hold-evidence/pilot-stop-gate.json:6)

## 2. V4 versus v4.1 on `val_select`

Epoch-30 EMA matches checkpoint age and variant. Each column uses that run’s registered split.

| Metric | v4 | v4.1 | Change |
|---|---:|---:|---:|
| `s_select` | 0.71730 | 0.69737 | −0.01993 |
| `nonlab_class_macro_f1` | 0.58390 | 0.60847 | +0.02458 |
| `f1_nonlab_bs` | 0.00000 | 0.07407 | +0.07407 |
| `f1_nonlab_eb` | 0.65846 | 0.68263 | +0.02417 |
| `recall_nonlab_healthy` | 0.97872 | 0.97021 | −0.00851 |
| `recall_negative` | 0.96571 | 0.96000 | −0.00571 |

V4 history did not log EB F1. I reconstructed it from the preserved epoch-30 EMA non-lab confusion matrix using the trainer’s population rule: **107 TP, 63 FP, 48 FN**. That gives `214/325 = 0.65846`. V4.1 logged **114 TP, 50 FP, 56 FN**. EB support changed from 155 to 170. [V4 epoch 30](C:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/history.json:1040) · [V4 non-lab confusion matrix](C:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/val_select_pair_confusion.json:243) · [V4.1 epoch 30](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/hold-evidence/history.json:1741)

**The registered results are mixed.** V4.1 improved class-macro, EB, and BS F1. It regressed on `s_select`, healthy recall, and negative recall. The main arithmetic driver of the lower `s_select` was **source-macro F1 falling from 0.79006 to 0.68235**. At its 30% weight, that cost **0.03231** score points before the other components. The best all-run `s_select` also fell, **0.72310 → 0.70691**, as did the best cooldown score, **0.71730 → 0.70668**. [Score formula](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:1293) · [V4.1 all-run score peak](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/hold-evidence/history.json:1245)

A hash join found **1,433 shared selection images**, with identical class, domain, and source metadata. V4 had 1,506 selection rows and v4.1 had 1,493. The 73 removed rows were 21 Bapari BS and 52 Bapari yellow leaf curl. The 60 additions included 25 extension BS and 15 iNaturalist EB. Only **four non-lab BS positives** were common. Consequently, the table establishes how each run scored on its own protocol. The effect of changing the model requires scoring both checkpoints on identical images. [V4 manifest](C:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv:1) · [V4.1 manifest](C:/Users/admin/code/DoAnCN_CaChua/.scratch/g2-leaf-v4-1-20261201/manifests/train-val-calib-v4-1.csv:1)

## 3. What would the local benchmark settle?

V4 supplies a useful precedent. Its epoch-30 EMA scored **0/25** on selection BS and still recognized some BS on three external sources. Its performance was weak across all four external BS slices, with different dominant errors. That makes broader weakness in v4.1 a serious hypothesis. It also shows why extrapolating an external score from 2/29 would be unsound.

| Locked slice | V4 epoch-30 EMA raw correct | V4.1 registered target |
|---|---:|---:|
| `test_rar`, tag-L BS | 4/19 | ≥9/19 |
| External Taiwan BS | 27/110 | ≥50/110 |
| UAE BS | 26/96, including 36 BS→spider mites | ≥44/96 and ≤15 BS→spider mites |
| SLIF BS | 0/21, including 13 BS→EB and 7 BS→LB | ≥8/21 |
| PlantDisease late blight | 52/91 | ≥53/91 |

PlantDisease LB measures a different class. It can improve even if BS fails everywhere. The `test_rar` overall score can also hide a BS failure: v4 got **121/173** tag-L images correct while finding only **4/19** BS. Report both. [V4 test_rar](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json:520) · [SLIF](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json:669) · [UAE](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json:864) · [Taiwan](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json:1112) · [PlantDisease](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json:122) · [Registered targets](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/registration-v4-1.json:1222)

## 4. Ranked next steps

1. **Verify the checkpoint before spending time on seven holdouts.** Download `last.pt`, record its final SHA-256, and confirm epoch 30, registered classes, manifest hash, and `ema_model`. The SHA in `pilot-stop-gate.json` belongs to **epoch 3**. Freeze epoch-30 EMA as the primary comparison. Replay the 1,493-row selection split with the registered 384-pixel, two-view FP32 evaluation. **Go** when BS reproduces **2 TP, 23 FP, 27 FN** and `s_select ≈ 0.69737`. **Stop** on disagreement and reconcile checkpoint, row order, class mapping, preprocessing, or numerical parity. [Checkpoint fields](C:/Users/admin/code/DoAnCN_CaChua/ai/cnn_gru_train.py:3631) · [Pilot hash and epoch](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/hold-evidence/pilot-stop-gate.json:5)
2. **Run both epoch-30 EMAs on the same v4.1 selection images.** For each of the 29 positives, retain source, FAQ/group, true label, predicted class, BS rank, and margin against the winning class. For each of the 23 false positives, retain its true class and source. Report recall as **x/21, x/4, x/4**. Compute precision using every eligible tomato row, since positive-only galleries cannot measure precision against other diseases. Also score both models on the 1,433 shared hashes. **Go** when the per-source counts reconcile to the global confusion totals. This directly tests whether v4.1 helped on new extension images and where it lost source-macro F1.
3. **Run the locked 5+2 once, locally, as exploratory evidence.** Use legacy, external, PlantDisease, new-unseen/UAE, and YLCV-clean, plus local `test_rar` and SLIF. Preserve raw confusion separately from calibrated acceptance. For acceptance comparisons, match calibration procedures: the preserved v4 diagnostic used a different threshold from the trainer production path (**0.75064 vs 0.61561**). If the four BS slices meet their registered targets despite 2/29 selection recall, prioritize selection-source coverage. If the model misses most targets and repeatedly confuses BS with the same classes, prioritize broader BS recognition. If outcomes split by source, report that split. Keep Cell 4 skipped and the run on HOLD under every outcome. [Holdout registration](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/registration-v4-1.json:62) · [Calibration comparison](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/v4-ep30-production-calib-baseline.json:153) · [Cell 4 lock](C:/Users/admin/code/DoAnCN_CaChua/docs/progress/2026-12-01-g2-leaf-v4-1/colab_cells_v4_1.py:1154)
4. **Choose one v4.2 intervention from the observed errors.** If failure follows acquisition source, first test independently sourced, expert-reviewed BS training images resembling the failed conditions. Keep FAQ/session groups intact and reserve a fresh source-disjoint development slice. If a particular confusion persists across sources, test one directed loss change against the unchanged recipe, using the same data, seed, and evaluation. **Go** only if the intervention improves BS precision and recall on that development slice while retaining the registered healthy and negative floors. Keep the seven inspected holdouts out of recipe selection.

This was a read-only analysis. I verified both histories, manifest counts and overlap, the sampler audit, metric arithmetic, and the `0/12` selection result. I did not download or run the v4.1 checkpoint. Its per-source predictions and seven holdout results remain unmeasured.