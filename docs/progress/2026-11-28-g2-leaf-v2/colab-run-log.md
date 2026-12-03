# G2-Leaf v2 Colab Execution Log (`g2-leaf-v2-20261128`)

- **Run ID:** `g2-leaf-v2-20261128`
- **Google Account:** `vanhuynh.148382@gmail.com`
- **Drive Staging Folder:** `MyDrive/TomatoAI/g2-leaf-v2-20261128/` (Folder ID: `138hA4FA3F8dvSX6jj6iHX_AThL4O_Kl-`)
  - `bundle-hashes.json` (`2 KB` displayed, `1,884` B local)
  - `manifest-parts.json` (`6 KB` displayed, `6,562` B local)
  - `registration-v2.json` (`4 KB` displayed, `4,419` B local)
  - `g2-leaf-v2-code.zip` (`3,6 MB` displayed, `3,819,008` B local)
  - `g2-leaf-v2-holdout.zip` (`51,3 MB` displayed, `53,778,850` B local)
  - `g2-leaf-v2-data.zip` (`1,25 GB` displayed, `1,347,475,032` B local)
- **Colab Notebook:** `g2-leaf-v2-colab.ipynb` (URL: `https://colab.research.google.com/drive/13mmHK_CMXb1kt8T041lKu2Qe-SNAJ8fv`, 1 markdown + 4 code cells)
- **Starting Compute Units:** `75.82` đơn vị điện toán (Colab Pro)
- **Runtime GPU:** `NVIDIA L4` (23,659,151,360 B VRAM, 52.96 GB system RAM, 235.6 GiB free disk) — connected ~22:12 UTC+7

## Timeline
- 22:07 UTC+7: Uploaded all 6 staged files to `MyDrive/TomatoAI/g2-leaf-v2-20261128/` and uploaded `g2-leaf-v2-colab.ipynb` to Colab.
- 22:13 UTC+7: Cell 1 Preflight PASS (`G2_LEAF_V2_PREFLIGHT`, `run_nonce=8d08b92c24e2823f`, `NVIDIA L4`, `Pillow==13.0.0`, `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`).
- 22:14 UTC+7: Mounted Google Drive (`Mounted at /content/drive`).
- 22:15 UTC+7: Cell 2 Stage from Drive PASS (`ARCHIVE_READY` data `1,347,475,032` B & holdout `53,778,850` B; `UPLOAD_ALL_VERIFIED` code `3,819,008` B — zero fallback uploads). Starting Cell 3 Train & Freeze.
- 22:23 UTC+7: `G2_v2_base` Epoch 6/36 (`global_step=1348`, `train_loss=0.445878`, `best_epoch=5`, `best_s_select=0.806146`, `ema`). Compute remaining: `75.43` CU (`0.39` CU used in ~11 min).
- 22:32 UTC+7: `G2_v2_base` Epoch 13/36 (`global_step=2923`, `train_loss=0.251843`, `best_epoch=10`, `best_s_select=0.849515`, `raw`). Compute remaining: `75.24` CU.
- 22:40 UTC+7: `G2_v2_base` Epoch 19/36 (`global_step=4273`, `train_loss=0.205876`, `best_epoch=16`, `best_s_select=0.867619`, `ema`). Compute remaining: `74.85` CU (`0.97` CU spent).
- 22:49 UTC+7: `G2_v2_base` Epoch 25/36 (`global_step=5621`, `train_loss=0.173918`, `best_epoch=21`, `best_s_select=0.874567`, `raw`). Compute remaining: `74.46` CU (`1.36` CU spent).
- 22:57 UTC+7: `G2_v2_base` Epoch 32/36 (`global_step=7196`, `train_loss=0.163706`, `best_epoch=30`, `best_s_select=0.877903`, `ema`). Compute remaining: `74.26` CU (`1.56` CU spent).
- 23:05 UTC+7: `G2_v2_base` COMPLETE (`36/36` epochs, `best_epoch=35` / `raw`, `best_s_select=0.879649`, `CNN_GRU_CALIBRATED` `temperature=1.012395`, `threshold=0.96126`, `negative_rejection_rate=0.993421`, `guardrail_passed=false`); `G2_v2_full` Epoch 1/36 PASS (`global_step=225`, `train_loss=1.64639`, `ep_s_select=0.564477`). Compute remaining: `73.88` CU (`1.94` CU spent).
- 23:16 UTC+7: `G2_v2_full` Epoch 6/36 (`global_step=1349`, `train_loss=0.473385`, `best_epoch=5`, `best_s_select=0.824887`, `ema`). Compute remaining: `73.49` CU (`2.33` CU spent).
- 23:26 UTC+7: `G2_v2_full` Epoch 11/36 (`global_step=2474`, `train_loss=0.316565`, `best_epoch=8`, `best_s_select=0.859143`, `raw`). Compute remaining: `73.1` CU (`2.72` CU spent).
- 23:37 UTC+7: `G2_v2_full` Epoch 17/36 (`global_step=3824`, `train_loss=0.232696`, `best_epoch=17`, `best_s_select=0.867086`, `ema`). Compute remaining: `72.71` CU (`3.11` CU spent).
- 23:50 UTC+7: `G2_v2_full` Epoch 23/36 (`global_step=5173`, `train_loss=0.200006`, `best_epoch=17`, `best_s_select=0.867086`, `ema`). Compute remaining: `72.13` CU (`3.69` CU spent).
- 00:03 UTC+7: `G2_v2_full` Epoch 29/36 (`global_step=6523`, `train_loss=0.18213`, `best_epoch=25`, `best_s_select=0.874334`, `ema`). Compute remaining: `71.55` CU (`4.27` CU spent).
- 00:16 UTC+7: `G2_v2_full` COMPLETE (`36/36` epochs, `best_epoch=25` / `ema`, `best_s_select=0.874334`, `CNN_GRU_CALIBRATED` `temperature=0.951644`, `threshold=0.960853`, `negative_rejection_rate=0.994764`, `guardrail_passed=false`). Phase 1 frozen: `G2_LEAF_V2_PHASE1_FROZEN g2-leaf-v2-train-results.zip 333caf84981351cb26ab6d20ffce85cba960e786f1ade6b60cf7a9599859f2d2`. Compute remaining: `71.16` CU (`4.66` CU spent). Starting Cell 4 Holdout Eval.
- 00:19 UTC+7: Cell 4 Holdout Eval PASS (`G2_LEAF_V2_PHASE2_DONE g2-leaf-v2-test-results.zip d8425a41af0ee0fc487737f6c4dad5c4073bfd964283435919862cb1da9b4713`).
- 00:20 UTC+7: Disconnected and deleted L4 runtime. **Ending Compute Units:** `70.96` CU (**Total spent: `4.86` CU** out of `75.82` starting CU).
