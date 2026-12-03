"""Step 1 (val_select parity gate) and Step 2 (v4 vs v4.1 head-to-head on val_select).

Evaluates preserved v4 ep30 EMA and G2_v4_1_fresh384 ep30 EMA on v4.1 val_select
(1,493 rows) and the 1,433 shared val_select hashes using exact 384px 2-view
horizontal-flip FP32 inference matching ai/cnn_gru_train.py.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.cnn_gru_model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_cnn_gru_model,
    cnn_gru_eval_transform,
)
from ai.cnn_gru_train import _compute_val_select_metrics
from ai.dinov3_field import CLASSES

MANIFEST_V4 = ROOT / ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv"
MANIFEST_V4_1 = ROOT / ".scratch/g2-leaf-v4-1-20261201/manifests/train-val-calib-v4-1.csv"
DATA_ZIP_V4_1 = (
    ROOT
    / ".scratch/g2-leaf-v4-1-20261201/drive-staging/g2-leaf-v4-1-20261201/g2-leaf-v4-1-data.zip"
)
CKPT_V4 = ROOT / ".scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/last.pt"
CKPT_V4_1 = ROOT / ".scratch/g2-leaf-v4-1-20261201/hold-diag/last.pt"

CACHE_DIR = ROOT / ".scratch/g2-leaf-v4-1-20261201/hold-diag/cache"
CACHE_V4 = CACHE_DIR / "v4_ep30_ema_val_select_v4_1.npy"
CACHE_V4_1 = CACHE_DIR / "v4_1_ep30_ema_val_select_v4_1.npy"
OUT_JSON = (
    ROOT
    / "docs/progress/2026-12-01-g2-leaf-v4-1/hold-evidence/val-select-head-to-head-v4-vs-v4-1.json"
)

COLAB_EP30_EMA_S_SELECT = 0.6973703595454055
BS_CLASS = "bacterial_spot"
NEG_CLASS = "not_tomato_leaf"


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _load_val_select_rows(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] == "val_select"]


def _load_image_bytes(rel_path: str, zf: zipfile.ZipFile, znames: set[str]) -> bytes:
    disk_path = ROOT / rel_path
    if disk_path.is_file():
        return disk_path.read_bytes()
    for candidate in (rel_path, f"data/{rel_path}"):
        if candidate in znames:
            return zf.read(candidate)
    raise FileNotFoundError(f"val_select image not found on disk or zip: {rel_path}")


def _load_ema_model(ckpt_path: Path) -> tuple[torch.nn.Module, int, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    epoch = int(ckpt["epoch"])
    assert epoch == 30, f"Expected epoch 30 in {ckpt_path}, got {epoch}"
    run_cfg = ckpt["run"]
    size = int(run_cfg["size"])
    assert size == 384, f"Expected eval size 384 in {ckpt_path}, got {size}"
    model = build_cnn_gru_model(
        architecture=str(run_cfg["architecture"]),
        class_count=len(CLASSES),
        proj_dim=int(run_cfg["proj_dim"]),
        hidden_dim=int(run_cfg["hidden_dim"]),
        use_gru_head=bool(run_cfg.get("use_gru_head", True)),
        stochastic_depth_prob=float(run_cfg.get("stochastic_depth_prob", 0.1)),
        pretrained_weights=None,
    )
    model.load_state_dict(ckpt["ema_model"], strict=True)
    model.cpu().eval().requires_grad_(False)
    return model, size, run_cfg


def _collect_logits(
    ckpt_path: Path,
    rows: list[dict[str, str]],
    *,
    cache_path: Path,
    label: str,
    batch_size: int = 16,
) -> NDArray[np.float64]:
    row_order_hash = hashlib.sha256(
        "\n".join(f"{r['path']}:{r['sha256']}" for r in rows).encode("utf-8")
    ).hexdigest()
    expected_meta = {
        "checkpoint_path": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "manifest_sha256": _sha256_file(MANIFEST_V4_1),
        "val_select_row_sha256_order_hash": row_order_hash,
        "variant": "ema_model",
        "eval_size": 384,
        "tta": "2view_hflip_fp32",
        "shape": [len(rows), len(CLASSES)],
    }
    meta_path = cache_path.with_suffix(".meta.json")
    if cache_path.is_file() and meta_path.is_file():
        try:
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached_meta = {}
        if cached_meta == expected_meta:
            arr = np.load(cache_path)
            if arr.shape == (len(rows), len(CLASSES)):
                print(f"[{label}] loaded SHA-verified cached logits {arr.shape}", flush=True)
                return np.asarray(arr, dtype=np.float64)
        print(f"[{label}] cache metadata mismatch; recomputing...", flush=True)

    model, size, _ = _load_ema_model(ckpt_path)
    transform = cnn_gru_eval_transform(size, IMAGENET_MEAN, IMAGENET_STD)
    t0 = time.perf_counter()
    chunks: list[NDArray[np.float64]] = []
    n = len(rows)
    with zipfile.ZipFile(DATA_ZIP_V4_1, "r") as zf:
        znames = set(zf.namelist())
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                batch_rows = rows[start : start + batch_size]
                tensors: list[torch.Tensor] = []
                for row in batch_rows:
                    raw = _load_image_bytes(row["path"], zf, znames)
                    got_sha = hashlib.sha256(raw).hexdigest()
                    expected_sha = row["sha256"].strip().lower()
                    if expected_sha and got_sha != expected_sha:
                        raise ValueError(
                            f"SHA-256 mismatch for {row['path']}: {got_sha} != {expected_sha}"
                        )
                    with Image.open(io.BytesIO(raw)) as im:
                        im_rgb = ImageOps.exif_transpose(im).convert("RGB")
                        tensors.append(transform(im_rgb))
                x = torch.stack(tensors).to(dtype=torch.float32)
                logits = 0.5 * (model(x).float() + model(x.flip(-1)).float())
                chunks.append(logits.cpu().numpy().astype(np.float64))
                done = min(start + batch_size, n)
                if done == n or done % 256 < batch_size:
                    el = time.perf_counter() - t0
                    print(
                        f"[{label}] {done}/{n} ({done / max(el, 1e-6):.1f} img/s, {el:.1f}s)",
                        flush=True,
                    )

    out = np.concatenate(chunks, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, out)
    tmp_meta = meta_path.with_name(meta_path.name + ".pending")
    tmp_meta.write_text(json.dumps(expected_meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return out


def _softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _bs_rank_1indexed(row_logits: NDArray[np.float64], bs_idx: int) -> int:
    bs_val = float(row_logits[bs_idx])
    return int(1 + np.sum(row_logits > bs_val))


def _score_split(
    rows: list[dict[str, str]],
    logits: NDArray[np.float64],
) -> dict[str, Any]:
    pred_idxs = np.argmax(logits, axis=1)
    preds = [CLASSES[int(i)] for i in pred_idxs]
    metrics = _compute_val_select_metrics(
        rows,
        preds,
        classes=CLASSES,
        s_select_version="v3",
    )

    nonlab = [
        (r, p)
        for r, p in zip(rows, preds, strict=True)
        if r.get("domain") != "controlled" and r["class_id"] != NEG_CLASS
    ]
    bs_tp = sum(1 for r, p in nonlab if r["class_id"] == BS_CLASS and p == BS_CLASS)
    bs_fp = sum(1 for r, p in nonlab if r["class_id"] != BS_CLASS and p == BS_CLASS)
    bs_fn = sum(1 for r, p in nonlab if r["class_id"] == BS_CLASS and p != BS_CLASS)
    bs_sup = sum(1 for r, _ in nonlab if r["class_id"] == BS_CLASS)
    bs_pred_cnt = sum(1 for _, p in nonlab if p == BS_CLASS)
    assert bs_tp + bs_fn == bs_sup
    assert bs_tp + bs_fp == bs_pred_cnt

    # Per-source BS reconciliation + per-source macro-F1 breakdown
    by_source: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r, p in nonlab:
        by_source[str(r.get("source") or "")].append((r["class_id"], p))

    per_source_bs: dict[str, dict[str, Any]] = {}
    per_source_macro_f1: dict[str, dict[str, Any]] = {}
    for src in sorted(by_source):
        pairs = by_source[src]
        s_tp = sum(1 for gt, pr in pairs if gt == BS_CLASS and pr == BS_CLASS)
        s_fp = sum(1 for gt, pr in pairs if gt != BS_CLASS and pr == BS_CLASS)
        s_fn = sum(1 for gt, pr in pairs if gt == BS_CLASS and pr != BS_CLASS)
        s_sup = sum(1 for gt, _ in pairs if gt == BS_CLASS)
        s_pred = sum(1 for _, pr in pairs if pr == BS_CLASS)
        per_source_bs[src] = {
            "nonlab_tomato_rows": len(pairs),
            "support": s_sup,
            "pred_count": s_pred,
            "tp": s_tp,
            "fp": s_fp,
            "fn": s_fn,
            "recall": round(s_tp / s_sup, 6) if s_sup else None,
            "precision": round(s_tp / s_pred, 6) if s_pred else None,
        }

        present = sorted({gt for gt, _ in pairs})
        cls_f1: dict[str, float] = {}
        for cls_name in present:
            c_tp = sum(1 for gt, pr in pairs if gt == cls_name and pr == cls_name)
            c_sup = sum(1 for gt, _ in pairs if gt == cls_name)
            c_pred = sum(1 for _, pr in pairs if pr == cls_name)
            cls_f1[cls_name] = (
                float(2.0 * c_tp / (c_sup + c_pred)) if (c_sup + c_pred) > 0 else 0.0
            )
        src_f1 = sum(cls_f1.values()) / len(cls_f1) if cls_f1 else 0.0
        per_source_macro_f1[src] = {
            "row_count": len(pairs),
            "present_classes": present,
            "source_macro_f1": float(src_f1),
            "per_class_f1": cls_f1,
        }

    # Exact reconciliation assertions
    assert sum(v["tp"] for v in per_source_bs.values()) == bs_tp
    assert sum(v["fp"] for v in per_source_bs.values()) == bs_fp
    assert sum(v["fn"] for v in per_source_bs.values()) == bs_fn
    assert sum(v["support"] for v in per_source_bs.values()) == bs_sup
    assert sum(v["pred_count"] for v in per_source_bs.values()) == bs_pred_cnt
    recomputed_src_macro = (
        sum(v["source_macro_f1"] for v in per_source_macro_f1.values()) / len(per_source_macro_f1)
        if per_source_macro_f1
        else 0.0
    )
    assert abs(recomputed_src_macro - metrics["source_macro_f1_nonlab"]) < 1e-12

    return {
        "total_rows": len(rows),
        "nonlab_tomato_rows": len(nonlab),
        "metrics": metrics,
        "nonlab_bs_confusion": {
            "support": bs_sup,
            "pred_count": bs_pred_cnt,
            "tp": bs_tp,
            "fp": bs_fp,
            "fn": bs_fn,
            "precision": metrics["precision_nonlab_bs"],
            "recall": metrics["recall_nonlab_bs"],
            "f1": metrics["f1_nonlab_bs"],
        },
        "per_source_bs": per_source_bs,
        "per_source_macro_f1_nonlab": per_source_macro_f1,
    }


def _build_bs_case_tables(
    rows: list[dict[str, str]],
    v4_logits: NDArray[np.float64],
    v4_1_logits: NDArray[np.float64],
) -> dict[str, Any]:
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    bs_idx = class_to_idx[BS_CLASS]
    v4_probs = _softmax(v4_logits)
    v4_1_probs = _softmax(v4_1_logits)
    v4_preds = [CLASSES[int(i)] for i in np.argmax(v4_logits, axis=1)]
    v4_1_preds = [CLASSES[int(i)] for i in np.argmax(v4_1_logits, axis=1)]

    nonlab_bs_positives: list[dict[str, Any]] = []
    v4_1_bs_fps: list[dict[str, Any]] = []
    v4_bs_fps: list[dict[str, Any]] = []

    for idx, r in enumerate(rows):
        if r.get("domain") == "controlled" or r["class_id"] == NEG_CLASS:
            continue
        gt = r["class_id"]
        gt_idx = class_to_idx[gt]
        v4_p = v4_preds[idx]
        v4_1_p = v4_1_preds[idx]
        v4_row = v4_logits[idx]
        v4_1_row = v4_1_logits[idx]

        if gt == BS_CLASS:
            nonlab_bs_positives.append(
                {
                    "path": r["path"],
                    "sha256": r["sha256"],
                    "source": str(r.get("source") or ""),
                    "group_id": str(r.get("group") or ""),
                    "split_block": str(r.get("split_block") or ""),
                    "true_label": gt,
                    "v4_pred": v4_p,
                    "v4_1_pred": v4_1_p,
                    "v4_bs_rank": _bs_rank_1indexed(v4_row, bs_idx),
                    "v4_1_bs_rank": _bs_rank_1indexed(v4_1_row, bs_idx),
                    "v4_bs_prob": round(float(v4_probs[idx, bs_idx]), 6),
                    "v4_1_bs_prob": round(float(v4_1_probs[idx, bs_idx]), 6),
                    "v4_margin_vs_win": round(float(v4_row[bs_idx] - np.max(v4_row)), 6),
                    "v4_1_margin_vs_win": round(float(v4_1_row[bs_idx] - np.max(v4_1_row)), 6),
                }
            )
        else:
            if v4_1_p == BS_CLASS:
                v4_1_bs_fps.append(
                    {
                        "path": r["path"],
                        "sha256": r["sha256"],
                        "source": str(r.get("source") or ""),
                        "group_id": str(r.get("group") or ""),
                        "true_class": gt,
                        "predicted_class": v4_1_p,
                        "bs_prob": round(float(v4_1_probs[idx, bs_idx]), 6),
                        "margin_vs_true": round(float(v4_1_row[bs_idx] - v4_1_row[gt_idx]), 6),
                    }
                )
            if v4_p == BS_CLASS:
                v4_bs_fps.append(
                    {
                        "path": r["path"],
                        "sha256": r["sha256"],
                        "source": str(r.get("source") or ""),
                        "group_id": str(r.get("group") or ""),
                        "true_class": gt,
                        "predicted_class": v4_p,
                        "bs_prob": round(float(v4_probs[idx, bs_idx]), 6),
                        "margin_vs_true": round(float(v4_row[bs_idx] - v4_row[gt_idx]), 6),
                    }
                )

    assert len(nonlab_bs_positives) == 29, f"Expected 29 BS positives, got {len(nonlab_bs_positives)}"
    return {
        "nonlab_bs_positives_29": nonlab_bs_positives,
        "v4_1_nonlab_bs_false_positives": v4_1_bs_fps,
        "v4_nonlab_bs_false_positives": v4_bs_fps,
    }


def _delta_dict(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    keys = (
        "s_select",
        "source_macro_f1_nonlab",
        "nonlab_class_macro_f1",
        "tomato_macro_f1",
        "recall_nonlab_healthy",
        "precision_nonlab_bs",
        "recall_nonlab_bs",
        "f1_nonlab_bs",
        "precision_nonlab_eb",
        "recall_nonlab_eb",
        "f1_nonlab_eb",
        "recall_negative",
    )
    return {k: round(float(b[k]) - float(a[k]), 6) for k in keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("v4-only", "full"), required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(6)
    v4_1_rows = _load_val_select_rows(MANIFEST_V4_1)
    assert len(v4_1_rows) == 1493, f"Expected 1493 v4.1 val_select rows, got {len(v4_1_rows)}"

    v4_logits = _collect_logits(
        CKPT_V4,
        v4_1_rows,
        cache_path=CACHE_V4,
        label="v4_ep30_ema",
        batch_size=args.batch_size,
    )
    v4_all = _score_split(v4_1_rows, v4_logits)

    if args.mode == "v4-only":
        print(
            json.dumps(
                {
                    "mode": "v4-only",
                    "v4_on_v4_1_1493": {
                        "s_select": v4_all["metrics"]["s_select"],
                        "source_macro_f1_nonlab": v4_all["metrics"]["source_macro_f1_nonlab"],
                        "nonlab_bs_confusion": v4_all["nonlab_bs_confusion"],
                    },
                },
                indent=2,
            ),
            flush=True,
        )
        return

    if not CKPT_V4_1.is_file():
        raise FileNotFoundError(f"v4.1 checkpoint not found: {CKPT_V4_1}")

    v4_1_logits = _collect_logits(
        CKPT_V4_1,
        v4_1_rows,
        cache_path=CACHE_V4_1,
        label="v4_1_ep30_ema",
        batch_size=args.batch_size,
    )
    v4_1_all = _score_split(v4_1_rows, v4_1_logits)

    # Step 1 GO GATE check
    bs = v4_1_all["nonlab_bs_confusion"]
    s_select = float(v4_1_all["metrics"]["s_select"])
    s_diff = abs(s_select - COLAB_EP30_EMA_S_SELECT)
    gate_ok = (
        bs["tp"] == 2
        and bs["fp"] == 23
        and bs["fn"] == 27
        and s_diff <= 1e-4
    )
    gate_info = {
        "passed": gate_ok,
        "expected": {
            "bs_tp": 2,
            "bs_fp": 23,
            "bs_fn": 27,
            "s_select": COLAB_EP30_EMA_S_SELECT,
            "tolerance": 1e-4,
        },
        "observed": {
            "bs_tp": bs["tp"],
            "bs_fp": bs["fp"],
            "bs_fn": bs["fn"],
            "f1_nonlab_bs": bs["f1"],
            "s_select": s_select,
            "abs_diff_s_select": s_diff,
        },
    }
    if not gate_ok:
        print(f"GATE_FAIL: {json.dumps(gate_info)}", flush=True)
        sys.exit(2)
    print(
        f"GATE_PASS: BS {bs['tp']} TP / {bs['fp']} FP / {bs['fn']} FN, "
        f"f1_nonlab_bs={bs['f1']:.6f}, s_select={s_select:.6f} (diff={s_diff:.2e})",
        flush=True,
    )

    # Step 2: Shared 1,433 val_select hashes (inner join on sha256)
    v4_manifest_rows = _load_val_select_rows(MANIFEST_V4)
    v4_sha_set = {r["sha256"].strip().lower() for r in v4_manifest_rows}
    shared_idxs = [
        i for i, r in enumerate(v4_1_rows) if r["sha256"].strip().lower() in v4_sha_set
    ]
    assert len(shared_idxs) == 1433, f"Expected 1433 shared val_select rows, got {len(shared_idxs)}"
    shared_rows = [v4_1_rows[i] for i in shared_idxs]
    v4_shared = _score_split(shared_rows, v4_logits[shared_idxs])
    v4_1_shared = _score_split(shared_rows, v4_1_logits[shared_idxs])

    case_tables = _build_bs_case_tables(v4_1_rows, v4_logits, v4_1_logits)
    assert len(case_tables["v4_1_nonlab_bs_false_positives"]) == bs["fp"]
    assert len(case_tables["v4_nonlab_bs_false_positives"]) == v4_all["nonlab_bs_confusion"]["fp"]

    # Per-source delta helper for source_macro_f1_nonlab
    def _source_f1_deltas(a_split: dict[str, Any], b_split: dict[str, Any]) -> dict[str, Any]:
        srcs = sorted(
            set(a_split["per_source_macro_f1_nonlab"]) | set(b_split["per_source_macro_f1_nonlab"])
        )
        out: dict[str, Any] = {}
        for s in srcs:
            va = a_split["per_source_macro_f1_nonlab"][s]["source_macro_f1"]
            vb = b_split["per_source_macro_f1_nonlab"][s]["source_macro_f1"]
            out[s] = {
                "row_count": b_split["per_source_macro_f1_nonlab"][s]["row_count"],
                "v4": round(va, 6),
                "v4_1": round(vb, 6),
                "delta_v4_1_minus_v4": round(vb - va, 6),
            }
        return out

    report = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "eval_protocol": {
            "size": 384,
            "tta": "2view_hflip_fp32",
            "variant": "ema_model",
            "s_select_version": "v3",
            "classes": list(CLASSES),
        },
        "checkpoints": {
            "v4_ep30_ema": {
                "path": str(CKPT_V4.relative_to(ROOT)).replace("\\", "/"),
                "sha256": _sha256_file(CKPT_V4),
            },
            "v4_1_ep30_ema": {
                "path": str(CKPT_V4_1.relative_to(ROOT)).replace("\\", "/"),
                "sha256": _sha256_file(CKPT_V4_1),
            },
        },
        "step1_parity_gate": gate_info,
        "splits": {
            "v4_1_val_select_1493": {
                "row_count": len(v4_1_rows),
                "nonlab_tomato_rows": v4_1_all["nonlab_tomato_rows"],
                "v4_ep30_ema": v4_all,
                "v4_1_ep30_ema": v4_1_all,
                "delta_v4_1_minus_v4": _delta_dict(v4_all["metrics"], v4_1_all["metrics"]),
                "per_source_macro_f1_comparison": _source_f1_deltas(v4_all, v4_1_all),
            },
            "shared_val_select_1433": {
                "row_count": len(shared_rows),
                "nonlab_tomato_rows": v4_1_shared["nonlab_tomato_rows"],
                "v4_ep30_ema": v4_shared,
                "v4_1_ep30_ema": v4_1_shared,
                "delta_v4_1_minus_v4": _delta_dict(v4_shared["metrics"], v4_1_shared["metrics"]),
                "per_source_macro_f1_comparison": _source_f1_deltas(v4_shared, v4_1_shared),
            },
        },
        "bs_per_source_recall_summary_1493": {
            src: {
                "support": v4_1_all["per_source_bs"][src]["support"],
                "v4_tp": v4_all["per_source_bs"][src]["tp"],
                "v4_recall": v4_all["per_source_bs"][src]["recall"],
                "v4_1_tp": v4_1_all["per_source_bs"][src]["tp"],
                "v4_1_recall": v4_1_all["per_source_bs"][src]["recall"],
            }
            for src in ("agmmu_v1_extension", "us_extension_bs_galleries", "plantdoc")
        },
        **case_tables,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
