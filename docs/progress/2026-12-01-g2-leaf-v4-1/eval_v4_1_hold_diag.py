"""One-shot local exploratory 5+2 holdout diagnostic benchmark for G2_v4_1_fresh384 ep30 EMA.

Strictly exploratory (keeps HOLD); never touches ai/artifacts/ or immutable baselines.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.calibration import (
    acceptance_mask,
    fit_temperature,
    select_negative_rejection_threshold,
    select_weighted_coverage_threshold,
)
from ai.cnn_gru_model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_cnn_gru_model,
    cnn_gru_eval_transform,
)
from ai.cnn_gru_train import calibrate_and_export
from ai.dinov3_field import CLASSES
from ai.dinov3_inference import prediction_from_logits, scaled_probabilities

THIS_DIR = Path(__file__).resolve().parent
EXPERIMENT_ID = "G2_v4_1_fresh384"
SCRATCH_V4_1 = ROOT / ".scratch/g2-leaf-v4-1-20261201"
HOLD_DIAG_DIR = SCRATCH_V4_1 / "hold-diag"
CACHE_DIR = HOLD_DIAG_DIR / "cache"
TMP_EXTRACT_DIR = HOLD_DIAG_DIR / "tmp_extract"
LAST_PT = HOLD_DIAG_DIR / "last.pt"

REG_PATH = THIS_DIR / "registration-v4-1.json"
MANIFEST_V4_1 = SCRATCH_V4_1 / "manifests/train-val-calib-v4-1.csv"
DATA_ZIP = SCRATCH_V4_1 / "drive-staging/g2-leaf-v4-1-20261201/g2-leaf-v4-1-data.zip"
HOLDOUT_ZIP = SCRATCH_V4_1 / "drive-staging/g2-leaf-v4-1-20261201/g2-leaf-v4-1-holdout.zip"
SLIF_DIR = ROOT / "infra/derived/dinov2-next-test-v1"
SLIF_CSV = SLIF_DIR / "slif-bacterial-photo-intake.csv"
RAR_TAGS_CSV = ROOT / "docs/progress/2026-11-26-g2-leaf-webtest/g2_preds_tagged.csv"
OUT_BENCH_JSON = THIS_DIR / "hold-evidence/diag-ep30-ema-benchmark-v4-1.json"

IMMUTABLE_PINS: dict[str, tuple[Path, str]] = {
    "test_rar": (
        Path(r"C:\Users\admin\Downloads\test.rar"),
        "fe86e9ef230ec3842d47d4fc6cb9e757fa50c5a2737365614310f2e40e2086e2",
    ),
    "g2_review_gate": (
        ROOT / "docs/verification/2026-11-28-g2-review-gate.json",
        "17f42609f8ef6c6fd192e981a5546d3493f2c278f3f345f5e60e1279b0430da7",
    ),
    "production_g2_v1_weights": (
        ROOT / "ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru/model.safetensors",
        "85e0450a49a95f77e640a9e1ff63d8d9dc4befb5fe8bcd8674caa16d316a1a9e",
    ),
}
COLAB_HOLDOUTS = ("legacy", "external", "plantdisease", "new_unseen_holdout", "ylcv_clean_holdout")
TOMATO_CLASSES = [c for c in CLASSES if c != "not_tomato_leaf"]
RAR_FOLDER_ALIAS = {"yellow_leaf_curl_virus": "yellow_leaf_curl"}
UNRAR_CANDIDATES = (
    Path(r"C:\Program Files\WinRAR\UnRAR.exe"),
    Path(r"C:\Program Files\WinRAR\Rar.exe"),
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure_test_rar_extracted() -> Path:
    dest = TMP_EXTRACT_DIR / "test_rar"
    rar_test_dir = dest / "test"
    if rar_test_dir.is_dir():
        existing = sum(1 for p in rar_test_dir.rglob("*") if p.is_file())
        if existing == 229:
            return rar_test_dir
    dest.mkdir(parents=True, exist_ok=True)
    unrar = next((p for p in UNRAR_CANDIDATES if p.is_file()), None)
    if unrar is None:
        raise FileNotFoundError("UnRAR.exe not found in C:\\Program Files\\WinRAR")
    subprocess.run(
        [str(unrar), "x", "-o+", "-inul", str(IMMUTABLE_PINS["test_rar"][0]), str(dest) + "\\"],
        check=True,
    )
    if not rar_test_dir.is_dir():
        raise FileNotFoundError(f"Expected extracted folder {rar_test_dir}")
    return rar_test_dir


def verify_pins_and_datasets(reg: dict[str, Any]) -> dict[str, Any]:
    pins: dict[str, str] = {}
    for name, (path, expected) in IMMUTABLE_PINS.items():
        got = sha256_file(path)
        if got != expected:
            raise ValueError(f"Immutable SHA mismatch for {name}: {got} != {expected}")
        pins[name] = got

    inputs_sha = reg["inputs_sha256"]
    checked_inputs = {
        "train_val_calib_v4_1_csv": MANIFEST_V4_1,
        "g2_leaf_v4_1_data_zip": DATA_ZIP,
        "g2_leaf_v4_1_holdout_zip": HOLDOUT_ZIP,
        "slif_manifest_csv": SLIF_CSV,
        "test_rar_tags_csv": RAR_TAGS_CSV,
    }
    for key, path in checked_inputs.items():
        got = sha256_file(path)
        if got != inputs_sha[key]:
            raise ValueError(f"Input SHA mismatch for {key}: {got} != {inputs_sha[key]}")
        pins[key] = got

    # Verify val_calib manifest rows & presence in data zip
    manifest_rows = list(csv.DictReader(MANIFEST_V4_1.open(encoding="utf-8", newline="")))
    val_calib_rows = [r for r in manifest_rows if r["split"] == "val_calib"]
    exp_vc = int(reg["counts"]["val_calib"])
    if len(val_calib_rows) != exp_vc:
        raise ValueError(f"val_calib count mismatch: {len(val_calib_rows)} != {exp_vc}")
    with zipfile.ZipFile(DATA_ZIP, "r") as zf:
        dnames = set(zf.namelist())
        missing_vc = [r["path"] for r in val_calib_rows if r["path"] not in dnames]
        if missing_vc:
            raise FileNotFoundError(f"Missing {len(missing_vc)} val_calib files in data zip")

    # Verify 5 Colab holdouts in holdout zip
    holdout_counts: dict[str, int] = {}
    with zipfile.ZipFile(HOLDOUT_ZIP, "r") as zf:
        hnames = set(zf.namelist())
        for ds in COLAB_HOLDOUTS:
            rows = list(csv.DictReader(zf.read(f"{ds}/test.csv").decode("utf-8").splitlines()))
            exp_n = int(reg["holdout_counts"][ds])
            if len(rows) != exp_n:
                raise ValueError(f"{ds} count mismatch: {len(rows)} != {exp_n}")
            missing = [r["path"] for r in rows if f"{ds}/{r['path']}" not in hnames]
            if missing:
                raise FileNotFoundError(f"Missing {len(missing)} files for {ds} in holdout zip")
            holdout_counts[ds] = len(rows)

    # Verify SLIF 21 rows
    slif_rows = list(csv.DictReader(SLIF_CSV.open(encoding="utf-8", newline="")))
    if len(slif_rows) != 21:
        raise ValueError(f"SLIF row count mismatch: {len(slif_rows)} != 21")
    missing_slif = [r["path"] for r in slif_rows if not (SLIF_DIR / r["path"]).is_file()]
    if missing_slif:
        raise FileNotFoundError(f"Missing {len(missing_slif)} SLIF image files")
    holdout_counts["slif"] = len(slif_rows)

    # Verify test_rar 229 rows & extracted members
    tagged_rows = list(csv.DictReader(RAR_TAGS_CSV.open(encoding="utf-8", newline="")))
    if len(tagged_rows) != 229:
        raise ValueError(f"g2_preds_tagged.csv row count mismatch: {len(tagged_rows)} != 229")
    rar_root = ensure_test_rar_extracted()
    rar_lookup: dict[tuple[str, str], Path] = {}
    for folder in sorted(p for p in rar_root.iterdir() if p.is_dir()):
        cls = RAR_FOLDER_ALIAS.get(folder.name, folder.name)
        for f in sorted(folder.iterdir()):
            if f.is_file():
                rar_lookup[(cls, f.name)] = f
    expected_rar_ids = set(reg["local_only_holdout_datasets"]["test_rar"]["ids"])
    matched_ids = set()
    for r in tagged_rows:
        p = rar_lookup[(r["truth"], r["file"])]
        matched_ids.add(f"test/{p.parent.name}/{p.name}")
    if matched_ids != expected_rar_ids:
        raise ValueError(f"test_rar member set mismatch: {len(matched_ids)} vs {len(expected_rar_ids)}")
    holdout_counts["test_rar"] = len(tagged_rows)

    return {
        "pins": pins,
        "val_calib_count": len(val_calib_rows),
        "holdout_counts": holdout_counts,
        "total_holdout_images": sum(holdout_counts.values()),
    }


def infer_logits_cached(
    model: torch.nn.Module,
    transform: Any,
    keys: list[str],
    read_bytes: Callable[[str], bytes],
    *,
    cache_name: str,
    ckpt_sha: str,
    batch_size: int = 16,
    verify_shas: list[str] | None = None,
) -> NDArray[np.float64]:
    cache_path = CACHE_DIR / f"{cache_name}.npy"
    meta_path = cache_path.with_suffix(".meta.json")
    order_hash = hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()
    expected_meta = {
        "checkpoint_sha256": ckpt_sha,
        "cache_name": cache_name,
        "order_hash": order_hash,
        "variant": "ema",
        "shape": [len(keys), len(CLASSES)],
    }
    if cache_path.is_file() and meta_path.is_file():
        try:
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached_meta = {}
        if cached_meta == expected_meta:
            arr = np.load(cache_path)
            if arr.shape == (len(keys), len(CLASSES)):
                print(f"[{cache_name}] loaded SHA-verified cache {arr.shape}", flush=True)
                return np.asarray(arr, dtype=np.float64)

    t0 = time.perf_counter()
    chunks: list[NDArray[np.float64]] = []
    n = len(keys)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch_keys = keys[start : start + batch_size]
            batch_shas = verify_shas[start : start + batch_size] if verify_shas is not None else None
            tensors: list[torch.Tensor] = []
            for idx, k in enumerate(batch_keys):
                raw = read_bytes(k)
                if batch_shas is not None and batch_shas[idx]:
                    got_sha = hashlib.sha256(raw).hexdigest()
                    if got_sha != batch_shas[idx]:
                        raise ValueError(f"SHA mismatch for {k}: {got_sha} != {batch_shas[idx]}")
                with Image.open(io.BytesIO(raw)) as im:
                    tensors.append(transform(ImageOps.exif_transpose(im).convert("RGB")))
            x = torch.stack(tensors).to(dtype=torch.float32)
            logits = 0.5 * (model(x).float() + model(x.flip(-1)).float())
            chunks.append(logits.cpu().numpy().astype(np.float64))
            done = min(start + batch_size, n)
            if done == n or done % 256 < batch_size:
                el = time.perf_counter() - t0
                print(f"[{cache_name}] {done}/{n} ({done / max(el, 1e-6):.1f} img/s, {el:.1f}s)", flush=True)

    out = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, len(CLASSES)), dtype=np.float64)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, out)
    tmp_meta = meta_path.with_name(meta_path.name + ".pending")
    tmp_meta.write_text(json.dumps(expected_meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return out


def compute_macro_f1(
    truths: list[str], preds: list[str], labels: list[str] | None = None
) -> tuple[float, dict[str, Any]]:
    present = labels if labels is not None else sorted(set(truths))
    per_class: dict[str, Any] = {}
    f1s: list[float] = []
    for cls in present:
        tp = sum(t == cls and p == cls for t, p in zip(truths, preds))
        fp = sum(t != cls and p == cls for t, p in zip(truths, preds))
        fn = sum(t == cls and p != cls for t, p in zip(truths, preds))
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / sup if sup else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        per_class[cls] = {
            "support": sup,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
        if sup > 0:
            f1s.append(f1)
    return (sum(f1s) / len(f1s) if f1s else 0.0), per_class


def decode_predictions(
    items: list[dict[str, Any]],
    logits_np: NDArray[np.float64],
    *,
    model_version: str,
    temperature: float,
    threshold: float,
) -> list[dict[str, Any]]:
    probs_all = scaled_probabilities(logits_np, temperature)
    out: list[dict[str, Any]] = []
    for item, row_logits, probs in zip(items, logits_np, probs_all, strict=True):
        pred = prediction_from_logits(
            torch.from_numpy(row_logits).unsqueeze(0),
            model_version,
            temperature=temperature,
            threshold=threshold,
            classes=CLASSES,
        )
        top_i = int(probs.argmax())
        rec = dict(item)
        rec.update(
            {
                "raw_top1": CLASSES[top_i],
                "confidence": float(probs[top_i]),
                "status": pred.status,
                "served": pred.class_id or "",
            }
        )
        out.append(rec)
    return out


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    truths = [str(r["class_id"]) for r in rows]
    raw_preds = [str(r["raw_top1"]) for r in rows]
    correct_raw = sum(t == p for t, p in zip(truths, raw_preds))
    all_mf1, per_class = compute_macro_f1(truths, raw_preds)

    pos_rows = [r for r in rows if r["class_id"] != "not_tomato_leaf"]
    neg_rows = [r for r in rows if r["class_id"] == "not_tomato_leaf"]
    pos_acc = [r for r in pos_rows if r["status"] == "ok"]
    pos_acc_correct = sum(r["served"] == r["class_id"] for r in pos_acc)
    neg_rejected = sum(r["status"] != "ok" for r in neg_rows)

    field_rows = [r for r in pos_rows if r.get("domain") == "field"]
    field_correct = sum(r["class_id"] == r["raw_top1"] for r in field_rows)
    field_mf1, _ = (
        compute_macro_f1(
            [str(r["class_id"]) for r in field_rows],
            [str(r["raw_top1"]) for r in field_rows],
        )
        if field_rows
        else (None, {})
    )

    by_source: dict[str, Any] = {}
    src_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        src_groups[str(r.get("source", "unknown"))].append(r)
    for src, srows in sorted(src_groups.items()):
        st = [str(r["class_id"]) for r in srows]
        sp = [str(r["raw_top1"]) for r in srows]
        smf1, spc = compute_macro_f1(st, sp)
        by_source[src] = {
            "n": len(srows),
            "accuracy": sum(t == p for t, p in zip(st, sp)) / len(srows),
            "macro_f1": smf1,
            "per_class": spc,
        }

    return {
        "n": n,
        "all_accuracy": correct_raw / n,
        "all_macro_f1": all_mf1,
        "correct_raw": correct_raw,
        "field_n": len(field_rows),
        "field_correct": field_correct,
        "field_accuracy": (field_correct / len(field_rows)) if field_rows else None,
        "field_macro_f1": field_mf1,
        "positive_n": len(pos_rows),
        "positive_accepted": len(pos_acc),
        "coverage": (len(pos_acc) / len(pos_rows)) if pos_rows else None,
        "accepted_positive_accuracy": (pos_acc_correct / len(pos_acc)) if pos_acc else None,
        "correct_accepted": pos_acc_correct,
        "negative_n": len(neg_rows),
        "negative_rejected": neg_rejected,
        "negative_rejection": (neg_rejected / len(neg_rows)) if neg_rows else None,
        "per_class": per_class,
        "sources": by_source,
    }


def summarize_acceptance_only(rows: list[dict[str, Any]]) -> dict[str, Any]:
    pos = [r for r in rows if r.get("class_id") != "not_tomato_leaf" and r.get("tag", "L") == "L"]
    neg = [r for r in rows if r.get("class_id") == "not_tomato_leaf" or r.get("tag", "L") != "L"]
    pos_acc = [r for r in pos if r["status"] == "ok"]
    pos_acc_correct = sum(r["served"] == r["class_id"] for r in pos_acc)
    neg_rej = sum(r["status"] != "ok" for r in neg)
    return {
        "positive_n": len(pos),
        "positive_accepted": len(pos_acc),
        "coverage": (len(pos_acc) / len(pos)) if pos else None,
        "accepted_positive_accuracy": (pos_acc_correct / len(pos_acc)) if pos_acc else None,
        "negative_or_oos_n": len(neg),
        "negative_or_oos_rejected": neg_rej,
        "negative_or_oos_rejection": (neg_rej / len(neg)) if neg else None,
    }


def eval_calib_bucket_and_source(
    val_calib_rows: list[dict[str, str]],
    logits_np: NDArray[np.float64],
    *,
    temperature: float,
    threshold: float | None,
) -> dict[str, Any]:
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    neg_idx = class_to_idx["not_tomato_leaf"]
    targets = np.array([class_to_idx[r["class_id"]] for r in val_calib_rows], dtype=np.int64)
    raw_top1 = np.argmax(logits_np, axis=1)
    accepted = (
        acceptance_mask(logits_np, temperature, threshold, negative_class_index=neg_idx)
        if threshold is not None
        else np.zeros(len(val_calib_rows), dtype=bool)
    )

    bucket_rows: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(val_calib_rows):
        if targets[idx] == neg_idx:
            bucket_rows[(r.get("oos_bucket") or "").strip() or "baseline"].append(idx)

    per_bucket = {}
    for bucket, idxs in sorted(bucket_rows.items()):
        cnt = len(idxs)
        rej = int(sum(not bool(accepted[i]) for i in idxs)) if threshold is not None else None
        raw_tp = int(sum(int(raw_top1[i]) == neg_idx for i in idxs))
        per_bucket[bucket] = {
            "count": cnt,
            "rejected_at_threshold": rej,
            "neg_rej_rate": round(rej / cnt, 6) if (rej is not None and cnt) else None,
            "raw_negative_tp": raw_tp,
            "raw_negative_recall": round(raw_tp / cnt, 6) if cnt else None,
        }

    neg_idxs = [i for i in range(len(val_calib_rows)) if targets[i] == neg_idx]
    neg_rej_total = int(sum(not bool(accepted[i]) for i in neg_idxs)) if threshold is not None else None
    raw_neg_tp = int(sum(int(raw_top1[i]) == neg_idx for i in neg_idxs))

    nonlab_by_src: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(val_calib_rows):
        if targets[idx] != neg_idx and str(r.get("domain") or "") != "controlled":
            nonlab_by_src[str(r.get("source") or "")].append(idx)

    if threshold is not None and nonlab_by_src:
        weighted_nl = float(
            sum(
                Fraction(sum(bool(accepted[i]) for i in idxs), len(nonlab_by_src) * len(idxs))
                for idxs in nonlab_by_src.values()
            )
        )
        all_nl = [i for idxs in nonlab_by_src.values() for i in idxs]
        unweighted_nl = float(sum(bool(accepted[i]) for i in all_nl) / len(all_nl))
    else:
        weighted_nl = None
        unweighted_nl = None

    return {
        "per_bucket_rejection": per_bucket,
        "raw_neg": {
            "count": len(neg_idxs),
            "raw_negative_tp": raw_neg_tp,
            "raw_negative_recall": round(raw_neg_tp / len(neg_idxs), 6) if neg_idxs else None,
            "rejected_at_threshold": neg_rej_total,
            "neg_rej_rate": round(neg_rej_total / len(neg_idxs), 6)
            if (neg_rej_total is not None and neg_idxs)
            else None,
        },
        "weighted_nonlab_positive_coverage": weighted_nl,
        "unweighted_nonlab_positive_coverage": unweighted_nl,
    }


def run_diag_unweighted_calib(
    val_calib_rows: list[dict[str, str]],
    logits_np: NDArray[np.float64],
    exp_cfg: dict[str, Any],
) -> dict[str, Any]:
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    neg_idx = class_to_idx["not_tomato_leaf"]
    labels = np.array([class_to_idx[r["class_id"]] for r in val_calib_rows], dtype=np.int64)
    domains = [str(r.get("domain") or "") for r in val_calib_rows]

    temp_fit = fit_temperature(logits_np, labels)
    temperature = float(temp_fit.temperature)
    target_cov = float(exp_cfg["target_coverage"])
    min_neg_rej = float(exp_cfg["min_neg_rejection"])

    pos_mask = labels != neg_idx
    neg_mask = labels == neg_idx
    scope_mask = pos_mask & np.array([d != "controlled" for d in domains], dtype=bool)
    try:
        tau_cov: float | None = float(
            select_weighted_coverage_threshold(
                logits_np[scope_mask],
                temperature,
                target_cov,
                sample_weights=None,
                negative_class_index=neg_idx,
            )
        )
    except ValueError:
        tau_cov = None
    tau_neg = select_negative_rejection_threshold(
        logits_np[neg_mask],
        temperature,
        min_neg_rej,
        negative_class_index=neg_idx,
    )
    if tau_cov is None:
        status, chosen, feasible = "COVERAGE_UNATTAINABLE", float(tau_neg) if tau_neg is not None else 0.5, None
    elif tau_neg is None:
        status, chosen, feasible = "NEGATIVE_REJECTION_UNATTAINABLE", float(tau_cov), None
    elif tau_neg <= tau_cov:
        status, chosen, feasible = "OK", float(max(tau_neg, tau_cov)), [float(tau_neg), float(tau_cov)]
    else:
        status, chosen, feasible = "INFEASIBLE_BOTH", float(tau_neg), None

    metrics = eval_calib_bucket_and_source(
        val_calib_rows, logits_np, temperature=temperature, threshold=chosen
    )
    return {
        "method": "eval_v4_diag_ep30.py (all-samples T, unweighted nonlab scope)",
        "temperature": temperature,
        "nll_before": float(temp_fit.nll_before),
        "nll_after": float(temp_fit.nll_after),
        "tau_neg": float(tau_neg) if tau_neg is not None else None,
        "tau_cov": tau_cov,
        "feasible_interval": feasible,
        "chosen_threshold": chosen,
        "calibration_status": status,
        **metrics,
    }


def eval_test_rar(
    rows: list[dict[str, Any]],
    tag_l_unexposed_ids: set[str],
    tag_l_clean_unexposed_ids: set[str],
) -> dict[str, Any]:
    def _sub(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        t = [r["class_id"] for r in sub]
        p = [r["raw_top1"] for r in sub]
        mf1, pc = compute_macro_f1(t, p)
        ok = [r for r in sub if r["status"] == "ok"]
        okc = sum(r["served"] == r["class_id"] for r in ok)
        return {
            "n": len(sub),
            "raw_accuracy": sum(a == b for a, b in zip(t, p)) / len(sub),
            "raw_macro_f1": mf1,
            "raw_correct": sum(a == b for a, b in zip(t, p)),
            "accepted": len(ok),
            "coverage": len(ok) / len(sub),
            "accepted_accuracy": (okc / len(ok)) if ok else None,
            "per_class": pc,
        }

    tag_l = [r for r in rows if r["tag"] == "L"]
    oos_56 = [r for r in rows if r["tag"] != "L"]
    tag_l_unexp = [r for r in tag_l if r["rar_member"] in tag_l_unexposed_ids]
    tag_l_clean_unexp = [r for r in tag_l if r["rar_member"] in tag_l_clean_unexposed_ids]
    eb_fp = sum(r["class_id"] != "early_blight" and r["raw_top1"] == "early_blight" for r in tag_l)
    oos_rej = sum(r["status"] != "ok" for r in oos_56)
    oos_raw_neg = sum(r["raw_top1"] == "not_tomato_leaf" for r in oos_56)

    tag_l_per_class: dict[str, Any] = {}
    for cls in TOMATO_CLASSES:
        g = [r for r in tag_l if r["class_id"] == cls]
        if not g:
            continue
        tp = sum(r["raw_top1"] == cls for r in g)
        fp = sum(r["class_id"] != cls and r["raw_top1"] == cls for r in tag_l)
        ok = sum(r["status"] == "ok" for r in g)
        okc = sum(r["status"] == "ok" and r["served"] == cls for r in g)
        tag_l_per_class[cls] = {
            "n": len(g),
            "support": len(g),
            "tp": tp,
            "fp": fp,
            "raw_correct": tp,
            "raw_recall": tp / len(g),
            "accepted": ok,
            "accepted_correct": okc,
            "pred_dist": dict(Counter(r["raw_top1"] for r in g)),
        }

    return {
        "all_229": _sub(rows),
        "tag_L_173": _sub(tag_l),
        "tag_L_unexposed": _sub(tag_l_unexp),
        "tag_L_clean_unexposed": _sub(tag_l_clean_unexp),
        "tag_L_eb_fp": eb_fp,
        "out_of_scope_56": {
            "n": len(oos_56),
            "rejected_uncertain": oos_rej,
            "reject_rate": oos_rej / max(len(oos_56), 1),
            "raw_not_tomato_leaf": oos_raw_neg,
            "raw_neg_rate": oos_raw_neg / max(len(oos_56), 1),
            "by_tag": dict(Counter(r["tag"] for r in oos_56)),
        },
        "tag_L_per_class": tag_l_per_class,
    }


def run_benchmark(reg: dict[str, Any], dry_info: dict[str, Any]) -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(6)
    exp_cfg = reg["experiments"][EXPERIMENT_ID]

    if not LAST_PT.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {LAST_PT}")
    ckpt_sha = sha256_file(LAST_PT)
    ckpt = torch.load(LAST_PT, map_location="cpu", weights_only=False)
    if int(ckpt["epoch"]) != 30:
        raise ValueError(f"Expected epoch 30, got {ckpt['epoch']}")
    run_cfg = ckpt["run"]
    size = int(run_cfg["size"])
    model_version = str(run_cfg["model_version"]) + "-hold-diag-ep30-ema"

    model = build_cnn_gru_model(
        architecture=str(run_cfg["architecture"]),
        class_count=len(CLASSES),
        proj_dim=int(run_cfg["proj_dim"]),
        hidden_dim=int(run_cfg["hidden_dim"]),
        use_gru_head=bool(run_cfg.get("use_gru_head", True)),
        stochastic_depth_prob=float(run_cfg.get("stochastic_depth_prob", 0.2)),
        pretrained_weights=None,
    )
    model.load_state_dict(ckpt["ema_model"], strict=True)
    model.cpu().eval().requires_grad_(False)
    transform = cnn_gru_eval_transform(size, IMAGENET_MEAN, IMAGENET_STD)
    print(f"Loaded v4.1 ep30 EMA ({run_cfg['architecture']}, {size}px, sha={ckpt_sha[:12]})", flush=True)

    # 1. val_calib logits + parity check
    manifest_rows = list(csv.DictReader(MANIFEST_V4_1.open(encoding="utf-8", newline="")))
    val_calib_rows = [r for r in manifest_rows if r["split"] == "val_calib"]

    with zipfile.ZipFile(DATA_ZIP, "r") as zf_data:
        # Batch=3 vs Batch=1 parity on first 3 val_calib images
        p3_tensors = []
        for r in val_calib_rows[:3]:
            with Image.open(io.BytesIO(zf_data.read(r["path"]))) as im:
                p3_tensors.append(transform(ImageOps.exif_transpose(im).convert("RGB")))
        with torch.inference_mode():
            xb = torch.stack(p3_tensors).to(dtype=torch.float32)
            lb = (0.5 * (model(xb).float() + model(xb.flip(-1)).float())).cpu().numpy()
            ls = np.concatenate(
                [
                    (0.5 * (model(t.unsqueeze(0)).float() + model(t.unsqueeze(0).flip(-1)).float())).cpu().numpy()
                    for t in p3_tensors
                ],
                axis=0,
            )
        parity_diff = float(np.max(np.abs(lb - ls)))
        print(f"Batch-vs-Single parity max_abs_diff = {parity_diff:.3e}", flush=True)
        if parity_diff >= 1e-5:
            raise RuntimeError(f"Batch-vs-single parity failed: {parity_diff}")

        val_calib_logits = infer_logits_cached(
            model,
            transform,
            [r["path"] for r in val_calib_rows],
            zf_data.read,
            cache_name="v4_1_ep30_ema_val_calib",
            ckpt_sha=ckpt_sha,
            batch_size=16,
            verify_shas=[r["sha256"].strip().lower() for r in val_calib_rows],
        )

    # 2. Fit BOTH calibrations
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    targets_np = np.array([class_to_idx[r["class_id"]] for r in val_calib_rows], dtype=np.int64)
    domains = [str(r.get("domain") or "") for r in val_calib_rows]
    sources = [str(r.get("source") or "") for r in val_calib_rows]

    prod_export_dir = TMP_EXTRACT_DIR / "trainer_prod_export"
    prod_summary = calibrate_and_export(
        model,
        val_calib_logits,
        targets_np,
        prod_export_dir,
        model_version=model_version,
        target_coverage=float(exp_cfg["target_coverage"]),
        eval_size=size,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        selected_epoch=30,
        selected_variant="ema",
        guardrail_passed=False,
        artifact_kind="trained",
        frozen_models_path=None,
        extra_metadata={"exploratory_hold": True, "diagnostic_only": True},
        classes=CLASSES,
        val_calib_domains=domains,
        val_calib_sources=sources,
        calib_domain_weights=dict(exp_cfg["calib_domain_weights"]),
        threshold_scope=str(exp_cfg["threshold_scope"]),
        min_neg_rejection=float(exp_cfg["min_neg_rejection"]),
    )
    prod_T = float(prod_summary["temperature"])
    prod_thresh = float(prod_summary["threshold"]) if prod_summary.get("threshold") is not None else None
    # Fallback threshold strictly for decoding if calibration is infeasible
    prod_decode_tau = (
        prod_thresh
        if prod_thresh is not None
        else (float(prod_summary["tau_neg"]) if prod_summary.get("tau_neg") is not None else 0.5)
    )
    prod_metrics = eval_calib_bucket_and_source(
        val_calib_rows, val_calib_logits, temperature=prod_T, threshold=prod_decode_tau
    )
    prod_calib = {
        "method": "ai.cnn_gru_train.calibrate_and_export (in-domain T + calib_domain_weights + Fraction per-source coverage)",
        "temperature": prod_T,
        "nll_before": float(prod_summary["nll_before"]),
        "nll_after": float(prod_summary["nll_after"]),
        "at_bound": bool(prod_summary["at_bound"]),
        "tau_neg": prod_summary.get("tau_neg"),
        "tau_cov": prod_summary.get("tau_cov"),
        "feasible_interval": prod_summary.get("feasible_interval"),
        "chosen_threshold": prod_thresh,
        "decode_threshold_used": prod_decode_tau,
        "calibration_status": str(prod_summary["calibration_status"]),
        "hold": bool(prod_summary.get("hold", False)),
        "hold_detail": prod_summary.get("hold_detail"),
        "trainer_in_domain_coverage": prod_summary.get("in_domain_coverage"),
        "trainer_weighted_nonlab_coverage": prod_summary.get("weighted_nonlab_coverage"),
        "trainer_negative_rejection_rate": prod_summary.get("negative_rejection_rate"),
        "trainer_per_source_coverage": prod_summary.get("per_source_coverage"),
        **prod_metrics,
    }
    diag_calib = run_diag_unweighted_calib(val_calib_rows, val_calib_logits, exp_cfg)
    diag_T = float(diag_calib["temperature"])
    diag_tau = float(diag_calib["chosen_threshold"])

    print(
        f"Calib prod: T={prod_T:.5f} tau_neg={prod_calib['tau_neg']} tau_cov={prod_calib['tau_cov']} "
        f"status={prod_calib['calibration_status']} | diag: T={diag_T:.5f} tau_neg={diag_calib['tau_neg']} "
        f"tau_cov={diag_calib['tau_cov']} status={diag_calib['calibration_status']}",
        flush=True,
    )

    # 3. Evaluate all 5 Colab holdouts + 2 local-only holdouts
    slices = reg["registered_eval_slices"]
    holdout_results: dict[str, Any] = {}
    diag_acc_results: dict[str, Any] = {}

    with zipfile.ZipFile(HOLDOUT_ZIP, "r") as zf_h:
        for ds in COLAB_HOLDOUTS:
            rows = list(csv.DictReader(zf_h.read(f"{ds}/test.csv").decode("utf-8").splitlines()))
            keys = [f"{ds}/{r['path']}" for r in rows]
            logits = infer_logits_cached(
                model,
                transform,
                keys,
                zf_h.read,
                cache_name=f"v4_1_ep30_ema_holdout_{ds}",
                ckpt_sha=ckpt_sha,
                batch_size=16,
            )
            dec_prod = decode_predictions(
                rows, logits, model_version=model_version, temperature=prod_T, threshold=prod_decode_tau
            )
            dec_diag = decode_predictions(
                rows, logits, model_version=model_version, temperature=diag_T, threshold=diag_tau
            )
            diag_acc_results[ds] = summarize_acceptance_only(dec_diag)

            base_sum = summarize_rows(dec_prod)
            if ds == "external":
                ext_unexp_ids = set(slices["external_unexposed"]["ids"])
                ext_unexp_rows = [r for r in dec_prod if r["path"] in ext_unexp_ids]
                tom2024_hlt = [r for r in dec_prod if r.get("source") == "tom2024" and r["class_id"] == "healthy"]
                taiwan_bs = [r for r in dec_prod if r.get("source") == "taiwan_tomato" and r["class_id"] == "bacterial_spot"]
                tom_tp = sum(r["raw_top1"] == "healthy" for r in tom2024_hlt)
                tw_tp = sum(r["raw_top1"] == "bacterial_spot" for r in taiwan_bs)
                holdout_results[ds] = {
                    **base_sum,
                    "external_unexposed": summarize_rows(ext_unexp_rows),
                    "tom2024_hlt_n": len(tom2024_hlt),
                    "tom2024_hlt_tp": tom_tp,
                    "tom2024_hlt_recall": tom_tp / max(len(tom2024_hlt), 1),
                    "tom2024_hlt_to_ylc": sum(r["raw_top1"] == "yellow_leaf_curl" for r in tom2024_hlt),
                    "taiwan_bs_n": len(taiwan_bs),
                    "taiwan_bs_tp": tw_tp,
                    "taiwan_bs_recall": tw_tp / max(len(taiwan_bs), 1),
                    "taiwan_bs_pred_dist": dict(Counter(r["raw_top1"] for r in taiwan_bs)),
                }
            elif ds == "new_unseen_holdout":
                uae_bs = [r for r in dec_prod if r["class_id"] == "bacterial_spot"]
                holdout_results[ds] = {
                    **base_sum,
                    "uae_bs_n": len(uae_bs),
                    "uae_bs_to_sm": sum(r["raw_top1"] == "spider_mites" for r in uae_bs),
                    "uae_bs_pred_dist": dict(Counter(r["raw_top1"] for r in uae_bs)),
                }
            elif ds == "ylcv_clean_holdout":
                by_src = {}
                for src in sorted({str(r.get("source")) for r in dec_prod}):
                    srows = [r for r in dec_prod if str(r.get("source")) == src]
                    by_src[src] = {
                        "n": len(srows),
                        "raw_correct": sum(r["raw_top1"] == r["class_id"] for r in srows),
                        "accepted_correct": sum(r["status"] == "ok" and r["served"] == r["class_id"] for r in srows),
                        "pred_dist": dict(Counter(r["raw_top1"] for r in srows)),
                    }
                holdout_results[ds] = {
                    **base_sum,
                    "pred_dist": dict(Counter(r["raw_top1"] for r in dec_prod)),
                    "descriptive_per_source": by_src,
                }
            else:
                holdout_results[ds] = base_sum

    # 3b. test_rar (229)
    rar_root = ensure_test_rar_extracted()
    rar_lookup: dict[tuple[str, str], Path] = {}
    for folder in sorted(p for p in rar_root.iterdir() if p.is_dir()):
        cls = RAR_FOLDER_ALIAS.get(folder.name, folder.name)
        for f in sorted(folder.iterdir()):
            if f.is_file():
                rar_lookup[(cls, f.name)] = f
    tagged_rows = list(csv.DictReader(RAR_TAGS_CSV.open(encoding="utf-8", newline="")))
    rar_items = []
    rar_path_map: dict[str, Path] = {}
    for r in tagged_rows:
        p = rar_lookup[(r["truth"], r["file"])]
        member = f"test/{p.parent.name}/{p.name}"
        rar_path_map[member] = p
        rar_items.append({"file": r["file"], "class_id": r["truth"], "tag": r["tag"], "rar_member": member})
    rar_logits = infer_logits_cached(
        model,
        transform,
        [x["rar_member"] for x in rar_items],
        lambda k: rar_path_map[k].read_bytes(),
        cache_name="v4_1_ep30_ema_holdout_test_rar",
        ckpt_sha=ckpt_sha,
        batch_size=16,
    )
    rar_dec_prod = decode_predictions(
        rar_items, rar_logits, model_version=model_version, temperature=prod_T, threshold=prod_decode_tau
    )
    rar_dec_diag = decode_predictions(
        rar_items, rar_logits, model_version=model_version, temperature=diag_T, threshold=diag_tau
    )
    tag_l_unexp_ids = set(slices["tag_L_unexposed"]["ids"])
    tag_l_clean_unexp_ids = set(slices["tag_L_clean_unexposed"]["ids"])
    holdout_results["test_rar"] = eval_test_rar(rar_dec_prod, tag_l_unexp_ids, tag_l_clean_unexp_ids)
    diag_acc_results["test_rar"] = summarize_acceptance_only(rar_dec_diag)

    # 3c. slif (21)
    slif_items = []
    slif_path_map: dict[str, Path] = {}
    for r in csv.DictReader(SLIF_CSV.open(encoding="utf-8", newline="")):
        rel = r["path"]
        slif_path_map[rel] = SLIF_DIR / rel
        slif_items.append(
            {"file": Path(rel).name, "rel_path": rel, "class_id": r["class_id"], "source": "slif_tomato_v1", "domain": "field"}
        )
    slif_logits = infer_logits_cached(
        model,
        transform,
        [x["rel_path"] for x in slif_items],
        lambda k: slif_path_map[k].read_bytes(),
        cache_name="v4_1_ep30_ema_holdout_slif",
        ckpt_sha=ckpt_sha,
        batch_size=16,
    )
    slif_dec_prod = decode_predictions(
        slif_items, slif_logits, model_version=model_version, temperature=prod_T, threshold=prod_decode_tau
    )
    slif_dec_diag = decode_predictions(
        slif_items, slif_logits, model_version=model_version, temperature=diag_T, threshold=diag_tau
    )
    slif_pred_dist = dict(Counter(r["raw_top1"] for r in slif_dec_prod))
    holdout_results["slif"] = {
        **summarize_rows(slif_dec_prod),
        "pred_dist": slif_pred_dist,
        "bs_to_early_blight": int(slif_pred_dist.get("early_blight", 0)),
        "bs_to_late_blight": int(slif_pred_dist.get("late_blight", 0)),
    }
    diag_acc_results["slif"] = summarize_acceptance_only(slif_dec_diag)

    payload = {
        "schema_version": 1,
        "diagnostic_mode": "EXPLORATORY_HOLD_DIAGNOSTIC_ONLY",
        "experiment_id": EXPERIMENT_ID,
        "source_checkpoint": str(LAST_PT),
        "source_checkpoint_sha256": ckpt_sha,
        "source_epoch": 30,
        "source_variant": "ema",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "immutable_pins": dry_info["pins"],
        "batch_vs_single_parity_max_abs_diff": parity_diff,
        "calibration": {
            "primary_path": "trainer_production_path",
            "trainer_production_path": prod_calib,
            "diag_unweighted_path": diag_calib,
            "deltas_prod_minus_diag": {
                "temperature": prod_T - diag_T,
                "tau_neg": (
                    (prod_calib["tau_neg"] - diag_calib["tau_neg"])
                    if (prod_calib["tau_neg"] is not None and diag_calib["tau_neg"] is not None)
                    else None
                ),
                "tau_cov": (
                    (prod_calib["tau_cov"] - diag_calib["tau_cov"])
                    if (prod_calib["tau_cov"] is not None and diag_calib["tau_cov"] is not None)
                    else None
                ),
                "status_changed": prod_calib["calibration_status"] != diag_calib["calibration_status"],
            },
        },
        "holdouts": holdout_results,
        "holdouts_diag_unweighted_acceptance": diag_acc_results,
    }
    # Sanity-check banned slice key is absent
    serialized = json.dumps(payload, indent=2) + "\n"
    if "field_spider_mites_L_19" in serialized:
        raise AssertionError("Banned key field_spider_mites_L_19 must never appear in output")
    OUT_BENCH_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_BENCH_JSON.write_text(serialized, encoding="utf-8")
    print(f"\nDONE in {payload['elapsed_sec']}s -> {OUT_BENCH_JSON}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Verify pins and dataset counts only.")
    mode.add_argument("--run", action="store_true", help="Run full 5+2 holdout benchmark.")
    args = parser.parse_args()

    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    dry_info = verify_pins_and_datasets(reg)
    print(json.dumps({"dry_run_ok": True, **dry_info}, indent=2), flush=True)
    if args.dry_run:
        return 0
    run_benchmark(reg, dry_info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
