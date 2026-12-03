"""Diagnostic-only 7-set local benchmark for G2_v4_B_fresh384 ep30 EMA (from HOLD run)."""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import importlib.util
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.calibration import (
    fit_temperature,
    select_negative_rejection_threshold,
    select_weighted_coverage_threshold,
)
from ai.cnn_gru_inference import CnnGruPredictor
from ai.cnn_gru_model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_cnn_gru_model,
    cnn_gru_eval_transform,
)
from ai.dinov3_field import CLASSES
from ai.dinov3_inference import prediction_from_logits, scaled_probabilities

THIS_DIR = Path(__file__).resolve().parent
SCRATCH = ROOT / ".scratch/g2-leaf-v4-20261130"
EXTRACT = SCRATCH / "diag_holdout_extract"
DIAG_OUT = SCRATCH / "diag_ep30_ema"
LAST_PT = Path(r"C:\Users\admin\Downloads\last.pt")
REG_PATH = THIS_DIR / "registration-v4.json"
MANIFEST_V4 = SCRATCH / "manifests/train-val-calib-v4.csv"
V3_BENCH_JSON = ROOT / "docs/progress/2026-11-29-g2-leaf-v3/all-models-benchmark-v3.json"
V3_MODEL_DIR = ROOT / ".scratch/g2-leaf-v3-20261129/colab_results/extracted/train/G2_v3_B_recipe/model"
V2_MODEL_DIR = ROOT / ".scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_full/model"

IMMUTABLE_PINS = {
    "test_rar": (
        Path(r"C:\Users\admin\Downloads\test.rar"),
        "fe86e9ef230ec3842d47d4fc6cb9e757fa50c5a2737365614310f2e40e2086e2",
    ),
    "v2_review_gate": (
        ROOT / "docs/verification/2026-11-28-g2-review-gate.json",
        "17f42609f8ef6c6fd192e981a5546d3493f2c278f3f345f5e60e1279b0430da7",
    ),
}
TOMATO_CLASSES = [c for c in CLASSES if c != "not_tomato_leaf"]
RAR_FOLDER_ALIAS = {"yellow_leaf_curl_virus": "yellow_leaf_curl"}


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_immutables() -> dict[str, str]:
    out = {}
    for name, (p, expected) in IMMUTABLE_PINS.items():
        got = sha256_file(p)
        assert got == expected, f"Immutable mismatch {name}: {got} != {expected}"
        out[name] = got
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
    field_mf1, _ = (
        compute_macro_f1(
            [str(r["class_id"]) for r in field_rows],
            [str(r["raw_top1"]) for r in field_rows],
        )
        if field_rows
        else (None, {})
    )
    field_acc = (
        sum(r["class_id"] == r["raw_top1"] for r in field_rows) / len(field_rows)
        if field_rows
        else None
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
        "field_accuracy": field_acc,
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


def infer_logits_batched(
    model: torch.nn.Module,
    transform: Any,
    paths: list[Path],
    *,
    batch_size: int = 16,
    label: str = "",
    cache_dir: Path | None = None,
) -> np.ndarray:
    cache_path = (cache_dir / f"logits_{label}.npy") if (cache_dir is not None and label) else None
    if cache_path is not None and cache_path.is_file():
        arr = np.load(cache_path)
        if arr.shape == (len(paths), len(CLASSES)):
            print(f"[{label}] loaded cached logits {arr.shape}", flush=True)
            return arr.astype(np.float64)
    t0 = time.perf_counter()
    chunks: list[np.ndarray] = []
    n = len(paths)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch_paths = paths[start : start + batch_size]
            tensors = []
            for p in batch_paths:
                with Image.open(p) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    tensors.append(transform(im))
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
    out = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, len(CLASSES)), dtype=np.float64)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, out)
    return out


def decode_predictions(
    items: list[dict[str, Any]],
    logits_np: np.ndarray,
    *,
    model_version: str,
    temperature: float,
    threshold: float,
    classes: tuple[str, ...] = CLASSES,
) -> list[dict[str, Any]]:
    probs_all = scaled_probabilities(logits_np, temperature)
    out: list[dict[str, Any]] = []
    for item, row_logits, probs in zip(items, logits_np, probs_all, strict=True):
        pred = prediction_from_logits(
            torch.from_numpy(row_logits).unsqueeze(0),
            model_version,
            temperature=temperature,
            threshold=threshold,
            classes=classes,
        )
        top_i = int(probs.argmax())
        rec = dict(item)
        rec.update(
            {
                "raw_top1": classes[top_i],
                "confidence": float(probs[top_i]),
                "status": pred.status,
                "prediction": pred.class_id or "",
                "served": pred.class_id or "",
            }
        )
        out.append(rec)
    return out


def calibrate_v4_ep30(
    val_calib_rows: list[dict[str, str]],
    logits_np: np.ndarray,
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
    threshold_scope = str(exp_cfg["threshold_scope"])
    dom_weights_cfg = exp_cfg["calib_domain_weights"]

    pos_mask = labels != neg_idx
    neg_mask = labels == neg_idx
    if threshold_scope == "nonlab_in_domain":
        scope_mask = pos_mask & np.array([d != "controlled" for d in domains], dtype=bool)
        scope_weights: list[Fraction] | None = None
    else:
        scope_mask = pos_mask
        nonlab_n = sum(1 for m, d in zip(pos_mask, domains) if m and d != "controlled")
        ctrl_n = sum(1 for m, d in zip(pos_mask, domains) if m and d == "controlled")
        w_nl = Fraction(str(dom_weights_cfg["nonlab"])) / max(nonlab_n, 1)
        w_ct = Fraction(str(dom_weights_cfg["controlled"])) / max(ctrl_n, 1)
        scope_weights = [
            w_nl if d != "controlled" else w_ct
            for m, d in zip(pos_mask, domains)
            if m
        ]

    tau_cov: float | None
    try:
        tau_cov = float(
            select_weighted_coverage_threshold(
                logits_np[scope_mask],
                temperature,
                target_cov,
                sample_weights=scope_weights,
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
        cal_status = "COVERAGE_UNATTAINABLE"
        chosen_tau = float(tau_neg) if tau_neg is not None else 0.5
        feasible = None
    elif tau_neg is None:
        cal_status = "NEGATIVE_REJECTION_UNATTAINABLE"
        chosen_tau = float(tau_cov)
        feasible = None
    elif tau_neg <= tau_cov:
        cal_status = "OK"
        chosen_tau = float(max(tau_neg, tau_cov))
        feasible = [float(tau_neg), float(tau_cov)]
    else:
        cal_status = "INFEASIBLE_BOTH"
        chosen_tau = float(tau_neg)
        feasible = None

    # Measure actual val_calib neg rejection & nonlab positive coverage at chosen_tau
    neg_rej_cnt = 0
    for row_l in logits_np[neg_mask]:
        p = prediction_from_logits(
            torch.from_numpy(row_l).unsqueeze(0),
            "diag",
            temperature=temperature,
            threshold=chosen_tau,
            classes=CLASSES,
        )
        if p.status != "ok":
            neg_rej_cnt += 1
    pos_cov_cnt = 0
    for row_l in logits_np[scope_mask]:
        p = prediction_from_logits(
            torch.from_numpy(row_l).unsqueeze(0),
            "diag",
            temperature=temperature,
            threshold=chosen_tau,
            classes=CLASSES,
        )
        if p.status == "ok":
            pos_cov_cnt += 1

    return {
        "calibration_status": cal_status,
        "temperature": temperature,
        "tau_neg": float(tau_neg) if tau_neg is not None else None,
        "tau_cov": float(tau_cov) if tau_cov is not None else None,
        "feasible_interval": feasible,
        "chosen_diagnostic_threshold": chosen_tau,
        "threshold_scope": threshold_scope,
        "target_coverage": target_cov,
        "min_neg_rejection": min_neg_rej,
        "val_calib_neg_count": int(neg_mask.sum()),
        "val_calib_neg_rejection_at_chosen_tau": neg_rej_cnt / max(int(neg_mask.sum()), 1),
        "val_calib_scope_pos_count": int(scope_mask.sum()),
        "val_calib_scope_coverage_at_chosen_tau": pos_cov_cnt / max(int(scope_mask.sum()), 1),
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
    field_sm_19 = [r for r in tag_l if r["class_id"] == "spider_mites" and r["rar_member"] in tag_l_clean_unexposed_ids]
    # Also match eval_v3_benchmark definition of field_spider_mites_L_19: tag=='L' and class=='spider_mites' (all 19)
    all_sm_l = [r for r in tag_l if r["class_id"] == "spider_mites"]

    eb_fp = sum(r["class_id"] != "early_blight" and r["raw_top1"] == "early_blight" for r in tag_l)
    oos_rej = sum(r["status"] != "ok" for r in oos_56)
    oos_raw_neg = sum(r["raw_top1"] == "not_tomato_leaf" for r in oos_56)

    tag_l_per_class = {}
    for cls in TOMATO_CLASSES:
        g = [r for r in tag_l if r["class_id"] == cls]
        if not g:
            continue
        c = sum(r["raw_top1"] == cls for r in g)
        ok = sum(r["status"] == "ok" for r in g)
        okc = sum(r["status"] == "ok" and r["served"] == cls for r in g)
        tag_l_per_class[cls] = {
            "n": len(g),
            "raw_correct": c,
            "raw_recall": c / len(g),
            "accepted": ok,
            "accepted_correct": okc,
            "pred_dist": dict(Counter(r["raw_top1"] for r in g)),
        }

    return {
        "all_229": _sub(rows),
        "tag_L_173": _sub(tag_l),
        "tag_L_unexposed": _sub(tag_l_unexp),
        "tag_L_clean_unexposed": _sub(tag_l_clean_unexp),
        "field_spider_mites_L_19": {
            "n": len(all_sm_l),
            "raw_correct": sum(r["raw_top1"] == "spider_mites" for r in all_sm_l),
            "raw_recall": sum(r["raw_top1"] == "spider_mites" for r in all_sm_l) / max(len(all_sm_l), 1),
        },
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


def main() -> None:
    t0 = time.perf_counter()
    torch.set_num_threads(6)
    DIAG_OUT.mkdir(parents=True, exist_ok=True)
    immutables = verify_immutables()
    print("Immutables verified:", immutables, flush=True)

    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    exp_cfg = reg["experiments"]["G2_v4_B_fresh384"]
    colab_cells = _load_module("colab_cells_v4", THIS_DIR / "colab_cells_v4.py")

    ckpt = torch.load(LAST_PT, map_location="cpu", weights_only=False)
    assert int(ckpt["epoch"]) == 30, ckpt["epoch"]
    run_cfg = ckpt["run"]
    size = int(run_cfg["size"])
    model_version = str(run_cfg["model_version"]) + "-diag-ep30-ema"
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
    transform = cnn_gru_eval_transform(size, IMAGENET_MEAN, IMAGENET_STD)
    print(f"Loaded ep30 EMA model ({run_cfg['architecture']}, {size}px)", flush=True)

    # Load val_select & val_calib
    manifest_rows = list(csv.DictReader(MANIFEST_V4.open(encoding="utf-8", newline="")))
    val_calib_rows = [r for r in manifest_rows if r["split"] == "val_calib"]
    val_select_rows = [r for r in manifest_rows if r["split"] == "val_select"]
    val_root = EXTRACT / "val_data"

    # Parity check: batch=16 vs batch=1 on first 3 val_calib images
    p3 = [val_root / r["path"] for r in val_calib_rows[:3]]
    l_batch = infer_logits_batched(model, transform, p3, batch_size=3, label="parity-b3")
    l_single = infer_logits_batched(model, transform, p3, batch_size=1, label="parity-b1")
    parity_diff = float(np.max(np.abs(l_batch - l_single)))
    print(f"Batch-vs-Single parity max_abs_diff = {parity_diff:.3e}", flush=True)
    assert parity_diff < 1e-5, f"Parity failed: {parity_diff}"

    # 1. val_calib -> calibration
    val_calib_logits = infer_logits_batched(
        model, transform, [val_root / r["path"] for r in val_calib_rows], batch_size=16, label="val_calib", cache_dir=DIAG_OUT
    )
    calib = calibrate_v4_ep30(val_calib_rows, val_calib_logits, exp_cfg)
    print("Calibration:", json.dumps(calib, indent=2), flush=True)
    temp = float(calib["temperature"])
    thresh = float(calib["chosen_diagnostic_threshold"])

    # 2. val_select -> Astra #9 diagnostics
    val_select_logits = infer_logits_batched(
        model, transform, [val_root / r["path"] for r in val_select_rows], batch_size=16, label="val_select", cache_dir=DIAG_OUT
    )
    sel_decoded = decode_predictions(
        val_select_rows, val_select_logits, model_version=model_version, temperature=temp, threshold=thresh
    )
    cal_decoded = decode_predictions(
        val_calib_rows, val_calib_logits, model_version=model_version, temperature=temp, threshold=thresh
    )
    diag_reports = colab_cells.build_phase3_diagnostic_reports(
        val_select_rows,
        [r["raw_top1"] for r in sel_decoded],
        val_calib_rows,
        [r["raw_top1"] for r in cal_decoded],
        [r["status"] == "ok" for r in cal_decoded],
        calib,
        classes=CLASSES,
    )
    for k, v in diag_reports.items():
        (DIAG_OUT / f"{k}.json").write_text(json.dumps(v, indent=2) + "\n", encoding="utf-8")

    # Detailed non-lab bacterial_spot breakdown on val_select (25 images)
    nl_bs_rows = [r for r in sel_decoded if r["class_id"] == "bacterial_spot" and r.get("domain") != "controlled"]
    nl_bs_breakdown = {
        "n": len(nl_bs_rows),
        "raw_pred_counts": dict(Counter(r["raw_top1"] for r in nl_bs_rows)),
        "by_source": {
            src: dict(Counter(r["raw_top1"] for r in nl_bs_rows if r.get("source") == src))
            for src in sorted({str(r.get("source")) for r in nl_bs_rows})
        },
        "status_counts": dict(Counter(r["status"] for r in nl_bs_rows)),
    }
    print("val_select non-lab BS (n=25) breakdown:", json.dumps(nl_bs_breakdown, indent=2), flush=True)

    # 3. 7 Holdout sets
    holdout_root = EXTRACT / "holdout"
    holdout_results: dict[str, Any] = {}

    def _run_csv_holdout(name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        ds_dir = holdout_root / name
        rows = list(csv.DictReader((ds_dir / "test.csv").open(encoding="utf-8", newline="")))
        logits = infer_logits_batched(
            model, transform, [ds_dir / r["path"] for r in rows], batch_size=16, label=name, cache_dir=DIAG_OUT
        )
        decoded = decode_predictions(
            rows, logits, model_version=model_version, temperature=temp, threshold=thresh
        )
        return summarize_rows(decoded), decoded

    # 3a. plantdisease (210)
    pd_sum, pd_rows = _run_csv_holdout("plantdisease")
    holdout_results["plantdisease"] = pd_sum

    # 3b. test.rar (229)
    rar_root = EXTRACT / "test_rar/test"
    rar_lookup: dict[tuple[str, str], Path] = {}
    for folder in sorted(p for p in rar_root.iterdir() if p.is_dir()):
        cls = RAR_FOLDER_ALIAS.get(folder.name, folder.name)
        for f in sorted(folder.iterdir()):
            if f.is_file():
                rar_lookup[(cls, f.name)] = f
    tagged_rows = list(
        csv.DictReader(
            (ROOT / "docs/progress/2026-11-26-g2-leaf-webtest/g2_preds_tagged.csv").open(
                encoding="utf-8", newline=""
            )
        )
    )
    rar_items = []
    for r in tagged_rows:
        p = rar_lookup[(r["truth"], r["file"])]
        rar_items.append(
            {
                "file": r["file"],
                "class_id": r["truth"],
                "tag": r["tag"],
                "rar_member": f"test/{p.parent.name}/{p.name}",
                "abs_path": str(p),
            }
        )
    rar_logits = infer_logits_batched(
        model, transform, [Path(x["abs_path"]) for x in rar_items], batch_size=16, label="test_rar", cache_dir=DIAG_OUT
    )
    rar_decoded = decode_predictions(
        rar_items, rar_logits, model_version=model_version, temperature=temp, threshold=thresh
    )
    slices = reg["registered_eval_slices"]
    tag_l_unexp_ids = set(slices["tag_L_unexposed"]["ids"])
    tag_l_clean_unexp_ids = set(slices["tag_L_clean_unexposed"]["ids"])
    holdout_results["test_rar"] = eval_test_rar(rar_decoded, tag_l_unexp_ids, tag_l_clean_unexp_ids)

    # 3c. slif (21)
    slif_csv = ROOT / "infra/derived/dinov2-next-test-v1/slif-bacterial-photo-intake.csv"
    slif_items = [
        {
            "file": Path(r["path"]).name,
            "class_id": r["class_id"],
            "source": "slif_tomato_v1",
            "domain": "field",
            "abs_path": str(ROOT / "infra/derived/dinov2-next-test-v1" / r["path"]),
        }
        for r in csv.DictReader(slif_csv.open(encoding="utf-8", newline=""))
    ]
    slif_logits = infer_logits_batched(
        model, transform, [Path(x["abs_path"]) for x in slif_items], batch_size=16, label="slif", cache_dir=DIAG_OUT
    )
    slif_decoded = decode_predictions(
        slif_items, slif_logits, model_version=model_version, temperature=temp, threshold=thresh
    )
    holdout_results["slif"] = {
        **summarize_rows(slif_decoded),
        "pred_dist": dict(Counter(r["raw_top1"] for r in slif_decoded)),
    }

    # 3d. ylcv_clean_holdout (15) + also evaluate G2_v3_B_recipe and G2_v2_full on these 15 images!
    ylcv_sum, ylcv_rows = _run_csv_holdout("ylcv_clean_holdout")
    ylcv_by_src = {}
    for src in sorted({str(r.get("source")) for r in ylcv_rows}):
        srows = [r for r in ylcv_rows if str(r.get("source")) == src]
        ylcv_by_src[src] = {
            "n": len(srows),
            "raw_correct": sum(r["raw_top1"] == r["class_id"] for r in srows),
            "accepted_correct": sum(r["status"] == "ok" and r["served"] == r["class_id"] for r in srows),
            "pred_dist": dict(Counter(r["raw_top1"] for r in srows)),
        }
    holdout_results["ylcv_clean_holdout"] = {**ylcv_sum, "descriptive_per_source": ylcv_by_src}

    ylcv_baselines: dict[str, Any] = {}
    for bname, mdir in (("G2_v3_B_recipe", V3_MODEL_DIR), ("G2_v2_full", V2_MODEL_DIR)):
        if mdir.is_dir():
            pred_obj = CnnGruPredictor(mdir, require_trained=True)
            b_rows = []
            for r in ylcv_rows:
                with Image.open(holdout_root / "ylcv_clean_holdout" / r["path"]) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    px = pred_obj._transform(im).unsqueeze(0)
                    with torch.inference_mode():
                        lg = 0.5 * (pred_obj._model(px).float() + pred_obj._model(px.flip(-1)).float())
                    pr = prediction_from_logits(
                        lg, pred_obj.model_version, temperature=pred_obj.temperature, threshold=pred_obj.threshold
                    )
                    probs = scaled_probabilities(lg.double().numpy(), pred_obj.temperature)[0]
                    b_rows.append(
                        {
                            **r,
                            "raw_top1": CLASSES[int(probs.argmax())],
                            "status": pr.status,
                            "served": pr.class_id or "",
                        }
                    )
            ylcv_baselines[bname] = {
                "n": len(b_rows),
                "raw_correct": sum(r["raw_top1"] == r["class_id"] for r in b_rows),
                "raw_accuracy": sum(r["raw_top1"] == r["class_id"] for r in b_rows) / len(b_rows),
                "pred_dist": dict(Counter(r["raw_top1"] for r in b_rows)),
            }

    # 3e. new_unseen_holdout (211 UAE)
    nuh_sum, nuh_rows = _run_csv_holdout("new_unseen_holdout")
    uae_bs_rows = [r for r in nuh_rows if r["class_id"] == "bacterial_spot"]
    uae_bs_to_sm = sum(r["raw_top1"] == "spider_mites" for r in uae_bs_rows)
    holdout_results["new_unseen_holdout"] = {
        **nuh_sum,
        "ci_mode": "N/A",
        "uae_bs_n": len(uae_bs_rows),
        "uae_bs_to_sm": uae_bs_to_sm,
        "uae_bs_pred_dist": dict(Counter(r["raw_top1"] for r in uae_bs_rows)),
    }

    # 3f. external (460 + external_unexposed 459)
    ext_sum, ext_rows = _run_csv_holdout("external")
    ext_unexp_ids = set(slices["external_unexposed"]["ids"])
    ext_unexp_rows = [r for r in ext_rows if r["path"] in ext_unexp_ids]
    tom2024_hlt = [r for r in ext_rows if r.get("source") == "tom2024" and r["class_id"] == "healthy"]
    taiwan_bs = [r for r in ext_rows if r.get("source") == "taiwan_tomato" and r["class_id"] == "bacterial_spot"]
    holdout_results["external"] = {
        **ext_sum,
        "external_unexposed": summarize_rows(ext_unexp_rows),
        "tom2024_hlt_n": len(tom2024_hlt),
        "tom2024_hlt_recall": sum(r["raw_top1"] == "healthy" for r in tom2024_hlt) / max(len(tom2024_hlt), 1),
        "tom2024_hlt_to_ylc": sum(r["raw_top1"] == "yellow_leaf_curl" for r in tom2024_hlt),
        "taiwan_bs_n": len(taiwan_bs),
        "taiwan_bs_recall": sum(r["raw_top1"] == "bacterial_spot" for r in taiwan_bs) / max(len(taiwan_bs), 1),
        "taiwan_bs_pred_dist": dict(Counter(r["raw_top1"] for r in taiwan_bs)),
    }

    # 3g. legacy (2,647)
    leg_sum, _ = _run_csv_holdout("legacy")
    holdout_results["legacy"] = leg_sum

    # 4. CPU latency (20 single images, 2 warmup)
    lat_paths = [Path(x["abs_path"]) for x in slif_items[:10]] + [
        holdout_root / "plantdisease" / r["path"] for r in pd_rows[:10]
    ]
    for p in lat_paths[:2]:
        with Image.open(p) as im:
            x = transform(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0)
            with torch.inference_mode():
                _ = 0.5 * (model(x).float() + model(x.flip(-1)).float())
    times_ms = []
    for p in lat_paths:
        ts = time.perf_counter()
        with Image.open(p) as im:
            x = transform(ImageOps.exif_transpose(im).convert("RGB")).unsqueeze(0)
            with torch.inference_mode():
                _ = 0.5 * (model(x).float() + model(x.flip(-1)).float())
        times_ms.append((time.perf_counter() - ts) * 1000.0)
    times_ms.sort()
    latency = {
        "n_images": len(times_ms),
        "input_size": size,
        "median_ms": round(statistics.median(times_ms), 2),
        "p95_ms": round(times_ms[min(len(times_ms) - 1, round(0.95 * (len(times_ms) - 1)))], 2),
    }

    # Pull v3 & v2 baselines from all-models-benchmark-v3.json
    v3_all = json.loads(V3_BENCH_JSON.read_text(encoding="utf-8"))
    baselines = {
        "G2_v3_B_recipe": v3_all["results"].get("G2_v3_B_recipe"),
        "G2_v2_full": v3_all["results"].get("G2_v2_full"),
        "ylcv_clean_holdout": ylcv_baselines,
    }

    out_payload = {
        "schema_version": 1,
        "verdict": "EXPLORATORY_HOLD_DIAGNOSTIC_ONLY",
        "source_checkpoint": str(LAST_PT),
        "source_epoch": 30,
        "source_variant": "ema",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "immutable_pins": immutables,
        "batch_vs_single_parity_max_abs_diff": parity_diff,
        "cpu_latency": latency,
        "calibration": calib,
        "val_select_nonlab_bs_25_breakdown": nl_bs_breakdown,
        "astra_diagnostics": {
            "val_select_pair_confusion_nonlab_directional": diag_reports["val_select_pair_confusion"]["nonlab"]["directional_pairs"],
            "val_calib_hard_oos_by_bucket": diag_reports["val_calib_hard_oos_by_bucket"],
        },
        "holdouts": holdout_results,
        "baselines": baselines,
    }
    out_json = THIS_DIR / "diag-ep30-ema-benchmark.json"
    out_json.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE in {out_payload['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
