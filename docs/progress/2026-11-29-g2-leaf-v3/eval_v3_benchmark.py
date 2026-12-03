"""Task 10 Phase 4 evaluation: 6-holdout benchmark, regime progression, paired CI, parity, latency, and Promotion Gate."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai.cnn_gru_inference import CnnGruPredictor, validate_cnn_gru_export
from ai.dinov3_inference import prediction_from_logits, scaled_probabilities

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
TOMATO_CLASSES = [
    "bacterial_spot",
    "early_blight",
    "healthy",
    "late_blight",
    "leaf_mold",
    "septoria_leaf_spot",
    "spider_mites",
    "yellow_leaf_curl",
]
RAR_FOLDER_ALIAS = {"yellow_leaf_curl_virus": "yellow_leaf_curl"}
P106_BYTE_SHA = "433799d809cbacc67b71f1aeb63828311ec0160df9b8794c953c068f4377ff16"
P106_ORIG_SHA = "c256a583dacb5c2747393b2820b4e5fb5aec08c54f930ad76ef3422d2153f48e"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_immutables() -> dict[str, str]:
    out: dict[str, str] = {}
    for name, (path, expected) in IMMUTABLE_PINS.items():
        got = sha256_file(path)
        assert got == expected, f"Immutable pin mismatch for {name} ({path}): {got} != {expected}"
        out[name] = got
    return out


def compute_macro_f1(truths: list[str], preds: list[str], labels: list[str] | None = None) -> tuple[float, dict[str, Any]]:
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
        per_class[cls] = {"support": sup, "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}
        if sup > 0:
            f1s.append(f1)
    return (sum(f1s) / len(f1s) if f1s else 0.0), per_class


def _pred_raw(row: dict[str, Any]) -> str:
    return str(row.get("raw_top1") or row.get("raw_prediction") or row.get("top1") or row.get("prediction") or "")


def _pred_status(row: dict[str, Any]) -> str:
    return str(row.get("status") or "")


def _pred_served(row: dict[str, Any]) -> str:
    if _pred_status(row) != "ok":
        return ""
    return str(row.get("served") or row.get("prediction") or row.get("class_id_pred") or _pred_raw(row))


def summarize_prediction_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    truths = [str(r["class_id"]) for r in rows]
    raw_preds = [_pred_raw(r) for r in rows]
    correct_raw = sum(t == p for t, p in zip(truths, raw_preds))
    all_mf1, per_class = compute_macro_f1(truths, raw_preds)

    pos_rows = [r for r in rows if r["class_id"] != "not_tomato_leaf"]
    neg_rows = [r for r in rows if r["class_id"] == "not_tomato_leaf"]
    pos_acc = [r for r in pos_rows if _pred_status(r) == "ok"]
    pos_acc_correct = sum(_pred_served(r) == r["class_id"] for r in pos_acc)
    neg_rejected = sum(_pred_status(r) != "ok" for r in neg_rows)

    field_rows = [r for r in pos_rows if r.get("domain") == "field"]
    field_truths = [str(r["class_id"]) for r in field_rows]
    field_preds = [_pred_raw(r) for r in field_rows]
    field_mf1, _ = compute_macro_f1(field_truths, field_preds) if field_rows else (None, {})
    field_acc = (sum(t == p for t, p in zip(field_truths, field_preds)) / len(field_rows)) if field_rows else None

    by_source: dict[str, Any] = {}
    src_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        src_groups[str(r.get("source", "unknown"))].append(r)
    for src, srows in sorted(src_groups.items()):
        st = [str(r["class_id"]) for r in srows]
        sp = [_pred_raw(r) for r in srows]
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


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_dinov2_csv(path: Path) -> list[dict[str, str]]:
    rows = load_csv_rows(path)
    out = []
    for r in rows:
        # Normalize dinov2 historic/taiwan CSV columns if needed
        item = dict(r)
        if "class_id" not in item and "true_class_id" in item:
            item["class_id"] = item["true_class_id"]
        if "raw_top1" not in item:
            item["raw_top1"] = item.get("raw_prediction") or item.get("top1_class_id") or item.get("prediction") or ""
        out.append(item)
    return out


def infer_image_list(
    predictor: CnnGruPredictor,
    items: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    classes = predictor._all_class_ids
    results: list[dict[str, Any]] = []
    for item in items:
        img_path = Path(item["abs_path"])
        img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        px = predictor._transform(img).unsqueeze(0)
        with torch.inference_mode():
            logits = (predictor._model(px).float() + predictor._model(px.flip(-1)).float()) / 2.0
        pred = prediction_from_logits(
            logits,
            predictor.model_version,
            temperature=predictor.temperature,
            threshold=predictor.threshold,
            classes=classes,
        )
        probs = scaled_probabilities(logits.double().numpy(), predictor.temperature)[0]
        top_i = int(probs.argmax())
        rec = dict(item)
        rec.update({
            "raw_top1": classes[top_i],
            "confidence": float(probs[top_i]),
            "status": pred.status,
            "prediction": pred.class_id or "",
            "served": pred.class_id or "",
        })
        results.append(rec)
    return results


def measure_cpu_latency(predictor: CnnGruPredictor, input_size: int, image_paths: list[Path], warmup: int = 2) -> dict[str, Any]:
    for p in image_paths[:warmup]:
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        predictor.predict(img)
    times_ms: list[float] = []
    for p in image_paths[:20]:
        t0 = time.perf_counter()
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        predictor.predict(img)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    p95_idx = min(len(times_ms) - 1, round(0.95 * (len(times_ms) - 1)))
    return {
        "n_images": len(times_ms),
        "input_size": int(input_size),
        "median_ms": round(statistics.median(times_ms), 2),
        "mean_ms": round(statistics.fmean(times_ms), 2),
        "p95_ms": round(times_ms[p95_idx], 2),
        "min_ms": round(times_ms[0], 2),
        "max_ms": round(times_ms[-1], 2),
    }


def verify_local_parity(predictor: CnnGruPredictor, parity_json_path: Path, png_dir: Path) -> dict[str, Any]:
    pdata = json.loads(parity_json_path.read_text(encoding="utf-8"))
    samples_out = []
    max_diff_vs_gpu = 0.0
    max_diff_vs_colab_cpu = 0.0
    all_status_match = True
    for s in pdata["samples"]:
        png_path = png_dir / s["png_name"]
        assert sha256_file(png_path) == s["png_sha256"], f"Parity PNG SHA mismatch: {png_path}"
        img = ImageOps.exif_transpose(Image.open(png_path)).convert("RGB")
        px = predictor._transform(img).unsqueeze(0)
        with torch.inference_mode():
            logits = (predictor._model(px).float() + predictor._model(px.flip(-1)).float()) / 2.0
        local_logits = logits[0].cpu().numpy().astype(np.float64)
        pred = predictor.predict(img)
        gpu_logits = np.asarray(s["gpu_logits_fp32"], dtype=np.float64)
        colab_cpu_logits = np.asarray(s["cpu_logits_fp32"], dtype=np.float64)
        diff_gpu = float(np.max(np.abs(local_logits - gpu_logits)))
        diff_cpu = float(np.max(np.abs(local_logits - colab_cpu_logits)))
        max_diff_vs_gpu = max(max_diff_vs_gpu, diff_gpu)
        max_diff_vs_colab_cpu = max(max_diff_vs_colab_cpu, diff_cpu)
        status_match = (pred.status == s["cpu_status"]) and (pred.class_id == s["cpu_class_id"])
        all_status_match = all_status_match and status_match
        samples_out.append({
            "png_name": s["png_name"],
            "dataset": s["dataset"],
            "local_status": pred.status,
            "local_class_id": pred.class_id,
            "colab_cpu_status": s["cpu_status"],
            "colab_cpu_class_id": s["cpu_class_id"],
            "status_and_class_match": status_match,
            "max_abs_diff_vs_colab_gpu": diff_gpu,
            "max_abs_diff_vs_colab_cpu": diff_cpu,
        })
    assert max_diff_vs_gpu < 1e-5, f"Local CPU vs Colab GPU parity failed: {max_diff_vs_gpu}"
    assert all_status_match, f"Local CPU status/class mismatch vs Colab CPU: {samples_out}"
    return {
        "colab_reported_max_abs_diff": float(pdata["max_abs_diff"]),
        "windows_cpu_vs_colab_gpu_max_abs_diff": max_diff_vs_gpu,
        "windows_cpu_vs_colab_cpu_max_abs_diff": max_diff_vs_colab_cpu,
        "all_5_status_and_class_match": all_status_match,
        "passed_lt_1e5": max_diff_vs_gpu < 1e-5,
        "samples": samples_out,
    }


def paired_group_bootstrap(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    key_fn: Any,
    group_fn: Any,
    metric_fn: Any,
    n_boot: int = 2000,
    seed: int = 20261130,
) -> dict[str, Any]:
    map_a = {key_fn(r): r for r in rows_a}
    map_b = {key_fn(r): r for r in rows_b}
    common_keys = sorted(set(map_a) & set(map_b))
    by_group: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for k in common_keys:
        ra, rb = map_a[k], map_b[k]
        by_group[str(group_fn(ra))].append((ra, rb))
    groups = sorted(by_group.keys())
    if len(groups) < 2:
        return {"status": "N/A", "reason": f"insufficient_groups ({len(groups)})", "n_common": len(common_keys), "n_groups": len(groups)}

    all_a = [map_a[k] for k in common_keys]
    all_b = [map_b[k] for k in common_keys]
    point_a = metric_fn(all_a)
    point_b = metric_fn(all_b)
    if point_a is None or point_b is None:
        return {"status": "N/A", "reason": "metric_undefined", "n_common": len(common_keys), "n_groups": len(groups)}

    rng = np.random.default_rng(seed)
    group_list = [by_group[g] for g in groups]
    n_g = len(group_list)
    deltas = []
    for _ in range(n_boot):
        idxs = rng.integers(0, n_g, size=n_g)
        sa, sb = [], []
        for idx in idxs:
            for ra, rb in group_list[idx]:
                sa.append(ra)
                sb.append(rb)
        ma, mb = metric_fn(sa), metric_fn(sb)
        if ma is not None and mb is not None:
            deltas.append(ma - mb)
    arr = np.asarray(deltas, dtype=np.float64)
    return {
        "n_common": len(common_keys),
        "n_groups": n_g,
        "model_a": float(point_a),
        "model_b": float(point_b),
        "delta": float(point_a - point_b),
        "ci95_low": float(np.percentile(arr, 2.5)),
        "ci95_high": float(np.percentile(arr, 97.5)),
    }


def load_historical_exposures() -> tuple[set[str], set[str], set[str]]:
    """Return (rar_exposed_byte_shas, rar_exposed_members, external_exposed_source_files)."""
    hc = json.loads(
        (ROOT / ".scratch/g2-leaf-v3-20261129/hash_screen_v4/historical-closures.json").read_text(encoding="utf-8")
    )
    rar_shas: set[str] = set()
    rar_members: set[str] = set()
    for row in hc["sheikh_rar_exclusions"]["excluded_rows"]:
        for m in row.get("rar_matches", []):
            if m.get("rar_byte_sha256"):
                rar_shas.add(m["rar_byte_sha256"])
            if m.get("rar_member"):
                rar_members.add(m["rar_member"].replace("\\", "/"))

    ext_labels: set[str] = set()
    ps_path = ROOT / ".scratch/g2-leaf-v3-20261129/manifests/plantseg_240_precheck.csv"
    with ps_path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            for col in ("hash_hits", "sift_hits"):
                raw = r.get(col) or "[]"
                if raw == "[]":
                    continue
                for m in json.loads(raw):
                    corpus = m.get("corpus")
                    lbl = str(m.get("label") or "").replace("\\", "/")
                    if corpus == "rar" and lbl:
                        rar_members.add(lbl)
                    elif corpus == "external" and lbl:
                        ext_labels.add(lbl)
    return rar_shas, rar_members, ext_labels


def find_external_exposed_sha256s(ext_labels: set[str]) -> set[str]:
    """Map external exposed source_file labels (e.g. taiwan.7z!.../Lb67.JPG) to byte sha256 via hash_screen_v4/images.csv."""
    if not ext_labels:
        return set()
    shas: set[str] = set()
    img_csv = ROOT / ".scratch/g2-leaf-v3-20261129/hash_screen_v4/images.csv"
    with img_csv.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("corpus") == "external":
                sf = (r.get("source_file") or "").replace("\\", "/")
                if sf in ext_labels or any(sf.endswith(lbl.split("!")[-1]) for lbl in ext_labels):
                    if r.get("byte_sha256"):
                        shas.add(r["byte_sha256"])
                    if r.get("original_sha256"):
                        shas.add(r["original_sha256"])
    return shas


def summarize_test_rar(rows: list[dict[str, Any]], exposed_shas: set[str], exposed_members: set[str]) -> dict[str, Any]:
    def _eval_subset(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        if not n:
            return {"n": 0}
        truths = [r["class_id"] for r in sub]
        preds = [r["raw_top1"] for r in sub]
        raw_correct = sum(t == p for t, p in zip(truths, preds))
        mf1, pc = compute_macro_f1(truths, preds)
        acc_rows = [r for r in sub if r["status"] == "ok"]
        acc_correct = sum(r["served"] == r["class_id"] for r in acc_rows)
        return {
            "n": n,
            "raw_correct": raw_correct,
            "raw_accuracy": raw_correct / n,
            "raw_macro_f1": mf1,
            "accepted_count": len(acc_rows),
            "coverage": len(acc_rows) / n,
            "accepted_correct": acc_correct,
            "selective_accuracy": (acc_correct / len(acc_rows)) if acc_rows else None,
            "per_class": pc,
        }

    def _is_exposed(r: dict[str, Any]) -> bool:
        return (r["byte_sha256"] in exposed_shas) or (r["rar_member"] in exposed_members)

    tag_l = [r for r in rows if r["tag"] == "L"]
    is_pv_sm = lambda r: r["class_id"] == "spider_mites" and "Com.G_SpM_FL" in r["file"]
    is_white_hlt = lambda r: r["class_id"] == "healthy"
    tag_l_controlled = [r for r in tag_l if is_pv_sm(r) or is_white_hlt(r)]
    tag_l_clean_138 = [r for r in tag_l if not (is_pv_sm(r) or is_white_hlt(r))]
    field_sm_19 = [r for r in tag_l if r["class_id"] == "spider_mites" and not is_pv_sm(r)]
    oos_56 = [r for r in rows if r["tag"] != "L"]

    all_unexposed = [r for r in rows if not _is_exposed(r)]
    tag_l_unexposed = [r for r in tag_l if not _is_exposed(r)]
    tag_l_clean_unexposed = [r for r in tag_l_clean_138 if not _is_exposed(r)]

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
        }

    return {
        "all_229": _eval_subset(rows),
        "tag_L_173": _eval_subset(tag_l),
        "tag_L_controlled_35": _eval_subset(tag_l_controlled),
        "tag_L_clean_138": _eval_subset(tag_l_clean_138),
        "all_unexposed": _eval_subset(all_unexposed),
        "tag_L_unexposed": _eval_subset(tag_l_unexposed),
        "tag_L_clean_unexposed": _eval_subset(tag_l_clean_unexposed),
        "exposed_count_all": len(rows) - len(all_unexposed),
        "exposed_count_tag_L": len(tag_l) - len(tag_l_unexposed),
        "field_spider_mites_L_19": {
            "n": len(field_sm_19),
            "raw_correct": sum(r["raw_top1"] == "spider_mites" for r in field_sm_19),
            "raw_recall": sum(r["raw_top1"] == "spider_mites" for r in field_sm_19) / max(len(field_sm_19), 1),
        },
        "out_of_scope_56": {
            "n": len(oos_56),
            "rejected_uncertain": oos_rej,
            "reject_rate": oos_rej / max(len(oos_56), 1),
            "raw_not_tomato_leaf": oos_raw_neg,
            "by_tag": dict(Counter(r["tag"] for r in oos_56)),
        },
        "tag_L_per_class": tag_l_per_class,
    }


def score_promotion_gate(
    exp_id: str,
    integrity: dict[str, Any],
    parity: dict[str, Any],
    latency: dict[str, Any],
    legacy: dict[str, Any],
    external: dict[str, Any],
    external_rows: list[dict[str, Any]],
    plantdisease: dict[str, Any],
    slif: dict[str, Any],
    new_unseen: dict[str, Any],
    v2_new_unseen: dict[str, Any],
    test_rar: dict[str, Any],
) -> dict[str, Any]:
    tom2024_hlt_rows = [r for r in external_rows if r["source"] == "tom2024" and r["class_id"] == "healthy"]
    tom2024_hlt_rec = sum(_pred_raw(r) == "healthy" for r in tom2024_hlt_rows) / max(len(tom2024_hlt_rows), 1)
    tom2024_hlt_to_ylc = sum(_pred_raw(r) == "yellow_leaf_curl" for r in tom2024_hlt_rows)

    taiwan_bs_rows = [r for r in external_rows if r["source"] == "taiwan_tomato" and r["class_id"] == "bacterial_spot"]
    taiwan_bs_rec = sum(_pred_raw(r) == "bacterial_spot" for r in taiwan_bs_rows) / max(len(taiwan_bs_rows), 1)

    pv_sm_rec = legacy["sources"]["plantvillage"]["per_class"]["spider_mites"]["recall"]
    pd_lb_rec = plantdisease["per_class"]["late_blight"]["recall"]
    pd_acc = plantdisease["all_accuracy"]
    rar_bs_rec = test_rar["tag_L_per_class"]["bacterial_spot"]["raw_recall"]
    rar_sls_rec = test_rar["tag_L_per_class"]["septoria_leaf_spot"]["raw_recall"]
    rar_sm_garden_correct = test_rar["field_spider_mites_L_19"]["raw_correct"]
    rar_sm_garden_rec = test_rar["field_spider_mites_L_19"]["raw_recall"]
    nuh_delta = new_unseen["all_macro_f1"] - v2_new_unseen["all_macro_f1"]
    lat_limit = 450.0 if latency["input_size"] >= 384 else 300.0

    checks = [
        {
            "id": "integrity_export",
            "category": "Toàn vẹn bundle & Parity",
            "passed": bool(integrity["validate_export_ok"] and integrity["bundle_mb"] <= 256.0 and parity["passed_lt_1e5"]),
            "value": f"export_ok={integrity['validate_export_ok']}, size={integrity['bundle_mb']:.1f}MB, parity={parity['windows_cpu_vs_colab_gpu_max_abs_diff']:.2e}",
            "threshold": "export_ok=True, <=256MB, parity<1e-5",
        },
        {
            "id": "val_select_guardrail",
            "category": "Toàn vẹn bundle & Parity",
            "passed": bool(integrity["guardrail_passed"] and integrity["support_nonlab_bs"] >= 25),
            "value": f"guardrail_passed={integrity['guardrail_passed']}, f1_nonlab_bs={integrity['f1_nonlab_bs']:.4f} (sup={integrity['support_nonlab_bs']})",
            "threshold": "guardrail_passed=True (f1_nonlab_bs>=0.55, sup>=25)",
        },
        {
            "id": "oos_safety",
            "category": "An toàn OOS (neg_reject)",
            "passed": bool(
                legacy["negative_rejection"] >= 0.95
                and external["negative_rejection"] >= 0.985
                and test_rar["out_of_scope_56"]["reject_rate"] >= 0.85
            ),
            "value": f"legacy={legacy['negative_rejection']:.4f}, ext={external['negative_rejection']:.4f}, rar_oos={test_rar['out_of_scope_56']['reject_rate']:.4f}",
            "threshold": "legacy>=0.95, ext>=0.985, rar_oos>=0.85",
        },
        {
            "id": "operating_point_coverage",
            "category": "Điểm vận hành & Độ phủ",
            "passed": bool(
                external["coverage"] >= 0.55
                and (external["accepted_positive_accuracy"] or 0.0) >= 0.80
                and legacy["coverage"] >= 0.65
                and (legacy["accepted_positive_accuracy"] or 0.0) >= 0.80
            ),
            "value": f"ext Cov={external['coverage']:.4f}/Sel={external['accepted_positive_accuracy']:.4f}; leg Cov={legacy['coverage']:.4f}/Sel={legacy['accepted_positive_accuracy']:.4f}",
            "threshold": "ext Cov>=0.55 & Sel>=0.80; leg Cov>=0.65 & Sel>=0.80",
        },
        {
            "id": "field_generalization",
            "category": "Thực địa tổng quát (external & tom2024)",
            "passed": bool(external["field_accuracy"] >= 0.74 and tom2024_hlt_rec >= 0.83 and tom2024_hlt_to_ylc <= 4),
            "value": f"ext_field={external['field_accuracy']:.4f}, tom2024_hlt={tom2024_hlt_rec:.4f}, HLT->YLC={tom2024_hlt_to_ylc}/77",
            "threshold": "ext_field>=0.74, tom2024_hlt>=0.83, HLT->YLC<=4/77",
        },
        {
            "id": "p1_bacterial_spot_field",
            "category": "P1 bacterial_spot ngoài trời",
            "passed": bool(taiwan_bs_rec >= 0.42 and slif["all_accuracy"] >= 0.45 and rar_bs_rec >= 0.42),
            "value": f"Taiwan={taiwan_bs_rec:.4f}, SLIF={slif['all_accuracy']:.4f} ({slif['correct_raw']}/21), rar_BS={rar_bs_rec:.4f} ({test_rar['tag_L_per_class']['bacterial_spot']['raw_correct']}/19)",
            "threshold": "Taiwan>=0.42, SLIF>=0.45 (>=10/21), rar_BS>=0.42 (>=8/19)",
        },
        {
            "id": "p2_spider_mites_field",
            "category": "P2 spider_mites ngoài trời",
            "passed": bool(rar_sm_garden_correct >= 4 and pv_sm_rec >= 0.95),
            "value": f"rar_garden={rar_sm_garden_correct}/19 ({rar_sm_garden_rec:.4f}), legacy_PV_SM={pv_sm_rec:.4f}",
            "threshold": "rar_garden>=4/19 (>=0.21) & legacy_PV_SM>=0.95",
        },
        {
            "id": "p3_late_vs_early_blight",
            "category": "P3 late_blight vs early_blight",
            "passed": bool(pd_lb_rec >= 0.50 and pd_acc >= 0.72),
            "value": f"plantdisease LB={pd_lb_rec:.4f}, all_acc={pd_acc:.4f}",
            "threshold": "plantdisease LB>=0.50 & all_acc>=0.72",
        },
        {
            "id": "p4_p5_no_legacy_regression",
            "category": "P4/P5 & Không hồi quy legacy",
            "passed": bool(legacy["field_accuracy"] >= 0.55 and rar_sls_rec >= 0.46 and nuh_delta >= 0.03),
            "value": f"leg_field={legacy['field_accuracy']:.4f}, rar_SLS={rar_sls_rec:.4f}, nuh_mF1_delta={nuh_delta:+.4f}",
            "threshold": "leg_field>=0.55, rar_SLS>=0.46, nuh_mF1>=G2_v2_full+0.03",
        },
        {
            "id": "cpu_desktop_latency",
            "category": "Độ trễ CPU desktop",
            "passed": bool(latency["median_ms"] <= lat_limit),
            "value": f"median={latency['median_ms']}ms (p95={latency['p95_ms']}ms, {latency['input_size']}px)",
            "threshold": f"<={lat_limit:.0f}ms ({latency['input_size']}px)",
        },
    ]
    passed_n = sum(1 for c in checks if c["passed"])
    return {
        "experiment_id": exp_id,
        "passed_count": passed_n,
        "total_count": len(checks),
        "all_passed": passed_n == len(checks),
        "decision": "PROMOTE_CANDIDATE" if passed_n == len(checks) else "HOLD_KEEP_V2",
        "extra_metrics": {
            "tom2024_healthy_recall": tom2024_hlt_rec,
            "tom2024_healthy_to_ylc": tom2024_hlt_to_ylc,
            "taiwan_bs_recall": taiwan_bs_rec,
            "legacy_pv_spider_mites_recall": pv_sm_rec,
            "new_unseen_mf1_delta_vs_v2_full": nuh_delta,
        },
        "checks": checks,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--test-rar-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(8)
    immutable_before = verify_immutables()

    train_dir = args.results_dir / "train"
    test_dir = args.results_dir / "test"
    frozen = json.loads((train_dir / "frozen-model.json").read_text(encoding="utf-8"))
    v2_bench = json.loads(
        (ROOT / "docs/progress/2026-11-28-g2-leaf-v2/all-models-benchmark.json").read_text(encoding="utf-8")
    )

    rar_exp_shas, rar_exp_members, ext_exp_labels = load_historical_exposures()
    ext_exp_shas = find_external_exposed_sha256s(ext_exp_labels)
    print(f"Historical exposure pins: rar_shas={len(rar_exp_shas)}, rar_members={len(rar_exp_members)}, ext_shas={len(ext_exp_shas)}")

    # Prepare SLIF (21), UAE new_unseen_holdout (211), and test.rar (229) item lists
    slif_csv = ROOT / "infra/derived/dinov2-next-test-v1/slif-bacterial-photo-intake.csv"
    slif_items = [
        {
            "file": Path(r["path"]).name,
            "class_id": r["class_id"],
            "source": "slif_tomato_v1",
            "domain": "field",
            "group": r["group_hint"],
            "abs_path": str(ROOT / "infra/derived/dinov2-next-test-v1" / r["path"]),
        }
        for r in load_csv_rows(slif_csv)
    ]
    assert len(slif_items) == 21, len(slif_items)

    nuh_csv = ROOT / ".scratch/g2-leaf-v3-20261129/manifests/new-unseen-holdout.csv"
    nuh_items = [
        {
            "file": Path(r["path"]).name,
            "path": r["path"],
            "sha256": r["sha256"],
            "class_id": r["class_id"],
            "source": r["source"],
            "domain": r["domain"],
            "group": r["group"],
            "abs_path": str(ROOT / r["local_path"]),
        }
        for r in load_csv_rows(nuh_csv)
    ]
    assert len(nuh_items) == 211, len(nuh_items)

    rar_root = args.test_rar_dir / "test" if (args.test_rar_dir / "test").is_dir() else args.test_rar_dir
    rar_lookup: dict[tuple[str, str], Path] = {}
    for folder in sorted(p for p in rar_root.iterdir() if p.is_dir()):
        cls = RAR_FOLDER_ALIAS.get(folder.name, folder.name)
        for f in sorted(folder.iterdir()):
            if f.is_file():
                rar_lookup[(cls, f.name)] = f
    tagged_rows = load_csv_rows(ROOT / "docs/progress/2026-11-26-g2-leaf-webtest/g2_preds_tagged.csv")
    rar_items = []
    for r in tagged_rows:
        p = rar_lookup[(r["truth"], r["file"])]
        rar_items.append({
            "file": r["file"],
            "class_id": r["truth"],
            "tag": r["tag"],
            "rar_member": f"test/{p.parent.name}/{p.name}",
            "byte_sha256": sha256_file(p),
            "abs_path": str(p),
        })
    assert len(rar_items) == 229, len(rar_items)

    latency_paths = [Path(x["abs_path"]) for x in slif_items[:10]] + [Path(x["abs_path"]) for x in nuh_items[:10]]

    # Load v3 predictors, verify bundle integrity, parity, latency, and run SLIF + test.rar
    v3_integrity: dict[str, Any] = {}
    v3_parity: dict[str, Any] = {}
    latency_report: dict[str, Any] = {}
    results: dict[str, dict[str, Any]] = {}
    per_model_csv_rows: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(dict)
    per_model_rar_rows: dict[str, list[dict[str, Any]]] = {}

    for exp in ("G2_v3_A_cont", "G2_v3_B_recipe"):
        mdir = train_dir / exp / "model"
        meta = validate_cnn_gru_export(mdir, require_trained=True)
        exp_frozen = frozen["experiments"][exp]
        file_shas = {}
        total_bytes = 0
        for fname in ("leaf-classifier.json", "model.safetensors", "cnn-gru-release.json"):
            fp = mdir / fname
            file_shas[fname] = sha256_file(fp)
            total_bytes += fp.stat().st_size
            assert file_shas[fname] == exp_frozen["sha256"][fname], f"Frozen SHA mismatch {exp}/{fname}"

        hist = json.loads((train_dir / exp / "history.json").read_text(encoding="utf-8"))
        calib = json.loads((train_dir / exp / "calibration.json").read_text(encoding="utf-8"))
        best_ep = exp_frozen["selected_epoch"]
        best_var = exp_frozen["selected_variant"]
        ep_row = next(r for r in hist if r["epoch"] == best_ep)
        sel_metrics = ep_row[best_var]
        max_bs_f1 = max(
            max(r.get("raw", {}).get("f1_nonlab_bs", 0.0) or 0.0, r.get("ema", {}).get("f1_nonlab_bs", 0.0) or 0.0)
            for r in hist
        )
        v3_integrity[exp] = {
            "validate_export_ok": True,
            "model_version": meta["model_version"],
            "input_size": int(meta["size"]),
            "bundle_bytes": total_bytes,
            "bundle_mb": total_bytes / (1024 * 1024),
            "sha256_matches_frozen": True,
            "selected_epoch": best_ep,
            "selected_variant": best_var,
            "s_select": sel_metrics["s_select"],
            "guardrail_passed": bool(exp_frozen["guardrail_passed"]),
            "f1_nonlab_bs": sel_metrics["f1_nonlab_bs"],
            "precision_nonlab_bs": sel_metrics["precision_nonlab_bs"],
            "recall_nonlab_bs": sel_metrics["recall_nonlab_bs"],
            "support_nonlab_bs": sel_metrics["support_nonlab_bs"],
            "max_f1_nonlab_bs_any_epoch": max_bs_f1,
            "recall_nonlab_healthy": sel_metrics["recall_nonlab_healthy"],
            "recall_negative": sel_metrics["recall_negative"],
            "tomato_macro_f1": sel_metrics["tomato_macro_f1"],
            "temperature": calib["temperature"],
            "threshold": calib["threshold"],
            "negative_rejection_rate_at_threshold": calib.get("negative_rejection_rate_at_threshold"),
            "risk_coverage_curve": calib.get("risk_coverage_curve"),
        }

        print(f"Loading {exp} ({meta['size']}px)...")
        pred = CnnGruPredictor(mdir)
        v3_parity[exp] = verify_local_parity(pred, test_dir / exp / "parity-png-fp32.json", test_dir / "parity-png")
        print(f"  parity OK: {v3_parity[exp]['windows_cpu_vs_colab_gpu_max_abs_diff']:.2e}")
        latency_report[exp] = measure_cpu_latency(pred, int(meta["size"]), latency_paths)
        print(f"  latency: median={latency_report[exp]['median_ms']}ms")

        results[exp] = {}
        for ds in ("legacy", "external", "plantdisease", "new_unseen_holdout"):
            rows = load_csv_rows(test_dir / exp / f"{exp}-{ds}-predictions.csv")
            per_model_csv_rows[exp][ds] = rows
            results[exp][ds] = summarize_prediction_rows(rows)
        assert results[exp]["legacy"]["n"] == 2647
        assert results[exp]["external"]["n"] == 460
        assert results[exp]["plantdisease"]["n"] == 210
        assert results[exp]["new_unseen_holdout"]["n"] == 211

        # P106 exclusion on legacy + unexposed clean slice on external
        leg_no_p106 = [r for r in per_model_csv_rows[exp]["legacy"] if r["sha256"] not in (P106_BYTE_SHA, P106_ORIG_SHA)]
        assert len(leg_no_p106) == 2646, f"P106 not found in {exp} legacy"
        results[exp]["legacy_minus_P106"] = summarize_prediction_rows(leg_no_p106)
        ext_unexp = [r for r in per_model_csv_rows[exp]["external"] if r["sha256"] not in ext_exp_shas]
        results[exp]["external_unexposed"] = summarize_prediction_rows(ext_unexp)

        print(f"  evaluating SLIF (21) & test.rar (229) for {exp}...")
        slif_preds = infer_image_list(pred, slif_items)
        per_model_csv_rows[exp]["slif"] = slif_preds
        results[exp]["slif"] = summarize_prediction_rows(slif_preds)

        rar_preds = infer_image_list(pred, rar_items)
        per_model_rar_rows[exp] = rar_preds
        results[exp]["test_rar"] = summarize_test_rar(rar_preds, rar_exp_shas, rar_exp_members)

    # Evaluate on-disk historical baselines on new_unseen_holdout (and G2_v2_full on test.rar for shared unexposed slice)
    baseline_dirs = {
        "G2_v2_full": ROOT / ".scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_full/model",
        "G2_v2_base": ROOT / ".scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_base/model",
        "G2": ROOT / "ai/artifacts/cnn-bigru-20261118-g2-convnext_tiny_axial_bigru",
    }
    v2_test_dir = ROOT / ".scratch/g2-leaf-v2-20261128/colab-results/extracted/test"

    for mname in ("G2_v2_full", "G2_v2_base", "G2"):
        results[mname] = dict(v2_bench["results"][mname])
        if mname in ("G2_v2_full", "G2_v2_base"):
            for ds in ("legacy", "external", "plantdisease"):
                rows = load_csv_rows(v2_test_dir / mname / f"{mname}-{ds}-predictions.csv")
                per_model_csv_rows[mname][ds] = rows
                results[mname][ds] = summarize_prediction_rows(rows)
            leg_no_p106 = [r for r in per_model_csv_rows[mname]["legacy"] if r["sha256"] not in (P106_BYTE_SHA, P106_ORIG_SHA)]
            assert len(leg_no_p106) == 2646
            results[mname]["legacy_minus_P106"] = summarize_prediction_rows(leg_no_p106)
            ext_unexp = [r for r in per_model_csv_rows[mname]["external"] if r["sha256"] not in ext_exp_shas]
            results[mname]["external_unexposed"] = summarize_prediction_rows(ext_unexp)

        print(f"Loading baseline {mname} for new_unseen_holdout (211)...")
        bmeta = validate_cnn_gru_export(baseline_dirs[mname], require_trained=True)
        pred = CnnGruPredictor(baseline_dirs[mname])
        if mname == "G2_v2_full":
            latency_report[mname] = measure_cpu_latency(pred, int(bmeta["size"]), latency_paths)
            print(f"  {mname} latency: median={latency_report[mname]['median_ms']}ms")
        nuh_preds = infer_image_list(pred, nuh_items)
        per_model_csv_rows[mname]["new_unseen_holdout"] = nuh_preds
        results[mname]["new_unseen_holdout"] = summarize_prediction_rows(nuh_preds)

        if mname == "G2_v2_full":
            print("  evaluating G2_v2_full on SLIF (21) & test.rar (229) for paired CI & shared unexposed slice...")
            slif_preds = infer_image_list(pred, slif_items)
            per_model_csv_rows[mname]["slif"] = slif_preds
            results[mname]["slif"] = summarize_prediction_rows(slif_preds)
            rar_preds = infer_image_list(pred, rar_items)
            per_model_rar_rows[mname] = rar_preds
            results[mname]["test_rar"] = summarize_test_rar(rar_preds, rar_exp_shas, rar_exp_members)

    # Retired baselines (reuse v2 benchmark + saved DINOv2 CSVs where available)
    for mname in ("DINOv2 v1 280", "G1", "G3"):
        results[mname] = dict(v2_bench["results"][mname])
        results[mname]["new_unseen_holdout"] = {"status": "N/A (weights retired)"}
    dino_leg = load_dinov2_csv(ROOT / "infra/derived/benchmark-completion-20261112/colab-results/results/dinov2-v1-280-historic-predictions.csv")
    dino_ext = load_dinov2_csv(ROOT / "infra/derived/benchmark-completion-20261112/colab-results/results/dinov2-v1-280-taiwan-predictions.csv")
    per_model_csv_rows["DINOv2 v1 280"]["legacy"] = dino_leg
    per_model_csv_rows["DINOv2 v1 280"]["external"] = dino_ext
    dino_no_p106 = [r for r in dino_leg if r.get("sha256") not in (P106_BYTE_SHA, P106_ORIG_SHA)]
    if len(dino_no_p106) == 2646:
        results["DINOv2 v1 280"]["legacy_minus_P106"] = summarize_prediction_rows(dino_no_p106)

    # Multi-regime progression breakdown
    regimes: dict[str, dict[str, Any]] = {}
    for mname in ("G2_v3_B_recipe", "G2_v3_A_cont", "G2_v2_full", "G2_v2_base", "G2", "DINOv2 v1 280", "G1", "G3"):
        r = results[mname]
        leg_rows = per_model_csv_rows.get(mname, {}).get("legacy")
        ext_rows = per_model_csv_rows.get(mname, {}).get("external")
        taiwan_ctrl = None
        if ext_rows:
            tc_rows = [x for x in ext_rows if x.get("source") == "taiwan_tomato" and x.get("domain") != "field"]
            taiwan_ctrl = summarize_prediction_rows(tc_rows)
        pv_src = r.get("legacy", {}).get("sources", {}).get("plantvillage")
        ghana_src = r.get("legacy", {}).get("sources", {}).get("ghana_ccmt")
        imtiaz_src = r.get("legacy", {}).get("sources", {}).get("imtiaz")
        rachin_src = r.get("legacy", {}).get("sources", {}).get("rachin")
        plantdoc_src = r.get("legacy", {}).get("sources", {}).get("plantdoc")
        regimes[mname] = {
            "level1_single_leaf_simple_bg": {
                "plantvillage_600": pv_src,
                "plantdisease_210": r.get("plantdisease"),
                "taiwan_controlled_251": taiwan_ctrl,
                "test_rar_controlled_35": r.get("test_rar", {}).get("tag_L_controlled_35"),
            },
            "level2_greenhouse_semi_controlled": {
                "new_unseen_holdout_uae_211": r.get("new_unseen_holdout"),
                "ghana_ccmt_345": ghana_src,
                "imtiaz_18": imtiaz_src,
            },
            "level3_multi_leaf_complex_field": {
                "legacy_field_1730_acc": r.get("legacy", {}).get("field_accuracy"),
                "legacy_field_1730_mf1": r.get("legacy", {}).get("field_macro_f1"),
                "rachin_1367": rachin_src,
                "plantdoc_21": plantdoc_src,
                "external_field_139_acc": r.get("external", {}).get("field_accuracy"),
                "external_field_139_mf1": r.get("external", {}).get("field_macro_f1"),
                "slif_21": r.get("slif"),
                "test_rar_tag_L_173": r.get("test_rar", {}).get("tag_L_173"),
                "test_rar_tag_L_clean_138": r.get("test_rar", {}).get("tag_L_clean_138"),
                "test_rar_tag_L_unexposed": r.get("test_rar", {}).get("tag_L_unexposed"),
                "test_rar_spider_mites_garden_19": r.get("test_rar", {}).get("field_spider_mites_L_19"),
            },
            "level4_oos_rejection_safety": {
                "legacy_neg_296": r.get("legacy", {}).get("negative_rejection"),
                "legacy_neg_minus_P106_295": r.get("legacy_minus_P106", {}).get("negative_rejection") if "legacy_minus_P106" in r else None,
                "external_neg_tom2024_70": r.get("external", {}).get("negative_rejection"),
                "test_rar_oos_56": r.get("test_rar", {}).get("out_of_scope_56"),
            },
        }
        del leg_rows

    # Paired group bootstrap 95% CI
    def _acc(rows: list[dict[str, Any]]) -> float | None:
        return (sum(_pred_raw(x) == x["class_id"] for x in rows) / len(rows)) if rows else None

    def _field_acc(rows: list[dict[str, Any]]) -> float | None:
        fr = [x for x in rows if x["class_id"] != "not_tomato_leaf" and x.get("domain") == "field"]
        return (sum(_pred_raw(x) == x["class_id"] for x in fr) / len(fr)) if fr else None

    def _sel_acc(rows: list[dict[str, Any]]) -> float | None:
        pr = [x for x in rows if x["class_id"] != "not_tomato_leaf" and _pred_status(x) == "ok"]
        return (sum(_pred_served(x) == x["class_id"] for x in pr) / len(pr)) if pr else None

    paired_ci: dict[str, Any] = {"new_unseen_holdout": "N/A (single group: ad_uae:greenhouse_holdout)"}
    pairs_to_compare = [
        ("G2_v3_B_recipe", "G2_v2_full"),
        ("G2_v3_A_cont", "G2_v2_full"),
        ("G2_v3_B_recipe", "G2_v3_A_cont"),
    ]
    for ds in ("legacy", "external", "plantdisease"):
        paired_ci[ds] = {}
        for ma, mb in pairs_to_compare:
            ra = per_model_csv_rows[ma][ds]
            rb = per_model_csv_rows[mb][ds]
            paired_ci[ds][f"{ma}_minus_{mb}"] = {
                "all_accuracy": paired_group_bootstrap(ra, rb, lambda x: x["sha256"], lambda x: x["group"], _acc),
                "field_accuracy": paired_group_bootstrap(ra, rb, lambda x: x["sha256"], lambda x: x["group"], _field_acc),
                "selective_accuracy": paired_group_bootstrap(ra, rb, lambda x: x["sha256"], lambda x: x["group"], _sel_acc),
            }
    # SLIF & test.rar paired bootstrap (each photo is an independent group)
    paired_ci["slif"] = {}
    paired_ci["test_rar_tag_L_unexposed"] = {}
    for ma, mb in pairs_to_compare:
        paired_ci["slif"][f"{ma}_minus_{mb}"] = paired_group_bootstrap(
            per_model_csv_rows[ma]["slif"],
            per_model_csv_rows[mb]["slif"],
            lambda x: x["file"],
            lambda x: x["file"],
            _acc,
        )
        ra_u = [x for x in per_model_rar_rows[ma] if x["tag"] == "L" and x["byte_sha256"] not in rar_exp_shas and x["rar_member"] not in rar_exp_members]
        rb_u = [x for x in per_model_rar_rows[mb] if x["tag"] == "L" and x["byte_sha256"] not in rar_exp_shas and x["rar_member"] not in rar_exp_members]
        paired_ci["test_rar_tag_L_unexposed"][f"{ma}_minus_{mb}"] = paired_group_bootstrap(
            ra_u, rb_u, lambda x: (x["class_id"], x["file"]), lambda x: (x["class_id"], x["file"]), _acc
        )

    # Promotion Gate evaluation
    promotion_gate = {}
    for exp in ("G2_v3_A_cont", "G2_v3_B_recipe"):
        promotion_gate[exp] = score_promotion_gate(
            exp_id=exp,
            integrity=v3_integrity[exp],
            parity=v3_parity[exp],
            latency=latency_report[exp],
            legacy=results[exp]["legacy"],
            external=results[exp]["external"],
            external_rows=per_model_csv_rows[exp]["external"],
            plantdisease=results[exp]["plantdisease"],
            slif=results[exp]["slif"],
            new_unseen=results[exp]["new_unseen_holdout"],
            v2_new_unseen=results["G2_v2_full"]["new_unseen_holdout"],
            test_rar=results[exp]["test_rar"],
        )

    overall_decision = (
        "PROMOTE_CANDIDATE"
        if any(v["all_passed"] for v in promotion_gate.values())
        else "HOLD_KEEP_V2"
    )
    immutable_after = verify_immutables()
    assert immutable_before == immutable_after

    payload = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "immutable_pins": immutable_after,
        "overall_promotion_decision": overall_decision,
        "v3_integrity": v3_integrity,
        "v3_parity": v3_parity,
        "cpu_latency": latency_report,
        "promotion_gate": promotion_gate,
        "paired_bootstrap_95ci": paired_ci,
        "regimes": regimes,
        "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nDONE in {payload['elapsed_sec']}s -> {args.out_json}")
    print(f"Overall Promotion Decision: {overall_decision}")
    for exp in ("G2_v3_A_cont", "G2_v3_B_recipe"):
        pg = promotion_gate[exp]
        print(f"  {exp}: {pg['decision']} ({pg['passed_count']}/{pg['total_count']} checks passed)")
        for c in pg["checks"]:
            mark = "PASS" if c["passed"] else "FAIL"
            print(f"    [{mark}] {c['id']}: {c['value']} (req: {c['threshold']})")


if __name__ == "__main__":
    main()
