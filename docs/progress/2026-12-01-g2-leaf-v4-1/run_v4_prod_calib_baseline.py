"""Run v4 ep30 EMA through the exact production calibration path in ai/cnn_gru_train.py.

Produces a side-by-side comparison of eval_v4_diag_ep30.py (all-samples T, unweighted scope)
vs trainer_production_path (in-domain T + calib_domain_weights + Fraction per-source coverage),
writing intermediate files strictly under .scratch/g2-leaf-v4-1-20261201/v4_prod_calib_diag/
and preserving EXPLORATORY_HOLD.
"""

from __future__ import annotations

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

PRESERVED_DIR = ROOT / ".scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema"
LAST_PT = PRESERVED_DIR / "last.pt"
PRESERVED_CALIB_JSON = PRESERVED_DIR / "calibration.json"
MANIFEST_V4 = ROOT / ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv"
REG_V4_JSON = ROOT / "docs/progress/2026-11-30-g2-leaf-v4/registration-v4.json"
COLAB_INPUT_ZIP = ROOT / "infra/derived/dinov3-colab-v1/dinov3-colab-input.zip"

DIAG_SCRATCH = ROOT / ".scratch/g2-leaf-v4-1-20261201/v4_prod_calib_diag"
OUT_JSON = ROOT / "docs/progress/2026-12-01-g2-leaf-v4-1/v4-ep30-production-calib-baseline.json"


def _load_image_bytes(rel_path: str, zf: zipfile.ZipFile, znames: set[str]) -> bytes:
    disk_path = ROOT / rel_path
    if disk_path.is_file():
        return disk_path.read_bytes()
    for candidate in (f"data/{rel_path}", rel_path):
        if candidate in znames:
            return zf.read(candidate)
    raise FileNotFoundError(f"val_calib image not found on disk or zip: {rel_path}")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _collect_val_calib_logits(
    model: torch.nn.Module,
    transform: Any,
    val_calib_rows: list[dict[str, str]],
    *,
    cache_path: Path,
    checkpoint_path: Path = LAST_PT,
    manifest_path: Path = MANIFEST_V4,
    variant: str = "ema",
    batch_size: int = 16,
) -> NDArray[np.float64]:
    row_order_hash = hashlib.sha256(
        "\n".join(f"{r['path']}:{r['sha256']}" for r in val_calib_rows).encode("utf-8")
    ).hexdigest()
    expected_meta = {
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "manifest_sha256": _sha256_file(manifest_path),
        "val_calib_row_sha256_order_hash": row_order_hash,
        "variant": variant,
        "shape": [len(val_calib_rows), len(CLASSES)],
    }
    meta_path = cache_path.with_suffix(".meta.json")
    if cache_path.is_file() and meta_path.is_file():
        try:
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached_meta = {}
        if cached_meta == expected_meta:
            arr = np.load(cache_path)
            if arr.shape == (len(val_calib_rows), len(CLASSES)):
                print(f"[val_calib] loaded SHA-verified cached logits {arr.shape}", flush=True)
                return np.asarray(arr, dtype=np.float64)
        print("[val_calib] cache metadata mismatch; recomputing logits...", flush=True)

    t0 = time.perf_counter()
    chunks: list[NDArray[np.float64]] = []
    n = len(val_calib_rows)
    with zipfile.ZipFile(COLAB_INPUT_ZIP, "r") as zf:
        znames = set(zf.namelist())
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                batch_rows = val_calib_rows[start : start + batch_size]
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
                        f"[val_calib] {done}/{n} ({done / max(el, 1e-6):.1f} img/s, {el:.1f}s)",
                        flush=True,
                    )

    out = np.concatenate(chunks, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, out)
    tmp_meta = meta_path.with_name(meta_path.name + ".pending")
    tmp_meta.write_text(json.dumps(expected_meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return out


def _eval_bucket_and_source_metrics(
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

    if threshold is not None:
        accepted = acceptance_mask(logits_np, temperature, threshold, negative_class_index=neg_idx)
    else:
        accepted = np.zeros(len(val_calib_rows), dtype=bool)

    # Per-bucket negative rejection + raw negative recall (F/S/M/X/baseline)
    bucket_rows: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(val_calib_rows):
        if targets[idx] == neg_idx:
            bucket = (r.get("oos_bucket") or "").strip() or "baseline"
            bucket_rows[bucket].append(idx)

    per_bucket: dict[str, dict[str, Any]] = {}
    for bucket in sorted(bucket_rows):
        idxs = bucket_rows[bucket]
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
    neg_total = len(neg_idxs)
    neg_rej_total = (
        int(sum(not bool(accepted[i]) for i in neg_idxs)) if threshold is not None else None
    )
    raw_neg_tp = int(sum(int(raw_top1[i]) == neg_idx for i in neg_idxs))

    # Per-source positive coverage (all positives and non-lab positives)
    pos_by_src: dict[str, list[int]] = defaultdict(list)
    nonlab_by_src: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(val_calib_rows):
        if targets[idx] != neg_idx:
            src = str(r.get("source") or "")
            pos_by_src[src].append(idx)
            if str(r.get("domain") or "") != "controlled":
                nonlab_by_src[src].append(idx)

    per_source_pos_cov: dict[str, dict[str, Any]] = {}
    for src, idxs in sorted(pos_by_src.items()):
        acc_cnt = int(sum(bool(accepted[i]) for i in idxs)) if threshold is not None else None
        per_source_pos_cov[src] = {
            "count": len(idxs),
            "accepted": acc_cnt,
            "coverage": round(acc_cnt / len(idxs), 6) if acc_cnt is not None else None,
            "is_nonlab_present": src in nonlab_by_src,
        }

    if threshold is not None and nonlab_by_src:
        weighted_nonlab_cov = float(
            sum(
                Fraction(sum(bool(accepted[i]) for i in idxs), len(nonlab_by_src) * len(idxs))
                for idxs in nonlab_by_src.values()
            )
        )
        nonlab_all_idxs = [i for idxs in nonlab_by_src.values() for i in idxs]
        unweighted_nonlab_cov = float(
            sum(bool(accepted[i]) for i in nonlab_all_idxs) / len(nonlab_all_idxs)
        )
    else:
        weighted_nonlab_cov = None
        unweighted_nonlab_cov = None

    return {
        "per_bucket_rejection": per_bucket,
        "raw_neg": {
            "count": neg_total,
            "raw_negative_tp": raw_neg_tp,
            "raw_negative_recall": round(raw_neg_tp / neg_total, 6) if neg_total else None,
            "rejected_at_threshold": neg_rej_total,
            "neg_rej_rate": round(neg_rej_total / neg_total, 6)
            if (neg_rej_total is not None and neg_total)
            else None,
        },
        "weighted_nonlab_positive_coverage": weighted_nonlab_cov,
        "unweighted_nonlab_positive_coverage": unweighted_nonlab_cov,
        "per_source_positive_coverage": per_source_pos_cov,
    }


def _run_legacy_diag_calib(
    val_calib_rows: list[dict[str, str]],
    logits_np: NDArray[np.float64],
    exp_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Reproduce eval_v4_diag_ep30.py's all-samples, unweighted calibration path."""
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
    tau_cov: float | None
    try:
        tau_cov = float(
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
        status = "COVERAGE_UNATTAINABLE"
        chosen = float(tau_neg) if tau_neg is not None else 0.5
        feasible = None
    elif tau_neg is None:
        status = "NEGATIVE_REJECTION_UNATTAINABLE"
        chosen = float(tau_cov)
        feasible = None
    elif tau_neg <= tau_cov:
        status = "OK"
        chosen = float(max(tau_neg, tau_cov))
        feasible = [float(tau_neg), float(tau_cov)]
    else:
        status = "INFEASIBLE_BOTH"
        chosen = float(tau_neg)
        feasible = None

    metrics = _eval_bucket_and_source_metrics(
        val_calib_rows, logits_np, temperature=temperature, threshold=chosen
    )
    return {
        "method": "eval_v4_diag_ep30.py (all-samples T, sample_weights=None, unweighted scope)",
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


def main() -> None:
    torch.set_num_threads(6)
    DIAG_SCRATCH.mkdir(parents=True, exist_ok=True)

    reg = json.loads(REG_V4_JSON.read_text(encoding="utf-8"))
    exp_cfg = reg["experiments"]["G2_v4_B_fresh384"]
    preserved_calib = json.loads(PRESERVED_CALIB_JSON.read_text(encoding="utf-8"))

    ckpt = torch.load(LAST_PT, map_location="cpu", weights_only=False)
    assert int(ckpt["epoch"]) == 30, f"Expected epoch 30, got {ckpt['epoch']}"
    run_cfg = ckpt["run"]
    size = int(run_cfg["size"])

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

    manifest_rows = list(csv.DictReader(MANIFEST_V4.open(encoding="utf-8", newline="")))
    val_calib_rows = [r for r in manifest_rows if r["split"] == "val_calib"]
    assert len(val_calib_rows) == 1501, f"Expected 1501 val_calib rows, got {len(val_calib_rows)}"

    logits_np = _collect_val_calib_logits(
        model,
        transform,
        val_calib_rows,
        cache_path=DIAG_SCRATCH / "logits_val_calib.npy",
    )

    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    targets_np = np.array([class_to_idx[r["class_id"]] for r in val_calib_rows], dtype=np.int64)
    domains = [str(r.get("domain") or "") for r in val_calib_rows]
    sources = [str(r.get("source") or "") for r in val_calib_rows]

    # 1. Legacy diagnostic path (reproduces preserved calibration.json)
    diag_res = _run_legacy_diag_calib(val_calib_rows, logits_np, exp_cfg)
    temp_diff = abs(diag_res["temperature"] - float(preserved_calib["temperature"]))
    assert temp_diff < 1e-4, f"Legacy T reproduction drift: {temp_diff}"

    # 2. Exact production calibration path via ai.cnn_gru_train.calibrate_and_export
    trainer_out_dir = DIAG_SCRATCH / "trainer_prod_export"
    prod_summary = calibrate_and_export(
        model,
        logits_np,
        targets_np,
        trainer_out_dir,
        model_version="g2-leaf-v4-20261130-ep30-ema-prod-calib-diag",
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

    prod_thresh = (
        float(prod_summary["threshold"]) if prod_summary.get("threshold") is not None else None
    )
    prod_metrics = _eval_bucket_and_source_metrics(
        val_calib_rows,
        logits_np,
        temperature=float(prod_summary["temperature"]),
        threshold=prod_thresh,
    )
    prod_res: dict[str, Any] = {
        "method": "ai.cnn_gru_train.calibrate_and_export (in-domain T + calib_domain_weights + Fraction per-source coverage)",
        "temperature": float(prod_summary["temperature"]),
        "nll_before": float(prod_summary["nll_before"]),
        "nll_after": float(prod_summary["nll_after"]),
        "at_bound": bool(prod_summary["at_bound"]),
        "tau_neg": prod_summary.get("tau_neg"),
        "tau_cov": prod_summary.get("tau_cov"),
        "feasible_interval": prod_summary.get("feasible_interval"),
        "chosen_threshold": prod_thresh,
        "calibration_status": prod_summary["calibration_status"],
        "hold": bool(prod_summary.get("hold", False)),
        "hold_detail": prod_summary.get("hold_detail"),
        "trainer_in_domain_coverage": prod_summary.get("in_domain_coverage"),
        "trainer_weighted_nonlab_coverage": prod_summary.get("weighted_nonlab_coverage"),
        "trainer_negative_rejection_rate": prod_summary.get("negative_rejection_rate"),
        "trainer_per_source_coverage": prod_summary.get("per_source_coverage"),
        **prod_metrics,
    }

    report = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "model_source": {
            "checkpoint": ".scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/last.pt",
            "epoch": 30,
            "variant": "ema",
            "architecture": str(run_cfg["architecture"]),
            "eval_size": size,
            "exploratory_hold_preserved": True,
        },
        "manifest": {
            "path": ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv",
            "val_calib_rows": len(val_calib_rows),
            "in_domain_rows": int((targets_np != class_to_idx["not_tomato_leaf"]).sum()),
            "negative_rows": int((targets_np == class_to_idx["not_tomato_leaf"]).sum()),
        },
        "calibration_config": {
            "calib_domain_weights": exp_cfg["calib_domain_weights"],
            "threshold_scope": exp_cfg["threshold_scope"],
            "target_coverage": exp_cfg["target_coverage"],
            "min_neg_rejection": exp_cfg["min_neg_rejection"],
        },
        "preserved_diag_reproduction_check": {
            "preserved_T": float(preserved_calib["temperature"]),
            "reproduced_diag_T": diag_res["temperature"],
            "abs_diff_T": temp_diff,
            "preserved_tau_neg": float(preserved_calib["tau_neg"]),
            "reproduced_diag_tau_neg": diag_res["tau_neg"],
            "preserved_tau_cov": float(preserved_calib["tau_cov"]),
            "reproduced_diag_tau_cov": diag_res["tau_cov"],
        },
        "comparison": {
            "eval_v4_diag_ep30": diag_res,
            "trainer_production_path": prod_res,
            "deltas_prod_minus_diag": {
                "temperature": prod_res["temperature"] - diag_res["temperature"],
                "tau_neg": (
                    (prod_res["tau_neg"] - diag_res["tau_neg"])
                    if (prod_res["tau_neg"] is not None and diag_res["tau_neg"] is not None)
                    else None
                ),
                "tau_cov": (
                    (prod_res["tau_cov"] - diag_res["tau_cov"])
                    if (prod_res["tau_cov"] is not None and diag_res["tau_cov"] is not None)
                    else None
                ),
                "status_changed": prod_res["calibration_status"] != diag_res["calibration_status"],
            },
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {OUT_JSON}", flush=True)
    print(
        json.dumps(
            {
                "diag": {
                    k: diag_res[k]
                    for k in ("temperature", "tau_neg", "tau_cov", "calibration_status")
                },
                "prod": {
                    k: prod_res[k]
                    for k in (
                        "temperature",
                        "tau_neg",
                        "tau_cov",
                        "calibration_status",
                        "trainer_weighted_nonlab_coverage",
                        "trainer_negative_rejection_rate",
                    )
                },
                "abs_diff_preserved_T": temp_diff,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
