"""CPU baseline evaluation on v4.2 fresh supplemental eval suite + v4.1 dual calibration reference.

Evaluates preserved v4 ep30 EMA and v4.1 ep30 EMA on eval-fresh-v4-2-supp.csv (342 images,
384px 2-view horizontal-flip FP32, caching logits under .scratch/g2-leaf-v4-2-20261203/cache/),
and computes side-by-side Dual Calibration Reference (original_1647 vs revised_1592 + oos_stress_55)
from cached v4.1 ep30 EMA val_calib logits.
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
from collections import Counter, defaultdict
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
from ai.dinov3_field import CLASSES

THIS_DIR = Path(__file__).resolve().parent
SCRATCH_V4_2 = ROOT / ".scratch/g2-leaf-v4-2-20261203"
CACHE_DIR = SCRATCH_V4_2 / "cache"
FRESH_CSV = SCRATCH_V4_2 / "manifests/eval-fresh-v4-2-supp.csv"
OOS_STRESS_CSV = SCRATCH_V4_2 / "manifests/oos-stress-inat-spots.csv"
V4_1_MANIFEST = ROOT / ".scratch/g2-leaf-v4-1-20261201/manifests/train-val-calib-v4-1.csv"
V4_1_CALIB_NPY = ROOT / ".scratch/g2-leaf-v4-1-20261201/hold-diag/cache/v4_1_ep30_ema_val_calib.npy"
V4_1_CALIB_META = V4_1_CALIB_NPY.with_suffix(".meta.json")
OUT_JSON = THIS_DIR / "v4-2-fresh-baselines.json"

CHECKPOINTS: dict[str, Path] = {
    "v4_ep30_ema": ROOT / ".scratch/g2-leaf-v4-20261130/preserved_v4_ep30_ema/last.pt",
    "v4_1_ep30_ema": ROOT / ".scratch/g2-leaf-v4-1-20261201/hold-diag/last.pt",
}
CLEAN_ZERO_STAMP_SOURCES = {"uf_ifas_edis", "uc_ipm"}
CORNER_ID_STAMP_SOURCES = {"bugwood_ipm"}
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NEG_IDX = CLASS_TO_IDX["not_tomato_leaf"]


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_image_path(row: dict[str, str], csv_path: Path) -> Path:
    raw = (row.get("path") or row.get("relpath") or row.get("local_path") or "").strip()
    if not raw:
        raise ValueError(f"Row missing image path: {row}")
    p = Path(raw)
    if p.is_absolute() and p.is_file():
        return p
    for base in (ROOT, SCRATCH_V4_2, csv_path.parent):
        cand = base / raw
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Cannot resolve image path {raw!r} from {csv_path}")


def row_source(row: dict[str, str]) -> str:
    return (row.get("source") or row.get("source_slug") or "unknown").strip()


def bs_stamp_group(row: dict[str, str]) -> str:
    explicit = (row.get("qa_flag") or row.get("stamp_group") or row.get("stamp_bucket") or "").strip()
    if explicit in ("clean_zero_stamp", "corner_id_stamp"):
        return explicit
    src = row_source(row)
    if src in CLEAN_ZERO_STAMP_SOURCES:
        return "clean_zero_stamp"
    if src in CORNER_ID_STAMP_SOURCES:
        return "corner_id_stamp"
    return f"other:{src}"


def load_ema_model(ckpt_path: Path) -> tuple[torch.nn.Module, int, str, dict[str, Any]]:
    ckpt_sha = sha256_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    run_cfg = ckpt["run"]
    size = int(run_cfg["size"])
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
    meta = {
        "checkpoint": str(ckpt_path.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": ckpt_sha,
        "epoch": int(ckpt["epoch"]),
        "variant": "ema",
        "architecture": str(run_cfg["architecture"]),
        "input_size": size,
    }
    return model, size, ckpt_sha, meta


def infer_fresh_logits_cached(
    model: torch.nn.Module,
    size: int,
    paths: list[Path],
    expected_shas: list[str],
    *,
    cache_name: str,
    ckpt_sha: str,
    batch_size: int = 16,
) -> NDArray[np.float64]:
    cache_path = CACHE_DIR / f"{cache_name}.npy"
    meta_path = cache_path.with_suffix(".meta.json")
    rel_keys = [str(p.relative_to(ROOT)).replace("\\", "/") for p in paths]
    order_hash = hashlib.sha256("\n".join(rel_keys).encode("utf-8")).hexdigest()
    expected_meta = {
        "checkpoint_sha256": ckpt_sha,
        "cache_name": cache_name,
        "order_hash": order_hash,
        "input_size": size,
        "tta": "2view_hflip_fp32",
        "shape": [len(paths), len(CLASSES)],
    }
    if cache_path.is_file() and meta_path.is_file():
        try:
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached_meta = {}
        if cached_meta == expected_meta:
            arr = np.load(cache_path)
            if arr.shape == (len(paths), len(CLASSES)):
                print(f"[{cache_name}] loaded verified cache {arr.shape}", flush=True)
                return np.asarray(arr, dtype=np.float64)

    transform = cnn_gru_eval_transform(size, IMAGENET_MEAN, IMAGENET_STD)
    t0 = time.perf_counter()
    chunks: list[NDArray[np.float64]] = []
    n = len(paths)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch_paths = paths[start : start + batch_size]
            batch_shas = expected_shas[start : start + batch_size]
            tensors: list[torch.Tensor] = []
            for p, exp_sha in zip(batch_paths, batch_shas, strict=True):
                raw = p.read_bytes()
                if exp_sha:
                    got_sha = hashlib.sha256(raw).hexdigest()
                    if got_sha != exp_sha:
                        raise ValueError(f"SHA mismatch for {p}: {got_sha} != {exp_sha}")
                with Image.open(io.BytesIO(raw)) as im:
                    tensors.append(transform(ImageOps.exif_transpose(im).convert("RGB")))
            x = torch.stack(tensors).to(dtype=torch.float32)
            logits = 0.5 * (model(x).float() + model(x.flip(-1)).float())
            chunks.append(logits.cpu().numpy().astype(np.float64))
            done = min(start + batch_size, n)
            if done == n or done % 128 < batch_size:
                el = time.perf_counter() - t0
                print(f"[{cache_name}] {done}/{n} ({done / max(el, 1e-6):.1f} img/s, {el:.1f}s)", flush=True)

    out = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, len(CLASSES)), dtype=np.float64)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, out)
    tmp_meta = meta_path.with_name(meta_path.name + ".pending")
    tmp_meta.write_text(json.dumps(expected_meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return out


def summarize_fresh_eval(rows: list[dict[str, str]], logits: NDArray[np.float64]) -> dict[str, Any]:
    truths = [r["class_id"].strip() for r in rows]
    pred_idxs = np.argmax(logits, axis=1)
    preds = [CLASSES[int(i)] for i in pred_idxs]

    per_class: dict[str, Any] = {}
    f1s: list[float] = []
    for cls in CLASSES:
        idxs = [i for i, t in enumerate(truths) if t == cls]
        tp = sum(1 for i in idxs if preds[i] == cls)
        fp = sum(1 for i, (t, p) in enumerate(zip(truths, preds, strict=True)) if t != cls and p == cls)
        fn = len(idxs) - tp
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / len(idxs) if idxs else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        per_class[cls] = {
            "support": len(idxs),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "accuracy": rec,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "pred_dist": dict(Counter(preds[i] for i in idxs)),
        }
        if idxs:
            f1s.append(f1)

    bs_idx = CLASS_TO_IDX["bacterial_spot"]
    bs_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i, r in enumerate(rows):
        if truths[i] != "bacterial_spot":
            continue
        row_logits = logits[i]
        order = np.argsort(-row_logits)
        rank = int(np.where(order == bs_idx)[0][0]) + 1
        other_max = float(np.max(np.delete(row_logits, bs_idx)))
        bs_logit = float(row_logits[bs_idx])
        top1_cls = CLASSES[int(order[0])]
        top2_cls = CLASSES[int(order[1])]
        grp = bs_stamp_group(r)
        rec = {
            "path": (r.get("path") or r.get("relpath") or "").strip(),
            "source": row_source(r),
            "stamp_group": grp,
            "pred": top1_cls,
            "correct": top1_cls == "bacterial_spot",
            "bs_rank": rank,
            "bs_margin": round(bs_logit - other_max, 6),
            "bs_logit": round(bs_logit, 6),
            "top1_logit": round(float(row_logits[int(order[0])]), 6),
            "top2_class": top2_cls,
        }
        bs_groups[grp].append(rec)

    def _bs_agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        n_items = len(items)
        tp = sum(1 for x in items if x["correct"])
        return {
            "n": n_items,
            "tp": tp,
            "recall": tp / n_items if n_items else 0.0,
            "mean_bs_rank": round(float(np.mean([x["bs_rank"] for x in items])), 4) if n_items else None,
            "mean_bs_margin": round(float(np.mean([x["bs_margin"] for x in items])), 6) if n_items else None,
            "by_source": dict(Counter(x["source"] for x in items)),
            "pred_dist": dict(Counter(x["pred"] for x in items)),
            "per_image": items,
        }

    all_bs = bs_groups.get("clean_zero_stamp", []) + bs_groups.get("corner_id_stamp", [])
    for k, v in sorted(bs_groups.items()):
        if k not in ("clean_zero_stamp", "corner_id_stamp"):
            all_bs.extend(v)

    pos_idxs = [i for i, t in enumerate(truths) if t != "not_tomato_leaf"]
    neg_idxs = [i for i, t in enumerate(truths) if t == "not_tomato_leaf"]
    correct_all = sum(t == p for t, p in zip(truths, preds, strict=True))
    correct_pos = sum(truths[i] == preds[i] for i in pos_idxs)
    correct_neg = sum(truths[i] == preds[i] for i in neg_idxs)

    return {
        "n": len(rows),
        "all_accuracy": correct_all / len(rows) if rows else 0.0,
        "correct_all": correct_all,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "positive_n": len(pos_idxs),
        "positive_correct": correct_pos,
        "positive_accuracy": correct_pos / len(pos_idxs) if pos_idxs else 0.0,
        "negative_n": len(neg_idxs),
        "negative_raw_tp": correct_neg,
        "negative_raw_recall": correct_neg / len(neg_idxs) if neg_idxs else 0.0,
        "per_class": per_class,
        "bacterial_spot_breakdown": {
            "all_16": _bs_agg(all_bs),
            "clean_zero_stamp": _bs_agg(bs_groups.get("clean_zero_stamp", [])),
            "corner_id_stamp": _bs_agg(bs_groups.get("corner_id_stamp", [])),
        },
    }


def fit_calibration_reference(
    rows: list[dict[str, str]],
    logits: NDArray[np.float64],
    *,
    target_coverage: float = 0.80,
    min_neg_rejection: float = 0.96,
    calib_domain_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Exact replica of ai.cnn_gru_train.calibrate_and_export calibration math (no disk export)."""
    if calib_domain_weights is None:
        calib_domain_weights = {"nonlab": 0.85, "controlled": 0.15}
    targets = np.array([CLASS_TO_IDX[r["class_id"].strip()] for r in rows], dtype=np.int64)
    in_mask = targets != NEG_IDX
    neg_mask = targets == NEG_IDX
    in_logits = logits[in_mask]
    in_targets = targets[in_mask]
    in_indices = np.flatnonzero(in_mask)
    in_domains = [str(rows[int(i)].get("domain") or "") for i in in_indices]
    in_sources = [row_source(rows[int(i)]) for i in in_indices]

    nonlab_mask = np.asarray([d != "controlled" for d in in_domains], dtype=np.bool_)
    nonlab_unit_w = np.zeros(len(in_logits), dtype=np.float64)
    nonlab_exact_w: list[Fraction] = [Fraction(0)] * len(in_logits)
    ctrl_unit_w = np.zeros(len(in_logits), dtype=np.float64)

    nonlab_pos = [idx for idx, keep in enumerate(nonlab_mask) if keep]
    ctrl_pos = [idx for idx, keep in enumerate(nonlab_mask) if not keep]
    by_src: defaultdict[str, list[int]] = defaultdict(list)
    for pos in nonlab_pos:
        by_src[in_sources[pos]].append(pos)
    for positions in by_src.values():
        exact_share = Fraction(1, len(by_src) * len(positions))
        float_share = float(exact_share)
        for pos in positions:
            nonlab_exact_w[pos] = exact_share
            nonlab_unit_w[pos] = float_share
    if ctrl_pos:
        share = 1.0 / len(ctrl_pos)
        for pos in ctrl_pos:
            ctrl_unit_w[pos] = share

    w_nl = float(calib_domain_weights["nonlab"]) if nonlab_pos else 0.0
    w_ct = float(calib_domain_weights["controlled"]) if ctrl_pos else 0.0
    in_weights = (w_nl / (w_nl + w_ct)) * nonlab_unit_w + (w_ct / (w_nl + w_ct)) * ctrl_unit_w
    temp_fit = fit_temperature(in_logits, in_targets, sample_weights=in_weights)

    tau_cov = select_weighted_coverage_threshold(
        in_logits,
        temp_fit.temperature,
        target_coverage,
        negative_class_index=NEG_IDX,
        sample_weights=nonlab_exact_w,
        include_mask=nonlab_mask,
    )
    tau_neg = select_negative_rejection_threshold(
        logits[neg_mask],
        temp_fit.temperature,
        min_neg_rejection,
        negative_class_index=NEG_IDX,
    )
    gap = (tau_cov - tau_neg) if tau_neg is not None else None
    feasible = tau_neg is not None and tau_neg <= tau_cov

    neg_logits = logits[neg_mask]
    neg_raw_tp = int((np.argmax(neg_logits, axis=1) == NEG_IDX).sum())
    neg_rej_at_cov = int(
        (~acceptance_mask(neg_logits, temp_fit.temperature, tau_cov, negative_class_index=NEG_IDX)).sum()
    )
    in_acc = acceptance_mask(in_logits, temp_fit.temperature, tau_cov, negative_class_index=NEG_IDX)
    weighted_nl_cov = float(sum((nonlab_exact_w[i] for i in nonlab_pos if bool(in_acc[i])), Fraction(0)))

    return {
        "n": len(rows),
        "in_domain_n": int(in_mask.sum()),
        "negative_n": int(neg_mask.sum()),
        "temperature": float(temp_fit.temperature),
        "nll_before": float(temp_fit.nll_before),
        "nll_after": float(temp_fit.nll_after),
        "tau_neg": float(tau_neg) if tau_neg is not None else None,
        "tau_cov": float(tau_cov),
        "gap": float(gap) if gap is not None else None,
        "feasible": feasible,
        "in_domain_coverage_at_tau_cov": float(in_acc.mean()),
        "weighted_nonlab_coverage_at_tau_cov": weighted_nl_cov,
        "neg_raw_tp": neg_raw_tp,
        "neg_raw_recall": neg_raw_tp / int(neg_mask.sum()),
        "neg_rejected_at_tau_cov": neg_rej_at_cov,
        "neg_rejection_at_tau_cov": neg_rej_at_cov / int(neg_mask.sum()),
    }


def compute_dual_calibration_reference() -> dict[str, Any]:
    v41_rows = list(csv.DictReader(V4_1_MANIFEST.open(encoding="utf-8", newline="")))
    val_calib_rows = [r for r in v41_rows if r["split"] == "val_calib"]
    logits = np.asarray(np.load(V4_1_CALIB_NPY), dtype=np.float64)
    if logits.shape != (len(val_calib_rows), len(CLASSES)):
        raise ValueError(f"Cached logits shape {logits.shape} != ({len(val_calib_rows)}, {len(CLASSES)})")

    oos_rows = list(csv.DictReader(OOS_STRESS_CSV.open(encoding="utf-8", newline="")))
    oos_shas = {r["sha256"].strip().lower() for r in oos_rows}
    oos_meta_by_sha = {r["sha256"].strip().lower(): r for r in oos_rows}

    rev_idxs = [i for i, r in enumerate(val_calib_rows) if r["sha256"].strip().lower() not in oos_shas]
    stress_idxs = [i for i, r in enumerate(val_calib_rows) if r["sha256"].strip().lower() in oos_shas]
    if len(stress_idxs) != len(oos_rows):
        raise ValueError(f"Matched {len(stress_idxs)} OOS stress rows in val_calib, expected {len(oos_rows)}")

    orig_cal = fit_calibration_reference(val_calib_rows, logits)
    rev_rows = [val_calib_rows[i] for i in rev_idxs]
    rev_logits = logits[rev_idxs]
    rev_cal = fit_calibration_reference(rev_rows, rev_logits)

    stress_logits = logits[stress_idxs]
    stress_matched_rows = [val_calib_rows[i] for i in stress_idxs]

    def _species_label(r: dict[str, str]) -> str:
        sha = r["sha256"].strip().lower()
        meta_r = oos_meta_by_sha.get(sha, {})
        for col in ("pathogen_taxon", "species", "taxon", "subsource", "source_detail", "source"):
            val = (meta_r.get(col) or r.get(col) or "").strip()
            if val:
                return val
        return "unknown"

    def _eval_stress_subset(sub_idxs: list[int]) -> dict[str, Any]:
        sub_logits = stress_logits[sub_idxs]
        n_sub = len(sub_idxs)
        raw_preds = [CLASSES[int(i)] for i in np.argmax(sub_logits, axis=1)]
        raw_tp = sum(1 for p in raw_preds if p == "not_tomato_leaf")
        rej_orig_cov = int(
            (~acceptance_mask(sub_logits, orig_cal["temperature"], orig_cal["tau_cov"], negative_class_index=NEG_IDX)).sum()
        )
        rej_rev_cov = int(
            (~acceptance_mask(sub_logits, rev_cal["temperature"], rev_cal["tau_cov"], negative_class_index=NEG_IDX)).sum()
        )
        rej_orig_neg = (
            int(
                (~acceptance_mask(sub_logits, orig_cal["temperature"], orig_cal["tau_neg"], negative_class_index=NEG_IDX)).sum()
            )
            if orig_cal["tau_neg"] is not None
            else None
        )
        rej_rev_neg = (
            int(
                (~acceptance_mask(sub_logits, rev_cal["temperature"], rev_cal["tau_neg"], negative_class_index=NEG_IDX)).sum()
            )
            if rev_cal["tau_neg"] is not None
            else None
        )
        return {
            "n": n_sub,
            "raw_neg_tp": raw_tp,
            "raw_neg_recall": raw_tp / n_sub if n_sub else 0.0,
            "pred_dist": dict(Counter(raw_preds)),
            "rejected_at_original_1647_tau_cov": rej_orig_cov,
            "rejection_rate_at_original_1647_tau_cov": rej_orig_cov / n_sub if n_sub else 0.0,
            "rejected_at_revised_1592_tau_cov": rej_rev_cov,
            "rejection_rate_at_revised_1592_tau_cov": rej_rev_cov / n_sub if n_sub else 0.0,
            "rejected_at_original_1647_tau_neg": rej_orig_neg,
            "rejected_at_revised_1592_tau_neg": rej_rev_neg,
        }

    by_species: defaultdict[str, list[int]] = defaultdict(list)
    for local_i, r in enumerate(stress_matched_rows):
        by_species[_species_label(r)].append(local_i)

    return {
        "source_model": "v4_1_ep30_ema",
        "cached_logits_path": str(V4_1_CALIB_NPY.relative_to(ROOT)).replace("\\", "/"),
        "cached_logits_meta": json.loads(V4_1_CALIB_META.read_text(encoding="utf-8"))
        if V4_1_CALIB_META.is_file()
        else None,
        "original_1647": orig_cal,
        "revised_1592": rev_cal,
        "oos_stress_55": {
            "all": _eval_stress_subset(list(range(len(stress_idxs)))),
            "by_species": {sp: _eval_stress_subset(idxs) for sp, idxs in sorted(by_species.items())},
        },
    }


def main() -> None:
    torch.set_num_threads(6)
    t0 = time.perf_counter()

    fresh_rows = list(csv.DictReader(FRESH_CSV.open(encoding="utf-8", newline="")))
    fresh_paths = [resolve_image_path(r, FRESH_CSV) for r in fresh_rows]
    fresh_shas = [(r.get("sha256") or "").strip().lower() for r in fresh_rows]

    models_out: dict[str, Any] = {}
    for model_key, ckpt_path in CHECKPOINTS.items():
        model, size, ckpt_sha, ckpt_meta = load_ema_model(ckpt_path)
        logits = infer_fresh_logits_cached(
            model,
            size,
            fresh_paths,
            fresh_shas,
            cache_name=f"{model_key}_eval_fresh_v4_2_supp",
            ckpt_sha=ckpt_sha,
            batch_size=16,
        )
        models_out[model_key] = {
            "checkpoint_meta": ckpt_meta,
            "eval_fresh_v4_2_supp": summarize_fresh_eval(fresh_rows, logits),
        }

    dual_calib = compute_dual_calibration_reference()

    payload = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "fresh_eval_manifest": {
            "path": str(FRESH_CSV.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(FRESH_CSV),
            "row_count": len(fresh_rows),
            "class_counts": dict(Counter(r["class_id"].strip() for r in fresh_rows)),
            "note": "Fresh supplemental eval set; reported strictly separately from historical val_select.",
        },
        "models": models_out,
        "dual_calibration_reference": dual_calib,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON} in {payload['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
