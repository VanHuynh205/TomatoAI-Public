"""Standalone epoch-8 EMA 2-view horizontal-flip FP32 gate evaluator for G2-Leaf v4.2 Option (c).

Evaluates Control vs Treatment checkpoints (or precomputed FP64/FP32 logits) on:
  1. val_select (1,493 rows, 29 non-lab bacterial_spot)
  2. eval-fresh-v4-2-supp.csv (342 strictly unseen rows, 16 bacterial_spot)
  3. Dual calibration reference (original_1647 vs revised_1592 + oos_stress_55)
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
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image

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
from ai.cnn_gru_train import _compute_val_select_metrics
from ai.dinov3_field import CLASSES

SCRATCH_V4_2 = ROOT / ".scratch/g2-leaf-v4-2-20261203"
DEFAULT_REGISTRATION = Path(__file__).resolve().parent / "registration-v4-2.json"
DEFAULT_MANIFEST = SCRATCH_V4_2 / "manifests/train-val-calib-v4-2.csv"
DEFAULT_FRESH_MANIFEST = SCRATCH_V4_2 / "manifests/eval-fresh-v4-2-supp.csv"
DEFAULT_OOS_MANIFEST = SCRATCH_V4_2 / "manifests/oos-stress-inat-spots.csv"
DEFAULT_DATA_ZIP = (
    ROOT
    / ".scratch/g2-leaf-v4-1-20261201/drive-staging/g2-leaf-v4-1-20261201/g2-leaf-v4-1-data.zip"
)
DEFAULT_CACHE_DIR = SCRATCH_V4_2 / "cache"

ARM_EXPERIMENTS = {
    "ctrl": "G2_v4_2_ctrl_v4base",
    "treat": "G2_v4_2_treat_bs_loss",
}
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
BS_CLASS = "bacterial_spot"
EB_CLASS = "early_blight"
LB_CLASS = "late_blight"
LM_CLASS = "leaf_mold"
HEALTHY_CLASS = "healthy"
NEG_CLASS = "not_tomato_leaf"
NEG_IDX = CLASS_TO_IDX[NEG_CLASS]
CLEAN_ZERO_STAMP_SOURCES = {"uf_ifas_edis", "uc_ipm"}
CORNER_ID_STAMP_SOURCES = {"bugwood_ipm"}
HEX_CHARS = frozenset("0123456789abcdef")
EPS = 1e-12


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _is_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in HEX_CHARS for c in val)


def _rel_posix(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path).replace("\\", "/")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def load_csv_rows(csv_path: Path, *, split: str | None = None) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if split is None:
        return rows
    return [r for r in rows if (r.get("split") or "").strip() == split]


def _row_rel_path(row: dict[str, str]) -> str:
    raw = (row.get("path") or row.get("relpath") or row.get("local_path") or "").strip()
    if not raw:
        raise ValueError(f"Row missing image path: {row}")
    return raw.replace("\\", "/")


def _row_sha256(row: dict[str, str]) -> str:
    sha = (row.get("sha256") or "").strip().lower()
    if not _is_sha256_hex(sha):
        raise ValueError(f"Row missing valid 64-hex sha256 for {_row_rel_path(row)!r}")
    return sha


def compute_split_order_hash(rows: list[dict[str, str]]) -> str:
    return hashlib.sha256(
        "\n".join(f"{_row_rel_path(r)}:{_row_sha256(r)}" for r in rows).encode("utf-8")
    ).hexdigest()


def _row_source(row: dict[str, str]) -> str:
    return (row.get("source") or row.get("source_slug") or "unknown").strip()


def _bs_stamp_group(row: dict[str, str]) -> str:
    explicit = (
        row.get("qa_flag") or row.get("stamp_group") or row.get("stamp_bucket") or ""
    ).strip()
    if explicit in ("clean_zero_stamp", "corner_id_stamp"):
        return explicit
    src = _row_source(row)
    if src in CLEAN_ZERO_STAMP_SOURCES:
        return "clean_zero_stamp"
    if src in CORNER_ID_STAMP_SOURCES:
        return "corner_id_stamp"
    return f"other:{src}"


def _read_image_bytes(
    rel_path: str,
    *,
    data_dir: Path | None,
    zf: zipfile.ZipFile | None,
    znames: set[str],
) -> bytes:
    p = Path(rel_path)
    if p.is_absolute() and p.is_file():
        return p.read_bytes()
    for base in (data_dir, ROOT):
        if base is not None:
            cand = base / rel_path
            if cand.is_file():
                return cand.read_bytes()
    if zf is not None:
        clean = rel_path.lstrip("/")
        for candidate in (clean, f"data/{clean}"):
            if candidate in znames:
                return zf.read(candidate)
    raise FileNotFoundError(f"Image not found on disk or zip: {rel_path}")


def validate_precomputed_logits_meta(
    npy_path: Path,
    rows: list[dict[str, str]],
    *,
    expected_experiment: str,
    expected_epoch: int,
    expected_manifest_sha: str,
) -> dict[str, Any]:
    """Fail-closed validation of sibling .meta.json for precomputed .npy logits."""
    meta_path = npy_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        raise ValueError(f"Missing sibling metadata {meta_path} for precomputed logits {npy_path}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in sibling metadata {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise TypeError(f"Sibling metadata {meta_path} must be a JSON object")

    if meta.get("experiment") != expected_experiment:
        raise ValueError(
            f"{meta_path}: experiment {meta.get('experiment')!r} != expected {expected_experiment!r}"
        )
    epoch_val = meta.get("epoch")
    if isinstance(epoch_val, bool) or not isinstance(epoch_val, int) or epoch_val != expected_epoch:
        raise ValueError(f"{meta_path}: epoch {epoch_val!r} != expected {expected_epoch}")
    ckpt_sha = meta.get("checkpoint_sha256")
    if not _is_sha256_hex(ckpt_sha):
        raise ValueError(f"{meta_path}: invalid checkpoint_sha256 {ckpt_sha!r}")
    if meta.get("manifest_sha256") != expected_manifest_sha:
        raise ValueError(
            f"{meta_path}: manifest_sha256 {meta.get('manifest_sha256')!r} != {expected_manifest_sha!r}"
        )
    expected_order_hash = compute_split_order_hash(rows)
    if meta.get("split_order_hash") != expected_order_hash:
        raise ValueError(
            f"{meta_path}: split_order_hash {meta.get('split_order_hash')!r} != {expected_order_hash!r}"
        )
    if meta.get("tta") != "2view_hflip_fp32":
        raise ValueError(f"{meta_path}: tta {meta.get('tta')!r} != '2view_hflip_fp32'")
    actual_npy_sha = sha256_file(npy_path)
    if meta.get("npy_sha256") != actual_npy_sha:
        raise ValueError(
            f"{meta_path}: npy_sha256 {meta.get('npy_sha256')!r} != actual {actual_npy_sha!r}"
        )
    return meta


def validate_pilot_manifests_and_slices(
    *,
    registration_path: Path,
    manifest_sha: str,
    fresh_manifest_sha: str,
    oos_manifest_sha: str,
    val_rows: list[dict[str, str]],
    fresh_rows: list[dict[str, str]],
    calib_rows: list[dict[str, str]],
    oos_rows: list[dict[str, str]],
) -> None:
    """Enforce registration-v4-2.json manifest SHAs and exact registered slice counts."""
    reg = json.loads(registration_path.read_text(encoding="utf-8"))
    pins = reg.get("inputs_sha256")
    if not isinstance(pins, dict):
        raise TypeError(f"{registration_path} missing 'inputs_sha256' mapping")

    sha_checks = (
        ("train_val_calib_v4_2_csv", manifest_sha),
        ("eval_fresh_v4_2_supp_csv", fresh_manifest_sha),
        ("oos_stress_inat_spots_csv", oos_manifest_sha),
    )
    for key, got in sha_checks:
        exp = pins.get(key)
        if got != exp:
            raise ValueError(f"Pinned manifest SHA mismatch for {key}: got {got!r}, expected {exp!r}")

    val_cls = Counter(r["class_id"].strip() for r in val_rows)
    val_nl = Counter(
        r["class_id"].strip()
        for r in val_rows
        if r.get("domain") != "controlled" and r["class_id"].strip() != NEG_CLASS
    )
    fresh_cls = Counter(r["class_id"].strip() for r in fresh_rows)
    fresh_bs_groups = Counter(
        _bs_stamp_group(r) for r in fresh_rows if r["class_id"].strip() == BS_CLASS
    )

    slice_checks: list[tuple[str, int, int]] = [
        ("val_select total", len(val_rows), 1493),
        ("val_select nonlab BS", val_nl[BS_CLASS], 29),
        ("val_select nonlab healthy", val_nl[HEALTHY_CLASS], 235),
        ("val_select negative", val_cls[NEG_CLASS], 175),
        ("val_select late_blight", val_cls[LB_CLASS], 91),
        ("val_select leaf_mold", val_cls[LM_CLASS], 220),
        ("eval_fresh total", len(fresh_rows), 342),
        ("eval_fresh BS", fresh_cls[BS_CLASS], 16),
        ("eval_fresh BS clean_zero_stamp", fresh_bs_groups["clean_zero_stamp"], 6),
        ("eval_fresh BS corner_id_stamp", fresh_bs_groups["corner_id_stamp"], 10),
        ("eval_fresh KhetLeaf negative", fresh_cls[NEG_CLASS], 240),
        ("eval_fresh leaf_mold", fresh_cls[LM_CLASS], 41),
        ("eval_fresh late_blight", fresh_cls[LB_CLASS], 8),
        ("val_calib total", len(calib_rows), 1592),
        ("oos_stress total", len(oos_rows), 55),
    ]
    for label, got_n, exp_n in slice_checks:
        if got_n != exp_n:
            raise ValueError(f"Registered slice count mismatch for {label}: got {got_n}, expected {exp_n}")


def load_ema_checkpoint(
    ckpt_path: Path,
    *,
    expected_epoch: int | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.nn.Module, int, dict[str, Any]]:
    """Load EMA weights from last.pt strictly via weights_only=True."""
    ckpt_sha = sha256_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or not ckpt.get("ema_model"):
        raise ValueError(f"Checkpoint {ckpt_path} missing non-empty 'ema_model' state dict")
    epoch = int(ckpt["epoch"])
    if expected_epoch is not None and epoch != expected_epoch:
        raise ValueError(f"Expected epoch {expected_epoch} in {ckpt_path}, got {epoch}")
    ema_updates = int(ckpt.get("ema_updates", 0))
    run_cfg = ckpt.get("run")
    if not isinstance(run_cfg, dict):
        raise TypeError(f"Checkpoint {ckpt_path} missing 'run' config dict")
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
    dev = torch.device(device)
    model.to(dev).eval().requires_grad_(False)
    meta: dict[str, Any] = {
        "checkpoint": _rel_posix(ckpt_path),
        "checkpoint_sha256": ckpt_sha,
        "epoch": epoch,
        "ema_updates": ema_updates,
        "variant": "ema_model",
        "architecture": str(run_cfg["architecture"]),
        "input_size": size,
        "run": {
            "hard_pairs": run_cfg.get("hard_pairs"),
            "hard_pair_weights": run_cfg.get("hard_pair_weights"),
            "hard_pair_reduction": run_cfg.get("hard_pair_reduction"),
            "hard_pair_weight": run_cfg.get("hard_pair_weight"),
            "manifest_sha256": run_cfg.get("manifest_sha256"),
        },
    }
    return model, size, meta


def collect_logits_cached(
    model: torch.nn.Module,
    size: int,
    rows: list[dict[str, str]],
    *,
    checkpoint_sha256: str,
    manifest_sha256: str,
    cache_path: Path | None = None,
    data_dir: Path | None = None,
    data_zip: Path | None = DEFAULT_DATA_ZIP,
    batch_size: int = 16,
    device: torch.device | str | None = None,
    experiment: str | None = None,
    epoch: int | None = None,
) -> NDArray[np.float64]:
    """Collect bit-exact 2-view horizontal-flip FP32 EXIF-safe logits with verified caching."""
    if not rows:
        raise ValueError("rows must not be empty")
    rel_paths = [_row_rel_path(r) for r in rows]
    expected_shas = [_row_sha256(r) for r in rows]
    split_order_hash = compute_split_order_hash(rows)
    required_meta: dict[str, Any] = {
        "checkpoint_sha256": checkpoint_sha256,
        "manifest_sha256": manifest_sha256,
        "split_order_hash": split_order_hash,
        "input_size": size,
        "tta": "2view_hflip_fp32",
        "shape": [len(rows), len(CLASSES)],
    }

    if cache_path is not None:
        meta_path = cache_path.with_suffix(".meta.json")
        if cache_path.is_file() and meta_path.is_file():
            try:
                cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cached_meta = {}
            # Subset matching keeps Colab-exported .meta.json compatible while requiring exact npy_sha256/experiment/epoch.
            if isinstance(cached_meta, dict) and all(
                cached_meta.get(k) == v for k, v in required_meta.items()
            ):
                cached_epoch = cached_meta.get("epoch")
                exp_ok = cached_meta.get("experiment") == experiment
                epoch_ok = (not isinstance(cached_epoch, bool)) and (cached_epoch == epoch)
                npy_sha_ok = cached_meta.get("npy_sha256") == sha256_file(cache_path)
                if exp_ok and epoch_ok and npy_sha_ok:
                    arr = np.asarray(np.load(cache_path), dtype=np.float64)
                    if arr.shape == (len(rows), len(CLASSES)) and bool(np.isfinite(arr).all()):
                        return arr

    if device is not None:
        dev = torch.device(device)
    else:
        first_param = next(model.parameters(), None)
        dev = first_param.device if first_param is not None else torch.device("cpu")

    transform = cnn_gru_eval_transform(size, IMAGENET_MEAN, IMAGENET_STD)
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    zf: zipfile.ZipFile | None = None
    znames: set[str] = set()
    if data_zip is not None and data_zip.is_file():
        zf = zipfile.ZipFile(data_zip, "r")
        znames = set(zf.namelist())

    chunks: list[NDArray[np.float64]] = []
    try:
        model.eval()
        with torch.inference_mode(), torch.autocast(device_type=dev.type, enabled=False):
            for start in range(0, len(rows), batch_size):
                batch_paths = rel_paths[start : start + batch_size]
                batch_shas = expected_shas[start : start + batch_size]
                tensors: list[torch.Tensor] = []
                for rel, exp_sha in zip(batch_paths, batch_shas, strict=True):
                    raw = _read_image_bytes(rel, data_dir=data_dir, zf=zf, znames=znames)
                    got_sha = hashlib.sha256(raw).hexdigest()
                    if got_sha != exp_sha:
                        raise ValueError(f"SHA-256 mismatch for {rel}: {got_sha} != {exp_sha}")
                    # Pass raw PIL image directly so _CnnGruEvalTransform applies EXIF transpose before RGB.
                    with Image.open(io.BytesIO(raw)) as im:
                        tensors.append(transform(im))
                x = torch.stack(tensors).to(device=dev, dtype=torch.float32)
                logits = (model(x).float() + model(x.flip(-1)).float()) * 0.5
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Non-finite logits encountered during evaluation")
                chunks.append(logits.cpu().numpy().astype(np.float64))
    finally:
        if zf is not None:
            zf.close()
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    out = np.concatenate(chunks, axis=0)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_npy = cache_path.with_name(cache_path.name + ".pending")
        with tmp_npy.open("wb") as f:
            np.save(f, out)
        os.replace(tmp_npy, cache_path)
        written_meta: dict[str, Any] = {**required_meta, "npy_sha256": sha256_file(cache_path)}
        if experiment is not None:
            written_meta["experiment"] = experiment
        if epoch is not None:
            written_meta["epoch"] = epoch
        _write_json_atomic(cache_path.with_suffix(".meta.json"), written_meta)
    return out


def _validate_logits(rows: list[dict[str, str]], logits: NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.shape != (len(rows), len(CLASSES)):
        raise ValueError(f"Logits shape {arr.shape} != expected ({len(rows)}, {len(CLASSES)})")
    if not bool(np.isfinite(arr).all()):
        raise ValueError("Logits contain non-finite values")
    return arr


def _per_class_table(truths: list[str], preds: list[str]) -> dict[str, dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for cls in CLASSES:
        idxs = [i for i, t in enumerate(truths) if t == cls]
        tp = sum(1 for i in idxs if preds[i] == cls)
        fp = sum(1 for t, p in zip(truths, preds, strict=True) if t != cls and p == cls)
        fn = len(idxs) - tp
        pred_count = tp + fp
        prec = tp / pred_count if pred_count else 0.0
        rec = tp / len(idxs) if idxs else 0.0
        f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        table[cls] = {
            "support": len(idxs),
            "pred_count": pred_count,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "accuracy": rec,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "pred_dist": dict(Counter(preds[i] for i in idxs)),
        }
    return table


def score_val_select(rows: list[dict[str, str]], logits: NDArray[np.float64]) -> dict[str, Any]:
    """Score val_select using frozen _compute_val_select_metrics plus full per-class tables."""
    arr = _validate_logits(rows, logits)
    truths = [r["class_id"].strip() for r in rows]
    preds = [CLASSES[int(i)] for i in np.argmax(arr, axis=1)]
    metrics = _compute_val_select_metrics(rows, preds, classes=CLASSES, s_select_version="v3")

    per_class_all = _per_class_table(truths, preds)

    nonlab = [
        (r, p)
        for r, p in zip(rows, preds, strict=True)
        if r.get("domain") != "controlled" and r["class_id"].strip() != NEG_CLASS
    ]
    nl_truths = [r["class_id"].strip() for r, _ in nonlab]
    nl_preds = [p for _, p in nonlab]
    per_class_nonlab = _per_class_table(nl_truths, nl_preds)

    by_source: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r, p in nonlab:
        by_source[_row_source(r)].append((r["class_id"].strip(), p))

    per_source_bs: dict[str, dict[str, Any]] = {}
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
            "pred_dist": dict(Counter(pr for gt, pr in pairs if gt == BS_CLASS)),
        }

    nl_bs = per_class_nonlab[BS_CLASS]
    return {
        "total_rows": len(rows),
        "nonlab_tomato_rows": len(nonlab),
        "metrics": metrics,
        "nonlab_bs_confusion": {
            "support": nl_bs["support"],
            "pred_count": nl_bs["pred_count"],
            "tp": nl_bs["tp"],
            "fp": nl_bs["fp"],
            "fn": nl_bs["fn"],
            "precision": metrics["precision_nonlab_bs"],
            "recall": metrics["recall_nonlab_bs"],
            "f1": metrics["f1_nonlab_bs"],
            "pred_dist": nl_bs["pred_dist"],
            "per_source": per_source_bs,
        },
        "per_class_all": per_class_all,
        "per_class_nonlab": per_class_nonlab,
    }


def score_fresh_supp(rows: list[dict[str, str]], logits: NDArray[np.float64]) -> dict[str, Any]:
    """Score eval-fresh-v4-2-supp.csv matching eval_v4_2_fresh_baselines.summarize_fresh_eval."""
    arr = _validate_logits(rows, logits)
    truths = [r["class_id"].strip() for r in rows]
    preds = [CLASSES[int(i)] for i in np.argmax(arr, axis=1)]
    per_class = _per_class_table(truths, preds)
    f1s = [per_class[c]["f1"] for c in CLASSES if per_class[c]["support"] > 0]

    bs_idx = CLASS_TO_IDX[BS_CLASS]
    bs_groups: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    for i, r in enumerate(rows):
        if truths[i] != BS_CLASS:
            continue
        row_logits = arr[i]
        order = np.argsort(-row_logits)
        rank = int(np.where(order == bs_idx)[0][0]) + 1
        other_max = float(np.max(np.delete(row_logits, bs_idx)))
        bs_logit = float(row_logits[bs_idx])
        raw_margin = bs_logit - other_max
        top1_cls = CLASSES[int(order[0])]
        top2_cls = CLASSES[int(order[1])]
        grp = _bs_stamp_group(r)
        rec = {
            "path": (r.get("path") or r.get("relpath") or "").strip(),
            "source": _row_source(r),
            "stamp_group": grp,
            "pred": top1_cls,
            "correct": top1_cls == BS_CLASS,
            "bs_rank": rank,
            "bs_margin": round(raw_margin, 6),
            "bs_logit": round(bs_logit, 6),
            "top1_logit": round(float(row_logits[int(order[0])]), 6),
            "top2_class": top2_cls,
        }
        bs_groups[grp].append((rec, raw_margin))

    def _bs_agg(pairs: list[tuple[dict[str, Any], float]]) -> dict[str, Any]:
        items = [p[0] for p in pairs]
        raw_margins = [p[1] for p in pairs]
        n_items = len(items)
        tp = sum(1 for x in items if x["correct"])
        return {
            "n": n_items,
            "tp": tp,
            "recall": tp / n_items if n_items else 0.0,
            "mean_bs_rank": round(float(np.mean([x["bs_rank"] for x in items])), 4)
            if n_items
            else None,
            "mean_bs_margin": round(float(np.mean([x["bs_margin"] for x in items])), 6)
            if n_items
            else None,
            "mean_bs_margin_exact": float(np.mean(raw_margins)) if n_items else None,
            "by_source": dict(Counter(x["source"] for x in items)),
            "pred_dist": dict(Counter(x["pred"] for x in items)),
            "per_image": items,
        }

    all_bs = bs_groups.get("clean_zero_stamp", []) + bs_groups.get("corner_id_stamp", [])
    for k, v in sorted(bs_groups.items()):
        if k not in ("clean_zero_stamp", "corner_id_stamp"):
            all_bs.extend(v)

    pos_idxs = [i for i, t in enumerate(truths) if t != NEG_CLASS]
    neg_idxs = [i for i, t in enumerate(truths) if t == NEG_CLASS]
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


def evaluate_pilot_gates(
    ctrl_val: dict[str, Any],
    treat_val: dict[str, Any],
    ctrl_fresh: dict[str, Any],
    treat_fresh: dict[str, Any],
) -> dict[str, Any]:
    """Apply predeclared v4.2 Option (c) epoch-8 EMA GO / NO-GO decision rules."""
    failed: list[str] = []

    # Primary Gate 1: val_select non-lab BS
    c_bs = ctrl_val["nonlab_bs_confusion"]
    t_bs = treat_val["nonlab_bs_confusion"]
    f1_delta = float(t_bs["f1"]) - float(c_bs["f1"])
    tp_delta = int(t_bs["tp"]) - int(c_bs["tp"])
    prec_delta = float(t_bs["precision"]) - float(c_bs["precision"])
    g1_f1_ok = f1_delta >= 0.03 - EPS
    g1_tp_prec_ok = tp_delta >= 2 and float(t_bs["precision"]) >= float(c_bs["precision"]) - EPS
    g1_passed = g1_f1_ok or g1_tp_prec_ok
    if not g1_passed:
        failed.append("primary_gate_1.val_select_nonlab_bs")
    primary_gate_1 = {
        "passed": g1_passed,
        "ctrl_f1": float(c_bs["f1"]),
        "treat_f1": float(t_bs["f1"]),
        "delta_f1": f1_delta,
        "f1_gain_passed": g1_f1_ok,
        "ctrl_tp": int(c_bs["tp"]),
        "treat_tp": int(t_bs["tp"]),
        "delta_tp": tp_delta,
        "ctrl_precision": float(c_bs["precision"]),
        "treat_precision": float(t_bs["precision"]),
        "delta_precision": prec_delta,
        "tp_and_non_decreasing_precision_passed": g1_tp_prec_ok,
    }

    # Primary Gate 2: eval-fresh-v4-2-supp.csv BS
    c_f_all = ctrl_fresh["bacterial_spot_breakdown"]["all_16"]
    t_f_all = treat_fresh["bacterial_spot_breakdown"]["all_16"]
    c_f_clean = ctrl_fresh["bacterial_spot_breakdown"]["clean_zero_stamp"]
    t_f_clean = treat_fresh["bacterial_spot_breakdown"]["clean_zero_stamp"]
    c_clean_n = int(c_f_clean.get("n", 0))
    t_clean_n = int(t_f_clean.get("n", 0))
    if c_clean_n <= 0 or t_clean_n <= 0:
        raise ValueError(
            f"clean_zero_stamp BS slice must have n > 0 (ctrl n={c_clean_n}, treat n={t_clean_n})"
        )
    c_f_fp = int(ctrl_fresh["per_class"][BS_CLASS]["fp"])
    t_f_fp = int(treat_fresh["per_class"][BS_CLASS]["fp"])

    c_clean_tp, t_clean_tp = int(c_f_clean["tp"]), int(t_f_clean["tp"])
    c_all16_tp, t_all16_tp = int(c_f_all["tp"]), int(t_f_all["tp"])
    # Compare unrounded exact means so 0.2499996 cannot round up to 0.25.
    c_margin = c_f_all.get("mean_bs_margin_exact", c_f_all.get("mean_bs_margin"))
    t_margin = t_f_all.get("mean_bs_margin_exact", t_f_all.get("mean_bs_margin"))
    margin_delta = (
        float(t_margin) - float(c_margin)
        if (c_margin is not None and t_margin is not None)
        else None
    )

    clean_ok = t_clean_tp >= c_clean_tp
    pooled_ok = t_all16_tp >= c_all16_tp
    tp_gain_ok = t_all16_tp >= c_all16_tp + 1
    margin_tie_ok = (
        t_all16_tp == c_all16_tp
        and margin_delta is not None
        and margin_delta >= 0.25 - EPS
    )
    gain_or_margin_ok = tp_gain_ok or margin_tie_ok
    fp_cap_ok = t_f_fp <= c_f_fp + 3

    g2_checks = {
        "clean_zero_stamp_non_regression": {
            "passed": clean_ok,
            "veto": not clean_ok,
            "ctrl_n": c_clean_n,
            "treat_n": t_clean_n,
            "ctrl_tp": c_clean_tp,
            "treat_tp": t_clean_tp,
            "delta_tp": t_clean_tp - c_clean_tp,
        },
        "pooled_16_non_regression": {
            "passed": pooled_ok,
            "ctrl_tp": c_all16_tp,
            "treat_tp": t_all16_tp,
            "delta_tp": t_all16_tp - c_all16_tp,
        },
        "gain_or_margin_tiebreaker": {
            "passed": gain_or_margin_ok,
            "tp_gain_passed": tp_gain_ok,
            "margin_tiebreaker_passed": margin_tie_ok,
            "ctrl_mean_margin": float(c_margin) if c_margin is not None else None,
            "treat_mean_margin": float(t_margin) if t_margin is not None else None,
            "delta_mean_margin": margin_delta,
        },
        "fresh_bs_fp_cap": {
            "passed": fp_cap_ok,
            "ctrl_fp": c_f_fp,
            "treat_fp": t_f_fp,
            "max_allowed_fp": c_f_fp + 3,
            "delta_fp": t_f_fp - c_f_fp,
        },
    }
    for name, res in g2_checks.items():
        if not res["passed"]:
            failed.append(f"primary_gate_2.{name}")
    primary_gate_2 = {
        "passed": all(r["passed"] for r in g2_checks.values()),
        **g2_checks,
    }

    # 8 Non-Regression Guardrails
    c_m, t_m = ctrl_val["metrics"], treat_val["metrics"]
    c_all, t_all = ctrl_val["per_class_all"], treat_val["per_class_all"]

    c_hlth, t_hlth = float(c_m["recall_nonlab_healthy"]), float(t_m["recall_nonlab_healthy"])
    c_vneg, t_vneg = float(c_m["recall_negative"]), float(t_m["recall_negative"])
    c_fneg, t_fneg = float(ctrl_fresh["negative_raw_recall"]), float(treat_fresh["negative_raw_recall"])
    c_vlb, t_vlb = float(c_all[LB_CLASS]["recall"]), float(t_all[LB_CLASS]["recall"])
    c_vlm, t_vlm = float(c_all[LM_CLASS]["recall"]), float(t_all[LM_CLASS]["recall"])
    c_flm_tp, t_flm_tp = int(ctrl_fresh["per_class"][LM_CLASS]["tp"]), int(treat_fresh["per_class"][LM_CLASS]["tp"])
    c_flb_tp, t_flb_tp = int(ctrl_fresh["per_class"][LB_CLASS]["tp"]), int(treat_fresh["per_class"][LB_CLASS]["tp"])
    c_eb_fp, t_eb_fp = int(c_all[EB_CLASS]["fp"]), int(t_all[EB_CLASS]["fp"])
    c_nl_eb_fp, t_nl_eb_fp = int(c_m["fp_nonlab_eb"]), int(t_m["fp_nonlab_eb"])

    guardrails: dict[str, dict[str, Any]] = {
        "val_select_healthy_nonlab_recall": {
            "passed": (t_hlth >= c_hlth - 0.02 - EPS) and (t_hlth >= 0.82 - EPS),
            "ctrl": c_hlth,
            "treat": t_hlth,
            "delta": t_hlth - c_hlth,
            "floor": 0.82,
            "max_drop": 0.02,
        },
        "val_select_negative_raw_recall": {
            "passed": t_vneg >= c_vneg - 0.015 - EPS,
            "ctrl": c_vneg,
            "treat": t_vneg,
            "delta": t_vneg - c_vneg,
            "max_drop": 0.015,
        },
        "fresh_khetleaf_negative_raw_recall": {
            "passed": t_fneg >= c_fneg - 0.02 - EPS,
            "ctrl": c_fneg,
            "treat": t_fneg,
            "delta": t_fneg - c_fneg,
            "max_drop": 0.02,
        },
        "val_select_late_blight_recall": {
            "passed": t_vlb >= c_vlb - 0.02 - EPS,
            "ctrl": c_vlb,
            "treat": t_vlb,
            "delta": t_vlb - c_vlb,
            "max_drop": 0.02,
        },
        "val_select_leaf_mold_recall": {
            "passed": t_vlm >= c_vlm - 0.02 - EPS,
            "ctrl": c_vlm,
            "treat": t_vlm,
            "delta": t_vlm - c_vlm,
            "max_drop": 0.02,
        },
        "fresh_leaf_mold_tp": {
            "passed": t_flm_tp >= c_flm_tp - 2,
            "ctrl_tp": c_flm_tp,
            "treat_tp": t_flm_tp,
            "delta_tp": t_flm_tp - c_flm_tp,
            "max_drop_tp": 2,
        },
        "fresh_late_blight_tp": {
            "passed": t_flb_tp >= c_flb_tp - 2,
            "ctrl_tp": c_flb_tp,
            "treat_tp": t_flb_tp,
            "delta_tp": t_flb_tp - c_flb_tp,
            "max_drop_tp": 2,
        },
        "val_select_eb_fp_cap": {
            "passed": t_eb_fp <= c_eb_fp + 3,
            "ctrl_fp": c_eb_fp,
            "treat_fp": t_eb_fp,
            "max_allowed_fp": c_eb_fp + 3,
            "delta_fp": t_eb_fp - c_eb_fp,
            "ctrl_fp_nonlab_eb": c_nl_eb_fp,
            "treat_fp_nonlab_eb": t_nl_eb_fp,
            "delta_fp_nonlab_eb": t_nl_eb_fp - c_nl_eb_fp,
        },
    }
    for name, res in guardrails.items():
        if not res["passed"]:
            failed.append(f"guardrail.{name}")

    verdict = "GO" if not failed else "NO_GO"
    return {
        "verdict": verdict,
        "primary_gate_1": primary_gate_1,
        "primary_gate_2": primary_gate_2,
        "guardrails": guardrails,
        "failed_checks": failed,
    }


def _fit_calibration_reference(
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
    arr = _validate_logits(rows, logits)
    targets = np.array([CLASS_TO_IDX[r["class_id"].strip()] for r in rows], dtype=np.int64)
    in_mask = targets != NEG_IDX
    neg_mask = targets == NEG_IDX
    if not bool(in_mask.any()) or not bool(neg_mask.any()):
        raise ValueError("Calibration requires both in-domain and negative samples")

    in_logits = arr[in_mask]
    in_targets = targets[in_mask]
    in_indices = np.flatnonzero(in_mask)
    in_domains = [str(rows[int(i)].get("domain") or "") for i in in_indices]
    in_sources = [_row_source(rows[int(i)]) for i in in_indices]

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

    tau_cov: float | None
    try:
        tau_cov = float(
            select_weighted_coverage_threshold(
                in_logits,
                temp_fit.temperature,
                target_coverage,
                negative_class_index=NEG_IDX,
                sample_weights=nonlab_exact_w,
                include_mask=nonlab_mask,
            )
        )
    except ValueError as exc:
        if "unattainable" not in str(exc).lower():
            raise
        tau_cov = None

    tau_neg_raw = select_negative_rejection_threshold(
        arr[neg_mask],
        temp_fit.temperature,
        min_neg_rejection,
        negative_class_index=NEG_IDX,
    )
    tau_neg = float(tau_neg_raw) if tau_neg_raw is not None else None
    gap = (tau_cov - tau_neg) if (tau_cov is not None and tau_neg is not None) else None
    feasible = tau_cov is not None and tau_neg is not None and tau_neg <= tau_cov

    neg_logits = arr[neg_mask]
    neg_n = int(neg_mask.sum())
    neg_raw_tp = int((np.argmax(neg_logits, axis=1) == NEG_IDX).sum())
    if tau_cov is not None:
        neg_rej_at_cov: int | None = int(
            (~acceptance_mask(neg_logits, temp_fit.temperature, tau_cov, negative_class_index=NEG_IDX)).sum()
        )
        in_acc = acceptance_mask(in_logits, temp_fit.temperature, tau_cov, negative_class_index=NEG_IDX)
        in_cov: float | None = float(in_acc.mean())
        weighted_nl_cov: float | None = float(
            sum((nonlab_exact_w[i] for i in nonlab_pos if bool(in_acc[i])), Fraction(0))
        )
    else:
        neg_rej_at_cov = None
        in_cov = None
        weighted_nl_cov = None

    return {
        "n": len(rows),
        "in_domain_n": int(in_mask.sum()),
        "negative_n": neg_n,
        "temperature": float(temp_fit.temperature),
        "nll_before": float(temp_fit.nll_before),
        "nll_after": float(temp_fit.nll_after),
        "tau_neg": tau_neg,
        "tau_cov": tau_cov,
        "gap": float(gap) if gap is not None else None,
        "feasible": feasible,
        "in_domain_coverage_at_tau_cov": in_cov,
        "weighted_nonlab_coverage_at_tau_cov": weighted_nl_cov,
        "neg_raw_tp": neg_raw_tp,
        "neg_raw_recall": neg_raw_tp / neg_n,
        "neg_rejected_at_tau_cov": neg_rej_at_cov,
        "neg_rejection_at_tau_cov": (neg_rej_at_cov / neg_n) if neg_rej_at_cov is not None else None,
    }


def _species_label(row: dict[str, str]) -> str:
    for col in ("pathogen_taxon", "species", "taxon", "subsource", "source_detail", "source"):
        val = (row.get(col) or "").strip()
        if val:
            return val
    return "unknown"


def evaluate_dual_calibration(
    val_calib_rows: list[dict[str, str]],
    val_calib_logits: NDArray[np.float64],
    oos_rows: list[dict[str, str]],
    oos_logits: NDArray[np.float64],
    *,
    target_coverage: float = 0.80,
    min_neg_rejection: float = 0.96,
    calib_domain_weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute dual calibration reference (original_1647 vs revised_1592 + oos_stress_55)."""
    rev_arr = _validate_logits(val_calib_rows, val_calib_logits)
    oos_arr = _validate_logits(oos_rows, oos_logits)

    orig_rows = list(val_calib_rows) + list(oos_rows)
    orig_arr = np.concatenate([rev_arr, oos_arr], axis=0)

    orig_cal = _fit_calibration_reference(
        orig_rows,
        orig_arr,
        target_coverage=target_coverage,
        min_neg_rejection=min_neg_rejection,
        calib_domain_weights=calib_domain_weights,
    )
    rev_cal = _fit_calibration_reference(
        val_calib_rows,
        rev_arr,
        target_coverage=target_coverage,
        min_neg_rejection=min_neg_rejection,
        calib_domain_weights=calib_domain_weights,
    )

    def _rej_count(sub: NDArray[np.float64], temp: float, tau: float | None) -> int | None:
        if tau is None:
            return None
        return int((~acceptance_mask(sub, temp, tau, negative_class_index=NEG_IDX)).sum())

    def _eval_subset(idxs: list[int]) -> dict[str, Any]:
        sub = oos_arr[idxs]
        n_sub = len(idxs)
        raw_preds = [CLASSES[int(i)] for i in np.argmax(sub, axis=1)]
        raw_tp = sum(1 for p in raw_preds if p == NEG_CLASS)
        r_orig_cov = _rej_count(sub, orig_cal["temperature"], orig_cal["tau_cov"])
        r_rev_cov = _rej_count(sub, rev_cal["temperature"], rev_cal["tau_cov"])
        r_orig_neg = _rej_count(sub, orig_cal["temperature"], orig_cal["tau_neg"])
        r_rev_neg = _rej_count(sub, rev_cal["temperature"], rev_cal["tau_neg"])
        return {
            "n": n_sub,
            "raw_neg_tp": raw_tp,
            "raw_neg_recall": raw_tp / n_sub if n_sub else 0.0,
            "pred_dist": dict(Counter(raw_preds)),
            "rejected_at_original_1647_tau_cov": r_orig_cov,
            "rejection_rate_at_original_1647_tau_cov": (
                r_orig_cov / n_sub if (r_orig_cov is not None and n_sub) else None
            ),
            "rejected_at_revised_1592_tau_cov": r_rev_cov,
            "rejection_rate_at_revised_1592_tau_cov": (
                r_rev_cov / n_sub if (r_rev_cov is not None and n_sub) else None
            ),
            "rejected_at_original_1647_tau_neg": r_orig_neg,
            "rejection_rate_at_original_1647_tau_neg": (
                r_orig_neg / n_sub if (r_orig_neg is not None and n_sub) else None
            ),
            "rejected_at_revised_1592_tau_neg": r_rev_neg,
            "rejection_rate_at_revised_1592_tau_neg": (
                r_rev_neg / n_sub if (r_rev_neg is not None and n_sub) else None
            ),
        }

    by_species: defaultdict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(oos_rows):
        by_species[_species_label(r)].append(i)

    return {
        "original_1647": orig_cal,
        "revised_1592": rev_cal,
        "oos_stress_55": {
            "all": _eval_subset(list(range(len(oos_rows)))),
            "by_species": {sp: _eval_subset(idxs) for sp, idxs in sorted(by_species.items())},
        },
    }


def _resolve_arm_logits(
    *,
    arm: str,
    ckpt_path: Path | None,
    expected_epoch: int | None,
    device: str,
    batch_size: int,
    data_dir: Path | None,
    data_zip: Path | None,
    cache_dir: Path,
    manifest_sha: str,
    fresh_manifest_sha: str,
    oos_manifest_sha: str | None,
    val_rows: list[dict[str, str]],
    fresh_rows: list[dict[str, str]],
    calib_rows: list[dict[str, str]] | None,
    oos_rows: list[dict[str, str]] | None,
    val_logits_path: Path | None,
    fresh_logits_path: Path | None,
    calib_logits_path: Path | None,
    oos_logits_path: Path | None,
    allow_historical_replay: bool = False,
) -> dict[str, Any]:
    expected_exp = ARM_EXPERIMENTS[arm]
    need_model = (
        val_logits_path is None
        or fresh_logits_path is None
        or (calib_rows is not None and calib_logits_path is None)
        or (oos_rows is not None and oos_logits_path is None)
    )

    model: torch.nn.Module | None = None
    size = 0
    ckpt_meta: dict[str, Any] | None = None
    arm_ckpt_sha: str | None = None
    arm_epoch: int | None = None

    if need_model:
        if ckpt_path is None:
            raise ValueError(
                f"{arm}: provide --{arm}-ckpt or all required precomputed --{arm}-*-logits"
            )
        model, size, ckpt_meta = load_ema_checkpoint(
            ckpt_path, expected_epoch=expected_epoch, device=device
        )
        arm_ckpt_sha = str(ckpt_meta["checkpoint_sha256"])
        arm_epoch = int(ckpt_meta["epoch"])

    def _get(
        split_name: str,
        rows: list[dict[str, str]],
        precomputed: Path | None,
        m_sha: str,
    ) -> NDArray[np.float64]:
        nonlocal arm_ckpt_sha, arm_epoch
        if precomputed is not None:
            if not allow_historical_replay:
                if expected_epoch is None:
                    raise ValueError("Pilot mode requires a positive --expected-epoch")
                meta = validate_precomputed_logits_meta(
                    precomputed,
                    rows,
                    expected_experiment=expected_exp,
                    expected_epoch=expected_epoch,
                    expected_manifest_sha=m_sha,
                )
                split_sha = str(meta["checkpoint_sha256"])
                if arm_ckpt_sha is not None and arm_ckpt_sha != split_sha:
                    raise ValueError(
                        f"{arm}: checkpoint_sha256 mismatch across splits ({split_sha} != {arm_ckpt_sha})"
                    )
                arm_ckpt_sha = split_sha
                arm_epoch = int(meta["epoch"])
            return _validate_logits(rows, np.asarray(np.load(precomputed), dtype=np.float64))
        assert model is not None and ckpt_meta is not None
        return collect_logits_cached(
            model,
            size,
            rows,
            checkpoint_sha256=str(ckpt_meta["checkpoint_sha256"]),
            manifest_sha256=m_sha,
            cache_path=cache_dir / f"{arm}_{split_name}.npy",
            data_dir=data_dir,
            data_zip=data_zip,
            batch_size=batch_size,
            device=device,
            experiment=expected_exp,
            epoch=int(ckpt_meta["epoch"]),
        )

    out: dict[str, Any] = {
        "checkpoint_meta": ckpt_meta,
        "val_logits": _get("val_select", val_rows, val_logits_path, manifest_sha),
        "fresh_logits": _get("eval_fresh_supp", fresh_rows, fresh_logits_path, fresh_manifest_sha),
        "calib_logits": None,
        "oos_logits": None,
    }
    if calib_rows is not None and oos_rows is not None and oos_manifest_sha is not None:
        out["calib_logits"] = _get("val_calib", calib_rows, calib_logits_path, manifest_sha)
        out["oos_logits"] = _get("oos_stress", oos_rows, oos_logits_path, oos_manifest_sha)

    out["checkpoint_summary"] = {
        "experiment": expected_exp,
        "epoch": arm_epoch,
        "checkpoint_sha256": arm_ckpt_sha,
    }
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate G2-Leaf v4.2 Option (c) epoch-8 EMA pilot gates.")
    p.add_argument("--registration", type=Path, default=DEFAULT_REGISTRATION)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--fresh-manifest", type=Path, default=DEFAULT_FRESH_MANIFEST)
    p.add_argument("--oos-manifest", type=Path, default=DEFAULT_OOS_MANIFEST)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--data-zip", type=Path, default=DEFAULT_DATA_ZIP)
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--expected-epoch", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=16)

    p.add_argument("--ctrl-ckpt", type=Path, default=None)
    p.add_argument("--treat-ckpt", type=Path, default=None)
    p.add_argument("--ctrl-val-logits", type=Path, default=None)
    p.add_argument("--treat-val-logits", type=Path, default=None)
    p.add_argument("--ctrl-fresh-logits", type=Path, default=None)
    p.add_argument("--treat-fresh-logits", type=Path, default=None)
    p.add_argument("--ctrl-calib-logits", type=Path, default=None)
    p.add_argument("--treat-calib-logits", type=Path, default=None)
    p.add_argument("--ctrl-oos-logits", type=Path, default=None)
    p.add_argument("--treat-oos-logits", type=Path, default=None)
    p.add_argument("--eval-dual-calib", action="store_true")
    p.add_argument(
        "--allow-historical-replay",
        action="store_true",
        help="Opt out of strict pilot-mode manifest/meta/dual-calib enforcement for historical replay.",
    )
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    replay = bool(args.allow_historical_replay)
    expected_epoch = args.expected_epoch if args.expected_epoch > 0 else None
    if not replay and expected_epoch is None:
        raise ValueError("Pilot mode requires --expected-epoch > 0")

    val_rows = load_csv_rows(args.manifest, split="val_select")
    fresh_rows = load_csv_rows(args.fresh_manifest)
    manifest_sha = sha256_file(args.manifest)
    fresh_manifest_sha = sha256_file(args.fresh_manifest)

    # Pilot decision mode always requires both-arm dual calibration.
    ctrl_want_dual = bool(
        (not replay) or args.eval_dual_calib or args.ctrl_calib_logits or args.ctrl_oos_logits
    )
    treat_want_dual = bool(
        (not replay) or args.eval_dual_calib or args.treat_calib_logits or args.treat_oos_logits
    )
    run_dual_calib = ctrl_want_dual or treat_want_dual
    calib_rows = load_csv_rows(args.manifest, split="val_calib") if run_dual_calib else None
    oos_rows = load_csv_rows(args.oos_manifest) if run_dual_calib else None
    oos_manifest_sha = sha256_file(args.oos_manifest) if run_dual_calib else None

    if not replay:
        assert calib_rows is not None and oos_rows is not None and oos_manifest_sha is not None
        validate_pilot_manifests_and_slices(
            registration_path=args.registration,
            manifest_sha=manifest_sha,
            fresh_manifest_sha=fresh_manifest_sha,
            oos_manifest_sha=oos_manifest_sha,
            val_rows=val_rows,
            fresh_rows=fresh_rows,
            calib_rows=calib_rows,
            oos_rows=oos_rows,
        )

    ctrl = _resolve_arm_logits(
        arm="ctrl",
        ckpt_path=args.ctrl_ckpt,
        expected_epoch=expected_epoch,
        device=args.device,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        data_zip=args.data_zip,
        cache_dir=args.cache_dir,
        manifest_sha=manifest_sha,
        fresh_manifest_sha=fresh_manifest_sha,
        oos_manifest_sha=oos_manifest_sha,
        val_rows=val_rows,
        fresh_rows=fresh_rows,
        calib_rows=calib_rows if ctrl_want_dual else None,
        oos_rows=oos_rows if ctrl_want_dual else None,
        val_logits_path=args.ctrl_val_logits,
        fresh_logits_path=args.ctrl_fresh_logits,
        calib_logits_path=args.ctrl_calib_logits,
        oos_logits_path=args.ctrl_oos_logits,
        allow_historical_replay=replay,
    )
    treat = _resolve_arm_logits(
        arm="treat",
        ckpt_path=args.treat_ckpt,
        expected_epoch=expected_epoch,
        device=args.device,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        data_zip=args.data_zip,
        cache_dir=args.cache_dir,
        manifest_sha=manifest_sha,
        fresh_manifest_sha=fresh_manifest_sha,
        oos_manifest_sha=oos_manifest_sha,
        val_rows=val_rows,
        fresh_rows=fresh_rows,
        calib_rows=calib_rows if treat_want_dual else None,
        oos_rows=oos_rows if treat_want_dual else None,
        val_logits_path=args.treat_val_logits,
        fresh_logits_path=args.treat_fresh_logits,
        calib_logits_path=args.treat_calib_logits,
        oos_logits_path=args.treat_oos_logits,
        allow_historical_replay=replay,
    )

    ctrl_val = score_val_select(val_rows, ctrl["val_logits"])
    treat_val = score_val_select(val_rows, treat["val_logits"])
    ctrl_fresh = score_fresh_supp(fresh_rows, ctrl["fresh_logits"])
    treat_fresh = score_fresh_supp(fresh_rows, treat["fresh_logits"])
    gates = evaluate_pilot_gates(ctrl_val, treat_val, ctrl_fresh, treat_fresh)

    dual_calib: dict[str, Any] = {}
    if calib_rows is not None and oos_rows is not None:
        if ctrl["calib_logits"] is not None and ctrl["oos_logits"] is not None:
            dual_calib["control"] = evaluate_dual_calibration(
                calib_rows, ctrl["calib_logits"], oos_rows, ctrl["oos_logits"]
            )
        if treat["calib_logits"] is not None and treat["oos_logits"] is not None:
            dual_calib["treatment"] = evaluate_dual_calibration(
                calib_rows, treat["calib_logits"], oos_rows, treat["oos_logits"]
            )
    if not replay and ("control" not in dual_calib or "treatment" not in dual_calib):
        raise ValueError("Pilot mode requires both control and treatment dual calibration reports")

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "verdict": gates["verdict"],
        "replay_mode": replay,
        "expected_epoch": expected_epoch,
        "manifest_sha256": manifest_sha,
        "fresh_manifest_sha256": fresh_manifest_sha,
        "checkpoints": {
            "control": ctrl["checkpoint_summary"],
            "treatment": treat["checkpoint_summary"],
        },
        "eval_protocol": {
            "tta": "2view_hflip_fp32",
            "variant": "ema_model",
            "expected_epoch": expected_epoch,
            "s_select_version": "v3",
            "classes": list(CLASSES),
        },
        "manifests": {
            "train_val_calib": {"path": _rel_posix(args.manifest), "sha256": manifest_sha},
            "eval_fresh_supp": {"path": _rel_posix(args.fresh_manifest), "sha256": fresh_manifest_sha},
        },
        "control": {
            "checkpoint_meta": ctrl["checkpoint_meta"],
            "val_select": ctrl_val,
            "eval_fresh_supp": ctrl_fresh,
        },
        "treatment": {
            "checkpoint_meta": treat["checkpoint_meta"],
            "val_select": treat_val,
            "eval_fresh_supp": treat_fresh,
        },
        "gates": gates,
    }
    if dual_calib:
        report["dual_calibration"] = dual_calib

    if args.output is not None:
        _write_json_atomic(args.output, report)

    print(
        json.dumps(
            {
                "verdict": gates["verdict"],
                "replay_mode": replay,
                "expected_epoch": expected_epoch,
                "failed_checks": gates["failed_checks"],
                "checkpoints": report["checkpoints"],
                "primary_gate_1": gates["primary_gate_1"],
                "primary_gate_2": gates["primary_gate_2"],
                "guardrails": gates["guardrails"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
