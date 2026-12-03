"""Generate self-contained Colab notebook cells and Phase 3 helpers for G2-Leaf v4.1."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, TypeGuard

RUN_ID = "g2-leaf-v4-1-20261201"
DEFAULT_RUN_ID = RUN_ID
DEFAULT_WORKDIR = "/content/g2-leaf-v4-1-run"
DEFAULT_EXPERIMENT = "G2_v4_1_fresh384"
DEFAULT_MODEL_VERSION = "g2-leaf-v4-1-20261201-fresh384"
DEFAULT_COLAB_HOLDOUTS = (
    "legacy",
    "external",
    "plantdisease",
    "new_unseen_holdout",
    "ylcv_clean_holdout",
)
DEFAULT_LOCAL_ONLY_HOLDOUTS = ("slif", "test_rar")
REQUIRED_GUARDRAIL_KEYS = (
    "min_healthy_nonlab_recall",
    "min_negative_recall",
    "min_bs_nonlab_f1",
)
REQUIRED_EVAL_SLICES: dict[str, int] = {
    "tag_L_unexposed": 136,
    "tag_L_clean_unexposed": 121,
    "external_unexposed": 459,
}
DEFAULT_CLASSES = (
    "bacterial_spot",
    "early_blight",
    "healthy",
    "late_blight",
    "leaf_mold",
    "not_tomato_leaf",
    "septoria_leaf_spot",
    "spider_mites",
    "yellow_leaf_curl",
)
CNN_GRU_FILES = ("leaf-classifier.json", "model.safetensors", "cnn-gru-release.json")
TRAIN_RESULTS_ZIP_NAME = "g2-leaf-v4-1-train-results.zip"

PILOT_MAX_VRAM_MIB = 6656.0
PILOT_MAX_PROJECTED_CU = 7.00
V4_EP3_SECONDS_REF = 258.764
V4_EP4_30_AVG_SECONDS_REF = 276.915
L4_CU_PER_HOUR = 2.4
REMAINING_EPOCHS_AFTER_PILOT = 27
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REPO_ROOT = Path(__file__).resolve().parents[3]
_PROGRESS_DIR = Path(__file__).resolve().parent


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _extract_names(raw: Any, field: str) -> set[str]:
    if isinstance(raw, Mapping):
        return {str(k) for k in raw}
    if isinstance(raw, list):
        return {str(item) for item in raw}
    raise ValueError(f"registration.{field} must be a list or mapping")


def _extract_slice_count(raw: Any, name: str) -> int:
    if isinstance(raw, Mapping):
        if "count" in raw and isinstance(raw["count"], int) and not isinstance(raw["count"], bool):
            return int(raw["count"])
        for key in ("ids", "paths", "sorted_ids"):
            if isinstance(raw.get(key), list):
                return len(raw[key])
    elif isinstance(raw, list):
        return len(raw)
    raise ValueError(f"registered_eval_slices.{name} missing integer count or id list")


def validate_v4_1_registration_preflight(
    reg: dict[str, Any],
    exp_id: str = DEFAULT_EXPERIMENT,
) -> None:
    """Validate G2-Leaf v4.1 registration invariants strictly before Colab L4 training."""
    if reg.get("run_mode") != "v4-1-fresh384":
        raise ValueError(f"Invalid run_mode={reg.get('run_mode')!r}; expected 'v4-1-fresh384'")
    if type(reg.get("promotion_eligible")) is not bool:
        raise ValueError(f"registration.promotion_eligible must be bool, got {reg.get('promotion_eligible')!r}")

    experiments = reg.get("experiments")
    if not isinstance(experiments, dict) or exp_id not in experiments:
        raise ValueError(f"Missing experiment {exp_id!r} in registration.experiments")
    exp = experiments[exp_id]
    if not isinstance(exp, dict):
        raise TypeError(f"Experiment config for {exp_id!r} must be a dict")

    name = exp.get("name")
    if not isinstance(name, str) or not name or len(name) > 64:
        raise ValueError(f"{exp_id}: name must be non-empty str with len <= 64, got {name!r}")
    mv = exp.get("model_version")
    if mv != DEFAULT_MODEL_VERSION or len(str(mv)) > 64:
        raise ValueError(f"{exp_id}: model_version must be {DEFAULT_MODEL_VERSION!r}, got {mv!r}")

    if exp.get("threshold_scope") != "nonlab_in_domain":
        raise ValueError(f"{exp_id}: threshold_scope must be 'nonlab_in_domain'")
    if exp.get("s_select_version") != "v3":
        raise ValueError(f"{exp_id}: s_select_version must be 'v3'")
    if exp.get("select_cooldown_only") is not True:
        raise ValueError(f"{exp_id}: select_cooldown_only must be True")

    guardrails = exp.get("guardrail_thresholds")
    if not isinstance(guardrails, dict) or set(guardrails.keys()) != set(REQUIRED_GUARDRAIL_KEYS):
        raise ValueError(
            f"{exp_id}: guardrail_thresholds must contain exact 3 core keys {list(REQUIRED_GUARDRAIL_KEYS)} "
            f"(EB is log-only), got {guardrails!r}"
        )
    for key in REQUIRED_GUARDRAIL_KEYS:
        val = guardrails[key]
        if not _is_finite_number(val) or not (0.0 < float(val) <= 1.0):
            raise ValueError(
                f"{exp_id}: guardrail_thresholds[{key!r}]={val!r} must be finite float in (0.0, 1.0]"
            )

    for field, expected in (
        ("min_neg_rejection", 0.96),
        ("target_coverage", 0.80),
        ("bg_composite_prob", 0.18),
        ("hard_pair_weight", 0.0),
    ):
        val = exp.get(field)
        if not _is_finite_number(val) or float(val) != expected:
            raise ValueError(f"{exp_id}: {field} must be {expected}, got {val!r}")

    if exp.get("hard_pair_reduction") != "batch_mean":
        raise ValueError(
            f"{exp_id}: hard_pair_reduction must be 'batch_mean', got {exp.get('hard_pair_reduction')!r}"
        )
    if exp.get("bg_composite_prob_by_class") != {"bacterial_spot": 0.35, "yellow_leaf_curl": 0.30}:
        raise ValueError(
            f"{exp_id}: bg_composite_prob_by_class mismatch: {exp.get('bg_composite_prob_by_class')!r}"
        )
    if exp.get("class_desat_prob") != {"yellow_leaf_curl": 0.25}:
        raise ValueError(f"{exp_id}: class_desat_prob mismatch: {exp.get('class_desat_prob')!r}")

    hard_pairs = exp.get("hard_pairs")
    hard_pair_weights = exp.get("hard_pair_weights")
    if not isinstance(hard_pairs, list) or len(hard_pairs) != 8:
        raise ValueError(f"{exp_id}: hard_pairs must be a list of length 8")
    if (
        not isinstance(hard_pair_weights, list)
        or len(hard_pair_weights) != 8
        or any(not _is_finite_number(w) or float(w) <= 0.0 for w in hard_pair_weights)
    ):
        raise ValueError(f"{exp_id}: hard_pair_weights must be 8 finite positive floats")

    shares = exp.get("sampler_domain_shares")
    expected_shares = {"field": 0.58, "greenhouse": 0.12, "controlled": 0.22, "other": 0.08}
    if not isinstance(shares, dict) or set(shares.keys()) != set(expected_shares.keys()):
        raise ValueError(f"{exp_id}: sampler_domain_shares keys mismatch: {shares!r}")
    for dom, exp_val in expected_shares.items():
        val = shares[dom]
        if not _is_finite_number(val) or abs(float(val) - exp_val) > 1e-9:
            raise ValueError(f"{exp_id}: sampler_domain_shares[{dom!r}]={val!r}, expected {exp_val}")
    share_sum = sum((Fraction(str(float(v))) for v in shares.values()), Fraction(0))
    if abs(share_sum - Fraction(1)) > Fraction(1, 1_000_000):
        raise ValueError(f"{exp_id}: sum(sampler_domain_shares)={float(share_sum):.8f} != 1.0")

    if exp.get("source_cap_transfer_order") != ["other", "greenhouse", "field", "controlled"]:
        raise ValueError(f"{exp_id}: invalid source_cap_transfer_order")
    for k in ("per_class_caps", "per_class_max_domain_shares", "per_class_max_source_share"):
        if not isinstance(exp.get(k), dict) or not exp[k]:
            raise ValueError(f"{exp_id}: {k} must be a non-empty dict")

    vc = reg.get("val_calib_counts")
    if not isinstance(vc, Mapping) or "total_neg" not in vc or "hard_oos_buckets" not in vc:
        raise ValueError("registration.val_calib_counts missing total_neg or hard_oos_buckets")

    floors = reg.get("hard_regression_floors")
    if not isinstance(floors, list) or len(floors) != 13:
        raise ValueError("registration.hard_regression_floors must contain 13 floors")
    floor_map = {str(f["slice_id"]): f for f in floors}
    if "field_spider_mites_L_19" in floor_map:
        raise ValueError("Banned misnamed slice field_spider_mites_L_19 in hard_regression_floors")
    pd_lb = floor_map.get("plantdisease.per_class.late_blight")
    if not pd_lb or pd_lb.get("min_correct") != 53 or pd_lb.get("n") != 91:
        raise ValueError(f"plantdisease.per_class.late_blight floor must be 53/91, got {pd_lb!r}")
    sm_clean = floor_map.get("test_rar.tag_L_clean_unexposed.per_class.spider_mites")
    if not sm_clean or sm_clean.get("min_correct") != 14 or sm_clean.get("n") != 19:
        raise ValueError(f"spider_mites clean floor must be 14/19, got {sm_clean!r}")

    colab_holdouts = _extract_names(reg.get("holdout_datasets"), "holdout_datasets")
    missing_colab = sorted(set(DEFAULT_COLAB_HOLDOUTS) - colab_holdouts)
    if missing_colab:
        raise ValueError(f"registration.holdout_datasets missing Colab holdouts: {missing_colab}")

    local_holdouts = _extract_names(
        reg.get("local_only_holdout_datasets"), "local_only_holdout_datasets"
    )
    missing_local = sorted(set(DEFAULT_LOCAL_ONLY_HOLDOUTS) - local_holdouts)
    if missing_local:
        raise ValueError(
            f"registration.local_only_holdout_datasets missing local holdouts: {missing_local}"
        )

    slices = reg.get("registered_eval_slices")
    if not isinstance(slices, Mapping):
        raise TypeError("registration.registered_eval_slices must be a mapping")
    for slice_name, expected_count in REQUIRED_EVAL_SLICES.items():
        if slice_name not in slices:
            raise ValueError(f"registration.registered_eval_slices missing {slice_name!r}")
        actual_count = _extract_slice_count(slices[slice_name], slice_name)
        if actual_count != expected_count:
            raise ValueError(
                f"registered_eval_slices.{slice_name} count={actual_count}, expected {expected_count}"
            )


def check_fresh_pilot_no_stale_checkpoint(
    out_dir: Path,
    drive_exp: Path | None = None,
    *,
    allow_overwrite: bool = False,
) -> None:
    """Fail closed if a fresh Pilot would silently auto-resume a stale last.pt (ai/cnn_gru_train.py:3155)."""
    stale: list[Path] = []
    if (out_dir / "last.pt").is_file():
        stale.append(out_dir / "last.pt")
    if drive_exp is not None and (drive_exp / "last.pt").is_file():
        stale.append(drive_exp / "last.pt")
    if stale and not allow_overwrite:
        raise RuntimeError(
            f"Fresh Pilot refused: stale checkpoint exists at {[str(p) for p in stale]}. "
            "Remove stale last.pt or set ALLOW_PILOT_OVERWRITE = True explicitly."
        )
    if allow_overwrite:
        for base in (out_dir, drive_exp):
            if base is None:
                continue
            for name in ("last.pt", "pilot-stop-gate.json", "history.json"):
                (base / name).unlink(missing_ok=True)


def evaluate_pilot_stop_gate(
    history: Sequence[Mapping[str, Any]],
    *,
    experiment_id: str,
    manifest_sha256: str,
    last_pt_sha256: str,
    pilot_epochs: int = 3,
    max_vram_mib: float = PILOT_MAX_VRAM_MIB,
    max_projected_cu: float = PILOT_MAX_PROJECTED_CU,
) -> dict[str, Any]:
    """Evaluate Pilot ep3 Stop Gate using v4 EMA scaling + measured save/mirror overhead."""
    reasons: list[str] = []
    ep3 = next((row for row in history if int(row.get("epoch", -1)) == pilot_epochs), None)
    if ep3 is None:
        return {
            "passed": False,
            "experiment_id": experiment_id,
            "manifest_sha256": manifest_sha256,
            "last_pt_sha256": last_pt_sha256,
            "epoch": pilot_epochs,
            "reasons": [f"missing_epoch_{pilot_epochs}"],
        }

    stage1 = ep3.get("stage1")
    if stage1 is not False:
        reasons.append(f"stage1_not_false:{stage1!r}")

    peak_vram = ep3.get("peak_cuda_allocated_mib")
    if not _is_finite_number(peak_vram) or float(peak_vram) < 0.0:
        reasons.append(f"invalid_peak_cuda_allocated_mib:{peak_vram!r}")
        peak_vram_f: float | None = None
    else:
        peak_vram_f = float(peak_vram)
        if peak_vram_f > max_vram_mib:
            reasons.append(f"vram_exceeds_limit:{peak_vram_f:.2f}>{max_vram_mib:.2f}")

    t_ep3 = ep3.get("epoch_seconds")
    t_save = ep3.get("save_checkpoint_seconds")
    t_mirror = ep3.get("drive_mirror_seconds")
    timings_ok = True
    for lbl, val in (
        ("epoch_seconds", t_ep3),
        ("save_checkpoint_seconds", t_save),
        ("drive_mirror_seconds", t_mirror),
    ):
        if not _is_finite_number(val) or float(val) < 0.0:
            reasons.append(f"missing_or_invalid_{lbl}:{val!r}")
            timings_ok = False
    if timings_ok and float(t_ep3) <= 0.0:  # type: ignore[arg-type]
        reasons.append(f"non_positive_epoch_seconds:{t_ep3!r}")
        timings_ok = False

    if not isinstance(last_pt_sha256, str) or not _SHA256_RE.match(last_pt_sha256):
        reasons.append(f"invalid_last_pt_sha256:{last_pt_sha256!r}")

    projected_ep_seconds: float | None = None
    projected_cu: float | None = None
    if timings_ok:
        t_ep3_f = float(t_ep3)  # type: ignore[arg-type]
        t_save_f = float(t_save)  # type: ignore[arg-type]
        t_mirror_f = float(t_mirror)  # type: ignore[arg-type]
        projected_ep_seconds = (
            V4_EP4_30_AVG_SECONDS_REF * t_ep3_f / V4_EP3_SECONDS_REF
            + t_save_f
            + t_mirror_f
        )
        projected_cu = (
            REMAINING_EPOCHS_AFTER_PILOT * projected_ep_seconds * L4_CU_PER_HOUR / 3600.0
        )
        if projected_cu > max_projected_cu:
            reasons.append(
                f"projected_cu_exceeds_limit:{projected_cu:.4f}>{max_projected_cu:.4f}"
            )

    return {
        "passed": len(reasons) == 0,
        "experiment_id": experiment_id,
        "manifest_sha256": manifest_sha256,
        "last_pt_sha256": last_pt_sha256,
        "epoch": pilot_epochs,
        "stage1": stage1,
        "peak_cuda_allocated_mib": peak_vram_f,
        "t_ep3_train_val": float(t_ep3) if _is_finite_number(t_ep3) else None,
        "t_save_ckpt": float(t_save) if _is_finite_number(t_save) else None,
        "t_drive_mirror": float(t_mirror) if _is_finite_number(t_mirror) else None,
        "projected_ep_seconds": round(projected_ep_seconds, 4)
        if projected_ep_seconds is not None
        else None,
        "projected_cu": round(projected_cu, 4) if projected_cu is not None else None,
        "max_projected_cu": max_projected_cu,
        "reasons": reasons,
    }


def validate_pilot_stop_gate_for_resume(
    gate_path: Path,
    *,
    experiment_id: str,
    manifest_sha256: str,
    last_pt_path: Path,
    last_pt_epoch: int,
    pilot_epochs: int = 3,
) -> dict[str, Any]:
    """Strictly verify pilot-stop-gate.json before allowing Full Train --resume."""
    if not gate_path.is_file():
        raise RuntimeError(f"STOP GATE: missing {gate_path}; run Pilot ep 1..{pilot_epochs} first")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if not isinstance(gate, dict):
        raise TypeError("pilot-stop-gate.json must be a JSON object")
    if type(gate.get("passed")) is not bool or gate["passed"] is not True:
        raise RuntimeError(
            f"STOP GATE: pilot-stop-gate.json passed={gate.get('passed')!r} (must be strict bool True)"
        )
    if gate.get("experiment_id") != experiment_id:
        raise ValueError(
            f"STOP GATE: experiment_id mismatch ({gate.get('experiment_id')!r} != {experiment_id!r})"
        )
    if gate.get("manifest_sha256") != manifest_sha256:
        raise ValueError("STOP GATE: manifest_sha256 mismatch in pilot-stop-gate.json")
    recorded_sha = gate.get("last_pt_sha256")
    if not isinstance(recorded_sha, str) or not _SHA256_RE.match(recorded_sha):
        raise ValueError(f"STOP GATE: invalid last_pt_sha256={recorded_sha!r}")
    if not last_pt_path.is_file():
        raise FileNotFoundError(f"STOP GATE: missing {last_pt_path}")
    if last_pt_epoch < pilot_epochs:
        raise ValueError(f"STOP GATE: last.pt epoch={last_pt_epoch} < {pilot_epochs}")
    if last_pt_epoch == pilot_epochs:
        actual_sha = _sha256_file(last_pt_path)
        if actual_sha != recorded_sha:
            raise ValueError(
                f"STOP GATE: last.pt SHA mismatch ({actual_sha} != {recorded_sha})"
            )
    return gate


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".pending")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _purge_stale_exports(target_dir: Path) -> None:
    for fname in ("phase1-frozen-lock.json", "frozen-model.json", TRAIN_RESULTS_ZIP_NAME):
        (target_dir / fname).unlink(missing_ok=True)
    model_dir = target_dir / "model"
    if model_dir.exists():
        shutil.rmtree(model_dir)


def handle_hold_cleanup(
    out_dir: Path,
    drive_exp: Path | None,
    *,
    train_zip_local: Path | None = None,
    drive_run: Path | None = None,
) -> None:
    """Clean stale frozen/export/ZIP artifacts on HOLD and mirror hold evidence to Drive."""
    _purge_stale_exports(out_dir)
    if train_zip_local is not None:
        train_zip_local.unlink(missing_ok=True)
    if drive_run is not None:
        (drive_run / TRAIN_RESULTS_ZIP_NAME).unlink(missing_ok=True)
    if drive_exp is None:
        return
    drive_exp.mkdir(parents=True, exist_ok=True)
    _purge_stale_exports(drive_exp)
    for name in ("selection-hold.json", "calibration.json", "train.log"):
        src = out_dir / name
        dst = drive_exp / name
        if src.is_file():
            _atomic_copy(src, dst)
        elif name in ("selection-hold.json", "calibration.json"):
            dst.unlink(missing_ok=True)


def _pair_confusion_slice(
    rows: Sequence[Mapping[str, Any]],
    preds: Sequence[str],
    classes: Sequence[str],
) -> dict[str, Any]:
    class_list = list(classes)
    idx_map = {c: i for i, c in enumerate(class_list)}
    n = len(class_list)
    matrix = [[0 for _ in range(n)] for _ in range(n)]
    nested: dict[str, dict[str, int]] = {t: {p: 0 for p in class_list} for t in class_list}
    for row, pred in zip(rows, preds, strict=True):
        true_cls = str(row["class_id"])
        if true_cls in idx_map and pred in idx_map:
            matrix[idx_map[true_cls]][idx_map[pred]] += 1
            nested[true_cls][pred] += 1
    return {
        "total": len(rows),
        "classes": class_list,
        "directional_pairs": {
            "bacterial_spot->spider_mites": nested.get("bacterial_spot", {}).get("spider_mites", 0),
            "spider_mites->bacterial_spot": nested.get("spider_mites", {}).get("bacterial_spot", 0),
            "septoria_leaf_spot->early_blight": nested.get("septoria_leaf_spot", {}).get(
                "early_blight", 0
            ),
            "early_blight->septoria_leaf_spot": nested.get("early_blight", {}).get(
                "septoria_leaf_spot", 0
            ),
        },
        "confusion_matrix": nested,
        "matrix_9x9": matrix,
    }


def _class_f1(pairs: Sequence[tuple[str, str]], cls: str) -> dict[str, Any]:
    tp = sum(1 for t, p in pairs if t == cls and p == cls)
    fp = sum(1 for t, p in pairs if t != cls and p == cls)
    fn = sum(1 for t, p in pairs if t == cls and p != cls)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
    }


def build_phase3_diagnostic_reports(
    val_select_rows: Sequence[Mapping[str, Any]],
    val_select_preds: Sequence[str],
    val_calib_rows: Sequence[Mapping[str, Any]],
    val_calib_preds: Sequence[str],
    val_calib_accepted: Sequence[bool],
    calibration_summary: Mapping[str, Any],
    *,
    classes: Sequence[str] = DEFAULT_CLASSES,
) -> dict[str, Any]:
    """Build expanded v4.1 Phase 3 diagnostic reports (per-source, FAQ, LOSO BS F1, EB, bapari, OOS buckets)."""
    if len(val_select_rows) != len(val_select_preds):
        raise ValueError("val_select_rows and val_select_preds length mismatch")
    if not (len(val_calib_rows) == len(val_calib_preds) == len(val_calib_accepted)):
        raise ValueError("val_calib_rows, val_calib_preds, val_calib_accepted length mismatch")

    class_list = list(classes)
    by_source: dict[str, list[tuple[str, str]]] = {}
    for row, pred in zip(val_select_rows, val_select_preds, strict=True):
        src = str(row.get("source") or "unknown")
        by_source.setdefault(src, []).append((str(row["class_id"]), str(pred)))

    sources_report: dict[str, Any] = {}
    for src in sorted(by_source):
        pairs = by_source[src]
        sources_report[src] = {
            "count": len(pairs),
            "per_class": {cls: _class_f1(pairs, cls) for cls in class_list},
        }

    # Non-lab slice diagnostics: leave-one-source-out BS F1, agmmu FAQ recall, EB non-lab, with/without bapari
    nl_triples = [
        (r, str(r["class_id"]), str(p))
        for r, p in zip(val_select_rows, val_select_preds, strict=True)
        if str(r.get("domain", "")) != "controlled"
    ]
    bs_nl_sources = sorted(
        {str(r.get("source") or "unknown") for r, t, _ in nl_triples if t == "bacterial_spot"}
    )
    loso_bs_f1: dict[str, Any] = {}
    for dropped_src in bs_nl_sources:
        rem = [(t, p) for r, t, p in nl_triples if str(r.get("source") or "unknown") != dropped_src]
        loso_bs_f1[dropped_src] = _class_f1(rem, "bacterial_spot")

    agmmu_faq: dict[str, list[tuple[str, str]]] = {}
    for r, t, p in nl_triples:
        if str(r.get("source") or "") == "agmmu_v1_extension":
            faq = str(r.get("split_block") or r.get("group") or "unknown")
            agmmu_faq.setdefault(faq, []).append((t, p))
    agmmu_faq_recall = {
        faq: _class_f1(pairs, "bacterial_spot") for faq, pairs in sorted(agmmu_faq.items())
    }

    eb_nonlab = _class_f1([(t, p) for _, t, p in nl_triples], "early_blight")
    without_bapari = [
        (t, p) for r, t, p in nl_triples if str(r.get("source") or "") != "bapari_2025_v1"
    ]
    bapari_ablation = {
        "with_bapari_nonlab_count": len(nl_triples),
        "without_bapari_nonlab_count": len(without_bapari),
        "ylc_with_bapari": _class_f1([(t, p) for _, t, p in nl_triples], "yellow_leaf_curl"),
        "ylc_without_bapari": _class_f1(without_bapari, "yellow_leaf_curl"),
    }

    val_select_per_source_report = {
        "total_rows": len(val_select_rows),
        "sources": sources_report,
        "leave_one_source_out_bs_nonlab_f1": loso_bs_f1,
        "agmmu_faq_bs_recall": agmmu_faq_recall,
        "eb_nonlab_log_only": eb_nonlab,
        "bapari_ablation": bapari_ablation,
    }

    nl_rows = [r for r, _, _ in nl_triples]
    nl_preds = [p for _, _, p in nl_triples]
    val_select_pair_confusion = {
        "all": _pair_confusion_slice(val_select_rows, val_select_preds, class_list),
        "nonlab": _pair_confusion_slice(nl_rows, nl_preds, class_list),
    }

    # val_calib hard OOS buckets + positive coverage by source
    bucket_rows: dict[str, list[tuple[str, bool]]] = {
        b: [] for b in ("F", "S", "M", "X", "baseline")
    }
    pos_cov_by_source: dict[str, list[bool]] = {}
    for row, pred, accepted in zip(
        val_calib_rows, val_calib_preds, val_calib_accepted, strict=True
    ):
        if str(row["class_id"]) == "not_tomato_leaf":
            raw_bucket = str(row.get("oos_bucket") or "").strip()
            bucket = raw_bucket if raw_bucket else "baseline"
            bucket_rows.setdefault(bucket, []).append((str(pred), bool(accepted)))
        else:
            src = str(row.get("source") or "unknown")
            pos_cov_by_source.setdefault(src, []).append(bool(accepted))

    buckets_summary: dict[str, Any] = {}
    total_neg = total_rej = total_raw_neg = 0
    for bucket in sorted(bucket_rows):
        items = bucket_rows[bucket]
        cnt = len(items)
        rej = sum(1 for _, acc in items if not acc)
        raw_neg = sum(1 for p, _ in items if p == "not_tomato_leaf")
        total_neg += cnt
        total_rej += rej
        total_raw_neg += raw_neg
        buckets_summary[bucket] = {
            "count": cnt,
            "rejected_at_threshold": rej,
            "neg_rej_rate": round(rej / cnt, 6) if cnt > 0 else None,
            "raw_negative_tp": raw_neg,
            "raw_negative_recall": round(raw_neg / cnt, 6) if cnt > 0 else None,
        }

    pos_cov_summary = {
        src: {
            "count": len(flags),
            "accepted": sum(flags),
            "coverage": round(sum(flags) / len(flags), 6) if flags else None,
        }
        for src, flags in sorted(pos_cov_by_source.items())
    }

    val_calib_hard_oos_by_bucket = {
        "buckets": buckets_summary,
        "overall_negative_count": total_neg,
        "overall_neg_rej_rate": round(total_rej / total_neg, 6) if total_neg > 0 else None,
        "overall_raw_negative_recall": (
            round(total_raw_neg / total_neg, 6) if total_neg > 0 else None
        ),
        "positive_coverage_by_source": pos_cov_summary,
        "tau_neg": calibration_summary.get("tau_neg"),
        "tau_cov": calibration_summary.get("tau_cov"),
        "feasible_interval": calibration_summary.get("feasible_interval"),
        "calibration_status": calibration_summary.get("calibration_status"),
    }

    return {
        "val_select_per_source_report": val_select_per_source_report,
        "val_select_pair_confusion": val_select_pair_confusion,
        "val_calib_hard_oos_by_bucket": val_calib_hard_oos_by_bucket,
    }


def _build_cell1_preflight(run_id: str, workdir: str) -> str:
    return f'''import json, os, secrets, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
import torch

ALLOW_NO_DRIVE = False

def ensure_drive_mounted(drive_root: Path = Path("/content/drive/MyDrive")) -> bool:
    if drive_root.is_dir():
        return True
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except ImportError:
        pass
    if drive_root.is_dir():
        return True
    if not ALLOW_NO_DRIVE:
        raise RuntimeError(f"Google Drive not mounted at {{drive_root}}.")
    return False

run_id = {run_id!r}
workdir = Path({workdir!r})
workdir.mkdir(parents=True, exist_ok=True)
runtime_deps = workdir / "runtime-deps"
runtime_deps.mkdir(parents=True, exist_ok=True)
assert torch.cuda.is_available(), "Colab GPU runtime required"
gpu_name = torch.cuda.get_device_name(0)
assert "NVIDIA L4" in gpu_name, f"Expected NVIDIA L4 GPU, got {{gpu_name}}"
disk_free = shutil.disk_usage("/content").free
assert disk_free >= 28 * 1024**3, f"Need >= 28 GiB free, got {{disk_free / 1024**3:.2f}} GiB"

drive_root = Path("/content/drive/MyDrive")
drive_mounted = ensure_drive_mounted(drive_root)
drive_dir = drive_root / "TomatoAI" / run_id
if drive_mounted:
    drive_dir.mkdir(parents=True, exist_ok=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check",
     "--no-input", "--no-deps", "--target", str(runtime_deps), "Pillow==13.0.0"],
    check=True,
)
env = os.environ.copy()
env["PYTHONPATH"] = str(runtime_deps) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
probe = "import importlib.metadata as m, json, PIL, torch, torchvision, safetensors; assert m.version('Pillow') == '13.0.0'; print(json.dumps({{'pillow': PIL.__version__, 'torch': torch.__version__, 'torchvision': torchvision.__version__, 'safetensors': safetensors.__version__}}, sort_keys=True))"
versions = json.loads(subprocess.check_output([sys.executable, "-c", probe], env=env, text=True))
info = {{
    "run_id": run_id,
    "run_nonce": secrets.token_hex(8),
    "checked_utc": datetime.now(timezone.utc).isoformat(),
    "gpu": gpu_name,
    "disk_free_bytes": disk_free,
    "drive_mounted": drive_mounted,
    "drive_dir": str(drive_dir),
    "packages": versions,
}}
(workdir / "preflight.json").write_text(json.dumps(info, indent=2) + "\\n", encoding="utf-8")
print("G2_LEAF_V4_1_PREFLIGHT_OK", json.dumps(info, sort_keys=True), flush=True)
'''


def _build_cell2_stage(run_id: str, workdir: str, exp_id: str, manifest_parts: dict[str, Any], code_spec: dict[str, Any]) -> str:
    return f'''import hashlib, json, math, os, shutil, stat
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

RUN_ID = {run_id!r}
WORKDIR = Path({workdir!r})
TARGET = Path("/content")
EXPERIMENT = {exp_id!r}
ARCHIVES = {json.dumps(manifest_parts["archives"], indent=2)}
CODE_SPEC = {json.dumps(code_spec, indent=2)}
DRIVE_DIR = Path("/content/drive/MyDrive/TomatoAI") / RUN_ID

def sha256_file(path: Path) -> str:
    with path.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()

def safe_unzip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zf:
        entries = zf.infolist()
        assert len(entries) == len({{e.filename for e in entries}}), archive.name
        for e in entries:
            assert not stat.S_ISLNK(e.external_attr >> 16), e.filename
            assert (dest / e.filename).resolve().is_relative_to(dest_resolved), e.filename
        zf.extractall(dest)

def stage_file(name: str, expected_bytes: int, expected_sha: str) -> Path:
    dst = TARGET / name
    if dst.is_file() and dst.stat().st_size == expected_bytes and sha256_file(dst) == expected_sha:
        return dst
    src = DRIVE_DIR / name
    assert src.is_file() and src.stat().st_size == expected_bytes and sha256_file(src) == expected_sha, f"Missing or corrupt {{src}}"
    tmp = dst.with_name(dst.name + ".pending")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return dst

for spec in ARCHIVES:
    stage_file(spec["archive_name"], int(spec["total_bytes"]), str(spec["sha256"]))
    print("ARCHIVE_VERIFIED", spec["archive_name"], spec["sha256"], flush=True)

code_zip = stage_file(CODE_SPEC["name"], int(CODE_SPEC["bytes"]), str(CODE_SPEC["sha256"]))
code_dir = WORKDIR / "code"
safe_unzip(code_zip, code_dir)
bh = json.loads((code_dir / "bundle-hashes.json").read_text(encoding="utf-8"))
for rel, exp_sha in bh.get("files_sha256", {{}}).items():
    assert sha256_file(code_dir / rel) == exp_sha, f"bundle-hashes.json mismatch for {{rel}}"
reg = json.loads((code_dir / "registration-v4-1.json").read_text(encoding="utf-8"))
assert reg["run_mode"] == "v4-1-fresh384"
exp = reg["experiments"][EXPERIMENT]
assert exp["bg_composite_prob"] == 0.18
assert exp["hard_pair_reduction"] == "batch_mean" and exp["hard_pair_weight"] == 0.0
assert len(exp["hard_pairs"]) == 8 and len(exp["hard_pair_weights"]) == 8
assert exp["sampler_domain_shares"] == {{"field": 0.58, "greenhouse": 0.12, "controlled": 0.22, "other": 0.08}}
assert set(exp["guardrail_thresholds"].keys()) == {{"min_healthy_nonlab_recall", "min_negative_recall", "min_bs_nonlab_f1"}}
assert len(reg["hard_regression_floors"]) == 13
print("G2_LEAF_V4_1_STAGE_AND_PREFLIGHT_OK", EXPERIMENT, reg["val_select_mode"], flush=True)
'''


def _build_cell3_train(run_id: str, workdir: str, exp_id: str) -> str:
    return f'''import hashlib, json, math, os, re, shutil, stat, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile
import torch

RUN_ID = {run_id!r}
WORKDIR = Path({workdir!r})
CONTENT = Path("/content")
EXPERIMENT = {exp_id!r}
PILOT_MODE = True  # Step 1: True (ep 1..3 + Pilot Stop Gate); Step 2: False (--resume ep 4..30)
ALLOW_PILOT_OVERWRITE = False  # Must stay False unless explicitly resetting a previous Pilot
PILOT_MAX_VRAM_MIB = 6656.0
PILOT_MAX_PROJECTED_CU = 7.00
V4_EP3_REF = 258.764
V4_EP4_30_REF = 276.915
CNN_GRU_FILES = ("leaf-classifier.json", "model.safetensors", "cnn-gru-release.json")
TRAIN_ZIP_NAME = "g2-leaf-v4-1-train-results.zip"

def sha256_file(path: Path) -> str:
    with path.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()

def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".pending")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)

def safe_unzip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zf:
        for e in zf.infolist():
            assert not stat.S_ISLNK(e.external_attr >> 16), e.filename
            assert (dest / e.filename).resolve().is_relative_to(dest_resolved), e.filename
        zf.extractall(dest)

drive_run = Path("/content/drive/MyDrive/TomatoAI") / RUN_ID
drive_exp = drive_run / EXPERIMENT
drive_exp.mkdir(parents=True, exist_ok=True)

code_dir = WORKDIR / "code"
reg_path = code_dir / "registration-v4-1.json"
reg = json.loads(reg_path.read_text(encoding="utf-8"))
exp_cfg = reg["experiments"][EXPERIMENT]

data_dir = WORKDIR / "data"
data_zip = CONTENT / "g2-leaf-v4-1-data.zip"
if not (data_dir / ".extracted_ok").is_file():
    assert sha256_file(data_zip) == reg["inputs_sha256"]["g2_leaf_v4_1_data_zip"]
    safe_unzip(data_zip, data_dir)
    (data_dir / ".extracted_ok").write_text("ok\\n", encoding="utf-8")

manifest_dst = data_dir / exp_cfg["manifest_relpath"]
manifest_sha = reg["inputs_sha256"][exp_cfg["manifest_sha256_key"]]
assert sha256_file(manifest_dst) == manifest_sha
bg_pool_path = (data_dir / exp_cfg["bg_pool_relpath"]).resolve()
assert bg_pool_path.is_dir()

env = os.environ.copy()
env["PYTHONPATH"] = os.pathsep.join([str(WORKDIR / "runtime-deps"), str(code_dir)]) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

# Shared out_dir and --drive-dir between Pilot (ep 1..3) and Full Train (--resume ep 4..30)
out_dir = WORKDIR / "runs" / EXPERIMENT
out_dir.mkdir(parents=True, exist_ok=True)
pilot_epochs = int(exp_cfg.get("pilot_epochs", 3))
gate_path = out_dir / "pilot-stop-gate.json"

if PILOT_MODE:
    stale = [p for p in (out_dir / "last.pt", drive_exp / "last.pt") if p.is_file()]
    if stale and not ALLOW_PILOT_OVERWRITE:
        raise RuntimeError(f"Fresh Pilot refused: stale last.pt exists at {{stale}}")
    if ALLOW_PILOT_OVERWRITE:
        for base in (out_dir, drive_exp):
            for nm in ("last.pt", "pilot-stop-gate.json", "history.json"):
                (base / nm).unlink(missing_ok=True)
    cmd = [
        sys.executable, "-u", "-m", "ai.cnn_gru_train",
        "--registration", str(reg_path), "--experiment", EXPERIMENT,
        "--data", str(data_dir), "--manifest", str(manifest_dst),
        "--output", str(out_dir), "--drive-dir", str(drive_exp),
        "--bg-pool-dir", str(bg_pool_path), "--verify-hashes",
        "--stop-after-epoch", str(pilot_epochs),
    ]
    subprocess.run(cmd, cwd=code_dir, env=env, check=True)
    history = json.loads((out_dir / "history.json").read_text(encoding="utf-8"))
    ep3 = next(r for r in history if int(r["epoch"]) == pilot_epochs)
    assert ep3["stage1"] is False, ep3["stage1"]
    peak_vram = float(ep3["peak_cuda_allocated_mib"])
    t_ep3 = float(ep3["epoch_seconds"])
    t_save = float(ep3["save_checkpoint_seconds"])
    t_mirror = float(ep3["drive_mirror_seconds"])
    proj_ep = V4_EP4_30_REF * t_ep3 / V4_EP3_REF + t_save + t_mirror
    proj_cu = 27.0 * proj_ep * 2.4 / 3600.0
    passed = (peak_vram <= PILOT_MAX_VRAM_MIB) and (proj_cu <= PILOT_MAX_PROJECTED_CU)
    gate = {{
        "passed": bool(passed),
        "experiment_id": EXPERIMENT,
        "manifest_sha256": manifest_sha,
        "last_pt_sha256": sha256_file(out_dir / "last.pt"),
        "epoch": pilot_epochs,
        "stage1": ep3["stage1"],
        "peak_cuda_allocated_mib": peak_vram,
        "t_ep3_train_val": t_ep3,
        "t_save_ckpt": t_save,
        "t_drive_mirror": t_mirror,
        "projected_ep_seconds": round(proj_ep, 4),
        "projected_cu": round(proj_cu, 4),
        "max_projected_cu": PILOT_MAX_PROJECTED_CU,
    }}
    gate_path.write_text(json.dumps(gate, indent=2) + "\\n", encoding="utf-8")
    atomic_copy(gate_path, drive_exp / "pilot-stop-gate.json")
    print("G2_LEAF_V4_1_PILOT_GATE", json.dumps(gate, sort_keys=True), flush=True)
    assert passed, f"PILOT STOP GATE FAILED: {{gate}}"
else:
    if not (out_dir / "last.pt").is_file() and (drive_exp / "last.pt").is_file():
        atomic_copy(drive_exp / "last.pt", out_dir / "last.pt")
        for nm in ("history.json", "pilot-stop-gate.json"):
            if (drive_exp / nm).is_file():
                atomic_copy(drive_exp / nm, out_dir / nm)
        last_state = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
        for art_name, exp_sha in dict(last_state.get("artifacts", {{}})).items():
            atomic_copy(drive_exp / art_name, out_dir / art_name)
            assert sha256_file(out_dir / art_name) == exp_sha, art_name
    assert gate_path.is_file(), "Missing pilot-stop-gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    assert type(gate.get("passed")) is bool and gate["passed"] is True, gate
    assert gate["experiment_id"] == EXPERIMENT and gate["manifest_sha256"] == manifest_sha
    ckpt_meta = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    ckpt_ep = int(ckpt_meta["epoch"])
    assert ckpt_ep >= pilot_epochs
    if ckpt_ep == pilot_epochs:
        assert sha256_file(out_dir / "last.pt") == gate["last_pt_sha256"]

    cmd = [
        sys.executable, "-u", "-m", "ai.cnn_gru_train",
        "--registration", str(reg_path), "--experiment", EXPERIMENT,
        "--data", str(data_dir), "--manifest", str(manifest_dst),
        "--output", str(out_dir), "--drive-dir", str(drive_exp),
        "--bg-pool-dir", str(bg_pool_path), "--verify-hashes", "--resume",
    ]
    proc = subprocess.run(cmd, cwd=code_dir, env=env)
    if proc.returncode == 2:
        for base in (out_dir, drive_exp):
            for nm in ("phase1-frozen-lock.json", "frozen-model.json", TRAIN_ZIP_NAME):
                (base / nm).unlink(missing_ok=True)
            if (base / "model").exists():
                shutil.rmtree(base / "model")
        (CONTENT / TRAIN_ZIP_NAME).unlink(missing_ok=True)
        (drive_run / TRAIN_ZIP_NAME).unlink(missing_ok=True)
        for nm in ("selection-hold.json", "calibration.json", "train.log"):
            if (out_dir / nm).is_file():
                atomic_copy(out_dir / nm, drive_exp / nm)
        print("G2_LEAF_V4_1_HOLD", EXPERIMENT, "exit_code=2 (STOP; do NOT run Cell 4)", flush=True)
    elif proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    else:
        calib = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
        assert calib["calibration_status"] == "OK"
        assert float(calib["negative_rejection_rate_at_threshold"]) >= 0.96
        model_dir = out_dir / "model"

        # Expanded Phase 3 OK diagnostics (2-view horizontal-flip TTA on val_select & val_calib)
        sys.path.insert(0, str(WORKDIR / "runtime-deps"))
        sys.path.insert(0, str(code_dir))
        import csv as _csv
        from PIL import Image as _Image
        from ai.cnn_gru_inference import CnnGruPredictor, validate_cnn_gru_export
        from ai.cnn_gru_model import cnn_gru_eval_transform
        from ai.dinov3_field import CLASSES as _CLASSES
        from ai.dinov3_inference import prediction_from_logits
        _meta = validate_cnn_gru_export(model_dir, require_trained=True)
        _pred = CnnGruPredictor(model_dir, require_trained=True)
        _m = _pred._model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        _dev = next(_m.parameters()).device
        _sz = int(_meta.get("size") or 384)
        _pr = _meta.get("preprocessing") or {{"mean": _meta["mean"], "std": _meta["std"]}}
        _tf = cnn_gru_eval_transform(_sz, _pr["mean"], _pr["std"])
        _t, _th, _mv = float(_meta["temperature"]), float(_meta["threshold"]), str(_meta["model_version"])
        _all_rows = list(_csv.DictReader(manifest_dst.open(encoding="utf-8", newline="")))
        _vs_rows = [r for r in _all_rows if r["split"] == "val_select"]
        _vc_rows = [r for r in _all_rows if r["split"] == "val_calib"]
        def _infer(rows_in):
            rp, acc = [], []
            with torch.inference_mode():
                for i in range(0, len(rows_in), 32):
                    b = rows_in[i : i + 32]
                    x = torch.stack([_tf(_Image.open(data_dir / r["path"]).convert("RGB")) for r in b]).to(device=_dev, dtype=torch.float32)
                    lg = 0.5 * (_m(x).float() + _m(torch.flip(x, dims=[-1])).float())
                    for rl in lg.cpu():
                        rp.append(_CLASSES[int(rl.argmax().item())])
                        pr_o = prediction_from_logits(rl.unsqueeze(0), _mv, temperature=_t, threshold=_th)
                        acc.append(pr_o.status == "ok")
            return rp, acc
        _vs_p, _ = _infer(_vs_rows)
        _vc_p, _vc_a = _infer(_vc_rows)
        def _cf1(pairs, cls):
            tp = sum(1 for t, p in pairs if t == cls and p == cls)
            fp = sum(1 for t, p in pairs if t != cls and p == cls)
            fn = sum(1 for t, p in pairs if t == cls and p != cls)
            pr_v = tp / (tp + fp) if (tp + fp) else 0.0
            rc_v = tp / (tp + fn) if (tp + fn) else 0.0
            f1_v = (2.0 * pr_v * rc_v / (pr_v + rc_v)) if (pr_v + rc_v) else 0.0
            return {{"tp": tp, "fp": fp, "fn": fn, "support": tp + fn, "precision": round(pr_v, 6), "recall": round(rc_v, 6), "f1": round(f1_v, 6)}}
        _nl = [(r, str(r["class_id"]), p) for r, p in zip(_vs_rows, _vs_p, strict=True) if str(r.get("domain", "")) != "controlled"]
        _by_src = {{}}
        for r, p in zip(_vs_rows, _vs_p, strict=True):
            _by_src.setdefault(str(r.get("source") or "unknown"), []).append((str(r["class_id"]), p))
        _bs_srcs = sorted({{str(r.get("source") or "unknown") for r, t, _ in _nl if t == "bacterial_spot"}})
        _loso = {{s: _cf1([(t, p) for r, t, p in _nl if str(r.get("source") or "unknown") != s], "bacterial_spot") for s in _bs_srcs}}
        _faq = {{}}
        for r, t, p in _nl:
            if str(r.get("source") or "") == "agmmu_v1_extension":
                _faq.setdefault(str(r.get("split_block") or r.get("group") or "unknown"), []).append((t, p))
        _vs_rep = {{
            "total_rows": len(_vs_rows),
            "sources": {{s: {{"count": len(ps), "per_class": {{c: _cf1(ps, c) for c in _CLASSES}}}} for s, ps in sorted(_by_src.items())}},
            "leave_one_source_out_bs_nonlab_f1": _loso,
            "agmmu_faq_bs_recall": {{k: _cf1(v, "bacterial_spot") for k, v in sorted(_faq.items())}},
            "eb_nonlab_log_only": _cf1([(t, p) for _, t, p in _nl], "early_blight"),
            "bapari_ablation": {{
                "with_bapari_nonlab_count": len(_nl),
                "without_bapari_nonlab_count": sum(1 for r, _, _ in _nl if str(r.get("source") or "") != "bapari_2025_v1"),
                "ylc_with_bapari": _cf1([(t, p) for _, t, p in _nl], "yellow_leaf_curl"),
                "ylc_without_bapari": _cf1([(t, p) for r, t, p in _nl if str(r.get("source") or "") != "bapari_2025_v1"], "yellow_leaf_curl"),
            }},
        }}
        def _pc_slice(rs, ps):
            nest = {{t: {{p: 0 for p in _CLASSES}} for t in _CLASSES}}
            for r, p in zip(rs, ps, strict=True):
                nest[str(r["class_id"])][p] += 1
            return {{"total": len(rs), "directional_pairs": {{"bacterial_spot->spider_mites": nest["bacterial_spot"]["spider_mites"], "spider_mites->bacterial_spot": nest["spider_mites"]["bacterial_spot"], "septoria_leaf_spot->early_blight": nest["septoria_leaf_spot"]["early_blight"], "early_blight->septoria_leaf_spot": nest["early_blight"]["septoria_leaf_spot"]}}, "confusion_matrix": nest}}
        _pc_rep = {{"all": _pc_slice(_vs_rows, _vs_p), "nonlab": _pc_slice([r for r, _, _ in _nl], [p for _, _, p in _nl])}}
        _bkts = {{b: [] for b in ("F", "S", "M", "X", "baseline")}}
        _pos_cov = {{}}
        for r, p, a in zip(_vc_rows, _vc_p, _vc_a, strict=True):
            if str(r["class_id"]) == "not_tomato_leaf":
                _bkts.setdefault(str(r.get("oos_bucket") or "").strip() or "baseline", []).append((p, a))
            else:
                _pos_cov.setdefault(str(r.get("source") or "unknown"), []).append(a)
        _bsum = {{b: {{"count": len(v), "rejected_at_threshold": sum(1 for _, a in v if not a), "raw_negative_tp": sum(1 for p, _ in v if p == "not_tomato_leaf")}} for b, v in sorted(_bkts.items())}}
        _vc_tot_neg = sum(x["count"] for x in _bsum.values())
        _reg_vc = reg["val_calib_counts"]
        assert _vc_tot_neg == int(_reg_vc["total_neg"]), (_vc_tot_neg, _reg_vc["total_neg"])
        for _bk, _exp_c in _reg_vc["hard_oos_buckets"].items():
            assert _bsum[_bk]["count"] == int(_exp_c), (_bk, _bsum[_bk]["count"], _exp_c)
        _vc_rep = {{"buckets": _bsum, "overall_negative_count": _vc_tot_neg, "positive_coverage_by_source": {{s: {{"count": len(v), "accepted": sum(v), "coverage": round(sum(v) / len(v), 6)}} for s, v in sorted(_pos_cov.items())}}, "calibration_status": calib.get("calibration_status"), "tau_neg": calib.get("tau_neg"), "tau_cov": calib.get("tau_cov")}}
        DIAG_FILES = ("val_select_per_source_report.json", "val_select_pair_confusion.json", "val_calib_hard_oos_by_bucket.json")
        (out_dir / DIAG_FILES[0]).write_text(json.dumps(_vs_rep, indent=2) + "\\n", encoding="utf-8")
        (out_dir / DIAG_FILES[1]).write_text(json.dumps(_pc_rep, indent=2) + "\\n", encoding="utf-8")
        (out_dir / DIAG_FILES[2]).write_text(json.dumps(_vc_rep, indent=2) + "\\n", encoding="utf-8")

        for fn in CNN_GRU_FILES:
            atomic_copy(model_dir / fn, drive_exp / "model" / fn)
        for df in DIAG_FILES:
            atomic_copy(out_dir / df, drive_exp / df)
        lock_payload = {{
            "status": "frozen_before_holdout_prediction",
            "experiment_id": EXPERIMENT,
            "registration_sha256": sha256_file(reg_path),
            "manifest_sha256": manifest_sha,
            "calibration_sha256": sha256_file(out_dir / "calibration.json"),
            "sha256": {{fn: sha256_file(model_dir / fn) for fn in CNN_GRU_FILES}},
            "diagnostics_sha256": {{df: sha256_file(out_dir / df) for df in DIAG_FILES}},
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
        }}
        (out_dir / "phase1-frozen-lock.json").write_text(json.dumps(lock_payload, indent=2) + "\\n", encoding="utf-8")
        atomic_copy(out_dir / "phase1-frozen-lock.json", drive_exp / "phase1-frozen-lock.json")
        train_zip = CONTENT / TRAIN_ZIP_NAME
        with ZipFile(train_zip.with_suffix(".pending"), "w", ZIP_STORED) as zf:
            for fn in CNN_GRU_FILES:
                zf.write(model_dir / fn, f"{{EXPERIMENT}}/model/{{fn}}")
            for nm in ("phase1-frozen-lock.json", "pilot-stop-gate.json", "history.json", "calibration.json", *DIAG_FILES):
                if (out_dir / nm).is_file():
                    zf.write(out_dir / nm, f"{{EXPERIMENT}}/{{nm}}")
        os.replace(train_zip.with_suffix(".pending"), train_zip)
        atomic_copy(train_zip, drive_run / TRAIN_ZIP_NAME)
        print("G2_LEAF_V4_1_FROZEN_OK", TRAIN_ZIP_NAME, sha256_file(train_zip), flush=True)
'''


def summarize_holdout_predictions(
    records: Sequence[Mapping[str, Any]],
    ds_name: str,
    *,
    classes: Sequence[str] = DEFAULT_CLASSES,
) -> dict[str, Any]:
    """Summarize holdout predictions into the exact schema graded by eval_v4_1_benchmark.py."""
    n = len(records)
    if n == 0:
        return {"n": 0, "correct_raw": 0, "all_accuracy": 0.0, "all_macro_f1": 0.0, "per_class": {}, "sources": {}}

    def _compute_pc(items: Sequence[Mapping[str, Any]]) -> tuple[float, dict[str, Any]]:
        truths = [str(r["class_id"]) for r in items]
        preds = [str(r["raw_top1"]) for r in items]
        present = sorted(set(truths))
        pc: dict[str, Any] = {}
        f1s: list[float] = []
        for cls in present:
            tp = sum(1 for t, p in zip(truths, preds, strict=True) if t == cls and p == cls)
            fp = sum(1 for t, p in zip(truths, preds, strict=True) if t != cls and p == cls)
            fn = sum(1 for t, p in zip(truths, preds, strict=True) if t == cls and p != cls)
            sup = tp + fn
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / sup if sup else 0.0
            f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
            pc[cls] = {
                "support": sup,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 6),
                "recall": round(rec, 6),
                "f1": round(f1, 6),
            }
            if sup > 0:
                f1s.append(f1)
        return (sum(f1s) / len(f1s) if f1s else 0.0), pc

    correct_raw = sum(1 for r in records if str(r["class_id"]) == str(r["raw_top1"]))
    all_mf1, per_class = _compute_pc(records)
    pos_rows = [r for r in records if str(r["class_id"]) != "not_tomato_leaf"]
    neg_rows = [r for r in records if str(r["class_id"]) == "not_tomato_leaf"]
    field_rows = [r for r in pos_rows if str(r.get("domain", "")) == "field"]
    field_correct = sum(1 for r in field_rows if str(r["class_id"]) == str(r["raw_top1"]))
    neg_rejected = sum(1 for r in neg_rows if str(r.get("status", "")) != "ok")

    by_src: dict[str, list[Mapping[str, Any]]] = {}
    for r in records:
        by_src.setdefault(str(r.get("source") or "unknown"), []).append(r)
    sources_out: dict[str, Any] = {}
    for src, srows in sorted(by_src.items()):
        smf1, spc = _compute_pc(srows)
        scorr = sum(1 for r in srows if str(r["class_id"]) == str(r["raw_top1"]))
        sources_out[src] = {
            "n": len(srows),
            "correct_raw": scorr,
            "accuracy": round(scorr / len(srows), 6),
            "macro_f1": round(smf1, 6),
            "per_class": spc,
        }

    out: dict[str, Any] = {
        "n": n,
        "correct_raw": correct_raw,
        "all_accuracy": round(correct_raw / n, 6),
        "all_macro_f1": round(all_mf1, 6),
        "field_n": len(field_rows),
        "field_correct": field_correct,
        "field_accuracy": round(field_correct / len(field_rows), 6) if field_rows else None,
        "negative_n": len(neg_rows),
        "negative_rejected": neg_rejected,
        "negative_rejection": round(neg_rejected / len(neg_rows), 6) if neg_rows else None,
        "per_class": per_class,
        "sources": sources_out,
    }
    if ds_name == "external":
        tom_hlt = [r for r in records if str(r.get("source", "")) == "tom2024" and str(r["class_id"]) == "healthy"]
        tw_bs = [r for r in records if str(r.get("source", "")) == "taiwan_tomato" and str(r["class_id"]) == "bacterial_spot"]
        out["tom2024_hlt_n"] = len(tom_hlt)
        out["tom2024_hlt_tp"] = sum(1 for r in tom_hlt if str(r["raw_top1"]) == "healthy")
        out["tom2024_hlt_to_ylc"] = sum(1 for r in tom_hlt if str(r["raw_top1"]) == "yellow_leaf_curl")
        out["taiwan_bs_n"] = len(tw_bs)
        out["taiwan_bs_tp"] = sum(1 for r in tw_bs if str(r["raw_top1"]) == "bacterial_spot")
    elif ds_name == "new_unseen_holdout":
        uae_bs = [r for r in records if str(r["class_id"]) == "bacterial_spot"]
        out["ci_mode"] = "N/A"
        out["uae_bs_n"] = len(uae_bs)
        out["uae_bs_to_sm"] = sum(1 for r in uae_bs if str(r["raw_top1"]) == "spider_mites")
    return out


def _build_cell4_eval(run_id: str, workdir: str, exp_id: str) -> str:
    return f'''import csv, hashlib, json, os, shutil, stat, subprocess, sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile
from PIL import Image
import torch

RUN_ID = {run_id!r}
WORKDIR = Path({workdir!r})
CONTENT = Path("/content")
EXPERIMENT = {exp_id!r}
HOLDOUTS = ("legacy", "external", "plantdisease", "new_unseen_holdout", "ylcv_clean_holdout")
CNN_GRU_FILES = ("leaf-classifier.json", "model.safetensors", "cnn-gru-release.json")

def sha256_file(path: Path) -> str:
    with path.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()

code_dir = WORKDIR / "code"
out_dir = WORKDIR / "runs" / EXPERIMENT
lock_path = out_dir / "phase1-frozen-lock.json"
assert lock_path.is_file(), "STOP: phase1-frozen-lock.json missing (do not run Cell 4 on HOLD)"
lock = json.loads(lock_path.read_text(encoding="utf-8"))
reg = json.loads((code_dir / "registration-v4-1.json").read_text(encoding="utf-8"))
assert lock["registration_sha256"] == sha256_file(code_dir / "registration-v4-1.json")

model_dir = out_dir / "model"
verified_bundle_shas = {{}}
for fn in CNN_GRU_FILES:
    actual_sha = sha256_file(model_dir / fn)
    assert actual_sha == lock["sha256"][fn], f"Evaluated export SHA mismatch for {{fn}}: {{actual_sha}} != {{lock['sha256'][fn]}}"
    verified_bundle_shas[fn] = actual_sha

holdout_dir = WORKDIR / "holdout"
holdout_zip = CONTENT / "g2-leaf-v4-1-holdout.zip"
if not (holdout_dir / ".extracted_ok").is_file():
    assert sha256_file(holdout_zip) == reg["inputs_sha256"]["g2_leaf_v4_1_holdout_zip"]
    with ZipFile(holdout_zip) as zf:
        zf.extractall(holdout_dir)
    (holdout_dir / ".extracted_ok").write_text("ok\\n", encoding="utf-8")

sys.path.insert(0, str(WORKDIR / "runtime-deps"))
sys.path.insert(0, str(code_dir))
from ai.cnn_gru_inference import CnnGruPredictor, validate_cnn_gru_export
from ai.cnn_gru_model import cnn_gru_eval_transform
from ai.dinov3_field import CLASSES
from ai.dinov3_inference import prediction_from_logits

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
meta = validate_cnn_gru_export(model_dir, require_trained=True)
cpu_pred = CnnGruPredictor(model_dir, require_trained=True)
gpu_pred = CnnGruPredictor(model_dir, require_trained=True)
gpu_model = gpu_pred._model.to("cuda").eval()
size = int(meta.get("size") or 384)
prep = meta.get("preprocessing") or {{"mean": meta["mean"], "std": meta["std"]}}
transform = cnn_gru_eval_transform(size, prep["mean"], prep["std"])
temp, thresh, ver = float(meta["temperature"]), float(meta["threshold"]), str(meta["model_version"])

def _compute_pc(items):
    truths = [str(r["class_id"]) for r in items]
    preds = [str(r["raw_top1"]) for r in items]
    pc, f1s = {{}}, []
    for cls in sorted(set(truths)):
        tp = sum(1 for t, p in zip(truths, preds, strict=True) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(truths, preds, strict=True) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(truths, preds, strict=True) if t == cls and p != cls)
        sup = tp + fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / sup if sup else 0.0
        f1 = (2.0 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        pc[cls] = {{"support": sup, "tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 6), "recall": round(rec, 6), "f1": round(f1, 6)}}
        if sup > 0:
            f1s.append(f1)
    return (sum(f1s) / len(f1s) if f1s else 0.0), pc

def _summarize_holdout(records, ds_name):
    n = len(records)
    correct_raw = sum(1 for r in records if str(r["class_id"]) == str(r["raw_top1"]))
    all_mf1, per_class = _compute_pc(records)
    pos_rows = [r for r in records if str(r["class_id"]) != "not_tomato_leaf"]
    neg_rows = [r for r in records if str(r["class_id"]) == "not_tomato_leaf"]
    field_rows = [r for r in pos_rows if str(r.get("domain", "")) == "field"]
    field_correct = sum(1 for r in field_rows if str(r["class_id"]) == str(r["raw_top1"]))
    neg_rejected = sum(1 for r in neg_rows if str(r.get("status", "")) != "ok")
    by_src = {{}}
    for r in records:
        by_src.setdefault(str(r.get("source") or "unknown"), []).append(r)
    sources_out = {{}}
    for src, srows in sorted(by_src.items()):
        smf1, spc = _compute_pc(srows)
        scorr = sum(1 for r in srows if str(r["class_id"]) == str(r["raw_top1"]))
        sources_out[src] = {{"n": len(srows), "correct_raw": scorr, "accuracy": round(scorr / len(srows), 6), "macro_f1": round(smf1, 6), "per_class": spc}}
    out = {{
        "n": n, "correct_raw": correct_raw, "all_accuracy": round(correct_raw / n, 6), "all_macro_f1": round(all_mf1, 6),
        "field_n": len(field_rows), "field_correct": field_correct, "field_accuracy": round(field_correct / len(field_rows), 6) if field_rows else None,
        "negative_n": len(neg_rows), "negative_rejected": neg_rejected, "negative_rejection": round(neg_rejected / len(neg_rows), 6) if neg_rows else None,
        "per_class": per_class, "sources": sources_out,
    }}
    if ds_name == "external":
        tom_hlt = [r for r in records if str(r.get("source", "")) == "tom2024" and str(r["class_id"]) == "healthy"]
        tw_bs = [r for r in records if str(r.get("source", "")) == "taiwan_tomato" and str(r["class_id"]) == "bacterial_spot"]
        out["tom2024_hlt_n"] = len(tom_hlt)
        out["tom2024_hlt_tp"] = sum(1 for r in tom_hlt if str(r["raw_top1"]) == "healthy")
        out["tom2024_hlt_to_ylc"] = sum(1 for r in tom_hlt if str(r["raw_top1"]) == "yellow_leaf_curl")
        out["taiwan_bs_n"] = len(tw_bs)
        out["taiwan_bs_tp"] = sum(1 for r in tw_bs if str(r["raw_top1"]) == "bacterial_spot")
    elif ds_name == "new_unseen_holdout":
        uae_bs = [r for r in records if str(r["class_id"]) == "bacterial_spot"]
        out["ci_mode"] = "N/A"
        out["uae_bs_n"] = len(uae_bs)
        out["uae_bs_to_sm"] = sum(1 for r in uae_bs if str(r["raw_top1"]) == "spider_mites")
    return out

drive_exp = Path("/content/drive/MyDrive/TomatoAI") / RUN_ID / EXPERIMENT
results = {{}}
parity_imgs = []
for ds in HOLDOUTS:
    root = holdout_dir / ds
    rows = list(csv.DictReader((root / "test.csv").open(encoding="utf-8", newline="")))
    parity_imgs.append((ds, root / rows[0]["path"]))
    recs = []
    with torch.inference_mode():
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            xs = [transform(Image.open(root / r["path"]).convert("RGB")) for r in batch]
            x = torch.stack(xs).to(device="cuda", dtype=torch.float32)
            logits = 0.5 * (gpu_model(x).float() + gpu_model(torch.flip(x, dims=[-1])).float())
            for r, row_logits in zip(batch, logits.cpu(), strict=True):
                raw_top = CLASSES[int(row_logits.argmax().item())]
                pred = prediction_from_logits(row_logits.unsqueeze(0), ver, temperature=temp, threshold=thresh)
                recs.append({{**r, "raw_top1": raw_top, "prediction": pred.class_id or "uncertain", "status": pred.status}})
    pred_csv = out_dir / f"{{EXPERIMENT}}-{{ds}}-predictions.csv"
    with pred_csv.open("w", encoding="utf-8", newline="") as sf:
        w = csv.DictWriter(sf, ("path", "sha256", "class_id", "source", "domain", "group", "raw_top1", "prediction", "status"), extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    shutil.copy2(pred_csv, drive_exp / pred_csv.name)
    results[ds] = _summarize_holdout(recs, ds)

max_abs = 0.0
with torch.inference_mode():
    for ds, p in parity_imgs:
        im = Image.open(p).convert("RGB")
        x_cpu = transform(im).unsqueeze(0).to(dtype=torch.float32)
        cpu_logits = 0.5 * (cpu_pred._model(x_cpu).float() + cpu_pred._model(torch.flip(x_cpu, dims=[-1])).float())
        x_gpu = x_cpu.to("cuda")
        gpu_logits = 0.5 * (gpu_model(x_gpu).float() + gpu_model(torch.flip(x_gpu, dims=[-1])).float()).cpu()
        max_abs = max(max_abs, float((cpu_logits - gpu_logits).abs().max().item()))
assert max_abs < 1e-5, f"FP32 CPU/GPU 2-view TTA parity failed: {{max_abs}}"

payload = {{"experiment_id": EXPERIMENT, "bundle_sha256": verified_bundle_shas, "fp32_cpu_gpu_2view_tta_max_abs_diff": max_abs, "holdouts": results}}
eval_path = out_dir / "colab-5holdout-results.json"
eval_path.write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")
shutil.copy2(eval_path, drive_exp / eval_path.name)
print("G2_LEAF_V4_1_COLAB_EVAL_OK", "max_abs_diff=", max_abs, flush=True)
'''


def build_notebook_dict(
    *,
    manifest_parts_path: Path = _REPO_ROOT / ".scratch" / RUN_ID / "bundle/manifest-parts.json",
    bundle_hashes_path: Path = _REPO_ROOT / ".scratch" / RUN_ID / "bundle/bundle-hashes.json",
) -> dict[str, Any]:
    mp = json.loads(manifest_parts_path.read_text(encoding="utf-8"))
    bh = json.loads(bundle_hashes_path.read_text(encoding="utf-8"))
    code_spec = bh["code_zip"]
    cells_src = [
        _build_cell1_preflight(RUN_ID, DEFAULT_WORKDIR),
        _build_cell2_stage(RUN_ID, DEFAULT_WORKDIR, DEFAULT_EXPERIMENT, mp, code_spec),
        _build_cell3_train(RUN_ID, DEFAULT_WORKDIR, DEFAULT_EXPERIMENT),
        _build_cell4_eval(RUN_ID, DEFAULT_WORKDIR, DEFAULT_EXPERIMENT),
    ]
    for idx, src in enumerate(cells_src, 1):
        ast.parse(src, filename=f"cell_{idx}.py")
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "id": f"v4-1-cell-{i}",
                "metadata": {},
                "outputs": [],
                "source": src.splitlines(keepends=True),
            }
            for i, src in enumerate(cells_src, 1)
        ],
    }


def write_notebook(
    out_path: Path = _PROGRESS_DIR / "g2-leaf-v4-1-colab.ipynb",
    *,
    stage_copy_dir: Path | None = _REPO_ROOT / ".scratch" / RUN_ID / "drive-staging" / RUN_ID,
) -> dict[str, Any]:
    nb = build_notebook_dict()
    text = json.dumps(nb, indent=2) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".pending")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out_path)
    sha = _sha256_file(out_path)
    staged_path: str | None = None
    if stage_copy_dir is not None and stage_copy_dir.is_dir():
        dst = stage_copy_dir / out_path.name
        _atomic_copy(out_path, dst)
        assert _sha256_file(dst) == sha
        staged_path = dst.as_posix()
    return {"notebook_path": out_path.as_posix(), "sha256": sha, "staged_copy": staged_path}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-notebook", action="store_true")
    parser.add_argument("--out", type=Path, default=_PROGRESS_DIR / "g2-leaf-v4-1-colab.ipynb")
    args = parser.parse_args(argv)
    if args.write_notebook:
        info = write_notebook(args.out)
        print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
