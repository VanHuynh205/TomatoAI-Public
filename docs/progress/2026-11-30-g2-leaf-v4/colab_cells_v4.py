"""Generate self-contained Colab notebook cells and Phase 3 helpers for G2-Leaf v4."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, TypeGuard

RUN_ID = "g2-leaf-v4-20261130"
DEFAULT_RUN_ID = RUN_ID
DEFAULT_WORKDIR = "/content/g2-leaf-v4-run"
DEFAULT_EXPERIMENT = "G2_v4_B_fresh384"
DEFAULT_EXPERIMENTS = (DEFAULT_EXPERIMENT,)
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
PILOT_MAX_VRAM_MIB = 6656.0
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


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


def validate_v4_registration_preflight(
    reg: dict[str, Any],
    exp_id: str = DEFAULT_EXPERIMENT,
) -> None:
    """Validate G2-Leaf v4 registration invariants before launching Colab L4 training."""
    run_mode = reg.get("run_mode")
    if run_mode not in ("v4-core", "v4-full"):
        raise ValueError(f"Invalid run_mode={run_mode!r}; expected 'v4-core' or 'v4-full'")

    experiments = reg.get("experiments")
    if not isinstance(experiments, dict) or exp_id not in experiments:
        raise ValueError(f"Missing experiment {exp_id!r} in registration.experiments")
    exp = experiments[exp_id]
    if not isinstance(exp, dict):
        raise TypeError(f"Experiment config for {exp_id!r} must be a dict")

    # Astra #5: lock threshold_scope to nonlab_in_domain
    if exp.get("threshold_scope") != "nonlab_in_domain":
        raise ValueError(
            f"{exp_id}: threshold_scope must be 'nonlab_in_domain', got {exp.get('threshold_scope')!r}"
        )

    # Astra #8: non-empty guardrail_thresholds with all 3 required keys in (0.0, 1.0]
    guardrails = exp.get("guardrail_thresholds")
    if not isinstance(guardrails, dict) or not guardrails:
        raise ValueError(f"{exp_id}: guardrail_thresholds must be a non-empty dict")
    missing_keys = [k for k in REQUIRED_GUARDRAIL_KEYS if k not in guardrails]
    if missing_keys:
        raise ValueError(f"{exp_id}: guardrail_thresholds missing keys {missing_keys}")
    for key in REQUIRED_GUARDRAIL_KEYS:
        val = guardrails[key]
        if not _is_finite_number(val) or not (0.0 < float(val) <= 1.0):
            raise ValueError(
                f"{exp_id}: guardrail_thresholds[{key!r}]={val!r} must be finite float in (0.0, 1.0]"
            )

    if exp.get("select_cooldown_only") is not True:
        raise ValueError(f"{exp_id}: select_cooldown_only must be True")

    for field, expected in (
        ("min_neg_rejection", 0.96),
        ("target_coverage", 0.80),
        ("bg_composite_prob", 0.25),
        ("hard_pair_weight", 0.08),
    ):
        val = exp.get(field)
        if not _is_finite_number(val) or float(val) != expected:
            raise ValueError(f"{exp_id}: {field} must be {expected}, got {val!r}")

    shares = exp.get("sampler_domain_shares")
    if not isinstance(shares, dict) or not shares:
        raise ValueError(f"{exp_id}: sampler_domain_shares must be a non-empty dict")
    for dom, weight in shares.items():
        if not _is_finite_number(weight) or float(weight) < 0.0:
            raise ValueError(f"{exp_id}: invalid sampler_domain_shares[{dom!r}]={weight!r}")
    share_sum = sum((Fraction(str(float(v))) for v in shares.values()), Fraction(0))
    if abs(share_sum - Fraction(1)) > Fraction(1, 1_000_000):
        raise ValueError(
            f"{exp_id}: sum(sampler_domain_shares)={float(share_sum):.8f} deviates from 1.0 by > 1e-6"
        )

    name = exp.get("name")
    if not isinstance(name, str) or not name or len(name) > 64:
        raise ValueError(f"{exp_id}: name must be non-empty str with len <= 64, got {name!r}")

    hard_pairs = exp.get("hard_pairs")
    if not isinstance(hard_pairs, list) or len(hard_pairs) != 6:
        raise ValueError(
            f"{exp_id}: hard_pairs must be a list of length 6, got {type(hard_pairs).__name__}"
        )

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


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".pending")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _purge_stale_exports(target_dir: Path) -> None:
    for fname in ("phase1-frozen-lock.json", "frozen-model.json"):
        (target_dir / fname).unlink(missing_ok=True)
    model_dir = target_dir / "model"
    if model_dir.exists():
        shutil.rmtree(model_dir)


def handle_hold_cleanup(out_dir: Path, drive_exp: Path | None) -> None:
    """Clean stale frozen/export artifacts on HOLD and mirror hold evidence to Drive (Astra #2/#6)."""
    _purge_stale_exports(out_dir)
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
    """Build the 3 mandatory Phase 3 Astra #9 diagnostic reports from per-row predictions."""
    if len(val_select_rows) != len(val_select_preds):
        raise ValueError("val_select_rows and val_select_preds length mismatch")
    if not (len(val_calib_rows) == len(val_calib_preds) == len(val_calib_accepted)):
        raise ValueError("val_calib_rows, val_calib_preds, val_calib_accepted length mismatch")

    class_list = list(classes)

    # 1. val_select_per_source_report
    by_source: dict[str, list[tuple[str, str]]] = {}
    for row, pred in zip(val_select_rows, val_select_preds, strict=True):
        src = str(row.get("source") or "unknown")
        by_source.setdefault(src, []).append((str(row["class_id"]), str(pred)))

    sources_report: dict[str, Any] = {}
    for src in sorted(by_source):
        pairs = by_source[src]
        per_class: dict[str, Any] = {}
        for cls in class_list:
            tp = sum(1 for t, p in pairs if t == cls and p == cls)
            fp = sum(1 for t, p in pairs if t != cls and p == cls)
            fn = sum(1 for t, p in pairs if t == cls and p != cls)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            per_class[cls] = {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "support": tp + fn,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
            }
        sources_report[src] = {"count": len(pairs), "per_class": per_class}

    val_select_per_source_report = {
        "total_rows": len(val_select_rows),
        "sources": sources_report,
    }

    # 2. val_select_pair_confusion (all + nonlab)
    nonlab_rows = [r for r in val_select_rows if str(r.get("domain", "")) != "controlled"]
    nonlab_preds = [
        p
        for r, p in zip(val_select_rows, val_select_preds, strict=True)
        if str(r.get("domain", "")) != "controlled"
    ]
    val_select_pair_confusion = {
        "all": _pair_confusion_slice(val_select_rows, val_select_preds, class_list),
        "nonlab": _pair_confusion_slice(nonlab_rows, nonlab_preds, class_list),
    }

    # 3. val_calib_hard_oos_by_bucket
    bucket_rows: dict[str, list[tuple[str, bool]]] = {
        b: [] for b in ("F", "S", "M", "X", "baseline")
    }
    for row, pred, accepted in zip(
        val_calib_rows, val_calib_preds, val_calib_accepted, strict=True
    ):
        if str(row["class_id"]) != "not_tomato_leaf":
            continue
        raw_bucket = str(row.get("oos_bucket") or "").strip()
        bucket = raw_bucket if raw_bucket else "baseline"
        bucket_rows.setdefault(bucket, []).append((str(pred), bool(accepted)))

    buckets_summary: dict[str, Any] = {}
    total_neg = 0
    total_rej = 0
    total_raw_neg = 0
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

    val_calib_hard_oos_by_bucket = {
        "buckets": buckets_summary,
        "overall_negative_count": total_neg,
        "overall_neg_rej_rate": round(total_rej / total_neg, 6) if total_neg > 0 else None,
        "overall_raw_negative_recall": (
            round(total_raw_neg / total_neg, 6) if total_neg > 0 else None
        ),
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


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


_DRIVE_GUARD = """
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
        raise RuntimeError(
            f"Google Drive not mounted at {drive_root}. "
            "Mount Drive or set ALLOW_NO_DRIVE = True explicitly."
        )
    return False
"""

_PREFLIGHT_PROBE = """import importlib.metadata as meta, json, PIL, safetensors, torch, torchvision, numpy
assert meta.version("Pillow") == "13.0.0", meta.version("Pillow")
assert PIL.__version__ == "13.0.0", PIL.__version__
print(json.dumps({
    "pillow": PIL.__version__,
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "safetensors": safetensors.__version__,
    "numpy": numpy.__version__,
}, sort_keys=True))
"""

_PREFLIGHT_BODY = """
run_id = __RUN_ID__
workdir = Path(__WORKDIR__)
workdir.mkdir(parents=True, exist_ok=True)
runtime_deps = workdir / "runtime-deps"
runtime_deps.mkdir(parents=True, exist_ok=True)
run_nonce = secrets.token_hex(8)
assert torch.cuda.is_available(), "Colab GPU runtime required"
gpu_name = torch.cuda.get_device_name(0)
assert "NVIDIA L4" in gpu_name, f"Expected NVIDIA L4 GPU, got {gpu_name}"
disk_free = shutil.disk_usage("/content").free
MIN_DISK_FREE_BYTES = 28 * 1024**3
assert disk_free >= MIN_DISK_FREE_BYTES, (
    f"Need >= 28 GiB free on /content, got {disk_free / 1024**3:.2f} GiB"
)

drive_root = Path("/content/drive/MyDrive")
drive_mounted = ensure_drive_mounted(drive_root)
drive_dir = drive_root / "TomatoAI" / run_id
if drive_mounted:
    drive_dir.mkdir(parents=True, exist_ok=True)

pip_log = workdir / "setup-pip.log"
with pip_log.open("w", encoding="utf-8") as log:
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "--quiet",
            "--disable-pip-version-check", "--no-input", "--no-deps",
            "--target", str(runtime_deps), "Pillow==13.0.0",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
    )

env = os.environ.copy()
env["PYTHONPATH"] = str(runtime_deps) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
probe = __PROBE__
versions = json.loads(subprocess.check_output([sys.executable, "-c", probe], env=env, text=True))
info = {
    "run_id": run_id,
    "run_nonce": run_nonce,
    "checked_utc": datetime.now(timezone.utc).isoformat(),
    "python": sys.version.split()[0],
    "gpu": gpu_name,
    "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
    "disk_free_bytes": disk_free,
    "drive_mounted": drive_mounted,
    "drive_dir": str(drive_dir),
    "runtime_deps": str(runtime_deps),
    "packages": versions,
}
(workdir / "preflight.json").write_text(json.dumps(info, indent=2) + "\\n", encoding="utf-8")
print("G2_LEAF_V4_PREFLIGHT", json.dumps(info, sort_keys=True), flush=True)
"""

_PREFLIGHT_VALIDATOR_SNIPPET = """
REQUIRED_GUARDRAIL_KEYS = ("min_healthy_nonlab_recall", "min_negative_recall", "min_bs_nonlab_f1")
DEFAULT_COLAB_HOLDOUTS = ("legacy", "external", "plantdisease", "new_unseen_holdout", "ylcv_clean_holdout")
DEFAULT_LOCAL_ONLY_HOLDOUTS = ("slif", "test_rar")
REQUIRED_EVAL_SLICES = {"tag_L_unexposed": 136, "tag_L_clean_unexposed": 121, "external_unexposed": 459}


def validate_v4_registration_preflight(reg: dict, exp_id: str = "G2_v4_B_fresh384") -> None:
    assert reg.get("run_mode") in ("v4-core", "v4-full"), reg.get("run_mode")
    exp = reg["experiments"][exp_id]
    assert exp.get("threshold_scope") == "nonlab_in_domain", exp.get("threshold_scope")
    gr = exp.get("guardrail_thresholds")
    assert isinstance(gr, dict) and all(k in gr for k in REQUIRED_GUARDRAIL_KEYS), gr
    for k in REQUIRED_GUARDRAIL_KEYS:
        v = gr[k]
        assert not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v)) and 0.0 < float(v) <= 1.0, (k, v)
    assert exp.get("select_cooldown_only") is True
    for fld, expected in (("min_neg_rejection", 0.96), ("target_coverage", 0.80), ("bg_composite_prob", 0.25), ("hard_pair_weight", 0.08)):
        v = exp.get(fld)
        assert not isinstance(v, bool) and isinstance(v, (int, float)) and float(v) == expected, (fld, v)
    shares = exp["sampler_domain_shares"]
    assert abs(sum((Fraction(str(float(v))) for v in shares.values()), Fraction(0)) - Fraction(1)) <= Fraction(1, 1_000_000)
    assert isinstance(exp.get("name"), str) and 0 < len(exp["name"]) <= 64
    assert isinstance(exp.get("hard_pairs"), list) and len(exp["hard_pairs"]) == 6
    ch = set(reg["holdout_datasets"].keys() if isinstance(reg["holdout_datasets"], dict) else reg["holdout_datasets"])
    assert set(DEFAULT_COLAB_HOLDOUTS).issubset(ch), ch
    lh = set(reg["local_only_holdout_datasets"].keys() if isinstance(reg["local_only_holdout_datasets"], dict) else reg["local_only_holdout_datasets"])
    assert set(DEFAULT_LOCAL_ONLY_HOLDOUTS).issubset(lh), lh
    slices = reg["registered_eval_slices"]
    for sname, scnt in REQUIRED_EVAL_SLICES.items():
        sraw = slices[sname]
        actual = sraw["count"] if isinstance(sraw, dict) and "count" in sraw else len(sraw.get("ids", sraw) if isinstance(sraw, dict) else sraw)
        assert actual == scnt, (sname, actual, scnt)
"""

_STAGE_BODY = """
MAX_PART_BYTES = 52_428_800
run_id = __RUN_ID__
workdir = Path(__WORKDIR__)
target = Path(__TARGET_DIR__)
experiment = __EXPERIMENT__
assert str(target) == "/content", f"Expected target_dir='/content', got {target}"
drive_root = Path("/content/drive/MyDrive")
drive_mounted = ensure_drive_mounted(drive_root)
drive_dir = drive_root / "TomatoAI" / run_id
archives = __ARCHIVES__
code_spec = __CODE_SPEC__


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_unzip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zf:
        entries = zf.infolist()
        assert len(entries) == len({e.filename for e in entries}), archive.name
        for entry in entries:
            assert not stat.S_ISLNK(entry.external_attr >> 16), entry.filename
            t = (dest / entry.filename).resolve()
            assert t.is_relative_to(dest_resolved), entry.filename
        zf.extractall(dest)


def copy_from_drive(name: str, expected_bytes: int | None, expected_sha: str | None) -> bool:
    dst = target / name
    if dst.is_file() and (expected_bytes is None or dst.stat().st_size == expected_bytes):
        if expected_sha is None or sha256_file(dst) == expected_sha:
            return True
    src = drive_dir / name
    if drive_mounted and drive_dir.is_dir() and src.is_file():
        if expected_bytes is not None and src.stat().st_size != expected_bytes:
            return False
        if expected_sha is not None and sha256_file(src) != expected_sha:
            return False
        tmp = dst.with_name(dst.name + ".pending")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        return True
    return False


for spec in archives:
    archive_name = spec["archive_name"]
    total_bytes = spec["total_bytes"]
    archive_sha = spec["sha256"]
    archive_path = target / archive_name
    if copy_from_drive(archive_name, total_bytes, archive_sha):
        print("ARCHIVE_READY", archive_name, total_bytes, archive_sha, flush=True)
        continue
    part_paths = []
    for part in spec["parts"]:
        pname = part["part_name"]
        pbytes = part["bytes"]
        psha = part["sha256"]
        assert pbytes <= MAX_PART_BYTES, f"{pname} exceeds 50 MiB limit: {pbytes}"
        ppath = target / pname
        if not copy_from_drive(pname, pbytes, psha):
            from google.colab import files
            while not (ppath.is_file() and ppath.stat().st_size == pbytes and sha256_file(ppath) == psha):
                if ppath.exists():
                    ppath.unlink()
                print("UPLOAD_PART_WAIT", pname, pbytes, flush=True)
                _ = files.upload(target_dir="/content")
        assert ppath.stat().st_size == pbytes and sha256_file(ppath) == psha, pname
        part_paths.append(ppath)
    tmp_zip = archive_path.with_name(archive_name + ".pending")
    with tmp_zip.open("wb") as out:
        for ppath in part_paths:
            with ppath.open("rb") as src:
                shutil.copyfileobj(src, out, length=1024 * 1024)
    os.replace(tmp_zip, archive_path)
    assert archive_path.stat().st_size == total_bytes and sha256_file(archive_path) == archive_sha, archive_name
    for ppath in part_paths:
        ppath.unlink(missing_ok=True)
    print("ARCHIVE_ASSEMBLED", archive_name, total_bytes, archive_sha, flush=True)

cname = code_spec["name"]
cbytes = code_spec.get("bytes")
csha = code_spec.get("sha256")
cpath = target / cname
if not copy_from_drive(cname, cbytes, csha):
    from google.colab import files
    while not (
        cpath.is_file()
        and (cbytes is None or cpath.stat().st_size == cbytes)
        and (csha is None or sha256_file(cpath) == csha)
    ):
        if cpath.exists():
            cpath.unlink()
        print("UPLOAD_CODE_WAIT", cname, flush=True)
        _ = files.upload(target_dir="/content")
assert cpath.is_file()
if cbytes is not None:
    assert cpath.stat().st_size == cbytes, cname
if csha is not None:
    assert sha256_file(cpath) == csha, cname
print("UPLOAD_ALL_VERIFIED", cname, cpath.stat().st_size, sha256_file(cpath), flush=True)

code_dir = workdir / "code"
safe_unzip(cpath, code_dir)
reg_path = code_dir / "registration-v4.json"
reg = json.loads(reg_path.read_text(encoding="utf-8"))
validate_v4_registration_preflight(reg, exp_id=experiment)
print("G2_LEAF_V4_PREFLIGHT_REG_OK", experiment, reg["run_mode"], flush=True)
"""

_FROZEN_INPUT_CHECK = """
def check_frozen_inputs(lock: dict, experiment: str, registration_path: Path, manifest_path: Path) -> None:
    if (
        lock.get("experiment_id") != experiment
        or lock.get("registration_sha256") != sha256_file(registration_path)
        or lock.get("manifest_sha256") != sha256_file(manifest_path)
    ):
        raise ValueError(f"Conflicting frozen experiment inputs: {experiment}")


def verify_v4_calibration_gate(
    calib_path: Path,
    exp_id: str,
    *,
    min_neg_rejection: float = 0.96,
    expected_sha256: str | None = None,
    require_sha256: bool = False,
) -> dict:
    assert calib_path.is_file(), f"Missing calibration.json for {exp_id}: {calib_path}"
    actual_sha = sha256_file(calib_path)
    if require_sha256 and not expected_sha256:
        raise ValueError(f"{exp_id}: phase1-frozen-lock.json missing calibration_sha256")
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"{exp_id}: calibration.json SHA-256 mismatch ({actual_sha} != {expected_sha256})"
        )
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    if calib.get("calibration_status") != "OK":
        raise RuntimeError(
            f"STOP GATE: {exp_id} calibration_status={calib.get('calibration_status')!r} != 'OK'"
        )
    neg_rej = calib.get("negative_rejection_rate_at_threshold")
    if (
        neg_rej is None
        or isinstance(neg_rej, bool)
        or not isinstance(neg_rej, (int, float))
        or not math.isfinite(float(neg_rej))
        or float(neg_rej) < min_neg_rejection
    ):
        raise RuntimeError(
            f"STOP GATE: {exp_id} negative_rejection_rate_at_threshold={neg_rej!r} < {min_neg_rejection}"
        )
    return calib
"""

_DIAGNOSTICS_SCRIPT = """import csv, json, sys
from pathlib import Path
from PIL import Image
import torch
from ai.cnn_gru_inference import CnnGruPredictor, validate_cnn_gru_export
from ai.cnn_gru_model import cnn_gru_eval_transform
from ai.dinov3_field import CLASSES
from ai.dinov3_inference import prediction_from_logits

data_dir = Path(sys.argv[1])
manifest_path = Path(sys.argv[2])
out_dir = Path(sys.argv[3])
model_dir = out_dir / "model"
calib = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))

meta_cfg = validate_cnn_gru_export(model_dir, require_trained=True)
leaf_cfg = json.loads((model_dir / "leaf-classifier.json").read_text(encoding="utf-8"))
size = int(meta_cfg.get("size") or leaf_cfg.get("size") or 384)
prep = meta_cfg.get("preprocessing") or leaf_cfg.get("preprocessing") or {
    "mean": meta_cfg.get("mean") or leaf_cfg["mean"],
    "std": meta_cfg.get("std") or leaf_cfg["std"],
}
temp = float(meta_cfg["temperature"])
thresh = float(meta_cfg["threshold"])
ver = str(meta_cfg["model_version"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
predictor = CnnGruPredictor(model_dir, require_trained=True)
model = predictor._model.to(device).eval()
transform = cnn_gru_eval_transform(size, prep["mean"], prep["std"])

all_rows = list(csv.DictReader(manifest_path.open(encoding="utf-8", newline="")))
val_select_rows = [r for r in all_rows if r["split"] == "val_select"]
val_calib_rows = [r for r in all_rows if r["split"] == "val_calib"]


def infer_rows(rows: list[dict]) -> tuple[list[str], list[bool]]:
    raw_preds: list[str] = []
    accepted: list[bool] = []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = rows[start : start + 32]
            tensors = []
            for r in batch:
                with Image.open(data_dir / r["path"]) as im:
                    im.load()
                    tensors.append(transform(im))
            x = torch.stack(tensors).to(device=device, dtype=torch.float32)
            logits = 0.5 * (model(x).float() + model(torch.flip(x, dims=[-1])).float())
            for row_logits in logits.cpu():
                raw_preds.append(CLASSES[int(row_logits.argmax().item())])
                pred = prediction_from_logits(
                    row_logits.unsqueeze(0), ver, temperature=temp, threshold=thresh
                )
                accepted.append(pred.status == "predicted")
    return raw_preds, accepted


sel_preds, _ = infer_rows(val_select_rows)
cal_preds, cal_accepted = infer_rows(val_calib_rows)

# 1. val_select_per_source_report
by_source: dict[str, list[tuple[str, str]]] = {}
for row, pred in zip(val_select_rows, sel_preds, strict=True):
    by_source.setdefault(str(row.get("source") or "unknown"), []).append((str(row["class_id"]), pred))
sources_report = {}
for src in sorted(by_source):
    pairs = by_source[src]
    per_cls = {}
    for cls in CLASSES:
        tp = sum(1 for t, p in pairs if t == cls and p == cls)
        fp = sum(1 for t, p in pairs if t != cls and p == cls)
        fn = sum(1 for t, p in pairs if t == cls and p != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_cls[cls] = {"tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
                        "precision": round(prec, 6), "recall": round(rec, 6), "f1": round(f1, 6)}
    sources_report[src] = {"count": len(pairs), "per_class": per_cls}
(out_dir / "val_select_per_source_report.json").write_text(
    json.dumps({"total_rows": len(val_select_rows), "sources": sources_report}, indent=2) + "\\n",
    encoding="utf-8",
)


def pair_slice(rows: list[dict], preds: list[str]) -> dict:
    idx_map = {c: i for i, c in enumerate(CLASSES)}
    mat = [[0 for _ in CLASSES] for _ in CLASSES]
    nested = {t: {p: 0 for p in CLASSES} for t in CLASSES}
    for r, p in zip(rows, preds, strict=True):
        t = str(r["class_id"])
        if t in idx_map and p in idx_map:
            mat[idx_map[t]][idx_map[p]] += 1
            nested[t][p] += 1
    return {
        "total": len(rows),
        "classes": list(CLASSES),
        "directional_pairs": {
            "bacterial_spot->spider_mites": nested["bacterial_spot"]["spider_mites"],
            "spider_mites->bacterial_spot": nested["spider_mites"]["bacterial_spot"],
            "septoria_leaf_spot->early_blight": nested["septoria_leaf_spot"]["early_blight"],
            "early_blight->septoria_leaf_spot": nested["early_blight"]["septoria_leaf_spot"],
        },
        "confusion_matrix": nested,
        "matrix_9x9": mat,
    }


nl_rows = [r for r in val_select_rows if str(r.get("domain", "")) != "controlled"]
nl_preds = [p for r, p in zip(val_select_rows, sel_preds, strict=True) if str(r.get("domain", "")) != "controlled"]
(out_dir / "val_select_pair_confusion.json").write_text(
    json.dumps({"all": pair_slice(val_select_rows, sel_preds), "nonlab": pair_slice(nl_rows, nl_preds)}, indent=2) + "\\n",
    encoding="utf-8",
)

# 3. val_calib_hard_oos_by_bucket
buckets: dict[str, list[tuple[str, bool]]] = {b: [] for b in ("F", "S", "M", "X", "baseline")}
for r, p, acc in zip(val_calib_rows, cal_preds, cal_accepted, strict=True):
    if str(r["class_id"]) != "not_tomato_leaf":
        continue
    b = str(r.get("oos_bucket") or "").strip() or "baseline"
    buckets.setdefault(b, []).append((p, acc))
b_summary = {}
t_neg = t_rej = t_raw = 0
for b in sorted(buckets):
    items = buckets[b]
    cnt = len(items)
    rej = sum(1 for _, acc in items if not acc)
    raw_neg = sum(1 for p, _ in items if p == "not_tomato_leaf")
    t_neg += cnt
    t_rej += rej
    t_raw += raw_neg
    b_summary[b] = {
        "count": cnt, "rejected_at_threshold": rej,
        "neg_rej_rate": round(rej / cnt, 6) if cnt > 0 else None,
        "raw_negative_tp": raw_neg,
        "raw_negative_recall": round(raw_neg / cnt, 6) if cnt > 0 else None,
    }
(out_dir / "val_calib_hard_oos_by_bucket.json").write_text(
    json.dumps({
        "buckets": b_summary,
        "overall_negative_count": t_neg,
        "overall_neg_rej_rate": round(t_rej / t_neg, 6) if t_neg > 0 else None,
        "overall_raw_negative_recall": round(t_raw / t_neg, 6) if t_neg > 0 else None,
        "tau_neg": calib.get("tau_neg"),
        "tau_cov": calib.get("tau_cov"),
        "feasible_interval": calib.get("feasible_interval"),
        "calibration_status": calib.get("calibration_status"),
    }, indent=2) + "\\n",
    encoding="utf-8",
)
print("G2_LEAF_V4_DIAGNOSTICS_OK", len(val_select_rows), len(val_calib_rows), flush=True)
"""

_TRAIN_BODY = """
CONTENT = Path("/content")
RUN_ID = __RUN_ID__
WORKDIR = Path(__WORKDIR__)
EXPERIMENT = __EXPERIMENT__
CNN_GRU_FILES = ("leaf-classifier.json", "model.safetensors", "cnn-gru-release.json")
DIAGNOSTIC_FILES = (
    "val_select_per_source_report.json",
    "val_select_pair_confusion.json",
    "val_calib_hard_oos_by_bucket.json",
)
MAX_WEIGHT_BYTES = 256_000_000
PILOT_MAX_VRAM_MIB = 6656.0
# Step 1: Run with PILOT_MODE = True (3 epochs, checks ep3 stage1=False & VRAM <= 6.5 GiB).
# Step 2: Set PILOT_MODE = False for full 30-epoch training + calibration + freeze.
PILOT_MODE = True


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_unzip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zf:
        entries = zf.infolist()
        assert len(entries) == len({e.filename for e in entries}), archive.name
        for entry in entries:
            assert not stat.S_ISLNK(entry.external_attr >> 16), entry.filename
            target = (dest / entry.filename).resolve()
            assert target.is_relative_to(dest_resolved), entry.filename
        zf.extractall(dest)


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".pending")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def purge_stale_exports(target_dir: Path) -> None:
    for fname in ("phase1-frozen-lock.json", "frozen-model.json"):
        (target_dir / fname).unlink(missing_ok=True)
    mdir = target_dir / "model"
    if mdir.exists():
        shutil.rmtree(mdir)


def handle_hold_cleanup(out_dir: Path, drive_exp: Path | None) -> None:
    purge_stale_exports(out_dir)
    if drive_exp is None:
        return
    drive_exp.mkdir(parents=True, exist_ok=True)
    purge_stale_exports(drive_exp)
    for name in ("selection-hold.json", "calibration.json", "train.log"):
        src = out_dir / name
        dst = drive_exp / name
        if src.is_file():
            atomic_copy(src, dst)
        elif name in ("selection-hold.json", "calibration.json"):
            dst.unlink(missing_ok=True)


drive_root = Path("/content/drive/MyDrive")
drive_mounted = ensure_drive_mounted(drive_root)
drive_run = drive_root / "TomatoAI" / RUN_ID

code_dir = WORKDIR / "code"
if not (code_dir / "registration-v4.json").is_file():
    safe_unzip(CONTENT / "g2-leaf-v4-code.zip", code_dir)
reg_path = code_dir / "registration-v4.json"
reg = json.loads(reg_path.read_text(encoding="utf-8"))
validate_v4_registration_preflight(reg, exp_id=EXPERIMENT)
bh_path = code_dir / "bundle-hashes.json"
if bh_path.is_file():
    bundle_hashes = json.loads(bh_path.read_text(encoding="utf-8"))
    for rel, expected in bundle_hashes.get("files_sha256", {}).items():
        assert sha256_file(code_dir / rel) == expected, rel

data_dir = WORKDIR / "data"
data_zip_path = CONTENT / "g2-leaf-v4-data.zip"
if not (data_dir / ".extracted_ok").is_file():
    assert sha256_file(data_zip_path) == reg["inputs_sha256"]["g2_leaf_v4_data_zip"]
    safe_unzip(data_zip_path, data_dir)
    (data_dir / ".extracted_ok").write_text("ok\\n", encoding="utf-8")
if drive_mounted and (drive_run / data_zip_path.name).is_file() and data_zip_path.is_file():
    data_zip_path.unlink(missing_ok=True)

runtime_deps = WORKDIR / "runtime-deps"
env = os.environ.copy()
env["PYTHONPATH"] = os.pathsep.join([str(runtime_deps), str(code_dir)]) + (
    os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
)
subprocess.run(
    [sys.executable, "-c", "import importlib.metadata as m; assert m.version('Pillow') == '13.0.0'"],
    env=env,
    check=True,
)

exp_cfg = reg["experiments"][EXPERIMENT]
manifest_rel = exp_cfg.get("manifest_relpath", "manifests/train-val-calib-v4.csv")
manifest_key = exp_cfg.get("manifest_sha256_key", "train_val_calib_v4_csv")
manifest_dst = data_dir / manifest_rel
if not manifest_dst.is_file() and (code_dir / manifest_rel).is_file():
    atomic_copy(code_dir / manifest_rel, manifest_dst)
assert sha256_file(manifest_dst) == reg["inputs_sha256"][manifest_key], manifest_key

bg_pool_path = None
bg_rel = exp_cfg.get("bg_pool_relpath")
if bg_rel:
    bg_pool_path = (data_dir / bg_rel).resolve()
    assert bg_pool_path.is_relative_to(data_dir.resolve()) and bg_pool_path.is_dir(), bg_rel

if PILOT_MODE:
    out_dir = WORKDIR / "pilot_runs" / EXPERIMENT
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_epochs = int(exp_cfg.get("pilot_epochs", 3))
    cmd = [
        sys.executable, "-u", "-m", "ai.cnn_gru_train",
        "--registration", str(reg_path),
        "--experiment", EXPERIMENT,
        "--data", str(data_dir),
        "--manifest", str(manifest_dst),
        "--output", str(out_dir),
        "--verify-hashes",
        "--stop-after-epoch", str(pilot_epochs),
    ]
    if bg_pool_path is not None:
        cmd.extend(["--bg-pool-dir", str(bg_pool_path)])
    if exp_cfg.get("grad_accum") is not None:
        cmd.extend(["--grad-accum", str(int(exp_cfg["grad_accum"]))])
    with (out_dir / "pilot.log").open("a", encoding="utf-8") as log:
        with subprocess.Popen(
            cmd, cwd=code_dir, env=env, text=True, bufsize=1,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            rc = proc.wait()
            if rc:
                raise subprocess.CalledProcessError(rc, cmd)
    history = json.loads((out_dir / "history.json").read_text(encoding="utf-8"))
    ep3 = next((row for row in history if int(row.get("epoch", -1)) == pilot_epochs), None)
    assert ep3 is not None, f"Missing epoch {pilot_epochs} in pilot history"
    assert ep3.get("stage1") is False, f"Expected epoch {pilot_epochs} stage1=False, got {ep3.get('stage1')!r}"
    peak_vram = float(ep3["peak_cuda_allocated_mib"])
    assert peak_vram <= PILOT_MAX_VRAM_MIB, (
        f"Pilot VRAM {peak_vram:.2f} MiB exceeds 6.5 GiB ({PILOT_MAX_VRAM_MIB} MiB) limit"
    )
    print(
        "G2_LEAF_V4_PILOT_OK",
        json.dumps(
            {
                "experiment": EXPERIMENT,
                "epoch": pilot_epochs,
                "stage1": ep3["stage1"],
                "peak_cuda_allocated_mib": peak_vram,
                "epoch_seconds": ep3.get("epoch_seconds"),
            },
            sort_keys=True,
        ),
        flush=True,
    )
else:
    runs_dir = WORKDIR / "runs"
    out_dir = runs_dir / EXPERIMENT
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_exp = drive_run / EXPERIMENT
    lock_path = out_dir / "phase1-frozen-lock.json"

    # Astra #6: SHA-verified restore from Drive
    if drive_mounted and not lock_path.is_file() and drive_exp.is_dir():
        if (drive_exp / "phase1-frozen-lock.json").is_file():
            for item in drive_exp.iterdir():
                if item.is_file():
                    atomic_copy(item, out_dir / item.name)
            if (drive_exp / "model").is_dir():
                for sub in (drive_exp / "model").iterdir():
                    if sub.is_file():
                        atomic_copy(sub, out_dir / "model" / sub.name)
        elif (drive_exp / "last.pt").is_file() and not (out_dir / "last.pt").is_file():
            atomic_copy(drive_exp / "last.pt", out_dir / "last.pt")
            if (drive_exp / "history.json").is_file():
                atomic_copy(drive_exp / "history.json", out_dir / "history.json")
            last_state = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
            artifacts = dict(last_state.get("artifacts", {}))
            for art_name, expected_sha in artifacts.items():
                src_art = drive_exp / art_name
                assert src_art.is_file(), f"Missing Drive checkpoint artifact {art_name}"
                dst_art = out_dir / art_name
                atomic_copy(src_art, dst_art)
                actual_sha = sha256_file(dst_art)
                assert actual_sha == expected_sha, (
                    f"Drive restore SHA mismatch for {art_name}: {actual_sha} != {expected_sha}"
                )

    already_frozen = False
    if lock_path.is_file():
        frozen_exp = json.loads(lock_path.read_text(encoding="utf-8"))
        check_frozen_inputs(frozen_exp, EXPERIMENT, reg_path, manifest_dst)
        model_dir = out_dir / "model"
        if (
            frozen_exp.get("status") == "frozen_before_holdout_prediction"
            and all(
                (model_dir / fname).is_file()
                and sha256_file(model_dir / fname) == frozen_exp.get("sha256", {}).get(fname)
                for fname in CNN_GRU_FILES
            )
        ):
            verify_v4_calibration_gate(
                out_dir / "calibration.json",
                EXPERIMENT,
                min_neg_rejection=float(exp_cfg["min_neg_rejection"]),
                expected_sha256=frozen_exp.get("calibration_sha256"),
                require_sha256=True,
            )
            already_frozen = True
            print("G2_LEAF_V4_SKIP_FROZEN", EXPERIMENT, frozen_exp.get("selected_epoch"), flush=True)

    hold_triggered = False
    if not already_frozen:
        cmd = [
            sys.executable, "-u", "-m", "ai.cnn_gru_train",
            "--registration", str(reg_path),
            "--experiment", EXPERIMENT,
            "--data", str(data_dir),
            "--manifest", str(manifest_dst),
            "--output", str(out_dir),
            "--verify-hashes",
        ]
        if bg_pool_path is not None:
            cmd.extend(["--bg-pool-dir", str(bg_pool_path)])
        if exp_cfg.get("grad_accum") is not None:
            cmd.extend(["--grad-accum", str(int(exp_cfg["grad_accum"]))])
        if drive_mounted:
            cmd.extend(["--drive-dir", str(drive_exp)])
        if (out_dir / "last.pt").is_file():
            cmd.append("--resume")
        with (out_dir / "train.log").open("a", encoding="utf-8") as log:
            with subprocess.Popen(
                cmd, cwd=code_dir, env=env, text=True, bufsize=1,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                rc = proc.wait()

        # Astra #2: explicit exit code 2 (HOLD) handling
        if rc == 2:
            hold_triggered = True
            handle_hold_cleanup(out_dir, drive_exp if drive_mounted else None)
            hold_info: dict = {"experiment": EXPERIMENT, "status": "HOLD", "exit_code": 2}
            if (out_dir / "selection-hold.json").is_file():
                hold_info["selection_hold"] = json.loads(
                    (out_dir / "selection-hold.json").read_text(encoding="utf-8")
                )
            if (out_dir / "calibration.json").is_file():
                cal = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
                hold_info["calibration_status"] = cal.get("calibration_status")
            print("G2_LEAF_V4_HOLD", json.dumps(hold_info, sort_keys=True), flush=True)
        elif rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
        else:
            model_dir = out_dir / "model"
            found_files = tuple(sorted(p.name for p in model_dir.iterdir() if p.is_file()))
            assert found_files == tuple(sorted(CNN_GRU_FILES)), found_files
            assert 0 < (model_dir / "model.safetensors").stat().st_size <= MAX_WEIGHT_BYTES
            leaf_meta = json.loads((model_dir / "leaf-classifier.json").read_text(encoding="utf-8"))
            selected_epoch = leaf_meta["selected_epoch"]
            selected_variant = leaf_meta["selected_variant"]
            assert (out_dir / f"best-epoch-{selected_epoch}-{selected_variant}.pt").is_file()
            assert (out_dir / "last.pt").is_file()
            calib_path = out_dir / "calibration.json"
            verify_v4_calibration_gate(
                calib_path,
                EXPERIMENT,
                min_neg_rejection=float(exp_cfg["min_neg_rejection"]),
            )
            calib_sha = sha256_file(calib_path)

            # Astra #9: run 2-view TTA on val_select & val_calib for 3 mandatory diagnostic reports
            diag_script_path = WORKDIR / "run_v4_diagnostics.py"
            diag_script_path.write_text(__DIAGNOSTICS_SCRIPT__, encoding="utf-8")
            subprocess.run(
                [sys.executable, "-u", str(diag_script_path), str(data_dir), str(manifest_dst), str(out_dir)],
                cwd=code_dir,
                env=env,
                check=True,
            )
            for df in DIAGNOSTIC_FILES:
                assert (out_dir / df).is_file(), f"Missing diagnostic report {df}"

            frozen_exp = {
                "status": "frozen_before_holdout_prediction",
                "experiment_id": EXPERIMENT,
                "name": exp_cfg["name"],
                "selected_epoch": selected_epoch,
                "selected_variant": selected_variant,
                "guardrail_passed": leaf_meta["guardrail_passed"],
                "calibration_sha256": calib_sha,
                "sha256": {name: sha256_file(model_dir / name) for name in CNN_GRU_FILES},
                "diagnostics_sha256": {name: sha256_file(out_dir / name) for name in DIAGNOSTIC_FILES},
                "registration_sha256": sha256_file(reg_path),
                "manifest_sha256": sha256_file(manifest_dst),
                "frozen_utc": datetime.now(timezone.utc).isoformat(),
            }
            tmp_f = lock_path.with_suffix(".pending")
            tmp_f.write_text(json.dumps(frozen_exp, indent=2) + "\\n", encoding="utf-8")
            os.replace(tmp_f, lock_path)

    if not hold_triggered:
        frozen_exp = json.loads(lock_path.read_text(encoding="utf-8"))
        frozen_all = {
            "status": "frozen_before_holdout_prediction",
            "run_id": RUN_ID,
            "experiments": {
                EXPERIMENT: {
                    "frozen_model_sha256": sha256_file(lock_path),
                    "lock_file": lock_path.name,
                    **frozen_exp,
                }
            },
        }
        frozen_root = WORKDIR / "frozen-model.json"
        tmp_root = frozen_root.with_suffix(".pending")
        tmp_root.write_text(json.dumps(frozen_all, indent=2) + "\\n", encoding="utf-8")
        os.replace(tmp_root, frozen_root)

        if drive_mounted:
            for fname in CNN_GRU_FILES:
                atomic_copy(out_dir / "model" / fname, drive_exp / "model" / fname)
            for name in (
                "phase1-frozen-lock.json",
                "frozen-model.json",
                "history.json",
                "calibration.json",
                "train.log",
                *DIAGNOSTIC_FILES,
            ):
                if (out_dir / name).is_file():
                    atomic_copy(out_dir / name, drive_exp / name)

        train_zip = CONTENT / "g2-leaf-v4-train-results.zip"
        with ZipFile(train_zip.with_suffix(".pending"), "w", ZIP_STORED) as zf:
            zf.write(frozen_root, "frozen-model.json")
            for name in CNN_GRU_FILES:
                zf.write(out_dir / "model" / name, f"{EXPERIMENT}/model/{name}")
            for name in (
                "phase1-frozen-lock.json",
                "frozen-model.json",
                "history.json",
                "calibration.json",
                "train.log",
                *DIAGNOSTIC_FILES,
            ):
                if (out_dir / name).is_file():
                    zf.write(out_dir / name, f"{EXPERIMENT}/{name}")
        os.replace(train_zip.with_suffix(".pending"), train_zip)
        if drive_mounted:
            atomic_copy(train_zip, drive_run / train_zip.name)
        print("G2_LEAF_V4_PHASE1_FROZEN", train_zip.name, sha256_file(train_zip), flush=True)
"""

_HOLDOUT_EVAL_SCRIPT = """import csv, hashlib, importlib.metadata as meta, json, sys
from pathlib import Path
from PIL import Image
import torch
from ai.cnn_gru_inference import CnnGruPredictor, validate_cnn_gru_export
from ai.cnn_gru_model import cnn_gru_eval_transform
from ai.dinov2_field import summarize
from ai.dinov3_field import CLASSES
from ai.dinov3_inference import prediction_from_logits

assert meta.version("Pillow") == "13.0.0", meta.version("Pillow")
assert torch.cuda.is_available()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

workdir = Path(sys.argv[1])
exp_id = sys.argv[2]
holdout_names = [n for n in sys.argv[3].split(",") if n]
holdout = workdir / "holdout"
datasets = {}
for name in holdout_names:
    root = holdout / name
    rows = list(csv.DictReader((root / "test.csv").open(encoding="utf-8", newline="")))
    assert rows and {r["split"] for r in rows} == {"test"}, name
    for r in rows:
        with (root / r["path"]).open("rb") as s:
            assert hashlib.file_digest(s, "sha256").hexdigest() == r["sha256"], r["path"]
    datasets[name] = (root, rows)

parity_dir = workdir / "parity-png"
parity_dir.mkdir(parents=True, exist_ok=True)
parity_inputs = []
for idx, ds_name in enumerate(holdout_names[:5]):
    row = datasets[ds_name][1][0]
    src = holdout / ds_name / row["path"]
    png_path = parity_dir / f"parity-{idx:02d}-{ds_name}.png"
    with Image.open(src) as im:
        im.convert("RGB").save(png_path, format="PNG", compress_level=0)
    with png_path.open("rb") as s:
        png_sha = hashlib.file_digest(s, "sha256").hexdigest()
    parity_inputs.append({
        "index": idx, "dataset": ds_name, "source_path": row["path"],
        "class_id": row["class_id"], "png_name": png_path.name, "png_sha256": png_sha,
        "png_path": str(png_path),
    })

device = torch.device("cuda")
exp_dir = workdir / "runs" / exp_id
model_dir = exp_dir / "model"
meta_cfg = validate_cnn_gru_export(model_dir, require_trained=True)
leaf_cfg = json.loads((model_dir / "leaf-classifier.json").read_text(encoding="utf-8"))
size = int(meta_cfg.get("size") or leaf_cfg.get("size") or 384)
prep = (
    meta_cfg.get("preprocessing")
    or leaf_cfg.get("preprocessing")
    or {
        "mean": meta_cfg.get("mean") or leaf_cfg["mean"],
        "std": meta_cfg.get("std") or leaf_cfg["std"],
    }
)
temp = float(meta_cfg["temperature"])
thresh = float(meta_cfg["threshold"])
ver = str(meta_cfg["model_version"])
cpu_pred = CnnGruPredictor(model_dir, require_trained=True)
gpu_pred = CnnGruPredictor(model_dir, require_trained=True)
gpu_model = gpu_pred._model.to(device).eval()
transform = cnn_gru_eval_transform(size, prep["mean"], prep["std"])

holdout_metrics = {}
for ds_name, (root, rows) in datasets.items():
    records, labels = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch_rows = rows[start : start + 32]
            tensors = []
            for r in batch_rows:
                with Image.open(root / r["path"]) as im:
                    im.load()
                    tensors.append(transform(im))
            x = torch.stack(tensors).to(device=device, dtype=torch.float32)
            logits = 0.5 * (gpu_model(x).float() + gpu_model(torch.flip(x, dims=[-1])).float())
            for r, row_logits in zip(batch_rows, logits.cpu(), strict=True):
                pred = prediction_from_logits(row_logits.unsqueeze(0), ver, temperature=temp, threshold=thresh)
                top = pred.top_k[0].class_id if pred.top_k else CLASSES[int(row_logits.argmax().item())]
                conf = pred.top_k[0].score if pred.top_k else 0.0
                raw_top = CLASSES[int(row_logits.argmax().item())]
                labels.append(raw_top)
                records.append({
                    **r, "prediction": pred.class_id or "uncertain",
                    "raw_top1": raw_top, "top1_positive": top, "confidence": conf, "status": pred.status,
                    "logits": json.dumps([round(float(v), 7) for v in row_logits.tolist()]),
                })
    pred_csv = exp_dir / f"{exp_id}-{ds_name}-predictions.csv"
    with pred_csv.open("w", encoding="utf-8", newline="") as stream:
        fields = ("path", "sha256", "class_id", "source", "domain", "group",
                  "prediction", "raw_top1", "top1_positive", "confidence", "status", "logits")
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    ds_summary = summarize(rows, labels)
    if ds_name == "new_unseen_holdout":
        ds_summary["eval_note"] = "UAE_single_source_unseen"
        ds_summary["ci_mode"] = "N/A"
    elif ds_name == "ylcv_clean_holdout":
        per_src = {}
        for rec in records:
            src = str(rec.get("source") or "unknown")
            entry = per_src.setdefault(src, {"count": 0, "raw_correct": 0, "accepted_correct": 0})
            entry["count"] += 1
            if rec["raw_top1"] == rec["class_id"]:
                entry["raw_correct"] += 1
            if rec["prediction"] == rec["class_id"]:
                entry["accepted_correct"] += 1
        ds_summary["descriptive_per_source"] = per_src
    holdout_metrics[ds_name] = ds_summary
(exp_dir / "holdout-metrics.json").write_text(json.dumps(holdout_metrics, indent=2) + "\\n", encoding="utf-8")

parity_rows = []
max_abs = 0.0
for item in parity_inputs:
    with Image.open(item["png_path"]) as im:
        im.load()
        cpu_out = cpu_pred.predict(im)
        x_cpu = transform(im).unsqueeze(0).to(dtype=torch.float32)
        x_gpu = x_cpu.to(device=device)
        with torch.inference_mode():
            gpu_logits = 0.5 * (gpu_model(x_gpu).float() + gpu_model(torch.flip(x_gpu, dims=[-1])).float())
            cpu_logits = 0.5 * (cpu_pred._model(x_cpu).float() + cpu_pred._model(torch.flip(x_cpu, dims=[-1])).float())
        diff = float((gpu_logits.cpu() - cpu_logits).abs().max().item())
        max_abs = max(max_abs, diff)
        assert diff < 1e-5, f"Parity diff {diff} >= 1e-5 on {item['png_name']}"
        gpu_pred_out = prediction_from_logits(gpu_logits.cpu(), ver, temperature=temp, threshold=thresh)
        assert gpu_pred_out.class_id == cpu_out.class_id and gpu_pred_out.status == cpu_out.status
        parity_rows.append({
            "index": item["index"], "dataset": item["dataset"], "png_name": item["png_name"],
            "png_sha256": item["png_sha256"], "source_path": item["source_path"],
            "true_class_id": item["class_id"],
            "cpu_status": cpu_out.status, "cpu_class_id": cpu_out.class_id,
            "cpu_logits_fp32": cpu_logits.squeeze(0).tolist(),
            "gpu_logits_fp32": gpu_logits.squeeze(0).cpu().tolist(),
            "max_abs_diff_gpu_vs_cpu": diff,
        })
(exp_dir / "parity-png-fp32.json").write_text(
    json.dumps({"max_abs_diff": max_abs, "samples": parity_rows}, indent=2) + "\\n",
    encoding="utf-8",
)
del cpu_pred, gpu_pred, gpu_model
torch.cuda.empty_cache()
print("HOLDOUT_AND_PARITY_OK", exp_id, "max_abs_diff", max_abs, flush=True)
"""

_HOLDOUT_BODY = """
CONTENT = Path("/content")
RUN_ID = __RUN_ID__
WORKDIR = Path(__WORKDIR__)
EXPERIMENT = __EXPERIMENT__
EXPECTED_HOLDOUTS = __EXPECTED_HOLDOUTS__


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_unzip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zf:
        entries = zf.infolist()
        assert len(entries) == len({e.filename for e in entries}), archive.name
        for entry in entries:
            assert not stat.S_ISLNK(entry.external_attr >> 16), entry.filename
            target = (dest / entry.filename).resolve()
            assert target.is_relative_to(dest_resolved), entry.filename
        zf.extractall(dest)


drive_root = Path("/content/drive/MyDrive")
drive_mounted = ensure_drive_mounted(drive_root)

code_dir = WORKDIR / "code"
reg_path = code_dir / "registration-v4.json"
reg = json.loads(reg_path.read_text(encoding="utf-8"))
exp_cfg = reg["experiments"][EXPERIMENT]
manifest_rel = exp_cfg.get("manifest_relpath", "manifests/train-val-calib-v4.csv")
manifest_dst = WORKDIR / "data" / manifest_rel

lock_path = WORKDIR / "runs" / EXPERIMENT / "phase1-frozen-lock.json"
assert lock_path.is_file(), f"Refusing holdout eval: missing {lock_path} (did Cell 3 finish OK?)"
f_exp = json.loads(lock_path.read_text(encoding="utf-8"))
assert f_exp.get("status") == "frozen_before_holdout_prediction", f_exp.get("status")
check_frozen_inputs(f_exp, EXPERIMENT, reg_path, manifest_dst)
for fname, expected in f_exp["sha256"].items():
    assert sha256_file(WORKDIR / "runs" / EXPERIMENT / "model" / fname) == expected, (EXPERIMENT, fname)
verify_v4_calibration_gate(
    WORKDIR / "runs" / EXPERIMENT / "calibration.json",
    EXPERIMENT,
    min_neg_rejection=float(exp_cfg["min_neg_rejection"]),
    expected_sha256=f_exp.get("calibration_sha256"),
    require_sha256=True,
)

holdout_dir = WORKDIR / "holdout"
assert sha256_file(CONTENT / "g2-leaf-v4-holdout.zip") == reg["inputs_sha256"]["g2_leaf_v4_holdout_zip"]
safe_unzip(CONTENT / "g2-leaf-v4-holdout.zip", holdout_dir)
raw_holdouts = reg.get("holdout_datasets", EXPECTED_HOLDOUTS)
holdout_names = list(raw_holdouts.keys() if isinstance(raw_holdouts, dict) else raw_holdouts)
assert set(EXPECTED_HOLDOUTS).issubset(holdout_names), holdout_names
for name in holdout_names:
    assert sha256_file(holdout_dir / name / "test.csv") == reg["inputs_sha256"][f"{name}_test_csv"], name

eval_path = WORKDIR / "run_holdout_eval_v4.py"
eval_path.write_text(__EVAL_SCRIPT__, encoding="utf-8")
runtime_deps = WORKDIR / "runtime-deps"
env = os.environ.copy()
env["PYTHONPATH"] = os.pathsep.join([str(runtime_deps), str(code_dir)]) + (
    os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
)
subprocess.run(
    [sys.executable, "-u", str(eval_path), str(WORKDIR), EXPERIMENT, ",".join(holdout_names)],
    env=env,
    check=True,
)

test_zip = CONTENT / "g2-leaf-v4-test-results.zip"
with ZipFile(test_zip.with_suffix(".pending"), "w", ZIP_STORED) as zf:
    if (WORKDIR / "frozen-model.json").is_file():
        zf.write(WORKDIR / "frozen-model.json", "frozen-model.json")
    for png in sorted((WORKDIR / "parity-png").glob("*.png")):
        zf.write(png, f"parity-png/{png.name}")
    exp_dir = WORKDIR / "runs" / EXPERIMENT
    for item in sorted(exp_dir.glob("*.csv")) + sorted(exp_dir.glob("*.json")):
        zf.write(item, f"{EXPERIMENT}/{item.name}")
os.replace(test_zip.with_suffix(".pending"), test_zip)
if drive_mounted:
    drive_run = drive_root / "TomatoAI" / RUN_ID
    drive_run.mkdir(parents=True, exist_ok=True)
    tmp_drive = drive_run / (test_zip.name + ".pending")
    shutil.copy2(test_zip, tmp_drive)
    os.replace(tmp_drive, drive_run / test_zip.name)
print("G2_LEAF_V4_PHASE2_DONE", test_zip.name, sha256_file(test_zip), flush=True)
print("=" * 72, flush=True)
print("IMPORTANT: DISCONNECT & DELETE L4 RUNTIME IMMEDIATELY TO STOP CU BURN!", flush=True)
print("=" * 72, flush=True)
"""


def _render(header: str, body: str, replacements: dict[str, str]) -> str:
    text = header + body.lstrip("\n")
    for key, value in replacements.items():
        text = text.replace(key, value)
    return text


def preflight_cell(
    run_id: str = DEFAULT_RUN_ID,
    workdir: str = DEFAULT_WORKDIR,
) -> str:
    """Return Colab Cell 1: NVIDIA L4 GPU, >=28 GiB disk, Pillow==13.0.0, Drive mount."""
    header = (
        'if not __debug__: raise RuntimeError("Assertions required")\n'
        "import json\nimport os\nimport secrets\nimport shutil\n"
        "import subprocess\nimport sys\n"
        "from datetime import datetime, timezone\nfrom pathlib import Path\n"
        "import torch\n\n"
    )
    return _render(
        header,
        _DRIVE_GUARD + _PREFLIGHT_BODY,
        {
            "__RUN_ID__": repr(run_id),
            "__WORKDIR__": repr(workdir),
            "__PROBE__": repr(_PREFLIGHT_PROBE),
        },
    )


def stage_cell(
    manifest_parts: dict[str, Any] | None = None,
    *,
    code_bundle: dict[str, Any] | None = None,
    run_id: str = DEFAULT_RUN_ID,
    workdir: str = DEFAULT_WORKDIR,
    experiment: str = DEFAULT_EXPERIMENT,
    target_dir: str = "/content",
) -> str:
    """Return Colab Cell 2: stage bundles with exact SHA-256 + registration preflight."""
    bundle_dir = _REPO_ROOT / ".scratch" / run_id / "bundle"
    if manifest_parts is None:
        mp_path = bundle_dir / "parts/manifest-parts.json"
        if mp_path.is_file():
            manifest_parts = json.loads(mp_path.read_text(encoding="utf-8"))
    if code_bundle is None:
        bh_path = bundle_dir / "bundle-hashes.json"
        if bh_path.is_file():
            bh = json.loads(bh_path.read_text(encoding="utf-8"))
            if isinstance(bh.get("code_zip"), dict):
                code_bundle = bh["code_zip"]
    archives = (manifest_parts or {}).get("archives", [])
    code_spec = code_bundle or {
        "name": "g2-leaf-v4-code.zip",
        "bytes": None,
        "sha256": None,
    }
    header = (
        'if not __debug__: raise RuntimeError("Assertions required")\n'
        "import hashlib\nimport json\nimport math\nimport os\nimport shutil\nimport stat\n"
        "from fractions import Fraction\nfrom pathlib import Path\nfrom zipfile import ZipFile\n\n"
    )
    return _render(
        header,
        _DRIVE_GUARD + _PREFLIGHT_VALIDATOR_SNIPPET + _STAGE_BODY,
        {
            "__RUN_ID__": repr(run_id),
            "__WORKDIR__": repr(workdir),
            "__TARGET_DIR__": repr(target_dir),
            "__EXPERIMENT__": repr(experiment),
            "__ARCHIVES__": repr(archives),
            "__CODE_SPEC__": repr(code_spec),
        },
    )


def train_cell(
    experiment: str = DEFAULT_EXPERIMENT,
    *,
    run_id: str = DEFAULT_RUN_ID,
    workdir: str = DEFAULT_WORKDIR,
) -> str:
    """Return Colab Cell 3: Pilot (3 ep) -> Full Train (30 ep) with HOLD handling & Astra #9 reports."""
    header = (
        'if not __debug__: raise RuntimeError("Assertions required")\n'
        "import hashlib\nimport json\nimport math\nimport os\nimport shutil\nimport stat\n"
        "import subprocess\nimport sys\n"
        "from datetime import datetime, timezone\nfrom fractions import Fraction\n"
        "from pathlib import Path\nfrom zipfile import ZIP_STORED, ZipFile\nimport torch\n\n"
    )
    return _render(
        header,
        _DRIVE_GUARD + _PREFLIGHT_VALIDATOR_SNIPPET + _FROZEN_INPUT_CHECK + _TRAIN_BODY,
        {
            "__RUN_ID__": repr(run_id),
            "__WORKDIR__": repr(workdir),
            "__EXPERIMENT__": repr(experiment),
            "__DIAGNOSTICS_SCRIPT__": repr(_DIAGNOSTICS_SCRIPT),
        },
    )


def holdout_eval_cell(
    experiment: str = DEFAULT_EXPERIMENT,
    *,
    run_id: str = DEFAULT_RUN_ID,
    workdir: str = DEFAULT_WORKDIR,
) -> str:
    """Return Colab Cell 4: Phase 2 5-holdout evaluation + FP32 parity (< 1e-5)."""
    header = (
        'if not __debug__: raise RuntimeError("Assertions required")\n'
        "import hashlib\nimport json\nimport math\nimport os\nimport shutil\nimport stat\n"
        "import subprocess\nimport sys\n"
        "from pathlib import Path\nfrom zipfile import ZIP_STORED, ZipFile\n\n"
    )
    return _render(
        header,
        _DRIVE_GUARD + _FROZEN_INPUT_CHECK + _HOLDOUT_BODY,
        {
            "__RUN_ID__": repr(run_id),
            "__WORKDIR__": repr(workdir),
            "__EXPERIMENT__": repr(experiment),
            "__EXPECTED_HOLDOUTS__": repr(DEFAULT_COLAB_HOLDOUTS),
            "__EVAL_SCRIPT__": repr(_HOLDOUT_EVAL_SCRIPT),
        },
    )


def build_notebook(
    *,
    run_id: str = DEFAULT_RUN_ID,
    workdir: str = DEFAULT_WORKDIR,
    experiment: str = DEFAULT_EXPERIMENT,
    manifest_parts: dict[str, Any] | None = None,
    code_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the 4-code-cell Colab notebook JSON dict for G2-Leaf v4."""
    cells_src = [
        preflight_cell(run_id=run_id, workdir=workdir),
        stage_cell(
            manifest_parts,
            code_bundle=code_bundle,
            run_id=run_id,
            workdir=workdir,
            experiment=experiment,
        ),
        train_cell(experiment=experiment, run_id=run_id, workdir=workdir),
        holdout_eval_cell(experiment=experiment, run_id=run_id, workdir=workdir),
    ]
    intro = {
        "cell_type": "markdown",
        "id": "g2leafv4_00",
        "metadata": {},
        "source": [
            "# G2-Leaf v4 (`v4-core`): ConvNeXt-Tiny 384 + Axial-BiGRU on Colab L4\n",
            "\n",
            f"Run ID: `{run_id}` | Track: `{experiment}` (single-track `v4-core`).\n",
            "\n",
            "1. **Cell 1 (Preflight):** NVIDIA L4 GPU, `>= 28 GiB` disk on `/content`, isolated `Pillow==13.0.0`, Drive mount.\n",
            f"2. **Cell 2 (Staging):** Stage `g2-leaf-v4-{{code,data,holdout}}.zip` from `MyDrive/TomatoAI/{run_id}/` (or `parts/`) with SHA-256 verification and `validate_v4_registration_preflight`.\n",
            "3. **Cell 3 (Pilot -> Full Train):** Default `PILOT_MODE = True` (3 epochs: asserts ep3 `stage1=False` & VRAM `<= 6.5 GiB`), then `PILOT_MODE = False` (30 epochs: SHA-verified Drive restore, explicit `HOLD` exit code `2` cleanup, 3 Astra #9 diagnostic reports, `phase1-frozen-lock.json`).\n",
            "4. **Cell 4 (Holdout Eval + FP32 Parity):** Gate on valid `phase1-frozen-lock.json` + `calibration_status == 'OK'`, evaluate all 5 Colab holdouts (`legacy`, `external`, `plantdisease`, `new_unseen_holdout` [UAE, `ci_mode: N/A`], `ylcv_clean_holdout`) + FP32 CPU/GPU parity `< 1e-5`. **Disconnect & delete L4 runtime immediately after!**\n",
        ],
    }
    nb_cells: list[dict[str, Any]] = [intro]
    for idx, src in enumerate(cells_src, start=1):
        nb_cells.append(
            {
                "cell_type": "code",
                "id": f"g2leafv4_{idx:02d}",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
            }
        )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": nb_cells,
    }


def write_notebook(
    out_path: Path,
    *,
    run_id: str = DEFAULT_RUN_ID,
    workdir: str = DEFAULT_WORKDIR,
    experiment: str = DEFAULT_EXPERIMENT,
    manifest_parts: dict[str, Any] | None = None,
    code_bundle: dict[str, Any] | None = None,
) -> Path:
    """Write the generated notebook JSON atomically to out_path."""
    nb = build_notebook(
        run_id=run_id,
        workdir=workdir,
        experiment=experiment,
        manifest_parts=manifest_parts,
        code_bundle=code_bundle,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".pending")
    tmp.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cell", choices=("preflight", "stage", "train", "holdout"))
    group.add_argument("--write-notebook", type=Path)
    args = parser.parse_args()
    if args.write_notebook is not None:
        out = write_notebook(args.write_notebook)
        print(f"Wrote {out} (sha256={_sha256_file(out)})")
        return
    builders: dict[str, Callable[[], str]] = {
        "preflight": preflight_cell,
        "stage": stage_cell,
        "train": train_cell,
        "holdout": holdout_eval_cell,
    }
    print(builders[args.cell]())


if __name__ == "__main__":
    main()
