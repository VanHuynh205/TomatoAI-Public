"""Package locked G2-Leaf v2 manifests, data/holdout/code ZIPs, Drive staging, and smoke check."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import UTC, datetime
from io import StringIO
from pathlib import Path
from typing import Any, Self
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = Path(__file__).resolve().parent
RUN_ID = "g2-leaf-v2-20261128"
RUN_SCRATCH = ROOT / ".scratch" / RUN_ID
MANIFESTS_DIR = RUN_SCRATCH / "manifests"
BUNDLE_DIR = RUN_SCRATCH / "bundle"
DRIVE_STAGING_DIR = RUN_SCRATCH / "drive-staging" / RUN_ID
SMOKE_DIR = RUN_SCRATCH / "smoke"
INVENTORY_PATH = REPORT_DIR / "bundle-inventory.json"
MAX_PART_BYTES = 52_428_800  # 50 MiB

HISTORICAL_DATA_ZIPS: tuple[Path, ...] = (
    ROOT / "infra/derived/dinov3-colab-v1/dinov3-colab-input.zip",
    ROOT / "infra/derived/dinov3-colab-v2/dinov3-additions.zip",
)
HISTORICAL_HOLDOUT_ZIP = ROOT / "infra/derived/dinov3-colab-v1/dinov3-colab-holdout.zip"

BASE_AI_FILES = (
    "ai/__init__.py",
    "ai/artifacts.py",
    "ai/calibration.py",
    "ai/contracts.py",
    "ai/data.py",
    "ai/dinov2_field.py",
    "ai/dinov3_field.py",
    "ai/dinov3_inference.py",
    "ai/models.py",
    "ai/preprocessing.py",
)
CNN_GRU_AI_FILES = (
    "ai/cnn_gru_model.py",
    "ai/cnn_gru_train.py",
    "ai/cnn_gru_inference.py",
)
CLASSES = (
    "bacterial_spot",
    "early_blight",
    "late_blight",
    "leaf_mold",
    "septoria_leaf_spot",
    "spider_mites",
    "yellow_leaf_curl",
    "healthy",
    "not_tomato_leaf",
)
PRETRAINED_URL = (
    "https://dl.fbaipublicfiles.com/convnext/convnext_tiny_22k_1k_384.pth"
)


def sha256_file(path: Path) -> str:
    """Return SHA-256 hex digest of a regular file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _ensure_inventory_declared() -> None:
    if not INVENTORY_PATH.is_file():
        raise RuntimeError(
            f"Missing {INVENTORY_PATH} before writing .scratch/{RUN_ID}/{{bundle,drive-staging,smoke}}/"
        )
    data = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    if not data.get("rules_declared_before_scratch_writes") or not data.get("rules"):
        raise RuntimeError(
            f"{INVENTORY_PATH} must declare lifecycle rules before scratch writes"
        )


def _check_zip_safe(archive: Path) -> None:
    with ZipFile(archive) as zf:
        entries = zf.infolist()
        assert len(entries) == len({e.filename for e in entries}), archive.name
        for entry in entries:
            assert not stat.S_ISLNK(entry.external_attr >> 16), entry.filename
            parts = Path(entry.filename).parts
            assert not entry.filename.startswith("/") and ".." not in parts, (
                entry.filename
            )


def _load_new_images_index(index_csv: Path) -> dict[str, tuple[Path, str]]:
    if not index_csv.is_file():
        return {}
    mapping: dict[str, tuple[Path, str]] = {}
    with index_csv.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            rel = Path(row["path"]).as_posix()
            local = Path(row["local_path"])
            resolved = local if local.is_absolute() else (ROOT / local).resolve()
            mapping[rel] = (resolved, row.get("sha256", ""))
    return mapping


class _ImageResolver:
    """Resolve manifest rows to verified image bytes from disk index or historical ZIPs."""

    def __init__(
        self,
        new_index: dict[str, tuple[Path, str]],
        data_zips: tuple[Path, ...] = HISTORICAL_DATA_ZIPS,
    ) -> None:
        self.new_index = new_index
        self._stack = ExitStack()
        self._zips: list[tuple[ZipFile, set[str]]] = []
        for zp in data_zips:
            if zp.is_file():
                zf = self._stack.enter_context(ZipFile(zp))
                self._zips.append((zf, set(zf.namelist())))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self._stack.close()

    def read_verified(
        self, row: dict[str, str], *, zip_prefixes: tuple[str, ...] = ("data/", "")
    ) -> tuple[bytes, str]:
        rel = Path(row["path"]).as_posix()
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"Unsafe manifest path: {rel!r}")
        expected_sha = row.get("sha256", "")

        data: bytes | None = None
        local_raw = row.get("local_path", "")
        if local_raw:
            cand = Path(local_raw)
            local_path = cand if cand.is_absolute() else (ROOT / cand).resolve()
            if local_path.is_file():
                data = local_path.read_bytes()
        if data is None and rel in self.new_index:
            idx_path, idx_sha = self.new_index[rel]
            if not idx_path.is_file():
                raise FileNotFoundError(f"Indexed image missing on disk: {idx_path}")
            data = idx_path.read_bytes()
            if idx_sha and expected_sha and idx_sha != expected_sha:
                raise ValueError(f"Index SHA mismatch for {rel}: {idx_sha} != {expected_sha}")
        if data is None:
            manifest_img = (MANIFESTS_DIR / rel).resolve()
            if manifest_img.is_relative_to(MANIFESTS_DIR.resolve()) and manifest_img.is_file():
                data = manifest_img.read_bytes()
        if data is None:
            for zf, names in self._zips:
                for prefix in zip_prefixes:
                    member = f"{prefix}{rel}"
                    if member in names:
                        data = zf.read(member)
                        break
                if data is not None:
                    break
        if data is None:
            raise FileNotFoundError(f"Unable to locate image bytes for {rel!r}")

        actual_sha = hashlib.sha256(data).hexdigest()
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}"
            )
        return data, actual_sha


def _write_data_zip(
    manifest_specs: list[tuple[Path, str]],
    zip_path: Path,
    resolver: _ImageResolver,
) -> dict[str, Any]:
    seen_hashes: dict[str, str] = {}
    rewritten_manifests: list[tuple[str, bytes]] = []
    manifest_hashes: dict[str, str] = {}
    manifest_counts: dict[str, dict[str, int]] = {}

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".pending")
    with ZipFile(tmp_zip, "w", compression=ZIP_STORED) as out_zf:
        for manifest_path, arc_manifest in manifest_specs:
            with manifest_path.open("r", encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                fieldnames = list(reader.fieldnames or [])
                rows = list(reader)
            if not rows:
                raise ValueError(f"Empty manifest: {manifest_path}")
            for col in ("path", "sha256", "class_id", "split"):
                if col not in fieldnames:
                    raise ValueError(f"Manifest {manifest_path} missing column {col}")

            out_rows: list[dict[str, str]] = []
            split_counts: Counter[str] = Counter()
            for row in rows:
                rel = Path(row["path"]).as_posix()
                raw_bytes, actual_sha = resolver.read_verified(row)
                prev_sha = seen_hashes.get(rel)
                if prev_sha is None:
                    out_zf.writestr(rel, raw_bytes)
                    seen_hashes[rel] = actual_sha
                elif prev_sha != actual_sha:
                    raise ValueError(f"Conflicting bytes at {rel}: {prev_sha} vs {actual_sha}")
                out_rows.append({**row, "path": rel, "sha256": actual_sha})
                split_counts[row["split"]] += 1

            buf = StringIO()
            writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            writer.writerows(out_rows)
            raw_csv = buf.getvalue().encode("utf-8")
            rewritten_manifests.append((arc_manifest, raw_csv))
            manifest_hashes[arc_manifest] = hashlib.sha256(raw_csv).hexdigest()
            manifest_counts[arc_manifest] = dict(split_counts)

        for arc_manifest, raw_csv in rewritten_manifests:
            out_zf.writestr(arc_manifest, raw_csv)
    os.replace(tmp_zip, zip_path)
    _check_zip_safe(zip_path)
    return {
        "zip_path": zip_path,
        "bytes": zip_path.stat().st_size,
        "sha256": sha256_file(zip_path),
        "image_count": len(seen_hashes),
        "manifest_hashes": manifest_hashes,
        "manifest_counts": manifest_counts,
    }


def _write_holdout_zip(
    unseen_holdout_csv: Path,
    zip_path: Path,
    resolver: _ImageResolver,
    *,
    historical_holdout_zip: Path = HISTORICAL_HOLDOUT_ZIP,
) -> dict[str, Any]:
    """Bundle legacy, external (from historical holdout ZIP) + plantdisease_holdout."""
    manifest_hashes: dict[str, str] = {}
    manifest_counts: dict[str, dict[str, int]] = {}
    image_count = 0

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".pending")
    with ZipFile(tmp_zip, "w", compression=ZIP_STORED) as out_zf:
        if historical_holdout_zip.is_file():
            with ZipFile(historical_holdout_zip) as hzf:
                h_names = set(hzf.namelist())
                for ds_name in ("legacy", "external"):
                    csv_member = f"{ds_name}/test.csv"
                    if csv_member not in h_names:
                        continue
                    raw_csv = hzf.read(csv_member)
                    rows = list(csv.DictReader(raw_csv.decode("utf-8").splitlines()))
                    assert rows, csv_member
                    for row in rows:
                        member = f"{ds_name}/{Path(row['path']).as_posix()}"
                        img_bytes = hzf.read(member)
                        assert hashlib.sha256(img_bytes).hexdigest() == row["sha256"], member
                        out_zf.writestr(member, img_bytes)
                        image_count += 1
                    out_zf.writestr(csv_member, raw_csv)
                    manifest_hashes[csv_member] = hashlib.sha256(raw_csv).hexdigest()
                    manifest_counts[csv_member] = {"test": len(rows)}

        with unseen_holdout_csv.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        if not rows:
            raise ValueError(f"Empty unseen holdout manifest: {unseen_holdout_csv}")
        out_rows: list[dict[str, str]] = []
        seen_rel: set[str] = set()
        for row in rows:
            rel = Path(row["path"]).as_posix()
            img_bytes, actual_sha = resolver.read_verified(row, zip_prefixes=("",))
            arc_img = f"plantdisease/{rel}"
            if arc_img not in seen_rel:
                out_zf.writestr(arc_img, img_bytes)
                seen_rel.add(arc_img)
                image_count += 1
            out_rows.append({**row, "path": rel, "sha256": actual_sha, "split": "test"})
        buf = StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)
        pd_csv = buf.getvalue().encode("utf-8")
        pd_arc = "plantdisease/test.csv"
        out_zf.writestr(pd_arc, pd_csv)
        manifest_hashes[pd_arc] = hashlib.sha256(pd_csv).hexdigest()
        manifest_counts[pd_arc] = {"test": len(out_rows)}

    os.replace(tmp_zip, zip_path)
    _check_zip_safe(zip_path)
    return {
        "zip_path": zip_path,
        "bytes": zip_path.stat().st_size,
        "sha256": sha256_file(zip_path),
        "image_count": image_count,
        "manifest_hashes": manifest_hashes,
        "manifest_counts": manifest_counts,
        "holdout_datasets": [k.split("/", 1)[0] for k in manifest_hashes],
    }


def _split_into_parts(
    archives: list[Path],
    parts_dir: Path,
    max_part_bytes: int = MAX_PART_BYTES,
) -> dict[str, Any]:
    parts_dir.mkdir(parents=True, exist_ok=True)
    archives_meta: list[dict[str, Any]] = []
    for src_path in archives:
        _check_zip_safe(src_path)
        src_size = src_path.stat().st_size
        src_sha = sha256_file(src_path)
        stem = src_path.stem
        parts: list[dict[str, Any]] = []
        reasm_hasher = hashlib.sha256()
        reasm_bytes = 0
        with src_path.open("rb") as src:
            idx = 0
            while True:
                chunk = src.read(max_part_bytes)
                if not chunk:
                    break
                part_name = f"{stem}.part-{idx:02d}.bin"
                part_path = parts_dir / part_name
                _atomic_write_bytes(part_path, chunk)
                p_size = part_path.stat().st_size
                assert 0 < p_size <= max_part_bytes, (part_name, p_size)
                parts.append(
                    {
                        "part_name": part_name,
                        "index": idx,
                        "bytes": p_size,
                        "sha256": sha256_file(part_path),
                    }
                )
                idx += 1
        for part in parts:
            data = (parts_dir / str(part["part_name"])).read_bytes()
            reasm_hasher.update(data)
            reasm_bytes += len(data)
        assert reasm_bytes == src_size and reasm_hasher.hexdigest() == src_sha, src_path.name
        archives_meta.append(
            {
                "archive_name": src_path.name,
                "total_bytes": src_size,
                "sha256": src_sha,
                "part_count": len(parts),
                "parts": parts,
            }
        )
    manifest_parts = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).isoformat(),
        "max_part_bytes": max_part_bytes,
        "archives": archives_meta,
    }
    mp_path = parts_dir / "manifest-parts.json"
    _atomic_write_text(mp_path, json.dumps(manifest_parts, indent=2) + "\n")
    return {
        "manifest_parts_path": mp_path,
        "manifest_parts_sha256": sha256_file(mp_path),
        "manifest_parts": manifest_parts,
    }


def _thorough_experiment_config(
    *,
    name: str,
    manifest_relpath: str,
    manifest_sha256_key: str,
) -> dict[str, Any]:
    return {
        "name": name,
        "architecture": "convnext_tiny",
        "use_gru_head": True,
        "pretrained_source": "convnext_tiny_22k_1k_384",
        "pretrained_url": PRETRAINED_URL,
        "license": "MIT",
        "proj_dim": 512,
        "hidden_dim": 256,
        "input_size": 288,
        "epochs": 36,
        "cooldown_epochs": 6,
        "samples_per_epoch": 7200,
        "batch_size": 32,
        "steps_per_epoch": 225,
        "total_steps": 8100,
        "head_peak_lr": 8e-4,
        "head_main_lr": 3e-4,
        "backbone_lrs": {"stage4": 5e-5, "stage3": 2e-5, "stage2": 8e-6},
        "weight_decay": 0.05,
        "label_smoothing": 0.02,
        "mixstyle": True,
        "mixstyle_p": 0.35,
        "mixstyle_alpha": 0.1,
        "stochastic_depth": 0.15,
        "freeze_bn_eval": False,
        "ema_start_epoch": 4,
        "ema_max_decay": 0.995,
        "target_coverage": 0.85,
        "verify_hashes": True,
        "manifest_relpath": manifest_relpath,
        "manifest_sha256_key": manifest_sha256_key,
    }


def build_registration(
    *,
    data_zip_info: dict[str, Any],
    holdout_zip_info: dict[str, Any],
    parts_info: dict[str, Any],
) -> dict[str, Any]:
    """Write docs/progress/2026-11-28-g2-leaf-v2/registration-v2.json."""
    inputs_sha256: dict[str, str] = {
        "base_manifest_csv": data_zip_info["manifest_hashes"]["manifests/train-val-calib-baseline.csv"],
        "full_manifest_csv": data_zip_info["manifest_hashes"]["manifests/train-val-calib-v2.csv"],
        "g2_leaf_v2_data_zip": data_zip_info["sha256"],
        "g2_leaf_v2_holdout_zip": holdout_zip_info["sha256"],
        "manifest_parts_json": parts_info["manifest_parts_sha256"],
    }
    holdout_counts: dict[str, int] = {}
    for ds_name in holdout_zip_info["holdout_datasets"]:
        arc = f"{ds_name}/test.csv"
        inputs_sha256[f"{ds_name}_test_csv"] = holdout_zip_info["manifest_hashes"][arc]
        holdout_counts[ds_name] = sum(holdout_zip_info["manifest_counts"][arc].values())

    registration = {
        "schema_version": 1,
        "run_id": RUN_ID,
        "track": "Track A (v2-3way-9c)",
        "seed": "g2-leaf-v2-20261128",
        "ratios": [0.74, 0.13, 0.13],
        "classes": list(CLASSES),
        "input_size": 288,
        "samples_per_epoch": 7200,
        "batch_size": 32,
        "steps_per_epoch": 225,
        "epochs": 36,
        "cooldown_epochs": 6,
        "total_steps": 8100,
        "verify_hashes": True,
        "sampler": "cnn_bigru_weights_strict",
        "sampler_caps": {
            "field": 1.40,
            "other": 1.50,
            "controlled": 0.85,
            "negative": 1.05,
        },
        "temperature_fit_scope": "in_domain_9logits",
        "target_coverage": 0.85,
        "guardrail_thresholds": {
            "min_healthy_nonlab_recall": 0.85,
            "min_bs_nonlab_precision": 0.70,
            "min_negative_recall": 0.90,
        },
        "counts": {
            "G2_v2_base": data_zip_info["manifest_counts"]["manifests/train-val-calib-baseline.csv"],
            "G2_v2_full": data_zip_info["manifest_counts"]["manifests/train-val-calib-v2.csv"],
        },
        "holdout_datasets": holdout_zip_info["holdout_datasets"],
        "holdout_counts": holdout_counts,
        "experiments": {
            "G2_v2_base": _thorough_experiment_config(
                name="convnext_tiny_axial_bigru_base",
                manifest_relpath="manifests/train-val-calib-baseline.csv",
                manifest_sha256_key="base_manifest_csv",
            ),
            "G2_v2_full": _thorough_experiment_config(
                name="convnext_tiny_axial_bigru_full",
                manifest_relpath="manifests/train-val-calib-v2.csv",
                manifest_sha256_key="full_manifest_csv",
            ),
        },
        "inputs_sha256": inputs_sha256,
    }
    reg_path = REPORT_DIR / "registration-v2.json"
    _atomic_write_text(reg_path, json.dumps(registration, indent=2) + "\n")
    return {"registration_path": reg_path, "registration_sha256": sha256_file(reg_path)}


def build_code_bundle(
    *,
    base_manifest: Path,
    full_manifest: Path,
) -> dict[str, Any]:
    """Package ai/ modules, manifests, registration-v2.json, and colab_cells_v2.py."""
    _ensure_inventory_declared()
    missing = [
        rel for rel in (*BASE_AI_FILES, *CNN_GRU_AI_FILES) if not (ROOT / rel).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing required ai files: {missing}")
    reg_json = REPORT_DIR / "registration-v2.json"
    assert base_manifest.is_file() and full_manifest.is_file() and reg_json.is_file()

    entries: list[tuple[Path, str]] = [
        *((ROOT / rel, rel) for rel in (*BASE_AI_FILES, *CNN_GRU_AI_FILES)),
        (base_manifest, "manifests/train-val-calib-baseline.csv"),
        (full_manifest, "manifests/train-val-calib-v2.csv"),
        (reg_json, "registration-v2.json"),
        (REPORT_DIR / "colab_cells_v2.py", "colab_cells_v2.py"),
    ]
    files_sha256 = {arcname: sha256_file(src) for src, arcname in entries}
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    hashes_path = BUNDLE_DIR / "bundle-hashes.json"
    bundle_hashes: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).isoformat(),
        "files_sha256": files_sha256,
    }
    _atomic_write_text(hashes_path, json.dumps(bundle_hashes, indent=2) + "\n")

    zip_path = BUNDLE_DIR / "g2-leaf-v2-code.zip"
    tmp_z = zip_path.with_suffix(".pending")
    with ZipFile(tmp_z, "w", compression=ZIP_DEFLATED) as zf:
        for src, arcname in entries:
            assert not src.is_symlink(), src
            zf.write(src, arcname)
        zf.write(hashes_path, "bundle-hashes.json")
    os.replace(tmp_z, zip_path)
    _check_zip_safe(zip_path)
    zip_sha = sha256_file(zip_path)
    code_spec = {
        "name": zip_path.name,
        "bytes": zip_path.stat().st_size,
        "sha256": zip_sha,
    }
    bundle_hashes["code_zip"] = code_spec
    _atomic_write_text(hashes_path, json.dumps(bundle_hashes, indent=2) + "\n")
    return {"zip_path": zip_path, **code_spec}


def stage_drive_dir(files_to_stage: list[Path]) -> list[dict[str, Any]]:
    """Copy verified bundle artifacts and SHA-256 receipts to drive-staging/."""
    _ensure_inventory_declared()
    DRIVE_STAGING_DIR.mkdir(parents=True, exist_ok=True)
    staged: list[dict[str, Any]] = []
    for src in files_to_stage:
        dst = DRIVE_STAGING_DIR / src.name
        tmp = dst.with_name(dst.name + ".pending")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        src_sha = sha256_file(src)
        dst_sha = sha256_file(dst)
        assert src_sha == dst_sha, dst
        staged.append(
            {
                "name": dst.name,
                "bytes": dst.stat().st_size,
                "sha256": dst_sha,
            }
        )
    return staged


def run_local_smoke(
    *,
    manifest_path: Path,
    data_zip_path: Path,
    steps: int = 2,
) -> dict[str, Any]:
    """Run bounded local CPU smoke training & export verification with verify_hashes=True."""
    _ensure_inventory_declared()
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from PIL import Image

    from ai.cnn_gru_inference import CnnGruPredictor, validate_cnn_gru_export
    from ai.cnn_gru_train import train_cnn_gru

    if SMOKE_DIR.exists():
        shutil.rmtree(SMOKE_DIR)
    smoke_data = SMOKE_DIR / "data"
    smoke_data.mkdir(parents=True, exist_ok=True)

    # Select 1 real image per (split, class_id) from the locked manifest & bundle ZIP.
    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        all_rows = list(reader)
    picked: dict[tuple[str, str], dict[str, str]] = {}
    for row in all_rows:
        key = (row["split"], row["class_id"])
        if key not in picked:
            picked[key] = row
        if len(picked) == 3 * len(CLASSES):
            break
    smoke_rows = list(picked.values())
    with ZipFile(data_zip_path) as zf:
        for row in smoke_rows:
            dst = smoke_data / row["path"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(row["path"]))
    smoke_manifest = SMOKE_DIR / "smoke-manifest.csv"
    with smoke_manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(smoke_rows)

    result = train_cnn_gru(
        smoke_manifest,
        smoke_data,
        SMOKE_DIR / "G2_v2_smoke",
        architecture="convnext_tiny",
        use_gru_head=True,
        hidden_dim=16,
        proj_dim=32,
        model_version="g2-leaf-v2-smoke",
        pretrained_weights=None,
        pretrained_url=None,
        stochastic_depth_prob=0.15,
        freeze_bn_eval=False,
        mixstyle=True,
        mixstyle_p=0.35,
        mixstyle_alpha=0.1,
        size=64,
        epochs=1,
        cooldown_epochs=0,
        samples=steps * 4,
        batch_size=4,
        workers=0,
        ema_start_epoch=1,
        ema_max_decay=0.995,
        target_coverage=0.5,
        artifact_kind="fixture",
        device_name="cpu",
        verify_hashes=True,
    )
    export_dir = SMOKE_DIR / "G2_v2_smoke/model"
    validated = validate_cnn_gru_export(export_dir)
    predictor = CnnGruPredictor(export_dir)
    pred = predictor.predict(Image.new("RGB", (64, 64), (30, 120, 40)))
    return {
        "status": result["status"],
        "smoke_rows": len(smoke_rows),
        "model_version": validated["model_version"],
        "smoke_prediction": pred.status,
    }


def _load_colab_cells_v2() -> Any:
    path = REPORT_DIR / "colab_cells_v2.py"
    spec = importlib.util.spec_from_file_location("colab_cells_v2", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def update_bundle_inventory() -> dict[str, Any]:
    """Record exact bytes, mtime_utc, and sha256 for bundle/drive-staging/smoke files."""
    _ensure_inventory_declared()
    inv = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for sub in ("bundle", "drive-staging", "smoke"):
        base = RUN_SCRATCH / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_symlink() or not p.is_file():
                continue
            st = os.lstat(p)
            records.append(
                {
                    "path": p.relative_to(ROOT).as_posix(),
                    "bytes": st.st_size,
                    "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=UTC).isoformat(),
                    "sha256": sha256_file(p),
                }
            )
    inv["updated_utc"] = datetime.now(UTC).isoformat()
    inv["files"] = records
    _atomic_write_text(INVENTORY_PATH, json.dumps(inv, indent=2) + "\n")
    return {"file_count": len(records), "total_bytes": sum(r["bytes"] for r in records)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-manifest",
        type=Path,
        default=MANIFESTS_DIR / "train-val-calib-baseline.csv",
    )
    parser.add_argument(
        "--full-manifest",
        type=Path,
        default=MANIFESTS_DIR / "train-val-calib-v2.csv",
    )
    parser.add_argument(
        "--unseen-holdout",
        type=Path,
        default=MANIFESTS_DIR / "plantdisease-holdout.csv",
    )
    parser.add_argument(
        "--new-images-index",
        type=Path,
        default=MANIFESTS_DIR / "new-images-index.csv",
    )
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    _ensure_inventory_declared()
    new_index = _load_new_images_index(args.new_images_index)
    with _ImageResolver(new_index) as resolver:
        data_zip = BUNDLE_DIR / "g2-leaf-v2-data.zip"
        data_zip_info = _write_data_zip(
            [
                (args.base_manifest, "manifests/train-val-calib-baseline.csv"),
                (args.full_manifest, "manifests/train-val-calib-v2.csv"),
            ],
            data_zip,
            resolver,
        )
        holdout_zip = BUNDLE_DIR / "g2-leaf-v2-holdout.zip"
        holdout_zip_info = _write_holdout_zip(args.unseen_holdout, holdout_zip, resolver)

    parts_info = _split_into_parts([data_zip, holdout_zip], BUNDLE_DIR / "parts")
    reg_info = build_registration(
        data_zip_info=data_zip_info,
        holdout_zip_info=holdout_zip_info,
        parts_info=parts_info,
    )
    code_info = build_code_bundle(
        base_manifest=args.base_manifest,
        full_manifest=args.full_manifest,
    )

    cells_mod = _load_colab_cells_v2()
    nb = cells_mod.build_notebook(
        manifest_parts=parts_info["manifest_parts"],
        code_bundle={
            "name": code_info["name"],
            "bytes": code_info["bytes"],
            "sha256": code_info["sha256"],
        },
    )
    nb_path = REPORT_DIR / "g2-leaf-v2-colab.ipynb"
    _atomic_write_text(nb_path, json.dumps(nb, indent=1) + "\n")

    staged = stage_drive_dir(
        [
            data_zip,
            holdout_zip,
            code_info["zip_path"],
            BUNDLE_DIR / "bundle-hashes.json",
            parts_info["manifest_parts_path"],
            reg_info["registration_path"],
        ]
    )
    smoke_info: dict[str, Any] | None = None
    if not args.skip_smoke:
        smoke_info = run_local_smoke(
            manifest_path=args.full_manifest,
            data_zip_path=data_zip,
            steps=args.smoke_steps,
        )
    inv_info = update_bundle_inventory()
    print(
        json.dumps(
            {
                "data_zip": data_zip_info["sha256"],
                "holdout_zip": holdout_zip_info["sha256"],
                "code_zip": code_info["sha256"],
                "registration_sha256": reg_info["registration_sha256"],
                "notebook": nb_path.name,
                "staged_files": len(staged),
                "smoke": smoke_info,
                "inventory": inv_info,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
