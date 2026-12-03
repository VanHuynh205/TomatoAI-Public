"""Package locked G2-Leaf v3 manifests, bg_pool, init checkpoint, ZIPs, Drive staging, and smoke."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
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
RUN_ID = "g2-leaf-v3-20261129"
RUN_SCRATCH = ROOT / ".scratch" / RUN_ID
MANIFESTS_DIR = RUN_SCRATCH / "manifests"
HASH_SCREEN_DIR = RUN_SCRATCH / "hash_screen_v4_full"
BG_POOL_DIR = RUN_SCRATCH / "bg_pool"
BUNDLE_DIR = RUN_SCRATCH / "bundle"
DRIVE_STAGING_DIR = RUN_SCRATCH / "drive-staging" / RUN_ID
SMOKE_DIR = RUN_SCRATCH / "smoke"
INVENTORY_PATH = REPORT_DIR / "bundle-inventory.json"
SIGNOFF_PATH = REPORT_DIR / "user-signoff-v3.json"
INIT_CHECKPOINT_SOURCE = (
    ROOT
    / ".scratch/g2-leaf-v2-20261128/colab-results/extracted/train/G2_v2_full/model/model.safetensors"
)
INIT_CHECKPOINT_ARCNAME = "init_checkpoints/g2_v2_full_model.safetensors"
INIT_CHECKPOINT_SHA_KEY = "g2_v2_full_init_ckpt"
BG_POOL_ARCDIR = "bg_pool"
MANIFEST_ARCNAME = "manifests/train-val-calib-v3.csv"
MANIFEST_SHA_KEY = "train_val_calib_v3_csv"
MAX_PART_BYTES = 52_428_800  # 50 MiB
MAX_WEIGHT_BYTES = 256_000_000
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp"})

HISTORICAL_DATA_ZIPS: tuple[Path, ...] = (
    ROOT / ".scratch/g2-leaf-v2-20261128/bundle/g2-leaf-v2-data.zip",
    ROOT / "infra/derived/dinov3-colab-v1/dinov3-colab-input.zip",
    ROOT / "infra/derived/dinov3-colab-v2/dinov3-additions.zip",
)
HISTORICAL_HOLDOUT_ZIP = (
    ROOT / ".scratch/g2-leaf-v2-20261128/bundle/g2-leaf-v2-holdout.zip"
)
REQUIRED_HISTORICAL_HOLDOUTS: tuple[str, ...] = (
    "legacy",
    "external",
    "plantdisease",
)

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
PRETRAINED_SHA256 = (
    "f22f8850dcded245f4ae3bc402bbde9c6f5e4e23e76dfaea3aadb75aa9d3705a"
)

SAMPLER_CAPS_V3: dict[str, float] = {
    "field": 1.60,
    "greenhouse": 0.55,
    "other": 1.50,
    "controlled": 0.85,
    "negative": 1.05,
}
MAX_DOMAIN_SHARES_V3: dict[str, float] = {
    "greenhouse": 0.43,
}
GUARDRAIL_THRESHOLDS_V3: dict[str, float] = {
    "min_healthy_nonlab_recall": 0.82,
    "min_negative_recall": 0.92,
    "min_bs_nonlab_f1": 0.55,
}
CALIB_DOMAIN_WEIGHTS_V3: dict[str, float] = {
    "nonlab": 0.85,
    "controlled": 0.15,
}
HARD_PAIRS_V3: tuple[tuple[str, str], ...] = (
    ("late_blight", "early_blight"),
    ("early_blight", "late_blight"),
    ("bacterial_spot", "septoria_leaf_spot"),
    ("septoria_leaf_spot", "bacterial_spot"),
    ("early_blight", "bacterial_spot"),
    ("bacterial_spot", "early_blight"),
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


def _ensure_inventory_declared(inventory_path: Path = INVENTORY_PATH) -> dict[str, Any]:
    if not inventory_path.is_file():
        raise RuntimeError(
            f"Missing {inventory_path} before writing .scratch/{RUN_ID}/{{bundle,drive-staging,smoke}}/"
        )
    data = json.loads(inventory_path.read_text(encoding="utf-8"))
    rules = data.get("path_rules") or data.get("rules")
    if not data.get("rules_declared_before_scratch_writes") or not rules:
        raise RuntimeError(
            f"{inventory_path} must declare lifecycle rules before scratch writes"
        )
    return dict(data)


def _is_reparse_point(path: Path) -> bool:
    """Return True if path is a symlink, Windows junction, or NTFS reparse point."""
    if path.is_symlink() or path.is_junction():
        return True
    st = os.lstat(path)
    return bool(getattr(st, "st_file_attributes", 0) & 0x400)


def _validate_signoff(signoff_path: Path = SIGNOFF_PATH) -> dict[str, Any]:
    if not signoff_path.is_file():
        raise FileNotFoundError(f"Missing signoff file: {signoff_path}")
    data = json.loads(signoff_path.read_text(encoding="utf-8"))
    if data.get("license_scope") not in ("group_a_only", "group_b_academic"):
        raise ValueError(
            f"Unsupported license_scope in {signoff_path}: {data.get('license_scope')!r}"
        )
    if not data.get("signed_off_utc") or data.get("promotion_criteria_approved") is not True:
        raise ValueError(f"Incomplete signoff in {signoff_path}")
    budget_cu = data.get("colab_budget_authorized_cu")
    if (
        isinstance(budget_cu, bool)
        or not isinstance(budget_cu, (int, float))
        or not math.isfinite(budget_cu)
        or not 0.0 < float(budget_cu) <= 15.0
    ):
        raise ValueError(
            f"Invalid colab_budget_authorized_cu in {signoff_path}: {budget_cu!r} (expected 0 < cu <= 15)"
        )
    return dict(data)


def _load_local_module(module_name: str, file_path: Path) -> Any:
    if not file_path.is_file():
        raise FileNotFoundError(f"Missing required local module: {file_path}")
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _collect_holdout_hashes(
    new_unseen_holdout_csv: Path,
    historical_holdout_zip: Path,
    hash_screen_dir: Path,
) -> set[str]:
    hashes: set[str] = set()
    with new_unseen_holdout_csv.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            for col in ("sha256", "original_sha256"):
                val = (row.get(col) or "").strip()
                if val:
                    hashes.add(val)
    if historical_holdout_zip.is_file():
        with ZipFile(historical_holdout_zip) as hzf:
            h_names = set(hzf.namelist())
            for ds_name in REQUIRED_HISTORICAL_HOLDOUTS:
                csv_member = f"{ds_name}/test.csv"
                if csv_member not in h_names:
                    continue
                raw_csv = hzf.read(csv_member).decode("utf-8")
                for row in csv.DictReader(raw_csv.splitlines()):
                    val = (row.get("sha256") or "").strip()
                    if val:
                        hashes.add(val)
    images_csv = hash_screen_dir / "images.csv"
    if images_csv.is_file():
        holdout_corpora = {
            "legacy",
            "external",
            "plantdisease",
            "slif",
            "rar",
            "new_unseen_holdout",
        }
        with images_csv.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("corpus") in holdout_corpora:
                    for col in ("expected_sha256", "original_sha256", "byte_sha256"):
                        val = (row.get(col) or "").strip()
                        if val:
                            hashes.add(val)
    return hashes


def _read_required_csv(path: Path, *, allow_empty: bool = False) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required CSV artifact: {path}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV artifact missing header: {path}")
        rows = list(reader)
    if not allow_empty and not rows:
        raise ValueError(f"Required CSV artifact is empty: {path}")
    return rows


def _validate_split_lock_before_packaging(
    manifest_csv: Path,
    new_unseen_holdout_csv: Path,
    hash_screen_dir: Path,
    historical_holdout_zip: Path,
    *,
    bg_pool_index_csv: Path | None = None,
    signoff: dict[str, Any] | None = None,
    signoff_path: Path = SIGNOFF_PATH,
) -> dict[str, Any]:
    summary_path = hash_screen_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing hash screen summary: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    hash_screen_images = _read_required_csv(hash_screen_dir / "images.csv")
    hash_screen_pairs = _read_required_csv(
        hash_screen_dir / "pairs.csv", allow_empty=True
    )
    resolved_bg_index = (
        bg_pool_index_csv
        if bg_pool_index_csv is not None
        else manifest_csv.parent / "bg-pool-index.csv"
    )
    bg_pool_rows = _read_required_csv(resolved_bg_index)
    signoff_data = (
        signoff if signoff is not None else _validate_signoff(signoff_path)
    )
    if not signoff_data:
        raise ValueError(f"Signoff data must not be empty: {signoff_path}")
    rows = _read_required_csv(manifest_csv)
    holdout_hashes = _collect_holdout_hashes(
        new_unseen_holdout_csv, historical_holdout_zip, hash_screen_dir
    )
    mod = _load_local_module("build_v3_manifests", REPORT_DIR / "build_v3_manifests.py")
    report = mod.validate_v3_split_lock(
        rows,
        hash_screen_summary=summary,
        holdout_hashes=holdout_hashes,
        min_val_select_nonlab_bs=25,
        min_val_select_nonlab_bs_sources=2,
        bg_pool_rows=bg_pool_rows,
        hash_screen_images=hash_screen_images,
        hash_screen_pairs=hash_screen_pairs,
        signoff=signoff_data,
    )
    return dict(report)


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


def _load_unlocked_index(index_csv: Path) -> dict[str, tuple[Path, str]]:
    if not index_csv.is_file():
        return {}
    mapping: dict[str, tuple[Path, str]] = {}
    with index_csv.open("r", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            rel = Path(row["path"]).as_posix()
            local_raw = row.get("local_path") or row.get("source_path") or ""
            if not local_raw:
                continue
            local = Path(local_raw)
            resolved = local if local.is_absolute() else (ROOT / local).resolve()
            mapping[rel] = (resolved, row.get("sha256", ""))
    return mapping


class _ImageResolver:
    """Resolve manifest rows to verified image bytes from disk index or historical ZIPs."""

    def __init__(
        self,
        unlocked_index: dict[str, tuple[Path, str]],
        data_zips: tuple[Path, ...] = HISTORICAL_DATA_ZIPS,
        *,
        search_dirs: tuple[Path, ...] = (MANIFESTS_DIR, RUN_SCRATCH),
    ) -> None:
        self.unlocked_index = unlocked_index
        self.search_dirs = search_dirs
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
        self, row: dict[str, str], *, zip_prefixes: tuple[str, ...] = ("", "data/")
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
        if data is None and rel in self.unlocked_index:
            idx_path, idx_sha = self.unlocked_index[rel]
            if not idx_path.is_file():
                raise FileNotFoundError(f"Indexed image missing on disk: {idx_path}")
            data = idx_path.read_bytes()
            if idx_sha and expected_sha and idx_sha != expected_sha:
                raise ValueError(
                    f"Index SHA mismatch for {rel}: {idx_sha} != {expected_sha}"
                )
        if data is None:
            for base_dir in self.search_dirs:
                cand_img = (base_dir / rel).resolve()
                if cand_img.is_relative_to(base_dir.resolve()) and cand_img.is_file():
                    data = cand_img.read_bytes()
                    break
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
    manifest_path: Path,
    zip_path: Path,
    resolver: _ImageResolver,
    *,
    bg_pool_dir: Path = BG_POOL_DIR,
    init_checkpoint_src: Path = INIT_CHECKPOINT_SOURCE,
) -> dict[str, Any]:
    """Bundle train-val-calib-v3.csv + images, bg_pool/, and Branch A init checkpoint."""
    if not init_checkpoint_src.is_file() or _is_reparse_point(init_checkpoint_src):
        raise FileNotFoundError(
            f"Missing regular init checkpoint file: {init_checkpoint_src}"
        )
    ckpt_size = init_checkpoint_src.stat().st_size
    if not 0 < ckpt_size <= MAX_WEIGHT_BYTES:
        raise ValueError(
            f"Invalid init checkpoint size ({ckpt_size} B): {init_checkpoint_src}"
        )
    if not bg_pool_dir.is_dir() or _is_reparse_point(bg_pool_dir):
        raise FileNotFoundError(f"Missing bg_pool directory: {bg_pool_dir}")
    bg_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(
        bg_pool_dir, topdown=True, followlinks=False
    ):
        cur = Path(dirpath)
        dirnames[:] = [d for d in sorted(dirnames) if not _is_reparse_point(cur / d)]
        for fname in sorted(filenames):
            p = cur / fname
            if _is_reparse_point(p):
                continue
            if stat.S_ISREG(os.lstat(p).st_mode) and p.suffix.lower() in IMAGE_EXTS:
                bg_files.append(p)
    if not bg_files:
        raise ValueError(f"bg_pool directory contains no supported images: {bg_pool_dir}")

    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty manifest: {manifest_path}")
    for col in ("path", "sha256", "class_id", "split"):
        if col not in fieldnames:
            raise ValueError(f"Manifest {manifest_path} missing column {col}")

    seen_hashes: dict[str, str] = {}
    out_rows: list[dict[str, str]] = []
    split_counts: Counter[str] = Counter()

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".pending")
    with ZipFile(tmp_zip, "w", compression=ZIP_STORED) as out_zf:
        for row in rows:
            rel = Path(row["path"]).as_posix()
            raw_bytes, actual_sha = resolver.read_verified(row)
            prev_sha = seen_hashes.get(rel)
            if prev_sha is None:
                out_zf.writestr(rel, raw_bytes)
                seen_hashes[rel] = actual_sha
            elif prev_sha != actual_sha:
                raise ValueError(
                    f"Conflicting bytes at {rel}: {prev_sha} vs {actual_sha}"
                )
            out_rows.append({**row, "path": rel, "sha256": actual_sha})
            split_counts[row["split"]] += 1

        buf = StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)
        raw_csv = buf.getvalue().encode("utf-8")
        out_zf.writestr(MANIFEST_ARCNAME, raw_csv)

        bg_root_resolved = bg_pool_dir.resolve()
        for bg_path in bg_files:
            rel_bg = bg_path.resolve().relative_to(bg_root_resolved).as_posix()
            arc_bg = f"{BG_POOL_ARCDIR}/{rel_bg}"
            if arc_bg in seen_hashes:
                raise ValueError(f"Archive path collision with bg_pool: {arc_bg}")
            out_zf.write(bg_path, arc_bg)

        ckpt_sha = sha256_file(init_checkpoint_src)
        out_zf.write(init_checkpoint_src, INIT_CHECKPOINT_ARCNAME)

    os.replace(tmp_zip, zip_path)
    _check_zip_safe(zip_path)
    return {
        "zip_path": zip_path,
        "bytes": zip_path.stat().st_size,
        "sha256": sha256_file(zip_path),
        "image_count": len(seen_hashes),
        "bg_pool_count": len(bg_files),
        "init_checkpoint_bytes": ckpt_size,
        "init_checkpoint_sha256": ckpt_sha,
        "manifest_bytes": {MANIFEST_ARCNAME: raw_csv},
        "manifest_hashes": {MANIFEST_ARCNAME: hashlib.sha256(raw_csv).hexdigest()},
        "manifest_counts": {MANIFEST_ARCNAME: dict(split_counts)},
    }


def _write_holdout_zip(
    new_unseen_holdout_csv: Path,
    zip_path: Path,
    resolver: _ImageResolver,
    *,
    historical_holdout_zip: Path = HISTORICAL_HOLDOUT_ZIP,
) -> dict[str, Any]:
    """Bundle legacy, external, plantdisease (from locked v2 holdout ZIP) + new_unseen_holdout."""
    if not historical_holdout_zip.is_file():
        raise FileNotFoundError(
            f"Missing historical holdout ZIP: {historical_holdout_zip}"
        )
    manifest_hashes: dict[str, str] = {}
    manifest_counts: dict[str, dict[str, int]] = {}
    image_count = 0

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".pending")
    with ZipFile(tmp_zip, "w", compression=ZIP_STORED) as out_zf:
        with ZipFile(historical_holdout_zip) as hzf:
            h_names = set(hzf.namelist())
            for ds_name in REQUIRED_HISTORICAL_HOLDOUTS:
                csv_member = f"{ds_name}/test.csv"
                if csv_member not in h_names:
                    raise FileNotFoundError(
                        f"Historical holdout ZIP missing {csv_member}: {historical_holdout_zip}"
                    )
                raw_csv = hzf.read(csv_member)
                rows = list(csv.DictReader(raw_csv.decode("utf-8").splitlines()))
                assert rows, csv_member
                for row in rows:
                    member = f"{ds_name}/{Path(row['path']).as_posix()}"
                    img_bytes = hzf.read(member)
                    assert hashlib.sha256(img_bytes).hexdigest() == row["sha256"], (
                        member
                    )
                    out_zf.writestr(member, img_bytes)
                    image_count += 1
                out_zf.writestr(csv_member, raw_csv)
                manifest_hashes[csv_member] = hashlib.sha256(raw_csv).hexdigest()
                manifest_counts[csv_member] = {"test": len(rows)}

        with new_unseen_holdout_csv.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        if not rows:
            raise ValueError(
                f"Empty new_unseen_holdout manifest: {new_unseen_holdout_csv}"
            )
        out_rows: list[dict[str, str]] = []
        seen_rel: set[str] = set()
        for row in rows:
            rel = Path(row["path"]).as_posix()
            img_bytes, actual_sha = resolver.read_verified(row, zip_prefixes=("",))
            arc_img = f"new_unseen_holdout/{rel}"
            if arc_img not in seen_rel:
                out_zf.writestr(arc_img, img_bytes)
                seen_rel.add(arc_img)
                image_count += 1
            out_rows.append({**row, "path": rel, "sha256": actual_sha, "split": "test"})
        buf = StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)
        new_csv = buf.getvalue().encode("utf-8")
        new_arc = "new_unseen_holdout/test.csv"
        out_zf.writestr(new_arc, new_csv)
        manifest_hashes[new_arc] = hashlib.sha256(new_csv).hexdigest()
        manifest_counts[new_arc] = {"test": len(out_rows)}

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
        for stale_part in parts_dir.glob(f"{stem}.part-*.bin"):
            if not _is_reparse_point(stale_part):
                stale_part.unlink(missing_ok=True)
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
        assert reasm_bytes == src_size and reasm_hasher.hexdigest() == src_sha, (
            src_path.name
        )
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


def _common_v3_experiment_fields() -> dict[str, Any]:
    return {
        "architecture": "convnext_tiny",
        "use_gru_head": True,
        "license": "MIT",
        "proj_dim": 512,
        "hidden_dim": 256,
        "samples_per_epoch": 7200,
        "batch_size": 32,
        "grad_accum": 1,
        "steps_per_epoch": 225,
        "weight_decay": 0.05,
        "freeze_bn_eval": False,
        "sampler_caps": dict(SAMPLER_CAPS_V3),
        "max_domain_shares": dict(MAX_DOMAIN_SHARES_V3),
        "max_class_ratio": 1.10,
        "max_source_share": 0.50,
        "s_select_version": "v3",
        "min_bs_support": 25,
        "guardrail_thresholds": dict(GUARDRAIL_THRESHOLDS_V3),
        "calib_domain_weights": dict(CALIB_DOMAIN_WEIGHTS_V3),
        "threshold_scope": "nonlab_in_domain",
        "target_coverage": 0.75,
        "verify_hashes": True,
        "manifest_relpath": MANIFEST_ARCNAME,
        "manifest_sha256_key": MANIFEST_SHA_KEY,
    }


def _branch_a_experiment_config() -> dict[str, Any]:
    return {
        **_common_v3_experiment_fields(),
        "name": "convnext_tiny_axial_bigru_v3_a_cont",
        "pretrained_source": "init_checkpoint",
        "pretrained_url": None,
        "pretrained_sha256": None,
        "init_checkpoint_relpath": INIT_CHECKPOINT_ARCNAME,
        "init_checkpoint_sha256_key": INIT_CHECKPOINT_SHA_KEY,
        "input_size": 288,
        "epochs": 16,
        "stage1_epochs": 1,
        "cooldown_epochs": 3,
        "total_steps": 3600,
        "head_peak_lr": 1.5e-4,
        "head_main_lr": 1.0e-4,
        "backbone_lrs": {"stage4": 2.0e-5, "stage3": 8.0e-6, "stage2": 3.0e-6},
        "stochastic_depth": 0.15,
        "ema_start_epoch": 2,
        "ema_max_decay": 0.992,
        "mixstyle": True,
        "mixstyle_p": 0.35,
        "mixstyle_alpha": 0.10,
        "mixstyle_cross_domain": False,
        "aug_profile": "v2",
        "cutmix_prob": 0.0,
        "label_smoothing": 0.02,
        "cooldown_label_smoothing": 0.01,
        "hard_pairs": [],
        "hard_pair_weight": 0.0,
    }


def _branch_b_experiment_config() -> dict[str, Any]:
    return {
        **_common_v3_experiment_fields(),
        "name": "convnext_tiny_axial_bigru_v3_b_recipe",
        "pretrained_source": "convnext_tiny_22k_1k_384",
        "pretrained_url": PRETRAINED_URL,
        "pretrained_sha256": PRETRAINED_SHA256,
        "input_size": 384,
        "epochs": 30,
        "stage1_epochs": 2,
        "cooldown_epochs": 4,
        "total_steps": 6750,
        "head_peak_lr": 6.0e-4,
        "head_main_lr": 2.5e-4,
        "backbone_lrs": {"stage4": 4.0e-5, "stage3": 1.6e-5, "stage2": 6.0e-6},
        "stochastic_depth": 0.20,
        "ema_start_epoch": 4,
        "ema_max_decay": 0.994,
        "mixstyle": True,
        "mixstyle_p": 0.45,
        "mixstyle_alpha": 0.15,
        "mixstyle_cross_domain": True,
        "aug_profile": "v3_field",
        "bg_pool_relpath": BG_POOL_ARCDIR,
        "cutmix_prob": 0.20,
        "label_smoothing": 0.04,
        "cooldown_label_smoothing": 0.01,
        "hard_pairs": [list(pair) for pair in HARD_PAIRS_V3],
        "hard_pair_weight": 0.08,
    }


def build_registration(
    *,
    data_zip_info: dict[str, Any],
    holdout_zip_info: dict[str, Any],
    parts_info: dict[str, Any],
    signoff: dict[str, Any] | None = None,
    out_path: Path = REPORT_DIR / "registration-v3.json",
) -> dict[str, Any]:
    """Write locked registration-v3.json pinning Branch A and Branch B hyperparameters."""
    inputs_sha256: dict[str, str] = {
        MANIFEST_SHA_KEY: data_zip_info["manifest_hashes"][MANIFEST_ARCNAME],
        INIT_CHECKPOINT_SHA_KEY: data_zip_info["init_checkpoint_sha256"],
        "g2_leaf_v3_data_zip": data_zip_info["sha256"],
        "g2_leaf_v3_holdout_zip": holdout_zip_info["sha256"],
        "manifest_parts_json": parts_info["manifest_parts_sha256"],
    }
    holdout_counts: dict[str, int] = {}
    for ds_name in holdout_zip_info["holdout_datasets"]:
        arc = f"{ds_name}/test.csv"
        inputs_sha256[f"{ds_name}_test_csv"] = holdout_zip_info["manifest_hashes"][arc]
        holdout_counts[ds_name] = sum(holdout_zip_info["manifest_counts"][arc].values())

    manifest_counts = data_zip_info["manifest_counts"][MANIFEST_ARCNAME]
    registration = {
        "schema_version": 2,
        "run_id": RUN_ID,
        "track": "Track A/B (v3-3way-9c)",
        "seed": RUN_ID,
        "ratios": [0.74, 0.13, 0.13],
        "license_scope": (signoff or {}).get("license_scope", "group_b_academic"),
        "classes": list(CLASSES),
        "samples_per_epoch": 7200,
        "batch_size": 32,
        "steps_per_epoch": 225,
        "verify_hashes": True,
        "sampler": "cnn_bigru_weights_strict",
        "sampler_caps": dict(SAMPLER_CAPS_V3),
        "max_domain_shares": dict(MAX_DOMAIN_SHARES_V3),
        "max_class_ratio": 1.10,
        "max_source_share": 0.50,
        "s_select_version": "v3",
        "min_bs_support": 25,
        "guardrail_thresholds": dict(GUARDRAIL_THRESHOLDS_V3),
        "temperature_fit_scope": "in_domain_9logits_weighted",
        "calib_domain_weights": dict(CALIB_DOMAIN_WEIGHTS_V3),
        "threshold_scope": "nonlab_in_domain",
        "target_coverage": 0.75,
        "bg_pool_count": int(data_zip_info["bg_pool_count"]),
        "counts": {
            "G2_v3_A_cont": manifest_counts,
            "G2_v3_B_recipe": manifest_counts,
        },
        "holdout_datasets": holdout_zip_info["holdout_datasets"],
        "holdout_counts": holdout_counts,
        "experiments": {
            "G2_v3_A_cont": _branch_a_experiment_config(),
            "G2_v3_B_recipe": _branch_b_experiment_config(),
        },
        "inputs_sha256": inputs_sha256,
    }
    _atomic_write_text(out_path, json.dumps(registration, indent=2) + "\n")
    return {
        "registration_path": out_path,
        "registration_sha256": sha256_file(out_path),
        "registration": registration,
    }


def build_code_bundle(
    *,
    manifest_path: Path | None = None,
    manifest_bytes: bytes | None = None,
    registration_path: Path = REPORT_DIR / "registration-v3.json",
    bundle_dir: Path = BUNDLE_DIR,
    inventory_path: Path = INVENTORY_PATH,
) -> dict[str, Any]:
    """Package ai/ modules, canonical locked v3 manifest, registration-v3.json, and colab_cells_v3.py."""
    _ensure_inventory_declared(inventory_path)
    missing = [
        rel for rel in (*BASE_AI_FILES, *CNN_GRU_AI_FILES) if not (ROOT / rel).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing required ai files: {missing}")
    if manifest_bytes is None:
        if manifest_path is None or not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest_path: {manifest_path}")
        canonical_manifest = manifest_path.read_bytes()
    else:
        canonical_manifest = manifest_bytes
    assert registration_path.is_file()
    cells_path = REPORT_DIR / "colab_cells_v3.py"
    assert cells_path.is_file()

    file_entries: list[tuple[Path, str]] = [
        *((ROOT / rel, rel) for rel in (*BASE_AI_FILES, *CNN_GRU_AI_FILES)),
        (registration_path, "registration-v3.json"),
        (cells_path, "colab_cells_v3.py"),
    ]
    files_sha256 = {arcname: sha256_file(src) for src, arcname in file_entries}
    files_sha256[MANIFEST_ARCNAME] = hashlib.sha256(canonical_manifest).hexdigest()

    reg = json.loads(registration_path.read_text(encoding="utf-8"))
    expected_manifest_sha = reg.get("inputs_sha256", {}).get(MANIFEST_SHA_KEY)
    if expected_manifest_sha != files_sha256[MANIFEST_ARCNAME]:
        raise ValueError(
            f"Code bundle manifest SHA-256 ({files_sha256[MANIFEST_ARCNAME]}) != "
            f"registration inputs_sha256[{MANIFEST_SHA_KEY!r}] ({expected_manifest_sha})"
        )

    bundle_dir.mkdir(parents=True, exist_ok=True)
    hashes_path = bundle_dir / "bundle-hashes.json"
    bundle_hashes: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).isoformat(),
        "files_sha256": files_sha256,
    }
    _atomic_write_text(hashes_path, json.dumps(bundle_hashes, indent=2) + "\n")

    zip_path = bundle_dir / "g2-leaf-v3-code.zip"
    tmp_z = zip_path.with_suffix(".pending")
    with ZipFile(tmp_z, "w", compression=ZIP_DEFLATED) as zf:
        for src, arcname in file_entries:
            assert not _is_reparse_point(src), src
            zf.write(src, arcname)
        zf.writestr(MANIFEST_ARCNAME, canonical_manifest)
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


def stage_drive_dir(
    files_to_stage: list[Path],
    *,
    staging_dir: Path = DRIVE_STAGING_DIR,
    inventory_path: Path = INVENTORY_PATH,
) -> list[dict[str, Any]]:
    """Copy verified bundle artifacts and SHA-256 receipts to drive-staging/."""
    _ensure_inventory_declared(inventory_path)
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged: list[dict[str, Any]] = []
    for src in files_to_stage:
        dst = staging_dir / src.name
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


def _select_smoke_rows(
    all_rows: list[dict[str, str]], *, min_train_rows: int
) -> list[dict[str, str]]:
    """Pick 1 nonlab + 1 controlled row per (split, class_id) to exercise v3 hooks."""
    picked_keys: dict[tuple[str, str, bool], dict[str, str]] = {}
    chosen_paths: set[tuple[str, str]] = set()
    for row in all_rows:
        is_ctrl = row.get("domain") == "controlled"
        key = (row["split"], row["class_id"], is_ctrl)
        if key not in picked_keys:
            picked_keys[key] = row
            chosen_paths.add((row["split"], row["path"]))
    rows = list(picked_keys.values())
    train_count = sum(1 for r in rows if r["split"] == "train")
    if train_count < min_train_rows:
        for row in all_rows:
            if row["split"] == "train" and ("train", row["path"]) not in chosen_paths:
                rows.append(row)
                chosen_paths.add(("train", row["path"]))
                train_count += 1
                if train_count >= min_train_rows:
                    break
    return rows


def run_local_smoke(
    *,
    manifest_path: Path,
    data_zip_path: Path,
    steps: int = 2,
    smoke_dir: Path = SMOKE_DIR,
    inventory_path: Path = INVENTORY_PATH,
) -> dict[str, Any]:
    """Run 2-step CPU smoke training & export verification for both Branch A and Branch B."""
    _ensure_inventory_declared(inventory_path)
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from PIL import Image

    from ai.cnn_gru_inference import CnnGruPredictor, validate_cnn_gru_export
    from ai.cnn_gru_train import train_cnn_gru

    if smoke_dir.exists():
        shutil.rmtree(smoke_dir)
    smoke_data = smoke_dir / "data"
    smoke_data.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        all_rows = list(reader)

    samples = steps * 4
    min_train_rows = max(12, int(samples / 0.55) + 2)
    smoke_rows = _select_smoke_rows(all_rows, min_train_rows=min_train_rows)

    smoke_bg_pool = smoke_data / BG_POOL_ARCDIR
    smoke_bg_pool.mkdir(parents=True, exist_ok=True)
    smoke_init_ckpt = smoke_data / INIT_CHECKPOINT_ARCNAME
    smoke_bg_files: list[Path] = []
    with ZipFile(data_zip_path) as zf:
        for row in smoke_rows:
            rel = Path(row["path"]).as_posix()
            dst = smoke_data / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(rel))
        smoke_init_ckpt.parent.mkdir(parents=True, exist_ok=True)
        smoke_init_ckpt.write_bytes(zf.read(INIT_CHECKPOINT_ARCNAME))
        bg_members = [
            name
            for name in sorted(zf.namelist())
            if name.startswith(f"{BG_POOL_ARCDIR}/")
            and Path(name).suffix.lower() in IMAGE_EXTS
        ][:8]
        if not bg_members:
            raise ValueError(f"No bg_pool images found in {data_zip_path}")
        for member in bg_members:
            dst = smoke_data / member
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(member))
            smoke_bg_files.append(dst)

    smoke_manifest = smoke_dir / "smoke-manifest-v3.csv"
    with smoke_manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(smoke_rows)

    probe_img = Image.new("RGB", (64, 64), (30, 120, 40))

    # Branch A smoke: warm-start from packaged G2_v2_full safetensors checkpoint.
    out_a = smoke_dir / "G2_v3_A_cont"
    res_a = train_cnn_gru(
        smoke_manifest,
        smoke_data,
        out_a,
        architecture="convnext_tiny",
        use_gru_head=True,
        hidden_dim=256,
        proj_dim=512,
        model_version="g2-leaf-v3-smoke-a",
        pretrained_weights=None,
        pretrained_url=None,
        init_checkpoint=smoke_init_ckpt,
        stochastic_depth_prob=0.15,
        freeze_bn_eval=False,
        mixstyle=True,
        mixstyle_p=0.35,
        mixstyle_alpha=0.10,
        mixstyle_cross_domain=False,
        size=64,
        epochs=2,
        stage1_epochs=1,
        cooldown_epochs=1,
        cooldown_label_smoothing=0.01,
        aug_profile="v2",
        cutmix_prob=0.0,
        samples=samples,
        batch_size=4,
        workers=0,
        ema_start_epoch=2,
        ema_max_decay=0.992,
        sampler_caps=SAMPLER_CAPS_V3,
        max_domain_shares=MAX_DOMAIN_SHARES_V3,
        max_class_ratio=1.10,
        max_source_share=0.50,
        s_select_version="v3",
        guardrail_thresholds=GUARDRAIL_THRESHOLDS_V3,
        min_bs_support=25,
        calib_domain_weights=CALIB_DOMAIN_WEIGHTS_V3,
        threshold_scope="nonlab_in_domain",
        target_coverage=0.5,
        artifact_kind="fixture",
        device_name="cpu",
        verify_hashes=True,
    )
    export_a = out_a / "model"
    val_a = validate_cnn_gru_export(export_a)
    pred_a = CnnGruPredictor(export_a).predict(probe_img)

    # Branch B smoke: clean v3_field + bg_pool + cross-domain MixStyle + CutMix + hard_pairs + pretrained_sha256.
    out_b = smoke_dir / "G2_v3_B_recipe"
    cached_pretrained = (
        Path.home() / ".cache/torch/hub/checkpoints/convnext_tiny_22k_1k_384.pth"
    )
    if cached_pretrained.is_file() and not _is_reparse_point(cached_pretrained):
        smoke_pretrained = smoke_dir / "_pretrained" / cached_pretrained.name
        smoke_pretrained.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached_pretrained, smoke_pretrained)
    res_b = train_cnn_gru(
        smoke_manifest,
        smoke_data,
        out_b,
        architecture="convnext_tiny",
        use_gru_head=True,
        hidden_dim=16,
        proj_dim=32,
        model_version="g2-leaf-v3-smoke-b",
        pretrained_weights=None,
        pretrained_url=PRETRAINED_URL,
        pretrained_sha256=PRETRAINED_SHA256,
        stochastic_depth_prob=0.20,
        freeze_bn_eval=False,
        mixstyle=True,
        mixstyle_p=0.45,
        mixstyle_alpha=0.15,
        mixstyle_cross_domain=True,
        size=64,
        epochs=2,
        stage1_epochs=1,
        cooldown_epochs=1,
        cooldown_label_smoothing=0.01,
        aug_profile="v3_field",
        bg_pool_dir=smoke_bg_pool,
        cutmix_prob=0.20,
        hard_pairs=HARD_PAIRS_V3,
        hard_pair_weight=0.08,
        samples=samples,
        batch_size=4,
        workers=0,
        ema_start_epoch=2,
        ema_max_decay=0.994,
        sampler_caps=SAMPLER_CAPS_V3,
        max_domain_shares=MAX_DOMAIN_SHARES_V3,
        max_class_ratio=1.10,
        max_source_share=0.50,
        s_select_version="v3",
        guardrail_thresholds=GUARDRAIL_THRESHOLDS_V3,
        min_bs_support=25,
        calib_domain_weights=CALIB_DOMAIN_WEIGHTS_V3,
        threshold_scope="nonlab_in_domain",
        target_coverage=0.5,
        artifact_kind="fixture",
        device_name="cpu",
        verify_hashes=True,
    )
    export_b = out_b / "model"
    val_b = validate_cnn_gru_export(export_b)
    pred_b = CnnGruPredictor(export_b).predict(probe_img)
    shutil.rmtree(smoke_dir / "_pretrained", ignore_errors=True)

    return {
        "G2_v3_A_cont": {
            "status": res_a["status"],
            "smoke_rows": len(smoke_rows),
            "model_version": val_a["model_version"],
            "smoke_prediction": pred_a.status,
        },
        "G2_v3_B_recipe": {
            "status": res_b["status"],
            "smoke_rows": len(smoke_rows),
            "bg_pool_images": len(smoke_bg_files),
            "pretrained_sha256_verified": PRETRAINED_SHA256,
            "model_version": val_b["model_version"],
            "smoke_prediction": pred_b.status,
        },
    }


def _load_colab_cells_v3() -> Any:
    return _load_local_module("colab_cells_v3", REPORT_DIR / "colab_cells_v3.py")


def update_bundle_inventory(
    *,
    inventory_path: Path = INVENTORY_PATH,
    run_scratch: Path = RUN_SCRATCH,
) -> dict[str, Any]:
    """Upsert bytes, mtime_utc, and sha256 for bundle/drive-staging/smoke while preserving other entries."""
    inv = _ensure_inventory_declared(inventory_path)
    managed_subs: dict[str, str] = {
        "bundle": "Regenerable Colab ZIP bundles, <=50 MiB upload parts, and bundle receipts.",
        "drive-staging": "Regenerable Google Drive upload staging mirror of primary ZIPs and receipts.",
        "smoke": "Regenerable local CPU 2-step smoke training and export verification outputs.",
    }
    managed_prefixes = tuple(
        f".scratch/{RUN_ID}/{sub}/" for sub in managed_subs
    )
    preserved = [
        entry
        for entry in inv.get("files", [])
        if not str(entry.get("path", "")).startswith(managed_prefixes)
    ]
    new_records: list[dict[str, Any]] = []
    for sub, reason in managed_subs.items():
        base = run_scratch / sub
        if not base.exists() or _is_reparse_point(base):
            continue
        for dirpath, dirnames, filenames in os.walk(
            base, topdown=True, followlinks=False
        ):
            cur = Path(dirpath)
            dirnames[:] = [
                d for d in sorted(dirnames) if not _is_reparse_point(cur / d)
            ]
            for fname in sorted(filenames):
                p = cur / fname
                if _is_reparse_point(p):
                    continue
                st = os.lstat(p)
                if not stat.S_ISREG(st.st_mode):
                    continue
                rel_path = (
                    p.relative_to(ROOT).as_posix()
                    if p.resolve().is_relative_to(ROOT.resolve())
                    else p.as_posix()
                )
                new_records.append(
                    {
                        "path": rel_path,
                        "label": "DISPOSABLE",
                        "reason": reason,
                        "size_bytes": st.st_size,
                        "mtime_utc": datetime.fromtimestamp(
                            st.st_mtime, tz=UTC
                        ).isoformat(),
                        "sha256": sha256_file(p),
                    }
                )
    inv["updated_utc"] = datetime.now(UTC).isoformat()
    inv["files"] = preserved + new_records
    _atomic_write_text(inventory_path, json.dumps(inv, indent=2) + "\n")
    return {
        "managed_file_count": len(new_records),
        "total_file_count": len(inv["files"]),
        "managed_bytes": sum(r["size_bytes"] for r in new_records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFESTS_DIR / "train-val-calib-v3.csv",
    )
    parser.add_argument(
        "--new-unseen-holdout",
        type=Path,
        default=MANIFESTS_DIR / "new-unseen-holdout.csv",
    )
    parser.add_argument(
        "--unlocked-index",
        type=Path,
        default=MANIFESTS_DIR / "unlocked-sources-index.csv",
    )
    parser.add_argument(
        "--hash-screen-dir",
        type=Path,
        default=HASH_SCREEN_DIR,
    )
    parser.add_argument(
        "--bg-pool-dir",
        type=Path,
        default=BG_POOL_DIR,
    )
    parser.add_argument(
        "--bg-pool-index",
        type=Path,
        default=MANIFESTS_DIR / "bg-pool-index.csv",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=INIT_CHECKPOINT_SOURCE,
    )
    parser.add_argument(
        "--historical-holdout-zip",
        type=Path,
        default=HISTORICAL_HOLDOUT_ZIP,
    )
    parser.add_argument(
        "--signoff",
        type=Path,
        default=SIGNOFF_PATH,
    )
    parser.add_argument("--smoke-steps", type=int, default=2)
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()

    _ensure_inventory_declared()
    signoff = _validate_signoff(args.signoff)
    split_lock_report = _validate_split_lock_before_packaging(
        args.manifest,
        args.new_unseen_holdout,
        args.hash_screen_dir,
        args.historical_holdout_zip,
        bg_pool_index_csv=args.bg_pool_index,
        signoff=signoff,
        signoff_path=args.signoff,
    )

    unlocked_index = _load_unlocked_index(args.unlocked_index)
    with _ImageResolver(unlocked_index) as resolver:
        data_zip = BUNDLE_DIR / "g2-leaf-v3-data.zip"
        data_zip_info = _write_data_zip(
            args.manifest,
            data_zip,
            resolver,
            bg_pool_dir=args.bg_pool_dir,
            init_checkpoint_src=args.init_checkpoint,
        )
        holdout_zip = BUNDLE_DIR / "g2-leaf-v3-holdout.zip"
        holdout_zip_info = _write_holdout_zip(
            args.new_unseen_holdout,
            holdout_zip,
            resolver,
            historical_holdout_zip=args.historical_holdout_zip,
        )

    parts_info = _split_into_parts([data_zip, holdout_zip], BUNDLE_DIR / "parts")
    reg_info = build_registration(
        data_zip_info=data_zip_info,
        holdout_zip_info=holdout_zip_info,
        parts_info=parts_info,
        signoff=signoff,
    )
    code_info = build_code_bundle(
        manifest_bytes=data_zip_info["manifest_bytes"][MANIFEST_ARCNAME],
        registration_path=reg_info["registration_path"],
    )

    cells_mod = _load_colab_cells_v3()
    nb = cells_mod.build_notebook(
        manifest_parts=parts_info["manifest_parts"],
        code_bundle={
            "name": code_info["name"],
            "bytes": code_info["bytes"],
            "sha256": code_info["sha256"],
        },
    )
    nb_path = REPORT_DIR / "g2-leaf-v3-colab.ipynb"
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
            manifest_path=args.manifest,
            data_zip_path=data_zip,
            steps=args.smoke_steps,
        )
    inv_info = update_bundle_inventory()
    print(
        json.dumps(
            {
                "split_lock": split_lock_report,
                "data_zip": data_zip_info["sha256"],
                "init_checkpoint_sha256": data_zip_info["init_checkpoint_sha256"],
                "bg_pool_count": data_zip_info["bg_pool_count"],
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
