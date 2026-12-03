"""Package locked G2-Leaf v4.1 manifests, bg_pool, ZIPs, 50 MiB parts, registration-v4-1.json, and Drive staging."""

from __future__ import annotations

import argparse
import csv
import hashlib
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
RUN_ID = "g2-leaf-v4-1-20261201"
EXPERIMENT_ID = "G2_v4_1_fresh384"
RUN_SCRATCH = ROOT / ".scratch" / RUN_ID
MANIFESTS_DIR = RUN_SCRATCH / "manifests"
HASH_SCREEN_V6_DIR = RUN_SCRATCH / "hash_screen_v6"
BG_POOL_DIR = ROOT / ".scratch/g2-leaf-v3-20261129/bg_pool"
BUNDLE_DIR = RUN_SCRATCH / "bundle"
DRIVE_STAGING_DIR = RUN_SCRATCH / "drive-staging" / RUN_ID
SMOKE_DIR = RUN_SCRATCH / "smoke"

INVENTORY_PATH = REPORT_DIR / "bundle-inventory.json"
SPLIT_LOCK_REPORT_PATH = REPORT_DIR / "split-lock-v4-1-report.json"
HOLDOUT_LOCK_PATH = REPORT_DIR / "holdout-reference-lock-v4-1.json"
REGISTRATION_PATH = REPORT_DIR / "registration-v4-1.json"

V3_DATA_ZIP = ROOT / ".scratch/g2-leaf-v3-20261129/bundle/g2-leaf-v3-data.zip"
V3_HOLDOUT_ZIP = ROOT / ".scratch/g2-leaf-v3-20261129/bundle/g2-leaf-v3-holdout.zip"
V4_YLCV_HOLDOUT_CSV = ROOT / ".scratch/g2-leaf-v4-20261130/manifests/ylcv-clean-holdout.csv"
V3_HISTORICAL_CLOSURES = (
    ROOT / ".scratch/g2-leaf-v3-20261129/hash_screen_v4/historical-closures.json"
)
V3_PLANTSEG_PRECHECK = (
    ROOT / ".scratch/g2-leaf-v3-20261129/manifests/plantseg_240_precheck.csv"
)
V3_HASH_SCREEN_IMAGES = ROOT / ".scratch/g2-leaf-v3-20261129/hash_screen_v4/images.csv"
SLIF_MANIFEST_CSV = (
    ROOT / "infra/derived/dinov2-next-test-v1/slif-bacterial-photo-intake.csv"
)
TEST_RAR_TAGS_CSV = (
    ROOT / "docs/progress/2026-11-26-g2-leaf-webtest/g2_preds_tagged.csv"
)
TEST_RAR_EXPECTED_SHA256 = (
    "fe86e9ef230ec3842d47d4fc6cb9e757fa50c5a2737365614310f2e40e2086e2"
)

BG_POOL_ARCDIR = "bg_pool"
MANIFEST_ARCNAME = "manifests/train-val-calib-v4-1.csv"
MANIFEST_SHA_KEY = "train_val_calib_v4_1_csv"
MAX_PART_BYTES = 52_428_800  # 50 MiB
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp"})

REQUIRED_V3_HOLDOUTS: tuple[str, ...] = (
    "legacy",
    "external",
    "plantdisease",
    "new_unseen_holdout",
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

SAMPLER_CAPS_V4_1: dict[str, float] = {
    "field": 1.6,
    "greenhouse": 0.45,
    "other": 1.5,
    "controlled": 1.15,
    "negative": 1.05,
}
MAX_DOMAIN_SHARES_V4_1: dict[str, float] = {
    "greenhouse": 0.35,
}
SAMPLER_DOMAIN_SHARES_V4_1: dict[str, float] = {
    "field": 0.58,
    "greenhouse": 0.12,
    "controlled": 0.22,
    "other": 0.08,
}
SOURCE_CAP_TRANSFER_ORDER_V4_1: list[str] = [
    "other",
    "greenhouse",
    "field",
    "controlled",
]
PER_CLASS_CAPS_V4_1: dict[str, dict[str, float]] = {
    "bacterial_spot": {"greenhouse": 1.0},
    "yellow_leaf_curl": {"greenhouse": 1.0},
}
PER_CLASS_MAX_DOMAIN_SHARES_V4_1: dict[str, dict[str, float]] = {
    "bacterial_spot": {"greenhouse": 0.36, "controlled": 0.30},
    "yellow_leaf_curl": {"greenhouse": 0.20},
}
PER_CLASS_MAX_SOURCE_SHARE_V4_1: dict[str, float] = {
    "bacterial_spot": 0.35,
    "septoria_leaf_spot": 0.35,
}
BG_COMPOSITE_PROB_BY_CLASS_V4_1: dict[str, float] = {
    "bacterial_spot": 0.35,
    "yellow_leaf_curl": 0.30,
}
CLASS_DESAT_PROB_V4_1: dict[str, float] = {
    "yellow_leaf_curl": 0.25,
}
GUARDRAIL_THRESHOLDS_V4_1: dict[str, float] = {
    "min_healthy_nonlab_recall": 0.82,
    "min_negative_recall": 0.92,
    "min_bs_nonlab_f1": 0.55,
}
CALIB_DOMAIN_WEIGHTS_V4_1: dict[str, float] = {
    "nonlab": 0.85,
    "controlled": 0.15,
}
HARD_PAIRS_V4_1: tuple[tuple[str, str], ...] = (
    ("late_blight", "early_blight"),
    ("early_blight", "late_blight"),
    ("bacterial_spot", "septoria_leaf_spot"),
    ("septoria_leaf_spot", "bacterial_spot"),
    ("early_blight", "bacterial_spot"),
    ("bacterial_spot", "early_blight"),
    ("septoria_leaf_spot", "early_blight"),
    ("bacterial_spot", "spider_mites"),
)
HARD_PAIR_WEIGHTS_V4_1: tuple[float, ...] = (
    0.12,
    0.12,
    0.10,
    0.10,
    0.08,
    0.08,
    0.10,
    0.08,
)

# Plan Section 2.2: 13 integer Hard Regression Floors (exact slice_id + denominator N + integer threshold).
HARD_REGRESSION_FLOORS_V4_1: list[dict[str, Any]] = [
    {
        "slice_id": "test_rar.tag_L_per_class.spider_mites",
        "locked_class": "spider_mites",
        "n": 34,
        "metric": "tp",
        "min_correct": 29,
        "v4_baseline": 29,
    },
    {
        "slice_id": "test_rar.tag_L_clean_unexposed.per_class.spider_mites",
        "locked_class": "spider_mites",
        "n": 19,
        "metric": "tp",
        "min_correct": 14,
        "v4_baseline": 14,
    },
    {
        "slice_id": "legacy.pv_per_class.spider_mites",
        "locked_class": "spider_mites",
        "n": 75,
        "metric": "tp",
        "min_correct": 73,
        "v4_baseline": 74,
    },
    {
        "slice_id": "test_rar.tag_L_per_class.leaf_mold",
        "locked_class": "leaf_mold",
        "n": 33,
        "metric": "tp",
        "min_correct": 24,
        "v4_baseline": 24,
    },
    {
        "slice_id": "legacy.per_class.leaf_mold",
        "locked_class": "leaf_mold",
        "n": 77,
        "metric": "tp",
        "min_correct": 74,
        "v4_baseline": 75,
    },
    {
        "slice_id": "test_rar.tag_L_per_class.healthy",
        "locked_class": "healthy",
        "n": 20,
        "metric": "tp",
        "min_correct": 19,
        "v4_baseline": 20,
    },
    {
        "slice_id": "external.tom2024_healthy",
        "locked_class": "healthy",
        "n": 77,
        "metric": "tp_and_max_to_ylc",
        "min_correct": 64,
        "max_to_ylc": 5,
        "v4_baseline": 64,
    },
    {
        "slice_id": "plantdisease.per_class.healthy",
        "locked_class": "healthy",
        "n": 119,
        "metric": "tp",
        "min_correct": 101,
        "promotion_min_correct": 105,
        "v4_baseline": 90,
    },
    {
        "slice_id": "uae_unseen.per_class.healthy",
        "locked_class": "healthy",
        "n": 104,
        "metric": "tp",
        "min_correct": 92,
        "v4_baseline": 93,
    },
    {
        "slice_id": "test_rar.tag_L_per_class.late_blight",
        "locked_class": "late_blight",
        "n": 13,
        "metric": "tp",
        "min_correct": 10,
        "v4_baseline": 11,
    },
    {
        "slice_id": "legacy.per_class.late_blight",
        "locked_class": "late_blight",
        "n": 196,
        "metric": "tp",
        "min_correct": 153,
        "v4_baseline": 159,
    },
    {
        "slice_id": "external.per_class.late_blight",
        "locked_class": "late_blight",
        "n": 97,
        "metric": "tp",
        "min_correct": 74,
        "v4_baseline": 74,
    },
    {
        "slice_id": "plantdisease.per_class.late_blight",
        "locked_class": "late_blight",
        "n": 91,
        "metric": "tp",
        "min_correct": 53,
        "stretch_min_correct": 60,
        "v4_baseline": 52,
    },
]

# Plan Section 1.3: Integer Promotion Gates & reverse max_fp ceilings.
PROMOTION_GATES_V4_1: list[dict[str, Any]] = [
    {"slice_id": "legacy.all", "n": 2647, "min_correct": 1919, "min_macro_f1": 0.750},
    {"slice_id": "legacy.field", "n": 1730, "min_correct": 1073},
    {"slice_id": "legacy.neg", "n": 296, "min_correct": 281},
    {"slice_id": "legacy.per_class.yellow_leaf_curl", "n": 309, "min_correct": 161, "stretch_min_correct": 201},
    {"slice_id": "external.all", "n": 460, "min_correct": 336, "min_macro_f1": 0.760},
    {"slice_id": "external.field", "n": 139, "min_correct": 110},
    {"slice_id": "external.taiwan_bs", "n": 110, "min_correct": 50, "stretch_min_correct": 72},
    {"slice_id": "plantdisease.all", "n": 210, "min_correct": 158},
    {"slice_id": "plantdisease.per_class.healthy", "n": 119, "min_correct": 105},
    {"slice_id": "plantdisease.per_class.late_blight", "n": 91, "min_correct": 53, "stretch_min_correct": 60},
    {"slice_id": "test_rar.tag_L", "n": 173, "min_correct": 127, "min_macro_f1": 0.740},
    {"slice_id": "test_rar.tag_L_clean_unexposed", "n": 121, "min_correct": 82},
    {"slice_id": "test_rar.tag_L_per_class.bacterial_spot", "n": 19, "min_correct": 9, "stretch_min_correct": 13},
    {"slice_id": "test_rar.tag_L_per_class.septoria_leaf_spot", "n": 28, "min_correct": 18, "stretch_min_correct": 20},
    {"slice_id": "test_rar.tag_L_per_class.early_blight", "n": 22, "min_correct": 16},
    {"slice_id": "test_rar.tag_L_eb_fp", "n": None, "max_fp": 18},
    {"slice_id": "test_rar.out_of_scope_56.rejected", "n": 56, "min_correct": 48},
    {"slice_id": "test_rar.out_of_scope_56.raw_neg", "n": 56, "min_correct": 28},
    {"slice_id": "uae_unseen.all", "n": 211, "min_correct": 139},
    {"slice_id": "uae_unseen.per_class.bacterial_spot", "n": 96, "min_correct": 44, "stretch_min_correct": 63},
    {"slice_id": "uae_unseen.bs_to_sm", "n": 96, "max_fp": 15},
    {"slice_id": "slif.bacterial_spot", "n": 21, "min_correct": 8, "stretch_min_correct": 14},
    {"slice_id": "ylcv_clean_holdout.all", "n": 15, "min_correct": 11},
]


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha256_lines(items: list[str]) -> str:
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def _is_reparse_point(path: Path) -> bool:
    if path.is_symlink() or path.is_junction():
        return True
    st = os.lstat(path)
    return bool(getattr(st, "st_file_attributes", 0) & 0x400)


def _ensure_inventory_declared(inventory_path: Path = INVENTORY_PATH) -> dict[str, Any]:
    if not inventory_path.is_file():
        raise RuntimeError(
            f"Missing {inventory_path} before writing .scratch/{RUN_ID}/{{bundle,drive-staging,smoke}}/"
        )
    data = json.loads(inventory_path.read_text(encoding="utf-8"))
    rules = data.get("declared_rules") or data.get("path_rules") or data.get("rules")
    if not data.get("rules_declared_before_scratch_writes") or not rules:
        raise RuntimeError(
            f"{inventory_path} must declare lifecycle rules before scratch writes"
        )
    patterns = {str(r.get("pattern", "")) for r in rules}
    for sub in ("bundle", "drive-staging", "smoke"):
        expected = f".scratch/{RUN_ID}/{sub}/**"
        if expected not in patterns:
            raise RuntimeError(
                f"{inventory_path} missing lifecycle rule for {expected}"
            )
    return dict(data)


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


class _ImageResolver:
    """Resolve v4.1 manifest rows to verified image bytes from v3 data ZIP or local disk."""

    def __init__(self, v3_data_zip: Path = V3_DATA_ZIP) -> None:
        self._stack = ExitStack()
        self._zf: ZipFile | None = None
        self._znames: set[str] = set()
        if v3_data_zip.is_file():
            self._zf = self._stack.enter_context(ZipFile(v3_data_zip))
            self._znames = set(self._zf.namelist())

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self._stack.close()

    def read_verified(self, row: dict[str, str]) -> tuple[bytes, str]:
        rel = Path(row["path"]).as_posix()
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise ValueError(f"Unsafe manifest path: {rel!r}")
        expected_sha = (row.get("sha256") or "").strip()
        if not expected_sha:
            raise ValueError(f"Missing sha256 for manifest row: {rel!r}")

        data: bytes | None = None
        if self._zf is not None and rel in self._znames:
            data = self._zf.read(rel)
        if data is None:
            for cand_raw in (row.get("local_path", ""), rel):
                if not cand_raw:
                    continue
                cand = Path(cand_raw)
                resolved = cand if cand.is_absolute() else (ROOT / cand).resolve()
                if resolved.is_file() and not _is_reparse_point(resolved):
                    data = resolved.read_bytes()
                    break
        if data is None:
            raise FileNotFoundError(f"Unable to locate image bytes for {rel!r}")

        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != expected_sha:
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
) -> dict[str, Any]:
    """Bundle train-val-calib-v4-1.csv, all verified images, and 557 bg_pool images."""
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
    if len(bg_files) != 557:
        raise ValueError(f"Expected 557 bg_pool images, found {len(bg_files)}")

    raw_csv = manifest_path.read_bytes()
    reader = csv.DictReader(raw_csv.decode("utf-8").splitlines())
    fieldnames = list(reader.fieldnames or [])
    rows = list(reader)
    if not rows:
        raise ValueError(f"Empty manifest: {manifest_path}")
    for col in ("path", "sha256", "class_id", "split"):
        if col not in fieldnames:
            raise ValueError(f"Manifest {manifest_path} missing column {col}")

    seen_hashes: dict[str, str] = {}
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
            split_counts[row["split"]] += 1

        out_zf.writestr(MANIFEST_ARCNAME, raw_csv)

        bg_root_resolved = bg_pool_dir.resolve()
        for bg_path in bg_files:
            rel_bg = bg_path.resolve().relative_to(bg_root_resolved).as_posix()
            arc_bg = f"{BG_POOL_ARCDIR}/{rel_bg}"
            if arc_bg in seen_hashes:
                raise ValueError(f"Archive path collision with bg_pool: {arc_bg}")
            out_zf.write(bg_path, arc_bg)

    os.replace(tmp_zip, zip_path)
    _check_zip_safe(zip_path)
    return {
        "zip_path": zip_path,
        "bytes": zip_path.stat().st_size,
        "sha256": sha256_file(zip_path),
        "row_count": len(rows),
        "image_count": len(seen_hashes),
        "bg_pool_count": len(bg_files),
        "manifest_bytes": raw_csv,
        "manifest_sha256": hashlib.sha256(raw_csv).hexdigest(),
        "split_counts": {
            "train": int(split_counts["train"]),
            "val_select": int(split_counts["val_select"]),
            "val_calib": int(split_counts["val_calib"]),
        },
    }


def _write_holdout_zip(
    ylcv_holdout_csv: Path,
    zip_path: Path,
    resolver: _ImageResolver,
    *,
    v3_holdout_zip: Path = V3_HOLDOUT_ZIP,
) -> dict[str, Any]:
    """Bundle 4 v3 Colab holdouts + 5th Colab holdout ylcv_clean_holdout (15 images)."""
    if not v3_holdout_zip.is_file():
        raise FileNotFoundError(f"Missing v3 holdout ZIP: {v3_holdout_zip}")
    manifest_hashes: dict[str, str] = {}
    manifest_counts: dict[str, int] = {}
    external_rows: list[dict[str, str]] = []
    image_count = 0

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.with_suffix(".pending")
    with ZipFile(tmp_zip, "w", compression=ZIP_STORED) as out_zf:
        with ZipFile(v3_holdout_zip) as hzf:
            h_names = set(hzf.namelist())
            for ds_name in REQUIRED_V3_HOLDOUTS:
                csv_member = f"{ds_name}/test.csv"
                if csv_member not in h_names:
                    raise FileNotFoundError(
                        f"v3 holdout ZIP missing {csv_member}: {v3_holdout_zip}"
                    )
                raw_csv = hzf.read(csv_member)
                rows = list(csv.DictReader(raw_csv.decode("utf-8").splitlines()))
                assert rows, csv_member
                if ds_name == "external":
                    external_rows = rows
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
                manifest_counts[ds_name] = len(rows)

        with ylcv_holdout_csv.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            fieldnames = list(reader.fieldnames or [])
            rows = list(reader)
        if not rows:
            raise ValueError(f"Empty ylcv_clean_holdout manifest: {ylcv_holdout_csv}")
        if "split" not in fieldnames:
            fieldnames.append("split")
        out_rows: list[dict[str, str]] = []
        seen_rel: set[str] = set()
        for row in rows:
            rel = Path(row["path"]).as_posix()
            img_bytes, actual_sha = resolver.read_verified(row)
            arc_img = f"ylcv_clean_holdout/{rel}"
            if arc_img not in seen_rel:
                out_zf.writestr(arc_img, img_bytes)
                seen_rel.add(arc_img)
                image_count += 1
            out_rows.append({**row, "path": rel, "sha256": actual_sha, "split": "test"})
        buf = StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(out_rows)
        ylcv_csv = buf.getvalue().encode("utf-8")
        ylcv_arc = "ylcv_clean_holdout/test.csv"
        out_zf.writestr(ylcv_arc, ylcv_csv)
        manifest_hashes[ylcv_arc] = hashlib.sha256(ylcv_csv).hexdigest()
        manifest_counts["ylcv_clean_holdout"] = len(out_rows)

    os.replace(tmp_zip, zip_path)
    _check_zip_safe(zip_path)
    return {
        "zip_path": zip_path,
        "bytes": zip_path.stat().st_size,
        "sha256": sha256_file(zip_path),
        "image_count": image_count,
        "manifest_hashes": manifest_hashes,
        "holdout_datasets": [*REQUIRED_V3_HOLDOUTS, "ylcv_clean_holdout"],
        "holdout_counts": manifest_counts,
        "external_rows": external_rows,
    }


def _compute_local_holdouts_and_slices(
    external_rows: list[dict[str, str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute pinned local-only holdouts (slif 21, test_rar 229) and 3 eval slices (136/121/459)."""
    hc = json.loads(V3_HISTORICAL_CLOSURES.read_text(encoding="utf-8"))
    rar_exp_shas: set[str] = set()
    rar_exp_members: set[str] = set()
    for row in hc["sheikh_rar_exclusions"]["excluded_rows"]:
        for m in row.get("rar_matches", []):
            if m.get("rar_byte_sha256"):
                rar_exp_shas.add(str(m["rar_byte_sha256"]))
            if m.get("rar_member"):
                rar_exp_members.add(str(m["rar_member"]).replace("\\", "/"))

    ext_exp_labels: set[str] = set()
    with V3_PLANTSEG_PRECHECK.open("r", encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            for col in ("hash_hits", "sift_hits"):
                raw = r.get(col) or "[]"
                if raw == "[]":
                    continue
                for m in json.loads(raw):
                    corpus = m.get("corpus")
                    lbl = str(m.get("label") or "").replace("\\", "/")
                    if corpus == "rar" and lbl:
                        rar_exp_members.add(lbl)
                    elif corpus == "external" and lbl:
                        ext_exp_labels.add(lbl)

    ext_exp_shas: set[str] = set()
    with V3_HASH_SCREEN_IMAGES.open("r", encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            if r.get("corpus") == "external":
                sf = (r.get("source_file") or "").replace("\\", "/")
                if sf in ext_exp_labels or any(
                    sf.endswith(lbl.split("!")[-1]) for lbl in ext_exp_labels
                ):
                    if r.get("byte_sha256"):
                        ext_exp_shas.add(r["byte_sha256"])
                    if r.get("original_sha256"):
                        ext_exp_shas.add(r["original_sha256"])

    ext_unexp_ids = sorted(
        Path(r["path"]).as_posix()
        for r in external_rows
        if r["sha256"] not in ext_exp_shas
    )
    assert len(ext_unexp_ids) == 459, len(ext_unexp_ids)

    rar_lookup: dict[tuple[str, str], tuple[str, str]] = {}
    with (HASH_SCREEN_V6_DIR / "images.csv").open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        for r in csv.DictReader(stream):
            if r.get("corpus") == "rar":
                mem = (r.get("member") or "").replace("\\", "/")
                rar_lookup[(r["class_id"], Path(mem).name)] = (mem, r["byte_sha256"])

    with SLIF_MANIFEST_CSV.open("r", encoding="utf-8", newline="") as stream:
        slif_rows = list(csv.DictReader(stream))
    slif_ids = sorted(Path(r["path"]).as_posix() for r in slif_rows)
    assert len(slif_ids) == 21, len(slif_ids)

    with TEST_RAR_TAGS_CSV.open("r", encoding="utf-8", newline="") as stream:
        tagged_rows = list(csv.DictReader(stream))
    rar_items: list[dict[str, str]] = []
    for r in tagged_rows:
        mem, sha = rar_lookup[(r["truth"], r["file"])]
        rar_items.append(
            {
                "file": r["file"],
                "class_id": r["truth"],
                "tag": r["tag"],
                "rar_member": mem,
                "byte_sha256": sha,
            }
        )
    assert len(rar_items) == 229, len(rar_items)
    rar_all_ids = sorted(item["rar_member"] for item in rar_items)

    def _is_rar_exposed(item: dict[str, str]) -> bool:
        return (item["byte_sha256"] in rar_exp_shas) or (
            item["rar_member"] in rar_exp_members
        )

    tag_l = [item for item in rar_items if item["tag"] == "L"]
    tag_l_clean = [
        item
        for item in tag_l
        if not (
            (item["class_id"] == "spider_mites" and "Com.G_SpM_FL" in item["file"])
            or item["class_id"] == "healthy"
        )
    ]
    tag_l_unexposed_ids = sorted(
        item["rar_member"] for item in tag_l if not _is_rar_exposed(item)
    )
    tag_l_clean_unexposed_ids = sorted(
        item["rar_member"] for item in tag_l_clean if not _is_rar_exposed(item)
    )
    assert len(tag_l_unexposed_ids) == 136, len(tag_l_unexposed_ids)
    assert len(tag_l_clean_unexposed_ids) == 121, len(tag_l_clean_unexposed_ids)

    local_only_holdouts = {
        "slif": {
            "count": len(slif_ids),
            "manifest_relpath": SLIF_MANIFEST_CSV.relative_to(ROOT).as_posix(),
            "manifest_sha256": sha256_file(SLIF_MANIFEST_CSV),
            "ids_sha256": sha256_lines(slif_ids),
            "ids": slif_ids,
        },
        "test_rar": {
            "count": len(rar_all_ids),
            "archive_sha256": TEST_RAR_EXPECTED_SHA256,
            "tags_csv_relpath": TEST_RAR_TAGS_CSV.relative_to(ROOT).as_posix(),
            "tags_csv_sha256": sha256_file(TEST_RAR_TAGS_CSV),
            "ids_sha256": sha256_lines(rar_all_ids),
            "ids": rar_all_ids,
        },
    }
    registered_eval_slices = {
        "tag_L_unexposed": {
            "parent_holdout": "test_rar",
            "count": len(tag_l_unexposed_ids),
            "ids_sha256": sha256_lines(tag_l_unexposed_ids),
            "ids": tag_l_unexposed_ids,
        },
        "tag_L_clean_unexposed": {
            "parent_holdout": "test_rar",
            "count": len(tag_l_clean_unexposed_ids),
            "ids_sha256": sha256_lines(tag_l_clean_unexposed_ids),
            "ids": tag_l_clean_unexposed_ids,
        },
        "external_unexposed": {
            "parent_holdout": "external",
            "count": len(ext_unexp_ids),
            "ids_sha256": sha256_lines(ext_unexp_ids),
            "ids": ext_unexp_ids,
        },
    }
    return local_only_holdouts, registered_eval_slices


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


def _v4_1_fresh384_experiment_config(split_lock: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "convnext_tiny_axial_bigru_v4_1_fresh384",
        "model_version": "g2-leaf-v4-1-20261201-fresh384",
        "architecture": "convnext_tiny",
        "use_gru_head": True,
        "license": "MIT",
        "proj_dim": 512,
        "hidden_dim": 256,
        "pretrained_source": "convnext_tiny_22k_1k_384",
        "pretrained_url": PRETRAINED_URL,
        "pretrained_sha256": PRETRAINED_SHA256,
        "input_size": 384,
        "epochs": 30,
        "stage1_epochs": 2,
        "cooldown_epochs": 6,
        "pilot_epochs": 3,
        "samples_per_epoch": 5760,
        "batch_size": 32,
        "grad_accum": 1,
        "steps_per_epoch": 180,
        "total_steps": 5400,
        "head_peak_lr": 0.0006,
        "head_main_lr": 0.00025,
        "backbone_lrs": {"stage4": 4e-05, "stage3": 1.6e-05, "stage2": 6e-06},
        "weight_decay": 0.05,
        "stochastic_depth": 0.2,
        "freeze_bn_eval": False,
        "ema_start_epoch": 4,
        "ema_max_decay": 0.994,
        "mixstyle": True,
        "mixstyle_p": 0.35,
        "mixstyle_alpha": 0.12,
        "mixstyle_cross_domain": True,
        "aug_profile": "v3_field",
        "bg_pool_relpath": BG_POOL_ARCDIR,
        "bg_composite_prob": 0.18,
        "bg_composite_prob_by_class": dict(BG_COMPOSITE_PROB_BY_CLASS_V4_1),
        "class_desat_prob": dict(CLASS_DESAT_PROB_V4_1),
        "cutmix_prob": 0.10,
        "label_smoothing": 0.04,
        "cooldown_label_smoothing": 0.01,
        "sampler_caps": dict(SAMPLER_CAPS_V4_1),
        "max_domain_shares": dict(MAX_DOMAIN_SHARES_V4_1),
        "max_class_ratio": 1.05,
        "max_source_share": 0.45,
        "sampler_domain_shares": dict(SAMPLER_DOMAIN_SHARES_V4_1),
        "source_cap_transfer_order": list(SOURCE_CAP_TRANSFER_ORDER_V4_1),
        "per_class_caps": {k: dict(v) for k, v in PER_CLASS_CAPS_V4_1.items()},
        "per_class_max_domain_shares": {
            k: dict(v) for k, v in PER_CLASS_MAX_DOMAIN_SHARES_V4_1.items()
        },
        "per_class_max_source_share": dict(PER_CLASS_MAX_SOURCE_SHARE_V4_1),
        "hard_pairs": [list(pair) for pair in HARD_PAIRS_V4_1],
        "hard_pair_reduction": "batch_mean",
        "hard_pair_weight": 0.0,
        "hard_pair_weights": list(HARD_PAIR_WEIGHTS_V4_1),
        "s_select_version": "v3",
        "min_bs_support": int(split_lock["min_bs_support"]),
        "select_cooldown_only": True,
        "guardrail_thresholds": dict(GUARDRAIL_THRESHOLDS_V4_1),
        "eb_guardrail_mode": "log_only",
        "calib_domain_weights": dict(CALIB_DOMAIN_WEIGHTS_V4_1),
        "threshold_scope": "nonlab_in_domain",
        "target_coverage": 0.80,
        "min_neg_rejection": 0.96,
        "verify_hashes": True,
        "manifest_relpath": MANIFEST_ARCNAME,
        "manifest_sha256_key": MANIFEST_SHA_KEY,
    }


def build_registration(
    *,
    data_zip_info: dict[str, Any],
    holdout_zip_info: dict[str, Any],
    parts_info: dict[str, Any],
    split_lock_path: Path = SPLIT_LOCK_REPORT_PATH,
    holdout_lock_path: Path = HOLDOUT_LOCK_PATH,
    out_path: Path = REGISTRATION_PATH,
) -> dict[str, Any]:
    """Write locked registration-v4-1.json and verify _resolve_registration_experiment."""
    split_lock = json.loads(split_lock_path.read_text(encoding="utf-8"))
    holdout_lock = json.loads(holdout_lock_path.read_text(encoding="utf-8"))
    assert split_lock.get("passed") is True, "split-lock-v4-1-report.json did not pass"
    assert int(split_lock["total_rows"]) == int(data_zip_info["row_count"])
    assert dict(split_lock["split_counts"]) == dict(data_zip_info["split_counts"])
    assert int(holdout_lock["total_items"]) == 3793

    local_only_holdouts, registered_eval_slices = _compute_local_holdouts_and_slices(
        holdout_zip_info["external_rows"]
    )
    inputs_sha256: dict[str, str] = {
        MANIFEST_SHA_KEY: data_zip_info["manifest_sha256"],
        "split_lock_v4_1_report_json": sha256_file(split_lock_path),
        "holdout_reference_lock_v4_1_json": sha256_file(holdout_lock_path),
        "g2_leaf_v4_1_data_zip": data_zip_info["sha256"],
        "g2_leaf_v4_1_holdout_zip": holdout_zip_info["sha256"],
        "manifest_parts_json": parts_info["manifest_parts_sha256"],
    }
    for ds_name in holdout_zip_info["holdout_datasets"]:
        arc = f"{ds_name}/test.csv"
        inputs_sha256[f"{ds_name}_test_csv"] = holdout_zip_info["manifest_hashes"][arc]
    inputs_sha256["slif_manifest_csv"] = local_only_holdouts["slif"]["manifest_sha256"]
    inputs_sha256["test_rar_archive"] = local_only_holdouts["test_rar"]["archive_sha256"]
    inputs_sha256["test_rar_tags_csv"] = local_only_holdouts["test_rar"]["tags_csv_sha256"]

    registration = {
        "schema_version": 4,
        "run_id": RUN_ID,
        "run_mode": "v4-1-fresh384",
        "selected_mode": str(split_lock["selected_mode"]),
        "val_select_mode": str(split_lock["val_select_mode"]),
        "promotion_eligible": bool(split_lock["promotion_eligible"]),
        "min_bs_support": int(split_lock["min_bs_support"]),
        "license_scope": "group_b_academic",
        "classes": list(CLASSES),
        "total_rows": int(split_lock["total_rows"]),
        "counts": dict(data_zip_info["split_counts"]),
        "val_calib_counts": dict(split_lock["val_calib_counts"]),
        "mode_gate": dict(split_lock["mode_gate"]),
        "bg_pool_count": int(data_zip_info["bg_pool_count"]),
        "target_coverage": 0.80,
        "min_neg_rejection": 0.96,
        "protected_holdout_total": int(holdout_lock["total_items"]),
        "holdout_datasets": list(holdout_zip_info["holdout_datasets"]),
        "holdout_counts": dict(holdout_zip_info["holdout_counts"]),
        "local_only_holdout_datasets": local_only_holdouts,
        "registered_eval_slices": registered_eval_slices,
        "hard_regression_floors": HARD_REGRESSION_FLOORS_V4_1,
        "promotion_gates": PROMOTION_GATES_V4_1,
        "experiments": {
            EXPERIMENT_ID: _v4_1_fresh384_experiment_config(split_lock),
        },
        "inputs_sha256": inputs_sha256,
    }
    _atomic_write_text(out_path, json.dumps(registration, indent=2) + "\n")

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from ai.cnn_gru_train import _resolve_registration_experiment

    resolved = _resolve_registration_experiment(out_path, EXPERIMENT_ID)
    assert len(str(resolved["model_version"])) <= 64, resolved["model_version"]
    return {
        "registration_path": out_path,
        "registration_sha256": sha256_file(out_path),
        "resolved_model_version": str(resolved["model_version"]),
        "registration": registration,
    }


def build_code_bundle(
    *,
    data_zip_info: dict[str, Any],
    holdout_zip_info: dict[str, Any],
    registration_path: Path = REGISTRATION_PATH,
    bundle_dir: Path = BUNDLE_DIR,
    inventory_path: Path = INVENTORY_PATH,
) -> dict[str, Any]:
    """Package BASE_AI_FILES + CNN_GRU_AI_FILES + registration-v4-1.json + bundle-hashes.json."""
    _ensure_inventory_declared(inventory_path)
    missing = [
        rel for rel in (*BASE_AI_FILES, *CNN_GRU_AI_FILES) if not (ROOT / rel).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing required ai files: {missing}")
    assert registration_path.is_file()

    file_entries: list[tuple[Path, str]] = [
        *((ROOT / rel, rel) for rel in (*BASE_AI_FILES, *CNN_GRU_AI_FILES)),
        (registration_path, "registration-v4-1.json"),
    ]
    files_sha256 = {arcname: sha256_file(src) for src, arcname in file_entries}
    files_sha256[MANIFEST_ARCNAME] = str(data_zip_info["manifest_sha256"])

    bundle_dir.mkdir(parents=True, exist_ok=True)
    hashes_path = bundle_dir / "bundle-hashes.json"
    bundle_hashes: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).isoformat(),
        "files_sha256": files_sha256,
        "data_zip": {
            "name": Path(data_zip_info["zip_path"]).name,
            "bytes": int(data_zip_info["bytes"]),
            "sha256": str(data_zip_info["sha256"]),
        },
        "holdout_zip": {
            "name": Path(holdout_zip_info["zip_path"]).name,
            "bytes": int(holdout_zip_info["bytes"]),
            "sha256": str(holdout_zip_info["sha256"]),
        },
    }
    _atomic_write_text(hashes_path, json.dumps(bundle_hashes, indent=2) + "\n")

    zip_path = bundle_dir / "g2-leaf-v4-1-code.zip"
    tmp_z = zip_path.with_suffix(".pending")
    with ZipFile(tmp_z, "w", compression=ZIP_DEFLATED) as zf:
        for src, arcname in file_entries:
            assert not _is_reparse_point(src), src
            zf.write(src, arcname)
        zf.writestr(MANIFEST_ARCNAME, data_zip_info["manifest_bytes"])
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
    return {"zip_path": zip_path, "hashes_path": hashes_path, **code_spec}


def stage_drive_dir(
    files_to_stage: list[Path],
    *,
    staging_dir: Path = DRIVE_STAGING_DIR,
    inventory_path: Path = INVENTORY_PATH,
) -> list[dict[str, Any]]:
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


def package_all(
    *,
    manifest_path: Path = MANIFESTS_DIR / "train-val-calib-v4-1.csv",
    ylcv_holdout_csv: Path = V4_YLCV_HOLDOUT_CSV,
    bundle_dir: Path = BUNDLE_DIR,
    staging_dir: Path = DRIVE_STAGING_DIR,
    registration_path: Path = REGISTRATION_PATH,
    inventory_path: Path = INVENTORY_PATH,
) -> dict[str, Any]:
    _ensure_inventory_declared(inventory_path)
    bundle_dir.mkdir(parents=True, exist_ok=True)
    data_zip = bundle_dir / "g2-leaf-v4-1-data.zip"
    holdout_zip = bundle_dir / "g2-leaf-v4-1-holdout.zip"
    with _ImageResolver() as resolver:
        data_info = _write_data_zip(manifest_path, data_zip, resolver)
        holdout_info = _write_holdout_zip(ylcv_holdout_csv, holdout_zip, resolver)
    parts_info = _split_into_parts([data_zip, holdout_zip], bundle_dir)
    reg_info = build_registration(
        data_zip_info=data_info,
        holdout_zip_info=holdout_info,
        parts_info=parts_info,
        out_path=registration_path,
    )
    code_info = build_code_bundle(
        data_zip_info=data_info,
        holdout_zip_info=holdout_info,
        registration_path=registration_path,
        bundle_dir=bundle_dir,
        inventory_path=inventory_path,
    )
    to_stage = [
        data_zip,
        holdout_zip,
        code_info["zip_path"],
        parts_info["manifest_parts_path"],
        code_info["hashes_path"],
    ]
    staged = stage_drive_dir(
        to_stage, staging_dir=staging_dir, inventory_path=inventory_path
    )
    return {
        "data_zip": {k: v for k, v in data_info.items() if k != "manifest_bytes"},
        "holdout_zip": {k: v for k, v in holdout_info.items() if k != "external_rows"},
        "code_zip": {k: str(v) if isinstance(v, Path) else v for k, v in code_info.items()},
        "registration_sha256": reg_info["registration_sha256"],
        "resolved_model_version": reg_info["resolved_model_version"],
        "staged": staged,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFESTS_DIR / "train-val-calib-v4-1.csv")
    args = parser.parse_args(argv)
    summary = package_all(manifest_path=args.manifest)
    print(
        json.dumps(
            {
                "run_id": RUN_ID,
                "experiment_id": EXPERIMENT_ID,
                "resolved_model_version": summary["resolved_model_version"],
                "registration_sha256": summary["registration_sha256"],
                "data_zip_bytes": summary["data_zip"]["bytes"],
                "data_zip_sha256": summary["data_zip"]["sha256"],
                "holdout_zip_bytes": summary["holdout_zip"]["bytes"],
                "holdout_zip_sha256": summary["holdout_zip"]["sha256"],
                "code_zip_bytes": summary["code_zip"]["bytes"],
                "code_zip_sha256": summary["code_zip"]["sha256"],
                "staged_count": len(summary["staged"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
