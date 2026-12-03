"""Verify v4.1 base archive and build/stage the lightweight G2-Leaf v4.2 Option (c) overlay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[3]
REPORT_DIR = Path(__file__).resolve().parent
RUN_ID = "g2-leaf-v4-2-20261203"
BASE_DATA_RUN_ID = "g2-leaf-v4-1-20261201"
BASE_DATA_ZIP_DEFAULT = (
    ROOT
    / ".scratch"
    / BASE_DATA_RUN_ID
    / "drive-staging"
    / BASE_DATA_RUN_ID
    / "g2-leaf-v4-1-data.zip"
)
BASE_DATA_DRIVE_RELPATH = f"TomatoAI/{BASE_DATA_RUN_ID}/g2-leaf-v4-1-data.zip"
BASE_DATA_EXPECTED_BYTES = 7_292_633_683
BASE_DATA_EXPECTED_SHA256 = (
    "5aee9a1f7db636837b18a0f34d672a335d2696605ecc3c17e2b5f8afe5181d6b"
)

REGISTRATION_PATH = REPORT_DIR / "registration-v4-2.json"
INVENTORY_PATH = REPORT_DIR / "scratch-inventory-v4-2.json"
RUN_SCRATCH = ROOT / ".scratch" / RUN_ID
MANIFESTS_DIR = RUN_SCRATCH / "manifests"
BUNDLE_DIR = RUN_SCRATCH / "bundle"
DRIVE_STAGING_DIR = RUN_SCRATCH / "drive-staging" / RUN_ID
OVERLAY_ZIP_NAME = "g2-leaf-v4-2-overlay.zip"

EXPERIMENTS = ("G2_v4_2_ctrl_v4base", "G2_v4_2_treat_bs_loss")
MANIFEST_FILES = (
    ("train-val-calib-v4-2.csv", "train_val_calib_v4_2_csv"),
    ("oos-stress-inat-spots.csv", "oos_stress_inat_spots_csv"),
    ("eval-fresh-v4-2-supp.csv", "eval_fresh_v4_2_supp_csv"),
)
EXPECTED_TVC_ROWS = 17_743
EXPECTED_OOS_ROWS = 55
EXPECTED_BG_POOL_FILES = 557
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp"})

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


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
            f"Missing {inventory_path} before writing .scratch/{RUN_ID}/{{bundle,drive-staging}}/"
        )
    data = json.loads(inventory_path.read_text(encoding="utf-8"))
    rules = data.get("rules") or data.get("declared_rules") or data.get("path_rules")
    if not rules:
        raise RuntimeError(f"{inventory_path} must declare lifecycle rules before scratch writes")
    patterns = {str(r.get("pattern", "")) for r in rules}
    for sub in ("bundle", "drive-staging"):
        expected = f".scratch/{RUN_ID}/{sub}/**"
        if expected not in patterns:
            raise RuntimeError(f"{inventory_path} missing lifecycle rule for {expected}")
    return dict(data)


def _check_zip_safe(archive: Path) -> None:
    with ZipFile(archive) as zf:
        entries = zf.infolist()
        if len(entries) != len({e.filename for e in entries}):
            raise ValueError(f"Duplicate ZIP entries in {archive.name}")
        for entry in entries:
            name = entry.filename
            if stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f"Symlink entry disallowed in ZIP: {name!r}")
            parts = Path(name).parts
            if name.startswith(("/", "\\")) or ".." in parts or ":" in name:
                raise ValueError(f"Unsafe ZIP member path: {name!r}")


def _read_manifest_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or _is_reparse_point(path):
        raise FileNotFoundError(f"Missing manifest: {path}")
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    for col in ("path", "sha256"):
        if col not in fieldnames:
            raise ValueError(f"Manifest {path} missing column {col!r}")
    return rows


def _verify_base_data_zip(
    base_data_zip: Path,
    manifests_dir: Path,
    *,
    verify_base_zip_sha: bool,
    verify_member_hashes: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not base_data_zip.is_file() or _is_reparse_point(base_data_zip):
        raise FileNotFoundError(f"Missing base data ZIP: {base_data_zip}")
    _check_zip_safe(base_data_zip)

    base_bytes = base_data_zip.stat().st_size
    base_sha256 = sha256_file(base_data_zip)
    if verify_base_zip_sha:
        if base_bytes != BASE_DATA_EXPECTED_BYTES:
            raise ValueError(
                f"Base ZIP size mismatch: expected {BASE_DATA_EXPECTED_BYTES}, got {base_bytes}"
            )
        if base_sha256 != BASE_DATA_EXPECTED_SHA256:
            raise ValueError(
                f"Base ZIP SHA-256 mismatch: expected {BASE_DATA_EXPECTED_SHA256}, got {base_sha256}"
            )

    tvc_rows = _read_manifest_rows(manifests_dir / "train-val-calib-v4-2.csv")
    oos_rows = _read_manifest_rows(manifests_dir / "oos-stress-inat-spots.csv")
    if verify_base_zip_sha:
        if len(tvc_rows) != EXPECTED_TVC_ROWS:
            raise ValueError(f"Expected {EXPECTED_TVC_ROWS} train-val-calib rows, got {len(tvc_rows)}")
        if len(oos_rows) != EXPECTED_OOS_ROWS:
            raise ValueError(f"Expected {EXPECTED_OOS_ROWS} oos-stress rows, got {len(oos_rows)}")

    with ZipFile(base_data_zip) as zf:
        member_names = set(zf.namelist())
        bg_members = [
            name
            for name in member_names
            if name.startswith("bg_pool/")
            and not name.endswith("/")
            and Path(name).suffix.lower() in IMAGE_EXTS
        ]
        if verify_base_zip_sha:
            if len(bg_members) != EXPECTED_BG_POOL_FILES:
                raise ValueError(
                    f"Expected {EXPECTED_BG_POOL_FILES} bg_pool images in base ZIP, got {len(bg_members)}"
                )
        elif not bg_members:
            raise ValueError(f"Base data ZIP missing bg_pool/ images: {base_data_zip}")

        verified_shas: dict[str, str] = {}
        seen_rels: set[str] = set()
        for label, rows in (("train-val-calib-v4-2.csv", tvc_rows), ("oos-stress-inat-spots.csv", oos_rows)):
            for row in rows:
                rel = Path(row["path"]).as_posix()
                if rel.startswith("/") or ".." in Path(rel).parts:
                    raise ValueError(f"Unsafe manifest path in {label}: {rel!r}")
                if rel not in member_names:
                    raise FileNotFoundError(f"Missing member {rel!r} from {label} in {base_data_zip}")
                seen_rels.add(rel)
                if verify_member_hashes:
                    expected_sha = (row.get("sha256") or "").strip().lower()
                    if not expected_sha:
                        raise ValueError(f"Missing sha256 for {rel!r} in {label}")
                    actual_sha = verified_shas.get(rel)
                    if actual_sha is None:
                        actual_sha = hashlib.sha256(zf.read(rel)).hexdigest()
                        verified_shas[rel] = actual_sha
                    if actual_sha != expected_sha:
                        raise ValueError(
                            f"Member SHA-256 mismatch for {rel!r} ({label}): "
                            f"expected {expected_sha}, got {actual_sha}"
                        )

    base_spec = {
        "name": base_data_zip.name,
        "drive_relpath": BASE_DATA_DRIVE_RELPATH,
        "bytes": base_bytes,
        "sha256": base_sha256,
    }
    counts = {
        "train_val_calib_rows": len(tvc_rows),
        "oos_stress_rows": len(oos_rows),
        "bg_pool_files": len(bg_members),
        "unique_manifest_members": len(seen_rels),
        "member_hashes_verified": bool(verify_member_hashes),
    }
    return base_spec, counts


def _verify_registration(
    registration_path: Path,
    manifests_dir: Path,
    base_sha256: str,
    *,
    verify_inputs_sha256: bool,
) -> dict[str, str]:
    if not registration_path.is_file() or _is_reparse_point(registration_path):
        raise FileNotFoundError(f"Missing registration: {registration_path}")
    reg = json.loads(registration_path.read_text(encoding="utf-8"))
    if verify_inputs_sha256:
        inputs_sha = reg.get("inputs_sha256") or {}
        for filename, key in MANIFEST_FILES:
            actual = sha256_file(manifests_dir / filename)
            expected = inputs_sha.get(key)
            if actual != expected:
                raise ValueError(
                    f"Manifest SHA-256 mismatch for {filename}: expected {expected}, got {actual}"
                )
        if inputs_sha.get("g2_leaf_v4_1_data_zip") != base_sha256:
            raise ValueError("registration inputs_sha256.g2_leaf_v4_1_data_zip mismatch")

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from ai.cnn_gru_train import _resolve_registration_experiment

    resolved_versions: dict[str, str] = {}
    for exp_id in EXPERIMENTS:
        resolved = _resolve_registration_experiment(registration_path, exp_id)
        mv = str(resolved["model_version"])
        if not mv or len(mv) > 64:
            raise ValueError(f"Invalid resolved model_version for {exp_id}: {mv!r}")
        resolved_versions[exp_id] = mv
    return resolved_versions


def _stage_files(files_to_stage: list[Path], staging_dir: Path) -> list[dict[str, Any]]:
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged: list[dict[str, Any]] = []
    for src in files_to_stage:
        dst = staging_dir / src.name
        tmp = dst.with_name(dst.name + ".pending")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        src_sha = sha256_file(src)
        dst_sha = sha256_file(dst)
        if src_sha != dst_sha:
            raise RuntimeError(f"Staging SHA-256 mismatch for {dst}")
        staged.append({"name": dst.name, "bytes": dst.stat().st_size, "sha256": dst_sha})
    return staged


def package_overlay(
    *,
    base_data_zip: Path = BASE_DATA_ZIP_DEFAULT,
    registration_path: Path = REGISTRATION_PATH,
    manifests_dir: Path = MANIFESTS_DIR,
    bundle_dir: Path = BUNDLE_DIR,
    staging_dir: Path = DRIVE_STAGING_DIR,
    inventory_path: Path = INVENTORY_PATH,
    verify_base_zip_sha: bool = True,
    verify_member_hashes: bool = True,
) -> dict[str, Any]:
    """Verify base v4.1 archive and package/stage the lightweight v4.2 overlay bundle."""
    _ensure_inventory_declared(inventory_path)
    base_spec, verified_counts = _verify_base_data_zip(
        base_data_zip,
        manifests_dir,
        verify_base_zip_sha=verify_base_zip_sha,
        verify_member_hashes=verify_member_hashes,
    )
    resolved_versions = _verify_registration(
        registration_path,
        manifests_dir,
        str(base_spec["sha256"]),
        verify_inputs_sha256=verify_base_zip_sha,
    )

    missing_ai = [
        rel for rel in (*BASE_AI_FILES, *CNN_GRU_AI_FILES) if not (ROOT / rel).is_file()
    ]
    if missing_ai:
        raise FileNotFoundError(f"Missing required ai files: {missing_ai}")

    file_entries: list[tuple[Path, str]] = [
        *((ROOT / rel, rel) for rel in (*BASE_AI_FILES, *CNN_GRU_AI_FILES)),
        (registration_path, "registration-v4-2.json"),
        *((manifests_dir / fn, f"manifests/{fn}") for fn, _ in MANIFEST_FILES),
    ]
    for src, _ in file_entries:
        if not src.is_file() or _is_reparse_point(src):
            raise FileNotFoundError(f"Missing or unsafe bundle input: {src}")

    files_sha256 = {arcname: sha256_file(src) for src, arcname in file_entries}
    bundle_dir.mkdir(parents=True, exist_ok=True)
    hashes_path = bundle_dir / "bundle-hashes.json"
    bundle_hashes: dict[str, Any] = {
        "schema_version": 1,
        "run_id": RUN_ID,
        "generated_utc": datetime.now(UTC).isoformat(),
        "files_sha256": files_sha256,
        "base_data_zip": base_spec,
        "verified_member_counts": verified_counts,
    }
    _atomic_write_text(hashes_path, json.dumps(bundle_hashes, indent=2) + "\n")

    zip_path = bundle_dir / OVERLAY_ZIP_NAME
    tmp_zip = zip_path.with_name(zip_path.name + ".pending")
    with ZipFile(tmp_zip, "w", compression=ZIP_DEFLATED) as zf:
        for src, arcname in file_entries:
            zf.write(src, arcname)
        zf.write(hashes_path, "bundle-hashes.json")
    os.replace(tmp_zip, zip_path)
    _check_zip_safe(zip_path)

    overlay_spec = {
        "name": zip_path.name,
        "bytes": zip_path.stat().st_size,
        "sha256": sha256_file(zip_path),
    }
    bundle_hashes["overlay_zip"] = overlay_spec
    _atomic_write_text(hashes_path, json.dumps(bundle_hashes, indent=2) + "\n")

    staged = _stage_files([zip_path, hashes_path], staging_dir)
    return {
        "run_id": RUN_ID,
        "overlay_zip": overlay_spec,
        "base_data_zip": base_spec,
        "bundle_hashes_path": str(hashes_path),
        "verified_member_counts": verified_counts,
        "resolved_model_versions": resolved_versions,
        "staged": staged,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-data-zip", type=Path, default=BASE_DATA_ZIP_DEFAULT)
    parser.add_argument("--registration", type=Path, default=REGISTRATION_PATH)
    parser.add_argument("--manifests-dir", type=Path, default=MANIFESTS_DIR)
    parser.add_argument("--bundle-dir", type=Path, default=BUNDLE_DIR)
    parser.add_argument("--staging-dir", type=Path, default=DRIVE_STAGING_DIR)
    parser.add_argument("--inventory", type=Path, default=INVENTORY_PATH)
    parser.add_argument("--skip-base-zip-sha", action="store_true")
    parser.add_argument("--skip-member-hashes", action="store_true")
    args = parser.parse_args(argv)
    summary = package_overlay(
        base_data_zip=args.base_data_zip,
        registration_path=args.registration,
        manifests_dir=args.manifests_dir,
        bundle_dir=args.bundle_dir,
        staging_dir=args.staging_dir,
        inventory_path=args.inventory,
        verify_base_zip_sha=not args.skip_base_zip_sha,
        verify_member_hashes=not args.skip_member_hashes,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
