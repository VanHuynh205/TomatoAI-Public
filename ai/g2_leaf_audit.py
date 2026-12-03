"""Run the pinned, local 28 November G2 leaf image audit, without extracting images."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
from collections.abc import Iterable
from dataclasses import replace
from io import StringIO
from pathlib import Path, PurePosixPath
from typing import BinaryIO, cast
from zipfile import ZipFile

from ai.g2_leaf_screen import (
    IMAGE_SUFFIXES,
    ImageRow,
    regular_path,
    run_hash_screen,
    safe_member,
    tar_images,
    validate_zip,
)

ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "docs/verification/2026-11-28-g2-screen-inventory.json"
OUT = ROOT / ".scratch/g2-leaf-audit-20261128"
MAX_METADATA_BYTES = 8 * 1024 * 1024
CLASSES = frozenset(("bacterial_spot", "early_blight", "late_blight", "leaf_mold", "septoria_leaf_spot", "spider_mites", "yellow_leaf_curl", "healthy", "not_tomato_leaf"))
RAR_LABELS = {name: name for name in CLASSES - {"not_tomato_leaf", "yellow_leaf_curl"}} | {"yellow_leaf_curl_virus": "yellow_leaf_curl"}
RACHIN_LABELS = {"Bacteiral Spot": "bacterial_spot", "Early Blight": "early_blight", "Late Blight": "late_blight", "Healthy": "healthy", "Curl": "yellow_leaf_curl"}
SHEIKH_LABELS = {"Bushy Stunt Leaf": ("Bushy Stunt Virus", ""), "Early Blight Leaf": ("Early Blight Leaf", "early_blight"), "Healthy Leaf": ("Healthy Leaf", "healthy"), "Late Blight Leaf": ("Late Blight leaf", "late_blight"), "Leaf Curl Leaf": ("Leaf Curl Virus", "")}


def _image_member(name: str) -> bool:
    return safe_member(name).suffix.lower() in IMAGE_SUFFIXES


def _file_sha(path: Path) -> str:
    regular_path(path)
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _csv(data: str) -> list[dict[str, str]]:
    reader = csv.DictReader(StringIO(data, newline=""), strict=True)
    keys = reader.fieldnames or []
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("invalid CSV header")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("malformed CSV row")
    return rows


def _read_csv(path: Path, max_bytes: int = MAX_METADATA_BYTES) -> list[dict[str, str]]:
    regular_path(path)
    if path.stat().st_size > max_bytes:
        raise ValueError(f"manifest size limit: {path.name}")
    return _csv(path.read_text(encoding="utf-8-sig"))


def _member_content(archive: ZipFile, name: str) -> bytes:
    if archive.getinfo(name).file_size > MAX_METADATA_BYTES:
        raise ValueError(f"metadata member size limit: {name}")
    return archive.read(name)


def _paths() -> tuple[dict[str, Path], dict[str, str]]:
    regular_path(INVENTORY)
    entries = json.loads(INVENTORY.read_text(encoding="utf-8"))["inputs"]
    paths, pins = {}, {}
    for entry in entries:
        display_path, role, expected = (entry[k] for k in ("path", "role", "sha256"))
        if role in paths or display_path in pins:
            raise ValueError("duplicate input pin")
        path = (Path(display_path) if display_path == "C:/Users/admin/Downloads/test.rar" else ROOT / safe_member(display_path))
        if _file_sha(path) != expected:
            raise ValueError(f"input pin mismatch: {display_path}")
        paths[role], pins[display_path] = path, expected
    return paths, pins


def _make_rows(rows: Iterable[dict[str, str]], corpus: str, container: Path, prefix: str, manifest: str) -> list[ImageRow]:
    result = []
    for i, row in enumerate(rows, 2):
        safe_member(row["path"])
        if row["class_id"] not in CLASSES or not row["group"]:
            raise ValueError(f"unregistered class/group in {manifest}:{i}")
        result.append(ImageRow(
            corpus, container, prefix + row["path"], row["split"] if corpus == "g2_dev" else corpus,
            row["source"], row["class_id"], row["group"], row["sha256"], row.get("original_sha256", ""),
            row.get("normalized_sha256", ""), row.get("split_block", ""), row.get("source_file", ""),
            row.get("source_id", ""), row.get("source_label", ""), row.get("domain", ""), f"{manifest}:{i}",
            "historical_rights_not_reapproved", "historical_comparison_only",
        ))
    return result


def _names(path: Path, prefix: str = "") -> set[str]:
    with ZipFile(path) as archive:
        validate_zip(archive)
        return {n for n in archive.namelist() if n.startswith(prefix) and _image_member(n)}


def _historical(paths: dict[str, Path]) -> list[ImageRow]:
    base, additions = (paths[k] for k in ("historical_train_val", "historical_additions"))
    base_members, add_members = _names(base, "data/images/"), _names(additions, "data/images/")
    if base_members & add_members:
        raise ValueError("base and addition archives share members")
    manifest = paths["locked_historical_dev_manifest"]
    dev = _make_rows(_read_csv(manifest), "g2_dev", base, "data/", manifest.relative_to(ROOT).as_posix())
    if len(dev) != 9711 or len({r.member for r in dev}) != len(dev) or {r.member for r in dev} != base_members | add_members:
        raise ValueError("dev manifest vs member inventory mismatch")
    result = [replace(row, container=additions) if row.member in add_members else row for row in dev]
    for label, key, expected in (("legacy", "historical_holdout", 2647), ("external", "historical_holdout", 460), ("slif", "historical_slif", 21)):
        path = paths[key]
        member = f"{label}/test.csv"
        with ZipFile(path) as archive:
            text = _member_content(archive, member).decode("utf-8-sig")
        items = _make_rows(_csv(text), label, path, f"{label}/", f"{path.relative_to(ROOT).as_posix()}!{member}")
        if len(items) != expected or len({r.member for r in items}) != expected or {r.member for r in items} != _names(path, f"{label}/images/"):
            raise ValueError(f"{label} manifest vs member inventory mismatch")
        result.extend(items)
    return result


def _rar(path: Path) -> dict[tuple[Path, str], bytes]:
    tar = Path(os.environ["WINDIR"]) / "System32/tar.exe"
    with subprocess.Popen([str(tar), "-cf", "-", f"@{path}"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
        assert process.stdout is not None
        try:
            images: dict[tuple[Path, str], bytes] = {}
            total = 0
            for name, data in tar_images(cast(BinaryIO, process.stdout)):
                total += len(data)
                if len(images) >= 229 or total > 128 * 1024 * 1024:
                    raise ValueError("RAR corpus limit")
                images[path, name] = data
            while process.stdout.read(1024 * 1024):
                pass
        except BaseException:
            process.kill()
            raise
        if process.wait() != 0 or len(images) != 229:
            raise ValueError("RAR stream or inventory failed")
    return images


def _sheikh_rows(path: Path, metadata: Path, root: Path) -> list[ImageRow]:
    hints = {(row["Class_Label"].casefold(), row["File_Name"]): row for row in _read_csv(metadata)}
    result = []
    for name in sorted(_names(path)):
        member = PurePosixPath(name)
        folder = member.parent.name
        if folder not in SHEIKH_LABELS:
            continue
        declared, class_id = SHEIKH_LABELS[folder]
        hint = hints.get((declared.casefold(), member.name), {})
        result.append(ImageRow("sheikh_leaf", path, name, "candidate", "sheikh_local", class_id, hint.get("Object_ID", ""), source_label=folder, domain="capture_independence_unverified", provenance_ref=f"{metadata.relative_to(root).as_posix()}!{declared}/{member.name}", rights="publisher_CC_BY_4.0_release_binding_pending", review_status="local_release_only_pending_provenance_and_group_qc"))
    return result


def _local_intake_rows(paths: dict[str, Path], root: Path) -> list[ImageRow]:
    sessions = {row["path"]: row for row in _read_csv(paths["hossain_session_hints"])}
    specs = (
        ("bapari", "bapari_image_pins_metadata", "bapari_2025_v1", "bacterial_spot"),
        ("hossain", "hossain_image_pins_metadata", "hossain_v1", "bacterial_spot"),
        ("inat", "inat_image_pins_metadata", "inat_intake", ""),
        ("rutgers", "rutgers_image_pin_metadata", "rutgers_extension", ""),
    )
    result = []
    for corpus, key, source, fallback_class in specs:
        for line, row in enumerate(_read_csv(paths[key]), 2):
            path = safe_member(row["path"])
            session = sessions.get(row["path"], {}) if corpus == "hossain" else {}
            if session and session.get("sha256") != row.get("sha256"):
                raise ValueError(f"{corpus} session digest mismatch")
            result.append(ImageRow(
                corpus, paths[key].parent / path, path.as_posix(), "candidate", source,
                row.get("class_id") or fallback_class, row.get("capture_group_candidate") or row.get("group_hint") or row.get("split_block") or session.get("session_hint", ""),
                expected_sha256=row.get("sha256", ""), normalized_sha256=row.get("normalized_sha256", ""),
                split_block=row.get("split_block", ""),
                source_label=row.get("source_label") or row.get("publisher_label", ""),
                domain="capture_unverified", provenance_ref=f"{paths[key].relative_to(root).as_posix()}:{line}",
                rights=row.get("license") or row.get("photo_license") or row.get("rights_status", "publisher_rights_unverified"),
                review_status=row.get("review_status") or row.get("lock_status", "historically_exposed_pending_qc"),
            ))
    return result


def _candidates(paths: dict[str, Path], buffered: dict[tuple[Path, str], bytes]) -> list[ImageRow]:
    rows = []
    for (path, name) in sorted(buffered):
        parts = safe_member(name).parts
        if len(parts) != 3 or parts[0] != "test" or parts[1] not in RAR_LABELS:
            raise ValueError(f"unexpected webtest image member: {name!r}")
        rows.append(ImageRow("rar", path, name, "candidate", "webtest_20261126", RAR_LABELS[parts[1]], "", source_label=parts[1], domain="unverified", rights="no_member_license", review_status="historically_exposed_unresolved_manifest"))
    path = paths["candidate_rachin"]
    with ZipFile(path) as archive:
        originals = json.loads(_member_content(archive, "publisher-records.json"))
    for record in originals:
        name = safe_member(record["filename"]).as_posix()
        label = name.rsplit("_", 1)[0]
        rows.append(ImageRow("rachin_raw", path, name, "candidate", "rachin", RACHIN_LABELS[label], "", expected_sha256=record["sha256"], source_id=record["id"], source_label=label, domain="publisher_field_unverified_capture", provenance_ref="publisher-records.json", rights="publisher_CC_BY_4.0", review_status="historically_exposed_dev_only_after_qc"))
    if len(originals) != 1367 or len({x["filename"] for x in originals}) != 1367 or {x["filename"] for x in originals} != _names(path):
        raise ValueError("Rachin publisher record inventory mismatch")
    rows.extend(_sheikh_rows(paths["candidate_sheikh_leaf_members_only"], paths["sheikh_local_metadata_class_filename_hints"], ROOT))
    rows.extend(_local_intake_rows({key: paths[key] for key in ("bapari_image_pins_metadata", "hossain_image_pins_metadata", "hossain_session_hints", "inat_image_pins_metadata", "rutgers_image_pin_metadata")}, ROOT))
    for corpus, pkey, mkey, prefix in (("chen", "candidate_chen", "chen_metadata", "Tomato-Disease/"), ("plantseg", "candidate_plantseg_tomato_images_only", "plantseg_metadata", "plantseg/images/")):
        path, metadata = paths[pkey], paths[mkey]
        info = {r["archive_member"]: (i, r) for i, r in enumerate(_read_csv(metadata), 2)}
        members = {n for n in _names(path, prefix) if "/images/" in n and (corpus == "chen" or safe_member(n).name.casefold().startswith("tomato_"))}
        if set(info) - members:
            raise ValueError(f"{corpus} metadata references an absent member")
        for name in sorted(members):
            line, row = info.get(name, (0, {}))
            rows.append(ImageRow(corpus, path, name, "candidate", "chen_tomato_disease_2025" if corpus == "chen" else "plantseg_v7", row.get("class_id", ""), row.get("group_hint", ""), expected_sha256=row.get("sha256", ""), normalized_sha256=row.get("normalized_sha256", ""), source_file=f"{path.name}!{name}", source_label=row.get("publisher_class", row.get("source_class_id", "")), domain="web_or_mixed_unverified", provenance_ref=f"{metadata.relative_to(ROOT).as_posix()}:{line}" if line else "no_intake_row", rights=row.get("archive_license", "") + "; individual photo rights unverified", review_status=row.get("review_status", "unmapped_exposure_check_only")))
    return rows


def _output_dir(name: str) -> Path:
    path = OUT / name
    for parent in (path, OUT, OUT.parent):
        if parent.is_symlink() or parent.exists() and getattr(parent.lstat(), "st_file_attributes", 0) & 0x400:
            raise ValueError("audit output path includes a reparse point")
    if path.exists():
        raise FileExistsError(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("hash",))
    parser.add_argument("--output-name", default="hash-screen")
    args = parser.parse_args()
    if not args.output_name.isidentifier() or args.output_name.startswith("."):
        raise ValueError("output name must be a simple identifier")
    output = _output_dir(args.output_name)
    paths, pins = _paths()
    print(f"Verified {len(pins)} declared input pins", flush=True)
    historical = _historical(paths)
    buffered = _rar(paths["rar_candidate"])
    candidates = _candidates(paths, buffered)
    print(f"Screening {len(historical)} historical and {len(candidates)} candidate rows", flush=True)
    summary = run_hash_screen(historical + candidates, reference_count=len(historical), output=output, root=ROOT, buffered=buffered, input_pins=pins)
    print(f"Retained {summary['pairs']} pairs; audit only, no clearance", flush=True)


if __name__ == "__main__":
    main()
