"""Verify the G2-Fruit v3 bundle (plan Task 9 Step 2).

Usage: .venv-dev\\Scripts\\python.exe -I verify_v3.py BUNDLE_DIR

Use --exclusions CSV once per file to pass the complete set used for the final
build (replaces the default infra/data/fruit-v3/exclusions/*.csv).
Deferred rows in class-support.md require the `provisional` flag. Pass
--provisional-bundle DIR to check their counts against the archived first build.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ai.prepare_fruit import (
    MANIFEST_COLUMNS,
    _group_components,
    _safe_zip_members,
    load_exclusions,
)

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "val_select", "val_calib", "test")
ARCHIVES = (
    ("g2-fruit-data.zip", "manifest.csv", SPLITS[:-1]),
    ("g2-fruit-test.zip", "test.csv", SPLITS[-1:]),
)
COMPONENT_FIELDS = ("original_sha256", "sha256", "path")
SPLIT_SOURCE = "tom2024"
NEGATIVE = "not_tomato_fruit"
CROP_SOURCE = "roboflow_1501_v2"
CROP_CLASSES = ("fruit_early_blight", "fruit_blossom_end_rot", "fruit_healthy")


class Support(NamedTuple):
    trainval: int
    test: int
    decision: str


def support_records(path: Path) -> dict[str, Support]:
    """Read the five-column class-support table; other tables have nonnumeric columns."""
    records: dict[str, Support] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(
            r"\|\s*`([a-z0-9_]+)`\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([^|]*)\|\s*([^|]*)\|\s*",
            line,
        )
        if not match:
            continue
        cid, trainval, test, decision, flags = match.groups()
        tv, heldout = int(trainval), int(test)
        want = "deferred" if tv < 20 else "report-only" if heldout < 10 else "active"
        if cid == "deferred" or cid in records or decision.strip() != want:
            raise ValueError(f"{cid}: expected one support row with decision {want}")
        provisional = "provisional" in {flag.strip(" `") for flag in flags.split(",")}
        if provisional != (want == "deferred"):
            raise ValueError(
                f"{cid}: provisional flag is required only for deferred rows"
            )
        records[cid] = Support(tv, heldout, want)
    if not records:
        raise ValueError(f"{path}: no class-support rows")
    return records


def support_table(path: Path) -> dict[str, int]:
    """Return the documented test-group column."""
    return {cid: row.test for cid, row in support_records(path).items()}


def _verify_component_splits(rows: list[dict[str, str]]) -> None:
    # A component crosses splits only if at least one connecting key crosses splits.
    seen: dict[tuple[str, str], str] = {}
    for row in rows:
        split = row["split"]
        for field in ("group", *COMPONENT_FIELDS):
            namespace = "sha256" if field.endswith("sha256") else field
            value = row[field]
            other = seen.setdefault((namespace, value), split)
            if other != split:
                raise ValueError(f"{field} {value!r} crosses splits: {other}, {split}")


def observed_support(rows: list[dict[str, str]]) -> dict[str, tuple[int, int]]:
    """Count components per class across train/val and the matching held-out rows."""
    reps = _group_components(rows, COMPONENT_FIELDS, merge_hash_fields=True)
    trainval: dict[str, set[str]] = defaultdict(set)
    test: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        cid, rep = row["class_id"], reps[row["group"]]
        if row["split"] != "test":
            trainval[cid].add(rep)
        elif row["source"] == SPLIT_SOURCE or cid == NEGATIVE:
            test[cid].add(rep)
    return {
        cid: (len(trainval[cid]), len(test[cid])) for cid in set(trainval) | set(test)
    }


def _read_bundle(
    bundle: Path, *, measure_crops: bool
) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, list[int]]]:
    receipt = json.loads((bundle / "bundle-hashes.json").read_text(encoding="utf-8"))
    hashes = receipt["files_sha256"]
    if set(hashes) != {name for name, _, _ in ARCHIVES}:
        raise ValueError("receipt must contain hashes for the data and test ZIPs")
    if receipt["leakage_pairs"] != 0:
        raise ValueError(f"receipt leakage_pairs={receipt['leakage_pairs']}")
    rows: list[dict[str, str]] = []
    sides: dict[str, list[int]] = defaultdict(list)
    for name, member, splits in ARCHIVES:
        with (bundle / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != hashes[name]:
                raise ValueError(f"{name}: sha256 mismatch")
            print(f"sha256 {name} {digest}")
            stream.seek(0)
            with zipfile.ZipFile(stream) as zf:
                members = _safe_zip_members(zf)
                with io.TextIOWrapper(
                    zf.open(members.pop(member)), encoding="utf-8", newline=""
                ) as text:
                    reader = csv.DictReader(text)
                    if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
                        raise ValueError(f"{name}: invalid {member} columns")
                    for row in reader:
                        if None in row or any(not value for value in row.values()):
                            raise ValueError(f"{name}: invalid row in {member}")
                        if row["split"] not in splits:
                            raise ValueError(
                                f"{name}: row in wrong ZIP split: {row['split']}"
                            )
                        path = row["path"]
                        info = members.pop(path, None)
                        if (
                            info is None
                            or not path.startswith("images/")
                            or not path.endswith(".png")
                        ):
                            raise ValueError(
                                f"{name}: missing or duplicate manifest image {path!r}"
                            )
                        if not all(
                            re.fullmatch(r"[0-9a-f]{64}", row[field])
                            for field in COMPONENT_FIELDS[:2]
                        ):
                            raise ValueError(
                                f"{name}: invalid SHA-256 in row for {path}"
                            )
                        with zf.open(info) as image_stream:
                            if (
                                measure_crops
                                and row["source"] == CROP_SOURCE
                                and row["class_id"] in CROP_CLASSES
                            ):
                                with Image.open(image_stream) as image:
                                    sides[row["class_id"]].append(min(image.size))
                                image_stream.seek(0)
                            image_digest = hashlib.sha256()
                            while chunk := image_stream.read(1024 * 1024):
                                image_digest.update(chunk)
                            if image_digest.hexdigest() != row["sha256"]:
                                raise ValueError(
                                    f"{name}: image sha256 mismatch for {path}"
                                )
                        rows.append(row)
                if members:
                    raise ValueError(
                        f"{name}: {len(members)} ZIP members missing from {member}"
                    )
    _verify_component_splits(rows)
    if any(
        r["split"] == "test"
        and r["source"] != SPLIT_SOURCE
        and r["class_id"] != NEGATIVE
        for r in rows
    ):
        raise ValueError(f"positive test rows outside {SPLIT_SOURCE}")
    return receipt, rows, sides


def _verify_exclusions(
    rows: list[dict[str, str]],
    excluded: dict[str, dict[str, int]],
    paths: Sequence[Path],
) -> None:
    exclusions = load_exclusions(paths)
    whole = {(src, sha) for src, sha, box in exclusions if box is None}
    left = sum((row["source"], row["original_sha256"]) in whole for row in rows)
    if left:
        raise ValueError(f"{left} rows still match whole-image exclusions")
    # The receipt counts discarded crop records. A whole image can have multiple
    # boxes; duplicate input files can hit one indexed box key multiple times.
    whole_min = Counter(
        (src, reason)
        for (src, _, box), (_, reason) in exclusions.items()
        if box is None
    )
    box_min = Counter(
        (src, reason)
        for (src, _, box), (_, reason) in exclusions.items()
        if box is not None
    )
    expected_min = whole_min + box_min
    actual = {
        (src, reason): count
        for src, reasons in excluded.items()
        for reason, count in reasons.items()
    }
    if actual.keys() != expected_min.keys() or set(excluded) != {
        src for src, _ in expected_min
    }:
        raise ValueError(
            f"exclusion receipt source/reason mismatch: {sorted(actual.keys() ^ expected_min.keys())}"
        )
    for key, minimum in expected_min.items():
        if type(actual[key]) is not int or actual[key] < minimum:
            raise ValueError(
                f"exclusion receipt {key}: {actual[key]!r} below {minimum} minimum ({box_min[key]} indexed-box keys)"
            )
    print("excluded", excluded)


def verify(
    bundle: Path,
    support_path: Path,
    exclusions: Sequence[Path],
    provisional_bundle: Path | None = None,
) -> None:
    receipt, rows, sides = _read_bundle(bundle, measure_crops=True)
    support = support_records(support_path)
    deferred = {cid for cid, row in support.items() if row.decision == "deferred"}
    active = set(support) - deferred
    bundled_classes = {r["class_id"] for r in rows}
    receipt_classes = receipt["classes"]
    if ({"deferred"} | deferred) & (set(receipt_classes) | bundled_classes):
        raise ValueError(
            "deferred classes must not appear in the final bundle or receipt"
        )
    if (
        set(receipt_classes) != active
        or len(receipt_classes) != len(active)
        or bundled_classes != active
    ):
        raise ValueError(
            "final manifest and receipt classes must match active/report-only support"
        )
    observed = observed_support(rows)
    train_classes = {row["class_id"] for row in rows if row["split"] == "train"}
    for cid in sorted(active):
        expected = support[cid][:2]
        if observed.get(cid) != expected:
            raise ValueError(
                f"{cid}: observed trainval/test groups {observed.get(cid)} != documented {expected}"
            )
        if cid not in train_classes:
            raise ValueError(f"{cid}: no train rows")
    print("final trainval/test groups", dict(sorted(observed.items())))
    if deferred:
        note = "unverified"
        if provisional_bundle is not None:
            archive_receipt, archive_rows, _ = _read_bundle(
                provisional_bundle, measure_crops=False
            )
            archived = observed_support(archive_rows)
            for cid in sorted(deferred):
                expected = support[cid][:2]
                if (
                    cid not in archive_receipt["classes"]
                    or archived.get(cid, (0, 0)) != expected
                ):
                    raise ValueError(
                        f"{cid}: archived provisional trainval/test groups do not match {expected}"
                    )
            note = "checked against archived bundle"
        print(
            f"provisional deferred trainval/test groups ({note})",
            {cid: support[cid][:2] for cid in sorted(deferred)},
        )

    counts = receipt["counts"]
    _verify_exclusions(rows, counts["excluded"], exclusions)
    skipped = counts["skipped"]
    print("skipped", skipped)
    if skipped.get(f"{CROP_SOURCE}:whitebg_failed", 0) > 30:
        raise ValueError(f"{CROP_SOURCE}:whitebg_failed exceeds 30")
    leaf = "leaf_fruit_swtt5wy2pr"
    leaf_failed = skipped.get(f"{leaf}:whitebg_failed", 0)
    leaf_rows = sum(r["source"] == leaf for r in rows)
    if leaf_failed > 0.02 * (leaf_rows + leaf_failed):
        raise ValueError(f"{leaf}:whitebg_failed exceeds 2%")

    medians = {}
    for cid in CROP_CLASSES:
        if cid in active:
            if not sides[cid]:
                raise ValueError(f"{cid}: no {CROP_SOURCE} images for crop median")
            medians[cid] = statistics.median(sides[cid])
    print("median short side 1501", medians)
    for cid in CROP_CLASSES[:-1]:
        if cid in medians and (
            "fruit_healthy" not in medians
            or medians[cid] < 0.8 * medians["fruit_healthy"]
        ):
            raise ValueError(
                f"{cid}: crop median requires healthy reference and must be at least 80% of it"
            )

    reps = _group_components(rows, COMPONENT_FIELDS, merge_hash_fields=True)
    by_cell: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for row in rows:
        by_cell[row["class_id"], row["source"], row["split"]].append(reps[row["group"]])
    print("\n| Lớp | Nguồn | `train` | `val_select` | `val_calib` | `test` |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for cid, source in sorted({(cid, source) for cid, source, _ in by_cell}):
        cells = [by_cell[cid, source, split] for split in SPLITS]
        print(
            f"| `{cid}` | `{source}` | "
            + " | ".join(f"{len(cell)}/{len(set(cell))}" for cell in cells)
            + " |"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the G2-Fruit v3 bundle")
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument(
        "--exclusions",
        action="append",
        type=Path,
        help="repeat for the complete list of CSVs used by the final build",
    )
    parser.add_argument(
        "--provisional-bundle",
        type=Path,
        help="archived first build to check deferred support counts",
    )
    args = parser.parse_args()
    exclusions = args.exclusions or sorted(
        (ROOT / "infra/data/fruit-v3/exclusions").glob("*.csv")
    )
    verify(
        args.bundle_dir, HERE / "class-support.md", exclusions, args.provisional_bundle
    )
    print("\nOK: all v3 assertions passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
