"""Run bounded local geometry checks on the pinned G2 leaf hash ledger."""

from __future__ import annotations

import hashlib
import json
import platform
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import fields
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np
from PIL import __version__ as pillow_version

from ai.g2_leaf_audit import OUT, ROOT, _file_sha, _output_dir, _paths, _rar, _read_csv
from ai.g2_leaf_screen import (
    IMAGE_FIELDS,
    PAIR_FIELDS,
    Geometry,
    ImageReader,
    ImageRow,
    crop_evidence,
    decision_columns,
    geometry_features,
    safe_member,
    write_rows,
    write_summary,
)

HASH_DIR = OUT / "hash_screen_v3"
HASH_PINS = {
    "images.csv": "032ae6ba882084ead3d3a9e1a07304bc61d3e37deb1146e59e258e771304f678",
    "pairs.csv": "d9349591bf04c1c0a09189dc853cd4a82809895b0022e3b1bdb951df155b6d6e",
    "summary.json": "4bf7e46c6ca44a4206a28852928234e71ddc6a968f1b0b4ad3c97b0eddb1877a",
}
EXACT_METHODS = {"member_byte_equal", "exif_rgb_pixel_equal", "computed_to_recorded_original_byte", "recorded_original_byte_equal"}
PAIR_EXTRA = (
    "geometry_status", "geometry_error", "geometry_transform", "inliers", "ratio_matches",
    "inlier_fraction", "coverage_first", "coverage_second",
)
IMAGE_EXTRA = ("geometry_status", "geometry_error", "geometry_selected_pairs", "geometry_scored_pairs", "geometry_matched_pairs")


def screen_pairs(
    rows: Sequence[ImageRow],
    records: Sequence[dict[str, str]],
    pairs: Sequence[dict[str, str]],
    *,
    buffered: dict[tuple[Path, str], bytes],
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    if len(rows) != len(records) or any(r["id"] != str(i) for i, r in enumerate(records)):
        raise ValueError("hash ledger image identity mismatch")
    if len(pairs) > 7000:
        raise ValueError("geometry pair budget exceeded")
    pair_keys = set()
    for pair in pairs:
        left, right = int(pair["left"]), int(pair["right"])
        if not 0 <= left < right < len(rows) or (left, right) in pair_keys:
            raise ValueError("hash ledger pair identity mismatch")
        pair_keys.add((left, right))
    errors: dict[tuple[int, bool], str] = {}
    selected: Counter[int] = Counter()
    scored: Counter[int] = Counter()
    matched: Counter[int] = Counter()
    results: list[dict[str, object]] = []
    with ExitStack() as resources:
        reader = ImageReader(resources, buffered)

        @lru_cache(maxsize=384)
        def features(idx: int, mirror: bool) -> Geometry | None:
            key = (idx, mirror)
            if key not in errors:
                try:
                    data = reader.read(rows[idx])
                    if hashlib.sha256(data).hexdigest() != records[idx]["byte_sha256"]:
                        raise ValueError("changed_since_hash_screen")
                    return geometry_features(data, mirror=mirror)
                except (OSError, KeyError, ValueError, BadZipFile, cv2.error) as exc:
                    errors[key] = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            return None

        for pair in pairs:
            left, right = int(pair["left"]), int(pair["right"])
            methods = set(pair["methods"].split("|"))
            result: dict[str, object] = dict(pair)
            if methods & EXACT_METHODS or "orientation_dhash128_le4" not in methods:
                result["geometry_status"] = "not_selected"
            else:
                selected.update((left, right))
                a, b = features(left, False), features(right, False)
                status = "feature_unavailable"
                error = ""
                if a is not None and b is not None:
                    try:
                        evidence = crop_evidence(a, b)
                        transform = "identity"
                        if evidence is None:
                            reflected = features(right, True)
                            if reflected is not None:
                                evidence = crop_evidence(a, reflected)
                                transform = "right:flip_lr"
                        if evidence is not None:
                            result.update(evidence)
                            result["geometry_transform"] = transform
                            status = "matched_candidate"
                            matched.update((left, right))
                        else:
                            status = "partially_scored" if (right, True) in errors else "no_match_at_threshold"
                        scored.update((left, right))
                    except (cv2.error, np.linalg.LinAlgError) as exc:
                        status, error = "matching_error", type(exc).__name__
                result["geometry_status"] = status
                result["geometry_error"] = error or "|".join(
                    f"{side}:{errors[idx, mirror]}"
                    for side, idx, mirror in (("left", left, False), ("right", right, False), ("right_mirror", right, True))
                    if (idx, mirror) in errors
                )
            results.append(result)

    # Missing or negative geometry does not cancel a hash or source match.
    decisions = decision_columns(rows, results, {i for i, row in enumerate(records) if row["error"]})
    image_results: list[dict[str, object]] = []
    for idx, (record, decision) in enumerate(zip(records, decisions, strict=True)):
        status = (
            "not_selected" if not selected[idx] else "feature_unavailable" if (idx, False) in errors
            else "no_pair_scored" if not scored[idx] else "pair_scored"
        )
        image_results.append({
            **record, **decision,
            "geometry_status": status,
            "geometry_error": "|".join(errors.get((idx, mirror), "") for mirror in (False, True)).strip("|"),
            "geometry_selected_pairs": selected[idx], "geometry_scored_pairs": scored[idx],
            "geometry_matched_pairs": matched[idx],
        })
    summary: dict[str, object] = {
        "selected_pairs": sum(selected.values()) // 2,
        "scored_pairs": sum(scored.values()) // 2,
        "matched_candidate_pairs": sum(matched.values()) // 2,
        "selected_images": len(selected),
        "scored_images": len(scored),
        "matched_candidate_images": len(matched),
        "pair_status_counts": Counter(str(pair["geometry_status"]) for pair in results),
        "image_status_counts": Counter(str(row["geometry_status"]) for row in image_results),
        "feature_error_counts": Counter(errors.values()),
    }
    return image_results, results, summary


def _load_row(record: dict[str, str], rar_path: Path) -> ImageRow:
    text = record["container"]
    container = rar_path if text == rar_path.as_posix() else ROOT / safe_member(text)
    return ImageRow(container=container, **{f.name: record[f.name] for f in fields(ImageRow) if f.name != "container"})


def main() -> None:
    output = _output_dir("geometry-screen-v2")
    for name, digest in HASH_PINS.items():
        if _file_sha(HASH_DIR / name) != digest:
            raise ValueError(f"hash screen pin mismatch: {name}")
    paths, pins = _paths()
    parent = json.loads((HASH_DIR / "summary.json").read_text(encoding="utf-8"))
    if pins != parent["input_pins"]:
        raise ValueError("input pin set differs from the hash screen")
    records, pairs = (_read_csv(HASH_DIR / name, max_bytes=32 * 1024 * 1024) for name in ("images.csv", "pairs.csv"))
    if len(records) != parent["reference_rows"] + parent["candidate_rows"] or len(pairs) != parent["pairs"]:
        raise ValueError("hash screen counts differ from the receipt")
    rar_path = paths["rar_candidate"]
    rows = [_load_row(record, rar_path) for record in records]
    cv2.setNumThreads(2)
    cv2.setRNGSeed(0)
    code_pins = {p: _file_sha(ROOT / p) for p in ("ai/g2_leaf_screen.py", "ai/g2_leaf_audit.py", "ai/g2_leaf_geometry.py", "ai/data.py")}
    print(f"Verified files; testing dHash candidates without exact evidence among {len(pairs)} edges", flush=True)
    image_rows, pair_rows, summary = screen_pairs(rows, records, pairs, buffered=_rar(rar_path))
    summary.update({
        "schema_version": 1, "status": "bounded_geometry_screen_not_cleared", "checked_utc": datetime.now(UTC).isoformat(),
        "hash_ledger_sha256": HASH_PINS, "code_sha256": code_pins,
        "versions": {"python": platform.python_version(), "pillow": pillow_version, "numpy": np.__version__, "opencv": cv2.__version__},
        "selection": "All dHash <=4 edges without exact byte/pixel/recorded-original evidence. Other paths were not searched for crops.",
        "thresholds": {"thumbnail_max_edge": 640, "sift_feature_target": 600, "lowe_ratio_lt": 0.75,
                       "ransac_threshold_px": 3, "inliers_min": 15, "inlier_fraction_min": 0.40,
                       "coverage_each_min": 0.015, "coverage_either_min": 0.05, "affine_det_range": [0.04, 25],
                       "affine_singular_value_range": [0.2, 5], "affine_anisotropy_max": 4,
                       "transforms": ["identity", "right:flip_lr if identity found no match"]},
        "limitations": ["Geometry is not an all-pairs crop search. Hash misses and negative or unavailable geometry do not prove independence.",
                        "Positive geometry is candidate evidence. All hash decisions stay in force; no split or data rights were approved."],
    })
    output.mkdir()
    write_rows(output / "pairs.csv", pair_rows, (*PAIR_FIELDS, *PAIR_EXTRA))
    write_rows(output / "images.csv", image_rows, (*IMAGE_FIELDS, *IMAGE_EXTRA))
    write_summary(output / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in ("selected_pairs", "scored_pairs", "matched_candidate_pairs")}), flush=True)


if __name__ == "__main__":
    main()
