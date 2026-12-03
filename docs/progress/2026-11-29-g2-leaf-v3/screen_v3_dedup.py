"""Build hash_screen_v4 with plantdisease indexed, close historical leaks, and screen v3 candidates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.g2_leaf_screen import (
    DHASH_DISTANCE,
    IMAGE_FIELDS,
    ORIENTATIONS,
    PAIR_FIELDS,
    Fingerprint,
    HashIndex,
    ImageReader,
    ImageRow,
    decision_columns,
    fingerprint,
    run_hash_screen,
    write_rows,
    write_summary,
)

DEFAULT_V3_IMAGES = REPO_ROOT / ".scratch/g2-leaf-audit-20261128/hash_screen_v3/images.csv"
DEFAULT_GEOM_PAIRS = REPO_ROOT / ".scratch/g2-leaf-audit-20261128/geometry-screen-v2/pairs.csv"
DEFAULT_GATE_JSON = REPO_ROOT / "docs/verification/2026-11-28-g2-review-gate.json"
DEFAULT_PLANTDISEASE_CSV = REPO_ROOT / "docs/progress/2026-11-28-g2-leaf-v2/plantdisease-holdout-extract.csv"
DEFAULT_SCRATCH_INVENTORY = REPO_ROOT / "docs/research/2026-11-29-g2-leaf-v3/scratch-inventory.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / ".scratch/g2-leaf-v3-20261129/hash_screen_v4"

P106_ORIGINAL_SHA256 = "c256a583dacb5c2747393b2820b4e5fb5aec08c54f930ad76ef3422d2153f48e"
A2_SAMPLE_SLUGS = (
    "inat_wikimedia_open_p1p2",
    "wikimedia_tomato_p3p5",
    "inat_pathogens_open",
    "inat_solanaceae_neg",
    "tomato_greenhouse_burusa",
)
PROTECTED_HOLDOUT_CORPORA = frozenset({
    "legacy",
    "external",
    "plantdisease",
    "slif",
    "rar",
    "new_unseen_holdout",
})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [
            {k: "" if v is None else str(v) for k, v in row.items()}
            for row in csv.DictReader(stream)
        ]


def _resolve_local_path(raw_path: str, root: Path) -> Path:
    path = Path(raw_path.replace("\\", "/"))
    return path if path.is_absolute() else root / path


def _safe_regular_member(container: Path, root: Path) -> str:
    if container.is_relative_to(root):
        rel = container.relative_to(root).as_posix()
        if rel and rel != "." and ".." not in Path(rel).parts:
            return rel
    return container.name or "invalid"


def _row_from_record(rec: dict[str, str]) -> ImageRow:
    return ImageRow(
        corpus=rec["corpus"],
        container=Path(rec["container"]),
        member=rec["member"],
        split=rec["split"],
        source=rec["source"],
        class_id=rec["class_id"],
        group=rec["group"],
        expected_sha256=rec.get("expected_sha256", ""),
        original_sha256=rec.get("original_sha256", ""),
        normalized_sha256=rec.get("normalized_sha256", ""),
        split_block=rec.get("split_block", ""),
        source_file=rec.get("source_file", ""),
        source_id=rec.get("source_id", ""),
        source_label=rec.get("source_label", ""),
        domain=rec.get("domain", ""),
        provenance_ref=rec.get("provenance_ref", ""),
        rights=rec.get("rights", ""),
        review_status=rec.get("review_status", ""),
    )


def _fp_from_record(rec: dict[str, str]) -> Fingerprint | None:
    dhex = rec.get("dhash128", "").strip()
    if rec.get("decode_status") != "decoded" or not dhex:
        return None
    return Fingerprint(
        byte_sha256=rec["byte_sha256"],
        pixel_sha256=rec["pixel_sha256"],
        width=int(rec["width"]),
        height=int(rec["height"]),
        hashes=(int(dhex, 16),),
    )


def load_plantdisease_rows(extract_csv: Path, *, root: Path = REPO_ROOT) -> list[ImageRow]:
    rows: list[ImageRow] = []
    for idx, raw in enumerate(_read_csv(extract_csv), start=2):
        local_rel = raw["local_path"]
        container = _resolve_local_path(local_rel, root)
        rows.append(
            ImageRow(
                corpus="plantdisease",
                container=container,
                member=_safe_regular_member(container, root),
                split="plantdisease",
                source=raw["source"],
                class_id=raw["class_id"],
                group=raw["group"],
                expected_sha256=raw["sha256"],
                original_sha256=raw.get("original_sha256", ""),
                source_file=raw.get("source_file", ""),
                source_id="",
                source_label=raw.get("source_label", ""),
                domain=raw.get("domain", "controlled"),
                provenance_ref=f"{extract_csv.relative_to(root).as_posix() if extract_csv.is_relative_to(root) else extract_csv.as_posix()}:{idx}",
                rights="CC BY 4.0 (Zenodo 24544439)",
                review_status="protected_holdout",
            )
        )
    return rows


def load_candidate_rows(candidates_csv: Path, *, root: Path = REPO_ROOT) -> tuple[list[ImageRow], int]:
    rows: list[ImageRow] = []
    missing_attribution = 0
    for idx, raw in enumerate(_read_csv(candidates_csv), start=2):
        if not raw.get("attribution", "").strip():
            missing_attribution += 1
        local_rel = raw.get("local_path") or raw.get("path", "")
        container = _resolve_local_path(local_rel, root)
        split = raw.get("split", "").strip() or "candidate"
        corpus = raw.get("corpus", "").strip() or (
            "new_unseen_holdout" if split == "new_unseen_holdout" else "v3_candidate"
        )
        rows.append(
            ImageRow(
                corpus=corpus,
                container=container,
                member=_safe_regular_member(container, root),
                split=split,
                source=raw["source"],
                class_id=raw["class_id"],
                group=raw["group"],
                expected_sha256=raw.get("sha256", ""),
                original_sha256=raw.get("original_sha256", ""),
                normalized_sha256=raw.get("normalized_sha256", ""),
                split_block=raw.get("split_block", ""),
                source_file=raw.get("source_file") or raw.get("path", ""),
                source_id=raw.get("source_id", ""),
                source_label=raw.get("source_label", ""),
                domain=raw.get("domain", ""),
                provenance_ref=f"{candidates_csv.name}:{idx}",
                rights=raw.get("rights") or raw.get("license", ""),
                review_status=raw.get("qa_verdict") or raw.get("review_status", ""),
            )
        )
    return rows, missing_attribution


def _validate_plantdisease_records(records: Sequence[dict[str, str]]) -> None:
    pd_rows = [r for r in records if r["corpus"] == "plantdisease"]
    if len(pd_rows) != 210:
        raise ValueError(f"Expected 210 plantdisease rows, got {len(pd_rows)}")
    classes = Counter(r["class_id"] for r in pd_rows)
    if classes != Counter({"healthy": 119, "late_blight": 91}):
        raise ValueError(f"Unexpected plantdisease class counts: {dict(classes)}")
    bad = [r["id"] for r in pd_rows if r["verify_status"] != "matched" or r["decode_status"] != "decoded"]
    if bad:
        raise ValueError(f"Unverified or undecoded plantdisease rows: {bad[:10]}")


def _validate_candidate_records(records: Sequence[dict[str, str]]) -> None:
    bad = [
        {
            "id": r["id"],
            "source": r["source"],
            "member": r["member"],
            "verify_status": r["verify_status"],
            "decode_status": r["decode_status"],
            "error": r["error"],
        }
        for r in records
        if r["error"] != "" or r["decode_status"] != "decoded" or r["verify_status"] == "mismatch"
    ]
    if bad:
        raise ValueError(f"Unreadable, undecodable, or SHA-mismatched candidate rows ({len(bad)}): {bad[:5]}")


def _compute_new_fingerprints(new_rows: Sequence[ImageRow], new_records: Sequence[dict[str, str]]) -> list[Fingerprint | None]:
    fps: list[Fingerprint | None] = []
    with ExitStack() as resources:
        reader = ImageReader(resources)
        for row, rec in zip(new_rows, new_records, strict=True):
            if rec["decode_status"] != "decoded":
                fps.append(None)
                continue
            fps.append(fingerprint(reader.read(row)))
    return fps


def _cross_and_new_pairs(
    all_rows: Sequence[ImageRow],
    all_fps: Sequence[Fingerprint | None],
    all_bytes: Sequence[str],
    v3_count: int,
) -> list[dict[str, object]]:
    image_hashes = HashIndex(all_fps)
    pair_hits: dict[int, dict[int, dict[str, int | bool | str]]] = defaultdict(dict)
    for query in range(v3_count, len(all_rows)):
        item = all_fps[query]
        if item is None:
            continue
        for hit in image_hashes.matches(item):
            other = int(hit["index"])
            if query == other:
                continue
            left, right = (other, query) if other < query else (query, other)
            previous = pair_hits[left].get(right, {})
            distance = int(hit.get("dhash_distance", DHASH_DISTANCE + 1))
            if previous and distance >= int(previous.get("dhash_distance", DHASH_DISTANCE + 1)):
                continue
            if "orientation" in hit:
                side = "left" if query == left else "right"
                hit["orientation"] = f"{side}:{hit['orientation']}"
            pair_hits[left][right] = hit

    raw_idx: dict[str, list[int]] = defaultdict(list)
    orig_idx: dict[str, list[int]] = defaultdict(list)
    src_idx: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, row in enumerate(all_rows):
        if all_bytes[i]:
            raw_idx[all_bytes[i]].append(i)
        if row.original_sha256:
            orig_idx[row.original_sha256].append(i)
        for name in ("source_id", "source_file"):
            if val := getattr(row, name):
                src_idx[row.source, name, val].append(i)

    evidence: dict[tuple[int, int], set[str]] = defaultdict(set)
    for left, targets in pair_hits.items():
        for right, hit in targets.items():
            if right < v3_count:
                continue
            if hit["pixel"]:
                evidence[left, right].add("exif_rgb_pixel_equal")
            if "dhash_distance" in hit:
                evidence[left, right].add("orientation_dhash128_le4")

    for right in range(v3_count, len(all_rows)):
        row = all_rows[right]
        byte = all_bytes[right]
        if byte:
            for left in raw_idx.get(byte, ()):
                if left < right:
                    evidence[left, right].add("member_byte_equal")
            for left in orig_idx.get(byte, ()):
                if left < right:
                    evidence[left, right].add("computed_to_recorded_original_byte")
        if row.original_sha256:
            for left in raw_idx.get(row.original_sha256, ()):
                if left < right:
                    evidence[left, right].add("computed_to_recorded_original_byte")
            for left in orig_idx.get(row.original_sha256, ()):
                if left < right:
                    evidence[left, right].add("recorded_original_byte_equal")
        for name in ("source_id", "source_file"):
            if val := getattr(row, name):
                for left in src_idx.get((row.source, name, val), ()):
                    if left < right:
                        evidence[left, right].add(f"same_recorded_{name}")

    emitted: list[dict[str, object]] = []
    for (left, right), methods in sorted(evidence.items()):
        a, b = all_rows[left], all_rows[right]
        hit = pair_hits.get(left, {}).get(right, {})
        emitted.append({
            "left": left,
            "right": right,
            "methods": "|".join(sorted(methods)),
            "dhash_distance": hit.get("dhash_distance", ""),
            "orientation": hit.get("orientation", ""),
            "label_disagreement": str(bool(a.class_id and b.class_id and a.class_id != b.class_id)).lower(),
            "left_corpus": a.corpus,
            "right_corpus": b.corpus,
            "left_split": a.split,
            "right_split": b.split,
            "left_class": a.class_id,
            "right_class": b.class_id,
        })
    return emitted


def build_hash_screen_v4(
    v3_images_csv: Path,
    plantdisease_rows: Sequence[ImageRow],
    candidate_rows: Sequence[ImageRow],
    output_dir: Path,
    *,
    root: Path,
) -> dict[str, object]:
    """Merge v3 reference hashes with plantdisease + optional candidates into output_dir."""
    if output_dir.resolve() == v3_images_csv.parent.resolve():
        raise ValueError("Refusing to overwrite hash_screen_v3 directory")
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)

    v3_pairs_csv = v3_images_csv.with_name("pairs.csv")
    v3_summary_json = v3_images_csv.with_name("summary.json")
    v3_records = _read_csv(v3_images_csv)
    v3_pairs: list[dict[str, object]] = [dict(p) for p in _read_csv(v3_pairs_csv)]
    new_rows = [*plantdisease_rows, *candidate_rows]

    with tempfile.TemporaryDirectory() as tmp_dir:
        stage_dir = Path(tmp_dir) / "new_screen"
        run_hash_screen(new_rows, reference_count=len(plantdisease_rows), output=stage_dir, root=root)
        new_records = _read_csv(stage_dir / "images.csv")

    _validate_plantdisease_records(new_records)
    if candidate_rows:
        _validate_candidate_records(new_records[len(plantdisease_rows):])
    new_fps = _compute_new_fingerprints(new_rows, new_records)

    v3_image_rows = [_row_from_record(r) for r in v3_records]
    v3_fps = [_fp_from_record(r) for r in v3_records]
    v3_bytes = [r["byte_sha256"] for r in v3_records]
    v3_count = len(v3_records)

    all_rows = [*v3_image_rows, *new_rows]
    all_fps = [*v3_fps, *new_fps]
    all_bytes = [*v3_bytes, *(r["byte_sha256"] for r in new_records)]
    all_scan_errors = {i for i, r in enumerate([*v3_records, *new_records]) if r["error"]}

    merged_pairs: list[dict[str, object]] = [*v3_pairs, *_cross_and_new_pairs(all_rows, all_fps, all_bytes, v3_count)]
    decisions = decision_columns(all_rows, merged_pairs, all_scan_errors)

    merged_records: list[dict[str, object]] = []
    for idx, (rec, dec) in enumerate(zip([*v3_records, *new_records], decisions, strict=True)):
        updated: dict[str, object] = dict(rec)
        updated["id"] = idx
        updated.update(dec)
        merged_records.append(updated)

    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for mrec in merged_records:
        stats = counts[str(mrec["corpus"])]
        stats["rows"] += 1
        stats[str(mrec["verify_status"])] += 1
        stats[str(mrec["decode_status"])] += 1
        stats[str(mrec["decision"])] += 1

    input_pins: dict[str, str] = {}
    if v3_summary_json.is_file():
        v3_sum = json.loads(v3_summary_json.read_text(encoding="utf-8"))
        input_pins = dict(v3_sum.get("input_pins", {}))

    summary: dict[str, object] = {
        "schema_version": 1,
        "status": "screened_not_cleared",
        "checked_utc": datetime.now(UTC).isoformat(),
        "reference_rows": v3_count + len(plantdisease_rows),
        "candidate_rows": len(candidate_rows),
        "total_rows": len(merged_records),
        "counts": {k: dict(v) for k, v in counts.items()},
        "pairs": len(merged_pairs),
        "pair_label_disagreements": sum(p["label_disagreement"] == "true" for p in merged_pairs),
        "pair_methods": dict(Counter(m for p in merged_pairs for m in str(p["methods"]).split("|"))),
        "input_pins": input_pins,
        "pixel_hash_convention": "EXIF/RGB; SHA256 of RGB\\0<width>x<height>\\0 + pixels",
        "orientations": [name for name, _ in ORIENTATIONS],
        "dhash_max_distance": DHASH_DISTANCE,
        "limitations": [
            "Hash/perceptual candidates only; no geometry in this pass. No-match is not clearance.",
            "Historical v3 pairs (rows < v3_count) are preserved verbatim from hash_screen_v3/pairs.csv without re-reading test.rar.",
        ],
    }

    output_dir.mkdir(parents=True)
    write_rows(output_dir / "images.csv", merged_records, IMAGE_FIELDS)
    write_rows(output_dir / "pairs.csv", merged_pairs, PAIR_FIELDS)
    write_summary(output_dir / "summary.json", summary)
    return summary


def _check_a2_vs_plantdisease(
    v4_records: Sequence[dict[str, str]],
    scratch_inventory_json: Path,
    *,
    root: Path,
) -> dict[str, Any]:
    pd_rows = [r for r in v4_records if r["corpus"] == "plantdisease"]
    pd_fps = [_fp_from_record(r) for r in pd_rows]
    pd_index = HashIndex(pd_fps)

    inv = json.loads(scratch_inventory_json.read_text(encoding="utf-8"))
    a2_files: list[tuple[str, Path]] = []
    for entry in inv.get("files", []):
        rel = str(entry.get("path", ""))
        parts = Path(rel).parts
        if len(parts) >= 4 and parts[:3] == (".scratch", "g2-leaf-v3-research", "samples") and parts[3] in A2_SAMPLE_SLUGS:
            a2_files.append((parts[3], _resolve_local_path(rel, root)))

    matches: list[dict[str, Any]] = []
    by_source: Counter[str] = Counter()
    with ExitStack() as resources:
        reader = ImageReader(resources)
        for slug, path in a2_files:
            by_source[slug] += 1
            row = ImageRow(
                corpus="a2_sample",
                container=path,
                member=path.name,
                split="sample",
                source=slug,
                class_id="",
                group=slug,
            )
            fp = fingerprint(reader.read(row))
            for hit in pd_index.matches(fp):
                pd_rec = pd_rows[int(hit["index"])]
                matches.append({
                    "a2_source": slug,
                    "a2_path": path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix(),
                    "plantdisease_id": int(pd_rec["id"]),
                    "plantdisease_member": pd_rec["member"],
                    "plantdisease_class": pd_rec["class_id"],
                    "hit": hit,
                })

    return {
        "a2_samples_checked": len(a2_files),
        "a2_by_source": dict(by_source),
        "plantdisease_rows_checked": len(pd_rows),
        "matches_found": len(matches),
        "matches": matches,
    }


def resolve_historical_closures(
    v4_images_csv: Path,
    v4_pairs_csv: Path,
    geom_pairs_csv: Path,
    gate_json: Path,
    output_json: Path,
    *,
    scratch_inventory_json: Path = DEFAULT_SCRATCH_INVENTORY,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Resolve and lock the 35 g2_dev components, 14 legacy pairs, 20 sheikh-rar, P106, and A2-vs-plantdisease."""
    v4_records = _read_csv(v4_images_csv)
    v4_pairs = _read_csv(v4_pairs_csv)
    geom_matched = [p for p in _read_csv(geom_pairs_csv) if p.get("geometry_status") == "matched_candidate"]
    gate = json.loads(gate_json.read_text(encoding="utf-8"))
    obs = gate["observations"]
    id2rec = {int(r["id"]): r for r in v4_records}

    # 1. 35 g2_dev cross-split components
    g2_cross_pairs = [
        p for p in geom_matched
        if p["left_corpus"] == "g2_dev" and p["right_corpus"] == "g2_dev" and p["left_split"] != p["right_split"]
    ]
    cross_endpoints = sorted({int(p["left"]) for p in g2_cross_pairs} | {int(p["right"]) for p in g2_cross_pairs})
    comp_ids = sorted({id2rec[i]["component"] for i in cross_endpoints if id2rec[i]["component"]}, key=int)

    comp_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    comp_id_set = set(comp_ids)
    for rec in v4_records:
        if rec["component"] in comp_id_set:
            comp_rows[rec["component"]].append(rec)

    all_comp_records = [r for cid in comp_ids for r in comp_rows[cid]]
    total_comp_conflicts = sum(1 for r in all_comp_records if r["label_conflict"] == "true")

    if len(g2_cross_pairs) != obs["historical_dev_cross_split_geometry_pairs"]:
        raise ValueError(f"Expected 172 g2_dev cross-split pairs, got {len(g2_cross_pairs)}")
    if len(cross_endpoints) != obs["historical_dev_cross_split_rows"]:
        raise ValueError(f"Expected 202 g2_dev endpoints, got {len(cross_endpoints)}")
    if len(comp_ids) != obs["historical_dev_cross_split_components"]:
        raise ValueError(f"Expected 35 historical components, got {len(comp_ids)}")
    if len(all_comp_records) != obs["rows_in_those_components_all_corpora"]:
        raise ValueError(f"Expected 1663 component rows, got {len(all_comp_records)}")
    if total_comp_conflicts != obs["label_conflict_rows_in_those_components_all_corpora"]:
        raise ValueError(f"Expected 7 label_conflict rows, got {total_comp_conflicts}")

    endpoint_set = set(cross_endpoints)
    components_payload: list[dict[str, Any]] = []
    for cid in comp_ids:
        rows = comp_rows[cid]
        touches_protected = sorted({r["corpus"] for r in rows if r["corpus"] in PROTECTED_HOLDOUT_CORPORA})
        conflicts = [
            {
                "id": int(r["id"]),
                "corpus": r["corpus"],
                "source": r["source"],
                "class_id": r["class_id"],
                "byte_sha256": r["byte_sha256"],
            }
            for r in rows
            if r["label_conflict"] == "true"
        ]
        clean_g2_classes = sorted({
            r["class_id"] for r in rows if r["corpus"] == "g2_dev" and r["label_conflict"] != "true" and r["class_id"]
        })
        action = (
            "drop_all_label_conflict_rows_and_exclude_protected_holdout_touches"
            if conflicts or touches_protected
            else "merge_clean_same_label_component_into_atomic_split_block"
        )
        components_payload.append({
            "component_id": cid,
            "total_rows": len(rows),
            "g2_dev_endpoint_ids": [int(r["id"]) for r in rows if int(r["id"]) in endpoint_set],
            "g2_dev_splits": dict(Counter(r["split"] for r in rows if r["corpus"] == "g2_dev")),
            "corpora": dict(Counter(r["corpus"] for r in rows)),
            "classes": dict(Counter(r["class_id"] for r in rows if r["class_id"])),
            "touches_protected_holdouts": touches_protected,
            "label_conflict_count": len(conflicts),
            "label_conflict_rows": conflicts,
            "atomic_split_block": f"g2v3_hist_comp:{cid}" if len(clean_g2_classes) == 1 and not touches_protected else "",
            "closure_rule": action,
            "byte_sha256s": sorted({r["byte_sha256"] for r in rows if r["byte_sha256"]}),
            "row_ids": [int(r["id"]) for r in rows],
        })

    # 2. 14 g2_dev <-> legacy geometry pairs + 3 imtiaz label conflicts (16 imtiaz exclusions total)
    legacy_geom_pairs = [p for p in geom_matched if {p["left_corpus"], p["right_corpus"]} == {"g2_dev", "legacy"}]
    if len(legacy_geom_pairs) != obs["historical_dev_to_legacy_geometry_pairs"]:
        raise ValueError(f"Expected 14 g2_dev<->legacy geometry pairs, got {len(legacy_geom_pairs)}")

    legacy_pair_records: list[dict[str, Any]] = []
    g2_legacy_touch_ids: set[int] = set()
    for p in legacy_geom_pairs:
        left_r, right_r = id2rec[int(p["left"])], id2rec[int(p["right"])]
        g2_r, leg_r = (left_r, right_r) if left_r["corpus"] == "g2_dev" else (right_r, left_r)
        g2_legacy_touch_ids.add(int(g2_r["id"]))
        legacy_pair_records.append({
            "g2_dev_id": int(g2_r["id"]),
            "g2_dev_source": g2_r["source"],
            "g2_dev_split": g2_r["split"],
            "g2_dev_class": g2_r["class_id"],
            "g2_dev_byte_sha256": g2_r["byte_sha256"],
            "legacy_id": int(leg_r["id"]),
            "legacy_source": leg_r["source"],
            "legacy_class": leg_r["class_id"],
            "legacy_byte_sha256": leg_r["byte_sha256"],
            "methods": p["methods"],
        })

    imtiaz_conflict_ids = sorted(
        int(r["id"]) for r in v4_records
        if r["corpus"] == "g2_dev" and r["source"] == "imtiaz" and r["label_conflict"] == "true"
    )
    imtiaz_legacy_ids = sorted(i for i in g2_legacy_touch_ids if id2rec[i]["source"] == "imtiaz")
    imtiaz_all_excluded = sorted(set(imtiaz_legacy_ids) | set(imtiaz_conflict_ids))
    if len(imtiaz_all_excluded) != 16:
        raise ValueError(f"Expected 16 total imtiaz exclusions (13 legacy + 3 conflicts), got {len(imtiaz_all_excluded)}")

    # 3. 20 sheikh_v1 healthy images matching rar (test.rar) in v4_pairs
    sheikh_rar_pairs = [p for p in v4_pairs if {p["left_corpus"], p["right_corpus"]} == {"sheikh_leaf", "rar"}]
    sheikh_hits_by_id: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for p in sheikh_rar_pairs:
        left_r, right_r = id2rec[int(p["left"])], id2rec[int(p["right"])]
        sh_r, rar_r = (left_r, right_r) if left_r["corpus"] == "sheikh_leaf" else (right_r, left_r)
        sheikh_hits_by_id[int(sh_r["id"])].append({
            "rar_id": int(rar_r["id"]),
            "rar_member": rar_r["member"],
            "rar_byte_sha256": rar_r["byte_sha256"],
            "methods": p["methods"],
            "dhash_distance": p["dhash_distance"],
        })
    if len(sheikh_hits_by_id) != 20:
        raise ValueError(f"Expected 20 unique sheikh_v1 healthy matches vs test.rar, got {len(sheikh_hits_by_id)}")

    sheikh_excluded = [
        {
            "id": sid,
            "member": id2rec[sid]["member"],
            "source_file": id2rec[sid]["source_file"],
            "class_id": id2rec[sid]["class_id"],
            "byte_sha256": id2rec[sid]["byte_sha256"],
            "rar_matches": sheikh_hits_by_id[sid],
        }
        for sid in sorted(sheikh_hits_by_id)
    ]

    # 4. P106 plantdoc_other_leaves mislabeled tomato Alternaria
    p106_rows = [
        r for r in v4_records
        if r["source"] == "plantdoc_other_leaves"
        and P106_ORIGINAL_SHA256 in {r["byte_sha256"], r["original_sha256"], r["expected_sha256"]}
    ]
    if len(p106_rows) != 1:
        raise ValueError(f"Expected 1 P106 plantdoc_other_leaves record, got {len(p106_rows)}")
    p106_rec = p106_rows[0]

    # 5. A2 samples vs newly indexed 210 plantdisease images
    a2_check = _check_a2_vs_plantdisease(v4_records, scratch_inventory_json, root=root)

    payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).isoformat(),
        "v4_images_csv": str(v4_images_csv.as_posix()),
        "v4_pairs_csv": str(v4_pairs_csv.as_posix()),
        "plantdisease_indexed": sum(1 for r in v4_records if r["corpus"] == "plantdisease"),
        "historical_35_components": {
            "count": len(components_payload),
            "g2_dev_cross_split_geometry_pairs": len(g2_cross_pairs),
            "g2_dev_endpoints": len(cross_endpoints),
            "rows_across_all_corpora": len(all_comp_records),
            "label_conflict_rows": total_comp_conflicts,
            "components": components_payload,
        },
        "legacy_14_geometry_pairs": {
            "pair_count": len(legacy_pair_records),
            "g2_dev_unique_rows": len(g2_legacy_touch_ids),
            "imtiaz_legacy_excluded": len(imtiaz_legacy_ids),
            "imtiaz_label_conflict_excluded": len(imtiaz_conflict_ids),
            "imtiaz_total_excluded": len(imtiaz_all_excluded),
            "imtiaz_excluded_ids": imtiaz_all_excluded,
            "imtiaz_excluded_byte_sha256s": [id2rec[i]["byte_sha256"] for i in imtiaz_all_excluded],
            "pairs": legacy_pair_records,
        },
        "sheikh_rar_exclusions": {
            "count": len(sheikh_excluded),
            "healthy_count_before": 500,
            "healthy_count_after": 500 - len(sheikh_excluded),
            "excluded_rows": sheikh_excluded,
        },
        "plantdoc_p106_exclusion": {
            "count": 1,
            "id": int(p106_rec["id"]),
            "corpus": p106_rec["corpus"],
            "source": p106_rec["source"],
            "class_id": p106_rec["class_id"],
            "source_file": p106_rec["source_file"],
            "original_sha256": p106_rec["original_sha256"],
            "byte_sha256": p106_rec["byte_sha256"],
            "reason": "Tomato Alternaria lesion image mislabeled as 'Potato leaf early blight' in PlantDoc other leaves.",
        },
        "a2_samples_vs_plantdisease": a2_check,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _find_holdout_collisions(
    v4_images_csv: Path,
    v4_pairs_csv: Path,
    candidate_start_id: int,
) -> list[dict[str, str]]:
    records = _read_csv(v4_images_csv)
    id2rec = {int(r["id"]): r for r in records}
    collisions: list[dict[str, str]] = []
    for pair in _read_csv(v4_pairs_csv):
        left_id, right_id = int(pair["left"]), int(pair["right"])
        if left_id < candidate_start_id and right_id < candidate_start_id:
            continue
        left_r, right_r = id2rec[left_id], id2rec[right_id]
        left_hold = left_r["corpus"] in PROTECTED_HOLDOUT_CORPORA
        right_hold = right_r["corpus"] in PROTECTED_HOLDOUT_CORPORA
        if not (left_hold or right_hold):
            continue
        # Any match between a non-holdout candidate and a protected holdout, or between two distinct holdout corpora, is a collision.
        if left_hold and right_hold and left_r["corpus"] == right_r["corpus"]:
            continue
        collisions.append({
            "left_id": str(left_id),
            "right_id": str(right_id),
            "left_corpus": left_r["corpus"],
            "right_corpus": right_r["corpus"],
            "left_source": left_r["source"],
            "right_source": right_r["source"],
            "methods": pair["methods"],
        })
    return collisions


def _self_check() -> None:
    """Assert-based self-check covering holdout collisions, Windows/absolute paths, and fail-closed candidate checks."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        imgs_csv = tmp_path / "images.csv"
        pairs_csv = tmp_path / "pairs.csv"
        write_rows(
            imgs_csv,
            [
                {"id": 0, "corpus": "plantdisease", "source": "pd"},
                {"id": 1, "corpus": "v3_candidate", "source": "fieldplant_v11"},
            ],
            ("id", "corpus", "source"),
        )
        write_rows(
            pairs_csv,
            [{"left": 0, "right": 1, "methods": "member_byte_equal"}],
            ("left", "right", "methods"),
        )
        hits = _find_holdout_collisions(imgs_csv, pairs_csv, candidate_start_id=1)
        assert len(hits) == 1 and hits[0]["left_corpus"] == "plantdisease"

        # 1. Test load_candidate_rows + ImageReader + build_hash_screen_v4 on Windows backslash & external absolute paths
        root_dir = tmp_path / "ws"
        ext_dir = tmp_path / "external_pool"
        (root_dir / "sub").mkdir(parents=True)
        ext_dir.mkdir(parents=True)
        img_rel = root_dir / "sub" / "rel.png"
        img_abs = ext_dir / "abs.png"
        Image.new("RGB", (32, 32), (10, 120, 30)).save(img_rel)
        Image.new("RGB", (32, 32), (200, 40, 15)).save(img_abs)
        sha_rel = hashlib.sha256(img_rel.read_bytes()).hexdigest()
        sha_abs = hashlib.sha256(img_abs.read_bytes()).hexdigest()

        v3_dir = tmp_path / "v3"
        v3_dir.mkdir()
        v3_imgs_csv = v3_dir / "images.csv"
        v3_pairs_csv = v3_dir / "pairs.csv"
        write_rows(
            v3_imgs_csv,
            [{
                "id": 0, "corpus": "g2_dev", "container": "c.zip", "member": "m.jpg", "split": "train",
                "source": "s", "class_id": "healthy", "group": "g", "expected_sha256": "",
                "original_sha256": "", "normalized_sha256": "", "split_block": "", "source_file": "",
                "source_id": "", "source_label": "", "domain": "field", "provenance_ref": "",
                "rights": "", "review_status": "", "width": "32", "height": "32",
                "byte_sha256": "0" * 64, "pixel_sha256": "1" * 64, "dhash128": "2" * 32,
                "verify_status": "matched", "decode_status": "decoded", "error": "",
                "participating_pairs": "0", "component": "", "label_conflict": "false",
                "decision": "exclude_pending_rights_labels_and_capture_review",
            }],
            IMAGE_FIELDS,
        )
        write_rows(v3_pairs_csv, [], PAIR_FIELDS)
        pd_rows = load_plantdisease_rows(DEFAULT_PLANTDISEASE_CSV, root=REPO_ROOT)

        valid_cand_csv = tmp_path / "valid_candidates.csv"
        write_rows(
            valid_cand_csv,
            [
                {
                    "path": "sub\\rel.png", "local_path": "sub\\rel.png", "sha256": sha_rel,
                    "class_id": "healthy", "source": "s", "group": "g1", "attribution": "ok",
                },
                {
                    "path": str(img_abs), "local_path": str(img_abs), "sha256": sha_abs,
                    "class_id": "early_blight", "source": "s", "group": "g2", "attribution": "ok",
                },
            ],
            ("path", "local_path", "sha256", "class_id", "source", "group", "attribution"),
        )
        loaded_valid, missing_valid = load_candidate_rows(valid_cand_csv, root=root_dir)
        assert len(loaded_valid) == 2 and missing_valid == 0
        assert loaded_valid[0].member == "sub/rel.png"
        assert loaded_valid[1].member == "abs.png"
        with ExitStack() as stack:
            reader = ImageReader(stack)
            assert len(reader.read(loaded_valid[0])) > 0
            assert len(reader.read(loaded_valid[1])) > 0

        rc_valid = main([
            "--phase", "candidates",
            "--v3-images", str(v3_imgs_csv),
            "--plantdisease-csv", str(DEFAULT_PLANTDISEASE_CSV),
            "--candidates", str(valid_cand_csv),
            "--output", str(tmp_path / "out_valid"),
        ])
        # Build with root_dir via build_hash_screen_v4 directly (main uses REPO_ROOT for local relative paths)
        assert rc_valid == 1  # relative sub\rel.png does not exist under REPO_ROOT -> fails closed!
        summary_valid = build_hash_screen_v4(v3_imgs_csv, pd_rows, loaded_valid, tmp_path / "out_direct_valid", root=root_dir)
        assert summary_valid["candidate_rows"] == 2

        # 2. Test fail-closed on unreadable, undecodable, and SHA-mismatched candidates
        corrupt_img = root_dir / "sub" / "corrupt.jpg"
        corrupt_img.write_bytes(b"not-an-image")
        bad_cases = [
            ("unreadable", "sub/does_not_exist.jpg", "a" * 64),
            ("undecodable", "sub/corrupt.jpg", hashlib.sha256(b"not-an-image").hexdigest()),
            ("sha_mismatch", "sub/rel.png", "f" * 64),
        ]
        for label, rel, expected_sha in bad_cases:
            bad_csv = tmp_path / f"bad_{label}.csv"
            write_rows(
                bad_csv,
                [{
                    "path": rel, "local_path": rel, "sha256": expected_sha,
                    "class_id": "healthy", "source": "s", "group": "g", "attribution": "ok",
                }],
                ("path", "local_path", "sha256", "class_id", "source", "group", "attribution"),
            )
            bad_rows, _ = load_candidate_rows(bad_csv, root=root_dir)
            failed = False
            try:
                build_hash_screen_v4(v3_imgs_csv, pd_rows, bad_rows, tmp_path / f"out_{label}", root=root_dir)
            except ValueError:
                failed = True
            assert failed, f"Expected fail-closed ValueError for {label}"
            assert not (tmp_path / f"out_{label}").exists()

        # Verify CLI --phase candidates returns non-zero when external absolute undecodable file is passed
        bad_abs = ext_dir / "bad_abs.jpg"
        bad_abs.write_bytes(b"corrupt")
        bad_abs_csv = tmp_path / "bad_abs.csv"
        write_rows(
            bad_abs_csv,
            [{
                "path": str(bad_abs), "local_path": str(bad_abs),
                "sha256": hashlib.sha256(b"corrupt").hexdigest(),
                "class_id": "healthy", "source": "s", "group": "g", "attribution": "ok",
            }],
            ("path", "local_path", "sha256", "class_id", "source", "group", "attribution"),
        )
        assert main([
            "--phase", "candidates",
            "--v3-images", str(v3_imgs_csv),
            "--plantdisease-csv", str(DEFAULT_PLANTDISEASE_CSV),
            "--candidates", str(bad_abs_csv),
            "--output", str(tmp_path / "out_cli_bad"),
        ]) == 1
    print("SELF_CHECK_OK")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build hash_screen_v4 and verify v3 deduplication gates.")
    parser.add_argument("--phase", choices=("baseline", "candidates", "self-check"), required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--candidates", type=Path, default=None)
    parser.add_argument("--v3-images", type=Path, default=DEFAULT_V3_IMAGES)
    parser.add_argument("--geom-pairs", type=Path, default=DEFAULT_GEOM_PAIRS)
    parser.add_argument("--gate-json", type=Path, default=DEFAULT_GATE_JSON)
    parser.add_argument("--plantdisease-csv", type=Path, default=DEFAULT_PLANTDISEASE_CSV)
    parser.add_argument("--scratch-inventory", type=Path, default=DEFAULT_SCRATCH_INVENTORY)
    args = parser.parse_args(argv)

    if args.phase == "self-check":
        _self_check()
        return 0

    plantdisease_rows = load_plantdisease_rows(args.plantdisease_csv, root=REPO_ROOT)

    if args.phase == "baseline":
        summary = build_hash_screen_v4(args.v3_images, plantdisease_rows, (), args.output, root=REPO_ROOT)
        closures = resolve_historical_closures(
            args.output / "images.csv",
            args.output / "pairs.csv",
            args.geom_pairs,
            args.gate_json,
            args.output / "historical-closures.json",
            scratch_inventory_json=args.scratch_inventory,
            root=REPO_ROOT,
        )
        counts = summary["counts"]
        assert isinstance(counts, dict)
        pd_rows = int(counts["plantdisease"]["rows"])
        print(
            f"PLANTDISEASE_INDEXED {pd_rows} · "
            f"HISTORICAL_35_COMPONENTS_CLOSED {closures['historical_35_components']['count']} · "
            f"LEGACY_14_PAIRS_EXCLUDED {closures['legacy_14_geometry_pairs']['pair_count']} · "
            f"SHEIKH_RAR_EXCLUDED {closures['sheikh_rar_exclusions']['count']} · "
            f"PLANTDOC_P106_EXCLUDED {closures['plantdoc_p106_exclusion']['count']}"
        )
        a2 = closures["a2_samples_vs_plantdisease"]
        print(f"A2_VS_PLANTDISEASE_MATCHES {a2['matches_found']} (CHECKED {a2['a2_samples_checked']})")
        return 0

    if args.candidates is None:
        parser.error("--candidates is required for --phase candidates")
    candidate_rows, missing_attribution = load_candidate_rows(args.candidates, root=REPO_ROOT)
    v3_count = len(_read_csv(args.v3_images))
    candidate_start_id = v3_count + len(plantdisease_rows)
    try:
        build_hash_screen_v4(args.v3_images, plantdisease_rows, candidate_rows, args.output, root=REPO_ROOT)
    except ValueError as exc:
        print(f"CANDIDATE_VALIDATION_ERROR: {exc}", file=sys.stderr)
        return 1
    collisions = _find_holdout_collisions(args.output / "images.csv", args.output / "pairs.csv", candidate_start_id)
    report = {
        "schema_version": 1,
        "checked_utc": datetime.now(UTC).isoformat(),
        "candidates_csv": str(args.candidates.as_posix()),
        "candidate_rows": len(candidate_rows),
        "zero_holdout_collisions": len(collisions) == 0,
        "holdout_collision_count": len(collisions),
        "missing_attribution": missing_attribution,
        "collisions": collisions,
    }
    (args.output / "candidate-screen-report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"ZERO_HOLDOUT_COLLISIONS {'true' if not collisions else 'false'} ({len(collisions)} collisions)")
    print(f"MISSING_ATTRIBUTION {missing_attribution}")
    return 1 if (collisions or missing_attribution > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())
