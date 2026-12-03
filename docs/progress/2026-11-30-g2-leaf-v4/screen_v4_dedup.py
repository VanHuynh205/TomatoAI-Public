"""Build hash_screen_v5 (7-holdout hash + SIFT/RANSAC dedup) for G2-Leaf v4."""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.g2_leaf_screen import (
    DHASH_DISTANCE,
    IMAGE_FIELDS,
    ORIENTATIONS,
    PAIR_FIELDS,
    Fingerprint,
    Geometry,
    HashIndex,
    ImageReader,
    ImageRow,
    crop_evidence,
    decision_columns,
    fingerprint,
    geometry_features,
    run_hash_screen,
    tar_images,
    write_rows,
    write_summary,
)

DEFAULT_V4_FULL_IMAGES = REPO_ROOT / ".scratch/g2-leaf-v3-20261129/hash_screen_v4_full/images.csv"
DEFAULT_V3_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v3-20261129/manifests/train-val-calib-v3.csv"
DEFAULT_PROGRESS_DIR = Path(__file__).resolve().parent
DEFAULT_CANDIDATE_CSVS: tuple[Path, ...] = (
    DEFAULT_PROGRESS_DIR / "qa-scidb-accepted.csv",
    DEFAULT_PROGRESS_DIR / "qa-mendeley-accepted.csv",
    DEFAULT_PROGRESS_DIR / "qa-hard-oos-accepted.csv",
)
DEFAULT_YLCV_HOLDOUT_CSV = DEFAULT_PROGRESS_DIR / "ylcv-clean-holdout-staging.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/hash_screen_v5"

PROTECTED_HOLDOUT_CORPORA: frozenset[str] = frozenset({
    "legacy",
    "external",
    "plantdisease",
    "slif",
    "rar",
    "new_unseen_holdout",
    "ylcv_clean_holdout",
})
EXPECTED_HOLDOUT_COUNTS: dict[str, int] = {
    "legacy": 2647,
    "external": 460,
    "plantdisease": 210,
    "slif": 21,
    "rar": 229,
    "new_unseen_holdout": 211,
    "ylcv_clean_holdout": 15,
}
# All web / Google Search / Group B / Hard OOS sources get SIFT/RANSAC screening against all 7 holdouts.
GEOM_SCREEN_SOURCES: frozenset[str] = frozenset({
    "potatomato_2026",
    "sls_inat_ccbync",
    "lb_inat_group_a",
    "lb_wikimedia_expanded",
    "ylcv_digigreen_2026",
    "ylcv_eppo_tylcv0",
    "ylcv_inat_begomovirus",
})


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [{k: "" if v is None else str(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def _resolve_local_path(raw_path: str, root: Path) -> Path:
    path = Path(raw_path.replace("\\", "/"))
    return path if path.is_absolute() else root / path


def _safe_member(container: Path, root: Path) -> str:
    if container.is_relative_to(root):
        rel = container.relative_to(root).as_posix()
        if rel and rel != "." and ".." not in Path(rel).parts:
            return rel
    return container.name or "invalid"


def _row_from_record(rec: dict[str, str], root: Path) -> ImageRow:
    container = _resolve_local_path(rec["container"], root)
    return ImageRow(
        corpus=rec["corpus"],
        container=container,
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


def load_v4_rows(
    csv_paths: Sequence[Path],
    *,
    corpus: str,
    default_split: str,
    root: Path = REPO_ROOT,
) -> tuple[list[ImageRow], list[dict[str, str]], int]:
    """Load candidate or holdout rows from one or more QA-accepted CSVs."""
    rows: list[ImageRow] = []
    raw_rows: list[dict[str, str]] = []
    missing_attribution = 0
    for csv_path in csv_paths:
        for idx, raw in enumerate(_read_csv(csv_path), start=2):
            if not raw.get("attribution", "").strip() or not raw.get("license", "").strip():
                missing_attribution += 1
            local_rel = (raw.get("local_path") or raw.get("path") or "").strip()
            container = _resolve_local_path(local_rel, root)
            split = raw.get("role_hint", "").strip() or default_split
            rows.append(
                ImageRow(
                    corpus=corpus,
                    container=container,
                    member=_safe_member(container, root),
                    split=split,
                    source=raw["source"],
                    class_id=raw["class_id"],
                    group=raw.get("split_block") or raw["group"],
                    expected_sha256=raw.get("sha256", ""),
                    original_sha256=raw.get("original_sha256", ""),
                    normalized_sha256=raw.get("normalized_sha256", ""),
                    split_block=raw.get("split_block", ""),
                    source_file=raw.get("source_file", ""),
                    source_id=raw.get("source_id", ""),
                    source_label=raw.get("source_label", ""),
                    domain=raw.get("domain", ""),
                    provenance_ref=f"{csv_path.name}:{idx}",
                    rights=raw.get("license", ""),
                    review_status=raw.get("qa_verdict", ""),
                )
            )
            raw_rows.append(raw)
    return rows, raw_rows, missing_attribution


def _buffer_rar_images(rar_path: Path) -> dict[tuple[Path, str], bytes]:
    """Stream test.rar read-only via Windows bsdtar without modifying or extracting to disk."""
    proc = subprocess.run(
        ["tar", "-cf", "-", f"@{rar_path.as_posix()}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to stream {rar_path}: {proc.stderr.decode('utf-8', 'replace')}")
    buffered: dict[tuple[Path, str], bytes] = {}
    for name, data in tar_images(io.BytesIO(proc.stdout)):
        buffered[(rar_path, name)] = data
    return buffered


def _sift_ransac_screen(
    all_rows: Sequence[ImageRow],
    holdout_indices: Sequence[int],
    query_indices: Sequence[int],
    *,
    buffered: dict[tuple[Path, str], bytes],
) -> list[dict[str, object]]:
    """Run FLANN + SIFT/RANSAC (normal + mirror) for query_indices against all 7 holdouts."""
    if not holdout_indices or not query_indices:
        return []

    hold_geoms: dict[int, Geometry] = {}
    query_geoms: dict[int, Geometry] = {}
    query_geoms_m: dict[int, Geometry] = {}

    with ExitStack() as resources:
        reader = ImageReader(resources, buffered)
        for h_idx in holdout_indices:
            try:
                raw = reader.read(all_rows[h_idx])
                hold_geoms[h_idx] = geometry_features(raw, mirror=False)
            except (ValueError, OSError, KeyError, cv2.error):
                continue
        for q_idx in query_indices:
            try:
                raw = reader.read(all_rows[q_idx])
                query_geoms[q_idx] = geometry_features(raw, mirror=False)
            except (ValueError, OSError, KeyError, cv2.error):
                continue
            try:
                query_geoms_m[q_idx] = geometry_features(raw, mirror=True)
            except (ValueError, OSError, KeyError, cv2.error):
                pass

    valid_hold = sorted(hold_geoms)
    if not valid_hold or not query_geoms:
        return []

    # Prefilter with up to 200 descriptors/image in FLANN (k=4), then run full 600-keypoint RANSAC crop_evidence.
    flann_cap = 200
    desc_list = [hold_geoms[i].descriptors[:flann_cap] for i in valid_hold]
    idx_map = np.concatenate([np.full(len(d), i, dtype=np.int32) for i, d in zip(valid_hold, desc_list, strict=True)])
    all_desc = np.vstack(desc_list).astype(np.float32)
    flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 24})
    flann.add([all_desc])
    flann.train()
    k_nbrs = min(4, len(all_desc))

    cand_pairs: set[tuple[int, int]] = set()
    for q_idx in sorted(query_geoms):
        q_row = all_rows[q_idx]
        for qg in (query_geoms[q_idx], query_geoms_m.get(q_idx)):
            if qg is None:
                continue
            votes: Counter[int] = Counter()
            for nbrs in flann.knnMatch(qg.descriptors[:flann_cap], k=k_nbrs):
                seen: set[int] = set()
                for m in nbrs:
                    h_idx = int(idx_map[m.trainIdx])
                    if h_idx == q_idx:
                        continue
                    # Skip same-holdout comparisons for ylcv_clean_holdout vs itself.
                    if all_rows[h_idx].corpus == q_row.corpus:
                        continue
                    if h_idx not in seen:
                        seen.add(h_idx)
                        votes[h_idx] += 1
            for h_idx, cnt in votes.most_common(8):
                if cnt >= 5:
                    left, right = (h_idx, q_idx) if h_idx < q_idx else (q_idx, h_idx)
                    cand_pairs.add((left, right))

    geom_pairs: list[dict[str, object]] = []
    for left, right in sorted(cand_pairs):
        a, b = all_rows[left], all_rows[right]
        g_left = hold_geoms.get(left) or query_geoms.get(left)
        g_right = hold_geoms.get(right) or query_geoms.get(right)
        if g_left is None or g_right is None:
            continue
        ev = crop_evidence(g_left, g_right)
        orient = "normal"
        if ev is None and right in query_geoms_m:
            ev = crop_evidence(g_left, query_geoms_m[right])
            orient = "mirror"
        elif ev is None and left in query_geoms_m:
            ev = crop_evidence(query_geoms_m[left], g_right)
            orient = "mirror"
        if ev is not None:
            geom_pairs.append({
                "left": left,
                "right": right,
                "methods": "sift_ransac_geometry",
                "dhash_distance": "",
                "orientation": orient,
                "label_disagreement": str(bool(a.class_id and b.class_id and a.class_id != b.class_id)).lower(),
                "left_corpus": a.corpus,
                "right_corpus": b.corpus,
                "left_split": a.split,
                "right_split": b.split,
                "left_class": a.class_id,
                "right_class": b.class_id,
            })
    return geom_pairs


def _cross_and_new_hash_pairs(
    all_rows: Sequence[ImageRow],
    all_fps: Sequence[Fingerprint | None],
    all_bytes: Sequence[str],
    base_count: int,
) -> list[dict[str, object]]:
    image_hashes = HashIndex(all_fps)
    pair_hits: dict[int, dict[int, dict[str, int | bool | str]]] = defaultdict(dict)
    for query in range(base_count, len(all_rows)):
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
    for i, row in enumerate(all_rows):
        if all_bytes[i]:
            raw_idx[all_bytes[i]].append(i)
        if row.original_sha256:
            orig_idx[row.original_sha256].append(i)

    evidence: dict[tuple[int, int], set[str]] = defaultdict(set)
    for left, targets in pair_hits.items():
        for right, hit in targets.items():
            if right < base_count:
                continue
            if hit["pixel"]:
                evidence[left, right].add("exif_rgb_pixel_equal")
            if "dhash_distance" in hit:
                evidence[left, right].add("orientation_dhash128_le4")

    for right in range(base_count, len(all_rows)):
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


def build_hash_screen_v5(
    base_images_csv: Path,
    v3_manifest_csv: Path,
    ylcv_holdout_csv: Path,
    candidate_csvs: Sequence[Path],
    output_dir: Path,
    *,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Run 7-holdout hash + SIFT/RANSAC dedup screen and emit hash_screen_v5 artifacts."""
    if output_dir.exists() or output_dir.is_symlink():
        raise FileExistsError(output_dir)

    base_pairs_csv = base_images_csv.with_name("pairs.csv")
    base_summary_json = base_images_csv.with_name("summary.json")
    base_records = _read_csv(base_images_csv)
    base_pairs: list[dict[str, object]] = [dict(p) for p in _read_csv(base_pairs_csv)]
    v3_rows = _read_csv(v3_manifest_csv)
    v3_shas: set[str] = set()
    for r in v3_rows:
        for col in ("sha256", "original_sha256"):
            val = r.get(col, "").strip()
            if val:
                v3_shas.add(val)

    ylcv_rows, _ylcv_raw, ylcv_missing_attr = load_v4_rows(
        [ylcv_holdout_csv], corpus="ylcv_clean_holdout", default_split="ylcv_clean_holdout", root=root
    )
    cand_rows, cand_raw, cand_missing_attr = load_v4_rows(
        candidate_csvs, corpus="v4_candidate", default_split="candidate", root=root
    )
    missing_attribution = ylcv_missing_attr + cand_missing_attr
    new_rows = [*ylcv_rows, *cand_rows]

    with tempfile.TemporaryDirectory() as tmp_dir:
        stage_dir = Path(tmp_dir) / "v4_new"
        run_hash_screen(new_rows, reference_count=len(ylcv_rows), output=stage_dir, root=root)
        new_records = _read_csv(stage_dir / "images.csv")

    bad_holdout = [
        r for r in new_records[: len(ylcv_rows)]
        if r["error"] != "" or r["decode_status"] != "decoded" or r["verify_status"] == "mismatch"
    ]
    if bad_holdout:
        raise ValueError(f"Unreadable/undecodable ylcv_clean_holdout rows ({len(bad_holdout)}): {bad_holdout[:5]}")

    new_fps: list[Fingerprint | None] = []
    with ExitStack() as resources:
        reader = ImageReader(resources)
        for row, rec in zip(new_rows, new_records, strict=True):
            if rec["decode_status"] != "decoded" or rec["error"]:
                new_fps.append(None)
            else:
                new_fps.append(fingerprint(reader.read(row)))

    base_image_rows = [_row_from_record(r, root) for r in base_records]
    base_fps = [_fp_from_record(r) for r in base_records]
    base_bytes = [r["byte_sha256"] for r in base_records]
    base_count = len(base_records)

    all_rows = [*base_image_rows, *new_rows]
    all_fps = [*base_fps, *new_fps]
    all_bytes = [*base_bytes, *(r["byte_sha256"] for r in new_records)]
    all_records_raw = [*base_records, *new_records]
    all_scan_errors = {i for i, r in enumerate(all_records_raw) if r["error"]}

    # Verify all 7 holdout counts
    holdout_counts = Counter(r.corpus for r in all_rows if r.corpus in PROTECTED_HOLDOUT_CORPORA)
    for corpus_name, expected in EXPECTED_HOLDOUT_COUNTS.items():
        if holdout_counts[corpus_name] != expected:
            raise ValueError(f"Holdout {corpus_name!r} expected {expected} rows, got {holdout_counts[corpus_name]}")

    new_hash_pairs = _cross_and_new_hash_pairs(all_rows, all_fps, all_bytes, base_count)

    # SIFT/RANSAC geometric screening on web / Group B / Hard OOS / ylcv_clean_holdout vs all 7 holdouts
    rar_containers = {r.container for r in all_rows if r.corpus == "rar"}
    buffered: dict[tuple[Path, str], bytes] = {}
    for rar_path in rar_containers:
        buffered.update(_buffer_rar_images(rar_path))

    holdout_indices = [i for i, r in enumerate(all_rows) if r.corpus in PROTECTED_HOLDOUT_CORPORA]
    cand_start = base_count + len(ylcv_rows)
    geom_query_indices: list[int] = list(range(base_count, cand_start))
    for offset, raw_c in enumerate(cand_raw):
        idx = cand_start + offset
        if raw_c["source"] in GEOM_SCREEN_SOURCES or bool(raw_c.get("oos_bucket", "").strip()):
            geom_query_indices.append(idx)

    geom_pairs = _sift_ransac_screen(all_rows, holdout_indices, geom_query_indices, buffered=buffered)

    # Merge hash + geometry pairs cleanly (combining methods if same (left, right))
    pair_map: dict[tuple[int, int], dict[str, object]] = {}
    for p in new_hash_pairs:
        pair_map[(int(str(p["left"])), int(str(p["right"])))] = p
    for gp in geom_pairs:
        key = (int(str(gp["left"])), int(str(gp["right"])))
        if key in pair_map:
            existing_methods = set(str(pair_map[key]["methods"]).split("|"))
            existing_methods.add("sift_ransac_geometry")
            pair_map[key]["methods"] = "|".join(sorted(existing_methods))
        else:
            pair_map[key] = gp

    new_pairs_combined = [pair_map[k] for k in sorted(pair_map)]
    merged_pairs: list[dict[str, object]] = [*base_pairs, *new_pairs_combined]

    # Check ylcv_clean_holdout leak-freeness against v3 manifest and other 6 holdouts
    ylcv_leaks: list[dict[str, object]] = []
    for p in new_pairs_combined:
        l_idx, r_idx = int(str(p["left"])), int(str(p["right"]))
        l_row, r_row = all_rows[l_idx], all_rows[r_idx]
        if "ylcv_clean_holdout" not in (l_row.corpus, r_row.corpus):
            continue
        other_idx = r_idx if l_row.corpus == "ylcv_clean_holdout" else l_idx
        other_row = all_rows[other_idx]
        other_sha = all_bytes[other_idx]
        if other_row.corpus in PROTECTED_HOLDOUT_CORPORA - {"ylcv_clean_holdout"} or other_sha in v3_shas:
            ylcv_leaks.append({
                "left": l_idx,
                "right": r_idx,
                "other_corpus": other_row.corpus,
                "other_source": other_row.source,
                "methods": p["methods"],
            })

    # Classify candidate drops: decode/pixel_limit errors, holdout collisions, v3 duplicates, and internal duplicates
    dropped_reasons: dict[int, list[str]] = defaultdict(list)
    drop_details: list[dict[str, object]] = []
    for offset, raw_c in enumerate(cand_raw):
        idx = cand_start + offset
        rec = new_records[len(ylcv_rows) + offset]
        if rec["decode_status"] != "decoded" or rec["error"]:
            reason = f"decode_or_pixel_limit:{rec['error'] or rec['decode_status']}"
            dropped_reasons[idx].append(reason)
            drop_details.append({"candidate_idx": idx, "source": raw_c["source"], "member": all_rows[idx].member, "reason": reason, "matched_id": -1, "matched_corpus": ""})
    for p in new_pairs_combined:
        l_idx, r_idx = int(str(p["left"])), int(str(p["right"]))
        l_row, r_row = all_rows[l_idx], all_rows[r_idx]
        if r_idx >= cand_start:
            # Candidate on right
            if l_row.corpus in PROTECTED_HOLDOUT_CORPORA:
                reason = f"holdout_collision:{l_row.corpus}:{p['methods']}"
                dropped_reasons[r_idx].append(reason)
                drop_details.append({"candidate_idx": r_idx, "source": r_row.source, "member": r_row.member, "reason": reason, "matched_id": l_idx, "matched_corpus": l_row.corpus})
            elif l_idx < base_count and (all_bytes[l_idx] in v3_shas or l_row.original_sha256 in v3_shas):
                reason = f"v3_manifest_duplicate:{l_row.source}:{p['methods']}"
                dropped_reasons[r_idx].append(reason)
                drop_details.append({"candidate_idx": r_idx, "source": r_row.source, "member": r_row.member, "reason": reason, "matched_id": l_idx, "matched_corpus": l_row.corpus})
            elif l_idx >= cand_start and l_idx not in dropped_reasons:
                reason = f"internal_candidate_duplicate:{l_row.source}:{p['methods']}"
                dropped_reasons[r_idx].append(reason)
                drop_details.append({"candidate_idx": r_idx, "source": r_row.source, "member": r_row.member, "reason": reason, "matched_id": l_idx, "matched_corpus": l_row.corpus})
        elif l_idx >= cand_start and r_row.corpus in PROTECTED_HOLDOUT_CORPORA:
            reason = f"holdout_collision:{r_row.corpus}:{p['methods']}"
            dropped_reasons[l_idx].append(reason)
            drop_details.append({"candidate_idx": l_idx, "source": l_row.source, "member": l_row.member, "reason": reason, "matched_id": r_idx, "matched_corpus": r_row.corpus})

    # Build accepted deduped candidate list with computed sha256
    accepted_candidates: list[dict[str, str]] = []
    dropped_by_category: Counter[str] = Counter()
    dropped_by_source: Counter[str] = Counter()
    for offset, raw_c in enumerate(cand_raw):
        idx = cand_start + offset
        if idx in dropped_reasons:
            dropped_by_source[raw_c["source"]] += 1
            first_cat = dropped_reasons[idx][0].split(":", 1)[0]
            dropped_by_category[first_cat] += 1
            continue
        enriched = dict(raw_c)
        enriched["sha256"] = all_bytes[idx]
        enriched["pixel_sha256"] = new_records[len(ylcv_rows) + offset]["pixel_sha256"]
        accepted_candidates.append(enriched)

    # Verify ZERO holdout collisions remain in accepted_candidates (and ylcv_clean_holdout has 0 leaks)
    accepted_indices = {cand_start + offset for offset in range(len(cand_raw)) if (cand_start + offset) not in dropped_reasons}
    remaining_holdout_collisions = 0
    for p in new_pairs_combined:
        l_idx, r_idx = int(str(p["left"])), int(str(p["right"]))
        l_corp, r_corp = all_rows[l_idx].corpus, all_rows[r_idx].corpus
        if (l_idx in accepted_indices and r_corp in PROTECTED_HOLDOUT_CORPORA) or (
            r_idx in accepted_indices and l_corp in PROTECTED_HOLDOUT_CORPORA
        ):
            remaining_holdout_collisions += 1

    decisions = decision_columns(all_rows, merged_pairs, all_scan_errors)
    merged_records: list[dict[str, object]] = []
    for idx, (rec, dec) in enumerate(zip(all_records_raw, decisions, strict=True)):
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
    if base_summary_json.is_file():
        base_sum = json.loads(base_summary_json.read_text(encoding="utf-8"))
        input_pins = dict(base_sum.get("input_pins", {}))

    summary: dict[str, Any] = {
        "schema_version": 1,
        "status": "screened_v5_deduped",
        "checked_utc": datetime.now(UTC).isoformat(),
        "reference_rows": base_count + len(ylcv_rows),
        "candidate_rows_input": len(cand_rows),
        "candidate_rows_dropped": len(dropped_reasons),
        "candidate_rows_accepted": len(accepted_candidates),
        "total_rows": len(merged_records),
        "protected_holdout_counts": dict(sorted(holdout_counts.items())),
        "ylcv_clean_holdout_leaks": ylcv_leaks,
        "sift_ransac_queries_checked": len(geom_query_indices),
        "sift_ransac_pairs_found": len(geom_pairs),
        "dropped_by_category": dict(sorted(dropped_by_category.items())),
        "dropped_by_source": dict(sorted(dropped_by_source.items())),
        "drop_details": drop_details,
        "ZERO_HOLDOUT_COLLISIONS": remaining_holdout_collisions == 0 and len(ylcv_leaks) == 0,
        "MISSING_ATTRIBUTION": missing_attribution,
        "counts": {k: dict(v) for k, v in counts.items()},
        "pairs": len(merged_pairs),
        "new_pairs_v5": len(new_pairs_combined),
        "pair_label_disagreements": sum(p["label_disagreement"] == "true" for p in merged_pairs),
        "pair_methods": dict(Counter(m for p in merged_pairs for m in str(p["methods"]).split("|"))),
        "input_pins": input_pins,
        "pixel_hash_convention": "EXIF/RGB; SHA256 of RGB\\0<width>x<height>\\0 + pixels",
        "orientations": [name for name, _ in ORIENTATIONS],
        "dhash_max_distance": DHASH_DISTANCE,
    }

    output_dir.mkdir(parents=True)
    write_rows(output_dir / "images.csv", merged_records, IMAGE_FIELDS)
    write_rows(output_dir / "pairs.csv", merged_pairs, PAIR_FIELDS)
    write_summary(output_dir / "summary.json", summary)

    # Also write deduped accepted candidates CSV for build_v4_manifests.py
    cand_fields = (
        "local_path", "class_id", "oos_bucket", "source", "domain", "group", "split_block",
        "source_file", "source_id", "source_label", "license", "attribution", "label_basis",
        "qa_verdict", "role_hint", "sha256", "pixel_sha256",
    )
    write_rows(
        output_dir / "v4-candidates-deduped.csv",
        [{k: r.get(k, "") for k in cand_fields} for r in accepted_candidates],
        cand_fields,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run hash_screen_v5 (7-holdout hash + SIFT/RANSAC dedup).")
    parser.add_argument("--base-images", type=Path, default=DEFAULT_V4_FULL_IMAGES)
    parser.add_argument("--v3-manifest", type=Path, default=DEFAULT_V3_MANIFEST)
    parser.add_argument("--ylcv-holdout", type=Path, default=DEFAULT_YLCV_HOLDOUT_CSV)
    parser.add_argument("--candidates", type=Path, nargs="+", default=list(DEFAULT_CANDIDATE_CSVS))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    summary = build_hash_screen_v5(
        args.base_images,
        args.v3_manifest,
        args.ylcv_holdout,
        args.candidates,
        args.output,
        root=REPO_ROOT,
    )
    print(json.dumps({
        "protected_holdout_counts": summary["protected_holdout_counts"],
        "candidate_rows_input": summary["candidate_rows_input"],
        "candidate_rows_dropped": summary["candidate_rows_dropped"],
        "candidate_rows_accepted": summary["candidate_rows_accepted"],
        "sift_ransac_queries_checked": summary["sift_ransac_queries_checked"],
        "sift_ransac_pairs_found": summary["sift_ransac_pairs_found"],
        "dropped_by_category": summary["dropped_by_category"],
        "dropped_by_source": summary["dropped_by_source"],
        "ylcv_clean_holdout_leaks": len(summary["ylcv_clean_holdout_leaks"]),
        "ZERO_HOLDOUT_COLLISIONS": summary["ZERO_HOLDOUT_COLLISIONS"],
        "MISSING_ATTRIBUTION": summary["MISSING_ATTRIBUTION"],
    }, indent=2))
    return 0 if summary["ZERO_HOLDOUT_COLLISIONS"] and summary["MISSING_ATTRIBUTION"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
