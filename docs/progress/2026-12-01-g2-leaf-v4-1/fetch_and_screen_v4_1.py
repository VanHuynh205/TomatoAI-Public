"""Fail-closed hash_screen_v6 (7 holdouts + historical val_select/val_calib + cross-candidate dedup) for G2-Leaf v4.1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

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
    tar_images,
)

PROGRESS_DIR = Path(__file__).resolve().parent
SCRATCH_ROOT = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201"
DEFAULT_HOLDOUT_LOCK = PROGRESS_DIR / "holdout-reference-lock-v4-1.json"
DEFAULT_V5_IMAGES = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/hash_screen_v5/images.csv"
DEFAULT_V4_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv"
DEFAULT_WAVE2_QA = SCRATCH_ROOT / "qa_decisions_wave2.csv"
DEFAULT_RF_QA = PROGRESS_DIR / "qa-roboflow-488-decisions.csv"
DEFAULT_RF_PROV = PROGRESS_DIR / "rf-provenance-map.csv"
DEFAULT_RF_DECISION = PROGRESS_DIR / "rf-s1-s2-decision.json"
DEFAULT_OUT_DIR = SCRATCH_ROOT / "hash_screen_v6"
DEFAULT_STAGING_CSV = PROGRESS_DIR / "staging-v4-1-accepted.csv"
DEFAULT_SUMMARY_JSON = PROGRESS_DIR / "hash-screen-v6-summary.json"

STAGING_FIELDS: tuple[str, ...] = (
    "provider",
    "source",
    "source_record_id",
    "class_id",
    "domain",
    "split_hint",
    "split_block",
    "oos_bucket",
    "pathogen_taxon",
    "host_taxon",
    "obs_id",
    "session_group",
    "path",
    "sha256_raw",
    "sha256_cropped",
    "license",
    "attribution",
)

BANNED_SOURCES: frozenset[str] = frozenset({
    "bugwood_p1_bs",
    "plantwild_v2_bs",
    "tlid_v2",
    "lb_sfld_2026",
    "InriaXagriscienceFM",
    "Rajesh2058k",
    "PlantTom",
    "BaSPaC",
})

PROTECTED_HOLDOUT_CORPORA: tuple[str, ...] = (
    "legacy",
    "external",
    "plantdisease",
    "new_unseen_holdout",
    "ylcv_clean_holdout",
    "slif",
    "rar",
)

STAGES: tuple[str, ...] = (
    "byte_sha256_raw_and_cropped",
    "pixel_hash",
    "dhash128_8orient_le4",
    "sift_ransac",
    "cross_candidate_dedup",
)

RF_PATHOGEN_BY_CLASS: dict[str, str] = {
    "bacterial_spot": "Xanthomonas spp.",
    "septoria_leaf_spot": "Septoria lycopersici",
    "yellow_leaf_curl": "Tomato yellow leaf curl virus",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [{k: "" if v is None else str(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def _write_csv_atomic(path: Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    os.replace(tmp, path)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _resolve_local_path(raw_path: str, root: Path) -> Path:
    path = Path(raw_path.replace("\\", "/"))
    return path if path.is_absolute() else root / path


def _safe_member(container: Path, root: Path) -> str:
    if container.is_relative_to(root):
        rel = container.relative_to(root).as_posix()
        if rel and rel != "." and ".." not in Path(rel).parts:
            return rel
    return container.name or "invalid"


def _buffer_rar_images(rar_path: Path) -> dict[tuple[Path, str], bytes]:
    proc = subprocess.run(
        ["tar", "-cf", "-", f"@{rar_path.as_posix()}"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to stream {rar_path}: {proc.stderr.decode('utf-8', 'replace')}")
    return {(rar_path, name): data for name, data in tar_images(io.BytesIO(proc.stdout))}


def _compute_fp_and_sift(
    data: bytes,
    *,
    need_mirror: bool,
) -> tuple[Fingerprint, Geometry | None, Geometry | None, bool]:
    """Compute fingerprint and SIFT geometry; never swallow decode or OpenCV errors."""
    fp = fingerprint(data)
    low_kp = False
    try:
        geom = geometry_features(data, mirror=False)
    except ValueError as exc:
        if str(exc) != "insufficient_features":
            raise
        geom = None
        low_kp = True
    geom_m: Geometry | None = None
    if need_mirror and geom is not None:
        try:
            geom_m = geometry_features(data, mirror=True)
        except ValueError as exc:
            if str(exc) != "insufficient_features":
                raise
            geom_m = None
    return fp, geom, geom_m, low_kp


def _load_candidates(
    wave2_qa_csv: Path,
    rf_qa_csv: Path,
    rf_prov_csv: Path,
    rf_decision_json: Path,
) -> tuple[list[dict[str, str]], int]:
    """Load all qa_verdict==keep candidates from Wave 2 and local Roboflow (joined with provenance)."""
    rf_decision = json.loads(rf_decision_json.read_text(encoding="utf-8"))
    if rf_decision.get("selected_mode") != "S1":
        raise ValueError(f"Unsupported rf-s1-s2-decision selected_mode={rf_decision.get('selected_mode')!r}")

    prov_by_sha: dict[str, dict[str, str]] = {}
    for row in _read_csv(rf_prov_csv):
        sha = row["sha256_crop"].strip()
        if sha in prov_by_sha:
            raise ValueError(f"Duplicate sha256_crop in rf-provenance-map.csv: {sha}")
        prov_by_sha[sha] = row

    candidates: list[dict[str, str]] = []
    missing_attribution = 0

    for row in _read_csv(wave2_qa_csv):
        if row.get("qa_verdict", "").strip().lower() != "keep":
            continue
        item = {k: row.get(k, "").strip() for k in STAGING_FIELDS}
        item["path"] = item["path"].replace("\\", "/")
        if not item["license"] or not item["attribution"]:
            missing_attribution += 1
        candidates.append(item)

    for row in _read_csv(rf_qa_csv):
        if row.get("qa_verdict", "").strip().lower() != "keep":
            continue
        sha_crop = row["sha256_crop"].strip()
        prov = prov_by_sha.get(sha_crop)
        if prov is None or prov.get("provenance_status", "").strip() != "verified":
            raise ValueError(f"Roboflow kept candidate missing verified provenance: {sha_crop}")
        parent_sha = prov.get("parent_sha256_raw", "").strip()
        if len(parent_sha) != 64:
            raise ValueError(f"Roboflow kept candidate invalid parent_sha256_raw: {sha_crop}")
        src = row["source"].strip()
        cls_id = row["class_id"].strip()
        split_block = (
            "tomatoyolo12_crops:train_cohort"
            if src == "tomatoyolo12_crops"
            else "ict_designed:train_cohort"
        )
        item = {
            "provider": "roboflow_universe",
            "source": src,
            "source_record_id": prov["source_record_id"].strip(),
            "class_id": cls_id,
            "domain": row["assigned_domain"].strip(),
            "split_hint": "train_only",
            "split_block": split_block,
            "oos_bucket": "",
            "pathogen_taxon": RF_PATHOGEN_BY_CLASS.get(cls_id, ""),
            "host_taxon": "Solanum lycopersicum",
            "obs_id": "",
            "session_group": prov["session_group"].strip(),
            "path": row["path"].strip().replace("\\", "/"),
            "sha256_raw": parent_sha,
            "sha256_cropped": sha_crop,
            "license": row["license"].strip(),
            "attribution": row["attribution"].strip(),
        }
        if not item["license"] or not item["attribution"]:
            missing_attribution += 1
        candidates.append(item)

    return candidates, missing_attribution


def _check_hard_block(cand: Mapping[str, str], hard_blocks: Mapping[str, Any]) -> str | None:
    """Return hard-block reason if candidate violates EPPO/DigiGreen/iNat/Blocklist rules."""
    src = cand["source"]
    if src in BANNED_SOURCES:
        return f"banned_source:{src}"
    rec_id = cand["source_record_id"]
    path_str = cand["path"]
    obs_id = cand["obs_id"]
    eppo_ids = {str(x).strip() for x in hard_blocks.get("eppo_ids", ())}
    digigreen_files = {str(x).strip().lower() for x in hard_blocks.get("digigreen_files", ())}
    inat_obs_ids = {str(x).strip() for x in hard_blocks.get("inat_obs_ids", ())}

    if "eppo" in src.lower():
        for eid in eppo_ids:
            if rec_id == eid or f"/{eid}." in path_str or f"_{eid}." in path_str or path_str.endswith(f"/{eid}"):
                return f"hard_block_eppo_id:{eid}"
    if "digigreen" in src.lower():
        fname = Path(path_str).name.lower()
        if fname in digigreen_files or rec_id.lower() in digigreen_files:
            return f"hard_block_digigreen_file:{fname}"
    if obs_id and obs_id in inat_obs_ids:
        return f"hard_block_inat_obs_id:{obs_id}"
    for oid in inat_obs_ids:
        if rec_id == oid or f"inat_{oid}" in cand["split_block"]:
            return f"hard_block_inat_obs_id:{oid}"
    return None


def _run_flann_ransac_against_refs(
    ref_indices: Sequence[int],
    query_indices: Sequence[int],
    geoms: Mapping[int, Geometry | None],
    geoms_m: Mapping[int, Geometry | None],
    all_rows: Sequence[ImageRow],
    *,
    cross_candidate: bool = False,
) -> tuple[list[dict[str, object]], int, list[int], list[int], list[int], list[int]]:
    """Run FLANN prefilter + exact crop_evidence RANSAC (normal + mirror); fail-closed on cv2 errors.

    Returns (pairs_out, cand_pairs_checked, valid_refs, zero_kp_refs, valid_queries, zero_kp_queries).
    """
    valid_refs = [i for i in ref_indices if geoms.get(i) is not None]
    zero_kp_refs = [i for i in ref_indices if geoms.get(i) is None]
    valid_queries = [i for i in query_indices if geoms.get(i) is not None]
    zero_kp_queries = [i for i in query_indices if geoms.get(i) is None]
    if not valid_refs or not valid_queries:
        return [], 0, valid_refs, zero_kp_refs, valid_queries, zero_kp_queries

    flann_cap = 200
    desc_list = [geoms[i].descriptors[:flann_cap] for i in valid_refs]  # type: ignore[union-attr]
    idx_map = np.concatenate(
        [np.full(len(d), i, dtype=np.int32) for i, d in zip(valid_refs, desc_list, strict=True)]
    )
    all_desc = np.vstack(desc_list).astype(np.float32)
    flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 24})
    flann.add([all_desc])
    flann.train()
    k_nbrs = min(4, len(all_desc))

    cand_pairs: set[tuple[int, int]] = set()
    for q_idx in valid_queries:
        qg_norm = geoms[q_idx]
        assert qg_norm is not None
        for qg in (qg_norm, geoms_m.get(q_idx)):
            if qg is None:
                continue
            votes: Counter[int] = Counter()
            for nbrs in flann.knnMatch(qg.descriptors[:flann_cap], k=k_nbrs):
                seen: set[int] = set()
                for m in nbrs:
                    r_idx = int(idx_map[m.trainIdx])
                    if r_idx == q_idx:
                        continue
                    if cross_candidate and r_idx > q_idx:
                        continue
                    if r_idx not in seen:
                        seen.add(r_idx)
                        votes[r_idx] += 1
            for r_idx, cnt in votes.most_common(12):
                if cnt >= 5:
                    left, right = (r_idx, q_idx) if r_idx < q_idx else (q_idx, r_idx)
                    cand_pairs.add((left, right))

    pairs_out: list[dict[str, object]] = []
    for left, right in sorted(cand_pairs):
        g_left = geoms.get(left)
        g_right = geoms.get(right)
        if g_left is None or g_right is None:
            continue
        ev = crop_evidence(g_left, g_right)
        orient = "normal"
        if ev is None and geoms_m.get(right) is not None:
            ev = crop_evidence(g_left, geoms_m[right])  # type: ignore[arg-type]
            orient = "mirror"
        elif ev is None and geoms_m.get(left) is not None:
            ev = crop_evidence(geoms_m[left], g_right)  # type: ignore[arg-type]
            orient = "mirror"
        if ev is not None:
            a, b = all_rows[left], all_rows[right]
            pairs_out.append({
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
    return pairs_out, len(cand_pairs), valid_refs, zero_kp_refs, valid_queries, zero_kp_queries


def _norm_gray_vec64_all_orients(raw_bytes: bytes) -> tuple[np.ndarray, ...] | None:
    """Return 8 L2-normalized 64x64 grayscale vectors matching ai/g2_leaf_screen.ORIENTATIONS."""
    with Image.open(io.BytesIO(raw_bytes)) as raw:
        im = ImageOps.exif_transpose(raw).convert("L").resize((64, 64), Image.Resampling.LANCZOS)
        vecs: list[np.ndarray] = []
        for _name, op in ORIENTATIONS:
            view = im if op is None else im.transpose(op)
            arr = np.asarray(view, dtype=np.float32).ravel()
            arr = arr - float(arr.mean())
            norm = float(np.linalg.norm(arr))
            if norm < 1e-6:
                return None
            vecs.append(arr / norm)
        return tuple(vecs)


def _count_raw_sift_keypoints(raw_bytes: bytes) -> int:
    """Count SIFT keypoints using the exact production preprocessing in ai/g2_leaf_screen.py:141-152."""
    from ai.g2_leaf_screen import _decode_rgb

    with _decode_rgb(io.BytesIO(raw_bytes)) as image, image.convert("L") as gray:
        gray.thumbnail((640, 640), Image.Resampling.LANCZOS)
        values = np.asarray(gray)
        sift = cv2.SIFT_create(nfeatures=600)
        keypoints, descriptors = sift.detectAndCompute(values, None)
        return 0 if descriptors is None else len(keypoints)


def _run_zero_kp_fallback(
    zero_kp_ref_indices: Sequence[int],
    cand_indices: Sequence[int],
    zero_kp_cand_indices: Sequence[int],
    ref_indices: Sequence[int],
    fingerprints: Sequence[Fingerprint],
    gray_vecs: Mapping[int, tuple[np.ndarray, ...] | None],
    *,
    dhash_thresh: int = 10,
    ncc_thresh: float = 0.92,
) -> tuple[list[tuple[int, int, str]], int]:
    """Orientation-aligned fallback screen for insufficient-SIFT-keypoint (<15) refs/candidates.

    For every orientation index o_r (0..7) where dHash128(left[0], right[o_r]) <= dhash_thresh,
    computes normalized cross-correlation (NCC) on that exact matching orientation (left[0] vs right[o_r]).
    """
    pair_targets: list[tuple[int, int]] = []
    for r_idx in zero_kp_ref_indices:
        for c_idx in cand_indices:
            pair_targets.append((r_idx, c_idx))
    seen_pairs = set(pair_targets)
    for c_idx in zero_kp_cand_indices:
        for r_idx in ref_indices:
            if (r_idx, c_idx) not in seen_pairs:
                pair_targets.append((r_idx, c_idx))
                seen_pairs.add((r_idx, c_idx))
    if not pair_targets:
        return [], 0

    hits: list[tuple[int, int, str]] = []
    for left, right in pair_targets:
        l_hash0 = fingerprints[left].hashes[0]
        r_hashes = fingerprints[right].hashes
        vl_orients = gray_vecs.get(left)
        vr_orients = gray_vecs.get(right)
        best_hit: tuple[int, float, str] | None = None
        for o_idx, (o_name, _op) in enumerate(ORIENTATIONS):
            hd = (l_hash0 ^ r_hashes[o_idx]).bit_count()
            if hd > dhash_thresh:
                continue
            if vl_orients is not None and vr_orients is not None:
                ncc = float(np.dot(vl_orients[0], vr_orients[o_idx]))
            else:
                ncc = 0.0
            if ncc >= ncc_thresh and (
                best_hit is None or hd < best_hit[0] or (hd == best_hit[0] and ncc > best_hit[1])
            ):
                best_hit = (hd, ncc, o_name)
        if best_hit is not None:
            hd, ncc, o_name = best_hit
            hits.append((left, right, f"low_kp_fallback_{o_name}_dhash{hd}_ncc{ncc:.3f}"))
    return hits, len(pair_targets)


def run_hash_screen_v6(
    *,
    holdout_lock_json: Path = DEFAULT_HOLDOUT_LOCK,
    v5_images_csv: Path = DEFAULT_V5_IMAGES,
    v4_manifest_csv: Path = DEFAULT_V4_MANIFEST,
    wave2_qa_csv: Path = DEFAULT_WAVE2_QA,
    rf_qa_csv: Path = DEFAULT_RF_QA,
    rf_prov_csv: Path = DEFAULT_RF_PROV,
    rf_decision_json: Path = DEFAULT_RF_DECISION,
    out_dir: Path = DEFAULT_OUT_DIR,
    staging_csv: Path = DEFAULT_STAGING_CSV,
    summary_json: Path = DEFAULT_SUMMARY_JSON,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Execute fail-closed hash_screen_v6 across all 7 holdouts, historical val splits, and candidates."""
    lock = json.loads(holdout_lock_json.read_text(encoding="utf-8"))
    holdout_items: list[dict[str, Any]] = lock["items"]
    hard_blocks: dict[str, Any] = lock["hard_blocks"]

    expected_ref_ids: dict[str, set[str]] = defaultdict(set)
    all_rows: list[ImageRow] = []
    row_ref_ids: list[str] = []
    row_ref_buckets: list[str] = []

    # 1. Load 3,793 holdout items from holdout-reference-lock-v4-1.json
    for it in holdout_items:
        corpus = str(it["corpus"])
        ref_id = str(it["id"])
        expected_ref_ids[corpus].add(ref_id)
        container = _resolve_local_path(str(it["container"]), root)
        all_rows.append(
            ImageRow(
                corpus=corpus,
                container=container,
                member=str(it["member"]),
                split=corpus,
                source=str(it.get("source", "")),
                class_id=str(it.get("class_id", "")),
                group=f"holdout:{corpus}:{ref_id}",
                expected_sha256=str(it["byte_sha256"]),
                original_sha256=str(it.get("original_sha256", "")),
            )
        )
        row_ref_ids.append(ref_id)
        row_ref_buckets.append(corpus)

    holdout_count = len(all_rows)
    assert holdout_count == int(lock["total_items"]) == 3793

    # 2. Load historical val_select + val_calib (and train sha set) from train-val-calib-v4.csv
    v5_by_sha: dict[str, dict[str, str]] = {}
    for rec in _read_csv(v5_images_csv):
        bsha = rec.get("byte_sha256", "").strip()
        if bsha and bsha not in v5_by_sha:
            v5_by_sha[bsha] = rec

    v4_rows = _read_csv(v4_manifest_csv)
    v4_train_shas: set[str] = set()
    for v4_idx, r in enumerate(v4_rows):
        sp = r["split"].strip()
        sha = r["sha256"].strip()
        orig = r.get("original_sha256", "").strip()
        if sp == "train":
            if sha:
                v4_train_shas.add(sha)
            if orig:
                v4_train_shas.add(orig)
            continue
        if sp not in {"val_select", "val_calib"}:
            continue
        bucket = f"hist_{sp}"
        ref_id = f"{sp}:{v4_idx}:{sha}"
        expected_ref_ids[bucket].add(ref_id)

        local_cand = _resolve_local_path(r.get("local_path") or r.get("path") or "", root)
        if local_cand.is_file():
            container = local_cand
            member = _safe_member(container, root)
        else:
            v5_rec = v5_by_sha.get(sha)
            if v5_rec is None:
                raise FileNotFoundError(f"Historical {sp} row sha256={sha} not on disk and not in hash_screen_v5")
            container = _resolve_local_path(v5_rec["container"], root)
            member = v5_rec["member"]

        all_rows.append(
            ImageRow(
                corpus=bucket,
                container=container,
                member=member,
                split=sp,
                source=r["source"].strip(),
                class_id=r["class_id"].strip(),
                group=r["group"].strip(),
                expected_sha256=sha,
                original_sha256=orig,
                split_block=r.get("split_block", "").strip(),
                domain=r.get("domain", "").strip(),
            )
        )
        row_ref_ids.append(ref_id)
        row_ref_buckets.append(bucket)

    ref_count = len(all_rows)

    # 3. Load 1,255 kept candidates (1,002 Wave 2 + 253 Roboflow)
    candidates, missing_attribution = _load_candidates(wave2_qa_csv, rf_qa_csv, rf_prov_csv, rf_decision_json)
    expected_cand_ids: set[str] = set()
    cand_ids: list[str] = []
    for c_idx, cand in enumerate(candidates):
        cid = f"cand:{c_idx:04d}:{cand['source']}:{cand['sha256_cropped'][:16]}"
        expected_cand_ids.add(cid)
        cand_ids.append(cid)
        container = _resolve_local_path(cand["path"], root)
        all_rows.append(
            ImageRow(
                corpus="v4_1_candidate",
                container=container,
                member=_safe_member(container, root),
                split=cand["split_hint"],
                source=cand["source"],
                class_id=cand["class_id"],
                group=cand["split_block"] or cand["session_group"],
                expected_sha256=cand["sha256_cropped"],
                original_sha256=cand["sha256_raw"],
                split_block=cand["split_block"],
                source_id=cand["source_record_id"],
                domain=cand["domain"],
                rights=cand["license"],
                review_status="keep",
            )
        )
        row_ref_ids.append(cid)
        row_ref_buckets.append("v4_1_candidate")

    # 4. Read EVERY image (holdouts + hist val_select/val_calib + candidates), fail-closed (0 swallowed errors)
    rar_containers = {r.container for r in all_rows[:holdout_count] if r.corpus == "rar"}
    buffered: dict[tuple[Path, str], bytes] = {}
    for rar_path in sorted(rar_containers):
        buffered.update(_buffer_rar_images(rar_path))

    raw_bytes_list: list[bytes] = []
    read_errors = 0
    read_error_details: list[str] = []
    with ExitStack() as resources:
        reader = ImageReader(resources, buffered)
        for idx, row in enumerate(all_rows):
            try:
                data = reader.read(row)
                actual_sha = hashlib.sha256(data).hexdigest()
                if row.expected_sha256 and actual_sha != row.expected_sha256:
                    raise ValueError(f"sha256_mismatch expected={row.expected_sha256} actual={actual_sha}")
                raw_bytes_list.append(data)
            except (OSError, KeyError, ValueError, RuntimeError) as exc:
                read_errors += 1
                read_error_details.append(f"idx={idx} corpus={row.corpus} id={row_ref_ids[idx]}: {exc}")
                raw_bytes_list.append(b"")

    if read_errors != 0:
        raise RuntimeError(f"Fail-closed abort: read_errors={read_errors}; first 5: {read_error_details[:5]}")

    # 5. Compute fingerprint + SIFT geometry in parallel threads (OpenCV/PIL release GIL), fail-closed
    fingerprints: list[Fingerprint] = []
    geoms: dict[int, Geometry | None] = {}
    geoms_m: dict[int, Geometry | None] = {}
    sift_errors = 0
    sift_error_details: list[str] = []
    sift_low_kp_by_bucket: Counter[str] = Counter()
    processed_ref_ids: dict[str, set[str]] = defaultdict(set)
    processed_cand_ids: dict[str, set[str]] = {st: set() for st in STAGES}

    def _worker(idx: int) -> tuple[int, Fingerprint, Geometry | None, Geometry | None, bool]:
        need_mirror = idx >= ref_count
        fp, g, gm, low_kp = _compute_fp_and_sift(raw_bytes_list[idx], need_mirror=need_mirror)
        return idx, fp, g, gm, low_kp

    results_by_idx: list[tuple[Fingerprint, Geometry | None, Geometry | None, bool] | None] = [None] * len(all_rows)
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as pool:
        futures = [pool.submit(_worker, i) for i in range(len(all_rows))]
        for fut in futures:
            try:
                idx, fp, g, gm, low_kp = fut.result()
                results_by_idx[idx] = (fp, g, gm, low_kp)
            except (OSError, ValueError, cv2.error, RuntimeError) as exc:
                sift_errors += 1
                sift_error_details.append(str(exc))

    if sift_errors != 0:
        raise RuntimeError(f"Fail-closed abort: sift_errors={sift_errors}; first 5: {sift_error_details[:5]}")

    for idx, res in enumerate(results_by_idx):
        assert res is not None
        fp, g, gm, low_kp = res
        fingerprints.append(fp)
        geoms[idx] = g
        geoms_m[idx] = gm
        bucket = row_ref_buckets[idx]
        if low_kp:
            sift_low_kp_by_bucket[bucket] += 1
        if idx < ref_count:
            processed_ref_ids[bucket].add(row_ref_ids[idx])

    # Precompute 8-orientation 64x64 normalized grayscale vectors & exact raw SIFT kp counts
    # for insufficient-SIFT-keypoint (<16) fallback BEFORE freeing raw buffers.
    low_kp_indices = [idx for idx in range(len(all_rows)) if geoms.get(idx) is None]
    low_kp_raw_counts: dict[int, int] = {
        idx: _count_raw_sift_keypoints(raw_bytes_list[idx]) for idx in low_kp_indices
    }
    zero_kp_needed = set(low_kp_indices) | set(range(ref_count, len(all_rows)))
    gray_vecs: dict[int, tuple[np.ndarray, ...] | None] = {
        idx: _norm_gray_vec64_all_orients(raw_bytes_list[idx]) for idx in zero_kp_needed
    }
    # Free raw image buffers before FLANN/RANSAC
    raw_bytes_list.clear()

    # Assert exact unique ID-set equality for all 7 holdout corpora + 2 historical val splits
    ref_set_equality: dict[str, bool] = {}
    for bucket, exp_set in sorted(expected_ref_ids.items()):
        got_set = processed_ref_ids[bucket]
        eq = got_set == exp_set
        ref_set_equality[bucket] = eq
        if not eq:
            missing_n = len(exp_set - got_set)
            extra_n = len(got_set - exp_set)
            raise RuntimeError(
                f"Fail-closed ref ID set mismatch for {bucket}: expected={len(exp_set)}, "
                f"processed={len(got_set)}, missing={missing_n}, extra={extra_n}"
            )

    # 6. Stage 1-3: Byte (raw + cropped), pixel, and 8-orient dHash128 <= 4 screening
    all_bytes = [fp.byte_sha256 for fp in fingerprints]
    hash_index = HashIndex(fingerprints)

    ref_byte_to_indices: dict[str, list[int]] = defaultdict(list)
    for i in range(ref_count):
        ref_byte_to_indices[all_bytes[i]].append(i)
        if all_rows[i].original_sha256:
            ref_byte_to_indices[all_rows[i].original_sha256].append(i)

    cand_cropped_to_indices: dict[str, list[int]] = defaultdict(list)
    for c_idx in range(len(candidates)):
        idx = ref_count + c_idx
        cand_cropped_to_indices[all_bytes[idx]].append(idx)

    pair_evidence: dict[tuple[int, int], set[str]] = defaultdict(set)
    pair_meta: dict[tuple[int, int], dict[str, int | bool | str]] = {}
    v4_train_dup_indices: set[int] = set()

    for c_idx, cand in enumerate(candidates):
        idx = ref_count + c_idx
        cid = cand_ids[c_idx]
        sha_crop = all_bytes[idx]
        sha_raw = cand["sha256_raw"]

        # Stage 1: byte_sha256_raw_and_cropped
        for h_val, label in ((sha_crop, "cropped_byte_equal"), (sha_raw, "raw_parent_byte_equal")):
            if not h_val:
                continue
            for r_idx in ref_byte_to_indices.get(h_val, ()):
                pair_evidence[r_idx, idx].add(label)
            if h_val in v4_train_shas:
                v4_train_dup_indices.add(idx)
        for other_idx in cand_cropped_to_indices.get(sha_crop, ()):
            if other_idx < idx:
                pair_evidence[other_idx, idx].add("cross_candidate_byte_equal")
        processed_cand_ids["byte_sha256_raw_and_cropped"].add(cid)

        # Stage 2 & 3: pixel_hash + dhash128_8orient_le4 against refs and other candidates
        for hit in hash_index.matches(fingerprints[idx]):
            other = int(hit["index"])
            if other == idx:
                continue
            left, right = (other, idx) if other < idx else (idx, other)
            if hit["pixel"]:
                pair_evidence[left, right].add("exif_rgb_pixel_equal")
            if "dhash_distance" in hit:
                pair_evidence[left, right].add("orientation_dhash128_le4")
                prev = pair_meta.get((left, right), {})
                dist = int(hit["dhash_distance"])
                if not prev or dist < int(prev.get("dhash_distance", DHASH_DISTANCE + 1)):
                    side = "left" if idx == left else "right"
                    pair_meta[left, right] = {
                        "dhash_distance": dist,
                        "orientation": f"{side}:{hit['orientation']}",
                    }
        processed_cand_ids["pixel_hash"].add(cid)
        processed_cand_ids["dhash128_8orient_le4"].add(cid)

    # 7. Stage 4 & 5: SIFT/RANSAC against 7 holdouts + historical val_select/val_calib + cross-candidate
    ref_indices = list(range(ref_count))
    cand_indices = list(range(ref_count, len(all_rows)))
    (
        sift_ref_pairs,
        sift_ref_checked,
        sift_eval_refs,
        sift_zero_kp_refs,
        sift_eval_cands,
        sift_zero_kp_cands,
    ) = _run_flann_ransac_against_refs(
        ref_indices, cand_indices, geoms, geoms_m, all_rows, cross_candidate=False
    )
    for q_idx in sift_eval_cands:
        processed_cand_ids["sift_ransac"].add(cand_ids[q_idx - ref_count])

    # Explicit fallback for zero-keypoint refs/candidates (8-orient dHash<=10 + 64x64 NCC>=0.92)
    zero_kp_hits, zero_kp_checked_pairs = _run_zero_kp_fallback(
        sift_zero_kp_refs,
        cand_indices,
        sift_zero_kp_cands,
        ref_indices,
        fingerprints,
        gray_vecs,
    )
    for left, right, method_tag in zero_kp_hits:
        pair_evidence[left, right].add(method_tag)
    for q_idx in sift_zero_kp_cands:
        processed_cand_ids["sift_ransac"].add(cand_ids[q_idx - ref_count])

    (
        sift_cross_pairs,
        sift_cross_checked,
        _cross_eval_refs,
        _cross_zero_refs,
        cross_eval_cands,
        cross_zero_cands,
    ) = _run_flann_ransac_against_refs(
        cand_indices, cand_indices, geoms, geoms_m, all_rows, cross_candidate=True
    )
    for q_idx in (*cross_eval_cands, *cross_zero_cands):
        processed_cand_ids["cross_candidate_dedup"].add(cand_ids[q_idx - ref_count])

    ref_exact_zero_kp = sum(1 for i in sift_zero_kp_refs if low_kp_raw_counts.get(i, 0) == 0)
    ref_1_to_14_kp = sum(1 for i in sift_zero_kp_refs if 0 < low_kp_raw_counts.get(i, 0) < 15)
    sift_coverage: dict[str, Any] = {
        "insufficient_sift_kp_threshold": 15,
        "ref_total": len(ref_indices),
        "ref_with_keypoints_count": len(sift_eval_refs),
        "ref_insufficient_sift_kp_count": len(sift_zero_kp_refs),
        "ref_exact_zero_kp_count": ref_exact_zero_kp,
        "ref_1_to_14_kp_count": ref_1_to_14_kp,
        "ref_zero_keypoint_count": len(sift_zero_kp_refs),
        "ref_zero_keypoint_ids": [
            {
                "id": row_ref_ids[i],
                "corpus": all_rows[i].corpus,
                "bucket": row_ref_buckets[i],
                "member": all_rows[i].member,
                "sift_keypoint_count": low_kp_raw_counts.get(i, 0),
            }
            for i in sift_zero_kp_refs
        ],
        "cand_total": len(cand_indices),
        "cand_with_keypoints_count": len(sift_eval_cands),
        "cand_insufficient_sift_kp_count": len(sift_zero_kp_cands),
        "cand_zero_keypoint_count": len(sift_zero_kp_cands),
        "cand_zero_keypoint_ids": [
            {
                "candidate_id": cand_ids[i - ref_count],
                "source": all_rows[i].source,
                "path": candidates[i - ref_count]["path"],
                "sift_keypoint_count": low_kp_raw_counts.get(i, 0),
            }
            for i in sift_zero_kp_cands
        ],
        "with_keypoints_all_evaluated": (
            len(sift_eval_refs) + len(sift_zero_kp_refs) == len(ref_indices)
            and len(sift_eval_cands) + len(sift_zero_kp_cands) == len(cand_indices)
        ),
        "zero_kp_fallback_method": "orientation-aligned 8-orient dHash128<=10 AND aligned 64x64 grayscale NCC>=0.92",
        "zero_kp_fallback_checked_pairs": zero_kp_checked_pairs,
        "zero_kp_fallback_hits": len(zero_kp_hits),
        "zero_kp_fallback_complete": True,
    }

    # Assert exact unique candidate ID-set equality across all 5 stages (with zero-kp explicitly covered by fallback)
    cand_set_equality: dict[str, bool] = {}
    for st in STAGES:
        eq = processed_cand_ids[st] == expected_cand_ids
        cand_set_equality[st] = eq
        if not eq:
            raise RuntimeError(
                f"Fail-closed candidate ID set mismatch at stage={st}: "
                f"expected={len(expected_cand_ids)}, processed={len(processed_cand_ids[st])}"
            )

    # Merge hash + SIFT pairs
    pair_map: dict[tuple[int, int], dict[str, object]] = {}
    for (left, right), methods in sorted(pair_evidence.items()):
        a, b = all_rows[left], all_rows[right]
        meta = pair_meta.get((left, right), {})
        pair_map[left, right] = {
            "left": left,
            "right": right,
            "methods": "|".join(sorted(methods)),
            "dhash_distance": meta.get("dhash_distance", ""),
            "orientation": meta.get("orientation", ""),
            "label_disagreement": str(bool(a.class_id and b.class_id and a.class_id != b.class_id)).lower(),
            "left_corpus": a.corpus,
            "right_corpus": b.corpus,
            "left_split": a.split,
            "right_split": b.split,
            "left_class": a.class_id,
            "right_class": b.class_id,
        }
    for gp in (*sift_ref_pairs, *sift_cross_pairs):
        key = (int(str(gp["left"])), int(str(gp["right"])))
        if key in pair_map:
            ms = set(str(pair_map[key]["methods"]).split("|"))
            ms.add("sift_ransac_geometry")
            pair_map[key]["methods"] = "|".join(sorted(ms))
        else:
            pair_map[key] = gp

    all_pairs = [pair_map[k] for k in sorted(pair_map)]

    # 8. Classify drops: hard blocks, holdout collisions, historical val_select/val_calib collisions,
    #    v4 train duplicates, and cross-candidate duplicates.
    dropped_reasons: dict[int, list[str]] = defaultdict(list)
    drop_details: list[dict[str, object]] = []

    for c_idx, cand in enumerate(candidates):
        idx = ref_count + c_idx
        hb = _check_hard_block(cand, hard_blocks)
        if hb is not None:
            dropped_reasons[idx].append(hb)
            drop_details.append({
                "candidate_id": cand_ids[c_idx],
                "source": cand["source"],
                "class_id": cand["class_id"],
                "path": cand["path"],
                "reason": hb,
                "matched_corpus": "hard_block",
                "matched_id": "",
            })
        if idx in v4_train_dup_indices:
            reason = "v4_train_manifest_duplicate"
            dropped_reasons[idx].append(reason)
            drop_details.append({
                "candidate_id": cand_ids[c_idx],
                "source": cand["source"],
                "class_id": cand["class_id"],
                "path": cand["path"],
                "reason": reason,
                "matched_corpus": "v4_train",
                "matched_id": "",
            })

    # First pass: ref collisions (holdout + historical val_select/val_calib)
    for p in all_pairs:
        l_idx, r_idx = int(str(p["left"])), int(str(p["right"]))
        if l_idx < ref_count <= r_idx:
            l_row, r_row = all_rows[l_idx], all_rows[r_idx]
            cat = "holdout_collision" if l_idx < holdout_count else "hist_val_collision"
            reason = f"{cat}:{l_row.corpus}:{p['methods']}"
            dropped_reasons[r_idx].append(reason)
            drop_details.append({
                "candidate_id": cand_ids[r_idx - ref_count],
                "source": r_row.source,
                "class_id": r_row.class_id,
                "path": candidates[r_idx - ref_count]["path"],
                "reason": reason,
                "matched_corpus": l_row.corpus,
                "matched_id": row_ref_ids[l_idx],
            })

    # Second pass: cross-candidate duplicates (protect val_select/val_calib_only over train_only)
    def _split_priority(split_hint: str) -> int:
        if split_hint in {"val_select", "val_calib_only"}:
            return 0
        if split_hint == "train_or_val_select":
            return 1
        return 2

    for p in all_pairs:
        l_idx, r_idx = int(str(p["left"])), int(str(p["right"]))
        if l_idx < ref_count or r_idx < ref_count:
            continue
        if l_idx in dropped_reasons or r_idx in dropped_reasons:
            continue
        l_cand = candidates[l_idx - ref_count]
        r_cand = candidates[r_idx - ref_count]
        # Prefer keeping higher-priority split (val_select/val_calib_only over train_only)
        drop_idx, keep_idx = (
            (l_idx, r_idx)
            if _split_priority(l_cand["split_hint"]) > _split_priority(r_cand["split_hint"])
            else (r_idx, l_idx)
        )
        reason = f"cross_candidate_duplicate:{all_rows[keep_idx].source}:{p['methods']}"
        dropped_reasons[drop_idx].append(reason)
        drop_details.append({
            "candidate_id": cand_ids[drop_idx - ref_count],
            "source": all_rows[drop_idx].source,
            "class_id": all_rows[drop_idx].class_id,
            "path": candidates[drop_idx - ref_count]["path"],
            "reason": reason,
            "matched_corpus": "v4_1_candidate",
            "matched_id": cand_ids[keep_idx - ref_count],
        })

    # 8b. Compute connected-component decisions BEFORE building accepted_rows (CRITICAL #1 fix):
    #     Any candidate sharing a connected component (via match OR split_block/group) with ANY
    #     protected holdout or historical val_select/val_calib reference (idx < ref_count) MUST be
    #     quarantined so accepted rows never contradict component-level quarantine.
    decisions = decision_columns(all_rows, all_pairs, set())
    ref_connected_components: set[str] = {
        str(decisions[i].get("component", ""))
        for i in range(ref_count)
        if str(decisions[i].get("component", ""))
    }
    component_ref_quarantined: list[dict[str, object]] = []
    for c_idx, cand in enumerate(candidates):
        idx = ref_count + c_idx
        comp_id = str(decisions[idx].get("component", ""))
        if comp_id and comp_id in ref_connected_components and idx not in dropped_reasons:
            reason = f"connected_component_ref_collision:comp_{comp_id}"
            dropped_reasons[idx].append(reason)
            detail = {
                "candidate_id": cand_ids[c_idx],
                "source": cand["source"],
                "class_id": cand["class_id"],
                "path": cand["path"],
                "reason": reason,
                "matched_corpus": "connected_component",
                "matched_id": comp_id,
            }
            drop_details.append(detail)
            component_ref_quarantined.append(detail)

    # 9. Build accepted list & verify ZERO_HOLDOUT_COLLISIONS + ZERO hist_val/component collisions on accepted output
    accepted_rows: list[dict[str, str]] = []
    accepted_indices: set[int] = set()
    dropped_by_category: Counter[str] = Counter()
    dropped_by_source: Counter[str] = Counter()
    accepted_by_source: Counter[str] = Counter()

    for c_idx, cand in enumerate(candidates):
        idx = ref_count + c_idx
        if idx in dropped_reasons:
            dropped_by_source[cand["source"]] += 1
            dropped_by_category[dropped_reasons[idx][0].split(":", 1)[0]] += 1
            continue
        accepted_indices.add(idx)
        accepted_rows.append(cand)
        accepted_by_source[cand["source"]] += 1

    remaining_holdout_collisions = 0
    remaining_hist_val_collisions = 0
    remaining_component_ref_collisions = 0
    for p in all_pairs:
        l_idx, r_idx = int(str(p["left"])), int(str(p["right"]))
        if l_idx < holdout_count and r_idx in accepted_indices:
            remaining_holdout_collisions += 1
        elif holdout_count <= l_idx < ref_count and r_idx in accepted_indices:
            remaining_hist_val_collisions += 1
    for idx in accepted_indices:
        comp_id = str(decisions[idx].get("component", ""))
        if comp_id and comp_id in ref_connected_components:
            remaining_component_ref_collisions += 1
    if remaining_component_ref_collisions != 0:
        raise RuntimeError(
            f"Fail-closed: {remaining_component_ref_collisions} accepted rows still in ref-connected components"
        )

    # 10. Emit hash_screen_v6 images.csv, pairs.csv, dropped_candidates.csv, staging-v4-1-accepted.csv, summary.json
    image_records: list[dict[str, object]] = []
    for idx, (row, fp, dec) in enumerate(zip(all_rows, fingerprints, decisions, strict=True)):
        if idx < ref_count:
            verdict = "reference"
        elif idx in accepted_indices:
            verdict = "accepted"
        else:
            verdict = f"dropped:{dropped_reasons[idx][0]}"
        rec: dict[str, object] = {
            "id": idx,
            "corpus": row.corpus,
            "container": row.container.relative_to(root).as_posix()
            if row.container.is_relative_to(root)
            else row.container.as_posix(),
            "member": row.member,
            "split": row.split,
            "source": row.source,
            "class_id": row.class_id,
            "group": row.group,
            "expected_sha256": row.expected_sha256,
            "original_sha256": row.original_sha256,
            "normalized_sha256": row.normalized_sha256,
            "split_block": row.split_block,
            "source_file": row.source_file,
            "source_id": row.source_id,
            "source_label": row.source_label,
            "domain": row.domain,
            "provenance_ref": row_ref_ids[idx],
            "rights": row.rights,
            "review_status": row.review_status,
            "width": fp.width,
            "height": fp.height,
            "byte_sha256": fp.byte_sha256,
            "pixel_sha256": fp.pixel_sha256,
            "dhash128": f"{fp.hashes[0]:032x}",
            "verify_status": "matched" if row.expected_sha256 else "computed_only",
            "decode_status": "decoded",
            "error": "",
        }
        rec.update(dec)
        rec["screening_verdict"] = verdict
        image_records.append(rec)

    summary: dict[str, Any] = {
        "schema_version": 3,
        "status": "screened_v6_fail_closed",
        "checked_utc": datetime.now(UTC).isoformat(),
        "read_errors": read_errors,
        "sift_errors": sift_errors,
        "sift_low_keypoint_counts": dict(sorted(sift_low_kp_by_bucket.items())),
        "sift_coverage": sift_coverage,
        "protected_holdout_counts": {c: len(expected_ref_ids[c]) for c in PROTECTED_HOLDOUT_CORPORA},
        "protected_holdout_total": holdout_count,
        "historical_val_counts": {
            "hist_val_select": len(expected_ref_ids["hist_val_select"]),
            "hist_val_calib": len(expected_ref_ids["hist_val_calib"]),
        },
        "ref_id_set_equality": ref_set_equality,
        "all_ref_id_sets_equal": all(ref_set_equality.values()) and len(ref_set_equality) == 9,
        "candidate_stage_id_set_equality": cand_set_equality,
        "all_candidate_stages_equal": all(cand_set_equality.values()) and len(cand_set_equality) == len(STAGES),
        "candidate_rows_input": len(candidates),
        "candidate_rows_dropped": len(dropped_reasons),
        "candidate_rows_accepted": len(accepted_rows),
        "component_ref_quarantined_count": len(component_ref_quarantined),
        "component_ref_quarantined": component_ref_quarantined,
        "accepted_by_source": dict(sorted(accepted_by_source.items())),
        "dropped_by_category": dict(sorted(dropped_by_category.items())),
        "dropped_by_source": dict(sorted(dropped_by_source.items())),
        "drop_details": drop_details,
        "sift_ref_candidate_pairs_checked": sift_ref_checked,
        "sift_ref_pairs_found": len(sift_ref_pairs),
        "sift_cross_candidate_pairs_checked": sift_cross_checked,
        "sift_cross_pairs_found": len(sift_cross_pairs),
        "total_pairs": len(all_pairs),
        "pair_methods": dict(Counter(m for p in all_pairs for m in str(p["methods"]).split("|"))),
        "remaining_holdout_collisions_on_accepted": remaining_holdout_collisions,
        "remaining_hist_val_collisions_on_accepted": remaining_hist_val_collisions,
        "remaining_component_ref_collisions_on_accepted": remaining_component_ref_collisions,
        "ZERO_HOLDOUT_COLLISIONS": (
            remaining_holdout_collisions == 0
            and remaining_hist_val_collisions == 0
            and remaining_component_ref_collisions == 0
        ),
        "MISSING_ATTRIBUTION": missing_attribution,
        "hard_blocks_enforced": hard_blocks,
        "orientations": [name for name, _ in ORIENTATIONS],
        "dhash_max_distance": DHASH_DISTANCE,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv_atomic(out_dir / "images.csv", image_records, (*IMAGE_FIELDS, "screening_verdict"))
    _write_csv_atomic(out_dir / "pairs.csv", all_pairs, PAIR_FIELDS)
    _write_csv_atomic(
        out_dir / "dropped_candidates.csv",
        drop_details,
        ("candidate_id", "source", "class_id", "path", "reason", "matched_corpus", "matched_id"),
    )
    _write_json_atomic(out_dir / "summary.json", summary)
    _write_json_atomic(summary_json, summary)
    _write_csv_atomic(staging_csv, accepted_rows, STAGING_FIELDS)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run fail-closed hash_screen_v6 for G2-Leaf v4.1.")
    parser.add_argument("--holdout-lock", type=Path, default=DEFAULT_HOLDOUT_LOCK)
    parser.add_argument("--v5-images", type=Path, default=DEFAULT_V5_IMAGES)
    parser.add_argument("--v4-manifest", type=Path, default=DEFAULT_V4_MANIFEST)
    parser.add_argument("--wave2-qa", type=Path, default=DEFAULT_WAVE2_QA)
    parser.add_argument("--rf-qa", type=Path, default=DEFAULT_RF_QA)
    parser.add_argument("--rf-prov", type=Path, default=DEFAULT_RF_PROV)
    parser.add_argument("--rf-decision", type=Path, default=DEFAULT_RF_DECISION)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--staging-csv", type=Path, default=DEFAULT_STAGING_CSV)
    parser.add_argument("--summary-json", type=Path, default=DEFAULT_SUMMARY_JSON)
    args = parser.parse_args(argv)

    summary = run_hash_screen_v6(
        holdout_lock_json=args.holdout_lock,
        v5_images_csv=args.v5_images,
        v4_manifest_csv=args.v4_manifest,
        wave2_qa_csv=args.wave2_qa,
        rf_qa_csv=args.rf_qa,
        rf_prov_csv=args.rf_prov,
        rf_decision_json=args.rf_decision,
        out_dir=args.out_dir,
        staging_csv=args.staging_csv,
        summary_json=args.summary_json,
        root=REPO_ROOT,
    )
    print(
        json.dumps(
            {
                "read_errors": summary["read_errors"],
                "sift_errors": summary["sift_errors"],
                "all_ref_id_sets_equal": summary["all_ref_id_sets_equal"],
                "all_candidate_stages_equal": summary["all_candidate_stages_equal"],
                "candidate_rows_input": summary["candidate_rows_input"],
                "candidate_rows_dropped": summary["candidate_rows_dropped"],
                "candidate_rows_accepted": summary["candidate_rows_accepted"],
                "dropped_by_category": summary["dropped_by_category"],
                "dropped_by_source": summary["dropped_by_source"],
                "sift_ref_pairs_found": summary["sift_ref_pairs_found"],
                "sift_cross_pairs_found": summary["sift_cross_pairs_found"],
                "ZERO_HOLDOUT_COLLISIONS": summary["ZERO_HOLDOUT_COLLISIONS"],
                "MISSING_ATTRIBUTION": summary["MISSING_ATTRIBUTION"],
            },
            indent=2,
        )
    )
    ok = (
        summary["read_errors"] == 0
        and summary["sift_errors"] == 0
        and summary["all_ref_id_sets_equal"]
        and summary["all_candidate_stages_equal"]
        and summary["ZERO_HOLDOUT_COLLISIONS"]
        and summary["MISSING_ATTRIBUTION"] == 0
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
