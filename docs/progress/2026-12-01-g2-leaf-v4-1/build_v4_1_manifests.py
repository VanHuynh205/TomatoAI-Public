"""Build leak-free G2-Leaf v4.1 manifest, S1/S2 gate, and split-lock-v4-1-report.json."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.dinov3_field import CLASSES
from ai.g2_leaf_screen import Geometry, crop_evidence, geometry_features

PROGRESS_DIR = Path(__file__).resolve().parent
SCRATCH_ROOT = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201"
DEFAULT_V4_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv"
DEFAULT_STAGING_CSV = PROGRESS_DIR / "staging-v4-1-accepted.csv"
DEFAULT_BAPARI_QA = PROGRESS_DIR / "qa-bapari-ylc-decisions.csv"
DEFAULT_HOLDOUT_LOCK = PROGRESS_DIR / "holdout-reference-lock-v4-1.json"
DEFAULT_HASH_SUMMARY = PROGRESS_DIR / "hash-screen-v6-summary.json"
DEFAULT_RF_DECISION = PROGRESS_DIR / "rf-s1-s2-decision.json"
DEFAULT_OUT_DIR = SCRATCH_ROOT / "manifests"
DEFAULT_MIRROR_REPORT = PROGRESS_DIR / "split-lock-v4-1-report.json"
DEFAULT_SEED = "g2-leaf-v4-1-20261201"

VALID_SPLITS: frozenset[str] = frozenset({"train", "val_select", "val_calib"})
VALID_CLASSES: frozenset[str] = frozenset(CLASSES)
LOCKED_CLASSES: frozenset[str] = frozenset({
    "spider_mites",
    "leaf_mold",
    "healthy",
    "late_blight",
})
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
BAPARI_SOURCE = "bapari_2025_v1"
BAPARI_SPLIT_BLOCK = "bapari:nazirpur"
OOS_BUCKETS: tuple[str, ...] = ("F", "S", "M", "X")

MANIFEST_FIELDS_V4_1: tuple[str, ...] = (
    "path",
    "class_id",
    "group",
    "sha256",
    "split",
    "source",
    "domain",
    "original_sha256",
    "normalized_sha256",
    "source_file",
    "source_id",
    "source_label",
    "license",
    "attribution",
    "label_basis",
    "qa_verdict",
    "split_block",
    "local_path",
    "oos_bucket",
    "provider",
    "pathogen_taxon",
    "host_taxon",
    "obs_id",
    "session_group",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [{k: "" if v is None else str(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _det_hash(seed: str, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def _write_csv_atomic(path: Path, rows: Sequence[Mapping[str, str]], fieldnames: Sequence[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    os.replace(tmp, path)
    return _sha256_file(path)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return _sha256_file(path)


def _resolve_row_file(row: Mapping[str, str], root: Path) -> Path | None:
    for col in ("local_path", "path"):
        raw = (row.get(col) or "").strip()
        if not raw:
            continue
        p = Path(raw.replace("\\", "/"))
        cand = p if p.is_absolute() else root / p
        if cand.is_file():
            return cand
    return None


def _bapari_cross_split_sift_pairs(bapari_rows: Sequence[Mapping[str, str]], *, root: Path = REPO_ROOT) -> list[tuple[int, int]]:
    """Verify zero cross-split SIFT/RANSAC (normal + mirror) matches among kept Bapari rows."""
    geoms: dict[int, Geometry] = {}
    geoms_m: dict[int, Geometry] = {}
    for idx, row in enumerate(bapari_rows):
        fpath = _resolve_row_file(row, root)
        if fpath is None:
            raise FileNotFoundError(f"Missing Bapari image: {row.get('path')}")
        raw = fpath.read_bytes()
        try:
            geoms[idx] = geometry_features(raw, mirror=False)
        except ValueError as exc:
            if str(exc) != "insufficient_features":
                raise
            continue
        try:
            geoms_m[idx] = geometry_features(raw, mirror=True)
        except ValueError as exc:
            if str(exc) != "insufficient_features":
                raise

    sel = [i for i in sorted(geoms) if (bapari_rows[i].get("split") or "").strip() == "val_select"]
    cal = [i for i in sorted(geoms) if (bapari_rows[i].get("split") or "").strip() == "val_calib"]
    if not sel or not cal:
        return []

    desc_list = [geoms[j].descriptors for j in cal]
    idx_map = np.concatenate([np.full(len(geoms[j].descriptors), j, dtype=np.int32) for j in cal])
    all_desc = np.vstack(desc_list).astype(np.float32)
    flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 32})
    flann.add([all_desc])
    flann.train()
    k_nbrs = min(16, len(all_desc))

    cand_pairs: set[tuple[int, int]] = set()
    for i in sel:
        for qg in (geoms[i], geoms_m.get(i)):
            if qg is None:
                continue
            votes: Counter[int] = Counter()
            for nbrs in flann.knnMatch(qg.descriptors, k=k_nbrs):
                seen: set[int] = set()
                for m in nbrs:
                    tid = int(idx_map[m.trainIdx])
                    if tid not in seen:
                        seen.add(tid)
                        votes[tid] += 1
            for tid, cnt in votes.most_common(16):
                if cnt >= 6:
                    cand_pairs.add((i, tid) if i < tid else (tid, i))

    matched: list[tuple[int, int]] = []
    for i, j in sorted(cand_pairs):
        ev = crop_evidence(geoms[i], geoms[j])
        if ev is None and i in geoms_m:
            ev = crop_evidence(geoms_m[i], geoms[j])
        if ev is not None:
            matched.append((i, j))
    return matched


def evaluate_v4_1_val_select_bs_gate(
    *,
    baseline_bs_by_source: Mapping[str, int],
    s2_rf_val_rows: Sequence[Mapping[str, str]] | None = None,
    s2_rf_train_rows: Sequence[Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Fail-closed S1/S2 gate for val_select non-lab bacterial_spot."""
    base_counts = {s: int(c) for s, c in baseline_bs_by_source.items() if int(c) > 0}
    base_total = sum(base_counts.values())
    if base_total < 25:
        raise ValueError(f"val_select non-lab BS baseline {base_total} < minimum floor 25")
    if len(base_counts) < 3:
        raise ValueError(f"val_select non-lab BS sources {len(base_counts)} < required 3")

    base_max_share = max(base_counts.values()) / base_total
    s1_mode_name = f"exploratory_{base_total}_clean"
    if not s2_rf_val_rows:
        return {
            "selected_mode": "S1",
            "val_select_mode": s1_mode_name,
            "promotion_eligible": False,
            "min_bs_support": 25,
            "bs_nonlab_total": base_total,
            "bs_nonlab_sources": len(base_counts),
            "bs_nonlab_max_source_share": round(base_max_share, 6),
            "bs_nonlab_by_source": dict(sorted(base_counts.items())),
            "s2_rejection_reasons": ["s1_default_no_s2_rf_val_rows"],
        }

    reasons: list[str] = []
    k = sum(1 for r in s2_rf_val_rows if (r.get("class_id") or "").strip() == "bacterial_spot")
    if not (20 <= k <= 30):
        reasons.append("k_out_of_bounds")

    train_rows = s2_rf_train_rows or ()
    for r in (*s2_rf_val_rows, *train_rows):
        p_sha = (r.get("parent_sha256_raw") or "").strip()
        bbox = (r.get("bbox_xyxy") or "").strip()
        cdate = (r.get("capture_date") or "").strip()
        burst = (r.get("plant_burst_group") or "").strip()
        if len(p_sha) != 64 or not bbox or not cdate or not burst:
            reasons.append("missing_provenance")
            break

    val_bursts = {(r.get("plant_burst_group") or "").strip() for r in s2_rf_val_rows if (r.get("plant_burst_group") or "").strip()}
    train_bursts = {(r.get("plant_burst_group") or "").strip() for r in train_rows if (r.get("plant_burst_group") or "").strip()}
    val_parents = {(r.get("parent_sha256_raw") or "").strip() for r in s2_rf_val_rows if (r.get("parent_sha256_raw") or "").strip()}
    train_parents = {(r.get("parent_sha256_raw") or "").strip() for r in train_rows if (r.get("parent_sha256_raw") or "").strip()}
    if (val_bursts & train_bursts) or (val_parents & train_parents):
        reasons.append("split_plant_or_burst")

    combined = dict(base_counts)
    combined["tomatoyolo12_crops"] = combined.get("tomatoyolo12_crops", 0) + k
    total = sum(combined.values())
    max_share = max(combined.values()) / total
    if total < 45:
        reasons.append("total_lt_45")
    if len(combined) < 3:
        reasons.append("sources_lt_3")
    if max_share >= 0.50:
        reasons.append("max_source_share_ge_0_50")

    if not reasons:
        return {
            "selected_mode": "S2",
            "val_select_mode": "promotion_ready_s2",
            "promotion_eligible": True,
            "min_bs_support": 45,
            "bs_nonlab_total": total,
            "bs_nonlab_sources": len(combined),
            "bs_nonlab_max_source_share": round(max_share, 6),
            "bs_nonlab_by_source": dict(sorted(combined.items())),
            "s2_rejection_reasons": [],
        }

    return {
        "selected_mode": "S1",
        "val_select_mode": s1_mode_name,
        "promotion_eligible": False,
        "min_bs_support": 25,
        "bs_nonlab_total": base_total,
        "bs_nonlab_sources": len(base_counts),
        "bs_nonlab_max_source_share": round(base_max_share, 6),
        "bs_nonlab_by_source": dict(sorted(base_counts.items())),
        "s2_rejection_reasons": reasons,
    }


def validate_v4_1_split_lock(
    rows: Sequence[Mapping[str, str]],
    *,
    v4_baseline_rows: Sequence[Mapping[str, str]],
    holdout_lock: Mapping[str, Any],
    hash_screen_summary: Mapping[str, Any],
    check_bapari_sift: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Fail-closed verifier for all 6 Phase-1 split-lock invariants of G2-Leaf v4.1."""
    if not rows:
        raise ValueError("Manifest rows must not be empty")
    if hash_screen_summary.get("read_errors") != 0 or hash_screen_summary.get("sift_errors") != 0:
        raise ValueError("hash_screen_v6 reported non-zero read_errors or sift_errors")
    if hash_screen_summary.get("all_ref_id_sets_equal") is not True:
        raise ValueError("hash_screen_v6 ref ID set equality failed")
    if hash_screen_summary.get("all_candidate_stages_equal") is not True:
        raise ValueError("hash_screen_v6 candidate stage ID set equality failed")
    if hash_screen_summary.get("ZERO_HOLDOUT_COLLISIONS") is not True:
        raise ValueError("hash_screen_v6 ZERO_HOLDOUT_COLLISIONS is not true")
    if int(hash_screen_summary.get("MISSING_ATTRIBUTION", -1)) != 0:
        raise ValueError("hash_screen_v6 MISSING_ATTRIBUTION != 0")

    # 1. Exact multiset Counter equality + key uniqueness + row count on 4 locked classes
    v4_locked_keys = [
        (r["sha256"], r["class_id"], r["group"], r["split"])
        for r in v4_baseline_rows
        if r.get("class_id") in LOCKED_CLASSES
    ]
    v4_1_locked_keys = [
        (r["sha256"], r["class_id"], r["group"], r["split"])
        for r in rows
        if r.get("class_id") in LOCKED_CLASSES
    ]
    if len(v4_1_locked_keys) != len(v4_locked_keys) or len(set(v4_1_locked_keys)) != len(v4_1_locked_keys):
        raise ValueError("Invariant 1 violated: locked 4 classes row count or key uniqueness mismatch")
    if Counter(v4_1_locked_keys) != Counter(v4_locked_keys):
        raise ValueError("Invariant 1 violated: locked 4 classes multiset differs from v4")

    # Collect holdout hashes + hard blocks
    holdout_hashes: set[str] = set()
    for it in holdout_lock["items"]:
        if it.get("byte_sha256"):
            holdout_hashes.add(str(it["byte_sha256"]))
        if it.get("original_sha256"):
            holdout_hashes.add(str(it["original_sha256"]))
    hb = holdout_lock["hard_blocks"]
    eppo_ids = {str(x) for x in hb["eppo_ids"]}
    digigreen_files = {str(x).lower() for x in hb["digigreen_files"]}
    inat_obs_ids = {str(x) for x in hb["inat_obs_ids"]}

    split_counts: Counter[str] = Counter()
    per_source: Counter[str] = Counter()
    per_class: Counter[str] = Counter()
    per_domain: Counter[str] = Counter()
    per_split_class_domain: dict[str, Counter[str]] = defaultdict(Counter)
    val_select_bs_by_source: Counter[str] = Counter()
    val_calib_bs_nonlab_by_source: Counter[str] = Counter()
    val_calib_oos_buckets: Counter[str] = Counter()
    val_calib_total_neg = 0

    wur_sm_train = 0
    plantcity_bs_train = 0
    scidb_counts: Counter[str] = Counter()
    bapari_splits: Counter[str] = Counter()
    bapari_ylc_splits: Counter[str] = Counter()

    field_splits: dict[str, dict[str, set[str]]] = {
        f: defaultdict(set) for f in ("group", "split_block", "sha256", "path")
    }
    bapari_sb_sources: set[str] = set()
    inat_field_sets: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    for idx, row in enumerate(rows):
        sp = (row.get("split") or "").strip()
        cls_id = (row.get("class_id") or "").strip()
        src = (row.get("source") or "").strip()
        dom = (row.get("domain") or "").strip()
        path = (row.get("path") or "").strip()
        sha = (row.get("sha256") or "").strip()
        orig_sha = (row.get("original_sha256") or "").strip()
        norm_sha = (row.get("normalized_sha256") or "").strip()
        grp = (row.get("group") or "").strip()
        sb = (row.get("split_block") or "").strip()
        lic = (row.get("license") or "").strip()
        attr = (row.get("attribution") or "").strip()
        oos_bkt = (row.get("oos_bucket") or "").strip()

        if sp not in VALID_SPLITS:
            raise ValueError(f"Row {idx} invalid split {sp!r}")
        if cls_id not in VALID_CLASSES:
            raise ValueError(f"Row {idx} invalid class_id {cls_id!r}")
        if not path or not sha or not grp or not src or not dom:
            raise ValueError(f"Row {idx} missing required fields")
        if not lic or not attr:
            raise ValueError(f"Row {idx} ({src}) empty license or attribution")
        if src in BANNED_SOURCES:
            raise ValueError(f"Banned source {src!r} at row {idx}")

        for hv in (sha, orig_sha, norm_sha):
            if hv and hv in holdout_hashes:
                raise ValueError(f"Row {idx} ({src}) collides with holdout hash {hv}")
        if "eppo" in src.lower() and (row.get("source_id") or "").strip() in eppo_ids:
            raise ValueError(f"Hard-blocked EPPO ID at row {idx}")
        if "digigreen" in src.lower() and Path(path).name.lower() in digigreen_files:
            raise ValueError(f"Hard-blocked DigiGreen file at row {idx}")
        obs_id = (row.get("obs_id") or "").strip()
        if obs_id and obs_id in inat_obs_ids:
            raise ValueError(f"Hard-blocked iNat obs_id {obs_id} at row {idx}")

        if src == "wur_spidermite_v1" and cls_id == "spider_mites" and sp == "train":
            wur_sm_train += 1
        if src == "plantcity" and cls_id == "bacterial_spot" and sb == "g2v3_hist_comp:1180" and sp == "train":
            plantcity_bs_train += 1
        if src == "scidb_multimodal_tomato_2026":
            if sp != "train" or sb != "scidb:greenhouse_cohort":
                raise ValueError(f"scidb_multimodal_tomato_2026 escaped train cohort at row {idx}")
            scidb_counts[cls_id] += 1

        if src == BAPARI_SOURCE:
            bapari_splits[sp] += 1
            if sp == "train":
                raise ValueError("bapari_2025_v1 has row in train")
            if cls_id == "bacterial_spot":
                raise ValueError("bapari_2025_v1 bacterial_spot must have 0 rows in v4.1")
            if cls_id == "yellow_leaf_curl":
                bapari_ylc_splits[sp] += 1

        if src in {"tomatoyolo12_crops", "ict_designed"} and sp != "train":
            raise ValueError(f"S1 policy violated: Roboflow source {src} in split {sp!r}")

        if src in {"inat_nontomato_leaf_spots", "inat_solanaceae_weeds"}:
            for fname in ("obs_id", "session_group", "pathogen_taxon", "host_taxon"):
                val = (row.get(fname) or "").strip()
                if val:
                    inat_field_sets[src, sp, fname].add(val)

        for fname, val in (("group", grp), ("split_block", sb), ("sha256", sha), ("path", path)):
            if val:
                field_splits[fname][val].add(sp)
        if sb == BAPARI_SPLIT_BLOCK:
            bapari_sb_sources.add(src)

        split_counts[sp] += 1
        per_source[src] += 1
        per_class[cls_id] += 1
        per_domain[dom] += 1
        per_split_class_domain[sp][f"{cls_id}:{dom}"] += 1

        if sp == "val_select" and cls_id == "bacterial_spot" and dom not in {"controlled", "lab"}:
            val_select_bs_by_source[src] += 1
        elif sp == "val_calib":
            if cls_id.startswith("not_tomato_"):
                val_calib_total_neg += 1
            if oos_bkt:
                if oos_bkt not in OOS_BUCKETS:
                    raise ValueError(f"Invalid oos_bucket {oos_bkt!r} at row {idx}")
                val_calib_oos_buckets[oos_bkt] += 1
            if cls_id == "bacterial_spot" and dom not in {"controlled", "lab"}:
                val_calib_bs_nonlab_by_source[src] += 1

    # 2. Historical train blocks preserved
    if wur_sm_train != 517:
        raise ValueError(f"wur_spidermite_v1 SM train={wur_sm_train} != 517")
    if plantcity_bs_train != 399:
        raise ValueError(f"plantcity BS train (g2v3_hist_comp:1180)={plantcity_bs_train} != 399")
    if scidb_counts["bacterial_spot"] != 230 or scidb_counts["leaf_mold"] != 50 or scidb_counts["late_blight"] != 33:
        raise ValueError(f"scidb_multimodal_tomato_2026 train counts drifted: {dict(scidb_counts)}")

    # 3. Cross-split disjointness
    for fname in ("group", "sha256", "path"):
        for val, splits in field_splits[fname].items():
            if len(splits) > 1:
                raise ValueError(f"Cross-split {fname} leakage: {val!r} in {sorted(splits)}")
    for sb_val, splits in field_splits["split_block"].items():
        if len(splits) <= 1:
            continue
        if sb_val == BAPARI_SPLIT_BLOCK and splits == {"val_select", "val_calib"} and bapari_sb_sources == {BAPARI_SOURCE}:
            continue
        raise ValueError(f"Cross-split split_block leakage: {sb_val!r} in {sorted(splits)}")

    # 3b. Session-group disjointness between train and val_select (MINOR #1)
    sess_train = {r["session_group"].strip() for r in rows if r["split"] == "train" and (r.get("session_group") or "").strip()}
    sess_val_select = {r["session_group"].strip() for r in rows if r["split"] == "val_select" and (r.get("session_group") or "").strip()}
    sess_overlap = sess_train & sess_val_select
    if sess_overlap:
        raise ValueError(f"Cross-split session_group leakage between train and val_select: {sorted(sess_overlap)[:5]}")

    # 4. S1/S2 BS gate
    mode_gate = evaluate_v4_1_val_select_bs_gate(baseline_bs_by_source=val_select_bs_by_source)

    # 5. Hard OOS source & independent per-field iNat disjointness + val_calib floors
    train_sources = {r["source"] for r in rows if r["split"] == "train"}
    calib_sources = {r["source"] for r in rows if r["split"] == "val_calib"}
    for tr_only_src in ("shabrina_potato_field_2024", "deepweeds_field"):
        if tr_only_src in calib_sources:
            raise ValueError(f"Hard OOS train-only source {tr_only_src} leaked into val_calib")
    if "makerere_ibean_field" in train_sources:
        raise ValueError("Hard OOS val_calib-only source makerere_ibean_field leaked into train")

    inat_disjoint_report: dict[str, dict[str, Any]] = {}
    for slug, taxon_field in (
        ("inat_nontomato_leaf_spots", "pathogen_taxon"),
        ("inat_solanaceae_weeds", "host_taxon"),
    ):
        inat_disjoint_report[slug] = {}
        for fname in ("obs_id", "session_group", taxon_field):
            tr_set = inat_field_sets[slug, "train", fname]
            ca_set = inat_field_sets[slug, "val_calib", fname]
            if not tr_set or not ca_set:
                raise ValueError(f"{slug} missing {fname} values in train or val_calib")
            overlap = tr_set & ca_set
            if overlap:
                raise ValueError(f"{slug} independent field {fname} overlaps train & val_calib: {sorted(overlap)[:5]}")
            inat_disjoint_report[slug][fname] = {
                "train_unique": len(tr_set),
                "val_calib_unique": len(ca_set),
                "intersection": 0,
            }

    hard_oos_total = sum(val_calib_oos_buckets.values())
    if val_calib_total_neg < 500:
        raise ValueError(f"val_calib total_neg={val_calib_total_neg} < required 500")
    if hard_oos_total < 300:
        raise ValueError(f"val_calib hard_oos_total={hard_oos_total} < required 300")

    # 6. Bapari cross-split SIFT/RANSAC check
    bapari_rows = [r for r in rows if r["source"] == BAPARI_SOURCE]
    cross_bap_count = 0
    if check_bapari_sift and bapari_rows:
        cross_bap = _bapari_cross_split_sift_pairs(bapari_rows, root=repo_root)
        cross_bap_count = len(cross_bap)
        if cross_bap:
            i, j = cross_bap[0]
            raise ValueError(
                f"Cross-split Bapari SIFT/RANSAC leakage ({len(cross_bap)} pairs; "
                f"e.g. {bapari_rows[i].get('path')} <-> {bapari_rows[j].get('path')})"
            )

    def _split_summary(sp_name: str, *, include_bapari: bool) -> dict[str, Any]:
        sub = [r for r in rows if r["split"] == sp_name and (include_bapari or r["source"] != BAPARI_SOURCE)]
        return {
            "total": len(sub),
            "by_class": dict(sorted(Counter(r["class_id"] for r in sub).items())),
            "nonlab_by_class": dict(
                sorted(Counter(r["class_id"] for r in sub if r["domain"] not in {"controlled", "lab"}).items())
            ),
        }

    return {
        "schema_version": 2,
        "generated_utc": datetime.now(UTC).isoformat(),
        "passed": True,
        "total_rows": len(rows),
        "selected_mode": mode_gate["selected_mode"],
        "val_select_mode": mode_gate["val_select_mode"],
        "promotion_eligible": mode_gate["promotion_eligible"],
        "min_bs_support": mode_gate["min_bs_support"],
        "mode_gate": mode_gate,
        "split_counts": dict(sorted(split_counts.items())),
        "per_source_counts": dict(sorted(per_source.items())),
        "per_class_counts": dict(sorted(per_class.items())),
        "per_domain_counts": dict(sorted(per_domain.items())),
        "per_split_class_domain_counts": {k: dict(sorted(v.items())) for k, v in sorted(per_split_class_domain.items())},
        "locked_4_classes_verified": True,
        "historical_train_blocks_verified": {
            "wur_sm_train": wur_sm_train,
            "plantcity_bs_train": plantcity_bs_train,
            "scidb_bs_train": scidb_counts["bacterial_spot"],
            "scidb_lm_train": scidb_counts["leaf_mold"],
            "scidb_lb_train": scidb_counts["late_blight"],
        },
        "bapari_policy": {
            "split_counts": dict(sorted(bapari_splits.items())),
            "bs_rows_remaining": 0,
            "ylc_val_select": bapari_ylc_splits["val_select"],
            "ylc_val_calib": bapari_ylc_splits["val_calib"],
            "cross_split_sift_pairs": cross_bap_count,
        },
        "val_select_with_and_without_bapari": {
            "with_bapari": _split_summary("val_select", include_bapari=True),
            "without_bapari": _split_summary("val_select", include_bapari=False),
        },
        "val_calib_with_and_without_bapari": {
            "with_bapari": _split_summary("val_calib", include_bapari=True),
            "without_bapari": _split_summary("val_calib", include_bapari=False),
        },
        "val_calib_counts": {
            "total_neg": val_calib_total_neg,
            "hard_oos_total": hard_oos_total,
            "hard_oos_buckets": {b: val_calib_oos_buckets[b] for b in OOS_BUCKETS},
            "nonlab_bs_by_source": dict(sorted(val_calib_bs_nonlab_by_source.items())),
            "nonlab_bs_total": sum(val_calib_bs_nonlab_by_source.values()),
            "low_bs_nonlab_coverage_note": (
                "After removing 5 bapari_2025_v1 BS rows from val_calib, only 7 plantdoc non-lab BS rows remain "
                "in val_calib; report BS non-lab calibration coverage caveat explicitly."
            ),
        },
        "hard_oos_inat_independent_disjointness": inat_disjoint_report,
        "holdout_hash_overlap": 0,
        "missing_license_or_attribution": 0,
    }


def _assign_staging_rows(
    staging_rows: Sequence[Mapping[str, str]],
    *,
    seed: str,
) -> list[dict[str, str]]:
    """Convert staging-v4-1-accepted.csv rows into 24-column manifest rows with group-locked splits."""
    out: list[dict[str, str]] = []
    flex_by_source: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))

    for raw in staging_rows:
        src = raw["source"].strip()
        cls_id = raw["class_id"].strip()
        dom = raw["domain"].strip()
        hint = raw["split_hint"].strip()
        sb = raw["split_block"].strip()
        sess = raw["session_group"].strip()
        rec_id = raw["source_record_id"].strip()
        rel_path = raw["path"].strip().replace("\\", "/")
        sha_crop = raw["sha256_cropped"].strip()
        sha_raw = raw["sha256_raw"].strip()

        grp = sb or sess or f"{src}:{rec_id}"
        # Keep split_block disjoint for iNat OOS slugs split across train_only / val_calib_only
        if src in {"inat_nontomato_leaf_spots", "inat_solanaceae_weeds"} and sb in {src, ""}:
            sb = f"{src}:{hint}:{raw['obs_id'].strip() or rec_id}"
            grp = sb

        row: dict[str, str] = {
            "path": rel_path,
            "class_id": cls_id,
            "group": grp,
            "sha256": sha_crop,
            "split": "",
            "source": src,
            "domain": dom,
            "original_sha256": sha_raw,
            "normalized_sha256": "",
            "source_file": Path(rel_path).name,
            "source_id": rec_id,
            "source_label": cls_id,
            "license": raw["license"].strip(),
            "attribution": raw["attribution"].strip(),
            "label_basis": "visual_qa_v4_1",
            "qa_verdict": "keep",
            "split_block": sb or grp,
            "local_path": rel_path,
            "oos_bucket": raw["oos_bucket"].strip(),
            "provider": raw["provider"].strip(),
            "pathogen_taxon": raw["pathogen_taxon"].strip(),
            "host_taxon": raw["host_taxon"].strip(),
            "obs_id": raw["obs_id"].strip(),
            "session_group": sess,
        }

        if hint in {"train", "train_only"}:
            row["split"] = "train"
            out.append(row)
        elif hint == "val_select":
            row["split"] = "val_select"
            out.append(row)
        elif hint == "val_calib_only":
            row["split"] = "val_calib"
            out.append(row)
        elif hint == "train_or_val_select":
            flex_by_source[src][row["split_block"]].append(row)
        else:
            raise ValueError(f"Unsupported split_hint={hint!r} for source={src!r}")

    # Deterministic session_group-locked train / val_select split (~20% val_select) for flex sources
    # MINOR #1 fix: never allow any session_group to span both train and val_select.
    fixed_train_sessions: set[str] = {
        r["session_group"].strip() for r in out if r["split"] == "train" and r["session_group"].strip()
    }
    fixed_val_sessions: set[str] = {
        r["session_group"].strip() for r in out if r["split"] == "val_select" and r["session_group"].strip()
    }

    val_frac_by_source = {
        "agmmu_v1_sls": 0.20,
        "inat_sls_new": 0.25,
        "inat_alternaria_eb": 0.20,
    }
    for src, blocks in sorted(flex_by_source.items()):
        # Group flex rows by session_group (fallback to split_block) so a session never splits across train/val_select
        session_buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
        for blk_rows in blocks.values():
            for r in blk_rows:
                skey = r["session_group"].strip() or r["split_block"].strip()
                session_buckets[skey].append(r)
        frac = val_frac_by_source.get(src, 0.20)
        ordered_keys = sorted(session_buckets, key=lambda b: _det_hash(seed, f"{src}:{b}"))
        total_imgs = sum(len(session_buckets[b]) for b in ordered_keys)
        target_val = max(1, round(total_imgs * frac))
        val_acc = 0
        for skey in ordered_keys:
            s_rows = session_buckets[skey]
            if skey in fixed_train_sessions:
                chosen = "train"
            elif skey in fixed_val_sessions:
                chosen = "val_select"
                val_acc += len(s_rows)
            elif val_acc < target_val:
                chosen = "val_select"
                val_acc += len(s_rows)
                fixed_val_sessions.add(skey)
            else:
                chosen = "train"
                fixed_train_sessions.add(skey)
            for r in s_rows:
                r["split"] = chosen
                out.append(r)

    return out


def build_v4_1_manifests(
    *,
    v4_manifest_csv: Path = DEFAULT_V4_MANIFEST,
    staging_csv: Path = DEFAULT_STAGING_CSV,
    bapari_qa_csv: Path = DEFAULT_BAPARI_QA,
    holdout_lock_json: Path = DEFAULT_HOLDOUT_LOCK,
    hash_summary_json: Path = DEFAULT_HASH_SUMMARY,
    out_dir: Path = DEFAULT_OUT_DIR,
    mirror_report_json: Path = DEFAULT_MIRROR_REPORT,
    seed: str = DEFAULT_SEED,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Build train-val-calib-v4-1.csv and split-lock-v4-1-report.json (plus mirror)."""
    v4_rows = _read_csv(v4_manifest_csv)
    bapari_qa = _read_csv(bapari_qa_csv)
    bapari_keep_shas = {r["sha256"].strip() for r in bapari_qa if r["qa_verdict"].strip().lower() == "keep"}
    bapari_drop_shas = {r["sha256"].strip() for r in bapari_qa if r["qa_verdict"].strip().lower() == "drop"}
    bapari_keep_groups = {r["group"].strip() for r in bapari_qa if r["qa_verdict"].strip().lower() == "keep"}
    bapari_drop_groups = {r["group"].strip() for r in bapari_qa if r["qa_verdict"].strip().lower() == "drop"}
    if bapari_keep_groups & bapari_drop_groups:
        raise ValueError("bapari YLC blind-triage must be whole-group")

    kept_v4: list[dict[str, str]] = []
    dropped_bapari_bs = 0
    dropped_bapari_ylc = 0
    for r in v4_rows:
        src = r["source"].strip()
        cls_id = r["class_id"].strip()
        sha = r["sha256"].strip()
        if src == BAPARI_SOURCE and cls_id == "bacterial_spot":
            dropped_bapari_bs += 1
            continue
        if src == BAPARI_SOURCE and cls_id == "yellow_leaf_curl":
            if sha in bapari_drop_shas:
                dropped_bapari_ylc += 1
                continue
            if sha not in bapari_keep_shas:
                raise ValueError(f"Unclassified bapari YLC sha256={sha}")
        nr = {k: (r.get(k) or "").strip() for k in MANIFEST_FIELDS_V4_1}
        kept_v4.append(nr)

    staging_rows = _read_csv(staging_csv)
    new_rows = _assign_staging_rows(staging_rows, seed=seed)
    combined_rows = [*kept_v4, *new_rows]

    holdout_lock = json.loads(holdout_lock_json.read_text(encoding="utf-8"))
    hash_summary = json.loads(hash_summary_json.read_text(encoding="utf-8"))

    report = validate_v4_1_split_lock(
        combined_rows,
        v4_baseline_rows=v4_rows,
        holdout_lock=holdout_lock,
        hash_screen_summary=hash_summary,
        check_bapari_sift=True,
        repo_root=root,
    )
    report["v4_baseline_rows"] = len(v4_rows)
    report["dropped_bapari_bs_rows"] = dropped_bapari_bs
    report["dropped_bapari_ylc_rows"] = dropped_bapari_ylc
    report["added_v4_1_rows"] = len(new_rows)

    manifest_path = out_dir / "train-val-calib-v4-1.csv"
    report_path = out_dir / "split-lock-v4-1-report.json"
    manifest_sha = _write_csv_atomic(manifest_path, combined_rows, MANIFEST_FIELDS_V4_1)
    report["manifest_csv"] = manifest_path.relative_to(root).as_posix()
    report["manifest_sha256"] = manifest_sha
    _write_json_atomic(report_path, report)
    _write_json_atomic(mirror_report_json, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build leak-free G2-Leaf v4.1 manifests and split-lock report.")
    parser.add_argument("--v4-manifest", type=Path, default=DEFAULT_V4_MANIFEST)
    parser.add_argument("--staging-csv", type=Path, default=DEFAULT_STAGING_CSV)
    parser.add_argument("--bapari-qa", type=Path, default=DEFAULT_BAPARI_QA)
    parser.add_argument("--holdout-lock", type=Path, default=DEFAULT_HOLDOUT_LOCK)
    parser.add_argument("--hash-summary", type=Path, default=DEFAULT_HASH_SUMMARY)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--mirror-report", type=Path, default=DEFAULT_MIRROR_REPORT)
    parser.add_argument("--seed", type=str, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    report = build_v4_1_manifests(
        v4_manifest_csv=args.v4_manifest,
        staging_csv=args.staging_csv,
        bapari_qa_csv=args.bapari_qa,
        holdout_lock_json=args.holdout_lock,
        hash_summary_json=args.hash_summary,
        out_dir=args.out_dir,
        mirror_report_json=args.mirror_report,
        seed=args.seed,
        root=REPO_ROOT,
    )
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "total_rows": report["total_rows"],
                "split_counts": report["split_counts"],
                "selected_mode": report["selected_mode"],
                "val_select_mode": report["val_select_mode"],
                "promotion_eligible": report["promotion_eligible"],
                "val_select_nonlab_bs": report["mode_gate"]["bs_nonlab_by_source"],
                "val_calib_counts": report["val_calib_counts"],
                "bapari_policy": report["bapari_policy"],
            },
            indent=2,
        )
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
