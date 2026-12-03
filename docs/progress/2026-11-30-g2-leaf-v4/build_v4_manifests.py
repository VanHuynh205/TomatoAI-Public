"""Build leak-free G2-Leaf v4 manifests, ylcv-clean-holdout, split-lock report, and review gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.cnn_gru_train import cnn_bigru_weights_strict
from ai.dinov3_field import CLASSES
from ai.g2_leaf_screen import Geometry, crop_evidence, geometry_features

PROGRESS_DIR = Path(__file__).resolve().parent
SCRATCH_ROOT = REPO_ROOT / ".scratch/g2-leaf-v4-20261130"
DEFAULT_V3_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v3-20261129/manifests/train-val-calib-v3.csv"
DEFAULT_HASH_SCREEN_V5 = SCRATCH_ROOT / "hash_screen_v5"
DEFAULT_YLCV_STAGING = PROGRESS_DIR / "ylcv-clean-holdout-staging.csv"
DEFAULT_OUT_DIR = SCRATCH_ROOT / "manifests"
DEFAULT_REVIEW_GATE = REPO_ROOT / "docs/verification/2026-11-30-g2-v4-review-gate.json"
DEFAULT_SIGNOFF = PROGRESS_DIR / "user-signoff-v4.json"
DEFAULT_SEED = "g2-leaf-v4-20261130"

VALID_SPLITS: frozenset[str] = frozenset({"train", "val_select", "val_calib"})
VALID_CLASSES: frozenset[str] = frozenset(CLASSES)
LOCKED_TRAIN_CLASSES: frozenset[str] = frozenset({
    "spider_mites",
    "leaf_mold",
    "early_blight",
    "healthy",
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
PROTECTED_HOLDOUT_CORPORA: frozenset[str] = frozenset({
    "legacy",
    "external",
    "plantdisease",
    "slif",
    "rar",
    "new_unseen_holdout",
    "ylcv_clean_holdout",
})
TRAIN_ONLY_LOCKED_SOURCES: frozenset[str] = frozenset({
    "scidb_multimodal_tomato_2026",
    "wur_spidermite_v1",
    "hossain_v1",
    "sheikh_v1",
    "tomato_greenhouse_burusa",
    "chen_tomato_disease_2025",
    "potatomato_2026",
})
BAPARI_SOURCE = "bapari_2025_v1"
BAPARI_SPLIT_BLOCK = "bapari:nazirpur"
OOS_BUCKETS: tuple[str, ...] = ("F", "S", "M", "X")

V4_SAMPLER_SAMPLES = 5760
V4_SAMPLER_CAPS: dict[str, float] = {
    "field": 1.6,
    "greenhouse": 0.45,
    "other": 1.5,
    "controlled": 1.15,
    "negative": 1.05,
}
V4_SAMPLER_DOMAIN_SHARES: dict[str, float] = {
    "field": 0.60,
    "greenhouse": 0.12,
    "controlled": 0.18,
    "other": 0.10,
}
V4_SAMPLER_MAX_DOMAIN_SHARES: dict[str, float] = {"greenhouse": 0.35}
V4_SAMPLER_MAX_CLASS_RATIO = 1.05
V4_SAMPLER_MAX_SOURCE_SHARE = 0.45

MANIFEST_FIELDS_V4: tuple[str, ...] = (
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
)
YLCV_HOLDOUT_FIELDS: tuple[str, ...] = (
    "path",
    "local_path",
    "class_id",
    "source",
    "domain",
    "group",
    "split_block",
    "sha256",
    "source_file",
    "source_id",
    "source_label",
    "license",
    "attribution",
    "label_basis",
    "qa_verdict",
    "role_hint",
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
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return _sha256_file(path)


def _normalize_domain(domain: str) -> str:
    d = domain.strip()
    return "field" if d == "outdoor_field" else d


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


def _bapari_geometry_pairs(
    bapari_rows: Sequence[Mapping[str, str]],
    *,
    root: Path = REPO_ROOT,
    cross_split_only: bool = False,
) -> list[tuple[int, int]]:
    """Find pairwise SIFT/RANSAC (normal + mirror) geometric matches across Bapari rows."""
    geoms: dict[int, Geometry] = {}
    geoms_m: dict[int, Geometry] = {}
    for idx, row in enumerate(bapari_rows):
        fpath = _resolve_row_file(row, root)
        if fpath is None:
            continue
        raw = fpath.read_bytes()
        try:
            geoms[idx] = geometry_features(raw, mirror=False)
        except (ValueError, OSError, cv2.error):
            continue
        try:
            geoms_m[idx] = geometry_features(raw, mirror=True)
        except (ValueError, OSError, cv2.error):
            pass

    valid = sorted(geoms)
    if len(valid) < 2:
        return []

    cand_pairs: set[tuple[int, int]] = set()
    if cross_split_only:
        sel = [i for i in valid if (bapari_rows[i].get("split") or "").strip() == "val_select"]
        cal = [i for i in valid if (bapari_rows[i].get("split") or "").strip() == "val_calib"]
        if not sel or not cal:
            return []
        desc_list = [geoms[j].descriptors for j in cal]
        idx_map = np.concatenate([np.full(len(geoms[j].descriptors), j, dtype=np.int32) for j in cal])
        all_desc = np.vstack(desc_list).astype(np.float32)
        flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 32})
        flann.add([all_desc])
        flann.train()
        k_nbrs = min(16, len(all_desc))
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
    else:
        desc_list = [geoms[i].descriptors for i in valid]
        idx_map = np.concatenate([np.full(len(geoms[i].descriptors), i, dtype=np.int32) for i in valid])
        all_desc = np.vstack(desc_list).astype(np.float32)
        flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 32})
        flann.add([all_desc])
        flann.train()
        k_nbrs = min(16, len(all_desc))
        for i in valid:
            for qg in (geoms[i], geoms_m.get(i)):
                if qg is None:
                    continue
                votes = Counter()
                for nbrs in flann.knnMatch(qg.descriptors, k=k_nbrs):
                    seen = set()
                    for m in nbrs:
                        tid = int(idx_map[m.trainIdx])
                        if tid != i and tid not in seen:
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


def evaluate_v4_mode_gate(bs_nonlab_by_source: Mapping[str, int]) -> dict[str, Any]:
    """Fail-closed mode gate: v4-full requires >=45, >=3 sources, <50%/source; else v4-core."""
    counts = {s: int(c) for s, c in bs_nonlab_by_source.items() if int(c) > 0}
    total = sum(counts.values())
    if total < 25:
        raise ValueError(f"BS non-lab val_select count {total} < minimum floor 25")
    n_sources = len(counts)
    max_source_share = max(counts.values()) / total
    if total >= 45 and n_sources >= 3 and max_source_share < 0.5:
        return {
            "run_mode": "v4-full",
            "promotion_eligible": True,
            "min_bs_support": 45,
            "bs_nonlab_total": total,
            "bs_nonlab_sources": n_sources,
            "bs_nonlab_max_source_share": round(max_source_share, 6),
            "bs_nonlab_by_source": dict(sorted(counts.items())),
        }
    return {
        "run_mode": "v4-core",
        "promotion_eligible": False,
        "min_bs_support": 25,
        "bs_nonlab_total": total,
        "bs_nonlab_sources": n_sources,
        "bs_nonlab_max_source_share": round(max_source_share, 6),
        "bs_nonlab_by_source": dict(sorted(counts.items())),
    }


def verify_v4_sampler(train_rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Run exact v4 cnn_bigru_weights_strict on train rows and verify max(|delta|) <= 0.05."""
    share_sum = sum(V4_SAMPLER_DOMAIN_SHARES.values())
    if abs(share_sum - 1.0) > 1e-6:
        raise ValueError(f"sampler_domain_shares must sum to 1.0, got {share_sum}")
    dict_rows = [dict(r) for r in train_rows]
    weights, deltas = cnn_bigru_weights_strict(
        dict_rows,
        samples=V4_SAMPLER_SAMPLES,
        caps=V4_SAMPLER_CAPS,
        domain_shares=V4_SAMPLER_DOMAIN_SHARES,
        max_class_ratio=V4_SAMPLER_MAX_CLASS_RATIO,
        max_source_share=V4_SAMPLER_MAX_SOURCE_SHARE,
        max_domain_shares=V4_SAMPLER_MAX_DOMAIN_SHARES,
        classes=CLASSES,
    )
    delta_by_class = {cls_id: round(float(d), 6) for cls_id, d in zip(CLASSES, deltas, strict=True)}
    max_abs_delta = max(abs(float(d)) for d in deltas)
    draws_by_class: defaultdict[str, float] = defaultdict(float)
    draws_by_domain: defaultdict[str, float] = defaultdict(float)
    draws_by_source: defaultdict[str, float] = defaultdict(float)
    for row, w in zip(dict_rows, weights, strict=True):
        draws_by_class[row["class_id"]] += float(w)
        dom_bucket = "negative" if row["class_id"].startswith("not_tomato_") else (
            row["domain"] if row["domain"] in ("field", "greenhouse", "controlled") else "other"
        )
        draws_by_domain[dom_bucket] += float(w)
        draws_by_source[row["source"]] += float(w)

    if max_abs_delta > 0.05 or not math.isfinite(max_abs_delta):
        raise ValueError(f"Sampler max(|delta|)={max_abs_delta:.6f} exceeds 0.05 (deltas={delta_by_class})")

    return {
        "samples_per_epoch": V4_SAMPLER_SAMPLES,
        "sampler_caps": dict(V4_SAMPLER_CAPS),
        "sampler_domain_shares": dict(V4_SAMPLER_DOMAIN_SHARES),
        "sampler_domain_shares_sum": round(share_sum, 6),
        "max_domain_shares": dict(V4_SAMPLER_MAX_DOMAIN_SHARES),
        "max_class_ratio": V4_SAMPLER_MAX_CLASS_RATIO,
        "max_source_share": V4_SAMPLER_MAX_SOURCE_SHARE,
        "max_abs_delta": round(max_abs_delta, 6),
        "delta_by_class": delta_by_class,
        "effective_draws_by_class": {k: round(v, 2) for k, v in sorted(draws_by_class.items())},
        "effective_draws_by_domain": {k: round(v, 2) for k, v in sorted(draws_by_domain.items())},
        "effective_draws_by_source": {k: round(v, 2) for k, v in sorted(draws_by_source.items())},
    }


def collect_all_7_holdout_hashes(
    ylcv_holdout_rows: Sequence[Mapping[str, str]],
    hash_screen_v5_images_csv: Path,
) -> set[str]:
    """Collect byte/original/expected SHA-256 hashes across all 7 protected holdouts."""
    hashes: set[str] = set()
    for r in ylcv_holdout_rows:
        for col in ("sha256", "original_sha256"):
            val = (r.get(col) or "").strip()
            if val:
                hashes.add(val)
    if hash_screen_v5_images_csv.is_file():
        for rec in _read_csv(hash_screen_v5_images_csv):
            if rec.get("corpus") in PROTECTED_HOLDOUT_CORPORA:
                for col in ("byte_sha256", "expected_sha256", "original_sha256"):
                    val = (rec.get(col) or "").strip()
                    if val:
                        hashes.add(val)
    return hashes


def validate_v4_split_lock(
    rows: Sequence[Mapping[str, str]],
    *,
    v3_baseline_rows: Sequence[Mapping[str, str]],
    hash_screen_summary: Mapping[str, Any],
    holdout_hashes: AbstractSet[str],
    bapari_geom_pairs: Sequence[tuple[str, str]] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Fail-closed verifier for all 9 G2-Leaf v4 split-lock, mode, sampler, and leak invariants."""
    if not rows:
        raise ValueError("Manifest rows must not be empty")
    if not holdout_hashes:
        raise ValueError("holdout_hashes must not be empty")
    if hash_screen_summary.get("ZERO_HOLDOUT_COLLISIONS") is not True:
        raise ValueError("hash_screen_v5 summary does not report ZERO_HOLDOUT_COLLISIONS=true")
    if int(hash_screen_summary.get("MISSING_ATTRIBUTION", -1)) != 0:
        raise ValueError(f"hash_screen_v5 MISSING_ATTRIBUTION={hash_screen_summary.get('MISSING_ATTRIBUTION')} != 0")

    protected_counts = hash_screen_summary.get("protected_holdout_counts", {})
    if not isinstance(protected_counts, Mapping) or set(protected_counts) < PROTECTED_HOLDOUT_CORPORA:
        raise ValueError(f"hash_screen_v5 must cover all 7 holdouts, got {sorted(protected_counts)}")

    # Invariant (1): 4 locked classes train rows match v3 exactly
    v3_locked_train = Counter(
        (r["class_id"], r["source"], r["sha256"])
        for r in v3_baseline_rows
        if r.get("split") == "train" and r.get("class_id") in LOCKED_TRAIN_CLASSES
    )
    v4_locked_train = Counter(
        (r["class_id"], r["source"], r["sha256"])
        for r in rows
        if r.get("split") == "train" and r.get("class_id") in LOCKED_TRAIN_CLASSES
    )
    if v4_locked_train != v3_locked_train:
        raise ValueError("Invariant 1 violated: 4 locked classes train rows differ from train-val-calib-v3.csv")

    split_counts: Counter[str] = Counter()
    bapari_splits: Counter[str] = Counter()
    val_select_bs_by_source: Counter[str] = Counter()
    val_select_lb_nonlab = 0
    val_select_ylc_nonlab = 0
    train_rows: list[Mapping[str, str]] = []
    train_groups: set[str] = set()
    train_split_blocks: set[str] = set()
    hard_oos_calib_buckets: Counter[str] = Counter()
    hard_oos_calib_sources: set[str] = set()
    hard_oos_train_sources: set[str] = set()
    scidb_bs_train = 0
    wur_sm_train = 0

    field_splits: dict[str, dict[str, set[str]]] = {
        f: defaultdict(set) for f in ("group", "split_block", "sha256", "original_sha256", "path")
    }
    bapari_sb_sources: set[str] = set()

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
        attr = (row.get("attribution") or "").strip()
        lic = (row.get("license") or "").strip()
        oos_bkt = (row.get("oos_bucket") or "").strip()
        src_lbl = (row.get("source_label") or "").strip()

        if sp not in VALID_SPLITS:
            raise ValueError(f"Row {idx} invalid split {sp!r}")
        if cls_id not in VALID_CLASSES:
            raise ValueError(f"Row {idx} invalid class_id {cls_id!r}")
        if not path or not sha or not grp or not src or not dom:
            raise ValueError(f"Row {idx} missing required fields")
        # Invariant (9): 0 empty attribution or license
        if not attr:
            raise ValueError(f"Row {idx} ({src} {path}) has empty attribution")
        if not lic:
            raise ValueError(f"Row {idx} ({src} {path}) has empty license")
        # Invariant (8): 0 banned sources or rejected labels
        if src in BANNED_SOURCES:
            raise ValueError(f"Banned source {src!r} found at row {idx}")
        if src == "fieldplant_v11" and "brown spot" in src_lbl.lower():
            raise ValueError(f"Rejected fieldplant_v11 Brown Spots row found at {idx}")
        # Invariant (2): scidb & wur 100% in train
        if src in TRAIN_ONLY_LOCKED_SOURCES and sp != "train":
            raise ValueError(f"Train-only source {src} leaked into split {sp!r}")
        if src == "scidb_multimodal_tomato_2026" and cls_id == "bacterial_spot" and sp == "train":
            scidb_bs_train += 1
        if src == "wur_spidermite_v1" and cls_id == "spider_mites" and sp == "train":
            wur_sm_train += 1
        # Invariant (3): bapari 0 rows in train
        if src == BAPARI_SOURCE:
            bapari_splits[sp] += 1
            if sp == "train":
                raise ValueError("bapari_2025_v1 must have 0 rows in train")
        # Invariant (7): 0 holdout hash collisions
        for h_val in (sha, orig_sha, norm_sha):
            if h_val and h_val in holdout_hashes:
                raise ValueError(f"Row {idx} ({src} {path}) collides with protected holdout hash {h_val}")

        for f_name, val in (("group", grp), ("split_block", sb), ("sha256", sha), ("original_sha256", orig_sha), ("path", path)):
            if val:
                field_splits[f_name][val].add(sp)
        if sb == BAPARI_SPLIT_BLOCK:
            bapari_sb_sources.add(src)

        split_counts[sp] += 1
        if sp == "train":
            train_rows.append(row)
            train_groups.add(grp)
            if sb:
                train_split_blocks.add(sb)
            if oos_bkt:
                hard_oos_train_sources.add(src)
        elif sp == "val_select":
            if dom not in {"controlled", "lab"}:
                if cls_id == "bacterial_spot":
                    val_select_bs_by_source[src] += 1
                elif cls_id == "late_blight":
                    val_select_lb_nonlab += 1
                elif cls_id == "yellow_leaf_curl":
                    val_select_ylc_nonlab += 1
        elif sp == "val_calib" and oos_bkt:
            if oos_bkt not in OOS_BUCKETS:
                raise ValueError(f"Invalid oos_bucket {oos_bkt!r} at row {idx}")
            hard_oos_calib_buckets[oos_bkt] += 1
            hard_oos_calib_sources.add(src)
            if grp in train_groups or (sb and sb in train_split_blocks):
                raise ValueError(f"Hard OOS val_calib row {idx} overlaps train group/split_block")

    if scidb_bs_train < 230:
        raise ValueError(f"scidb_multimodal_tomato_2026 BS train count {scidb_bs_train} < 230")
    if wur_sm_train < 517:
        raise ValueError(f"wur_spidermite_v1 SM train count {wur_sm_train} < 517")

    # Cross-split disjointness
    for f_name in ("group", "sha256", "original_sha256", "path"):
        for val, splits in field_splits[f_name].items():
            if len(splits) > 1:
                raise ValueError(f"Cross-split {f_name} leakage: {val!r} spans {sorted(splits)}")
    for sb_val, splits in field_splits["split_block"].items():
        if len(splits) <= 1:
            continue
        if sb_val == BAPARI_SPLIT_BLOCK and splits == {"val_select", "val_calib"} and bapari_sb_sources == {BAPARI_SOURCE}:
            continue
        raise ValueError(f"Cross-split split_block leakage: {sb_val!r} spans {sorted(splits)}")

    # Invariant (5): Mode gate + LB >= 35 + YLC >= 20
    mode_gate = evaluate_v4_mode_gate(val_select_bs_by_source)
    if val_select_lb_nonlab < 35:
        raise ValueError(f"val_select non-lab late_blight={val_select_lb_nonlab} < required 35")
    if val_select_ylc_nonlab < 20:
        raise ValueError(f"val_select non-lab yellow_leaf_curl={val_select_ylc_nonlab} < required 20")

    # Invariant (6): Hard OOS val_calib >= 60, all 4 buckets >= 12, independent sources
    hard_oos_calib_total = sum(hard_oos_calib_buckets.values())
    if hard_oos_calib_total < 60:
        raise ValueError(f"Hard OOS val_calib total={hard_oos_calib_total} < required 60")
    for bkt in OOS_BUCKETS:
        if hard_oos_calib_buckets[bkt] < 12:
            raise ValueError(f"Hard OOS val_calib bucket {bkt} count={hard_oos_calib_buckets[bkt]} < required 12")
    overlap_oos_sources = hard_oos_calib_sources & hard_oos_train_sources
    if overlap_oos_sources:
        raise ValueError(f"Hard OOS val_calib sources overlap train: {sorted(overlap_oos_sources)}")

    # Bapari cross-val SIFT/RANSAC check
    bapari_rows = [r for r in rows if (r.get("source") or "").strip() == BAPARI_SOURCE]
    if bapari_geom_pairs is None and bapari_rows:
        cross_bap = _bapari_geometry_pairs(bapari_rows, root=repo_root, cross_split_only=True)
        if cross_bap:
            i, j = cross_bap[0]
            raise ValueError(
                f"Cross-split Bapari SIFT/RANSAC leakage ({len(cross_bap)} pairs; "
                f"e.g. {bapari_rows[i].get('path', '')} <-> {bapari_rows[j].get('path', '')})"
            )

    # Invariant (4): Sampler delta verification
    sampler_report = verify_v4_sampler(train_rows)

    return {
        "passed": True,
        "total_rows": len(rows),
        "split_counts": dict(sorted(split_counts.items())),
        "run_mode": mode_gate["run_mode"],
        "promotion_eligible": mode_gate["promotion_eligible"],
        "min_bs_support": mode_gate["min_bs_support"],
        "mode_gate": mode_gate,
        "val_select_nonlab_bs": mode_gate["bs_nonlab_total"],
        "val_select_nonlab_lb": val_select_lb_nonlab,
        "val_select_nonlab_ylc": val_select_ylc_nonlab,
        "scidb_bs_train": scidb_bs_train,
        "wur_sm_train": wur_sm_train,
        "bapari_split_counts": dict(sorted(bapari_splits.items())),
        "hard_oos_val_calib_total": hard_oos_calib_total,
        "hard_oos_val_calib_buckets": {b: hard_oos_calib_buckets[b] for b in OOS_BUCKETS},
        "hard_oos_val_calib_sources": sorted(hard_oos_calib_sources),
        "hard_oos_train_sources": sorted(hard_oos_train_sources),
        "protected_holdout_counts": dict(sorted(protected_counts.items())),
        "holdout_hash_overlap": 0,
        "missing_attribution_or_license": 0,
        "sampler_verification": sampler_report,
    }


def _assign_bapari_ylcv_splits(
    ylcv_rows: list[dict[str, str]],
    *,
    seed: str,
    root: Path,
) -> None:
    """Cluster Bapari YLCV rows by SIFT/RANSAC bursts and split ~50/50 into val_select / val_calib."""
    if not ylcv_rows:
        return
    parent = list(range(len(ylcv_rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    geom_pairs = _bapari_geometry_pairs(ylcv_rows, root=root, cross_split_only=False)
    for i, j in geom_pairs:
        union(i, j)

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(len(ylcv_rows)):
        comps[find(i)].append(i)

    ordered = sorted(
        comps.values(),
        key=lambda idxs: (-len(idxs), _det_hash(seed, ylcv_rows[idxs[0]]["sha256"])),
    )
    sel_cnt = 0
    cal_cnt = 0
    for c_idx, idxs in enumerate(ordered):
        grp_name = f"bapari:ylc_burst_{c_idx:04d}"
        chosen = "val_select" if sel_cnt <= cal_cnt else "val_calib"
        if chosen == "val_select":
            sel_cnt += len(idxs)
        else:
            cal_cnt += len(idxs)
        for i in idxs:
            ylcv_rows[i]["group"] = grp_name
            ylcv_rows[i]["split_block"] = BAPARI_SPLIT_BLOCK
            ylcv_rows[i]["split"] = chosen


def _build_candidate_manifest_rows(
    deduped_candidates: Sequence[Mapping[str, str]],
    v3_val_select_nonlab_lb: int,
    *,
    seed: str,
    root: Path,
) -> list[dict[str, str]]:
    """Convert deduped v4 candidates into 19-column manifest rows with group-locked splits."""
    out: list[dict[str, str]] = []
    bapari_ylcv: list[dict[str, str]] = []
    lb_flex_blocks: dict[str, list[dict[str, str]]] = defaultdict(list)
    sls_flex_blocks: dict[str, list[dict[str, str]]] = defaultdict(list)

    for raw in deduped_candidates:
        src = raw["source"].strip()
        cls_id = raw["class_id"].strip()
        dom = _normalize_domain(raw["domain"])
        local_rel = Path(raw["local_path"].replace("\\", "/")).as_posix()
        sha = raw["sha256"].strip()
        role_hint = raw.get("role_hint", "").strip()
        oos_bkt = raw.get("oos_bucket", "").strip()
        sb = raw.get("split_block", "").strip()
        src_id = raw.get("source_id", "").strip() or Path(local_rel).stem

        row: dict[str, str] = {
            "path": local_rel,
            "class_id": cls_id,
            "group": raw.get("group", "").strip(),
            "sha256": sha,
            "split": "",
            "source": src,
            "domain": dom,
            "original_sha256": sha,
            "normalized_sha256": "",
            "source_file": raw.get("source_file", "").strip(),
            "source_id": src_id,
            "source_label": raw.get("source_label", "").strip(),
            "license": raw.get("license", "").strip(),
            "attribution": raw.get("attribution", "").strip(),
            "label_basis": raw.get("label_basis", "").strip(),
            "qa_verdict": raw.get("qa_verdict", "").strip(),
            "split_block": sb,
            "local_path": local_rel,
            "oos_bucket": oos_bkt,
        }

        if oos_bkt:
            row["split"] = "train" if role_hint == "train_only" else "val_calib"
            if not row["group"]:
                row["group"] = f"{src}:{src_id}"
            if not row["split_block"]:
                row["split_block"] = src
            out.append(row)
        elif src == "hossain_v1":
            row["split"] = "train"
            row["domain"] = "controlled"
            row["group"] = f"hossain:{cls_id}:{src_id}"
            row["split_block"] = "hossain_v1:controlled"
            out.append(row)
        elif src == "potatomato_2026":
            row["split"] = "train"
            row["domain"] = "web"
            row["group"] = f"potatomato_2026:{src_id}"
            row["split_block"] = "potatomato_2026:web"
            out.append(row)
        elif src == BAPARI_SOURCE:
            row["domain"] = "field"
            row["split_block"] = BAPARI_SPLIT_BLOCK
            row["group"] = f"bapari:ylc:{Path(local_rel).stem}"
            bapari_ylcv.append(row)
        elif src in {"lb_inat_group_a", "lb_wikimedia_expanded"}:
            blk = sb or f"{src}:{src_id}"
            row["group"] = blk
            row["split_block"] = blk
            lb_flex_blocks[blk].append(row)
        elif src == "sls_inat_ccbync":
            blk = sb or f"{src}:{src_id}"
            row["group"] = blk
            row["split_block"] = blk
            sls_flex_blocks[blk].append(row)
        else:
            raise ValueError(f"Unhandled v4 candidate source {src!r} (role_hint={role_hint!r})")

    # Split Bapari YLCV ~50/50 across val_select / val_calib with SIFT/RANSAC burst lock
    _assign_bapari_ylcv_splits(bapari_ylcv, seed=seed, root=root)
    out.extend(bapari_ylcv)

    # Assign lb_inat_group_a & lb_wikimedia_expanded blocks deterministically, guaranteeing LB non-lab val_select >= 35
    need_lb_val = max(0, 35 - v3_val_select_nonlab_lb)
    added_lb_val = 0
    for blk in sorted(lb_flex_blocks, key=lambda b: _det_hash(seed, f"lb:{b}")):
        blk_rows = lb_flex_blocks[blk]
        nonlab_in_blk = sum(1 for r in blk_rows if r["domain"] not in {"controlled", "lab"})
        if added_lb_val < need_lb_val and nonlab_in_blk > 0:
            chosen = "val_select"
            added_lb_val += nonlab_in_blk
        else:
            chosen = "train"
        for r in blk_rows:
            r["split"] = chosen
            out.append(r)

    # Assign sls_inat_ccbync blocks deterministically (~74/13/13)
    sls_keys = sorted(sls_flex_blocks, key=lambda b: _det_hash(seed, f"sls:{b}"))
    n_sls = len(sls_keys)
    n_val_sel = max(1, round(n_sls * 0.13)) if n_sls >= 6 else 0
    n_val_cal = max(1, round(n_sls * 0.13)) if n_sls >= 6 else 0
    for idx, blk in enumerate(sls_keys):
        if idx < n_val_sel:
            chosen = "val_select"
        elif idx < n_val_sel + n_val_cal:
            chosen = "val_calib"
        else:
            chosen = "train"
        for r in sls_flex_blocks[blk]:
            r["split"] = chosen
            out.append(r)

    return out


def build_v4_manifests(
    *,
    v3_manifest_csv: Path = DEFAULT_V3_MANIFEST,
    hash_screen_v5_dir: Path = DEFAULT_HASH_SCREEN_V5,
    ylcv_staging_csv: Path = DEFAULT_YLCV_STAGING,
    out_dir: Path = DEFAULT_OUT_DIR,
    review_gate_json: Path = DEFAULT_REVIEW_GATE,
    signoff_json: Path = DEFAULT_SIGNOFF,
    seed: str = DEFAULT_SEED,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Build train-val-calib-v4.csv, ylcv-clean-holdout.csv, split-lock-v4-report.json, and review gate."""
    v3_rows = _read_csv(v3_manifest_csv)
    v3_base_v4: list[dict[str, str]] = []
    for r in v3_rows:
        nr = {k: (r.get(k) or "").strip() for k in MANIFEST_FIELDS_V4}
        nr["oos_bucket"] = ""
        v3_base_v4.append(nr)

    v3_val_select_nonlab_lb = sum(
        1 for r in v3_base_v4
        if r["split"] == "val_select" and r["class_id"] == "late_blight" and r["domain"] not in {"controlled", "lab"}
    )

    deduped_csv = hash_screen_v5_dir / "v4-candidates-deduped.csv"
    deduped_candidates = _read_csv(deduped_csv)
    hash_summary = json.loads((hash_screen_v5_dir / "summary.json").read_text(encoding="utf-8"))

    # Build ylcv-clean-holdout.csv with computed SHA-256
    ylcv_rows: list[dict[str, str]] = []
    for raw in _read_csv(ylcv_staging_csv):
        local_rel = Path(raw["local_path"].replace("\\", "/")).as_posix()
        fpath = root / local_rel
        sha = _sha256_file(fpath)
        ylcv_rows.append({
            "path": local_rel,
            "local_path": local_rel,
            "class_id": raw["class_id"].strip(),
            "source": raw["source"].strip(),
            "domain": _normalize_domain(raw["domain"]),
            "group": raw.get("split_block", "").strip() or raw["group"].strip(),
            "split_block": raw.get("split_block", "").strip(),
            "sha256": sha,
            "source_file": raw.get("source_file", "").strip(),
            "source_id": raw.get("source_id", "").strip(),
            "source_label": raw.get("source_label", "").strip(),
            "license": raw.get("license", "").strip(),
            "attribution": raw.get("attribution", "").strip(),
            "label_basis": raw.get("label_basis", "").strip(),
            "qa_verdict": raw.get("qa_verdict", "").strip(),
            "role_hint": "holdout_only",
        })

    new_v4_rows = _build_candidate_manifest_rows(
        deduped_candidates, v3_val_select_nonlab_lb, seed=seed, root=root
    )
    all_v4_rows = [*v3_base_v4, *new_v4_rows]

    holdout_hashes = collect_all_7_holdout_hashes(ylcv_rows, hash_screen_v5_dir / "images.csv")
    report = validate_v4_split_lock(
        all_v4_rows,
        v3_baseline_rows=v3_rows,
        hash_screen_summary=hash_summary,
        holdout_hashes=holdout_hashes,
        repo_root=root,
    )

    manifest_path = out_dir / "train-val-calib-v4.csv"
    ylcv_path = out_dir / "ylcv-clean-holdout.csv"
    report_path = out_dir / "split-lock-v4-report.json"

    manifest_sha = _write_csv_atomic(manifest_path, all_v4_rows, MANIFEST_FIELDS_V4)
    ylcv_sha = _write_csv_atomic(ylcv_path, ylcv_rows, YLCV_HOLDOUT_FIELDS)
    report["artifacts"] = {
        "train_val_calib_v4_csv": {
            "path": manifest_path.relative_to(root).as_posix(),
            "bytes": manifest_path.stat().st_size,
            "sha256": manifest_sha,
            "rows": len(all_v4_rows),
        },
        "ylcv_clean_holdout_csv": {
            "path": ylcv_path.relative_to(root).as_posix(),
            "bytes": ylcv_path.stat().st_size,
            "sha256": ylcv_sha,
            "rows": len(ylcv_rows),
        },
    }
    report_sha = _write_json_atomic(report_path, report)

    now_utc = datetime.now(UTC)
    now_local = now_utc.astimezone(UTC).replace(tzinfo=None) + timedelta(hours=7)
    gate_payload: dict[str, Any] = {
        "schema_version": 1,
        "checked_utc": now_utc.isoformat(),
        "checked_local": now_local.isoformat() + "+07:00",
        "status": "phase1_split_locked_ready_for_phase2",
        "run_mode": report["run_mode"],
        "promotion_eligible": report["promotion_eligible"],
        "min_bs_support": report["min_bs_support"],
        "supersedes_gate": {
            "path": "docs/verification/2026-11-28-g2-review-gate.json",
            "immutable": True,
            "sha256": "17f42609f8ef6c6fd192e981a5546d3493f2c278f3f345f5e60e1279b0430da7",
        },
        "gates": {
            "raw_immutability": "pass",
            "visual_qa_candidates": "pass",
            "hash_screen_v5": "pass",
            "sift_ransac_geometry_screen": "pass",
            "split_lock_v4": "pass",
            "sampler_delta_gate": "pass",
            "hard_oos_val_calib_gate": "pass",
            "attribution_and_license": "pass",
            "phase2_hooks": "pending",
            "colab_training": "pending",
        },
        "evidence_pins": {
            "user_signoff_v4_json": {
                "path": signoff_json.relative_to(root).as_posix(),
                "bytes": signoff_json.stat().st_size,
                "sha256": _sha256_file(signoff_json),
            },
            "hash_screen_v5_summary_json": {
                "path": (hash_screen_v5_dir / "summary.json").relative_to(root).as_posix(),
                "bytes": (hash_screen_v5_dir / "summary.json").stat().st_size,
                "sha256": _sha256_file(hash_screen_v5_dir / "summary.json"),
            },
            "train_val_calib_v4_csv": report["artifacts"]["train_val_calib_v4_csv"],
            "ylcv_clean_holdout_csv": report["artifacts"]["ylcv_clean_holdout_csv"],
            "split_lock_v4_report_json": {
                "path": report_path.relative_to(root).as_posix(),
                "bytes": report_path.stat().st_size,
                "sha256": report_sha,
            },
        },
        "split_lock_summary": {
            "seed": seed,
            "total_rows": report["total_rows"],
            "split_counts": report["split_counts"],
            "val_select_nonlab_bs": report["val_select_nonlab_bs"],
            "val_select_nonlab_lb": report["val_select_nonlab_lb"],
            "val_select_nonlab_ylc": report["val_select_nonlab_ylc"],
            "hard_oos_val_calib_total": report["hard_oos_val_calib_total"],
            "hard_oos_val_calib_buckets": report["hard_oos_val_calib_buckets"],
            "sampler_max_abs_delta": report["sampler_verification"]["max_abs_delta"],
            "protected_holdout_counts": report["protected_holdout_counts"],
        },
    }
    _write_json_atomic(review_gate_json, gate_payload)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build G2-Leaf v4 manifests and verify 9 invariants.")
    parser.add_argument("--v3-manifest", type=Path, default=DEFAULT_V3_MANIFEST)
    parser.add_argument("--hash-screen-v5", type=Path, default=DEFAULT_HASH_SCREEN_V5)
    parser.add_argument("--ylcv-staging", type=Path, default=DEFAULT_YLCV_STAGING)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--review-gate", type=Path, default=DEFAULT_REVIEW_GATE)
    args = parser.parse_args(argv)

    report = build_v4_manifests(
        v3_manifest_csv=args.v3_manifest,
        hash_screen_v5_dir=args.hash_screen_v5,
        ylcv_staging_csv=args.ylcv_staging,
        out_dir=args.out_dir,
        review_gate_json=args.review_gate,
    )
    print(json.dumps({
        "passed": report["passed"],
        "run_mode": report["run_mode"],
        "promotion_eligible": report["promotion_eligible"],
        "min_bs_support": report["min_bs_support"],
        "total_rows": report["total_rows"],
        "split_counts": report["split_counts"],
        "val_select_nonlab_bs": report["val_select_nonlab_bs"],
        "val_select_nonlab_lb": report["val_select_nonlab_lb"],
        "val_select_nonlab_ylc": report["val_select_nonlab_ylc"],
        "hard_oos_val_calib_total": report["hard_oos_val_calib_total"],
        "hard_oos_val_calib_buckets": report["hard_oos_val_calib_buckets"],
        "sampler_max_abs_delta": report["sampler_verification"]["max_abs_delta"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
