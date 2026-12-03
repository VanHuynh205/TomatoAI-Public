"""Fail-closed split-lock, mode gate, sampler delta, and manifest tests for G2-Leaf v4."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "docs/progress/2026-11-30-g2-leaf-v4/build_v4_manifests.py"
V3_MANIFEST_PATH = REPO_ROOT / ".scratch/g2-leaf-v3-20261129/manifests/train-val-calib-v3.csv"
V4_MANIFEST_PATH = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv"
YLCV_HOLDOUT_PATH = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/manifests/ylcv-clean-holdout.csv"
SPLIT_LOCK_REPORT_PATH = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/manifests/split-lock-v4-report.json"
HASH_SCREEN_V5_DIR = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/hash_screen_v5"
REVIEW_GATE_V4_PATH = REPO_ROOT / "docs/verification/2026-11-30-g2-v4-review-gate.json"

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
ALL_CLASSES: tuple[str, ...] = (
    "bacterial_spot",
    "early_blight",
    "healthy",
    "late_blight",
    "leaf_mold",
    "septoria_leaf_spot",
    "spider_mites",
    "yellow_leaf_curl",
    "not_tomato_leaf",
)


def _load_module() -> Any:
    if not SCRIPT_PATH.is_file():
        raise ImportError(f"build_v4_manifests.py not found at {SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("build_v4_manifests", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _sha(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _make_row(
    tag: str,
    *,
    class_id: str,
    split: str,
    source: str,
    domain: str,
    group: str | None = None,
    split_block: str | None = None,
    attribution: str = "Valid attribution, CC BY 4.0",
    license_val: str = "CC BY 4.0",
    oos_bucket: str = "",
) -> dict[str, str]:
    sha = _sha(f"sha:{tag}")
    orig = _sha(f"orig:{tag}")
    grp = group if group is not None else f"{source}:{tag}"
    sb = split_block if split_block is not None else grp
    return {
        "path": f"images/{sha[:2]}/{sha}.jpg",
        "class_id": class_id,
        "group": grp,
        "sha256": sha,
        "split": split,
        "source": source,
        "domain": domain,
        "original_sha256": orig,
        "normalized_sha256": _sha(f"norm:{tag}"),
        "source_file": f"{tag}.jpg",
        "source_id": tag,
        "source_label": class_id,
        "license": license_val,
        "attribution": attribution,
        "label_basis": "verified",
        "qa_verdict": "admit",
        "split_block": sb,
        "local_path": f".scratch/g2-leaf-v4-20261130/qa/{source}/{tag}.jpg",
        "oos_bucket": oos_bucket,
    }


def _make_valid_v4_fixture() -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any], set[str]]:
    """Build minimal synthetic v3 baseline + v4 manifest passing all 9 invariants."""
    v3_rows: list[dict[str, str]] = []
    # Locked classes in train
    for cls_id in sorted(LOCKED_TRAIN_CLASSES):
        n_rows = 868 if cls_id == "spider_mites" else 600
        for i in range(n_rows):
            src = "wur_spidermite_v1" if (cls_id == "spider_mites" and i < 517) else "plantcity"
            dom = "greenhouse" if src == "wur_spidermite_v1" else "field"
            sb = "wur:greenhouse_single_block" if src == "wur_spidermite_v1" else f"pc:{cls_id}:{i}"
            v3_rows.append(
                _make_row(
                    f"v3_{cls_id}_{i}",
                    class_id=cls_id,
                    split="train",
                    source=src,
                    domain=dom,
                    group=sb,
                    split_block=sb,
                )
            )
    # Non-locked classes in train (including 230 scidb BS)
    for i in range(600):
        src = "scidb_multimodal_tomato_2026" if i < 230 else "plantcity"
        dom = "greenhouse" if src == "scidb_multimodal_tomato_2026" else "field"
        sb = "scidb:greenhouse_cohort" if src == "scidb_multimodal_tomato_2026" else f"pc:bs:{i}"
        v3_rows.append(
            _make_row(
                f"v3_bs_{i}",
                class_id="bacterial_spot",
                split="train",
                source=src,
                domain=dom,
                group=sb,
                split_block=sb,
            )
        )
    for cls_id in ("late_blight", "septoria_leaf_spot", "yellow_leaf_curl", "not_tomato_leaf"):
        for i in range(600):
            v3_rows.append(
                _make_row(
                    f"v3_{cls_id}_{i}",
                    class_id=cls_id,
                    split="train",
                    source="plantcity",
                    domain="field",
                )
            )

    v4_rows = [dict(r) for r in v3_rows]
    # val_select: 25 non-lab BS (2 sources -> v4-core), 35 non-lab LB, 20 non-lab YLC (bapari)
    for i in range(21):
        v4_rows.append(
            _make_row(
                f"vs_bap_bs_{i}",
                class_id="bacterial_spot",
                split="val_select",
                source="bapari_2025_v1",
                domain="field",
                group=f"bapari:bs_{i}",
                split_block="bapari:nazirpur",
            )
        )
    for i in range(4):
        v4_rows.append(
            _make_row(
                f"vs_pd_bs_{i}",
                class_id="bacterial_spot",
                split="val_select",
                source="plantdoc",
                domain="web",
            )
        )
    for i in range(35):
        v4_rows.append(
            _make_row(
                f"vs_lb_{i}",
                class_id="late_blight",
                split="val_select",
                source="lb_inat_group_a",
                domain="field",
            )
        )
    for i in range(20):
        v4_rows.append(
            _make_row(
                f"vs_bap_ylc_{i}",
                class_id="yellow_leaf_curl",
                split="val_select",
                source="bapari_2025_v1",
                domain="field",
                group=f"bapari:ylc_s_{i}",
                split_block="bapari:nazirpur",
            )
        )
    # val_calib: 60 Hard OOS (15 per bucket F/S/M/X) + bapari OOD
    for bkt in ("F", "S", "M", "X"):
        for i in range(15):
            v4_rows.append(
                _make_row(
                    f"vc_oos_{bkt}_{i}",
                    class_id="not_tomato_leaf",
                    split="val_calib",
                    source=f"oos_calib_{bkt}",
                    domain="field",
                    group=f"oos_calib_{bkt}:{i}",
                    split_block=f"oos_calib_{bkt}",
                    oos_bucket=bkt,
                )
            )
    v4_rows.append(
        _make_row(
            "vc_bap_ylc_0",
            class_id="yellow_leaf_curl",
            split="val_calib",
            source="bapari_2025_v1",
            domain="field",
            group="bapari:ylc_c_0",
            split_block="bapari:nazirpur",
        )
    )

    hash_summary: dict[str, Any] = {
        "ZERO_HOLDOUT_COLLISIONS": True,
        "MISSING_ATTRIBUTION": 0,
        "protected_holdout_counts": {
            "legacy": 2647,
            "external": 460,
            "plantdisease": 210,
            "slif": 21,
            "rar": 229,
            "new_unseen_holdout": 211,
            "ylcv_clean_holdout": 15,
        },
    }
    holdout_hashes = {_sha("holdout_sentinel")}
    return v4_rows, v3_rows, hash_summary, holdout_hashes


def test_v4_gate_accepts_valid_fixture_in_core_mode() -> None:
    mod = _load_module()
    v4_rows, v3_rows, hash_summary, holdout_hashes = _make_valid_v4_fixture()
    report = mod.validate_v4_split_lock(
        v4_rows,
        v3_baseline_rows=v3_rows,
        hash_screen_summary=hash_summary,
        holdout_hashes=holdout_hashes,
        bapari_geom_pairs=[],
    )
    assert report["passed"] is True
    assert report["run_mode"] == "v4-core"
    assert report["promotion_eligible"] is False
    assert report["min_bs_support"] == 25
    assert report["sampler_verification"]["max_abs_delta"] <= 0.05


def test_v4_gate_blocks_new_train_row_in_locked_class() -> None:
    mod = _load_module()
    v4_rows, v3_rows, hash_summary, holdout_hashes = _make_valid_v4_fixture()
    v4_rows.append(
        _make_row(
            "extra_locked_eb",
            class_id="early_blight",
            split="train",
            source="plantcity",
            domain="field",
        )
    )
    with pytest.raises(ValueError, match="locked"):
        mod.validate_v4_split_lock(
            v4_rows,
            v3_baseline_rows=v3_rows,
            hash_screen_summary=hash_summary,
            holdout_hashes=holdout_hashes,
            bapari_geom_pairs=[],
        )


def test_v4_gate_blocks_scidb_or_wur_outside_train() -> None:
    mod = _load_module()
    v4_rows, v3_rows, hash_summary, holdout_hashes = _make_valid_v4_fixture()
    v4_rows.append(
        _make_row(
            "scidb_leak",
            class_id="bacterial_spot",
            split="val_select",
            source="scidb_multimodal_tomato_2026",
            domain="greenhouse",
        )
    )
    with pytest.raises(ValueError, match="scidb_multimodal_tomato_2026"):
        mod.validate_v4_split_lock(
            v4_rows,
            v3_baseline_rows=v3_rows,
            hash_screen_summary=hash_summary,
            holdout_hashes=holdout_hashes,
            bapari_geom_pairs=[],
        )


def test_v4_gate_blocks_bapari_in_train() -> None:
    mod = _load_module()
    v4_rows, v3_rows, hash_summary, holdout_hashes = _make_valid_v4_fixture()
    v4_rows.append(
        _make_row(
            "bapari_train_leak",
            class_id="yellow_leaf_curl",
            split="train",
            source="bapari_2025_v1",
            domain="field",
            group="bapari:leak_0",
            split_block="bapari:nazirpur",
        )
    )
    with pytest.raises(ValueError, match="bapari_2025_v1"):
        mod.validate_v4_split_lock(
            v4_rows,
            v3_baseline_rows=v3_rows,
            hash_screen_summary=hash_summary,
            holdout_hashes=holdout_hashes,
            bapari_geom_pairs=[],
        )


def test_v4_mode_gate_full_requires_45_3_sources_under_50pct() -> None:
    mod = _load_module()
    # 45 rows across 3 balanced sources (15/15/15 -> 33.3% each) -> v4-full & promotion_eligible
    full_res = mod.evaluate_v4_mode_gate(Counter({"src_a": 15, "src_b": 15, "src_c": 15}))
    assert full_res["run_mode"] == "v4-full"
    assert full_res["promotion_eligible"] is True

    # 45 rows across 3 sources but one source has 23/45 (> 50%) -> fail-closed v4-core
    skewed_res = mod.evaluate_v4_mode_gate(Counter({"src_a": 23, "src_b": 11, "src_c": 11}))
    assert skewed_res["run_mode"] == "v4-core"
    assert skewed_res["promotion_eligible"] is False

    # 45 rows across only 2 sources -> fail-closed v4-core
    two_src_res = mod.evaluate_v4_mode_gate(Counter({"src_a": 22, "src_b": 23}))
    assert two_src_res["run_mode"] == "v4-core"
    assert two_src_res["promotion_eligible"] is False

    # 24 rows -> fails min_bs_support=25
    with pytest.raises(ValueError, match="25"):
        mod.evaluate_v4_mode_gate(Counter({"src_a": 20, "src_b": 4}))


def test_v4_gate_blocks_insufficient_hard_oos_buckets() -> None:
    mod = _load_module()
    v4_rows, v3_rows, hash_summary, holdout_hashes = _make_valid_v4_fixture()
    v4_rows = [r for r in v4_rows if not (r["split"] == "val_calib" and r["oos_bucket"] == "X")]
    with pytest.raises(ValueError, match="Hard OOS"):
        mod.validate_v4_split_lock(
            v4_rows,
            v3_baseline_rows=v3_rows,
            hash_screen_summary=hash_summary,
            holdout_hashes=holdout_hashes,
            bapari_geom_pairs=[],
        )


def test_v4_gate_blocks_holdout_collision_and_banned_source_and_empty_license() -> None:
    mod = _load_module()
    v4_rows, v3_rows, hash_summary, holdout_hashes = _make_valid_v4_fixture()

    # Holdout hash collision
    bad_hold = [dict(r) for r in v4_rows]
    bad_hold[-1]["sha256"] = next(iter(holdout_hashes))
    with pytest.raises(ValueError, match="holdout"):
        mod.validate_v4_split_lock(
            bad_hold,
            v3_baseline_rows=v3_rows,
            hash_screen_summary=hash_summary,
            holdout_hashes=holdout_hashes,
            bapari_geom_pairs=[],
        )

    # Banned source
    bad_src = [dict(r) for r in v4_rows]
    bad_src.append(
        _make_row("ban_0", class_id="bacterial_spot", split="train", source="bugwood_p1_bs", domain="field")
    )
    with pytest.raises(ValueError, match="bugwood_p1_bs"):
        mod.validate_v4_split_lock(
            bad_src,
            v3_baseline_rows=v3_rows,
            hash_screen_summary=hash_summary,
            holdout_hashes=holdout_hashes,
            bapari_geom_pairs=[],
        )

    # Empty license
    bad_lic = [dict(r) for r in v4_rows]
    bad_lic[-1]["license"] = ""
    with pytest.raises(ValueError, match="license"):
        mod.validate_v4_split_lock(
            bad_lic,
            v3_baseline_rows=v3_rows,
            hash_screen_summary=hash_summary,
            holdout_hashes=holdout_hashes,
            bapari_geom_pairs=[],
        )


def test_v4_built_artifacts_satisfy_all_nine_invariants() -> None:
    """Verify the actual generated v4 manifest, ylcv holdout, split-lock report, and review gate."""
    mod = _load_module()
    assert V4_MANIFEST_PATH.is_file(), f"Missing {V4_MANIFEST_PATH}"
    assert YLCV_HOLDOUT_PATH.is_file(), f"Missing {YLCV_HOLDOUT_PATH}"
    assert SPLIT_LOCK_REPORT_PATH.is_file(), f"Missing {SPLIT_LOCK_REPORT_PATH}"
    assert REVIEW_GATE_V4_PATH.is_file(), f"Missing {REVIEW_GATE_V4_PATH}"
    assert (HASH_SCREEN_V5_DIR / "summary.json").is_file()

    with V4_MANIFEST_PATH.open(encoding="utf-8-sig", newline="") as f:
        v4_rows = list(csv.DictReader(f))
    with V3_MANIFEST_PATH.open(encoding="utf-8-sig", newline="") as f:
        v3_rows = list(csv.DictReader(f))
    with YLCV_HOLDOUT_PATH.open(encoding="utf-8-sig", newline="") as f:
        ylcv_rows = list(csv.DictReader(f))

    assert len(ylcv_rows) == 15
    hash_summary = json.loads((HASH_SCREEN_V5_DIR / "summary.json").read_text(encoding="utf-8"))
    assert hash_summary["ZERO_HOLDOUT_COLLISIONS"] is True
    assert hash_summary["MISSING_ATTRIBUTION"] == 0

    holdout_hashes = mod.collect_all_7_holdout_hashes(
        ylcv_rows,
        HASH_SCREEN_V5_DIR / "images.csv",
    )
    report = mod.validate_v4_split_lock(
        v4_rows,
        v3_baseline_rows=v3_rows,
        hash_screen_summary=hash_summary,
        holdout_hashes=holdout_hashes,
    )
    assert report["passed"] is True
    assert report["run_mode"] == "v4-core"
    assert report["promotion_eligible"] is False
    assert report["min_bs_support"] == 25
    assert report["val_select_nonlab_bs"] >= 25
    assert report["val_select_nonlab_lb"] >= 35
    assert report["val_select_nonlab_ylc"] >= 20
    assert report["sampler_verification"]["max_abs_delta"] <= 0.05
    assert report["hard_oos_val_calib_total"] >= 60
    for bkt in ("F", "S", "M", "X"):
        assert report["hard_oos_val_calib_buckets"][bkt] >= 12

    gate = json.loads(REVIEW_GATE_V4_PATH.read_text(encoding="utf-8"))
    assert gate["run_mode"] == "v4-core"
    assert gate["promotion_eligible"] is False
    assert gate["gates"]["hash_screen_v5"] == "pass"
    assert gate["gates"]["split_lock_v4"] == "pass"
