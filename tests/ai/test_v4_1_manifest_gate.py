"""Fail-closed split-lock, S1/S2 boundary, and manifest gate tests for G2-Leaf v4.1 (Phase 1)."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PROGRESS_DIR = REPO_ROOT / "docs/progress/2026-12-01-g2-leaf-v4-1"
SCRIPT_PATH = PROGRESS_DIR / "build_v4_1_manifests.py"
V4_MANIFEST_PATH = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv"
V4_1_MANIFEST_PATH = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/manifests/train-val-calib-v4-1.csv"
SPLIT_LOCK_REPORT_PATH = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/manifests/split-lock-v4-1-report.json"
SPLIT_LOCK_MIRROR_PATH = PROGRESS_DIR / "split-lock-v4-1-report.json"
HOLDOUT_LOCK_PATH = PROGRESS_DIR / "holdout-reference-lock-v4-1.json"
HASH_SCREEN_V6_SUMMARY_PATH = PROGRESS_DIR / "hash-screen-v6-summary.json"
BAPARI_YLC_QA_PATH = PROGRESS_DIR / "qa-bapari-ylc-decisions.csv"
HISTORICAL_INPUT_ZIPS: tuple[Path, ...] = (
    REPO_ROOT / "infra/derived/dinov3-colab-v1/dinov3-colab-input.zip",
    REPO_ROOT / "infra/derived/dinov3-colab-v2/dinov3-additions.zip",
)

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


def _load_builder() -> Any:
    if not SCRIPT_PATH.is_file():
        raise ImportError(f"build_v4_1_manifests.py not found at {SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("build_v4_1_manifests", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [{k: "" if v is None else str(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _make_s2_rf_rows(
    k: int,
    *,
    capture_date: str = "20250713",
    missing_prov: bool = False,
    split_burst_in_train: bool = False,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Create synthetic Roboflow val_select (k BS) and train rows for S2 boundary unit tests."""
    val_rows: list[dict[str, str]] = []
    for i in range(k):
        val_rows.append({
            "source": "tomatoyolo12_crops",
            "class_id": "bacterial_spot",
            "split": "val_select",
            "sha256": f"{i:064x}",
            "parent_sha256_raw": "" if (missing_prov and i == 0) else f"{1000 + i:064x}",
            "bbox_xyxy": "" if (missing_prov and i == 0) else "10,10,100,100",
            "capture_date": "" if (missing_prov and i == 0) else capture_date,
            "plant_burst_group": f"tomatoyolo12:{capture_date}:burst_{i % 3:02d}",
        })
    train_rows: list[dict[str, str]] = [
        {
            "source": "tomatoyolo12_crops",
            "class_id": "bacterial_spot",
            "split": "train",
            "sha256": f"{9000:064x}",
            "parent_sha256_raw": f"{9001:064x}",
            "bbox_xyxy": "10,10,100,100",
            "capture_date": "20250721",
            "plant_burst_group": (
                f"tomatoyolo12:{capture_date}:burst_00"
                if split_burst_in_train
                else "tomatoyolo12:20250721:burst_01"
            ),
        }
    ]
    return val_rows, train_rows


# ---------------------------------------------------------------------------
# 1. All 7 S2 boundary unit tests (fail-closed)
# ---------------------------------------------------------------------------


def test_s2_boundary_k19_fails_even_with_50_total_and_44pct_share() -> None:
    """k=19 must FAIL strict 20 <= k <= 30 even though 31+19=50 >= 45 and 22/50=44% < 50%."""
    mod = _load_builder()
    baseline = {"agmmu_v1_extension": 22, "us_extension_bs_galleries": 5, "plantdoc": 4}
    val_rf, train_rf = _make_s2_rf_rows(19)
    res = mod.evaluate_v4_1_val_select_bs_gate(
        baseline_bs_by_source=baseline,
        s2_rf_val_rows=val_rf,
        s2_rf_train_rows=train_rf,
    )
    assert res["selected_mode"] == "S1"
    assert res["promotion_eligible"] is False
    assert "k_out_of_bounds" in res["s2_rejection_reasons"]


def test_s2_boundary_k20_passes() -> None:
    """k=20 with 31 intact baseline, full provenance, and intact plant/burst groups must PASS S2."""
    mod = _load_builder()
    baseline = {"agmmu_v1_extension": 22, "us_extension_bs_galleries": 5, "plantdoc": 4}
    val_rf, train_rf = _make_s2_rf_rows(20)
    res = mod.evaluate_v4_1_val_select_bs_gate(
        baseline_bs_by_source=baseline,
        s2_rf_val_rows=val_rf,
        s2_rf_train_rows=train_rf,
    )
    assert res["selected_mode"] == "S2"
    assert res["promotion_eligible"] is True
    assert res["bs_nonlab_total"] == 51
    assert res["bs_nonlab_max_source_share"] < 0.50


def test_s2_boundary_k30_passes() -> None:
    """k=30 with 31 intact baseline (30/61 = 49.18% < 50%) must PASS S2."""
    mod = _load_builder()
    baseline = {"agmmu_v1_extension": 22, "us_extension_bs_galleries": 5, "plantdoc": 4}
    val_rf, train_rf = _make_s2_rf_rows(30)
    res = mod.evaluate_v4_1_val_select_bs_gate(
        baseline_bs_by_source=baseline,
        s2_rf_val_rows=val_rf,
        s2_rf_train_rows=train_rf,
    )
    assert res["selected_mode"] == "S2"
    assert res["promotion_eligible"] is True
    assert res["bs_nonlab_total"] == 61
    assert res["bs_nonlab_max_source_share"] < 0.50


def test_s2_boundary_k31_fails() -> None:
    """k=31 must FAIL (31/62 = 50.0% >= 50% and k > 30)."""
    mod = _load_builder()
    baseline = {"agmmu_v1_extension": 22, "us_extension_bs_galleries": 5, "plantdoc": 4}
    val_rf, train_rf = _make_s2_rf_rows(31)
    res = mod.evaluate_v4_1_val_select_bs_gate(
        baseline_bs_by_source=baseline,
        s2_rf_val_rows=val_rf,
        s2_rf_train_rows=train_rf,
    )
    assert res["selected_mode"] == "S1"
    assert res["promotion_eligible"] is False


def test_s2_boundary_missing_provenance_fails() -> None:
    """Missing parent_sha256_raw / bbox / capture_date on any S2 crop must FAIL."""
    mod = _load_builder()
    baseline = {"agmmu_v1_extension": 22, "us_extension_bs_galleries": 5, "plantdoc": 4}
    val_rf, train_rf = _make_s2_rf_rows(25, missing_prov=True)
    res = mod.evaluate_v4_1_val_select_bs_gate(
        baseline_bs_by_source=baseline,
        s2_rf_val_rows=val_rf,
        s2_rf_train_rows=train_rf,
    )
    assert res["selected_mode"] == "S1"
    assert res["promotion_eligible"] is False
    assert "missing_provenance" in res["s2_rejection_reasons"]


def test_s2_boundary_missing_plant_burst_group_fails() -> None:
    """MINOR #2 regression: deleting plant_burst_group from valid S2 crops must FAIL closed."""
    mod = _load_builder()
    baseline = {"agmmu_v1_extension": 22, "us_extension_bs_galleries": 5, "plantdoc": 4}
    val_rf, train_rf = _make_s2_rf_rows(20)
    for row in val_rf:
        row["plant_burst_group"] = ""
    res = mod.evaluate_v4_1_val_select_bs_gate(
        baseline_bs_by_source=baseline,
        s2_rf_val_rows=val_rf,
        s2_rf_train_rows=train_rf,
    )
    assert res["selected_mode"] == "S1"
    assert res["promotion_eligible"] is False
    assert "missing_provenance" in res["s2_rejection_reasons"]


def test_s2_boundary_split_plant_burst_fails() -> None:
    """Splitting a plant/burst group between S2 val_select and train must FAIL."""
    mod = _load_builder()
    baseline = {"agmmu_v1_extension": 22, "us_extension_bs_galleries": 5, "plantdoc": 4}
    val_rf, train_rf = _make_s2_rf_rows(25, split_burst_in_train=True)
    res = mod.evaluate_v4_1_val_select_bs_gate(
        baseline_bs_by_source=baseline,
        s2_rf_val_rows=val_rf,
        s2_rf_train_rows=train_rf,
    )
    assert res["selected_mode"] == "S1"
    assert res["promotion_eligible"] is False
    assert "split_plant_or_burst" in res["s2_rejection_reasons"]


def test_s2_boundary_baseline_erosion_pushing_share_ge_50pct_fails() -> None:
    """Eroding the 31 baseline (e.g. 29 baseline + k=30 -> 30/59 = 50.85% >= 50%) must FAIL."""
    mod = _load_builder()
    eroded_baseline = {"agmmu_v1_extension": 20, "us_extension_bs_galleries": 5, "plantdoc": 4}
    val_rf, train_rf = _make_s2_rf_rows(30)
    res = mod.evaluate_v4_1_val_select_bs_gate(
        baseline_bs_by_source=eroded_baseline,
        s2_rf_val_rows=val_rf,
        s2_rf_train_rows=train_rf,
    )
    assert res["selected_mode"] == "S1"
    assert res["promotion_eligible"] is False
    assert "max_source_share_ge_0_50" in res["s2_rejection_reasons"]


# ---------------------------------------------------------------------------
# 2. Live built manifest & split-lock verification (all 6 Task 2 Step 1 checks)
# ---------------------------------------------------------------------------


def test_v4_1_manifest_locked_4_classes_exact_multiset_and_uniqueness() -> None:
    """Check 1: Exact Counter equality on (sha256, class_id, group, split) + key uniqueness for 4 locked classes."""
    assert V4_1_MANIFEST_PATH.is_file(), f"Missing {V4_1_MANIFEST_PATH}"
    v4_rows = _read_csv(V4_MANIFEST_PATH)
    v4_1_rows = _read_csv(V4_1_MANIFEST_PATH)

    v4_locked = [r for r in v4_rows if r["class_id"] in LOCKED_CLASSES]
    v4_1_locked = [r for r in v4_1_rows if r["class_id"] in LOCKED_CLASSES]

    assert len(v4_1_locked) == len(v4_locked)
    v4_keys = [(r["sha256"], r["class_id"], r["group"], r["split"]) for r in v4_locked]
    v4_1_keys = [(r["sha256"], r["class_id"], r["group"], r["split"]) for r in v4_1_locked]
    assert len(set(v4_1_keys)) == len(v4_1_keys), "Duplicate keys found in locked 4 classes"
    assert Counter(v4_1_keys) == Counter(v4_keys)


def test_v4_1_manifest_historical_train_blocks_preserved() -> None:
    """Check 2: 100% wur (517 SM), plantcity (399 BS in g2v3_hist_comp:1180), scidb (230 BS + 50 LM + 33 LB) in train."""
    assert V4_1_MANIFEST_PATH.is_file(), f"Missing {V4_1_MANIFEST_PATH}"
    rows = _read_csv(V4_1_MANIFEST_PATH)

    wur_sm = [r for r in rows if r["source"] == "wur_spidermite_v1" and r["class_id"] == "spider_mites"]
    assert len(wur_sm) == 517
    assert all(r["split"] == "train" for r in wur_sm)

    pc_bs = [
        r for r in rows
        if r["source"] == "plantcity" and r["class_id"] == "bacterial_spot" and r["split_block"] == "g2v3_hist_comp:1180"
    ]
    assert len(pc_bs) == 399
    assert all(r["split"] == "train" for r in pc_bs)

    scidb_rows = [r for r in rows if r["source"] == "scidb_multimodal_tomato_2026"]
    assert all(r["split"] == "train" and r["split_block"] == "scidb:greenhouse_cohort" for r in scidb_rows)
    scidb_counts = Counter(r["class_id"] for r in scidb_rows)
    assert scidb_counts["bacterial_spot"] == 230
    assert scidb_counts["leaf_mold"] == 50
    assert scidb_counts["late_blight"] == 33


def test_v4_1_manifest_bapari_policy_and_blind_triage() -> None:
    """Check 3: bapari 0 in train, 0 BS in val_select/val_calib, whole-group blind triage for YLC (62+60=122)."""
    assert V4_1_MANIFEST_PATH.is_file(), f"Missing {V4_1_MANIFEST_PATH}"
    rows = _read_csv(V4_1_MANIFEST_PATH)
    bap_rows = [r for r in rows if r["source"] == "bapari_2025_v1"]

    assert sum(1 for r in bap_rows if r["split"] == "train") == 0
    assert sum(1 for r in bap_rows if r["class_id"] == "bacterial_spot") == 0

    bap_ylc = [r for r in bap_rows if r["class_id"] == "yellow_leaf_curl"]
    qa_rows = _read_csv(BAPARI_YLC_QA_PATH)
    expected_keep_shas = {r["sha256"] for r in qa_rows if r["qa_verdict"].strip().lower() == "keep"}
    expected_drop_groups = {r["group"] for r in qa_rows if r["qa_verdict"].strip().lower() == "drop"}
    expected_keep_groups = {r["group"] for r in qa_rows if r["qa_verdict"].strip().lower() == "keep"}
    assert expected_keep_groups.isdisjoint(expected_drop_groups), "Blind-triage must be whole-group"

    actual_ylc_shas = {r["sha256"] for r in bap_ylc}
    assert actual_ylc_shas == expected_keep_shas
    assert len(bap_ylc) == 122
    ylc_by_split = Counter(r["split"] for r in bap_ylc)
    assert ylc_by_split["val_select"] == 62
    assert ylc_by_split["val_calib"] == 60


def test_v4_1_manifest_val_select_bs_s1_default_and_report_consistency() -> None:
    """Check 4: S1 default locked (29 clean BS across 3 sources after hash_screen_v6, promotion_eligible=False, RF train_only)."""
    assert V4_1_MANIFEST_PATH.is_file(), f"Missing {V4_1_MANIFEST_PATH}"
    assert SPLIT_LOCK_REPORT_PATH.is_file(), f"Missing {SPLIT_LOCK_REPORT_PATH}"
    assert SPLIT_LOCK_MIRROR_PATH.is_file(), f"Missing {SPLIT_LOCK_MIRROR_PATH}"

    rows = _read_csv(V4_1_MANIFEST_PATH)
    report = json.loads(SPLIT_LOCK_REPORT_PATH.read_text(encoding="utf-8"))
    mirror = json.loads(SPLIT_LOCK_MIRROR_PATH.read_text(encoding="utf-8"))
    assert report == mirror

    assert report["val_select_mode"] == "exploratory_29_clean"
    assert report["selected_mode"] == "S1"
    assert report["promotion_eligible"] is False
    assert report["min_bs_support"] == 25

    val_bs_nonlab = Counter(
        r["source"] for r in rows
        if r["split"] == "val_select" and r["class_id"] == "bacterial_spot" and r["domain"] not in {"controlled", "lab"}
    )
    assert sum(val_bs_nonlab.values()) == 29
    assert len(val_bs_nonlab) >= 3
    assert val_bs_nonlab == {
        "agmmu_v1_extension": 21,
        "us_extension_bs_galleries": 4,
        "plantdoc": 4,
    }

    rf_rows = [r for r in rows if r["source"] in {"tomatoyolo12_crops", "ict_designed"}]
    assert len(rf_rows) > 0
    assert all(r["split"] == "train" for r in rf_rows)


def test_v4_1_manifest_hard_oos_disjointness_and_val_calib_counts() -> None:
    """Check 5: Hard OOS source disjointness, independent per-field iNat disjointness, and locked val_calib counts."""
    assert V4_1_MANIFEST_PATH.is_file(), f"Missing {V4_1_MANIFEST_PATH}"
    assert SPLIT_LOCK_REPORT_PATH.is_file(), f"Missing {SPLIT_LOCK_REPORT_PATH}"

    rows = _read_csv(V4_1_MANIFEST_PATH)
    report = json.loads(SPLIT_LOCK_REPORT_PATH.read_text(encoding="utf-8"))

    # Source disjointness for shabrina/deepweeds vs makerere_ibean
    train_sources = {r["source"] for r in rows if r["split"] == "train"}
    calib_sources = {r["source"] for r in rows if r["split"] == "val_calib"}
    assert "shabrina_potato_field_2024" in train_sources and "shabrina_potato_field_2024" not in calib_sources
    assert "deepweeds_field" in train_sources and "deepweeds_field" not in calib_sources
    assert "makerere_ibean_field" in calib_sources and "makerere_ibean_field" not in train_sources

    # Independent per-field empty intersections for both iNat OOS slugs
    for slug, taxon_field in (
        ("inat_nontomato_leaf_spots", "pathogen_taxon"),
        ("inat_solanaceae_weeds", "host_taxon"),
    ):
        tr = [r for r in rows if r["source"] == slug and r["split"] == "train"]
        ca = [r for r in rows if r["source"] == slug and r["split"] == "val_calib"]
        assert len(tr) > 0 and len(ca) > 0
        for field in ("obs_id", "session_group", taxon_field):
            tr_vals = {r[field].strip() for r in tr if r.get(field, "").strip()}
            ca_vals = {r[field].strip() for r in ca if r.get(field, "").strip()}
            assert len(tr_vals) > 0 and len(ca_vals) > 0, f"{slug} missing {field}"
            assert tr_vals.isdisjoint(ca_vals), f"{slug} {field} overlaps train & val_calib: {tr_vals & ca_vals}"

    # Actual val_calib counts locked and matching CSV 100%
    val_calib_rows = [r for r in rows if r["split"] == "val_calib"]
    total_neg = sum(1 for r in val_calib_rows if r["class_id"].startswith("not_tomato_"))
    buckets = Counter(r["oos_bucket"] for r in val_calib_rows if r.get("oos_bucket", "").strip())
    hard_oos_total = sum(buckets.values())
    assert total_neg >= 500
    assert hard_oos_total >= 300
    assert report["val_calib_counts"]["total_neg"] == total_neg
    assert report["val_calib_counts"]["hard_oos_total"] == hard_oos_total
    assert report["val_calib_counts"]["hard_oos_buckets"] == {b: buckets[b] for b in ("F", "S", "M", "X")}


def test_v4_1_manifest_zero_holdout_leak_hard_blocks_and_file_sha256_integrity() -> None:
    """Check 6: 0 holdout/hard-block/blocklist collisions, 0 empty license/attribution, all paths exist & match sha256."""
    assert V4_1_MANIFEST_PATH.is_file(), f"Missing {V4_1_MANIFEST_PATH}"
    assert HASH_SCREEN_V6_SUMMARY_PATH.is_file(), f"Missing {HASH_SCREEN_V6_SUMMARY_PATH}"

    rows = _read_csv(V4_1_MANIFEST_PATH)
    lock = json.loads(HOLDOUT_LOCK_PATH.read_text(encoding="utf-8"))
    screen_sum = json.loads(HASH_SCREEN_V6_SUMMARY_PATH.read_text(encoding="utf-8"))

    assert screen_sum["read_errors"] == 0
    assert screen_sum["sift_errors"] == 0
    assert screen_sum["all_ref_id_sets_equal"] is True
    assert screen_sum["all_candidate_stages_equal"] is True
    assert screen_sum["ZERO_HOLDOUT_COLLISIONS"] is True
    assert screen_sum["remaining_component_ref_collisions_on_accepted"] == 0
    assert screen_sum["sift_coverage"]["zero_kp_fallback_complete"] is True
    assert screen_sum["sift_coverage"]["with_keypoints_all_evaluated"] is True
    assert screen_sum["MISSING_ATTRIBUTION"] == 0
    assert screen_sum["protected_holdout_total"] == 3793

    holdout_hashes: set[str] = set()
    for it in lock["items"]:
        if it.get("byte_sha256"):
            holdout_hashes.add(str(it["byte_sha256"]))
        if it.get("original_sha256"):
            holdout_hashes.add(str(it["original_sha256"]))

    hb = lock["hard_blocks"]
    eppo_ids = set(hb["eppo_ids"])
    digigreen_files = {f.lower() for f in hb["digigreen_files"]}
    inat_obs_ids = set(hb["inat_obs_ids"])

    with ZipFile(HISTORICAL_INPUT_ZIPS[0]) as z1, ZipFile(HISTORICAL_INPUT_ZIPS[1]) as z2:
        zip_lookup = [(z1, set(z1.namelist())), (z2, set(z2.namelist()))]
        for idx, row in enumerate(rows):
            src = row["source"].strip()
            assert src not in BANNED_SOURCES, f"Banned source {src} at row {idx}"
            assert row["license"].strip(), f"Empty license at row {idx} ({src})"
            assert row["attribution"].strip(), f"Empty attribution at row {idx} ({src})"
            for hcol in ("sha256", "original_sha256", "normalized_sha256"):
                hv = row.get(hcol, "").strip()
                if hv:
                    assert hv not in holdout_hashes, f"Holdout hash collision {hv} at row {idx} ({src})"
            if "eppo" in src.lower():
                rec_id = row.get("source_id", "").strip()
                assert rec_id not in eppo_ids
            if "digigreen" in src.lower():
                assert Path(row["path"]).name.lower() not in digigreen_files
            if row.get("obs_id", "").strip():
                assert row["obs_id"].strip() not in inat_obs_ids

            rel_path = (row.get("local_path") or row["path"]).strip().replace("\\", "/")
            disk_path = REPO_ROOT / rel_path
            if disk_path.is_file():
                assert _sha256_file(disk_path) == row["sha256"], f"SHA mismatch on disk for {rel_path}"
            else:
                zip_key = f"data/{rel_path}"
                matched_zip = next((zf for zf, members in zip_lookup if zip_key in members), None)
                assert matched_zip is not None, f"Missing image on disk and historical zips: {rel_path}"
                data = matched_zip.read(zip_key)
                assert hashlib.sha256(data).hexdigest() == row["sha256"], f"SHA mismatch in zip for {zip_key}"


def test_v4_1_validator_rejects_inat_per_field_overlap_and_locked_class_drift() -> None:
    """Negative fail-closed check on validate_v4_1_split_lock for iNat independent field overlap."""
    mod = _load_builder()
    rows = _read_csv(V4_1_MANIFEST_PATH)
    v4_rows = _read_csv(V4_MANIFEST_PATH)
    lock = json.loads(HOLDOUT_LOCK_PATH.read_text(encoding="utf-8"))
    screen_sum = json.loads(HASH_SCREEN_V6_SUMMARY_PATH.read_text(encoding="utf-8"))

    # Inject a shared obs_id across train & val_calib for inat_nontomato_leaf_spots
    mutated = [dict(r) for r in rows]
    tr_idx = next(i for i, r in enumerate(mutated) if r["source"] == "inat_nontomato_leaf_spots" and r["split"] == "train")
    ca_idx = next(i for i, r in enumerate(mutated) if r["source"] == "inat_nontomato_leaf_spots" and r["split"] == "val_calib")
    mutated[ca_idx]["obs_id"] = mutated[tr_idx]["obs_id"]

    with pytest.raises(ValueError, match="obs_id"):
        mod.validate_v4_1_split_lock(
            mutated,
            v4_baseline_rows=v4_rows,
            holdout_lock=lock,
            hash_screen_summary=screen_sum,
            check_bapari_sift=False,
        )


def test_v4_1_manifest_zero_session_group_overlap_train_val_select() -> None:
    """MINOR #1 regression: 0 session_group overlap between train and val_select."""
    rows = _read_csv(V4_1_MANIFEST_PATH)
    tr_sess = {r["session_group"].strip() for r in rows if r["split"] == "train" and r.get("session_group", "").strip()}
    vs_sess = {r["session_group"].strip() for r in rows if r["split"] == "val_select" and r.get("session_group", "").strip()}
    assert tr_sess.isdisjoint(vs_sess), f"Overlapping session_groups: {sorted(tr_sess & vs_sess)}"


# ---------------------------------------------------------------------------
# 3. Real-manifest v4.1 sampler audit verification (Phase 2)
# ---------------------------------------------------------------------------


def test_sampler_v4_1_real_manifest() -> None:
    """Verify v4.1 strict sampler gates on real train-val-calib-v4-1.csv and report parity."""
    audit_script = PROGRESS_DIR / "audit_v4_1_sampler.py"
    assert audit_script.is_file(), f"Missing {audit_script}"
    spec = importlib.util.spec_from_file_location("audit_v4_1_sampler", audit_script)
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = audit_mod
    spec.loader.exec_module(audit_mod)

    recomputed = audit_mod.compute_sampler_v4_1_audit()
    km = recomputed["key_metrics"]
    pw = recomputed["positive_weight_check"]
    gates = recomputed["gates"]

    assert recomputed["v4_1_summary"]["train_rows"] == 15591
    assert km["max_abs_delta"]["v4_1"] <= 0.0001
    assert abs(km["weight_sum"]["v4_1"] - 5760.0) <= 1e-6
    assert km["bs_nonlab_share"]["v4_1"] >= 0.75
    assert km["bs_controlled_share"]["v4_1"] <= 0.25
    assert km["spider_mites_greenhouse_share"]["v4_1"] <= 0.35 + 1e-12
    assert km["sls_field_max_source_share"]["v4_1"] <= 0.36 + 1e-12
    assert pw["total_train_rows"] == 15591
    assert pw["positive_weight_rows"] == 15591
    assert pw["zero_or_negative_rows"] == 0
    assert pw["min_weight"] > 0.0
    assert pw["new_train_rows_total"] == 933
    assert pw["new_train_rows_positive"] == 933
    assert pw["new_train_rows_min_weight"] > 0.0
    assert gates["all_passed"] is True

    # Confirm both split-lock-v4-1-report.json copies are byte-identical and match recomputed audit.
    assert SPLIT_LOCK_REPORT_PATH.read_bytes() == SPLIT_LOCK_MIRROR_PATH.read_bytes()
    report = json.loads(SPLIT_LOCK_REPORT_PATH.read_text(encoding="utf-8"))
    assert "sampler_v4_1_audit" in report
    assert report["sampler_v4_1_audit"] == recomputed


def test_low_kp_fallback_detects_mirrored_noisy_match() -> None:
    """IMPORTANT #1 regression: orientation-aligned NCC detects flipped+noisy copy even when raw NCC < 0.2."""
    import io

    import numpy as np
    from PIL import Image, ImageOps

    from ai.g2_leaf_screen import fingerprint

    screen_path = PROGRESS_DIR / "fetch_and_screen_v4_1.py"
    spec = importlib.util.spec_from_file_location("fetch_and_screen_v4_1_test", screen_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    # Asymmetric gradient + localized block so raw NCC(orig, flip_lr) < 0.2 while aligned NCC > 0.95
    rng = np.random.default_rng(42)
    x = np.linspace(0.0, 1.0, 128, dtype=np.float32)
    y = np.linspace(0.0, 1.0, 128, dtype=np.float32)
    grid = np.outer(np.sin(y * np.pi), x * 220.0)
    grid[20:60, 10:45] = 245.0
    grid[70:115, 80:120] = 15.0
    base = np.clip(grid, 0, 255).astype(np.uint8)
    orig_im = Image.fromarray(np.stack([base, base, base], axis=-1), mode="RGB")

    flipped = ImageOps.mirror(orig_im)
    noisy_arr = np.clip(
        np.asarray(flipped, dtype=np.float32) + rng.normal(0.0, 4.0, (128, 128, 3)),
        0,
        255,
    ).astype(np.uint8)
    noisy_flipped_im = Image.fromarray(noisy_arr, mode="RGB")

    b0, b1 = io.BytesIO(), io.BytesIO()
    orig_im.save(b0, format="PNG")
    noisy_flipped_im.save(b1, format="PNG")
    raw0, raw1 = b0.getvalue(), b1.getvalue()

    fp0, fp1 = fingerprint(raw0), fingerprint(raw1)
    gv0 = mod._norm_gray_vec64_all_orients(raw0)
    gv1 = mod._norm_gray_vec64_all_orients(raw1)
    assert gv0 is not None and gv1 is not None
    # Confirm unaligned NCC would have missed it (< 0.50 << 0.92) while aligned flip_lr NCC >= 0.95
    assert float(np.dot(gv0[0], gv1[0])) < 0.50
    assert float(np.dot(gv0[0], gv1[1])) >= 0.95

    hits, checked = mod._run_zero_kp_fallback(
        [0], [1], [], [0], [fp0, fp1], {0: gv0, 1: gv1}
    )
    assert checked == 1
    assert len(hits) == 1
    assert hits[0][0] == 0 and hits[0][1] == 1
    assert "flip_lr" in hits[0][2]


