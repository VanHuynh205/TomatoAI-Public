"""Fail-closed split-lock and manifest builder gates for G2-Leaf v3."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "docs/progress/2026-11-29-g2-leaf-v3/build_v3_manifests.py"
COLAB_CELLS_V3_PATH = REPO_ROOT / "docs/progress/2026-11-29-g2-leaf-v3/colab_cells_v3.py"


def _load_module() -> Any:
    if not SCRIPT_PATH.is_file():
        raise ImportError(f"build_v3_manifests.py not found at {SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("build_v3_manifests", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_MOD = _load_module()
validate_v3_split_lock = _MOD.validate_v3_split_lock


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
        "license": "CC BY 4.0",
        "attribution": attribution,
        "label_basis": "verified",
        "qa_verdict": "admit",
        "split_block": sb,
        "local_path": f".scratch/g2-leaf-v3-20261129/sources/{source}/{tag}.jpg",
    }


def _make_valid_v3_fixture() -> tuple[
    list[dict[str, str]],
    dict[str, Any],
    set[str],
]:
    rows: list[dict[str, str]] = []
    # Train rows across core + train-only sources
    rows.append(
        _make_row(
            "train_pv_bs",
            class_id="bacterial_spot",
            split="train",
            source="plantvillage",
            domain="controlled",
        )
    )
    rows.append(
        _make_row(
            "train_pc_bs",
            class_id="bacterial_spot",
            split="train",
            source="plantcity",
            domain="field",
        )
    )
    rows.append(
        _make_row(
            "train_fp_hlt",
            class_id="healthy",
            split="train",
            source="fieldplant_v11",
            domain="field",
        )
    )
    rows.append(
        _make_row(
            "train_hossain_bs",
            class_id="bacterial_spot",
            split="train",
            source="hossain_v1",
            domain="controlled",
        )
    )
    rows.append(
        _make_row(
            "train_sheikh_lb",
            class_id="late_blight",
            split="train",
            source="sheikh_v1",
            domain="controlled",
        )
    )
    rows.append(
        _make_row(
            "train_wur_sm",
            class_id="spider_mites",
            split="train",
            source="wur_spidermite_v1",
            domain="greenhouse",
            group="wur:greenhouse_single_block",
            split_block="wur:greenhouse_single_block",
        )
    )
    rows.append(
        _make_row(
            "train_burusa_neg",
            class_id="not_tomato_leaf",
            split="train",
            source="tomato_greenhouse_burusa",
            domain="greenhouse",
            group="burusa:greenhouse_cohort",
            split_block="burusa:greenhouse_cohort",
        )
    )
    rows.append(
        _make_row(
            "train_soil_neg",
            class_id="not_tomato_leaf",
            split="train",
            source="soilclass",
            domain="soil_capture",
        )
    )

    # val_select: 20 bapari_2025_v1 BS + 7 plantdoc BS = 27 non-lab BS from 2 sources
    for i in range(20):
        rows.append(
            _make_row(
                f"bap_sel_bs_{i}",
                class_id="bacterial_spot",
                split="val_select",
                source="bapari_2025_v1",
                domain="field",
                group=f"bapari:sel_{i}",
                split_block="bapari:nazirpur",
            )
        )
    for i in range(7):
        rows.append(
            _make_row(
                f"pdoc_sel_bs_{i}",
                class_id="bacterial_spot",
                split="val_select",
                source="plantdoc",
                domain="web",
            )
        )
    rows.append(
        _make_row(
            "soil_sel_neg",
            class_id="not_tomato_leaf",
            split="val_select",
            source="soilclass",
            domain="soil_capture",
        )
    )

    # val_calib: bapari_2025_v1 (OOD field source, 0 in train) + fieldplant_v11
    for i in range(10):
        rows.append(
            _make_row(
                f"bap_cal_bs_{i}",
                class_id="bacterial_spot",
                split="val_calib",
                source="bapari_2025_v1",
                domain="field",
                group=f"bapari:cal_{i}",
                split_block="bapari:nazirpur",
            )
        )
    rows.append(
        _make_row(
            "fp_cal_hlt",
            class_id="healthy",
            split="val_calib",
            source="fieldplant_v11",
            domain="field",
        )
    )
    rows.append(
        _make_row(
            "soil_cal_neg",
            class_id="not_tomato_leaf",
            split="val_calib",
            source="soilclass",
            domain="soil_capture",
        )
    )

    summary: dict[str, Any] = {
        "schema_version": 1,
        "counts": {
            "g2_dev": {"rows": 9711, "matched": 9711, "decoded": 9711},
            "legacy": {"rows": 2647, "matched": 2647, "decoded": 2647},
            "external": {"rows": 460, "matched": 460, "decoded": 460},
            "plantdisease": {"rows": 210, "matched": 210, "decoded": 210},
            "slif": {"rows": 21, "matched": 21, "decoded": 21},
            "rar": {"rows": 229, "computed_only": 229, "decoded": 229},
            "new_unseen_holdout": {"rows": 120, "matched": 120, "decoded": 120},
        },
    }
    holdout_hashes = {_sha("holdout:legacy_0"), _sha("holdout:plantdisease_0"), _sha("holdout:ad_uae_0")}
    return rows, summary, holdout_hashes


def _apply_mutation(
    rows: list[dict[str, str]],
    summary: dict[str, Any],
    holdout_hashes: set[str],
    mutation: str,
) -> None:
    if mutation == "missing_plantdisease_in_hash_screen":
        del summary["counts"]["plantdisease"]
    elif mutation == "bapari_in_train":
        rows.append(
            _make_row(
                "bap_leak_train",
                class_id="bacterial_spot",
                split="train",
                source="bapari_2025_v1",
                domain="field",
                group="bapari:leak_0",
                split_block="bapari:nazirpur",
            )
        )
    elif mutation == "wur_in_val_select":
        rows.append(
            _make_row(
                "wur_leak_val",
                class_id="spider_mites",
                split="val_select",
                source="wur_spidermite_v1",
                domain="greenhouse",
            )
        )
    elif mutation == "wur_domain_field":
        for row in rows:
            if row["source"] == "wur_spidermite_v1":
                row["domain"] = "field"
    elif mutation == "tlid_in_val_calib":
        rows.append(
            _make_row(
                "tlid_leak_cal",
                class_id="healthy",
                split="val_calib",
                source="tlid_v2",
                domain="controlled",
            )
        )
    elif mutation == "val_select_bs_below_25":
        # Remove 5 bapari BS from val_select -> 22 < 25
        removed = 0
        kept: list[dict[str, str]] = []
        for row in rows:
            if row["split"] == "val_select" and row["source"] == "bapari_2025_v1" and removed < 5:
                removed += 1
                continue
            kept.append(row)
        rows[:] = kept
    elif mutation == "val_select_bs_single_source":
        # Re-tag plantdoc val_select BS rows to bapari_2025_v1 -> 27 BS from only 1 source
        for row in rows:
            if row["split"] == "val_select" and row["source"] == "plantdoc":
                row["source"] = "bapari_2025_v1"
                row["domain"] = "field"
                row["split_block"] = "bapari:nazirpur"
    elif mutation == "val_calib_no_ood_field_source":
        # Replace val_calib bapari rows with plantcity (which is also in train) -> 0 OOD field sources
        for row in rows:
            if row["split"] == "val_calib" and row["source"] == "bapari_2025_v1":
                row["source"] = "plantcity"
                row["split_block"] = f"plantcity:{row['group']}"
    elif mutation == "holdout_sha_overlap":
        holdout_hashes.add(rows[0]["sha256"])
    elif mutation == "empty_attribution":
        rows[0]["attribution"] = "   "
    else:
        raise AssertionError(f"Unknown mutation: {mutation}")


def test_v3_split_lock_valid_fixture_passes() -> None:
    rows, summary, holdout_hashes = _make_valid_v3_fixture()
    train_soil = next(r for r in rows if r["source"] == "soilclass" and r["split"] == "train")
    bg_pool = [
        {
            "path": ".scratch/g2-leaf-v3-20261129/bg_pool/soilclass/train_soil_neg.jpg",
            "sha256": train_soil["sha256"],
            "original_sha256": train_soil["original_sha256"],
            "source": "soilclass",
            "group": train_soil["group"],
            "split_block": train_soil["split_block"],
        }
    ]
    report = validate_v3_split_lock(
        rows,
        hash_screen_summary=summary,
        holdout_hashes=holdout_hashes,
        bg_pool_rows=bg_pool,
        hash_screen_pairs=[
            {
                "left": "1",
                "right": "2",
                "left_corpus": "new_unseen_holdout",
                "right_corpus": "new_unseen_holdout",
                "methods": "orientation_dhash128_le4",
            }
        ],
    )
    assert report["passed"] is True
    assert report["val_select_nonlab_bs"] == 27
    assert report["val_select_nonlab_bs_sources"] == 2
    assert report["val_calib_ood_sources"] == 1
    assert report["bg_pool_overlap_with_val"] == 0
    assert report["holdout_hash_overlap"] == 0
    assert report["new_unseen_holdout_pair_overlaps"] == 0
    assert json.dumps(report)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("missing_plantdisease_in_hash_screen", "plantdisease"),
        ("bapari_in_train", "bapari_2025_v1"),
        ("wur_in_val_select", "wur_spidermite_v1"),
        ("wur_domain_field", "greenhouse"),
        ("tlid_in_val_calib", "tlid_v2"),
        ("val_select_bs_below_25", "bacterial_spot"),
        ("val_select_bs_single_source", "sources"),
        ("val_calib_no_ood_field_source", "OOD"),
        ("holdout_sha_overlap", "holdout"),
        ("empty_attribution", "attribution"),
    ],
)
def test_v3_split_lock_fail_closed_invariants(mutation: str, match: str) -> None:
    rows, summary, holdout_hashes = _make_valid_v3_fixture()
    _apply_mutation(rows, summary, holdout_hashes, mutation)
    with pytest.raises(ValueError, match=match):
        validate_v3_split_lock(
            rows,
            hash_screen_summary=summary,
            holdout_hashes=holdout_hashes,
        )


@pytest.mark.parametrize("field", ["group", "split_block", "sha256", "original_sha256", "path"])
def test_v3_split_lock_cross_split_disjointness(field: str) -> None:
    rows, summary, holdout_hashes = _make_valid_v3_fixture()
    train_row = next(r for r in rows if r["split"] == "train" and r["source"] == "plantcity")
    val_row = next(r for r in rows if r["split"] == "val_calib" and r["source"] == "fieldplant_v11")
    val_row[field] = train_row[field]
    with pytest.raises(ValueError, match=field):
        validate_v3_split_lock(rows, hash_screen_summary=summary, holdout_hashes=holdout_hashes)


def test_v3_split_lock_bapari_internal_val_split_rules() -> None:
    # bapari sharing group across val_select/val_calib must still fail
    rows, summary, holdout_hashes = _make_valid_v3_fixture()
    sel_bap = next(r for r in rows if r["split"] == "val_select" and r["source"] == "bapari_2025_v1")
    cal_bap = next(r for r in rows if r["split"] == "val_calib" and r["source"] == "bapari_2025_v1")
    cal_bap["group"] = sel_bap["group"]
    with pytest.raises(ValueError, match="group"):
        validate_v3_split_lock(rows, hash_screen_summary=summary, holdout_hashes=holdout_hashes)

    # Non-bapari sharing bapari:nazirpur split_block across val splits must fail
    rows2, summary2, holdout_hashes2 = _make_valid_v3_fixture()
    val_fp = next(r for r in rows2 if r["split"] == "val_calib" and r["source"] == "fieldplant_v11")
    val_fp["split_block"] = "bapari:nazirpur"
    with pytest.raises(ValueError, match="split_block"):
        validate_v3_split_lock(rows2, hash_screen_summary=summary2, holdout_hashes=holdout_hashes2)

    # Geometrically matched Bapari pair spanning val_select <-> val_calib must fail closed
    rows3, summary3, holdout_hashes3 = _make_valid_v3_fixture()
    sel_bap3 = next(r for r in rows3 if r["split"] == "val_select" and r["source"] == "bapari_2025_v1")
    cal_bap3 = next(r for r in rows3 if r["split"] == "val_calib" and r["source"] == "bapari_2025_v1")
    with pytest.raises(ValueError, match="SIFT/RANSAC"):
        validate_v3_split_lock(
            rows3,
            hash_screen_summary=summary3,
            holdout_hashes=holdout_hashes3,
            bapari_geom_pairs=[(sel_bap3["sha256"], cal_bap3["sha256"])],
        )

    # Visually rejected non-tomato PlantDoc BS SHA must fail closed
    rows4, summary4, holdout_hashes4 = _make_valid_v3_fixture()
    pdoc4 = next(r for r in rows4 if r["split"] == "val_select" and r["source"] == "plantdoc")
    pdoc4["sha256"] = "8d91509f5efd7dcca2c8a49f63d8541bc642ba510e86bc56c42cc5eb3d9b8782"
    with pytest.raises(ValueError, match="non-tomato plantdoc"):
        validate_v3_split_lock(rows4, hash_screen_summary=summary4, holdout_hashes=holdout_hashes4)


@pytest.mark.parametrize("field", ["sha256", "original_sha256", "group", "split_block", "path"])
def test_v3_split_lock_bg_pool_overlap_with_val(field: str) -> None:
    rows, summary, holdout_hashes = _make_valid_v3_fixture()
    val_soil = next(r for r in rows if r["source"] == "soilclass" and r["split"] == "val_select")
    bg_row = {
        "path": ".scratch/g2-leaf-v3-20261129/bg_pool/soilclass/other.jpg",
        "sha256": _sha("bg:unique_sha"),
        "original_sha256": _sha("bg:unique_orig"),
        "source": "soilclass",
        "group": "bg:unique_group",
        "split_block": "bg:unique_sb",
    }
    bg_row[field] = val_soil[field]
    with pytest.raises(ValueError, match="bg_pool"):
        validate_v3_split_lock(
            rows,
            hash_screen_summary=summary,
            holdout_hashes=holdout_hashes,
            bg_pool_rows=[bg_row],
        )


@pytest.mark.parametrize(
    "other_corpus",
    [
        "g2_dev",
        "bapari",
        "sheikh_leaf",
        "rachin_raw",
        "v3_candidate",
        "legacy",
        "external",
        "plantdisease",
        "slif",
        "rar",
    ],
)
def test_v3_split_lock_new_unseen_holdout_zero_pairs_all_corpora(other_corpus: str) -> None:
    rows, summary, holdout_hashes = _make_valid_v3_fixture()
    pair = {
        "left": "10",
        "right": "20",
        "left_corpus": other_corpus,
        "right_corpus": "new_unseen_holdout",
        "methods": "orientation_dhash128_le4",
    }
    with pytest.raises(ValueError, match="new_unseen_holdout"):
        validate_v3_split_lock(
            rows,
            hash_screen_summary=summary,
            holdout_hashes=holdout_hashes,
            hash_screen_pairs=[pair],
        )


def test_v3_split_lock_train_only_greenhouse_and_signoff_guards() -> None:
    rows, summary, holdout_hashes = _make_valid_v3_fixture()
    for row in rows:
        if row["source"] == "tomato_greenhouse_burusa":
            row["domain"] = "field"
    with pytest.raises(ValueError, match="greenhouse"):
        validate_v3_split_lock(rows, hash_screen_summary=summary, holdout_hashes=holdout_hashes)

    rows2, summary2, holdout_hashes2 = _make_valid_v3_fixture()
    rows2.append(
        _make_row(
            "ad_leak_train",
            class_id="bacterial_spot",
            split="train",
            source="ad_dataset_uae_2026",
            domain="greenhouse",
        )
    )
    with pytest.raises(ValueError, match="holdout"):
        validate_v3_split_lock(rows2, hash_screen_summary=summary2, holdout_hashes=holdout_hashes2)

    rows3, summary3, holdout_hashes3 = _make_valid_v3_fixture()
    rows3.append(
        _make_row(
            "ps_group_b",
            class_id="early_blight",
            split="train",
            source="plantseg_v7",
            domain="mixed",
        )
    )
    with pytest.raises(ValueError, match="group_a_only"):
        validate_v3_split_lock(
            rows3,
            hash_screen_summary=summary3,
            holdout_hashes=holdout_hashes3,
            signoff={"license_scope": "group_a_only", "tlid_v2_policy": "drop_all", "sichuan_fruit_stem_neg": False},
        )

    # Mislabeled plantseg Early-blight-on-tomato-leaf.jpeg as septoria_leaf_spot fails closed
    rows4, summary4, holdout_hashes4 = _make_valid_v3_fixture()
    rows4.append(
        _make_row(
            "ps_mislabeled",
            class_id="septoria_leaf_spot",
            split="val_select",
            source="plantseg_v7",
            domain="mixed",
            group="plantseg_v7:https://geekygreenhouse.com/wp-content/uploads/2023/08/Early-blight-on-tomato-leaf.jpeg",
            split_block="g2v2_comp:plantseg_v7:Early-blight-on-tomato-leaf.jpeg",
        )
    )
    with pytest.raises(ValueError, match="Early-blight-on-tomato-leaf"):
        validate_v3_split_lock(rows4, hash_screen_summary=summary4, holdout_hashes=holdout_hashes4)

    # Cross-split hash_screen pair between train and val_calib fails closed
    rows5, summary5, holdout_hashes5 = _make_valid_v3_fixture()
    tr_r = next(r for r in rows5 if r["split"] == "train" and r["source"] == "plantcity")
    vc_r = next(r for r in rows5 if r["split"] == "val_calib" and r["source"] == "fieldplant_v11")
    with pytest.raises(ValueError, match="Cross-split"):
        validate_v3_split_lock(
            rows5,
            hash_screen_summary=summary5,
            holdout_hashes=holdout_hashes5,
            hash_screen_images=[
                {"id": "100", "corpus": "g2_dev", "byte_sha256": tr_r["sha256"], "expected_sha256": tr_r["sha256"], "original_sha256": tr_r["original_sha256"]},
                {"id": "101", "corpus": "v3_candidate", "byte_sha256": vc_r["sha256"], "expected_sha256": vc_r["sha256"], "original_sha256": vc_r["original_sha256"]},
            ],
            hash_screen_pairs=[
                {"left": "100", "right": "101", "left_corpus": "g2_dev", "right_corpus": "v3_candidate", "methods": "orientation_dhash128_le4"}
            ],
        )


def test_build_v3_manifests_cli_end_to_end(tmp_path: Path) -> None:
    signoff_path = tmp_path / "user-signoff-v3.json"
    signoff_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "signed_off_utc": "2026-11-29T11:03:00+00:00",
                "license_scope": "group_b_academic",
                "tlid_v2_policy": "drop_all",
                "sichuan_fruit_stem_neg": False,
                "bapari_role": "val_select_and_val_calib_field",
                "ad_dataset_uae_role": "new_unseen_holdout",
                "promotion_criteria_approved": True,
            }
        ),
        encoding="utf-8",
    )

    # Historical v2 manifest with tlid_v2, blank historical attribution, sheikh rar hit, and old sheikh LB
    sheikh_rar_row = _make_row(
        "v2_sheikh_rar_hit",
        class_id="healthy",
        split="train",
        source="sheikh_v1",
        domain="controlled",
    )
    sheikh_old_lb = _make_row(
        "v2_sheikh_old_lb",
        class_id="late_blight",
        split="train",
        source="sheikh_v1",
        domain="controlled",
    )
    sheikh_eb_keep = _make_row(
        "v2_sheikh_eb_keep",
        class_id="early_blight",
        split="train",
        source="sheikh_v1",
        domain="controlled",
    )
    # Real v2 plantseg_v7 mislabeled Early-blight-on-tomato-leaf.jpeg in val_select (Finding #1)
    plantseg_eb_mislabeled = _make_row(
        "v2_plantseg_eb_mislabel",
        class_id="septoria_leaf_spot",
        split="val_select",
        source="plantseg_v7",
        domain="mixed",
        group="plantseg_v7:https://geekygreenhouse.com/wp-content/uploads/2023/08/Early-blight-on-tomato-leaf.jpeg",
        split_block="g2v2_comp:plantseg_v7:Early-blight-on-tomato-leaf.jpeg",
    )
    plantseg_eb_mislabeled["sha256"] = "e5102e0a47319c50c437455b29e84fc647976f85454d4866e75953d2cfb356f9"
    # 14th legacy pair (plantdoc_other_leaves, NOT in imtiaz_excluded_byte_sha256s) (Finding #2a)
    legacy_14th_row = _make_row(
        "v2_pdoc_other_legacy_14",
        class_id="not_tomato_leaf",
        split="train",
        source="plantdoc_other_leaves",
        domain="web",
        attribution="",
    )
    # Clean 35-component pair spanning train & val_select -> must merge via atomic_split_block to train (Finding #2b)
    hist_comp_tr = _make_row(
        "v2_hist_comp_tr",
        class_id="early_blight",
        split="train",
        source="plantcity",
        domain="field",
        attribution="",
    )
    hist_comp_val = _make_row(
        "v2_hist_comp_val",
        class_id="early_blight",
        split="val_select",
        source="plantcity",
        domain="field",
        attribution="",
    )
    # Multi-SHA pair edge: images.csv byte_sha256 differs from manifest sha256, matches via original_sha256 (Finding #3)
    multi_sha_tr = _make_row(
        "v2_multi_sha_tr",
        class_id="healthy",
        split="train",
        source="ghana_ccmt",
        domain="field",
        attribution="",
    )
    multi_sha_val = _make_row(
        "v2_multi_sha_val",
        class_id="healthy",
        split="val_calib",
        source="ghana_ccmt",
        domain="field",
        attribution="",
    )
    v2_rows = [
        _make_row("v2_pv_tr", class_id="bacterial_spot", split="train", source="plantvillage", domain="controlled", attribution=""),
        _make_row("v2_pc_tr", class_id="bacterial_spot", split="train", source="plantcity", domain="field", attribution=""),
        _make_row("v2_tlid_drop", class_id="healthy", split="val_calib", source="tlid_v2", domain="controlled"),
        sheikh_rar_row,
        sheikh_old_lb,
        sheikh_eb_keep,
        plantseg_eb_mislabeled,
        legacy_14th_row,
        hist_comp_tr,
        hist_comp_val,
        multi_sha_tr,
        multi_sha_val,
        *[
            _make_row(f"v2_pdoc_sel_{i}", class_id="bacterial_spot", split="val_select", source="plantdoc", domain="web", attribution="")
            for i in range(6)
        ],
    ]
    v2_csv = tmp_path / "train-val-calib-v2.csv"
    with v2_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(v2_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(v2_rows)

    # Unlocked index with bapari (all carrying group="bapari:nazirpur"), wur, sheikh raw LB (domain="lab"), soil, ad_uae
    unlocked_rows: list[dict[str, str]] = []
    for i in range(44):
        cls = "bacterial_spot" if i < 40 else "septoria_leaf_spot"
        r = _make_row(
            f"bap_{i:03d}",
            class_id=cls,
            split="val_select_or_calib",
            source="bapari_2025_v1",
            domain="field",
            group="bapari:nazirpur",
            split_block="bapari:nazirpur",
        )
        r["path"] = f".scratch/g2-leaf-v3-20261129/sources/bapari_2025_v1/{cls}/B{i:03d}.jpg"
        r["local_path"] = r["path"]
        unlocked_rows.append(r)

    soil_train = _make_row("u_soil_tr", class_id="not_tomato_leaf", split="train", source="soilclass", domain="soil_capture")
    soil_val = _make_row("u_soil_val", class_id="not_tomato_leaf", split="val_select", source="soilclass", domain="soil_capture")
    unlocked_rows.extend(
        [
            soil_train,
            soil_val,
            _make_row("u_wur", class_id="spider_mites", split="train", source="wur_spidermite_v1", domain="greenhouse", group="wur:greenhouse_single_block", split_block="wur:greenhouse_single_block"),
            _make_row("u_sheikh_raw_lb", class_id="late_blight", split="train", source="sheikh_v1", domain="lab", group="sheikh:raw_lb", split_block="sheikh:raw_lb"),
            _make_row("u_burusa", class_id="not_tomato_leaf", split="train", source="tomato_greenhouse_burusa", domain="greenhouse", group="burusa:greenhouse_cohort", split_block="burusa:greenhouse_cohort"),
            _make_row("u_ad_0", class_id="bacterial_spot", split="new_unseen_holdout", source="ad_dataset_uae_2026", domain="greenhouse", group="ad_uae:greenhouse_holdout", split_block="ad_uae:greenhouse_holdout"),
            _make_row("u_ad_1", class_id="healthy", split="new_unseen_holdout", source="ad_dataset_uae_2026", domain="greenhouse", group="ad_uae:greenhouse_holdout", split_block="ad_uae:greenhouse_holdout"),
        ]
    )
    unlocked_fields = [
        "path", "local_path", "sha256", "original_sha256", "class_id", "source",
        "domain", "group", "split_block", "license", "attribution", "qa_verdict", "split",
    ]
    unlocked_csv = tmp_path / "unlocked-sources-index.csv"
    with unlocked_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=unlocked_fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(unlocked_rows)

    bg_csv = tmp_path / "bg-pool-index.csv"
    with bg_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "sha256", "original_sha256", "source", "group", "split_block"], lineterminator="\n")
        writer.writeheader()
        writer.writerow({
            "path": ".scratch/g2-leaf-v3-20261129/bg_pool/soilclass/u_soil_tr.jpg",
            "sha256": soil_train["sha256"],
            "original_sha256": soil_train["original_sha256"],
            "source": "soilclass",
            "group": soil_train["group"],
            "split_block": soil_train["split_block"],
        })

    hs_dir = tmp_path / "hash_screen_v4_full"
    hs_dir.mkdir()
    (hs_dir / "summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "counts": {
                    "plantdisease": {"rows": 210, "matched": 210, "decoded": 210},
                    "new_unseen_holdout": {"rows": 2, "matched": 2, "decoded": 2},
                },
            }
        ),
        encoding="utf-8",
    )
    with (hs_dir / "images.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "corpus", "byte_sha256", "expected_sha256", "original_sha256"], lineterminator="\n")
        writer.writeheader()
        writer.writerow({"id": "0", "corpus": "plantdisease", "byte_sha256": _sha("pd:0"), "expected_sha256": _sha("pd:0"), "original_sha256": _sha("pd:0")})
        writer.writerow({"id": "1", "corpus": "new_unseen_holdout", "byte_sha256": unlocked_rows[-2]["sha256"], "expected_sha256": unlocked_rows[-2]["sha256"], "original_sha256": unlocked_rows[-2]["original_sha256"]})
        writer.writerow({"id": "2", "corpus": "g2_dev", "byte_sha256": _sha("reencoded_left"), "expected_sha256": "", "original_sha256": multi_sha_tr["original_sha256"]})
        writer.writerow({"id": "3", "corpus": "g2_dev", "byte_sha256": _sha("reencoded_right"), "expected_sha256": "", "original_sha256": multi_sha_val["original_sha256"]})
    with (hs_dir / "pairs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["left", "right", "left_corpus", "right_corpus", "methods"], lineterminator="\n")
        writer.writeheader()
        writer.writerow({"left": "2", "right": "3", "left_corpus": "g2_dev", "right_corpus": "g2_dev", "methods": "orientation_dhash128_le4"})

    closures_path = tmp_path / "historical-closures.json"
    closures_path.write_text(
        json.dumps(
            {
                "sheikh_rar_exclusions": {"excluded_rows": [{"byte_sha256": sheikh_rar_row["sha256"]}]},
                "plantdoc_p106_exclusion": {"byte_sha256": _sha("p106"), "original_sha256": _sha("p106_orig")},
                "legacy_14_geometry_pairs": {
                    "imtiaz_excluded_byte_sha256s": [],
                    "pairs": [{"g2_dev_byte_sha256": legacy_14th_row["sha256"], "g2_dev_source": "plantdoc_other_leaves"}],
                },
                "historical_35_components": {
                    "components": [
                        {
                            "component_id": "42",
                            "touches_protected_holdouts": [],
                            "label_conflict_rows": [],
                            "atomic_split_block": "g2v3_hist_comp:42",
                            "byte_sha256s": [hist_comp_tr["sha256"], hist_comp_val["sha256"]],
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_manifests"
    rc = _MOD.main(
        [
            "--signoff", str(signoff_path),
            "--out-dir", str(out_dir),
            "--v2-manifest", str(v2_csv),
            "--unlocked-index", str(unlocked_csv),
            "--bg-pool-index", str(bg_csv),
            "--hash-screen-dir", str(hs_dir),
            "--historical-closures", str(closures_path),
            "--historical-holdout-zip", str(tmp_path / "no_hist_holdout.zip"),
        ]
    )
    assert rc == 0

    with (out_dir / "train-val-calib-v3.csv").open("r", encoding="utf-8", newline="") as f:
        out_rows = list(csv.DictReader(f))
    with (out_dir / "new-unseen-holdout.csv").open("r", encoding="utf-8", newline="") as f:
        hold_rows = list(csv.DictReader(f))

    assert len(hold_rows) == 2
    assert {r["split"] for r in hold_rows} == {"test"}
    assert {r["source"] for r in hold_rows} == {"ad_dataset_uae_2026"}

    assert not any(r["source"] == "tlid_v2" for r in out_rows)
    assert not any(r["source"] == "ad_dataset_uae_2026" for r in out_rows)
    assert not any(r["sha256"] == sheikh_rar_row["sha256"] for r in out_rows)
    assert not any(r["sha256"] == sheikh_old_lb["sha256"] for r in out_rows)
    sheikh_out = [r for r in out_rows if r["source"] == "sheikh_v1"]
    assert len(sheikh_out) == 2
    assert {r["domain"] for r in sheikh_out} == {"controlled"}
    assert {r["split"] for r in sheikh_out} == {"train"}

    bap_out = [r for r in out_rows if r["source"] == "bapari_2025_v1"]
    assert len(bap_out) == 44
    assert not any(r["split"] == "train" for r in bap_out)
    assert sum(1 for r in bap_out if r["split"] == "val_select" and r["class_id"] == "bacterial_spot") == 20
    assert sum(1 for r in bap_out if r["split"] == "val_calib" and r["class_id"] == "bacterial_spot") == 20
    assert all(r["attribution"].strip() for r in out_rows)

    # Finding #1: plantseg Early-blight-on-tomato-leaf.jpeg relabeled to early_blight
    ps_fixed = [r for r in out_rows if r["sha256"] == plantseg_eb_mislabeled["sha256"]]
    assert len(ps_fixed) == 1 and ps_fixed[0]["class_id"] == "early_blight"

    # Finding #2a: 14th legacy pair (plantdoc_other_leaves) excluded
    assert not any(r["sha256"] == legacy_14th_row["sha256"] for r in out_rows)

    # Finding #2b: clean 35-component atomic_split_block applied and merged to train
    comp_out = [r for r in out_rows if r["sha256"] in {hist_comp_tr["sha256"], hist_comp_val["sha256"]}]
    assert len(comp_out) == 2
    assert {r["split_block"] for r in comp_out} == {"g2v3_hist_comp:42"}
    assert {r["split"] for r in comp_out} == {"train"}

    # Finding #3: multi-SHA pair edge via original_sha256 merged both rows to train
    multi_out = [r for r in out_rows if r["sha256"] in {multi_sha_tr["sha256"], multi_sha_val["sha256"]}]
    assert len(multi_out) == 2
    assert {r["split"] for r in multi_out} == {"train"}


def test_bapari_28_bs_rebalance_hits_val_select_target_while_keeping_val_calib_ood() -> None:
    bap_rows: list[dict[str, str]] = []
    for i in range(28):
        r = _make_row(f"bap28_bs_{i:02d}", class_id="bacterial_spot", split="val_select_or_calib", source="bapari_2025_v1", domain="field", group="bapari:nazirpur", split_block="bapari:nazirpur")
        r["path"] = f".scratch/g2-leaf-v3-20261129/sources/bapari_2025_v1/bacterial_spot/B{i:03d}.jpg"
        bap_rows.append(r)
    for i in range(23):
        r = _make_row(f"bap28_sls_{i:02d}", class_id="septoria_leaf_spot", split="val_select_or_calib", source="bapari_2025_v1", domain="field", group="bapari:nazirpur", split_block="bapari:nazirpur")
        r["path"] = f".scratch/g2-leaf-v3-20261129/sources/bapari_2025_v1/septoria_leaf_spot/S{i:03d}.jpg"
        bap_rows.append(r)
    for i in range(20):
        r = _make_row(f"bap28_hlt_{i:02d}", class_id="healthy", split="val_select_or_calib", source="bapari_2025_v1", domain="field", group="bapari:nazirpur", split_block="bapari:nazirpur")
        r["path"] = f".scratch/g2-leaf-v3-20261129/sources/bapari_2025_v1/healthy/H{i:03d}.jpg"
        bap_rows.append(r)

    _MOD._assign_bapari_splits(bap_rows, [], seed="g2-leaf-v3-20261129", ratios=(0.74, 0.13, 0.13), target_val_select_bs=20)
    assert not any(r["split"] == "train" for r in bap_rows)
    assert sum(1 for r in bap_rows if r["split"] == "val_select" and r["class_id"] == "bacterial_spot") == 20
    assert sum(1 for r in bap_rows if r["split"] == "val_calib" and r["class_id"] == "bacterial_spot") == 8
    sel_sls = sum(1 for r in bap_rows if r["split"] == "val_select" and r["class_id"] == "septoria_leaf_spot")
    cal_sls = sum(1 for r in bap_rows if r["split"] == "val_calib" and r["class_id"] == "septoria_leaf_spot")
    assert abs(sel_sls - cal_sls) <= 1
    sel_hlt = sum(1 for r in bap_rows if r["split"] == "val_select" and r["class_id"] == "healthy")
    cal_hlt = sum(1 for r in bap_rows if r["split"] == "val_calib" and r["class_id"] == "healthy")
    assert abs(sel_hlt - cal_hlt) <= 1


def test_bapari_sift_clustering_prevents_cross_val_leakage(tmp_path: Path) -> None:
    import numpy as np
    from PIL import Image

    # Build a textured synthetic image + horizontally mirrored copy so SIFT/RANSAC matches them
    rng = np.random.default_rng(12345)
    base = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    for k in range(25):
        y0, x0 = int(rng.integers(10, 220)), int(rng.integers(10, 220))
        base[y0 : y0 + 18, x0 : x0 + 18] = (20 + k * 8, 240 - k * 6, (k * 37) % 255)
    img_a = tmp_path / "B001.jpg"
    img_b = tmp_path / "B002.jpg"
    img_c = tmp_path / "B003.jpg"
    Image.fromarray(base).save(img_a, quality=95)
    Image.fromarray(base[:, ::-1]).save(img_b, quality=95)
    Image.fromarray(rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)).save(img_c, quality=95)

    bap_rows: list[dict[str, str]] = []
    for tag, p in (("b001", img_a), ("b002", img_b), ("b003", img_c)):
        r = _make_row(tag, class_id="bacterial_spot", split="val_select_or_calib", source="bapari_2025_v1", domain="field", group="bapari:nazirpur", split_block="bapari:nazirpur")
        r["path"] = p.name
        r["local_path"] = str(p)
        bap_rows.append(r)

    geom_pairs = _MOD._assign_bapari_splits(
        bap_rows, [], seed="g2-leaf-v3-20261129", ratios=(0.74, 0.13, 0.13), target_val_select_bs=2, root=tmp_path
    )
    assert (0, 1) in geom_pairs
    assert bap_rows[0]["group"] == bap_rows[1]["group"]
    assert bap_rows[0]["split"] == bap_rows[1]["split"]
    assert _MOD._bapari_geometry_pairs(bap_rows, root=tmp_path, cross_split_only=True) == []


def _load_colab_cells_v3() -> Any:
    spec = importlib.util.spec_from_file_location("colab_cells_v3", COLAB_CELLS_V3_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("phase", ["train_cell", "holdout_eval_cell"])
@pytest.mark.parametrize(
    "stale", ["experiment_id", "registration_sha256", "manifest_sha256"]
)
def test_v3_stale_frozen_experiment_stops_before_training_or_holdout(
    tmp_path: Path, phase: str, stale: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cells = _load_colab_cells_v3()
    code = tmp_path / "code"
    (code / "manifests").mkdir(parents=True)
    manifest = b"synthetic v3 manifest"
    manifest_hash = hashlib.sha256(manifest).hexdigest()
    (code / "manifests/train-val-calib-v3.csv").write_bytes(manifest)
    registration = json.dumps(
        {
            "inputs_sha256": {"train_val_calib_v3_csv": manifest_hash},
            "experiments": {"G2_v3_A_cont": {"name": "a_cont"}},
        }
    ).encode()
    (code / "registration-v3.json").write_bytes(registration)
    (code / "bundle-hashes.json").write_text('{"files_sha256": {}}', encoding="utf-8")
    with ZipFile(tmp_path / "g2-leaf-v3-code.zip", "w") as bundle:
        for path in code.rglob("*"):
            if path.is_file():
                bundle.write(path, path.relative_to(code))
    data = tmp_path / "data"
    data.mkdir()
    (data / ".extracted_ok").touch()
    (data / "train-val-calib-v3.csv").write_bytes(manifest)

    run = tmp_path / "runs/G2_v3_A_cont"
    model = run / "model"
    model.mkdir(parents=True)
    hashes: dict[str, str] = {}
    for name in ("leaf-classifier.json", "model.safetensors", "cnn-gru-release.json"):
        (model / name).write_bytes(b"fixture")
        hashes[name] = hashlib.sha256(b"fixture").hexdigest()
    lock = {
        "status": "frozen_before_holdout_prediction",
        "experiment_id": "G2_v3_A_cont",
        "registration_sha256": hashlib.sha256(registration).hexdigest(),
        "manifest_sha256": manifest_hash,
        "sha256": hashes,
        stale: "stale",
    }
    raw_lock = json.dumps(lock).encode()
    (run / "frozen-model.json").write_bytes(raw_lock)
    (tmp_path / "frozen-model.json").write_text(
        json.dumps(
            {
                "status": lock["status"],
                "run_id": cells.DEFAULT_RUN_ID,
                "experiments": {
                    "G2_v3_A_cont": {
                        "frozen_model_sha256": hashlib.sha256(raw_lock).hexdigest()
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "drive").mkdir()
    script = getattr(cells, phase)(("G2_v3_A_cont",), workdir=str(tmp_path))
    script = script.replace('Path("/content")', f"Path({str(tmp_path)!r})")
    script = script.replace(
        'Path("/content/drive/MyDrive")', f"Path({str(tmp_path / 'drive')!r})"
    )
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    cell_path = tmp_path / "cell.py"
    cell_path.write_text(script, encoding="utf-8")
    with pytest.raises(ValueError, match="frozen experiment inputs"):
        runpy.run_path(str(cell_path))
    assert (run / "frozen-model.json").read_bytes() == raw_lock


def test_v3_preflight_requires_l4_disk_and_pillow_and_notebook_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    cells = _load_colab_cells_v3()
    pf_src = cells.preflight_cell()
    assert "NVIDIA L4" in pf_src
    assert "28 * 1024**3" in pf_src
    assert "Pillow==13.0.0" in pf_src
    assert "G2_LEAF_V3_PREFLIGHT" in pf_src

    pf_path = tmp_path / "preflight.py"
    pf_path.write_text(
        cells.preflight_cell(workdir=str(tmp_path / "wd")).replace(
            '"/content"', repr(str(tmp_path))
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "Tesla T4")
    with pytest.raises(AssertionError, match="NVIDIA L4"):
        runpy.run_path(str(pf_path))

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "NVIDIA L4")
    real_usage_type = type(shutil.disk_usage(str(tmp_path)))
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: real_usage_type(40 * 1024**3, 20 * 1024**3, 20 * 1024**3),
    )
    with pytest.raises(AssertionError, match="28 GiB"):
        runpy.run_path(str(pf_path))

    nb = cells.build_notebook()
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    assert len(nb["cells"]) == 5
    assert nb["cells"][0]["cell_type"] == "markdown"
    for idx, cell in enumerate(nb["cells"][1:], start=1):
        assert cell["cell_type"] == "code"
        compile("".join(cell["source"]), f"<nb_cell_{idx}>", "exec")


