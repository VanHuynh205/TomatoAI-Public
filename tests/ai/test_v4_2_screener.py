"""Focused tests for G2-Leaf v4.2 screener hardening (Phase C1)."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SCREENER_DIR = REPO_ROOT / "docs/progress/2026-12-03-g2-leaf-v4-2"
if str(SCREENER_DIR) not in sys.path:
    sys.path.insert(0, str(SCREENER_DIR))

import screen_v4_2_candidates as screener

from ai.g2_leaf_screen import fingerprint


def _make_image(path: Path, seed: int, size: tuple[int, int] = (256, 256)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    screener._make_pattern_image(path, seed=seed, size=size)
    return path


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return path


def _make_lock(
    tmp: Path,
    *,
    items: list[dict[str, Any]] | None = None,
    hard_blocks: dict[str, Any] | None = None,
) -> Path:
    pin_file = tmp / "ai/cnn_gru_inference.py"
    pin_file.parent.mkdir(parents=True, exist_ok=True)
    # Match CNN_GRU_INFERENCE_PIN check by pointing root to REPO_ROOT or monkeypatching pin?
    # Better: use real REPO_ROOT pin in test lock? No, keep synthetic root self-contained.
    payload = {
        "immutable_pins": {},
        "hard_blocks": hard_blocks or {"eppo_ids": [], "digigreen_files": [], "inat_obs_ids": []},
        "items": items or [],
    }
    lock_path = tmp / "lock.json"
    lock_path.write_text(json.dumps(payload), encoding="utf-8")
    return lock_path


def _cand_row(
    *,
    source_slug: str = "src_a",
    class_id: str = "bacterial_spot",
    domain: str = "field",
    local_path: Path,
    url: str = "https://example.org/img.jpg",
    session_group: str = "sess_1",
    qa_verdict: str = "ACCEPT",
) -> dict[str, str]:
    return {
        "source_slug": source_slug,
        "class_id": class_id,
        "domain": domain,
        "local_path": local_path.as_posix(),
        "url": url,
        "license": "CC-BY-4.0",
        "attribution": "Author",
        "session_group": session_group,
        "photographer_or_org": "Org",
        "qa_verdict": qa_verdict,
        "notes": "",
    }


CAND_FIELDS = [
    "source_slug",
    "class_id",
    "domain",
    "local_path",
    "url",
    "license",
    "attribution",
    "session_group",
    "photographer_or_org",
    "qa_verdict",
    "notes",
]

MANIFEST_FIELDS = [
    "path",
    "class_id",
    "group",
    "sha256",
    "split",
    "source",
    "domain",
    "original_sha256",
    "normalized_sha256",
    "split_block",
    "local_path",
    "obs_id",
    "session_group",
]

HASH_SCREEN_FIELDS = [
    "id",
    "corpus",
    "split",
    "source",
    "class_id",
    "byte_sha256",
    "pixel_sha256",
    "dhash128",
]


def _setup_env(
    tmp_path: Path,
    *,
    cand_rows: list[dict[str, str]],
    lock_items: list[dict[str, Any]] | None = None,
    hard_blocks: dict[str, Any] | None = None,
    manifest_rows: list[dict[str, str]] | None = None,
    hash_screen_rows: list[dict[str, str]] | None = None,
    sheets: list[str] = ("ext_src_a",),
) -> dict[str, Any]:
    scratch = tmp_path / "scratch"
    (scratch / "sheets").mkdir(parents=True, exist_ok=True)
    for stem in sheets:
        (scratch / "sheets" / f"{stem}.png").write_bytes(b"png")

    lock_path = _make_lock(tmp_path, items=lock_items, hard_blocks=hard_blocks)
    manifest_path = _write_csv(tmp_path / "train-val-calib-v4-1.csv", MANIFEST_FIELDS, manifest_rows or [])
    hs_path = _write_csv(tmp_path / "hash_screen_v5.csv", HASH_SCREEN_FIELDS, hash_screen_rows or [])
    cand_csv = _write_csv(tmp_path / "ext.csv", CAND_FIELDS, cand_rows)

    return screener.screen_candidates(
        holdout_lock_path=lock_path,
        manifest_paths=(manifest_path,),
        hash_screen_csvs=(hs_path,),
        candidate_csvs=(("ext", cand_csv),),
        scratch_root=scratch,
        inventory_path=tmp_path / "inv.json",
        root=REPO_ROOT,
        update_inventory=False,
    )


def test_v4_perceptual_dhash128_and_pixel_block(tmp_path: Path) -> None:
    """Fix 1: Rotated/re-encoded candidate matching v4/v4.1 hash_screen dHash128 or pixel_sha256 is blocked."""
    ref_img = _make_image(tmp_path / "ref.png", seed=11)
    ref_fp = fingerprint(ref_img.read_bytes())

    # Candidate 1: rotated 90 degrees (different byte_sha256 & pixel_sha256, dHash distance 0 under rotate_90)
    rot_img = tmp_path / "cand_rot.jpg"
    Image.open(ref_img).transpose(Image.Transpose.ROTATE_90).save(rot_img, format="JPEG", quality=92)

    # Candidate 2: exact same pixels re-saved as BMP (different byte_sha256, identical pixel_sha256)
    bmp_img = tmp_path / "cand_bmp.bmp"
    Image.open(ref_img).save(bmp_img, format="BMP")

    # Candidate 3: completely distinct clean image
    clean_img = _make_image(tmp_path / "cand_clean.png", seed=99)

    hs_rows = [
        {
            "id": "0",
            "corpus": "g2_dev",
            "split": "train",
            "source": "v4_train_src",
            "class_id": "bacterial_spot",
            "byte_sha256": ref_fp.byte_sha256,
            "pixel_sha256": ref_fp.pixel_sha256,
            "dhash128": f"{ref_fp.hashes[0]:032x}",
        }
    ]
    res = _setup_env(
        tmp_path,
        cand_rows=[
            _cand_row(local_path=rot_img, session_group="s_rot"),
            _cand_row(local_path=bmp_img, session_group="s_bmp"),
            _cand_row(local_path=clean_img, session_group="s_clean"),
        ],
        hash_screen_rows=hs_rows,
    )

    assert res["screening_summary"]["accepted_clean"] == 1
    assert res["screening_summary"]["rejected"] == 2
    reasons = res["screening_summary"]["rejection_reason_counts"]
    assert reasons.get("manifest_dhash_le6", 0) >= 1
    assert reasons.get("manifest_pixel_dup", 0) >= 1


def test_v4_1_obs_id_session_and_ucipm_gallery_overlap_blocked(tmp_path: Path) -> None:
    """Fix 2: v4.1 obs_id, session_group, and UC IPM YLCV gallery overlap are all blocked."""
    img_obs = _make_image(tmp_path / "inat_127743983_p1.png", seed=21)
    img_sess = _make_image(tmp_path / "sess_dup.png", seed=22)
    img_ucipm_ylcv = _make_image(tmp_path / "07_yellow_leaf_curl_D-TO-TYLV-FO_001.png", seed=23)
    img_ucipm_bs = _make_image(tmp_path / "01_bacterial_spot_D-TO-XCAM-FO_001.png", seed=24)

    manifest_rows = [
        {
            "path": ".scratch/g2-leaf-v3/inat_127743983_216896518.jpg",
            "class_id": "leaf_mold",
            "group": "inat:obs_127743983",
            "sha256": "a" * 64,
            "split": "train",
            "source": "inat_pathogens_open",
            "domain": "field",
            "original_sha256": "",
            "normalized_sha256": "",
            "split_block": "inat:obs_127743983",
            "local_path": "",
            "obs_id": "",
            "session_group": "",
        },
        {
            "path": ".scratch/g2-leaf-v4-1/inat_user_alice.jpg",
            "class_id": "leaf_mold",
            "group": "inat_user_alice_2025-05-01",
            "sha256": "b" * 64,
            "split": "train",
            "source": "inat_oos",
            "domain": "field",
            "original_sha256": "",
            "normalized_sha256": "",
            "split_block": "inat_user_alice_2025-05-01",
            "local_path": "",
            "obs_id": "999888777",
            "session_group": "inat_user_alice_2025-05-01",
        },
        {
            "path": ".scratch/g2-leaf-v4-1/ucipm_tylcv_field/D-TO-TYLV-FO.008.jpg",
            "class_id": "yellow_leaf_curl",
            "group": "ucipm_tylcv_val",
            "sha256": "c" * 64,
            "split": "val_select",
            "source": "ucipm_tylcv_field",
            "domain": "field",
            "original_sha256": "",
            "normalized_sha256": "",
            "split_block": "ucipm_tylcv_val",
            "local_path": ".scratch/g2-leaf-v4-1/ucipm_tylcv_field/D-TO-TYLV-FO.008.jpg",
            "obs_id": "",
            "session_group": "ucipm_tylcv_val",
        },
    ]

    res = _setup_env(
        tmp_path,
        cand_rows=[
            _cand_row(
                source_slug="inat_fulvia_fulva_lm",
                class_id="leaf_mold",
                local_path=img_obs,
                url="https://www.inaturalist.org/observations/127743983",
                session_group="inat_obs_127743983",
            ),
            _cand_row(
                source_slug="inat_fulvia_fulva_lm",
                class_id="leaf_mold",
                local_path=img_sess,
                url="https://www.inaturalist.org/observations/555555",
                session_group="inat_user_alice_2025-05-01",
            ),
            _cand_row(
                source_slug="uc_ipm",
                class_id="yellow_leaf_curl",
                local_path=img_ucipm_ylcv,
                url="https://ipm.ucanr.edu/PMG/IMAGES/T/D-TO-TYLV-FO.001.jpg",
                session_group="ucipm_ylcv_fo",
            ),
            _cand_row(
                source_slug="uc_ipm",
                class_id="bacterial_spot",
                local_path=img_ucipm_bs,
                url="https://ipm.ucanr.edu/PMG/IMAGES/X/D-TO-XCAM-FO.001.jpg",
                session_group="ucipm_bs_fo",
            ),
        ],
        manifest_rows=manifest_rows,
        sheets=["ext_inat_fulvia_fulva_lm", "ext_ucipm_foliage"],
    )

    assert res["screening_summary"]["accepted_clean"] == 1
    assert res["screening_summary"]["rejected"] == 3
    reasons = res["screening_summary"]["rejection_reason_counts"]
    assert reasons.get("v4_1_obs_id_overlap", 0) == 1
    assert reasons.get("v4_1_session_overlap", 0) == 1
    assert reasons.get("v4_1_gallery_overlap", 0) == 1


def test_session_level_holdout_quarantine_retroactive(tmp_path: Path) -> None:
    """Fix 3: Holdout match on ANY row in a session_group quarantines earlier AND later siblings."""
    img_sib_before = _make_image(tmp_path / "sib_before.png", seed=31)
    img_holdout = _make_image(tmp_path / "holdout_match.png", seed=32)
    img_sib_after = _make_image(tmp_path / "sib_after.png", seed=33)
    img_other_sess = _make_image(tmp_path / "other_sess.png", seed=34)

    holdout_fp = fingerprint(img_holdout.read_bytes())
    lock_items = [
        {
            "id": "legacy:9999",
            "corpus": "legacy",
            "class_id": "early_blight",
            "byte_sha256": holdout_fp.byte_sha256,
            "pixel_sha256": holdout_fp.pixel_sha256,
            "dhash128": f"{holdout_fp.hashes[0]:032x}",
        }
    ]

    res = _setup_env(
        tmp_path,
        cand_rows=[
            _cand_row(local_path=img_sib_before, session_group="tainted_sess"),
            _cand_row(local_path=img_holdout, session_group="tainted_sess"),
            _cand_row(local_path=img_sib_after, session_group="tainted_sess"),
            _cand_row(local_path=img_other_sess, session_group="clean_sess"),
        ],
        lock_items=lock_items,
    )

    assert res["screening_summary"]["accepted_clean"] == 1
    assert res["screening_summary"]["rejected"] == 3
    reasons = res["screening_summary"]["rejection_reason_counts"]
    assert reasons.get("holdout_session_quarantine", 0) == 2


def test_evaluate_step4_quotas_strict_domain_and_dev_disjointness() -> None:
    """Fix 4: Strict domain allowlist {field, greenhouse} AND dev gaps exclude proposed_train_bs_sources."""
    rows: list[dict[str, Any]] = []
    # 3 qualifying dev sources (20 BS + 1 lookalike each)
    for s_idx in range(3):
        for i in range(20):
            rows.append({
                "scout": "ext",
                "source_slug": f"dev_{s_idx}",
                "class_id": "bacterial_spot",
                "domain": "field",
                "session_group": f"d{s_idx}_{i}",
            })
        rows.append({
            "scout": "ext",
            "source_slug": f"dev_{s_idx}",
            "class_id": "early_blight",
            "domain": "field",
            "session_group": f"d{s_idx}_eb",
        })

    # Train BS source has 94 field BS + 10 unknown-domain BS + 100 healthy + all presence classes.
    # Because train_bs_src is assigned to proposed_train_bs_sources, its healthy/presence rows
    # MUST NOT count toward dev_slice ge100 or presence quotas!
    for i in range(94):
        rows.append({
            "scout": "rf",
            "source_slug": "train_bs_src",
            "class_id": "bacterial_spot",
            "domain": "greenhouse" if i % 2 == 0 else "field",
            "session_group": f"t_{i}",
        })
    for i in range(10):
        rows.append({
            "scout": "rf",
            "source_slug": "train_bs_src",
            "class_id": "bacterial_spot",
            "domain": "unknown_studio",
            "session_group": f"tu_{i}",
        })
    for cls in screener.DEV_GE_100_CLASSES:
        for i in range(100):
            rows.append({
                "scout": "rf",
                "source_slug": "train_bs_src",
                "class_id": cls,
                "domain": "field",
                "session_group": f"th_{cls}_{i}",
            })
    for cls in screener.DEV_PRESENCE_CLASSES:
        rows.append({
            "scout": "rf",
            "source_slug": "train_bs_src",
            "class_id": cls,
            "domain": "field",
            "session_group": f"tp_{cls}",
        })

    quota = screener.evaluate_step4_quotas(rows)
    # Strict domain allowlist: unknown_studio must NOT count as field_bacterial_spot
    assert quota["per_source"]["train_bs_src"]["field_bacterial_spot"] == 94
    assert quota["per_source"]["train_bs_src"]["bacterial_spot"] == 104
    # Dev/train disjointness: train_bs_src healthy/late_blight/etc. must NOT fill dev gaps
    assert quota["verdict"] == "QUOTA_SHORTAGE"
    assert quota["dev_slice"]["ge100_class_gaps"]["healthy"] == 100
    assert set(quota["dev_slice"]["presence_classes_missing"]) == {
        "septoria_leaf_spot",
        "spider_mites",
        "yellow_leaf_curl",
    }


def test_build_clean_allowlist_qa_flags_and_on_disk_sha(tmp_path: Path) -> None:
    """Fix 5: Explicit allowlist tags BS qa_flag correctly and verifies on-disk SHA-256."""
    img_bugwood = _make_image(tmp_path / "bw_bs.png", seed=41)
    img_uf = _make_image(tmp_path / "uf_bs.png", seed=42)
    img_uc = _make_image(tmp_path / "uc_bs.png", seed=43)
    img_look = _make_image(tmp_path / "look.png", seed=44)

    res = _setup_env(
        tmp_path,
        cand_rows=[
            _cand_row(source_slug="bugwood_ipm", class_id="bacterial_spot", local_path=img_bugwood, session_group="bw1"),
            _cand_row(source_slug="uf_ifas_edis", class_id="bacterial_spot", local_path=img_uf, session_group="uf1"),
            _cand_row(source_slug="uc_ipm", class_id="bacterial_spot", local_path=img_uc, session_group="uc1"),
            _cand_row(source_slug="bugwood_ipm", class_id="early_blight", local_path=img_look, session_group="bw2"),
        ],
        sheets=["ext_bugwood_bs", "ext_uni_galleries_p1", "ext_ucipm_foliage"],
    )

    allowlist = screener.build_clean_allowlist(res["accepted_records"], root=REPO_ROOT)
    assert allowlist["total"] == 4
    assert allowlist["bacterial_spot_qa_split"] == {"clean_zero_stamp": 2, "corner_id_stamp": 1}

    by_path = {Path(item["local_path"]).name: item for item in allowlist["items"]}
    assert by_path["bw_bs.png"]["qa_flag"] == "corner_id_stamp"
    assert by_path["uf_bs.png"]["qa_flag"] == "clean_zero_stamp"
    assert by_path["uc_bs.png"]["qa_flag"] == "clean_zero_stamp"
    assert by_path["look.png"]["qa_flag"] == "clean"

    required_keys = {
        "source_slug",
        "class_id",
        "domain",
        "local_path",
        "byte_sha256",
        "pixel_sha256",
        "session_group",
        "license",
        "url",
        "qa_flag",
    }
    for item in allowlist["items"]:
        assert required_keys.issubset(item.keys())
        assert item["byte_sha256"] == hashlib.sha256(Path(item["local_path"]).read_bytes()).hexdigest()
