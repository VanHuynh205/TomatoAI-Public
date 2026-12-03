"""Build leak-free G2-Leaf v3 3-way manifests, new_unseen_holdout, and fail-closed split_lock gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.cnn_gru_train import build_three_way_split
from ai.dinov3_field import CLASSES
from ai.g2_leaf_screen import Geometry, crop_evidence, geometry_features

REPORT_DIR = Path(__file__).resolve().parent
RUN_ID = "g2-leaf-v3-20261129"
SCRATCH_ROOT = REPO_ROOT / ".scratch" / RUN_ID
DEFAULT_SIGNOFF = REPORT_DIR / "user-signoff-v3.json"
DEFAULT_OUT_DIR = SCRATCH_ROOT / "manifests"
DEFAULT_V2_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v2-20261128/manifests/train-val-calib-v2.csv"
DEFAULT_UNLOCKED_INDEX = DEFAULT_OUT_DIR / "unlocked-sources-index.csv"
DEFAULT_BG_POOL_INDEX = DEFAULT_OUT_DIR / "bg-pool-index.csv"
DEFAULT_HASH_SCREEN_DIR = SCRATCH_ROOT / "hash_screen_v4_full"
DEFAULT_HISTORICAL_CLOSURES = SCRATCH_ROOT / "hash_screen_v4/historical-closures.json"
DEFAULT_HISTORICAL_HOLDOUT_ZIP = REPO_ROOT / ".scratch/g2-leaf-v2-20261128/bundle/g2-leaf-v2-holdout.zip"
DEFAULT_SEED = RUN_ID
DEFAULT_RATIOS: tuple[float, float, float] = (0.74, 0.13, 0.13)

VALID_SPLITS = frozenset({"train", "val_select", "val_calib"})
VALID_CLASSES = frozenset(CLASSES)
REQUIRED_HISTORICAL_HOLDOUTS: tuple[str, ...] = ("legacy", "external", "plantdisease")
PROTECTED_HOLDOUT_CORPORA = frozenset({
    "legacy",
    "external",
    "plantdisease",
    "slif",
    "rar",
    "new_unseen_holdout",
})
TRAIN_ONLY_SOURCES = frozenset({
    "hossain_v1",
    "sheikh_v1",
    "wur_spidermite_v1",
    "tomato_greenhouse_burusa",
    "scidb_multimodal_tomato_2026",
    "chen_tomato_disease_2025",
    "sichuan",
})
GREENHOUSE_ONLY_SOURCES = frozenset({
    "wur_spidermite_v1",
    "tomato_greenhouse_burusa",
    "scidb_multimodal_tomato_2026",
})
CONTROLLED_ONLY_SOURCES = frozenset({"hossain_v1", "sheikh_v1"})
GROUP_B_SOURCES = frozenset({
    "plantseg_v7",
    "chen_tomato_disease_2025",
    "agmmu_v1_extension",
    "inat_ccbync_subset",
})
BAPARI_SOURCE = "bapari_2025_v1"
BAPARI_SPLIT_BLOCK = "bapari:nazirpur"
AD_UAE_SOURCE = "ad_dataset_uae_2026"
PLANTSEG_MAX_ROWS = 240
PLANTSEG_MISLABELED_EB_SHAS = frozenset({
    "e5102e0a47319c50c437455b29e84fc647976f85454d4866e75953d2cfb356f9",
    "02f9a9b10a68d4ae564dd0a6e1bd8db7c1e8bb70cd2ba36d07624f45d8b2254e",
})
# Visually verified non-tomato PlantDoc val_select BS rows (PD4 cannabis leaf, PD6 cucurbit leaf).
PLANTDOC_NON_TOMATO_BS_SHAS = frozenset({
    "8d91509f5efd7dcca2c8a49f63d8541bc642ba510e86bc56c42cc5eb3d9b8782",
    "bcd349febf333b5364d94ebc60846f4969f8a2e8cdccfa2c139dd6873b5621a0",
    "7042c39d6d177b7b837d563b24b4a5f9ba163036d0e751c453709b3bed842c1c",
    "eca702692f724d1edd237c76c3a5e4c5501cd11050c25b9fff6889d5e1d7105c",
})

MANIFEST_FIELDS: tuple[str, ...] = (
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
)

HISTORICAL_ATTRIBUTION_BY_SOURCE: dict[str, str] = {
    "plantvillage": "Mohanty, Hughes, Salathe (2016), PlantVillage Tomato 8-Class Subset (DOI 10.3389/fpls.2016.01419; GitHub spMohanty/PlantVillage-Dataset), CC BY-SA 3.0",
    "plantcity": "PlantCity Tomato Leaf Disease Dataset v2 (Mendeley Data DOI 10.17632/w8kh2xkspx.2; PMC12550188), CC BY 4.0",
    "ghana_ccmt": "Mensah et al. (2023), CCMT v1 Tomato Subset Ghana (Mendeley Data DOI 10.17632/bwh3zbpkpv.1; Data in Brief DOI 10.1016/j.dib.2023.109306), CC BY 4.0",
    "imtiaz": "Imtiaz et al., Tomato Leaf Dataset v2 Bangladesh (Mendeley Data DOI 10.17632/bpfd9cns5g.2; PMC12008584), CC BY 4.0",
    "plantdoc": "Singh et al. (2020), PlantDoc Tomato Subset (arXiv:1911.10317; GitHub pratikkayal/PlantDoc-Dataset), CC BY 4.0 (repo-level; web-curated Q2 scope)",
    "plantdoc_other_leaves": "Singh et al. (2020), PlantDoc Non-Tomato Leaves (arXiv:1911.10317; GitHub pratikkayal/PlantDoc-Dataset), CC BY 4.0 (repo-level; web-curated Q2 scope)",
    "soilclass": "Dhal et al. (2026), SoilClass Mendeley Data v1 (DOI 10.17632/6mx34nshm4.1), CC BY 4.0",
    "hossain_v1": "Hossain et al., Tomato Leaf Dataset v1 (Mendeley Data DOI 10.17632/93h9p62kg4.1), CC BY 4.0",
    "sheikh_v1": "Sheikh et al. (2026), Tomato Leaf and Fruit Disease Dataset v1 (Mendeley Data DOI 10.17632/swtt5wy2pr.1), CC BY 4.0",
}
HISTORICAL_LICENSE_BY_SOURCE: dict[str, str] = {
    "plantvillage": "CC BY-SA 3.0",
    "plantcity": "CC BY 4.0",
    "ghana_ccmt": "CC BY 4.0",
    "imtiaz": "CC BY 4.0",
    "plantdoc": "CC BY 4.0",
    "plantdoc_other_leaves": "CC BY 4.0",
    "openimages_hands": "CC BY 2.0",
    "soilclass": "CC BY 4.0",
    "hossain_v1": "CC BY 4.0",
    "sheikh_v1": "CC BY 4.0",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [
            {k: "" if v is None else str(v) for k, v in row.items()}
            for row in csv.DictReader(stream)
        ]


def _write_csv_atomic(
    path: Path,
    rows: Sequence[Mapping[str, str]],
    fieldnames: Sequence[str],
) -> str:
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


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _normalize_row(raw: Mapping[str, str]) -> dict[str, str]:
    out = {field: (raw.get(field) or "").strip() for field in MANIFEST_FIELDS}
    if out["path"]:
        out["path"] = Path(out["path"].replace("\\", "/")).as_posix()
    if out["local_path"]:
        out["local_path"] = Path(out["local_path"].replace("\\", "/")).as_posix()
    if not out["split_block"] and out["group"]:
        out["split_block"] = out["group"]
    return out


def _validate_hash_screen_plantdisease(hash_screen_summary: Mapping[str, Any]) -> int:
    counts = hash_screen_summary.get("counts")
    pd_entry = counts.get("plantdisease") if isinstance(counts, Mapping) else None
    if not isinstance(pd_entry, Mapping):
        raise ValueError(  # noqa: TRY004
            "hash_screen_summary missing plantdisease holdout counts (expected 210 rows)"
        )
    pd_rows = int(pd_entry.get("rows", 0))
    if pd_rows < 210:
        raise ValueError(f"hash_screen_summary plantdisease rows={pd_rows} < required 210")
    if "decoded" in pd_entry and int(pd_entry["decoded"]) < 210:
        raise ValueError(f"hash_screen_summary plantdisease decoded={pd_entry['decoded']} < required 210")
    if "matched" in pd_entry and int(pd_entry["matched"]) < 210:
        raise ValueError(f"hash_screen_summary plantdisease matched={pd_entry['matched']} < required 210")
    return pd_rows


def _validate_pair_overlaps(
    rows: Sequence[Mapping[str, str]],
    hash_screen_pairs: Sequence[Mapping[str, str]],
    hash_screen_images: Sequence[Mapping[str, str]] | None,
) -> int:
    id_to_rec: dict[str, Mapping[str, str]] = (
        {str(r.get("id", "")).strip(): r for r in hash_screen_images if str(r.get("id", "")).strip()}
        if hash_screen_images is not None
        else {}
    )
    sha_to_split: dict[str, str] = {}
    for row in rows:
        sp = row["split"]
        for key in ("sha256", "original_sha256"):
            val = (row.get(key) or "").strip()
            if val:
                sha_to_split[val] = sp

    for pair in hash_screen_pairs:
        left_id = str(pair.get("left", "")).strip()
        right_id = str(pair.get("right", "")).strip()
        left_rec = id_to_rec.get(left_id)
        right_rec = id_to_rec.get(right_id)
        left_corpus = (pair.get("left_corpus") or (left_rec.get("corpus", "") if left_rec else "")).strip()
        right_corpus = (pair.get("right_corpus") or (right_rec.get("corpus", "") if right_rec else "")).strip()

        # Task 1 Minor #1: zero pairs between new_unseen_holdout and ANY historical/dev/other holdout corpus
        if "new_unseen_holdout" in (left_corpus, right_corpus) and left_corpus != right_corpus:
            other = right_corpus if left_corpus == "new_unseen_holdout" else left_corpus
            raise ValueError(
                f"new_unseen_holdout overlaps corpus {other!r} in hash_screen pairs.csv "
                f"(left={left_id}, right={right_id}, methods={pair.get('methods', '')!r})"
            )

        if left_rec is None or right_rec is None:
            continue

        def _row_split(rec: Mapping[str, str]) -> str | None:
            for col in ("byte_sha256", "expected_sha256", "original_sha256"):
                val = (rec.get(col) or "").strip()
                if val in sha_to_split:
                    return sha_to_split[val]
            return None

        lsp = _row_split(left_rec)
        rsp = _row_split(right_rec)
        if lsp is not None and right_corpus in PROTECTED_HOLDOUT_CORPORA:
            raise ValueError(
                f"Manifest row in {lsp!r} matches protected holdout corpus {right_corpus!r} "
                f"(left={left_id}, right={right_id})"
            )
        if rsp is not None and left_corpus in PROTECTED_HOLDOUT_CORPORA:
            raise ValueError(
                f"Manifest row in {rsp!r} matches protected holdout corpus {left_corpus!r} "
                f"(left={left_id}, right={right_id})"
            )
        if lsp is not None and rsp is not None and lsp != rsp:
            raise ValueError(
                f"Cross-split hash_screen pair leakage between {lsp!r} and {rsp!r} "
                f"(left={left_id}, right={right_id})"
            )
    return 0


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
        if len(sel) * len(cal) <= 400:
            for i in sel:
                for j in cal:
                    cand_pairs.add((i, j) if i < j else (j, i))
        else:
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
    elif len(valid) <= 20:
        for pos, i in enumerate(valid):
            for j in valid[pos + 1 :]:
                cand_pairs.add((i, j))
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


def validate_v3_split_lock(
    rows: Sequence[Mapping[str, str]],
    *,
    hash_screen_summary: Mapping[str, Any],
    holdout_hashes: AbstractSet[str],
    min_val_select_nonlab_bs: int = 25,
    min_val_select_nonlab_bs_sources: int = 2,
    bg_pool_rows: Sequence[Mapping[str, str]] | None = None,
    hash_screen_images: Sequence[Mapping[str, str]] | None = None,
    hash_screen_pairs: Sequence[Mapping[str, str]] | None = None,
    signoff: Mapping[str, Any] | None = None,
    bapari_geom_pairs: Sequence[tuple[str, str]] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Fail-closed verifier for all G2-Leaf v3 split-lock, rights, domain, and leak invariants."""
    if not rows:
        raise ValueError("Manifest rows must not be empty")
    pd_rows = _validate_hash_screen_plantdisease(hash_screen_summary)
    if not holdout_hashes:
        raise ValueError("holdout_hashes must not be empty to verify zero holdout overlap")

    tlid_drop_all = signoff is None or signoff.get("tlid_v2_policy", "drop_all") == "drop_all"
    sichuan_allowed = bool(signoff.get("sichuan_fruit_stem_neg", False)) if signoff is not None else False
    group_a_only = signoff is not None and signoff.get("license_scope") == "group_a_only"

    split_counts: Counter[str] = Counter()
    bapari_splits: Counter[str] = Counter()
    plantseg_count = 0
    train_sources: set[str] = set()
    val_select_bs_rows: list[Mapping[str, str]] = []
    val_calib_field_sources: set[str] = set()

    # Track cross-split disjointness maps
    field_splits: dict[str, dict[str, set[str]]] = {
        field: defaultdict(set)
        for field in ("group", "split_block", "sha256", "original_sha256", "path")
    }
    bapari_sb_sources: set[str] = set()
    val_bg_keys: dict[str, set[str]] = {
        "sha256": set(),
        "original_sha256": set(),
        "group": set(),
        "split_block": set(),
        "path": set(),
    }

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

        if sp not in VALID_SPLITS:
            raise ValueError(f"Row {idx} has invalid split {sp!r} (expected one of {sorted(VALID_SPLITS)})")
        if cls_id not in VALID_CLASSES:
            raise ValueError(f"Row {idx} has invalid class_id {cls_id!r}")
        if not path or not sha or not grp or not src or not dom:
            raise ValueError(f"Row {idx} missing required metadata (path/sha256/group/source/domain)")
        if not attr:
            raise ValueError(f"Row {idx} ({src} {path}) has empty attribution")

        # Forbidden sources & signoff policies
        if src == "tlid_v2" and (tlid_drop_all or sp in {"val_select", "val_calib"}):
            raise ValueError(f"Forbidden source tlid_v2 found in split {sp!r}")
        if src == AD_UAE_SOURCE:
            raise ValueError(f"Protected holdout source {AD_UAE_SOURCE} leaked into split {sp!r}")
        if src == "sichuan" and not sichuan_allowed:
            raise ValueError("Source sichuan is disabled by signoff (sichuan_fruit_stem_neg=false)")
        if group_a_only and src in GROUP_B_SOURCES:
            raise ValueError(f"group_a_only signoff forbids Group B source {src!r}")

        if src == "plantdoc" and (sha in PLANTDOC_NON_TOMATO_BS_SHAS or orig_sha in PLANTDOC_NON_TOMATO_BS_SHAS):
            raise ValueError(f"Visually rejected non-tomato plantdoc image found in split {sp!r}: {path}")

        if src == "plantseg_v7":
            plantseg_count += 1
            if (
                (
                    "Early-blight-on-tomato-leaf.jpeg" in f"{grp} {sb} {row.get('source_id', '')} {row.get('source_file', '')}"
                    or sha in PLANTSEG_MISLABELED_EB_SHAS
                    or orig_sha in PLANTSEG_MISLABELED_EB_SHAS
                )
                and cls_id != "early_blight"
            ):
                raise ValueError(
                    f"Mislabeled plantseg_v7 Early-blight-on-tomato-leaf.jpeg found with class_id={cls_id!r}"
                )

        # Source split & domain policies
        if src == BAPARI_SOURCE:
            bapari_splits[sp] += 1
            if sp == "train":
                raise ValueError("bapari_2025_v1 must have 0 rows in train")
        if src in TRAIN_ONLY_SOURCES and sp != "train":
            raise ValueError(f"Train-only source {src} leaked into split {sp!r}")
        if src in GREENHOUSE_ONLY_SOURCES and dom != "greenhouse":
            raise ValueError(f"Source {src} must have domain='greenhouse', got {dom!r}")
        if src in CONTROLLED_ONLY_SOURCES and dom != "controlled":
            raise ValueError(f"Source {src} must have domain='controlled', got {dom!r}")

        # Holdout hash overlap check
        for h_val in (sha, orig_sha, norm_sha):
            if h_val and h_val in holdout_hashes:
                raise ValueError(f"Row {idx} ({src} {path}) overlaps protected holdout hash {h_val}")

        # Track cross-split keys
        for field, val in (
            ("group", grp),
            ("split_block", sb),
            ("sha256", sha),
            ("original_sha256", orig_sha),
            ("path", path),
        ):
            if val:
                field_splits[field][val].add(sp)
        if sb == BAPARI_SPLIT_BLOCK:
            bapari_sb_sources.add(src)

        split_counts[sp] += 1
        if sp == "train":
            train_sources.add(src)
        elif sp == "val_select":
            if cls_id == "bacterial_spot" and dom not in {"controlled", "lab"}:
                val_select_bs_rows.append(row)
        elif sp == "val_calib" and dom == "field" and not cls_id.startswith("not_tomato_"):
            val_calib_field_sources.add(src)

        if sp in {"val_select", "val_calib"}:
            for key, val in (
                ("sha256", sha),
                ("original_sha256", orig_sha),
                ("group", grp),
                ("split_block", sb),
                ("path", path),
            ):
                if val:
                    val_bg_keys[key].add(val)
            lp = (row.get("local_path") or "").strip()
            if lp:
                val_bg_keys["path"].add(Path(lp.replace("\\", "/")).as_posix())

    if plantseg_count > PLANTSEG_MAX_ROWS:
        raise ValueError(f"plantseg_v7 row count {plantseg_count} exceeds cap {PLANTSEG_MAX_ROWS}")

    # Enforce cross-split disjointness
    for field in ("group", "sha256", "original_sha256", "path"):
        for val, splits in field_splits[field].items():
            if len(splits) > 1:
                raise ValueError(f"Cross-split {field} leakage detected: {val!r} spans {sorted(splits)}")

    for sb_val, splits in field_splits["split_block"].items():
        if len(splits) <= 1:
            continue
        if (
            sb_val == BAPARI_SPLIT_BLOCK
            and splits == {"val_select", "val_calib"}
            and bapari_sb_sources == {BAPARI_SOURCE}
        ):
            continue
        raise ValueError(f"Cross-split split_block leakage detected: {sb_val!r} spans {sorted(splits)}")

    # Enforce val_select non-lab bacterial_spot support & source diversity
    if len(val_select_bs_rows) < min_val_select_nonlab_bs:
        raise ValueError(
            f"val_select non-lab bacterial_spot count {len(val_select_bs_rows)} "
            f"< required {min_val_select_nonlab_bs}"
        )
    val_select_bs_sources = sorted({(r.get("source") or "").strip() for r in val_select_bs_rows})
    if len(val_select_bs_sources) < min_val_select_nonlab_bs_sources:
        raise ValueError(
            f"val_select non-lab bacterial_spot comes from {len(val_select_bs_sources)} sources "
            f"({val_select_bs_sources}), expected >= {min_val_select_nonlab_bs_sources} sources"
        )

    # Enforce val_calib >= 1 OOD field source (0 rows in train)
    val_calib_ood_sources = sorted(val_calib_field_sources - train_sources)
    if not val_calib_ood_sources:
        raise ValueError(
            "val_calib has 0 OOD field sources (expected >= 1 domain='field' tomato source with 0 rows in train)"
        )

    # Enforce bg_pool disjointness from val_select/val_calib and holdouts
    if bg_pool_rows is not None:
        for b_idx, brow in enumerate(bg_pool_rows):
            b_sha = (brow.get("sha256") or "").strip()
            b_orig = (brow.get("original_sha256") or "").strip()
            if (b_sha and b_sha in holdout_hashes) or (b_orig and b_orig in holdout_hashes):
                raise ValueError(f"bg_pool row {b_idx} overlaps protected holdout hash")
            b_path = Path((brow.get("path") or "").replace("\\", "/")).as_posix() if brow.get("path") else ""
            for key, val in (
                ("sha256", b_sha),
                ("original_sha256", b_orig),
                ("group", (brow.get("group") or "").strip()),
                ("split_block", (brow.get("split_block") or "").strip()),
                ("path", b_path),
            ):
                if val and val in val_bg_keys[key]:
                    raise ValueError(
                        f"bg_pool overlaps val split on {key}={val!r} (bg_pool_overlap_with_val > 0)"
                    )

    # Enforce Task 1 Minor #1 and hash_screen pair constraints
    new_holdout_pair_overlaps = 0
    if hash_screen_pairs is not None:
        new_holdout_pair_overlaps = _validate_pair_overlaps(rows, hash_screen_pairs, hash_screen_images)

    # Enforce 0 Bapari SIFT/RANSAC geometric pairs spanning val_select <-> val_calib
    bapari_rows = [r for r in rows if (r.get("source") or "").strip() == BAPARI_SOURCE]
    if bapari_geom_pairs is not None:
        bap_sha_to_split: dict[str, str] = {}
        for brow in bapari_rows:
            bsp = (brow.get("split") or "").strip()
            for col in ("sha256", "original_sha256"):
                val = (brow.get(col) or "").strip()
                if val:
                    bap_sha_to_split[val] = bsp
        for sa, sb in bapari_geom_pairs:
            spa = bap_sha_to_split.get(sa)
            spb = bap_sha_to_split.get(sb)
            if spa and spb and spa != spb:
                raise ValueError(
                    f"Cross-split Bapari SIFT/RANSAC geometry leakage detected between {spa!r} and {spb!r} "
                    f"({sa[:12]} <-> {sb[:12]})"
                )
    elif bapari_rows:
        cross_bap = _bapari_geometry_pairs(bapari_rows, root=repo_root, cross_split_only=True)
        if cross_bap:
            i, j = cross_bap[0]
            raise ValueError(
                f"Cross-split Bapari SIFT/RANSAC geometry leakage detected ({len(cross_bap)} pairs; "
                f"e.g. {bapari_rows[i].get('path', '')} [{bapari_rows[i].get('split', '')}] <-> "
                f"{bapari_rows[j].get('path', '')} [{bapari_rows[j].get('split', '')}])"
            )

    return {
        "passed": True,
        "total_rows": len(rows),
        "split_counts": dict(sorted(split_counts.items())),
        "plantdisease_indexed_rows": pd_rows,
        "val_select_nonlab_bs": len(val_select_bs_rows),
        "val_select_nonlab_bs_sources": len(val_select_bs_sources),
        "val_select_nonlab_bs_source_list": val_select_bs_sources,
        "val_calib_ood_sources": len(val_calib_ood_sources),
        "val_calib_ood_source_list": val_calib_ood_sources,
        "bapari_split_counts": dict(sorted(bapari_splits.items())),
        "bapari_cross_val_geom_pairs": 0,
        "bg_pool_checked_rows": len(bg_pool_rows) if bg_pool_rows is not None else 0,
        "bg_pool_overlap_with_val": 0,
        "holdout_hash_overlap": 0,
        "new_unseen_holdout_pair_overlaps": new_holdout_pair_overlaps,
    }


def _collect_protected_holdout_hashes(
    new_unseen_holdout_rows: Sequence[Mapping[str, str]],
    historical_holdout_zip: Path,
    hash_screen_images: Sequence[Mapping[str, str]],
) -> set[str]:
    hashes: set[str] = set()
    for row in new_unseen_holdout_rows:
        for col in ("sha256", "original_sha256", "normalized_sha256"):
            val = (row.get(col) or "").strip()
            if val:
                hashes.add(val)
    if historical_holdout_zip.is_file():
        with ZipFile(historical_holdout_zip) as hzf:
            names = set(hzf.namelist())
            for ds_name in REQUIRED_HISTORICAL_HOLDOUTS:
                member = f"{ds_name}/test.csv"
                if member not in names:
                    continue
                text = hzf.read(member).decode("utf-8-sig")
                for row in csv.DictReader(text.splitlines()):
                    val = (row.get("sha256") or "").strip()
                    if val:
                        hashes.add(val)
    for rec in hash_screen_images:
        if rec.get("corpus") in PROTECTED_HOLDOUT_CORPORA:
            for col in ("byte_sha256", "expected_sha256", "original_sha256"):
                val = (rec.get(col) or "").strip()
                if val:
                    hashes.add(val)
    return hashes


def _load_historical_closures(closures_path: Path) -> tuple[set[str], dict[str, str]]:
    """Return (excluded_shas, atomic_split_block_by_sha) from historical-closures.json."""
    if not closures_path.is_file():
        return set(), {}
    data = json.loads(closures_path.read_text(encoding="utf-8"))
    excluded: set[str] = set()
    atomic_sb_by_sha: dict[str, str] = {}
    for row in data.get("sheikh_rar_exclusions", {}).get("excluded_rows", []):
        sha = str(row.get("byte_sha256", "")).strip()
        if sha:
            excluded.add(sha)
    p106 = data.get("plantdoc_p106_exclusion", {})
    for col in ("byte_sha256", "original_sha256"):
        sha = str(p106.get(col, "")).strip()
        if sha:
            excluded.add(sha)
    leg14 = data.get("legacy_14_geometry_pairs", {})
    for sha in leg14.get("imtiaz_excluded_byte_sha256s", []):
        if str(sha).strip():
            excluded.add(str(sha).strip())
    for pair in leg14.get("pairs", []):
        sha = str(pair.get("g2_dev_byte_sha256", "")).strip()
        if sha:
            excluded.add(sha)
    for comp in data.get("historical_35_components", {}).get("components", []):
        if comp.get("touches_protected_holdouts"):
            for sha in comp.get("byte_sha256s", []):
                if str(sha).strip():
                    excluded.add(str(sha).strip())
        for conflict in comp.get("label_conflict_rows", []):
            sha = str(conflict.get("byte_sha256", "")).strip()
            if sha:
                excluded.add(sha)
        atomic_sb = str(comp.get("atomic_split_block", "")).strip()
        if atomic_sb and not comp.get("touches_protected_holdouts"):
            for sha in comp.get("byte_sha256s", []):
                clean_sha = str(sha).strip()
                if clean_sha and clean_sha not in excluded:
                    atomic_sb_by_sha[clean_sha] = atomic_sb
    return excluded, atomic_sb_by_sha


def _build_pair_edges_by_sha(
    hash_screen_images: Sequence[Mapping[str, str]],
    hash_screen_pairs: Sequence[Mapping[str, str]],
) -> tuple[list[tuple[str, str]], set[str]]:
    """Return (dev-to-dev sha edges, shas connected to any protected holdout corpus)."""
    id_to_rec = {str(r.get("id", "")).strip(): r for r in hash_screen_images if str(r.get("id", "")).strip()}
    edges: list[tuple[str, str]] = []
    holdout_connected_shas: set[str] = set()

    def _shas(rec: Mapping[str, str]) -> list[str]:
        return [
            v
            for v in (
                (rec.get("byte_sha256") or "").strip(),
                (rec.get("expected_sha256") or "").strip(),
                (rec.get("original_sha256") or "").strip(),
            )
            if v
        ]

    for pair in hash_screen_pairs:
        lrec = id_to_rec.get(str(pair.get("left", "")).strip())
        rrec = id_to_rec.get(str(pair.get("right", "")).strip())
        if lrec is None or rrec is None:
            continue
        lc = (lrec.get("corpus") or "").strip()
        rc = (rrec.get("corpus") or "").strip()
        lshas, rshas = _shas(lrec), _shas(rrec)
        if lc in PROTECTED_HOLDOUT_CORPORA and rc not in PROTECTED_HOLDOUT_CORPORA:
            holdout_connected_shas.update(rshas)
        elif rc in PROTECTED_HOLDOUT_CORPORA and lc not in PROTECTED_HOLDOUT_CORPORA:
            holdout_connected_shas.update(lshas)
        elif lc not in PROTECTED_HOLDOUT_CORPORA and rc not in PROTECTED_HOLDOUT_CORPORA and lshas and rshas:
            for ls in dict.fromkeys(lshas):
                for rs in dict.fromkeys(rshas):
                    edges.append((ls, rs))
    return edges, holdout_connected_shas


def _assign_bapari_splits(
    bapari_rows: list[dict[str, str]],
    pair_edges: Sequence[tuple[str, str]],
    *,
    seed: str,
    ratios: tuple[float, float, float],
    target_val_select_bs: int = 20,
    root: Path = REPO_ROOT,
    sift_pairs: Sequence[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """Assign distinct groups (clustering hash + SIFT/RANSAC pairs) and split bapari across val_select/val_calib."""
    if not bapari_rows:
        return []
    for idx, row in enumerate(bapari_rows):
        row["split_block"] = BAPARI_SPLIT_BLOCK
        if not row["group"] or row["group"] == BAPARI_SPLIT_BLOCK:
            stem = Path(row["path"]).stem or f"row_{idx:04d}"
            row["group"] = f"bapari:{stem}"

    # Union any bapari rows sharing sha/original_sha, hash_screen pair, or SIFT/RANSAC geometry match
    parent = list(range(len(bapari_rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    sha_map: dict[str, int] = {}
    for i, row in enumerate(bapari_rows):
        for col in ("sha256", "original_sha256"):
            val = row[col]
            if val:
                union(i, sha_map.setdefault(val, i))
    for sa, sb in pair_edges:
        if sa in sha_map and sb in sha_map:
            union(sha_map[sa], sha_map[sb])

    geom_pairs = list(sift_pairs) if sift_pairs is not None else _bapari_geometry_pairs(bapari_rows, root=root)
    for i, j in geom_pairs:
        if 0 <= i < len(bapari_rows) and 0 <= j < len(bapari_rows):
            union(i, j)

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(len(bapari_rows)):
        comps[find(i)].append(i)
    for idxs in comps.values():
        rep_group = min(bapari_rows[i]["group"] for i in idxs)
        for i in idxs:
            bapari_rows[i]["group"] = rep_group

    split_map = build_three_way_split(bapari_rows, seed=seed, ratios=ratios)
    for row in bapari_rows:
        row["split"] = split_map[row["group"]]

    # Rebalance atomic bacterial_spot groups from val_calib -> val_select if needed to hit target_val_select_bs
    # while keeping bapari 0 in train, SLS/HLT balanced, and >=1 BS group retained in val_calib when possible.
    group_rows: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in bapari_rows:
        group_rows[row["group"]].append(row)

    cur_sel_bs = sum(
        1 for r in bapari_rows if r["split"] == "val_select" and r["class_id"] == "bacterial_spot"
    )
    cur_cal_bs = sum(
        1 for r in bapari_rows if r["split"] == "val_calib" and r["class_id"] == "bacterial_spot"
    )
    if cur_sel_bs < target_val_select_bs and cur_cal_bs > 1:
        cal_bs_groups = [
            grp
            for grp, grows in group_rows.items()
            if grows[0]["split"] == "val_calib"
            and any(r["class_id"] == "bacterial_spot" for r in grows)
        ]
        # Prefer pure BS groups and smaller clusters first so SLS/HLT balance is undisturbed.
        cal_bs_groups.sort(
            key=lambda g: (
                0 if all(r["class_id"] == "bacterial_spot" for r in group_rows[g]) else 1,
                len(group_rows[g]),
                hashlib.sha256(f"{seed}:bs_rebalance:{g}".encode()).hexdigest(),
            )
        )
        for grp in cal_bs_groups:
            if cur_sel_bs >= target_val_select_bs:
                break
            g_bs = sum(1 for r in group_rows[grp] if r["class_id"] == "bacterial_spot")
            if cur_cal_bs - g_bs < 1:
                continue
            for r in group_rows[grp]:
                r["split"] = "val_select"
            cur_sel_bs += g_bs
            cur_cal_bs -= g_bs
    return geom_pairs


def _assign_non_bapari_splits(
    rows: list[dict[str, str]],
    pair_edges: Sequence[tuple[str, str]],
    bg_pool_keys: AbstractSet[str],
    *,
    seed: str,
    ratios: tuple[float, float, float],
) -> None:
    """Resolve atomic components across group/split_block/hashes/pairs and assign splits leak-free."""
    if not rows:
        return

    # First assign unassigned candidate rows deterministically via build_three_way_split
    candidate_rows = [r for r in rows if r["split"] not in VALID_SPLITS]
    if candidate_rows:
        cand_map = build_three_way_split(candidate_rows, seed=seed, ratios=ratios)
        for row in candidate_rows:
            row["split"] = "train" if row["source"] in TRAIN_ONLY_SOURCES else cand_map[row["group"]]

    # Now union every non-bapari row sharing group, split_block, sha, original_sha, path, or pair edge
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_keys: dict[tuple[str, str], int] = {}
    sha_to_idx: dict[str, int] = {}
    for i, row in enumerate(rows):
        for field in ("group", "split_block", "sha256", "original_sha256", "normalized_sha256", "path"):
            val = row[field]
            if val:
                union(i, seen_keys.setdefault((field, val), i))
        for col in ("sha256", "original_sha256"):
            if row[col]:
                sha_to_idx.setdefault(row[col], i)
    for sa, sb in pair_edges:
        if sa in sha_to_idx and sb in sha_to_idx:
            union(sha_to_idx[sa], sha_to_idx[sb])

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(len(rows)):
        comps[find(i)].append(i)

    for idxs in comps.values():
        comp_splits = {rows[i]["split"] for i in idxs}
        has_train_only = any(rows[i]["source"] in TRAIN_ONLY_SOURCES for i in idxs)
        has_bg_pool = any(
            any(rows[i][k] in bg_pool_keys for k in ("sha256", "original_sha256", "group", "split_block", "path") if rows[i][k])
            for i in idxs
        )
        if has_train_only or has_bg_pool:
            chosen = "train"
        elif len(comp_splits) == 1:
            chosen = next(iter(comp_splits))
        elif "train" in comp_splits:
            chosen = "train"
        elif "val_select" in comp_splits:
            chosen = "val_select"
        else:
            chosen = "val_calib"
        for i in idxs:
            rows[i]["split"] = chosen


def build_v3_manifests(
    *,
    signoff_path: Path = DEFAULT_SIGNOFF,
    out_dir: Path = DEFAULT_OUT_DIR,
    v2_manifest_path: Path = DEFAULT_V2_MANIFEST,
    unlocked_index_path: Path = DEFAULT_UNLOCKED_INDEX,
    bg_pool_index_path: Path = DEFAULT_BG_POOL_INDEX,
    hash_screen_dir: Path = DEFAULT_HASH_SCREEN_DIR,
    historical_closures_path: Path = DEFAULT_HISTORICAL_CLOSURES,
    historical_holdout_zip: Path = DEFAULT_HISTORICAL_HOLDOUT_ZIP,
    seed: str = DEFAULT_SEED,
    ratios: tuple[float, float, float] = DEFAULT_RATIOS,
) -> dict[str, Any]:
    """Assemble, split-lock, validate, and write train-val-calib-v3.csv and new-unseen-holdout.csv."""
    signoff = json.loads(signoff_path.read_text(encoding="utf-8"))
    if signoff.get("license_scope") not in {"group_a_only", "group_b_academic"}:
        raise ValueError(f"Unsupported license_scope in signoff: {signoff.get('license_scope')!r}")
    if not signoff.get("signed_off_utc") or signoff.get("promotion_criteria_approved") is not True:
        raise ValueError(f"Incomplete signoff in {signoff_path}")

    summary = json.loads((hash_screen_dir / "summary.json").read_text(encoding="utf-8"))
    hs_images = _read_csv(hash_screen_dir / "images.csv") if (hash_screen_dir / "images.csv").is_file() else []
    hs_pairs = _read_csv(hash_screen_dir / "pairs.csv") if (hash_screen_dir / "pairs.csv").is_file() else []
    bg_pool_rows = _read_csv(bg_pool_index_path) if bg_pool_index_path.is_file() else []

    unlocked_raw = [_normalize_row(r) for r in _read_csv(unlocked_index_path)]
    v2_raw = [_normalize_row(r) for r in _read_csv(v2_manifest_path)]

    new_unseen_holdout_rows: list[dict[str, str]] = []
    dev_unlocked: list[dict[str, str]] = []
    for row in unlocked_raw:
        if row["source"] == AD_UAE_SOURCE or row["split"] == "new_unseen_holdout":
            h_row = dict(row)
            h_row["split"] = "test"
            new_unseen_holdout_rows.append(h_row)
        else:
            if row["source"] == "sheikh_v1" and row["domain"] == "lab":
                row["domain"] = "controlled"
            dev_unlocked.append(row)

    if not new_unseen_holdout_rows:
        raise ValueError("No new_unseen_holdout rows (ad_dataset_uae_2026) found in unlocked-sources-index.csv")

    holdout_hashes = _collect_protected_holdout_hashes(new_unseen_holdout_rows, historical_holdout_zip, hs_images)
    closure_exclusions, atomic_sb_by_sha = _load_historical_closures(historical_closures_path)
    pair_edges, holdout_connected_shas = _build_pair_edges_by_sha(hs_images, hs_pairs)
    excluded_shas = holdout_hashes | closure_exclusions | holdout_connected_shas

    tlid_drop_all = signoff.get("tlid_v2_policy", "drop_all") == "drop_all"
    sichuan_allowed = bool(signoff.get("sichuan_fruit_stem_neg", False))
    group_a_only = signoff.get("license_scope") == "group_a_only"

    unlocked_sources = {r["source"] for r in dev_unlocked}
    replaced_v2_sources = unlocked_sources - {"sheikh_v1"}
    unlocked_sheikh_classes = {r["class_id"] for r in dev_unlocked if r["source"] == "sheikh_v1"}

    def _keep_dev_row(row: dict[str, str]) -> bool:
        src = row["source"]
        if src == AD_UAE_SOURCE or (src == "tlid_v2" and tlid_drop_all):
            return False
        if src == "sichuan" and not sichuan_allowed:
            return False
        if group_a_only and src in GROUP_B_SOURCES:
            return False
        if src == "plantdoc" and any(row[col] in PLANTDOC_NON_TOMATO_BS_SHAS for col in ("sha256", "original_sha256") if row[col]):
            return False
        return not any(
            row[col] in excluded_shas for col in ("sha256", "original_sha256", "normalized_sha256") if row[col]
        )

    combined: list[dict[str, str]] = []
    seen_sha: dict[str, dict[str, str]] = {}

    # 1. Admit unlocked dev rows first (authoritative v3 cleaned versions)
    for row in dev_unlocked:
        if not _keep_dev_row(row):
            continue
        if row["source"] != BAPARI_SOURCE:
            for col in ("sha256", "original_sha256"):
                if row[col] in atomic_sb_by_sha:
                    row["split_block"] = atomic_sb_by_sha[row[col]]
                    break
        if not row["attribution"]:
            row["attribution"] = HISTORICAL_ATTRIBUTION_BY_SOURCE.get(row["source"], "")
        if not row["license"]:
            row["license"] = HISTORICAL_LICENSE_BY_SOURCE.get(row["source"], "")
        if row["source"] in TRAIN_ONLY_SOURCES:
            row["split"] = "train"
        prev = seen_sha.get(row["sha256"])
        if prev is not None:
            if prev["class_id"] != row["class_id"]:
                raise ValueError(f"Exact SHA-256 label conflict on {row['sha256']}: {prev['class_id']} vs {row['class_id']}")
            continue
        seen_sha[row["sha256"]] = row
        combined.append(row)

    # 2. Retain clean historical v2 rows for sources not replaced by unlocked-sources-index.csv
    for row in v2_raw:
        src = row["source"]
        if src == BAPARI_SOURCE or src in replaced_v2_sources:
            continue
        if src == "sheikh_v1" and row["class_id"] in unlocked_sheikh_classes:
            continue
        if not _keep_dev_row(row):
            continue
        if src == "plantseg_v7" and (
            "Early-blight-on-tomato-leaf.jpeg" in f"{row['group']} {row['split_block']} {row['source_id']} {row['source_file']}"
            or row["sha256"] in PLANTSEG_MISLABELED_EB_SHAS
            or row["original_sha256"] in PLANTSEG_MISLABELED_EB_SHAS
        ):
            row["class_id"] = "early_blight"
        for col in ("sha256", "original_sha256"):
            if row[col] in atomic_sb_by_sha:
                row["split_block"] = atomic_sb_by_sha[row[col]]
                break
        if not row["attribution"]:
            row["attribution"] = HISTORICAL_ATTRIBUTION_BY_SOURCE.get(src, "")
        if not row["license"]:
            row["license"] = HISTORICAL_LICENSE_BY_SOURCE.get(src, "")
        if src in TRAIN_ONLY_SOURCES:
            row["split"] = "train"
        if src in GREENHOUSE_ONLY_SOURCES:
            row["domain"] = "greenhouse"
        if src in CONTROLLED_ONLY_SOURCES:
            row["domain"] = "controlled"
        prev = seen_sha.get(row["sha256"])
        if prev is not None:
            if prev["class_id"] != row["class_id"]:
                raise ValueError(f"Exact SHA-256 label conflict on {row['sha256']}: {prev['class_id']} vs {row['class_id']}")
            continue
        seen_sha[row["sha256"]] = row
        combined.append(row)

    # 3. Split bapari_2025_v1 (val_select / val_calib only) and non-bapari components leak-free
    bapari_rows = [r for r in combined if r["source"] == BAPARI_SOURCE]
    non_bapari_rows = [r for r in combined if r["source"] != BAPARI_SOURCE]

    bg_pool_keys: set[str] = set()
    for brow in bg_pool_rows:
        for col in ("sha256", "original_sha256", "group", "split_block", "path"):
            val = (brow.get(col) or "").strip()
            if val:
                bg_pool_keys.add(Path(val.replace("\\", "/")).as_posix() if col == "path" else val)

    _assign_non_bapari_splits(non_bapari_rows, pair_edges, bg_pool_keys, seed=seed, ratios=ratios)
    other_val_select_nonlab_bs = sum(
        1
        for r in non_bapari_rows
        if r["split"] == "val_select"
        and r["class_id"] == "bacterial_spot"
        and r["domain"] not in {"controlled", "lab"}
    )
    bap_geom_idx_pairs = _assign_bapari_splits(
        bapari_rows,
        pair_edges,
        seed=seed,
        ratios=ratios,
        target_val_select_bs=max(20, 25 - other_val_select_nonlab_bs),
    )
    bap_geom_sha_pairs = [(bapari_rows[i]["sha256"], bapari_rows[j]["sha256"]) for i, j in bap_geom_idx_pairs]
    final_rows = sorted(
        [*non_bapari_rows, *bapari_rows],
        key=lambda r: (r["split"], r["source"], r["class_id"], r["path"]),
    )

    # 4. Fail-closed validation BEFORE writing any output CSV
    report = validate_v3_split_lock(
        final_rows,
        hash_screen_summary=summary,
        holdout_hashes=holdout_hashes,
        min_val_select_nonlab_bs=25,
        min_val_select_nonlab_bs_sources=2,
        bg_pool_rows=bg_pool_rows,
        hash_screen_images=hs_images,
        hash_screen_pairs=hs_pairs,
        signoff=signoff,
        bapari_geom_pairs=bap_geom_sha_pairs,
    )

    manifest_path = out_dir / "train-val-calib-v3.csv"
    holdout_path = out_dir / "new-unseen-holdout.csv"
    report_path = out_dir / "split-lock-v3-report.json"

    manifest_sha = _write_csv_atomic(manifest_path, final_rows, MANIFEST_FIELDS)
    holdout_sha = _write_csv_atomic(holdout_path, new_unseen_holdout_rows, MANIFEST_FIELDS)
    full_report: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "ratios": list(ratios),
        "train_val_calib_v3_csv": manifest_path.as_posix(),
        "train_val_calib_v3_sha256": manifest_sha,
        "new_unseen_holdout_csv": holdout_path.as_posix(),
        "new_unseen_holdout_sha256": holdout_sha,
        "new_unseen_holdout_rows": len(new_unseen_holdout_rows),
        "bapari_geom_pairs_clustered": len(bap_geom_idx_pairs),
        "by_source": dict(sorted(Counter(r["source"] for r in final_rows).items())),
        "by_class": dict(sorted(Counter(r["class_id"] for r in final_rows).items())),
        "by_domain": dict(sorted(Counter(r["domain"] for r in final_rows).items())),
        "validation": report,
    }
    _write_json_atomic(report_path, full_report)
    return full_report


def _parse_ratios(raw: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("ratios must be three comma-separated floats")
    return (parts[0], parts[1], parts[2])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signoff", type=Path, default=DEFAULT_SIGNOFF)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--v2-manifest", type=Path, default=DEFAULT_V2_MANIFEST)
    parser.add_argument("--unlocked-index", type=Path, default=DEFAULT_UNLOCKED_INDEX)
    parser.add_argument("--bg-pool-index", type=Path, default=DEFAULT_BG_POOL_INDEX)
    parser.add_argument("--hash-screen-dir", type=Path, default=DEFAULT_HASH_SCREEN_DIR)
    parser.add_argument("--historical-closures", type=Path, default=DEFAULT_HISTORICAL_CLOSURES)
    parser.add_argument("--historical-holdout-zip", type=Path, default=DEFAULT_HISTORICAL_HOLDOUT_ZIP)
    parser.add_argument("--seed", type=str, default=DEFAULT_SEED)
    parser.add_argument("--ratios", type=_parse_ratios, default=DEFAULT_RATIOS)
    args = parser.parse_args(argv)

    result = build_v3_manifests(
        signoff_path=args.signoff,
        out_dir=args.out_dir,
        v2_manifest_path=args.v2_manifest,
        unlocked_index_path=args.unlocked_index,
        bg_pool_index_path=args.bg_pool_index,
        hash_screen_dir=args.hash_screen_dir,
        historical_closures_path=args.historical_closures,
        historical_holdout_zip=args.historical_holdout_zip,
        seed=args.seed,
        ratios=args.ratios,
    )
    val = result["validation"]
    print(
        f"V3_SPLIT_LOCK_PASSED "
        f"rows={val['total_rows']} "
        f"val_select_nonlab_bs={val['val_select_nonlab_bs']} "
        f"val_select_nonlab_bs_sources={val['val_select_nonlab_bs_sources']} "
        f"val_calib_ood_sources={val['val_calib_ood_sources']} "
        f"bg_pool_overlap_with_val={val['bg_pool_overlap_with_val']} "
        f"new_unseen_holdout_rows={result['new_unseen_holdout_rows']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
