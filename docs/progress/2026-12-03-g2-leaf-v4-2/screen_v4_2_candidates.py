"""Automated leakage/duplicate screener, provenance verifier, and Step 4 quota checker for G2-Leaf v4.2."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.g2_leaf_screen import ORIENTATIONS, Fingerprint, fingerprint

PROGRESS_DIR = Path(__file__).resolve().parent
SCRATCH_ROOT = REPO_ROOT / ".scratch/g2-leaf-v4-2-20261203"
DEFAULT_HOLDOUT_LOCK = REPO_ROOT / "docs/progress/2026-12-01-g2-leaf-v4-1/holdout-reference-lock-v4-1.json"
DEFAULT_V4_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv"
DEFAULT_V4_1_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/manifests/train-val-calib-v4-1.csv"
DEFAULT_HASH_SCREEN_CSVS: tuple[Path, ...] = (
    REPO_ROOT / ".scratch/g2-leaf-v4-20261130/hash_screen_v5/images.csv",
    REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/hash_screen_v6/images.csv",
)
DEFAULT_REPORT_JSON = PROGRESS_DIR / "v4-2-source-feasibility-report.json"
DEFAULT_ALLOWLIST_JSON = PROGRESS_DIR / "v4-2-clean-allowlist.json"
DEFAULT_INVENTORY_JSON = PROGRESS_DIR / "scratch-inventory-v4-2.json"

CANDIDATE_CSVS: tuple[tuple[str, Path], ...] = (
    ("ext", PROGRESS_DIR / "candidates-extension-ipm.csv"),
    ("acad", PROGRESS_DIR / "candidates-academic-open.csv"),
    ("rf", PROGRESS_DIR / "candidates-roboflow-wholeleaf.csv"),
)

CLASSES: frozenset[str] = frozenset({
    "bacterial_spot",
    "early_blight",
    "late_blight",
    "leaf_mold",
    "septoria_leaf_spot",
    "spider_mites",
    "yellow_leaf_curl",
    "healthy",
    "not_tomato_leaf",
})
DEV_GE_100_CLASSES: tuple[str, ...] = ("healthy", "not_tomato_leaf", "late_blight", "leaf_mold")
DEV_PRESENCE_CLASSES: tuple[str, ...] = (
    "early_blight",
    "septoria_leaf_spot",
    "spider_mites",
    "yellow_leaf_curl",
)
NON_BS_LOOKALIKE_CLASSES: frozenset[str] = CLASSES - {"bacterial_spot"}

BANNED_SOURCES: frozenset[str] = frozenset({
    "bugwood_p1_bs",
    "plantwild_v2_bs",
    "tlid_v2",
    "lb_sfld_2026",
    "inriaxagrisciencefm",
    "rajesh2058k",
    "planttom",
    "baspac",
    "tomatoyolo12_crops",
    "ict_designed",
})

CNN_GRU_INFERENCE_PIN = {
    "path": "ai/cnn_gru_inference.py",
    "bytes": 12195,
    "sha256": "812218934cfd8be78e4f0515d1bb298c360e7a0f65b214c3222ac23fb3ad8d8c",
}

DHASH_HARD_BLOCK = 6
DHASH_REVIEW_FLAG = 10
MIN_RESOLUTION = 128
DEV_MIN_SOURCES = 3
DEV_MIN_BS_PER_SOURCE = 20
DEV_MIN_CLASS_COUNT = 100
TRAIN_BS_MIN_DRAWS = 94
ALLOWED_FIELD_DOMAINS: frozenset[str] = frozenset({"field", "greenhouse"})

_INAT_OBS_RE = re.compile(r"inat[:_]obs[_:]?(\d+)", re.IGNORECASE)
_INAT_URL_RE = re.compile(r"/observations/(\d+)(?!\d)")
_UCIPM_GALLERY_RE = re.compile(r"(?<![A-Za-z0-9])(D-[A-Z0-9]+-[A-Z0-9]+-[A-Z0-9]+)(?![A-Za-z0-9])", re.IGNORECASE)


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _resolve_path(raw: str, root: Path) -> Path:
    path = Path(raw.replace("\\", "/"))
    return path if path.is_absolute() else root / path


def verify_immutable_pins(lock: Mapping[str, Any], root: Path = REPO_ROOT) -> dict[str, Any]:
    """Verify all 4 immutable pins match their locked byte sizes and SHA-256 digests."""
    pins_spec: dict[str, Mapping[str, Any]] = {
        "cnn_gru_inference": CNN_GRU_INFERENCE_PIN,
        **lock.get("immutable_pins", {}),
    }
    results: dict[str, Any] = {}
    all_ok = True
    for name, spec in pins_spec.items():
        path = _resolve_path(str(spec["path"]), root)
        if not path.is_file():
            results[name] = {"path": str(spec["path"]), "ok": False, "error": "missing"}
            all_ok = False
            continue
        actual_bytes = path.stat().st_size
        actual_sha = _file_sha256(path)
        ok = actual_bytes == int(spec["bytes"]) and actual_sha == str(spec["sha256"])
        if not ok:
            all_ok = False
        results[name] = {
            "path": str(spec["path"]),
            "expected_bytes": int(spec["bytes"]),
            "actual_bytes": actual_bytes,
            "expected_sha256": str(spec["sha256"]),
            "actual_sha256": actual_sha,
            "ok": ok,
        }
    return {"all_ok": all_ok, "pins": results}


def load_manifest_shas(manifest_paths: Sequence[Path]) -> tuple[dict[str, dict[str, str]], dict[str, int]]:
    """Load byte/original/normalized SHA-256 index from v4 and v4.1 manifests."""
    sha_map: dict[str, dict[str, str]] = {}
    row_counts: dict[str, int] = {}
    for path in manifest_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required manifest missing: {path}")
        count = 0
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                count += 1
                info = {
                    "manifest": path.name,
                    "split": (row.get("split") or "").strip(),
                    "source": (row.get("source") or "").strip(),
                    "class_id": (row.get("class_id") or "").strip(),
                }
                for col in ("sha256", "original_sha256", "normalized_sha256"):
                    val = (row.get(col) or "").strip().lower()
                    if len(val) == 64 and val not in sha_map:
                        sha_map[val] = info
        row_counts[path.name] = count
    return sha_map, row_counts


class _DHashIndex:
    """Exact 11-block pigeonhole index for 128-bit dHash Hamming distance <= 10."""

    def __init__(self) -> None:
        self._items: list[tuple[int, Any]] = []
        self._buckets: dict[tuple[int, int], list[int]] = defaultdict(list)

    def __len__(self) -> int:
        return len(self._items)

    def add(self, dhash: int, meta: Any) -> None:
        idx = len(self._items)
        self._items.append((dhash, meta))
        for offset in range(0, 121, 11):
            self._buckets[(offset, (dhash >> offset) & 0x7FF)].append(idx)

    def best_match(self, query_hashes: Sequence[int], max_dist: int = DHASH_REVIEW_FLAG) -> tuple[int, str, Any] | None:
        best_dist = max_dist + 1
        best_orient = ""
        best_meta: Any = None
        for (orient, _), qh in zip(ORIENTATIONS, query_hashes, strict=True):
            seen: set[int] = set()
            for offset in range(0, 121, 11):
                for idx in self._buckets.get((offset, (qh >> offset) & 0x7FF), ()):
                    if idx in seen:
                        continue
                    seen.add(idx)
                    ref_hash, meta = self._items[idx]
                    dist = (qh ^ ref_hash).bit_count()
                    if dist < best_dist:
                        best_dist = dist
                        best_orient = orient
                        best_meta = meta
                        if best_dist == 0:
                            return (0, best_orient, best_meta)
        return (best_dist, best_orient, best_meta) if best_dist <= max_dist else None


def load_manifest_reference(
    manifest_paths: Sequence[Path],
    hash_screen_csvs: Sequence[Path] = (),
    *,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Load byte/pixel/dHash128, obs_id, session_group, and gallery indexes from v4/v4.1."""
    byte_shas: dict[str, dict[str, str]] = {}
    pixel_shas: dict[str, dict[str, str]] = {}
    dhash_index = _DHashIndex()
    obs_ids: dict[str, dict[str, str]] = {}
    session_groups: dict[str, dict[str, str]] = {}
    gallery_ids: dict[str, dict[str, str]] = {}
    sources: set[str] = set()
    row_counts: dict[str, int] = {}
    covered_byte_shas: set[str] = set()
    hash_screen_dhashes = 0

    for hs_path in hash_screen_csvs:
        if not hs_path.is_file():
            continue
        with hs_path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                info = {
                    "manifest": hs_path.parent.name,
                    "split": (row.get("split") or row.get("corpus") or "").strip(),
                    "source": (row.get("source") or "").strip(),
                    "class_id": (row.get("class_id") or "").strip(),
                }
                px = (row.get("pixel_sha256") or "").strip().lower()
                if len(px) == 64 and px not in pixel_shas:
                    pixel_shas[px] = info
                dh_hex = (row.get("dhash128") or "").strip()
                if dh_hex:
                    dhash_index.add(int(dh_hex, 16), info)
                    hash_screen_dhashes += 1
                    for col in ("byte_sha256", "expected_sha256", "original_sha256"):
                        val = (row.get(col) or "").strip().lower()
                        if len(val) == 64:
                            covered_byte_shas.add(val)

    on_disk_hashed = 0
    for path in manifest_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required manifest missing: {path}")
        count = 0
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                count += 1
                src = (row.get("source") or "").strip()
                if src:
                    sources.add(src)
                info = {
                    "manifest": path.name,
                    "split": (row.get("split") or "").strip(),
                    "source": src,
                    "class_id": (row.get("class_id") or "").strip(),
                }
                row_sha = ""
                for col in ("sha256", "original_sha256", "normalized_sha256"):
                    val = (row.get(col) or "").strip().lower()
                    if len(val) == 64:
                        if not row_sha:
                            row_sha = val
                        if val not in byte_shas:
                            byte_shas[val] = info
                oid = (row.get("obs_id") or "").strip()
                if oid and oid not in obs_ids:
                    obs_ids[oid] = info
                for col in ("session_group", "group", "split_block"):
                    val = (row.get(col) or "").strip()
                    if not val:
                        continue
                    if val not in session_groups:
                        session_groups[val] = info
                    for m in _INAT_OBS_RE.finditer(val):
                        obs_ids.setdefault(m.group(1), info)
                for col in ("path", "local_path", "source_file"):
                    val = (row.get(col) or "").strip()
                    if val:
                        for m in _UCIPM_GALLERY_RE.finditer(val):
                            gallery_ids.setdefault(m.group(1).upper(), info)
                # Fingerprint on-disk manifest rows not already covered by hash_screen CSVs.
                if row_sha not in covered_byte_shas:
                    raw_lp = (row.get("local_path") or row.get("path") or "").strip()
                    if raw_lp:
                        fpath = _resolve_path(raw_lp, root)
                        if fpath.is_file():
                            try:
                                fp = fingerprint(fpath.read_bytes())
                            except (OSError, ValueError):
                                fp = None
                            if fp is not None:
                                pixel_shas.setdefault(fp.pixel_sha256, info)
                                dhash_index.add(fp.hashes[0], info)
                                covered_byte_shas.add(fp.byte_sha256)
                                if row_sha:
                                    covered_byte_shas.add(row_sha)
                                on_disk_hashed += 1
        row_counts[path.name] = count

    return {
        "byte_shas": byte_shas,
        "pixel_shas": pixel_shas,
        "dhash_index": dhash_index,
        "obs_ids": obs_ids,
        "session_groups": session_groups,
        "gallery_ids": gallery_ids,
        "sources": sources,
        "row_counts": row_counts,
        "hash_screen_dhashes": hash_screen_dhashes,
        "on_disk_hashed": on_disk_hashed,
    }


def _check_hard_blocks(row: Mapping[str, str], hard_blocks: Mapping[str, Any]) -> str | None:
    src = row.get("source_slug", "").strip().lower()
    if src in BANNED_SOURCES:
        return f"banned_source:{src}"
    blob = " ".join(
        row.get(k, "") for k in ("source_slug", "local_path", "url", "session_group", "notes")
    ).lower()
    fname = Path(row.get("local_path", "").replace("\\", "/")).name.lower()

    if "eppo" in blob:
        for eid in hard_blocks.get("eppo_ids", ()):
            if re.search(rf"(?<!\d){re.escape(str(eid).strip())}(?!\d)", blob):
                return f"hard_block_eppo_id:{eid}"
    if "digigreen" in blob:
        dg_files = {str(x).strip().lower() for x in hard_blocks.get("digigreen_files", ())}
        if fname in dg_files or any(f in blob for f in dg_files):
            return f"hard_block_digigreen_file:{fname}"
    if "inat" in blob or "inaturalist" in blob:
        for oid in hard_blocks.get("inat_obs_ids", ()):
            if re.search(rf"(?<!\d){re.escape(str(oid).strip())}(?!\d)", blob):
                return f"hard_block_inat_obs_id:{oid}"
    return None


SHEET_ALIASES: dict[tuple[str, str], tuple[str, ...]] = {
    ("ext", "bugwood_ipm"): ("ext_bugwood_",),
    ("ext", "uc_ipm"): ("ext_ucipm_",),
    ("ext", "uf_ifas_edis"): ("ext_uni_galleries_",),
    ("ext", "us_ext_diag_galleries"): ("ext_uni_galleries_", "ext_uni_wave2_"),
    ("ext", "agmmu_v1_lookalikes"): ("ext_agmmu_look_",),
}


def _has_contact_sheet(scout_prefix: str, source_slug: str, sheet_stems: Sequence[str]) -> bool:
    slug_l = source_slug.strip().lower()
    pref_l = scout_prefix.strip().lower()
    if not slug_l:
        return False
    expected = f"{pref_l}_{slug_l}"
    if any(s == expected or s.startswith((expected + "_", expected + "-")) for s in sheet_stems):
        return True
    aliases = SHEET_ALIASES.get((pref_l, slug_l), ())
    return bool(aliases) and any(s.startswith(aliases) for s in sheet_stems)


def evaluate_step4_quotas(accepted_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute Astra High Step 4 Quota Feasibility and proposed disjoint train-vs-dev source split."""
    by_source: dict[str, dict[str, Any]] = {}
    class_totals: Counter[str] = Counter()

    for row in accepted_rows:
        src = str(row["source_slug"])
        cls = str(row["class_id"])
        dom = str(row.get("domain", "")).strip().lower()
        class_totals[cls] += 1
        entry = by_source.setdefault(
            src,
            {
                "scout": row["scout"],
                "total": 0,
                "bacterial_spot": 0,
                "field_bacterial_spot": 0,
                "non_bs_lookalikes": 0,
                "classes": Counter(),
                "domains": Counter(),
                "sessions": set(),
            },
        )
        entry["total"] += 1
        entry["classes"][cls] += 1
        entry["domains"][dom or "unknown"] += 1
        entry["sessions"].add(str(row.get("session_group", "")))
        if cls == "bacterial_spot":
            entry["bacterial_spot"] += 1
            if dom in ALLOWED_FIELD_DOMAINS:
                entry["field_bacterial_spot"] += 1
        elif cls in NON_BS_LOOKALIKE_CLASSES:
            entry["non_bs_lookalikes"] += 1

    # Qualifying dev sources: each >= 20 clean confirmed BS AND >= 1 non-BS lookalike.
    qualifying_dev_sources = sorted(
        [
            src
            for src, info in by_source.items()
            if info["bacterial_spot"] >= DEV_MIN_BS_PER_SOURCE and info["non_bs_lookalikes"] >= 1
        ],
        key=lambda s: (by_source[s]["bacterial_spot"], s),
    )
    bs_only_ge20_sources = sorted(
        [
            src
            for src, info in by_source.items()
            if info["bacterial_spot"] >= DEV_MIN_BS_PER_SOURCE and info["non_bs_lookalikes"] == 0
        ],
        key=lambda s: (by_source[s]["bacterial_spot"], s),
    )

    # Pick the 3 smallest qualifying dev sources to preserve maximum disjoint BS for treatment train arm.
    proposed_dev_sources = qualifying_dev_sources[:DEV_MIN_SOURCES]
    dev_set = set(proposed_dev_sources)
    proposed_train_bs_sources = sorted(
        [src for src, info in by_source.items() if src not in dev_set and info["field_bacterial_spot"] > 0]
    )
    train_bs_set = set(proposed_train_bs_sources)
    train_bs_disjoint_count = sum(by_source[src]["field_bacterial_spot"] for src in proposed_train_bs_sources)

    # Compute dev quotas strictly over dev-eligible sources (excluding proposed_train_bs_sources).
    dev_class_totals: Counter[str] = Counter()
    for src, info in by_source.items():
        if src not in train_bs_set:
            dev_class_totals.update(info["classes"])

    dev_ge100_gaps = {
        cls: max(0, DEV_MIN_CLASS_COUNT - dev_class_totals[cls]) for cls in DEV_GE_100_CLASSES
    }
    dev_presence_missing = [cls for cls in DEV_PRESENCE_CLASSES if dev_class_totals[cls] == 0]
    dev_source_gap = max(0, DEV_MIN_SOURCES - len(qualifying_dev_sources))
    train_bs_gap = max(0, TRAIN_BS_MIN_DRAWS - train_bs_disjoint_count)

    quota_met = (
        dev_source_gap == 0
        and all(gap == 0 for gap in dev_ge100_gaps.values())
        and len(dev_presence_missing) == 0
        and train_bs_gap == 0
    )

    per_source_out = {
        src: {
            "scout": info["scout"],
            "total": info["total"],
            "bacterial_spot": info["bacterial_spot"],
            "field_bacterial_spot": info["field_bacterial_spot"],
            "non_bs_lookalikes": info["non_bs_lookalikes"],
            "unique_sessions": len(info["sessions"]),
            "classes": dict(sorted(info["classes"].items())),
            "domains": dict(sorted(info["domains"].items())),
            "qualifies_for_dev_source": src in qualifying_dev_sources,
        }
        for src, info in sorted(by_source.items())
    }

    return {
        "verdict": "QUOTA_MET" if quota_met else "QUOTA_SHORTAGE",
        "overall_clean_total": len(accepted_rows),
        "class_totals": {cls: class_totals[cls] for cls in sorted(CLASSES)},
        "dev_slice": {
            "qualifying_sources_ge20_bs_and_lookalikes": qualifying_dev_sources,
            "bs_only_sources_ge20_without_lookalikes": bs_only_ge20_sources,
            "required_sources": DEV_MIN_SOURCES,
            "source_gap": dev_source_gap,
            "ge100_class_gaps": dev_ge100_gaps,
            "presence_classes_counts": {cls: dev_class_totals[cls] for cls in DEV_PRESENCE_CLASSES},
            "presence_classes_missing": dev_presence_missing,
        },
        "train_bs_arm": {
            "required_disjoint_field_bs": TRAIN_BS_MIN_DRAWS,
            "proposed_dev_sources": proposed_dev_sources,
            "proposed_train_bs_sources": proposed_train_bs_sources,
            "disjoint_train_field_bs_count": train_bs_disjoint_count,
            "train_bs_gap": train_bs_gap,
        },
        "per_source": per_source_out,
    }


def verify_and_update_scratch_inventory(
    scratch_root: Path,
    inventory_path: Path,
    *,
    write_inventory: bool,
) -> dict[str, Any]:
    """Verify DISPOSABLE tmp_* dirs are empty/absent and inventory kept files (skipping reparse points)."""
    tmp_leftovers: list[str] = []
    entries: list[dict[str, Any]] = []
    skipped_reparse: list[str] = []

    if scratch_root.exists():
        for dirpath, dirnames, filenames in os.walk(scratch_root, followlinks=False):
            cur = Path(dirpath)
            # Prune symlink/junction directories to respect reparse-point rules.
            kept_dirs: list[str] = []
            for dname in dirnames:
                dpath = cur / dname
                if dpath.is_symlink() or dpath.is_junction():
                    skipped_reparse.append(dpath.relative_to(scratch_root).as_posix())
                else:
                    kept_dirs.append(dname)
            dirnames[:] = sorted(kept_dirs)

            for fname in sorted(filenames):
                fpath = cur / fname
                if fpath.is_symlink():
                    skipped_reparse.append(fpath.relative_to(scratch_root).as_posix())
                    continue
                rel = fpath.relative_to(scratch_root).as_posix()
                top = rel.split("/", 1)[0]
                if top.startswith("tmp_"):
                    label = "DISPOSABLE"
                    reason = "Leftover temporary file under DISPOSABLE tmp_* directory"
                    tmp_leftovers.append(rel)
                elif top == "accepted":
                    label = "KEEP_REUSE"
                    reason = "Visually verified v4.2 candidate image"
                elif top == "sheets":
                    label = "KEEP_EVIDENCE"
                    reason = "Visual QA contact sheet evidence"
                else:
                    label = "REVIEW_REQUIRED"
                    reason = "Unclassified file in scratch root"

                st = fpath.stat()
                entries.append({
                    "path": f".scratch/{scratch_root.name}/{rel}",
                    "label": label,
                    "reason": reason,
                    "size_bytes": st.st_size,
                    "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=UTC).isoformat(),
                    "sha256": _file_sha256(fpath),
                })

    if write_inventory and inventory_path.is_file():
        inv = json.loads(inventory_path.read_text(encoding="utf-8"))
        inv["updated_at"] = datetime.now(tz=UTC).isoformat()
        inv["entries"] = entries
        inv["summary"] = {
            "total_files": len(entries),
            "by_label": dict(Counter(e["label"] for e in entries)),
            "tmp_leftovers_count": len(tmp_leftovers),
            "skipped_reparse_points": skipped_reparse,
        }
        _write_json_atomic(inventory_path, inv)

    return {
        "scratch_root": scratch_root.as_posix(),
        "tmp_dirs_clean": len(tmp_leftovers) == 0,
        "tmp_leftovers": tmp_leftovers,
        "total_kept_files": len(entries),
        "by_label": dict(Counter(e["label"] for e in entries)),
        "skipped_reparse_points": skipped_reparse,
    }


def _extract_candidate_obs_ids(row: Mapping[str, str]) -> list[str]:
    obs: list[str] = []
    if explicit := row.get("obs_id", "").strip():
        obs.append(explicit)
    for col in ("session_group", "local_path"):
        for m in _INAT_OBS_RE.finditer(row.get(col, "")):
            if m.group(1) not in obs:
                obs.append(m.group(1))
    for m in _INAT_URL_RE.finditer(row.get("url", "")):
        if m.group(1) not in obs:
            obs.append(m.group(1))
    return obs


def _extract_candidate_gallery_ids(row: Mapping[str, str]) -> list[str]:
    gids: list[str] = []
    for col in ("local_path", "url"):
        for m in _UCIPM_GALLERY_RE.finditer(row.get(col, "")):
            gid = m.group(1).upper()
            if gid not in gids:
                gids.append(gid)
    return gids


def build_clean_allowlist(
    accepted_rows: Sequence[Mapping[str, Any]],
    *,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Build explicit reviewed allowlist strictly from passing candidate rows verified on disk."""
    items: list[dict[str, Any]] = []
    root_resolved = root.resolve()
    by_class: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    bs_qa_split: Counter[str] = Counter({"clean_zero_stamp": 0, "corner_id_stamp": 0})

    for row in accepted_rows:
        src = str(row["source_slug"])
        cls = str(row["class_id"])
        raw_lp = str(row["local_path"]).replace("\\", "/")
        fpath = _resolve_path(raw_lp, root)
        if not fpath.is_file():
            raise RuntimeError(f"Accepted allowlist file missing on disk: {raw_lp}")
        actual_sha = _file_sha256(fpath)
        expected_sha = str(row["byte_sha256"]).strip().lower()
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {raw_lp}: expected {expected_sha}, got {actual_sha}")

        resolved = fpath.resolve()
        rel_path = resolved.relative_to(root_resolved).as_posix() if resolved.is_relative_to(root_resolved) else resolved.as_posix()

        if cls == "bacterial_spot":
            qa_flag = "corner_id_stamp" if src == "bugwood_ipm" else "clean_zero_stamp"
            bs_qa_split[qa_flag] += 1
        else:
            qa_flag = "clean"

        by_class[cls] += 1
        by_source[src] += 1
        items.append({
            "source_slug": src,
            "class_id": cls,
            "domain": str(row.get("domain", "")),
            "local_path": rel_path,
            "byte_sha256": actual_sha,
            "pixel_sha256": str(row["pixel_sha256"]),
            "session_group": str(row["session_group"]),
            "license": str(row["license"]),
            "url": str(row["url"]),
            "qa_flag": qa_flag,
        })

    return {
        "schema_version": 1,
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "total": len(items),
        "bacterial_spot_qa_split": {
            "clean_zero_stamp": bs_qa_split["clean_zero_stamp"],
            "corner_id_stamp": bs_qa_split["corner_id_stamp"],
        },
        "by_class": dict(sorted(by_class.items())),
        "by_source": dict(sorted(by_source.items())),
        "items": items,
    }


def screen_candidates(
    *,
    holdout_lock_path: Path = DEFAULT_HOLDOUT_LOCK,
    manifest_paths: Sequence[Path] = (DEFAULT_V4_MANIFEST, DEFAULT_V4_1_MANIFEST),
    hash_screen_csvs: Sequence[Path] = DEFAULT_HASH_SCREEN_CSVS,
    candidate_csvs: Sequence[tuple[str, Path]] = CANDIDATE_CSVS,
    scratch_root: Path = SCRATCH_ROOT,
    inventory_path: Path = DEFAULT_INVENTORY_JSON,
    root: Path = REPO_ROOT,
    allow_missing_csv: bool = False,
    update_inventory: bool = False,
) -> dict[str, Any]:
    """Run full v4.2 screening pipeline across all 3 candidate CSVs."""
    lock = json.loads(holdout_lock_path.read_text(encoding="utf-8"))
    pins_check = verify_immutable_pins(lock, root=root)
    if not pins_check["all_ok"]:
        raise RuntimeError(f"Immutable pin check failed: {pins_check}")

    holdout_items: list[dict[str, Any]] = lock["items"]
    hard_blocks: dict[str, Any] = lock.get("hard_blocks", {})
    holdout_byte_shas: dict[str, dict[str, str]] = {}
    holdout_pixel_shas: dict[str, dict[str, str]] = {}
    holdout_dhash_index = _DHashIndex()
    for it in holdout_items:
        meta = {"id": str(it["id"]), "corpus": str(it["corpus"]), "class_id": str(it.get("class_id", ""))}
        for k in ("byte_sha256", "original_sha256"):
            v = str(it.get(k, "")).strip().lower()
            if len(v) == 64:
                holdout_byte_shas[v] = meta
        px = str(it.get("pixel_sha256", "")).strip().lower()
        if len(px) == 64:
            holdout_pixel_shas[px] = meta
        dh_hex = str(it.get("dhash128", "")).strip()
        if dh_hex:
            holdout_dhash_index.add(int(dh_hex, 16), meta)

    manifest_ref = load_manifest_reference(manifest_paths, hash_screen_csvs, root=root)
    manifest_shas: dict[str, dict[str, str]] = manifest_ref["byte_shas"]
    manifest_pixel_shas: dict[str, dict[str, str]] = manifest_ref["pixel_shas"]
    manifest_dhash_index: _DHashIndex = manifest_ref["dhash_index"]
    manifest_obs_ids: dict[str, dict[str, str]] = manifest_ref["obs_ids"]
    manifest_session_groups: dict[str, dict[str, str]] = manifest_ref["session_groups"]
    manifest_gallery_ids: dict[str, dict[str, str]] = manifest_ref["gallery_ids"]
    manifest_sources: set[str] = manifest_ref["sources"]
    manifest_row_counts: dict[str, int] = manifest_ref["row_counts"]

    sheets_dir = scratch_root / "sheets"
    sheet_stems = sorted(p.stem.lower() for p in sheets_dir.glob("*.png")) if sheets_dir.is_dir() else []

    csv_status: dict[str, Any] = {}
    raw_rows: list[tuple[str, int, dict[str, str]]] = []
    for scout_prefix, csv_path in candidate_csvs:
        if not csv_path.is_file():
            if not allow_missing_csv:
                raise FileNotFoundError(f"Candidate CSV missing: {csv_path}")
            csv_status[scout_prefix] = {"path": csv_path.as_posix(), "exists": False, "rows": 0}
            continue
        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = [{k: "" if v is None else str(v).strip() for k, v in r.items()} for r in csv.DictReader(stream)]
        csv_status[scout_prefix] = {"path": csv_path.as_posix(), "exists": True, "rows": len(rows)}
        for idx, r in enumerate(rows, start=1):
            raw_rows.append((scout_prefix, idx, r))

    accepted_clean: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    review_flags: list[dict[str, Any]] = []
    holdout_tainted_sessions: dict[tuple[str, str], str] = {}

    seen_byte_shas: dict[str, str] = {}
    seen_pixel_shas: dict[str, str] = {}
    seen_dhash_index = _DHashIndex()

    for scout_prefix, row_num, row in raw_rows:
        src = row.get("source_slug", "")
        cls = row.get("class_id", "")
        sess = row.get("session_group", "")
        local_rel = row.get("local_path", "").replace("\\", "/")
        cand_id = f"{scout_prefix}:{row_num}:{src}:{Path(local_rel).name}"
        reasons: list[str] = []
        flags: list[str] = []

        # 1. Metadata, QA, hard-blocks, and v4.1 obs_id/session/gallery overlap checks
        if row.get("qa_verdict", "").upper() != "ACCEPT":
            reasons.append(f"qa_verdict_not_accept:{row.get('qa_verdict', '')}")
        if cls not in CLASSES:
            reasons.append(f"invalid_class_id:{cls}")
        for req_field in ("source_slug", "license", "url", "session_group", "local_path"):
            if not row.get(req_field):
                reasons.append(f"missing_{req_field}")
        hb = _check_hard_blocks(row, hard_blocks)
        if hb:
            reasons.append(hb)
        if src and not _has_contact_sheet(scout_prefix, src, sheet_stems):
            reasons.append(f"missing_contact_sheet:{scout_prefix}_{src}")

        for oid in _extract_candidate_obs_ids(row):
            if oid in manifest_obs_ids:
                ohit = manifest_obs_ids[oid]
                reasons.append(f"v4_1_obs_id_overlap:{oid}:{ohit['split']}:{ohit['source']}")
                break
        if sess and sess in manifest_session_groups:
            shit = manifest_session_groups[sess]
            reasons.append(f"v4_1_session_overlap:{sess}:{shit['split']}:{shit['source']}")
        gallery_blocked = False
        for gid in _extract_candidate_gallery_ids(row):
            if gid in manifest_gallery_ids:
                ghit = manifest_gallery_ids[gid]
                reasons.append(f"v4_1_gallery_overlap:{gid}:{ghit['split']}:{ghit['source']}")
                gallery_blocked = True
                break
        if (
            not gallery_blocked
            and src.lower() == "uc_ipm"
            and sess.lower() == "ucipm_ylcv_fo"
            and "ucipm_tylcv_field" in manifest_sources
        ):
            reasons.append("v4_1_gallery_overlap:ucipm_ylcv_fo:val_select:ucipm_tylcv_field")

        # 2. File decode, resolution, and hash checks
        fpath = _resolve_path(local_rel, root) if local_rel else None
        fp: Fingerprint | None = None
        if fpath is None or not fpath.is_file():
            reasons.append("file_missing")
        else:
            try:
                data = fpath.read_bytes()
                fp = fingerprint(data)
            except (OSError, ValueError) as exc:
                reasons.append(f"decode_error:{exc}")

        if fp is not None:
            if min(fp.width, fp.height) < MIN_RESOLUTION:
                reasons.append(f"low_resolution:{fp.width}x{fp.height}")

            # Locked holdout checks (exact byte, exact pixel, 8-orientation dHash128)
            if fp.byte_sha256 in holdout_byte_shas:
                hit = holdout_byte_shas[fp.byte_sha256]
                reasons.append(f"holdout_byte_dup:{hit['corpus']}:{hit['id']}")
            if fp.pixel_sha256 in holdout_pixel_shas:
                hit = holdout_pixel_shas[fp.pixel_sha256]
                reasons.append(f"holdout_pixel_dup:{hit['corpus']}:{hit['id']}")
            h_match = holdout_dhash_index.best_match(fp.hashes, DHASH_REVIEW_FLAG)
            if h_match is not None:
                best_h_dist, orient, meta = h_match
                best_h_info = f"{meta['corpus']}:{meta['id']}:{orient}:d{best_h_dist}"
                if best_h_dist <= DHASH_HARD_BLOCK:
                    reasons.append(f"holdout_dhash_le{DHASH_HARD_BLOCK}:{best_h_info}")
                else:
                    flags.append(f"holdout_dhash_review:{best_h_info}")

            # v4/v4.1 manifest & hash_screen checks (exact byte, exact pixel, 8-orientation dHash128)
            if fp.byte_sha256 in manifest_shas:
                mhit = manifest_shas[fp.byte_sha256]
                reasons.append(f"manifest_dup:{mhit['manifest']}:{mhit['split']}:{mhit['source']}")
            if fp.pixel_sha256 in manifest_pixel_shas:
                mphit = manifest_pixel_shas[fp.pixel_sha256]
                reasons.append(f"manifest_pixel_dup:{mphit['manifest']}:{mphit['split']}:{mphit['source']}")
            m_match = manifest_dhash_index.best_match(fp.hashes, DHASH_REVIEW_FLAG)
            if m_match is not None:
                best_m_dist, orient, mmeta = m_match
                best_m_info = f"{mmeta['manifest']}:{mmeta['split']}:{mmeta['source']}:{orient}:d{best_m_dist}"
                if best_m_dist <= DHASH_HARD_BLOCK:
                    reasons.append(f"manifest_dhash_le{DHASH_HARD_BLOCK}:{best_m_info}")
                else:
                    flags.append(f"manifest_dhash_review:{best_m_info}")

            # Within-batch cross-source & within-source duplicate checks
            if fp.byte_sha256 in seen_byte_shas:
                reasons.append(f"within_batch_byte_dup:{seen_byte_shas[fp.byte_sha256]}")
            elif fp.pixel_sha256 in seen_pixel_shas:
                reasons.append(f"within_batch_pixel_dup:{seen_pixel_shas[fp.pixel_sha256]}")
            else:
                b_match = seen_dhash_index.best_match(fp.hashes, DHASH_REVIEW_FLAG)
                if b_match is not None:
                    best_b_dist, orient, prev_id = b_match
                    best_b_other = f"{prev_id}:{orient}:d{best_b_dist}"
                    if best_b_dist <= DHASH_HARD_BLOCK:
                        reasons.append(f"within_batch_dhash_le{DHASH_HARD_BLOCK}:{best_b_other}")
                    else:
                        flags.append(f"within_batch_dhash_review:{best_b_other}")

        if sess and any(r.startswith(("holdout_", "hard_block_")) for r in reasons):
            holdout_tainted_sessions.setdefault((src, sess), cand_id)

        if reasons:
            rejected.append({
                "cand_id": cand_id,
                "scout": scout_prefix,
                "source_slug": src,
                "class_id": cls,
                "local_path": local_rel,
                "reasons": reasons,
            })
            continue

        assert fp is not None
        seen_byte_shas[fp.byte_sha256] = cand_id
        seen_pixel_shas[fp.pixel_sha256] = cand_id
        seen_dhash_index.add(fp.hashes[0], cand_id)

        record = {
            "cand_id": cand_id,
            "scout": scout_prefix,
            **row,
            "width": fp.width,
            "height": fp.height,
            "byte_sha256": fp.byte_sha256,
            "pixel_sha256": fp.pixel_sha256,
            "dhash128": f"{fp.hashes[0]:032x}",
            "review_flags": flags,
        }
        accepted_clean.append(record)
        if flags:
            review_flags.append({"cand_id": cand_id, "local_path": local_rel, "flags": flags})

    # 3. Session-level holdout quarantine: retroactively quarantine any sibling sharing a holdout-tainted session.
    if holdout_tainted_sessions:
        quarantined_ids: set[str] = set()
        kept_accepted: list[dict[str, Any]] = []
        for rec in accepted_clean:
            key = (str(rec["source_slug"]), str(rec.get("session_group", "")))
            if key in holdout_tainted_sessions:
                trigger = holdout_tainted_sessions[key]
                quarantined_ids.add(str(rec["cand_id"]))
                rejected.append({
                    "cand_id": rec["cand_id"],
                    "scout": rec["scout"],
                    "source_slug": rec["source_slug"],
                    "class_id": rec["class_id"],
                    "local_path": str(rec.get("local_path", "")).replace("\\", "/"),
                    "reasons": [f"holdout_session_quarantine:{key[1]}:{trigger}"],
                })
            else:
                kept_accepted.append(rec)
        accepted_clean = kept_accepted
        if quarantined_ids:
            review_flags = [rf for rf in review_flags if rf["cand_id"] not in quarantined_ids]

    quota = evaluate_step4_quotas(accepted_clean)
    scratch_check = verify_and_update_scratch_inventory(
        scratch_root, inventory_path, write_inventory=update_inventory
    )

    return {
        "schema_version": 1,
        "generated_utc": datetime.now(tz=UTC).isoformat(),
        "verdict": quota["verdict"],
        "immutable_pins": pins_check,
        "reference_coverage": {
            "holdout_lock_items": len(holdout_items),
            "holdout_dhashes_loaded": len(holdout_dhash_index),
            "manifest_row_counts": manifest_row_counts,
            "manifest_unique_shas": len(manifest_shas),
            "manifest_pixel_shas_loaded": len(manifest_pixel_shas),
            "manifest_dhashes_loaded": len(manifest_dhash_index),
            "hash_screen_dhashes_loaded": manifest_ref["hash_screen_dhashes"],
            "manifest_on_disk_hashed": manifest_ref["on_disk_hashed"],
            "manifest_obs_ids_loaded": len(manifest_obs_ids),
            "manifest_session_groups_loaded": len(manifest_session_groups),
            "manifest_gallery_ids_loaded": len(manifest_gallery_ids),
            "contact_sheets_found": sheet_stems,
        },
        "candidate_csvs": csv_status,
        "screening_summary": {
            "total_submitted": len(raw_rows),
            "accepted_clean": len(accepted_clean),
            "rejected": len(rejected),
            "review_flagged": len(review_flags),
            "rejection_reason_counts": dict(
                Counter(r.split(":", 1)[0] for item in rejected for r in item["reasons"])
            ),
            "rejected_by_source": dict(
                sorted(Counter(item["source_slug"] for item in rejected).items())
            ),
        },
        "step4_quota": quota,
        "scratch_cleanup": scratch_check,
        "review_flags": review_flags,
        "accepted_records": accepted_clean,
        "rejected_non_bulk": [
            item for item in rejected if item["source_slug"] != "barak_valley_assam_2026"
        ],
        "rejected_sample": rejected[:20],
    }


def _make_pattern_image(path: Path, seed: int, size: tuple[int, int] = (256, 256)) -> None:
    """Create a deterministic textured RGB PNG for self-test (non-flat so dHash is informative)."""
    w, h = size
    pixels = bytearray(w * h * 3)
    for y in range(h):
        for x in range(w):
            i = (y * w + x) * 3
            pixels[i] = ((x * 7 + y * 3 + seed * 37) ^ ((x // 8) * 19 + seed * 11)) & 0xFF
            pixels[i + 1] = ((x * 5 + y * 11 + seed * 53) ^ ((y // 8) * 23)) & 0xFF
            pixels[i + 2] = ((x * 13 + y * 2 + seed * 71) ^ (((x + y) // 16) * 29)) & 0xFF
    Image.frombytes("RGB", size, bytes(pixels)).save(path, format="PNG")


def run_self_test() -> None:
    """Verify real lock/pins/manifests and synthetic duplicate/metadata/quota edge cases."""
    # 1. Real pins + lock + manifests dry run (allow missing CSVs while scouts run)
    dry = screen_candidates(allow_missing_csv=True, update_inventory=False)
    assert dry["immutable_pins"]["all_ok"], "Real immutable pins failed"
    assert dry["reference_coverage"]["holdout_lock_items"] == 3793
    assert dry["reference_coverage"]["manifest_row_counts"]["train-val-calib-v4-1.csv"] == 18731

    # 2. Synthetic edge-case screening
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        scratch = tmp / "scratch"
        (scratch / "sheets").mkdir(parents=True)
        (scratch / "sheets" / "ext_src_a.png").write_bytes(b"png")
        (scratch / "accepted" / "ext").mkdir(parents=True)

        img_ok = scratch / "accepted" / "ext" / "ok.png"
        img_rot = scratch / "accepted" / "ext" / "rot90.png"
        img_small = scratch / "accepted" / "ext" / "small.png"
        _make_pattern_image(img_ok, seed=1)
        Image.open(img_ok).transpose(Image.Transpose.ROTATE_90).save(img_rot, format="PNG")
        _make_pattern_image(img_small, seed=2, size=(64, 64))

        csv_ok = tmp / "ext.csv"
        csv_empty = tmp / "empty.csv"
        header = (
            "source_slug,class_id,domain,local_path,url,license,attribution,"
            "session_group,photographer_or_org,qa_verdict,notes\n"
        )
        csv_empty.write_text(header, encoding="utf-8")
        with csv_ok.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header.strip().split(","))
            w.writerow(["src_a", "bacterial_spot", "field", img_ok.as_posix(), "https://ex/1", "CC-BY", "A", "s1", "Org", "ACCEPT", ""])
            w.writerow(["src_a", "bacterial_spot", "field", img_rot.as_posix(), "https://ex/2", "CC-BY", "A", "s1", "Org", "ACCEPT", ""])
            w.writerow(["src_a", "healthy", "field", img_small.as_posix(), "https://ex/3", "CC-BY", "A", "s1", "Org", "ACCEPT", ""])
            w.writerow(["src_missing_sheet", "healthy", "field", img_ok.as_posix(), "https://ex/4", "CC-BY", "A", "s2", "Org", "ACCEPT", ""])

        res = screen_candidates(
            candidate_csvs=(("ext", csv_ok), ("acad", csv_empty)),
            scratch_root=scratch,
            inventory_path=tmp / "inv.json",
            update_inventory=False,
        )
        assert res["screening_summary"]["accepted_clean"] == 1
        assert res["screening_summary"]["rejected"] == 3
        rej_reasons = res["screening_summary"]["rejection_reason_counts"]
        assert rej_reasons.get("within_batch_dhash_le6", 0) == 1
        assert rej_reasons.get("low_resolution", 0) == 1
        assert rej_reasons.get("missing_contact_sheet", 0) == 1

    # 3. Synthetic quota checks (QUOTA_SHORTAGE vs QUOTA_MET)
    assert evaluate_step4_quotas([])["verdict"] == "QUOTA_SHORTAGE"
    synth_met: list[dict[str, Any]] = []
    for s_idx in range(3):
        for i in range(20):
            synth_met.append({"scout": "ext", "source_slug": f"dev_{s_idx}", "class_id": "bacterial_spot", "domain": "field", "session_group": f"g{i}"})
        synth_met.append({"scout": "ext", "source_slug": f"dev_{s_idx}", "class_id": "early_blight", "domain": "field", "session_group": "eb"})
    for i in range(94):
        synth_met.append({"scout": "rf", "source_slug": "train_bs_src", "class_id": "bacterial_spot", "domain": "field", "session_group": f"t{i}"})
    for cls in DEV_GE_100_CLASSES:
        for i in range(100):
            synth_met.append({"scout": "acad", "source_slug": "dev_look", "class_id": cls, "domain": "field", "session_group": f"c{i}"})
    for cls in DEV_PRESENCE_CLASSES:
        synth_met.append({"scout": "acad", "source_slug": "dev_look", "class_id": cls, "domain": "field", "session_group": "p1"})
    met_res = evaluate_step4_quotas(synth_met)
    assert met_res["verdict"] == "QUOTA_MET", f"Expected QUOTA_MET, got {met_res}"
    print("SELF_TEST_PASS", json.dumps({
        "pins_ok": dry["immutable_pins"]["all_ok"],
        "holdout_items": dry["reference_coverage"]["holdout_lock_items"],
        "manifest_unique_shas": dry["reference_coverage"]["manifest_unique_shas"],
    }))


def main() -> int:
    parser = argparse.ArgumentParser(description="Screen v4.2 candidate CSVs and check Step 4 quotas.")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-test + real lock dry run.")
    parser.add_argument("--output-json", type=Path, default=DEFAULT_REPORT_JSON)
    parser.add_argument("--allowlist-json", type=Path, default=DEFAULT_ALLOWLIST_JSON)
    parser.add_argument("--allowlist-only", action="store_true", help="Write only the allowlist JSON without overwriting the report.")
    parser.add_argument("--update-inventory", action="store_true")
    parser.add_argument("--allow-missing-csv", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    report = screen_candidates(
        allow_missing_csv=args.allow_missing_csv,
        update_inventory=args.update_inventory,
    )
    allowlist = build_clean_allowlist(report["accepted_records"], root=REPO_ROOT)
    _write_json_atomic(args.allowlist_json, allowlist)
    if not args.allowlist_only:
        report_out = {k: v for k, v in report.items() if k != "accepted_records"}
        _write_json_atomic(args.output_json, report_out)
    print(json.dumps({
        "verdict": report["verdict"],
        "submitted": report["screening_summary"]["total_submitted"],
        "accepted_clean": report["screening_summary"]["accepted_clean"],
        "rejected": report["screening_summary"]["rejected"],
        "review_flagged": report["screening_summary"]["review_flagged"],
        "allowlist_total": allowlist["total"],
        "bacterial_spot_qa_split": allowlist["bacterial_spot_qa_split"],
        "by_class": allowlist["by_class"],
        "tmp_dirs_clean": report["scratch_cleanup"]["tmp_dirs_clean"],
        "allowlist_json": args.allowlist_json.as_posix(),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
