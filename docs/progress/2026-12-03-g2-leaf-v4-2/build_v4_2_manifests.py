"""Build locked G2-Leaf v4.2 Option (c) manifests with strict zero-leakage assertions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
PROGRESS_DIR = Path(__file__).resolve().parent

DEFAULT_V4_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv"
DEFAULT_V4_1_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/manifests/train-val-calib-v4-1.csv"
DEFAULT_HOLDOUT_LOCK = REPO_ROOT / "docs/progress/2026-12-01-g2-leaf-v4-1/holdout-reference-lock-v4-1.json"
DEFAULT_ALLOWLIST = PROGRESS_DIR / "v4-2-clean-allowlist.json"

DEFAULT_OUT_DIR = REPO_ROOT / ".scratch/g2-leaf-v4-2-20261203/manifests"
DEFAULT_TRAIN_VAL_CALIB_OUT = DEFAULT_OUT_DIR / "train-val-calib-v4-2.csv"
DEFAULT_OOS_STRESS_OUT = DEFAULT_OUT_DIR / "oos-stress-inat-spots.csv"
DEFAULT_EVAL_FRESH_OUT = DEFAULT_OUT_DIR / "eval-fresh-v4-2-supp.csv"
DEFAULT_REPORT_OUT = PROGRESS_DIR / "v4-2-option-c-manifest-report.json"

OOS_STRESS_SOURCE = "inat_nontomato_leaf_spots"
EXPECTED_COUNTS = {
    "train": 14658,
    "val_select": 1493,
    "val_calib": 1592,
    "oos_stress": 55,
    "eval_fresh": 342,
    "holdout_lock_items": 3793,
}
EXPECTED_OOS_TAXON_COUNTS = {
    "Septoria apiicola": 28,
    "Pseudoperonospora cubensis": 27,
}
EXPECTED_FRESH_CLASS_COUNTS = {
    "not_tomato_leaf": 240,
    "leaf_mold": 41,
    "bacterial_spot": 16,
    "early_blight": 14,
    "yellow_leaf_curl": 12,
    "late_blight": 8,
    "septoria_leaf_spot": 6,
    "healthy": 4,
    "spider_mites": 1,
}
EXPECTED_FRESH_BS_QA_FLAGS = {
    "clean_zero_stamp": 6,
    "corner_id_stamp": 10,
}

EVAL_FRESH_COLUMNS: tuple[str, ...] = (
    "path",
    "class_id",
    "group",
    "sha256",
    "pixel_sha256",
    "split",
    "source",
    "domain",
    "local_path",
    "qa_flag",
    "session_group",
    "license",
    "url",
)


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header: {path}")
        return list(reader.fieldnames), list(reader)


def _write_csv_atomic(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in fieldnames})
    os.replace(tmp, path)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _resolve_repo_path(raw: str, root: Path = REPO_ROOT) -> tuple[Path, str]:
    cleaned = raw.strip().replace("\\", "/")
    candidate = Path(cleaned)
    abs_path = candidate if candidate.is_absolute() else (root / candidate)
    abs_path = abs_path.resolve()
    try:
        rel_posix = abs_path.relative_to(root.resolve()).as_posix()
    except ValueError:
        rel_posix = abs_path.as_posix()
    return abs_path, rel_posix


def _row_shas(rows: Iterable[Mapping[str, Any]], keys: Sequence[str] = ("sha256", "original_sha256", "normalized_sha256")) -> set[str]:
    shas: set[str] = set()
    for row in rows:
        for key in keys:
            val = str(row.get(key) or "").strip().lower()
            if len(val) == 64:
                shas.add(val)
    return shas


def _load_holdout_lock(path: Path) -> tuple[int, set[str], set[str]]:
    lock = json.loads(path.read_text(encoding="utf-8"))
    items = lock.get("items", [])
    if len(items) != EXPECTED_COUNTS["holdout_lock_items"]:
        raise AssertionError(f"Expected {EXPECTED_COUNTS['holdout_lock_items']} holdout items, got {len(items)}")
    holdout_shas = _row_shas(items, keys=("byte_sha256", "original_sha256"))
    holdout_pixel_shas = _row_shas(items, keys=("pixel_sha256",))
    return len(items), holdout_shas, holdout_pixel_shas


def _load_allowlist_items(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("items"), list):
        return raw, [dict(item) for item in raw["items"]]
    raise ValueError(f"Unrecognized allowlist JSON structure in {path}")


def _build_eval_fresh_rows(allowlist_items: Sequence[Mapping[str, Any]], root: Path = REPO_ROOT) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen_shas: set[str] = set()
    for idx, item in enumerate(allowlist_items):
        raw_path = str(item.get("local_path") or item.get("path") or "").strip()
        if not raw_path:
            raise ValueError(f"Allowlist entry #{idx} missing local_path/path")
        abs_path, rel_posix = _resolve_repo_path(raw_path, root)
        if not abs_path.is_file():
            raise FileNotFoundError(f"Allowlist image missing on disk: {abs_path}")

        disk_sha = _file_sha256(abs_path)
        listed_sha = str(item.get("sha256") or item.get("byte_sha256") or "").strip().lower()
        if listed_sha and listed_sha != disk_sha:
            raise AssertionError(f"SHA-256 mismatch for {rel_posix}: allowlist={listed_sha} vs disk={disk_sha}")
        if disk_sha in seen_shas:
            raise AssertionError(f"Duplicate SHA-256 inside allowlist: {disk_sha} ({rel_posix})")
        seen_shas.add(disk_sha)

        source = str(item.get("source") or item.get("source_slug") or "").strip()
        session_group = str(item.get("session_group") or item.get("group") or source).strip()
        qa_flag = str(item.get("qa_flag") or "clean_zero_stamp").strip()

        rows.append(
            {
                "path": rel_posix,
                "class_id": str(item.get("class_id") or "").strip(),
                "group": session_group,
                "sha256": disk_sha,
                "pixel_sha256": str(item.get("pixel_sha256") or "").strip().lower(),
                "split": "eval_fresh_supp",
                "source": source,
                "domain": str(item.get("domain") or "").strip(),
                "local_path": rel_posix,
                "qa_flag": qa_flag,
                "session_group": session_group,
                "license": str(item.get("license") or "").strip(),
                "url": str(item.get("url") or "").strip(),
            }
        )
    rows.sort(key=lambda r: (r["class_id"], r["source"], r["qa_flag"], r["path"]))
    return rows


def _summarize_rows(rows: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    return {
        "row_count": len(rows),
        "by_class": dict(sorted(Counter(r["class_id"] for r in rows).items())),
        "by_domain": dict(sorted(Counter(r["domain"] for r in rows).items())),
        "by_source": dict(sorted(Counter(r["source"] for r in rows).items())),
    }


def _assert_zero_overlap(name_a: str, shas_a: set[str], name_b: str, shas_b: set[str]) -> bool:
    overlap = shas_a & shas_b
    if overlap:
        sample = sorted(overlap)[:5]
        raise AssertionError(f"Non-zero SHA-256 overlap ({len(overlap)}) between {name_a} and {name_b}: {sample}")
    return True


def build_manifests(
    *,
    v4_manifest: Path = DEFAULT_V4_MANIFEST,
    v4_1_manifest: Path = DEFAULT_V4_1_MANIFEST,
    holdout_lock: Path = DEFAULT_HOLDOUT_LOCK,
    allowlist_path: Path = DEFAULT_ALLOWLIST,
    train_val_calib_out: Path = DEFAULT_TRAIN_VAL_CALIB_OUT,
    oos_stress_out: Path = DEFAULT_OOS_STRESS_OUT,
    eval_fresh_out: Path = DEFAULT_EVAL_FRESH_OUT,
    report_out: Path = DEFAULT_REPORT_OUT,
    root: Path = REPO_ROOT,
) -> dict[str, Any]:
    _, v4_rows = _read_csv(v4_manifest)
    v4_1_cols, v4_1_rows = _read_csv(v4_1_manifest)

    train_rows = [r for r in v4_rows if r["split"] == "train"]
    val_select_rows = [r for r in v4_1_rows if r["split"] == "val_select"]
    v4_1_calib_all = [r for r in v4_1_rows if r["split"] == "val_calib"]
    oos_stress_rows = [r for r in v4_1_calib_all if r["source"] == OOS_STRESS_SOURCE]
    val_calib_rows = [r for r in v4_1_calib_all if r["source"] != OOS_STRESS_SOURCE]

    assert len(train_rows) == EXPECTED_COUNTS["train"], f"train={len(train_rows)}"
    assert len(val_select_rows) == EXPECTED_COUNTS["val_select"], f"val_select={len(val_select_rows)}"
    assert len(val_calib_rows) == EXPECTED_COUNTS["val_calib"], f"val_calib={len(val_calib_rows)}"
    assert len(oos_stress_rows) == EXPECTED_COUNTS["oos_stress"], f"oos_stress={len(oos_stress_rows)}"

    oos_taxon_counts = dict(Counter(r.get("pathogen_taxon", "") for r in oos_stress_rows))
    assert oos_taxon_counts == EXPECTED_OOS_TAXON_COUNTS, f"Unexpected OOS taxon counts: {oos_taxon_counts}"

    allowlist_meta, allowlist_items = _load_allowlist_items(allowlist_path)
    eval_fresh_rows = _build_eval_fresh_rows(allowlist_items, root=root)
    assert len(eval_fresh_rows) == EXPECTED_COUNTS["eval_fresh"] == int(allowlist_meta["total"]), (
        f"eval_fresh={len(eval_fresh_rows)} allowlist_total={allowlist_meta.get('total')}"
    )

    fresh_class_counts = dict(Counter(r["class_id"] for r in eval_fresh_rows))
    assert fresh_class_counts == EXPECTED_FRESH_CLASS_COUNTS == dict(allowlist_meta["by_class"]), (
        f"Unexpected fresh class counts: {fresh_class_counts}"
    )

    fresh_bs_flags = dict(Counter(r["qa_flag"] for r in eval_fresh_rows if r["class_id"] == "bacterial_spot"))
    assert fresh_bs_flags == EXPECTED_FRESH_BS_QA_FLAGS == dict(allowlist_meta["bacterial_spot_qa_split"]), (
        f"Unexpected BS qa_flag counts: {fresh_bs_flags}"
    )

    holdout_count, holdout_shas, holdout_pixel_shas = _load_holdout_lock(holdout_lock)

    shas_train = _row_shas(train_rows)
    shas_val_select = _row_shas(val_select_rows)
    shas_val_calib = _row_shas(val_calib_rows)
    shas_oos_stress = _row_shas(oos_stress_rows)
    shas_eval_fresh = _row_shas(eval_fresh_rows, keys=("sha256",))
    pixel_shas_eval_fresh = _row_shas(eval_fresh_rows, keys=("pixel_sha256",))
    shas_train_val_calib = shas_train | shas_val_select | shas_val_calib
    shas_all_v4_2 = shas_train_val_calib | shas_oos_stress | shas_eval_fresh

    zero_overlap_proofs = {
        "zero_overlap_train_vs_val_select": _assert_zero_overlap("train", shas_train, "val_select", shas_val_select),
        "zero_overlap_train_vs_val_calib": _assert_zero_overlap("train", shas_train, "val_calib", shas_val_calib),
        "zero_overlap_val_select_vs_val_calib": _assert_zero_overlap(
            "val_select", shas_val_select, "val_calib", shas_val_calib
        ),
        "zero_overlap_train_val_calib_vs_oos_stress": _assert_zero_overlap(
            "train_val_calib", shas_train_val_calib, "oos_stress", shas_oos_stress
        ),
        "zero_overlap_eval_fresh_vs_train_val_calib": _assert_zero_overlap(
            "eval_fresh", shas_eval_fresh, "train_val_calib", shas_train_val_calib
        ),
        "zero_overlap_eval_fresh_vs_oos_stress": _assert_zero_overlap(
            "eval_fresh", shas_eval_fresh, "oos_stress", shas_oos_stress
        ),
        "zero_overlap_all_vs_locked_holdouts": _assert_zero_overlap(
            "all_v4_2_manifests", shas_all_v4_2, "locked_holdouts", holdout_shas
        ),
        "zero_pixel_overlap_eval_fresh_vs_locked_holdouts": _assert_zero_overlap(
            "eval_fresh_pixel", pixel_shas_eval_fresh, "locked_holdouts_pixel", holdout_pixel_shas
        ),
    }

    combined_train_val_calib = [*train_rows, *val_select_rows, *val_calib_rows]
    _write_csv_atomic(train_val_calib_out, v4_1_cols, combined_train_val_calib)
    _write_csv_atomic(oos_stress_out, v4_1_cols, oos_stress_rows)
    _write_csv_atomic(eval_fresh_out, EVAL_FRESH_COLUMNS, eval_fresh_rows)

    def _manifest_meta(path: Path, row_count: int) -> dict[str, Any]:
        return {
            "path": path.resolve().relative_to(root.resolve()).as_posix(),
            "rows": row_count,
            "bytes": path.stat().st_size,
            "sha256": _file_sha256(path),
        }

    report: dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.now(UTC).isoformat(),
        "inputs": {
            "v4_manifest": {
                "path": v4_manifest.resolve().relative_to(root.resolve()).as_posix(),
                "sha256": _file_sha256(v4_manifest),
            },
            "v4_1_manifest": {
                "path": v4_1_manifest.resolve().relative_to(root.resolve()).as_posix(),
                "sha256": _file_sha256(v4_1_manifest),
            },
            "holdout_lock": {
                "path": holdout_lock.resolve().relative_to(root.resolve()).as_posix(),
                "items": holdout_count,
                "sha256": _file_sha256(holdout_lock),
            },
            "clean_allowlist": {
                "path": allowlist_path.resolve().relative_to(root.resolve()).as_posix(),
                "items": len(allowlist_items),
                "sha256": _file_sha256(allowlist_path),
            },
        },
        "manifests": {
            "train_val_calib": {
                **_manifest_meta(train_val_calib_out, len(combined_train_val_calib)),
                "splits": {
                    "train": _summarize_rows(train_rows),
                    "val_select": _summarize_rows(val_select_rows),
                    "val_calib": _summarize_rows(val_calib_rows),
                },
            },
            "oos_stress_inat_spots": {
                **_manifest_meta(oos_stress_out, len(oos_stress_rows)),
                **_summarize_rows(oos_stress_rows),
                "by_pathogen_taxon": dict(sorted(oos_taxon_counts.items())),
            },
            "eval_fresh_v4_2_supp": {
                **_manifest_meta(eval_fresh_out, len(eval_fresh_rows)),
                **_summarize_rows(eval_fresh_rows),
                "by_qa_flag": dict(sorted(Counter(r["qa_flag"] for r in eval_fresh_rows).items())),
                "bacterial_spot_by_qa_flag": dict(sorted(fresh_bs_flags.items())),
            },
        },
        "zero_overlap_proofs": zero_overlap_proofs,
        "all_checks_passed": all(zero_overlap_proofs.values()),
    }
    _write_json_atomic(report_out, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v4-manifest", type=Path, default=DEFAULT_V4_MANIFEST)
    parser.add_argument("--v4-1-manifest", type=Path, default=DEFAULT_V4_1_MANIFEST)
    parser.add_argument("--holdout-lock", type=Path, default=DEFAULT_HOLDOUT_LOCK)
    parser.add_argument("--allowlist", type=Path, default=DEFAULT_ALLOWLIST)
    parser.add_argument("--train-val-calib-out", type=Path, default=DEFAULT_TRAIN_VAL_CALIB_OUT)
    parser.add_argument("--oos-stress-out", type=Path, default=DEFAULT_OOS_STRESS_OUT)
    parser.add_argument("--eval-fresh-out", type=Path, default=DEFAULT_EVAL_FRESH_OUT)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    args = parser.parse_args()

    report = build_manifests(
        v4_manifest=args.v4_manifest,
        v4_1_manifest=args.v4_1_manifest,
        holdout_lock=args.holdout_lock,
        allowlist_path=args.allowlist,
        train_val_calib_out=args.train_val_calib_out,
        oos_stress_out=args.oos_stress_out,
        eval_fresh_out=args.eval_fresh_out,
        report_out=args.report_out,
    )
    for name, info in report["manifests"].items():
        print(f"{name}: rows={info['rows']} sha256={info['sha256']} path={info['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
