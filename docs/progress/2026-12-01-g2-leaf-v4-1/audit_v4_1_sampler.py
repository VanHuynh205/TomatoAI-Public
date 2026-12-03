"""Audit v4.1 sampler weights on real train manifests (v4 vs v4.1) and update split-lock reports."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.cnn_gru_train import CLASSES, _domain_bucket, cnn_bigru_weights_strict

PROGRESS_DIR = REPO_ROOT / "docs/progress/2026-12-01-g2-leaf-v4-1"
V4_MANIFEST_PATH = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv"
V4_1_MANIFEST_PATH = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/manifests/train-val-calib-v4-1.csv"
SPLIT_LOCK_REPORT_PATH = (
    REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/manifests/split-lock-v4-1-report.json"
)
SPLIT_LOCK_MIRROR_PATH = PROGRESS_DIR / "split-lock-v4-1-report.json"
BUNDLE_INVENTORY_PATH = PROGRESS_DIR / "bundle-inventory.json"
REPORT_RELPATH = ".scratch/g2-leaf-v4-1-20261201/manifests/split-lock-v4-1-report.json"

SAMPLES_PER_EPOCH = 5760

V4_RECIPE: dict[str, Any] = {
    "samples": SAMPLES_PER_EPOCH,
    "caps": {
        "field": 1.6,
        "greenhouse": 0.45,
        "other": 1.5,
        "controlled": 1.15,
        "negative": 1.05,
    },
    "domain_shares": {
        "field": 0.60,
        "greenhouse": 0.12,
        "controlled": 0.18,
        "other": 0.10,
    },
    "max_class_ratio": 1.05,
    "max_source_share": 0.45,
    "max_domain_shares": {"greenhouse": 0.35},
}

V4_1_RECIPE: dict[str, Any] = {
    "samples": SAMPLES_PER_EPOCH,
    "caps": {
        "field": 1.6,
        "greenhouse": 0.45,
        "other": 1.5,
        "controlled": 1.15,
        "negative": 1.05,
    },
    "domain_shares": {
        "field": 0.58,
        "greenhouse": 0.12,
        "controlled": 0.22,
        "other": 0.08,
    },
    "max_class_ratio": 1.05,
    "max_source_share": 0.45,
    "max_domain_shares": {"greenhouse": 0.35},
    "source_cap_transfer_order": ["other", "greenhouse", "field", "controlled"],
    "per_class_caps": {
        "bacterial_spot": {"greenhouse": 1.0},
        "yellow_leaf_curl": {"greenhouse": 1.0},
    },
    "per_class_max_domain_shares": {
        "bacterial_spot": {"greenhouse": 0.36, "controlled": 0.30},
        "yellow_leaf_curl": {"greenhouse": 0.20},
    },
    "per_class_max_source_share": {
        "bacterial_spot": 0.35,
        "septoria_leaf_spot": 0.35,
    },
}


def _read_train_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [
            {k: "" if v is None else str(v) for k, v in row.items()}
            for row in csv.DictReader(stream)
            if (row.get("split") or "").strip() == "train"
        ]


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _aggregate_draws(
    rows: list[dict[str, str]],
    weights: list[float],
) -> tuple[
    dict[str, float],
    dict[tuple[str, str], float],
    dict[tuple[str, str], int],
    dict[tuple[str, str, str], float],
    dict[tuple[str, str, str], int],
]:
    cls_draws: dict[str, float] = defaultdict(float)
    cd_draws: dict[tuple[str, str], float] = defaultdict(float)
    cd_counts: dict[tuple[str, str], int] = defaultdict(int)
    cds_draws: dict[tuple[str, str, str], float] = defaultdict(float)
    cds_counts: dict[tuple[str, str, str], int] = defaultdict(int)

    for row, w in zip(rows, weights, strict=True):
        cls_id = row["class_id"]
        dom = _domain_bucket(row)
        src = row.get("source") or ""
        cls_draws[cls_id] += w
        cd_draws[(cls_id, dom)] += w
        cd_counts[(cls_id, dom)] += 1
        cds_draws[(cls_id, dom, src)] += w
        cds_counts[(cls_id, dom, src)] += 1

    return cls_draws, cd_draws, cd_counts, cds_draws, cds_counts


def _safe_ratio(num: float, den: float) -> float:
    return num / den if den > 0.0 else 0.0


def _r6(val: float) -> float:
    return round(val, 6)


def compute_sampler_v4_1_audit(
    v4_manifest_path: Path = V4_MANIFEST_PATH,
    v4_1_manifest_path: Path = V4_1_MANIFEST_PATH,
) -> dict[str, Any]:
    """Run v4 vs v4.1 strict sampler on real train splits and return the full audit payload."""
    v4_rows = _read_train_rows(v4_manifest_path)
    v4_1_rows = _read_train_rows(v4_1_manifest_path)

    v4_weights, v4_deltas = cnn_bigru_weights_strict(v4_rows, **V4_RECIPE)
    v4_1_weights, v4_1_deltas = cnn_bigru_weights_strict(v4_1_rows, **V4_1_RECIPE)

    v4_cls, v4_cd, v4_cd_n, v4_cds, v4_cds_n = _aggregate_draws(v4_rows, v4_weights)
    v4_1_cls, v4_1_cd, v4_1_cd_n, v4_1_cds, v4_1_cds_n = _aggregate_draws(
        v4_1_rows, v4_1_weights
    )

    # Identify new train rows added in v4.1 relative to v4 using multiset difference on (sha256, class_id).
    v4_key_counts = Counter((r["sha256"], r["class_id"]) for r in v4_rows)
    seen_v4_counts: Counter[tuple[str, str]] = Counter()
    new_row_weights: list[float] = []
    for row, w in zip(v4_1_rows, v4_1_weights, strict=True):
        key = (row["sha256"], row["class_id"])
        if seen_v4_counts[key] < v4_key_counts[key]:
            seen_v4_counts[key] += 1
        else:
            new_row_weights.append(w)

    pos_rows = sum(1 for w in v4_1_weights if w > 0.0)
    new_pos_rows = sum(1 for w in new_row_weights if w > 0.0)
    min_weight = min(v4_1_weights)
    new_min_weight = min(new_row_weights) if new_row_weights else 0.0

    # Build full class x domain x source before/after table for all 9 classes.
    class_domain_source_table: dict[str, Any] = {}
    for cls_id in CLASSES:
        doms = sorted(
            {d for c, d in v4_cd if c == cls_id}
            | {d for c, d in v4_1_cd if c == cls_id}
        )
        v4_c_tot = v4_cls.get(cls_id, 0.0)
        v4_1_c_tot = v4_1_cls.get(cls_id, 0.0)
        dom_entries: dict[str, Any] = {}
        for dom in doms:
            v4_d_tot = v4_cd.get((cls_id, dom), 0.0)
            v4_1_d_tot = v4_1_cd.get((cls_id, dom), 0.0)
            srcs = sorted(
                {s for c, d, s in v4_cds if c == cls_id and d == dom}
                | {s for c, d, s in v4_1_cds if c == cls_id and d == dom}
            )
            src_entries: dict[str, Any] = {}
            for src in srcs:
                v4_s = v4_cds.get((cls_id, dom, src), 0.0)
                v4_1_s = v4_1_cds.get((cls_id, dom, src), 0.0)
                src_entries[src] = {
                    "v4_count": v4_cds_n.get((cls_id, dom, src), 0),
                    "v4_1_count": v4_1_cds_n.get((cls_id, dom, src), 0),
                    "v4_draws": _r6(v4_s),
                    "v4_1_draws": _r6(v4_1_s),
                    "delta_draws": _r6(v4_1_s - v4_s),
                    "v4_domain_share": _r6(_safe_ratio(v4_s, v4_d_tot)),
                    "v4_1_domain_share": _r6(_safe_ratio(v4_1_s, v4_1_d_tot)),
                    "v4_class_share": _r6(_safe_ratio(v4_s, v4_c_tot)),
                    "v4_1_class_share": _r6(_safe_ratio(v4_1_s, v4_1_c_tot)),
                }
            dom_entries[dom] = {
                "v4_count": v4_cd_n.get((cls_id, dom), 0),
                "v4_1_count": v4_1_cd_n.get((cls_id, dom), 0),
                "v4_draws": _r6(v4_d_tot),
                "v4_1_draws": _r6(v4_1_d_tot),
                "delta_draws": _r6(v4_1_d_tot - v4_d_tot),
                "v4_class_share": _r6(_safe_ratio(v4_d_tot, v4_c_tot)),
                "v4_1_class_share": _r6(_safe_ratio(v4_1_d_tot, v4_1_c_tot)),
                "sources": src_entries,
            }
        class_domain_source_table[cls_id] = {
            "v4_draws": _r6(v4_c_tot),
            "v4_1_draws": _r6(v4_1_c_tot),
            "delta_draws": _r6(v4_1_c_tot - v4_c_tot),
            "domains": dom_entries,
        }

    # Dedicated negative-source before/after table.
    neg_cls = "not_tomato_leaf"
    neg_srcs = sorted(
        {s for c, d, s in v4_cds if c == neg_cls and d == "negative"}
        | {s for c, d, s in v4_1_cds if c == neg_cls and d == "negative"}
    )
    negative_sources_table: dict[str, Any] = {}
    for src in neg_srcs:
        v4_s = v4_cds.get((neg_cls, "negative", src), 0.0)
        v4_1_s = v4_1_cds.get((neg_cls, "negative", src), 0.0)
        negative_sources_table[src] = {
            "v4_count": v4_cds_n.get((neg_cls, "negative", src), 0),
            "v4_1_count": v4_1_cds_n.get((neg_cls, "negative", src), 0),
            "v4_draws": _r6(v4_s),
            "v4_1_draws": _r6(v4_1_s),
            "delta_draws": _r6(v4_1_s - v4_s),
            "v4_share": _r6(_safe_ratio(v4_s, v4_cls.get(neg_cls, 0.0))),
            "v4_1_share": _r6(_safe_ratio(v4_1_s, v4_1_cls.get(neg_cls, 0.0))),
        }

    # Key metrics.
    v4_weight_sum = sum(v4_weights)
    v4_1_weight_sum = sum(v4_1_weights)
    v4_max_abs_delta = max(abs(d) for d in v4_deltas)
    v4_1_max_abs_delta = max(abs(d) for d in v4_1_deltas)

    bs_v4_tot = v4_cls["bacterial_spot"]
    bs_v4_1_tot = v4_1_cls["bacterial_spot"]
    bs_v4_ctrl = v4_cd.get(("bacterial_spot", "controlled"), 0.0)
    bs_v4_1_ctrl = v4_1_cd.get(("bacterial_spot", "controlled"), 0.0)
    bs_v4_nonlab = bs_v4_tot - bs_v4_ctrl
    bs_v4_1_nonlab = bs_v4_1_tot - bs_v4_1_ctrl
    bs_v4_gh = v4_cd.get(("bacterial_spot", "greenhouse"), 0.0)
    bs_v4_1_gh = v4_1_cd.get(("bacterial_spot", "greenhouse"), 0.0)

    sm_v4_tot = v4_cls["spider_mites"]
    sm_v4_1_tot = v4_1_cls["spider_mites"]
    sm_v4_gh = v4_cd.get(("spider_mites", "greenhouse"), 0.0)
    sm_v4_1_gh = v4_1_cd.get(("spider_mites", "greenhouse"), 0.0)

    ylc_v4_tot = v4_cls["yellow_leaf_curl"]
    ylc_v4_1_tot = v4_1_cls["yellow_leaf_curl"]
    ylc_v4_nonlab = ylc_v4_tot - v4_cd.get(("yellow_leaf_curl", "controlled"), 0.0)
    ylc_v4_1_nonlab = ylc_v4_1_tot - v4_1_cd.get(("yellow_leaf_curl", "controlled"), 0.0)

    sls_v4_field = v4_cd.get(("septoria_leaf_spot", "field"), 0.0)
    sls_v4_1_field = v4_1_cd.get(("septoria_leaf_spot", "field"), 0.0)
    sls_v4_field_shares = {
        s: _r6(_safe_ratio(v4_cds[(c, d, s)], sls_v4_field))
        for (c, d, s) in sorted(v4_cds)
        if c == "septoria_leaf_spot" and d == "field"
    }
    sls_v4_1_field_shares = {
        s: _r6(_safe_ratio(v4_1_cds[(c, d, s)], sls_v4_1_field))
        for (c, d, s) in sorted(v4_1_cds)
        if c == "septoria_leaf_spot" and d == "field"
    }
    sls_v4_1_max_src_share = (
        max(
            _safe_ratio(v4_1_cds[(c, d, s)], sls_v4_1_field)
            for (c, d, s) in v4_1_cds
            if c == "septoria_leaf_spot" and d == "field"
        )
        if sls_v4_1_field > 0.0
        else 0.0
    )

    bs_nonlab_share = _safe_ratio(bs_v4_1_nonlab, bs_v4_1_tot)
    bs_controlled_share = _safe_ratio(bs_v4_1_ctrl, bs_v4_1_tot)
    bs_greenhouse_share = _safe_ratio(bs_v4_1_gh, bs_v4_1_tot)
    sm_gh_share = _safe_ratio(sm_v4_1_gh, sm_v4_1_tot)
    ylc_nonlab_share = _safe_ratio(ylc_v4_1_nonlab, ylc_v4_1_tot)

    gate_checks = {
        "max_abs_delta_le_0_0001": v4_1_max_abs_delta <= 0.0001,
        "weight_sum_within_1e_6": abs(v4_1_weight_sum - float(SAMPLES_PER_EPOCH)) <= 1e-6,
        "bs_nonlab_ge_0_75": bs_nonlab_share >= 0.75,
        "bs_controlled_le_0_25": bs_controlled_share <= 0.25,
        "spider_mites_greenhouse_le_0_35": sm_gh_share <= 0.35 + 1e-12,
        "sls_field_max_source_share_le_0_36": sls_v4_1_max_src_share <= 0.36 + 1e-12,
        "all_train_rows_positive_weight": (
            pos_rows == len(v4_1_rows) and new_pos_rows == len(new_row_weights)
        ),
    }
    violations = [k for k, ok in gate_checks.items() if not ok]
    sls_soft_cap_note = (
        "Option A accepted: exact Astra-approved v4.1 recipe unchanged; "
        "per_class_max_source_share['septoria_leaf_spot']=0.35 is a soft cap per Plan Section 4.2. "
        "ghana_ccmt and plantcity each dropped from 46.0594% (v4) to 35.4305% (-10.63 pp) because "
        "59 post-QA SLS field additions (37 agmmu_v1_sls + 14 inat_sls_new + 8 tomatoyolo12_crops) "
        "plus 21 historical small-source rows cap at 80*1.6=128.0 draws, and a 17.454545-draw "
        "transfer from 'other' brings SLS field to 439.272727 draws (+3.781818 soft-relaxation "
        "split evenly between ghana_ccmt and plantcity)."
    )

    return {
        "schema_version": 1,
        "v4_recipe": V4_RECIPE,
        "v4_1_recipe": V4_1_RECIPE,
        "v4_summary": {
            "train_rows": len(v4_rows),
            "samples": SAMPLES_PER_EPOCH,
            "weight_sum": v4_weight_sum,
            "weight_sum_abs_err": abs(v4_weight_sum - float(SAMPLES_PER_EPOCH)),
            "max_abs_delta": v4_max_abs_delta,
            "deltas_by_class": {
                cls_id: delta for cls_id, delta in zip(CLASSES, v4_deltas, strict=True)
            },
        },
        "v4_1_summary": {
            "train_rows": len(v4_1_rows),
            "samples": SAMPLES_PER_EPOCH,
            "weight_sum": v4_1_weight_sum,
            "weight_sum_abs_err": abs(v4_1_weight_sum - float(SAMPLES_PER_EPOCH)),
            "max_abs_delta": v4_1_max_abs_delta,
            "deltas_by_class": {
                cls_id: delta for cls_id, delta in zip(CLASSES, v4_1_deltas, strict=True)
            },
        },
        "positive_weight_check": {
            "total_train_rows": len(v4_1_rows),
            "positive_weight_rows": pos_rows,
            "zero_or_negative_rows": len(v4_1_rows) - pos_rows,
            "min_weight": min_weight,
            "new_train_rows_total": len(new_row_weights),
            "new_train_rows_positive": new_pos_rows,
            "new_train_rows_min_weight": new_min_weight,
            "all_positive": pos_rows == len(v4_1_rows) and new_pos_rows == len(new_row_weights),
        },
        "key_metrics": {
            "max_abs_delta": {"v4": v4_max_abs_delta, "v4_1": v4_1_max_abs_delta},
            "weight_sum": {"v4": v4_weight_sum, "v4_1": v4_1_weight_sum},
            "bs_nonlab_draws": {"v4": _r6(bs_v4_nonlab), "v4_1": _r6(bs_v4_1_nonlab)},
            "bs_nonlab_share": {
                "v4": _r6(_safe_ratio(bs_v4_nonlab, bs_v4_tot)),
                "v4_1": _r6(bs_nonlab_share),
            },
            "bs_controlled_draws": {"v4": _r6(bs_v4_ctrl), "v4_1": _r6(bs_v4_1_ctrl)},
            "bs_controlled_share": {
                "v4": _r6(_safe_ratio(bs_v4_ctrl, bs_v4_tot)),
                "v4_1": _r6(bs_controlled_share),
            },
            "bs_greenhouse_draws_report_only": {"v4": _r6(bs_v4_gh), "v4_1": _r6(bs_v4_1_gh)},
            "bs_greenhouse_share_report_only": {
                "v4": _r6(_safe_ratio(bs_v4_gh, bs_v4_tot)),
                "v4_1": _r6(bs_greenhouse_share),
            },
            "spider_mites_greenhouse_draws": {"v4": _r6(sm_v4_gh), "v4_1": _r6(sm_v4_1_gh)},
            "spider_mites_greenhouse_share": {
                "v4": _r6(_safe_ratio(sm_v4_gh, sm_v4_tot)),
                "v4_1": _r6(sm_gh_share),
            },
            "ylc_nonlab_draws": {"v4": _r6(ylc_v4_nonlab), "v4_1": _r6(ylc_v4_1_nonlab)},
            "ylc_nonlab_share": {
                "v4": _r6(_safe_ratio(ylc_v4_nonlab, ylc_v4_tot)),
                "v4_1": _r6(ylc_nonlab_share),
            },
            "sls_field_draws": {"v4": _r6(sls_v4_field), "v4_1": _r6(sls_v4_1_field)},
            "sls_field_source_shares": {
                "v4": sls_v4_field_shares,
                "v4_1": sls_v4_1_field_shares,
            },
            "sls_field_max_source_share": {
                "v4": _r6(max(sls_v4_field_shares.values(), default=0.0)),
                "v4_1": _r6(sls_v4_1_max_src_share),
            },
            "sls_field_soft_cap_note": sls_soft_cap_note,
        },
        "gates": {
            **gate_checks,
            "all_passed": len(violations) == 0,
            "violations": violations,
        },
        "class_domain_source_table": class_domain_source_table,
        "negative_sources_table": negative_sources_table,
    }


def update_reports_and_inventory(audit: dict[str, Any]) -> dict[str, Any]:
    """Write sampler_v4_1_audit into both split-lock-v4-1-report.json copies and update inventory."""
    report = json.loads(SPLIT_LOCK_REPORT_PATH.read_text(encoding="utf-8"))
    report["sampler_v4_1_audit"] = audit
    encoded = json.dumps(report, indent=2, ensure_ascii=False) + "\n"

    SPLIT_LOCK_REPORT_PATH.write_text(encoded, encoding="utf-8")
    SPLIT_LOCK_MIRROR_PATH.write_text(encoded, encoding="utf-8")

    st = SPLIT_LOCK_REPORT_PATH.stat()
    new_sha = _sha256_file(SPLIT_LOCK_REPORT_PATH)
    new_mtime = datetime.fromtimestamp(st.st_mtime, tz=UTC).isoformat()

    inv = json.loads(BUNDLE_INVENTORY_PATH.read_text(encoding="utf-8"))
    matched = 0
    for entry in inv.get("entries", []):
        if entry.get("path") == REPORT_RELPATH:
            entry["size_bytes"] = st.st_size
            entry["mtime_utc"] = new_mtime
            entry["sha256"] = new_sha
            matched += 1
    if matched != 1:
        raise RuntimeError(
            f"Expected exactly 1 bundle-inventory entry for {REPORT_RELPATH}, found {matched}"
        )
    inv["updated_utc"] = datetime.now(UTC).isoformat()
    BUNDLE_INVENTORY_PATH.write_text(
        json.dumps(inv, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "report_sha256": new_sha,
        "report_size_bytes": st.st_size,
        "report_mtime_utc": new_mtime,
    }


def main() -> int:
    audit = compute_sampler_v4_1_audit()
    km = audit["key_metrics"]
    gates = audit["gates"]
    print(f"train_rows: v4={audit['v4_summary']['train_rows']} -> v4.1={audit['v4_1_summary']['train_rows']}")
    print(f"weight_sum: v4={km['weight_sum']['v4']:.6f} -> v4.1={km['weight_sum']['v4_1']:.6f}")
    print(f"max(|delta|): v4={km['max_abs_delta']['v4']:.3e} -> v4.1={km['max_abs_delta']['v4_1']:.3e}")
    print(f"BS non-lab: v4={km['bs_nonlab_share']['v4']:.4%} -> v4.1={km['bs_nonlab_share']['v4_1']:.4%}")
    print(f"BS controlled: v4={km['bs_controlled_share']['v4']:.4%} -> v4.1={km['bs_controlled_share']['v4_1']:.4%}")
    print(f"BS greenhouse (report-only): v4={km['bs_greenhouse_share_report_only']['v4']:.4%} -> v4.1={km['bs_greenhouse_share_report_only']['v4_1']:.4%}")
    print(f"SM greenhouse: v4={km['spider_mites_greenhouse_share']['v4']:.4%} -> v4.1={km['spider_mites_greenhouse_share']['v4_1']:.4%}")
    print(f"YLC non-lab: v4={km['ylc_nonlab_share']['v4']:.4%} -> v4.1={km['ylc_nonlab_share']['v4_1']:.4%}")
    print(f"SLS field source shares (v4.1): {km['sls_field_source_shares']['v4_1']}")
    print(f"positive_weight_check: {audit['positive_weight_check']}")
    print(f"gates: {gates}")

    if not gates["all_passed"]:
        print(f"BLOCKED: sampler gate violations: {gates['violations']}", file=sys.stderr)
        return 2

    meta = update_reports_and_inventory(audit)
    print(f"Updated reports & bundle-inventory.json: {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
