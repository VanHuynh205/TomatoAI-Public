"""Recover parent provenance for all 488 Roboflow candidates and decide S1 vs S2."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[3]
QA_CSV = REPO_ROOT / "docs/progress/2026-12-01-g2-leaf-v4-1/qa-roboflow-488-decisions.csv"
TMP_DIR = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/tmp_rf_prov"
OUT_CSV = REPO_ROOT / "docs/progress/2026-12-01-g2-leaf-v4-1/rf-provenance-map.csv"
OUT_JSON = REPO_ROOT / "docs/progress/2026-12-01-g2-leaf-v4-1/rf-s1-s2-decision.json"

CSV_COLUMNS = [
    "path",
    "sha256_crop",
    "source",
    "class_id",
    "provenance_status",
    "parent_filename",
    "parent_sha256_raw",
    "bbox_xyxy",
    "capture_date",
    "plant_burst_group",
    "source_record_id",
    "session_group",
    "match_metric",
]

BASELINE_VAL_SELECT_BS = {
    "agmmu_v1_extension": 22,
    "us_extension_bs_galleries": 5,
    "plantdoc": 4,
}
TOMATOYOLO_CLASS_MAP = {0: "bacterial_spot", 7: "septoria_leaf_spot"}
RF_SUFFIX_RE = re.compile(r"_(?:jpe?g|png)\.rf\.[0-9a-f]+\.[a-z]+$", re.IGNORECASE)
TOMATO_TS_RE = re.compile(r"(202\d{5})_?(\d{6})")
TOMATO_DASH_DATE_RE = re.compile(r"(202\d)-(\d{2})-(\d{2})")
ICT_SESSION_RE = re.compile(r"_([a-zA-Z0-9]+)_(20\d{6})_")


@dataclass
class MatchCandidate:
    psnr: float
    mse: float
    parent_filename: str
    parent_sha256_raw: str
    bbox_xyxy: str
    capture_date: str
    source_record_id: str


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strip_rf_suffix(filename: str) -> str:
    base = Path(filename).name
    stripped = RF_SUFFIX_RE.sub("", base)
    return stripped if stripped != base else Path(base).stem


def dhash64(img: Image.Image) -> int:
    gray = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.uint8)
    bits = gray[:, 1:] > gray[:, :-1]
    val = 0
    for b in bits.flat:
        val = (val << 1) | int(b)
    return val


def parse_yolo_boxes(label_text: str) -> list[tuple[int, float, float, float, float]]:
    boxes: list[tuple[int, float, float, float, float]] = []
    for raw_line in label_text.splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 5:
            continue
        cls_idx = int(parts[0])
        vals = [float(x) for x in parts[1:]]
        if len(vals) == 4:
            xc, yc, bw, bh = vals
        else:
            xs = vals[0::2]
            ys = vals[1::2]
            xc = (min(xs) + max(xs)) / 2.0
            yc = (min(ys) + max(ys)) / 2.0
            bw = max(xs) - min(xs)
            bh = max(ys) - min(ys)
        boxes.append((cls_idx, xc, yc, bw, bh))
    return boxes


def padded_xyxy(
    xc: float, yc: float, bw: float, bh: float, img_w: int, img_h: int, pad_frac: float
) -> tuple[int, int, int, int]:
    bx1 = (xc - bw / 2.0) * img_w
    by1 = (yc - bh / 2.0) * img_h
    bx2 = (xc + bw / 2.0) * img_w
    by2 = (yc + bh / 2.0) * img_h
    px = (bx2 - bx1) * pad_frac
    py = (by2 - by1) * pad_frac
    x1 = max(0, int(bx1 - px))
    y1 = max(0, int(by1 - py))
    x2 = min(img_w, int(bx2 + px))
    y2 = min(img_h, int(by2 + py))
    return x1, y1, x2, y2


def compute_mse_psnr(crop_arr: np.ndarray, target_arr: np.ndarray) -> tuple[float, float]:
    diff = crop_arr.astype(np.float32) - target_arr.astype(np.float32)
    mse = float(np.mean(diff * diff))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    return mse, psnr


def locate_zips(tmp_dir: Path) -> tuple[Path, Path]:
    tomato_zip: Path | None = None
    ict_zip: Path | None = None
    for zp in sorted(tmp_dir.glob("*.zip")):
        with zipfile.ZipFile(zp) as zf:
            yaml_text = zf.read("data.yaml").decode("utf-8", "replace") if "data.yaml" in zf.namelist() else ""
        if "tomatoyolo12" in yaml_text:
            tomato_zip = zp
        elif "ict-designed" in yaml_text:
            ict_zip = zp
    if tomato_zip is None or ict_zip is None:
        raise FileNotFoundError(f"Expected both Roboflow ZIPs in {tmp_dir}, found tomato={tomato_zip}, ict={ict_zip}")
    return tomato_zip, ict_zip


def match_ict_designed(ict_zip: Path, qa_rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    sha_to_members: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(ict_zip) as zf:
        for name in zf.namelist():
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            sha = sha256_bytes(zf.read(name))
            sha_to_members[sha].append(name)

    results: dict[str, dict[str, str]] = {}
    for row in qa_rows:
        if row["source"] != "ict_designed":
            continue
        sha = row["sha256_crop"]
        members = sha_to_members.get(sha, [])
        if len(members) == 1:
            base = Path(members[0]).name
            rec_id = strip_rf_suffix(base)
            m = ICT_SESSION_RE.search(rec_id)
            if m:
                worker, cdate = m.group(1), m.group(2)
                session = f"ict_designed:{worker}_{cdate}"
            else:
                dm = re.search(r"(20\d{6})", rec_id)
                cdate = dm.group(1) if dm else ""
                session = f"ict_designed:{cdate}" if cdate else "ict_designed:train_cohort"
            results[row["path"]] = {
                "provenance_status": "verified",
                "parent_filename": base,
                "parent_sha256_raw": sha,
                "bbox_xyxy": "",
                "capture_date": cdate,
                "plant_burst_group": session,
                "source_record_id": rec_id,
                "session_group": session,
                "match_metric": "sha256_exact",
            }
        else:
            status = "quarantine_ambiguous_parent" if len(members) > 1 else "quarantine_missing_parent_hash"
            results[row["path"]] = {
                "provenance_status": status,
                "parent_filename": "",
                "parent_sha256_raw": "",
                "bbox_xyxy": "",
                "capture_date": "",
                "plant_burst_group": "",
                "source_record_id": "",
                "session_group": "",
                "match_metric": f"sha256_matches={len(members)}",
            }
    return results


def build_burst_groups(parent_meta: dict[str, dict[str, Any]]) -> tuple[dict[str, str], list[dict[str, Any]]]:
    by_date: dict[str, list[tuple[int, str]]] = defaultdict(list)
    parent_to_burst: dict[str, str] = {}
    for psha, info in parent_meta.items():
        cdate = info["capture_date"]
        ts = info["timestamp_sec"]
        if cdate and ts is not None:
            by_date[cdate].append((ts, psha))
        else:
            parent_to_burst[psha] = f"tomatoyolo12:{cdate or 'unknown'}:parent_{psha[:10]}"

    for cdate, items in by_date.items():
        items.sort()
        burst_idx = 0
        prev_ts: int | None = None
        for ts, psha in items:
            if prev_ts is None or (ts - prev_ts) > 180:
                burst_idx += 1
            parent_to_burst[psha] = f"tomatoyolo12:{cdate}:burst_{burst_idx:02d}"
            prev_ts = ts

    # Check cross-day near-duplicate / same-plant parent shots via 64-bit dHash
    cross_day_links: list[dict[str, Any]] = []
    items_all = list(parent_meta.items())
    for i in range(len(items_all)):
        _sha_a, ma = items_all[i]
        ha = ma.get("dhash64")
        if ha is None:
            continue
        for j in range(i + 1, len(items_all)):
            _sha_b, mb = items_all[j]
            if ma["capture_date"] == mb["capture_date"]:
                continue
            hb = mb.get("dhash64")
            if hb is None:
                continue
            dist = (ha ^ hb).bit_count()
            if dist <= 10:
                cross_day_links.append(
                    {
                        "parent_a": ma["parent_filename"],
                        "date_a": ma["capture_date"],
                        "parent_b": mb["parent_filename"],
                        "date_b": mb["capture_date"],
                        "dhash64_dist": dist,
                    }
                )
    return parent_to_burst, cross_day_links


def match_tomatoyolo12(
    tomato_zip: Path, qa_rows: list[dict[str, str]]
) -> tuple[dict[str, dict[str, str]], list[dict[str, Any]]]:
    target_rows = [r for r in qa_rows if r["source"] == "tomatoyolo12_crops"]
    # Index local crops by (class_id, width, height) and lazy-load RGB arrays
    by_cls_size: dict[tuple[str, int, int], list[dict[str, str]]] = defaultdict(list)
    by_cls: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in target_rows:
        w, h = int(row["width"]), int(row["height"])
        by_cls_size[(row["class_id"], w, h)].append(row)
        by_cls[row["class_id"]].append(row)

    crop_arr_cache: dict[str, np.ndarray] = {}

    def get_crop_arr(rel_path: str) -> np.ndarray:
        if rel_path not in crop_arr_cache:
            with Image.open(REPO_ROOT / rel_path) as im:
                crop_arr_cache[rel_path] = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return crop_arr_cache[rel_path]

    candidates: dict[str, list[MatchCandidate]] = defaultdict(list)
    parent_meta: dict[str, dict[str, Any]] = {}

    with zipfile.ZipFile(tomato_zip) as zf:
        img_members = sorted(n for n in zf.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")))
        for img_member in img_members:
            lbl_member = img_member.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
            if lbl_member not in zf.namelist():
                continue
            boxes = parse_yolo_boxes(zf.read(lbl_member).decode("utf-8", "replace"))
            rel_boxes = [b for b in boxes if b[0] in TOMATOYOLO_CLASS_MAP]
            if not rel_boxes:
                continue

            raw_bytes = zf.read(img_member)
            parent_sha = sha256_bytes(raw_bytes)
            base_name = Path(img_member).name
            rec_id = strip_rf_suffix(base_name)
            ts_match = TOMATO_TS_RE.search(rec_id)
            cdate = ""
            ts_sec: int | None = None
            if ts_match:
                cdate = ts_match.group(1)
                dt = datetime.strptime(f"{ts_match.group(1)}_{ts_match.group(2)}", "%Y%m%d_%H%M%S")
                ts_sec = int(dt.timestamp())
            else:
                dash_match = TOMATO_DASH_DATE_RE.search(rec_id)
                if dash_match:
                    cdate = f"{dash_match.group(1)}{dash_match.group(2)}{dash_match.group(3)}"

            with Image.open(io.BytesIO(raw_bytes)) as raw_im:
                parent_im = ImageOps.exif_transpose(raw_im).convert("RGB")
                img_w, img_h = parent_im.size
                parent_arr = np.asarray(parent_im, dtype=np.uint8)
                parent_meta[parent_sha] = {
                    "parent_filename": base_name,
                    "capture_date": cdate,
                    "timestamp_sec": ts_sec,
                    "dhash64": dhash64(parent_im),
                }

                for cls_idx, xc, yc, bw, bh in rel_boxes:
                    cls_id = TOMATOYOLO_CLASS_MAP[cls_idx]
                    seen_boxes: set[tuple[int, int, int, int]] = set()
                    for pad_frac in (0.12, 0.06):
                        x1, y1, x2, y2 = padded_xyxy(xc, yc, bw, bh, img_w, img_h, pad_frac)
                        if (x1, y1, x2, y2) in seen_boxes:
                            continue
                        seen_boxes.add((x1, y1, x2, y2))
                        cw, ch = x2 - x1, y2 - y1
                        if cw < 220 or ch < 220:
                            continue
                        # Find local crops matching (cw, ch) within +-4 px
                        local_hits: list[dict[str, str]] = []
                        for dw in range(-4, 5):
                            for dh in range(-4, 5):
                                hits = by_cls_size.get((cls_id, cw + dw, ch + dh))
                                if hits:
                                    local_hits.extend(hits)
                        if not local_hits:
                            continue
                        for lrow in local_hits:
                            lw, lh = int(lrow["width"]), int(lrow["height"])
                            if lw > img_w or lh > img_h:
                                continue
                            target_arr = get_crop_arr(lrow["path"])
                            best_mse = float("inf")
                            best_psnr = -1.0
                            best_box = (x1, y1, x1 + lw, y1 + lh)
                            for dy in (0, -1, 1, -2, 2):
                                yy1 = min(max(0, y1 + dy), img_h - lh)
                                for dx in (0, -1, 1, -2, 2):
                                    xx1 = min(max(0, x1 + dx), img_w - lw)
                                    mse, psnr = compute_mse_psnr(
                                        parent_arr[yy1 : yy1 + lh, xx1 : xx1 + lw], target_arr
                                    )
                                    if psnr > best_psnr:
                                        best_psnr = psnr
                                        best_mse = mse
                                        best_box = (xx1, yy1, xx1 + lw, yy1 + lh)
                                    if best_psnr >= 38.0:
                                        break
                                if best_psnr >= 38.0:
                                    break
                            if best_psnr >= 28.0:
                                bx1, by1, bx2, by2 = best_box
                                bbox_str = f"{bx1},{by1},{bx2},{by2}|yolo:{cls_idx},{xc:.6f},{yc:.6f},{bw:.6f},{bh:.6f}"
                                candidates[lrow["path"]].append(
                                    MatchCandidate(
                                        psnr=best_psnr,
                                        mse=best_mse,
                                        parent_filename=base_name,
                                        parent_sha256_raw=parent_sha,
                                        bbox_xyxy=bbox_str,
                                        capture_date=cdate,
                                        source_record_id=rec_id,
                                    )
                                )

    parent_to_burst, cross_day_links = build_burst_groups(parent_meta)
    results: dict[str, dict[str, str]] = {}
    for row in target_rows:
        cands = sorted(candidates.get(row["path"], []), key=lambda c: (-c.psnr, c.mse))
        if not cands or cands[0].psnr < 30.0:
            results[row["path"]] = {
                "provenance_status": "quarantine_missing_parent_hash",
                "parent_filename": "",
                "parent_sha256_raw": "",
                "bbox_xyxy": "",
                "capture_date": "",
                "plant_burst_group": "",
                "source_record_id": "",
                "session_group": "",
                "match_metric": f"no_match(best_psnr={cands[0].psnr:.2f})" if cands else "no_match",
            }
            continue
        best = cands[0]
        # Check uniqueness across distinct parent_sha256_raw
        other_parents = [c for c in cands[1:] if c.parent_sha256_raw != best.parent_sha256_raw]
        if other_parents and (best.psnr - other_parents[0].psnr) < 5.0:
            results[row["path"]] = {
                "provenance_status": "quarantine_ambiguous_parent",
                "parent_filename": best.parent_filename,
                "parent_sha256_raw": best.parent_sha256_raw,
                "bbox_xyxy": best.bbox_xyxy,
                "capture_date": best.capture_date,
                "plant_burst_group": parent_to_burst[best.parent_sha256_raw],
                "source_record_id": best.source_record_id,
                "session_group": f"tomatoyolo12:{best.capture_date}",
                "match_metric": f"ambiguous(psnr={best.psnr:.2f} vs {other_parents[0].psnr:.2f})",
            }
            continue
        burst = parent_to_burst[best.parent_sha256_raw]
        results[row["path"]] = {
            "provenance_status": "verified",
            "parent_filename": best.parent_filename,
            "parent_sha256_raw": best.parent_sha256_raw,
            "bbox_xyxy": best.bbox_xyxy,
            "capture_date": best.capture_date,
            "plant_burst_group": burst,
            "source_record_id": best.source_record_id,
            "session_group": f"tomatoyolo12:{best.capture_date}",
            "match_metric": f"psnr={best.psnr:.2f}dB;mse={best.mse:.2f}",
        }

    return results, cross_day_links


def evaluate_s1_s2(
    merged_rows: list[dict[str, str]], cross_day_links: list[dict[str, Any]]
) -> dict[str, Any]:
    qa_kept_tomato = [
        r for r in merged_rows if r["source"] == "tomatoyolo12_crops" and r["qa_verdict"] == "keep"
    ]
    qa_kept_ict = [
        r for r in merged_rows if r["source"] == "ict_designed" and r["qa_verdict"] == "keep"
    ]

    unverified_kept = [
        r["path"] for r in (qa_kept_tomato + qa_kept_ict) if r["provenance_status"] != "verified"
    ]
    unverified_all = [r["path"] for r in merged_rows if r["provenance_status"] != "verified"]

    # Capture-date breakdown for tomatoyolo12_crops (all 389 and QA-kept 152 BS + 8 SLS)
    date_stats: dict[str, dict[str, Any]] = {}
    all_dates = sorted({r["capture_date"] for r in merged_rows if r["source"] == "tomatoyolo12_crops" and r["capture_date"]})
    for d in all_dates:
        d_rows = [r for r in merged_rows if r["source"] == "tomatoyolo12_crops" and r["capture_date"] == d]
        d_kept_bs = [r for r in d_rows if r["class_id"] == "bacterial_spot" and r["qa_verdict"] == "keep"]
        d_kept_sls = [r for r in d_rows if r["class_id"] == "septoria_leaf_spot" and r["qa_verdict"] == "keep"]
        parents = {r["parent_sha256_raw"] for r in d_rows if r["parent_sha256_raw"]}
        bursts = {r["plant_burst_group"] for r in d_rows if r["plant_burst_group"]}
        date_stats[d] = {
            "total_crops": len(d_rows),
            "total_bs": sum(1 for r in d_rows if r["class_id"] == "bacterial_spot"),
            "total_sls": sum(1 for r in d_rows if r["class_id"] == "septoria_leaf_spot"),
            "qa_kept_bs": len(d_kept_bs),
            "qa_kept_sls": len(d_kept_sls),
            "unique_parents": len(parents),
            "unique_bursts": len(bursts),
        }

    # Connected components of dates linked by cross-day same-plant shots (if any)
    date_adj: dict[str, set[str]] = {d: {d} for d in all_dates}
    for link in cross_day_links:
        da, db = link["date_a"], link["date_b"]
        if da in date_adj and db in date_adj:
            date_adj[da].add(db)
            date_adj[db].add(da)

    # Evaluate each whole capture day (merged with any cross-day linked dates)
    baseline_total = sum(BASELINE_VAL_SELECT_BS.values())
    assert baseline_total == 31
    s2_candidates: list[dict[str, Any]] = []
    for d in all_dates:
        # BFS connected dates
        visited: set[str] = set()
        stack = [d]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(date_adj.get(cur, set()) - visited)
        linked_dates = sorted(visited)
        k_bs = sum(date_stats[ld]["qa_kept_bs"] for ld in linked_dates)
        k_sls = sum(date_stats[ld]["qa_kept_sls"] for ld in linked_dates)
        final_total = baseline_total + k_bs
        shares = {src: round(cnt / final_total, 6) for src, cnt in BASELINE_VAL_SELECT_BS.items()}
        shares["tomatoyolo12_crops"] = round(k_bs / final_total, 6)
        max_share = max(shares.values())
        eligible = (
            len(unverified_kept) == 0
            and len(linked_dates) == 1
            and 20 <= k_bs <= 30
            and final_total >= 45
            and max_share < 0.50
        )
        s2_candidates.append(
            {
                "capture_date": d,
                "linked_dates": linked_dates,
                "qa_kept_bs_k": k_bs,
                "qa_kept_sls": k_sls,
                "final_val_select_bs_total": final_total,
                "source_shares": shares,
                "max_source_share": max_share,
                "meets_20_to_30": 20 <= k_bs <= 30,
                "meets_max_share_lt_0_50": max_share < 0.50,
                "eligible": eligible,
            }
        )

    eligible_days = [c for c in s2_candidates if c["eligible"]]
    if eligible_days:
        # Deterministic pick: smallest k in [20, 30], then earliest capture_date
        chosen = min(eligible_days, key=lambda c: (c["qa_kept_bs_k"], c["capture_date"]))
        decision: dict[str, Any] = {
            "selected_mode": "S2",
            "promotion_eligible": True,
            "val_select_mode": "s2_whole_day_clean",
            "roboflow_split_policy": {
                "tomatoyolo12_crops": f"whole capture_date {chosen['capture_date']} -> val_select (BS+SLS together); remaining days -> train_only",
                "ict_designed": "100% train_only (split_block = ict_designed:train_cohort)",
            },
            "s2_chosen_day": chosen,
        }
    else:
        decision = {
            "selected_mode": "S1",
            "promotion_eligible": False,
            "val_select_mode": "exploratory_31_clean",
            "roboflow_split_policy": {
                "tomatoyolo12_crops": "100% train_only (single cohort BS+SLS)",
                "ict_designed": "100% train_only (split_block = ict_designed:train_cohort)",
            },
            "s2_chosen_day": None,
            "s1_lock_reason": (
                "No single whole capture day (without trimming and keeping cross-day same-plant groups together) "
                "satisfies strict 20 <= k <= 30 QA-kept BS crops, <50% per-source share, and zero ambiguous mappings."
            ),
        }

    decision.update(
        {
            "evaluated_before_model_predictions": True,
            "baseline_val_select_bs": BASELINE_VAL_SELECT_BS,
            "provenance_summary": {
                "total_rows": len(merged_rows),
                "verified_total": len(merged_rows) - len(unverified_all),
                "unverified_total": len(unverified_all),
                "unverified_among_qa_kept": len(unverified_kept),
                "by_source_status": {
                    f"{src}:{st}": cnt
                    for (src, st), cnt in sorted(
                        Counter((r["source"], r["provenance_status"]) for r in merged_rows).items()
                    )
                },
            },
            "qa_kept_summary": {
                "tomatoyolo12_bs": sum(1 for r in qa_kept_tomato if r["class_id"] == "bacterial_spot"),
                "tomatoyolo12_sls": sum(1 for r in qa_kept_tomato if r["class_id"] == "septoria_leaf_spot"),
                "ict_designed_greenhouse": sum(1 for r in qa_kept_ict if r["assigned_domain"] == "greenhouse"),
                "ict_designed_controlled": sum(1 for r in qa_kept_ict if r["assigned_domain"] == "controlled"),
            },
            "tomatoyolo12_capture_date_breakdown": date_stats,
            "cross_day_same_plant_links": cross_day_links,
            "s2_day_evaluations": s2_candidates,
        }
    )
    return decision


def main() -> None:
    qa_rows = list(csv.DictReader(QA_CSV.open(encoding="utf-8")))
    assert len(qa_rows) == 488, f"Expected 488 QA rows, got {len(qa_rows)}"
    # Verify local file SHA-256 matches QA CSV
    for row in qa_rows:
        actual_sha = sha256_bytes((REPO_ROOT / row["path"]).read_bytes())
        assert actual_sha == row["sha256_crop"], f"SHA mismatch for {row['path']}"

    tomato_zip, ict_zip = locate_zips(TMP_DIR)
    ict_res = match_ict_designed(ict_zip, qa_rows)
    tomato_res, cross_day_links = match_tomatoyolo12(tomato_zip, qa_rows)

    merged_rows: list[dict[str, str]] = []
    out_rows: list[dict[str, str]] = []
    for row in qa_rows:
        prov = ict_res[row["path"]] if row["source"] == "ict_designed" else tomato_res[row["path"]]
        out_row = {
            "path": row["path"],
            "sha256_crop": row["sha256_crop"],
            "source": row["source"],
            "class_id": row["class_id"],
            **prov,
        }
        out_rows.append(out_row)
        merged_rows.append({**row, **prov})

    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(out_rows)

    decision = evaluate_s1_s2(merged_rows, cross_day_links)
    # Preserve post_hash_screen_final (including existing note) or populate from split-lock-v4-1-report.json (MINOR #4)
    prev_post: dict[str, Any] = {}
    if OUT_JSON.is_file():
        prev_data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        if isinstance(prev_data.get("post_hash_screen_final"), dict):
            prev_post = prev_data["post_hash_screen_final"]
    split_lock_path = OUT_JSON.parent / "split-lock-v4-1-report.json"
    if split_lock_path.is_file():
        sl = json.loads(split_lock_path.read_text(encoding="utf-8"))
        mg = sl.get("mode_gate", {})
        note = prev_post.get(
            "note",
            "Reconciled post hash_screen_v6: 29 clean non-lab BS in val_select (agmmu 21, us_ext 4, plantdoc 4); S1 exploratory_29_clean, promotion_eligible=false.",
        )
        decision["post_hash_screen_final"] = {
            "reconciled_with": "docs/progress/2026-12-01-g2-leaf-v4-1/split-lock-v4-1-report.json",
            "selected_mode": sl.get("selected_mode", "S1"),
            "val_select_mode": sl.get("val_select_mode", "exploratory_29_clean"),
            "min_bs_support": sl.get("min_bs_support", 25),
            "promotion_eligible": bool(sl.get("promotion_eligible", False)),
            "bs_nonlab_total": mg.get("bs_nonlab_total", 29),
            "bs_nonlab_by_source": mg.get("bs_nonlab_by_source", {}),
            "note": note,
        }
    elif prev_post:
        decision["post_hash_screen_final"] = prev_post
    OUT_JSON.write_text(json.dumps(decision, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print concise report
    t_ver = sum(1 for r in out_rows if r["source"] == "tomatoyolo12_crops" and r["provenance_status"] == "verified")
    i_ver = sum(1 for r in out_rows if r["source"] == "ict_designed" and r["provenance_status"] == "verified")
    print(f"PROVENANCE_MATCHED: tomatoyolo12={t_ver}/389 ict_designed={i_ver}/99 total={t_ver + i_ver}/488")
    print("CAPTURE_DATE_BREAKDOWN:", json.dumps(decision["tomatoyolo12_capture_date_breakdown"]))
    print("CROSS_DAY_LINKS:", len(cross_day_links))
    print("S1_S2_DECISION:", decision["selected_mode"], "promotion_eligible=", decision["promotion_eligible"], "val_select_mode=", decision["val_select_mode"])


if __name__ == "__main__":
    main()
