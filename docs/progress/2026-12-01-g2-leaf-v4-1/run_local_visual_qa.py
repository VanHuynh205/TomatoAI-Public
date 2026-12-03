"""Local Visual QA contact-sheet renderer and decision CSV validator for G2-Leaf v4.1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[3]
V4_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv"
RF_ROOT = REPO_ROOT / ".scratch/g2-leaf-v4-1-research/roboflow_accepted"
SHEETS_ROOT = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/qa_sheets_local"
OUT_DIR = Path(__file__).resolve().parent
BAPARI_CSV = OUT_DIR / "qa-bapari-ylc-decisions.csv"
RF_CSV = OUT_DIR / "qa-roboflow-488-decisions.csv"

RF_SOURCES = [
    (
        "bs",
        "bacterial_spot/tomatoyolo12_crops",
        "tomatoyolo12_crops",
        "tomatoyolo12/tomato-leaf-disease-detection-mvxng/dataset/2",
        "bacterial_spot",
        "MIT",
        "Roboflow Universe: tomatoyolo12/tomato-leaf-disease-detection-mvxng/dataset/2 (MIT)",
        359,
    ),
    (
        "sls",
        "septoria_leaf_spot/tomatoyolo12_crops",
        "tomatoyolo12_crops",
        "tomatoyolo12/tomato-leaf-disease-detection-mvxng/dataset/2",
        "septoria_leaf_spot",
        "MIT",
        "Roboflow Universe: tomatoyolo12/tomato-leaf-disease-detection-mvxng/dataset/2 (MIT)",
        30,
    ),
    (
        "ylc",
        "yellow_leaf_curl/ict_designed",
        "ict_designed",
        "ict-designed/tomato-disease-kdtqi/dataset/2",
        "yellow_leaf_curl",
        "CC BY 4.0",
        "Roboflow Universe: ict-designed/tomato-disease-kdtqi/dataset/2 (CC BY 4.0)",
        99,
    ),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_bapari_ylc() -> list[dict[str, str]]:
    with V4_MANIFEST.open("r", encoding="utf-8", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["source"] == "bapari_2025_v1" and r["class_id"] == "yellow_leaf_curl"
        ]
    assert len(rows) == 227, f"Expected 227 bapari YLC rows, got {len(rows)}"
    splits = Counter(r["split"] for r in rows)
    assert splits == {"val_select": 114, "val_calib": 113}, f"Unexpected splits: {splits}"
    rows.sort(key=lambda r: (r["split"], r["group"], r["path"]))
    return rows


def load_roboflow_488() -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for tag, rel_dir, source, version, class_id, lic, attrib, expected in RF_SOURCES:
        folder = RF_ROOT / rel_dir
        files = sorted(folder.glob("*.jpg"))
        assert len(files) == expected, f"Expected {expected} files in {folder}, got {len(files)}"
        for idx, p in enumerate(files, 1):
            with Image.open(p) as im:
                w, h = im.size
            records.append(
                {
                    "tag": tag,
                    "idx": idx,
                    "path": p.relative_to(REPO_ROOT).as_posix(),
                    "abs_path": p,
                    "sha256_crop": sha256_file(p),
                    "width": w,
                    "height": h,
                    "source": source,
                    "source_version": version,
                    "class_id": class_id,
                    "license": lic,
                    "attribution": attrib,
                }
            )
    assert len(records) == 488, f"Expected 488 Roboflow files, got {len(records)}"
    return records


EVAL_PAD_FILL = (124, 116, 104)  # round(IMAGENET_MEAN * 255), matches ai/cnn_gru_model.py:72


def _fit_native(im: Image.Image, tile: int) -> Image.Image:
    canvas = Image.new("RGB", (tile, tile), (36, 36, 36))
    w, h = im.size
    if max(w, h) > tile:
        im = ImageOps.contain(im, (tile, tile), Image.Resampling.LANCZOS)
    ox = (tile - im.width) // 2
    oy = (tile - im.height) // 2
    canvas.paste(im, (ox, oy))
    return canvas


def _fit_native_1to1(im: Image.Image, tile: int) -> Image.Image:
    """True 1:1 unscaled native pixels centered on tile (asserts ZERO downscaling)."""
    w, h = im.size
    assert max(w, h) <= tile, f"Downscaling refused: {w}x{h} > tile={tile}"
    canvas = Image.new("RGB", (tile, tile), (36, 36, 36))
    ox = (tile - w) // 2
    oy = (tile - h) // 2
    canvas.paste(im, (ox, oy))
    return canvas


def _fit_384(im: Image.Image, tile: int = 384) -> Image.Image:
    # Matches exact evaluator transform in ai/cnn_gru_model.py:72 (ImageOps.pad BICUBIC + ImageNet mean fill).
    return ImageOps.pad(im, (tile, tile), method=Image.Resampling.BICUBIC, color=EVAL_PAD_FILL)


def render_sheet(
    items: list[tuple[Path, str]],
    out_path: Path,
    *,
    cols: int,
    tile: int,
    mode: str,
) -> None:
    header_h = 22
    cell_h = tile + header_h
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile, rows * cell_h), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for i, (img_path, label) in enumerate(items):
        r, c = divmod(i, cols)
        x0, y0 = c * tile, r * cell_h
        draw.rectangle([x0, y0, x0 + tile - 1, y0 + header_h - 1], fill=(15, 15, 15))
        draw.text((x0 + 4, y0 + 4), label[:48], fill=(255, 255, 180))
        with Image.open(img_path) as raw:
            im = ImageOps.exif_transpose(raw).convert("RGB")
            if mode == "384":
                thumb = _fit_384(im, tile)
            elif mode == "native_1to1":
                thumb = _fit_native_1to1(im, tile)
            else:
                thumb = _fit_native(im, tile)
        sheet.paste(thumb, (x0, y0 + header_h))
        draw.rectangle([x0, y0, x0 + tile - 1, y0 + cell_h - 1], outline=(80, 80, 80))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92, optimize=True)


def render_all() -> None:
    # 1. Bapari YLC grouped sheets (<=25 tiles/sheet, never splitting a group across sheets)
    bapari_rows = load_bapari_ylc()
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in bapari_rows:
        grouped[(r["split"], r["group"])].append(r)

    bapari_dir = SHEETS_ROOT / "bapari_ylc"
    bapari_dir.mkdir(parents=True, exist_ok=True)
    batches: list[list[dict[str, str]]] = []
    cur: list[dict[str, str]] = []
    for key in sorted(grouped):
        grp_rows = grouped[key]
        if cur and len(cur) + len(grp_rows) > 25:
            batches.append(cur)
            cur = []
        cur.extend(grp_rows)
    if cur:
        batches.append(cur)

    bapari_index = []
    global_idx = 0
    for s_idx, batch in enumerate(batches, 1):
        tiles: list[tuple[Path, str]] = []
        for r in batch:
            global_idx += 1
            sp = "vs" if r["split"] == "val_select" else "vc"
            g_short = r["group"].replace("bapari:ylc_burst_", "g")
            stem = Path(r["path"]).stem
            tiles.append((REPO_ROOT / r["path"], f"#{global_idx:03d} {sp} {g_short} ({stem})"))
            bapari_index.append({"idx": global_idx, "sheet": s_idx, **r})
        render_sheet(tiles, bapari_dir / f"bapari_ylc_sheet_{s_idx:02d}.jpg", cols=5, tile=280, mode="native")

    with (bapari_dir / "index.json").open("w", encoding="utf-8") as f:
        json.dump(bapari_index, f, indent=2)

    # 2. Roboflow 488 native + 384px sheets (<=20 tiles/sheet)
    rf_records = load_roboflow_488()
    rf_dir = SHEETS_ROOT / "roboflow_488"
    rf_dir.mkdir(parents=True, exist_ok=True)
    by_tag: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rec in rf_records:
        by_tag[str(rec["tag"])].append(rec)

    for tag in ("bs", "sls", "ylc"):
        recs = by_tag[tag]
        for s_idx, start in enumerate(range(0, len(recs), 20), 1):
            chunk = recs[start : start + 20]
            tiles = [
                (
                    Path(str(rec["abs_path"])),
                    f"{tag.upper()}#{int(rec['idx']):03d} {rec['width']}x{rec['height']} {str(rec['sha256_crop'])[:8]}",
                )
                for rec in chunk
            ]
            render_sheet(tiles, rf_dir / f"{tag}_native_{s_idx:02d}.jpg", cols=4, tile=320, mode="native")
            render_sheet(tiles, rf_dir / f"{tag}_384_{s_idx:02d}.jpg", cols=4, tile=384, mode="384")

    meta = [{k: v for k, v in rec.items() if k != "abs_path"} for rec in rf_records]
    with (rf_dir / "inventory.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"Rendered {len(batches)} bapari_ylc sheets (227 images) and "
        f"{sum((len(by_tag[t]) + 19) // 20 for t in ('bs', 'sls', 'ylc')) * 2} roboflow_488 sheets (488 images)."
    )


def verify_decisions() -> None:
    # Verify bapari_ylc CSV
    bapari_expected = {r["sha256"]: r for r in load_bapari_ylc()}
    with BAPARI_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == ["sha256", "split", "group", "split_block", "path", "qa_verdict", "qa_reason"]
        b_rows = list(reader)
    assert len(b_rows) == 227, f"bapari rows={len(b_rows)}"
    assert {r["sha256"] for r in b_rows} == set(bapari_expected), "bapari sha256 mismatch"
    group_verdicts: dict[str, set[str]] = defaultdict(set)
    for r in b_rows:
        exp = bapari_expected[r["sha256"]]
        assert r["split"] == exp["split"] and r["group"] == exp["group"]
        assert r["split_block"] == exp["split_block"] and r["path"] == exp["path"]
        assert r["qa_verdict"] in {"keep", "drop"}, f"bad verdict {r['qa_verdict']}"
        assert r["qa_reason"].strip(), f"empty reason for {r['sha256']}"
        group_verdicts[r["group"]].add(r["qa_verdict"])
    split_groups = {g: vs for g, vs in group_verdicts.items() if len(vs) > 1}
    assert not split_groups, f"Split groups detected: {split_groups}"

    # Verify roboflow_488 CSV
    rf_expected = {str(r["sha256_crop"]): r for r in load_roboflow_488()}
    with RF_CSV.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "path",
            "sha256_crop",
            "width",
            "height",
            "source",
            "source_version",
            "class_id",
            "assigned_domain",
            "qa_verdict",
            "qa_reason",
            "license",
            "attribution",
        ]
        rf_rows = list(reader)
    assert len(rf_rows) == 488, f"rf rows={len(rf_rows)}"
    assert {r["sha256_crop"] for r in rf_rows} == set(rf_expected), "rf sha256_crop mismatch"
    for r in rf_rows:
        exp = rf_expected[r["sha256_crop"]]
        assert r["path"] == exp["path"]
        assert int(r["width"]) == exp["width"] and int(r["height"]) == exp["height"]
        assert r["source"] == exp["source"] and r["source_version"] == exp["source_version"]
        assert r["class_id"] == exp["class_id"] and r["class_id"] != "healthy"
        assert r["license"] == exp["license"] and r["attribution"] == exp["attribution"]
        assert r["qa_verdict"] in {"keep", "quarantine"}, f"bad rf verdict {r['qa_verdict']}"
        assert r["qa_reason"].strip(), f"empty rf reason for {r['path']}"
        if r["source"] == "ict_designed":
            assert r["assigned_domain"] in {"greenhouse", "controlled", "quarantine"}
            if r["qa_verdict"] == "quarantine":
                assert r["assigned_domain"] == "quarantine"
            else:
                assert r["assigned_domain"] in {"greenhouse", "controlled"}
        else:
            assert r["assigned_domain"] in {"field", "quarantine"}
            if r["qa_verdict"] == "quarantine":
                assert r["assigned_domain"] == "quarantine"
            else:
                assert r["assigned_domain"] == "field"

    print("VERIFICATION PASSED:")
    print("  bapari_ylc:", Counter((r["split"], r["qa_verdict"]) for r in b_rows))
    print(
        "  roboflow_488:",
        Counter((r["source"], r["class_id"], r["assigned_domain"], r["qa_verdict"]) for r in rf_rows),
    )


def render_recheck() -> None:
    """Render exact ImageOps.pad 384px sheets (all 488) + true 1:1 unscaled native sheets (all 253 kept)."""
    rf_records = load_roboflow_488()
    with RF_CSV.open("r", encoding="utf-8", newline="") as f:
        kept_shas = {r["sha256_crop"] for r in csv.DictReader(f) if r["qa_verdict"] == "keep"}

    out_dir = SHEETS_ROOT / "roboflow_488_eval_pad"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_tag: dict[str, list[dict[str, object]]] = defaultdict(list)
    kept_by_tag: dict[str, list[dict[str, object]]] = defaultdict(list)
    quar_by_tag: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rec in rf_records:
        tag = str(rec["tag"])
        by_tag[tag].append(rec)
        if str(rec["sha256_crop"]) in kept_shas:
            kept_by_tag[tag].append(rec)
        else:
            quar_by_tag[tag].append(rec)

    pad_sheets: list[str] = []
    native_kept_sheets: list[str] = []
    native_quar_sheets: list[str] = []
    for tag in ("bs", "sls", "ylc"):
        for s_idx, start in enumerate(range(0, len(by_tag[tag]), 20), 1):
            chunk = by_tag[tag][start : start + 20]
            tiles = [
                (
                    Path(str(rec["abs_path"])),
                    f"{tag.upper()}#{int(rec['idx']):03d} {rec['width']}x{rec['height']} {str(rec['sha256_crop'])[:8]}",
                )
                for rec in chunk
            ]
            sp = out_dir / f"{tag}_pad384_{s_idx:02d}.jpg"
            render_sheet(tiles, sp, cols=4, tile=384, mode="384")
            pad_sheets.append(sp.relative_to(REPO_ROOT).as_posix())

        for split_label, recs_list, sink in (
            ("kept", kept_by_tag[tag], native_kept_sheets),
            ("quarantined", quar_by_tag[tag], native_quar_sheets),
        ):
            for stale in out_dir.glob(f"{tag}_{split_label}_native1to1_*.jpg"):
                stale.unlink()
            chunks: list[list[dict[str, object]]] = []
            cur: list[dict[str, object]] = []
            for rec in recs_list:
                cand = cur + [rec]
                max_side = max(max(int(r["width"]), int(r["height"])) for r in cand)
                cols = 2 if max_side > 2200 else min(4, len(cand))
                rows = (len(cand) + cols - 1) // cols
                px = (cols * max_side) * (rows * (max_side + 22))
                if cur and (len(cand) > 16 or px > 85_000_000):
                    chunks.append(cur)
                    cur = [rec]
                else:
                    cur = cand
            if cur:
                chunks.append(cur)
            for s_idx, chunk in enumerate(chunks, 1):
                max_side = max(max(int(r["width"]), int(r["height"])) for r in chunk)
                cols = 2 if max_side > 2200 else min(4, len(chunk))
                tiles = [
                    (
                        Path(str(rec["abs_path"])),
                        f"{tag.upper()}#{int(rec['idx']):03d} {rec['width']}x{rec['height']} {str(rec['sha256_crop'])[:8]}",
                    )
                    for rec in chunk
                ]
                sp = out_dir / f"{tag}_{split_label}_native1to1_{s_idx:02d}.jpg"
                render_sheet(tiles, sp, cols=cols, tile=max_side, mode="native_1to1")
                sink.append(sp.relative_to(REPO_ROOT).as_posix())

    print(
        f"Rendered {len(pad_sheets)} pad384 sheets (488 images), "
        f"{len(native_kept_sheets)} kept 1:1 native sheets ({len(kept_shas)} images), and "
        f"{len(native_quar_sheets)} quarantined 1:1 native sheets ({488 - len(kept_shas)} images) — 0 downscaled."
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "render-recheck", "verify"])
    args = ap.parse_args()
    if args.cmd == "render":
        render_all()
    elif args.cmd == "render-recheck":
        render_recheck()
    else:
        verify_decisions()


if __name__ == "__main__":
    main()
