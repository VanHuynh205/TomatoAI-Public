"""Contact sheets and decision CSVs for G2-Fruit v3 label adjudication.

Usage:
    python -m ai.fruit_review_sheets --sources P --classes P --base-dir . \
        --source ID [--source ID] --class CID --out DIR [--sample N --seed S] \
        [--tfdd-raw-dir P]

Each review cell is the exact crop the build will write. Fill ``decision``
(keep/exclude/uncertain), ``reason`` and ``reviewer`` in ``review.csv``, then
copy it to ``infra/data/fruit-v3/exclusions/``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw

from ai.prepare_fruit import (
    _BuildRecord,
    _det_hash,
    _render_png_bytes,
    collect_fruit_records,
    load_classes_config,
    load_sources_config,
)

REVIEW_HEADER = (
    "sheet",
    "cell",
    "source",
    "original_sha256",
    "box_index",
    "decision",
    "reason",
    "reviewer",
)
_CELL = 200
_LABEL_H = 16


def write_review_pack(
    records: Sequence[_BuildRecord],
    out_dir: Path,
    *,
    per_sheet: int = 24,
    cols: int = 6,
) -> Path:
    """Write ``sheet-NNN.png`` contact sheets and an empty-decision ``review.csv``.

    One cell per ``(source, original_sha256, box_index)``; repeated keys are dropped.
    """
    unique: list[_BuildRecord] = []
    seen: set[tuple[str, str, int | None]] = set()
    for rec in records:
        key = (rec.source, rec.original_sha256, rec.box_index)
        if key not in seen:
            seen.add(key)
            unique.append(rec)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_per_sheet = -(-per_sheet // cols)
    csv_path = out_dir / "review.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(REVIEW_HEADER)
        for start in range(0, len(unique), per_sheet):
            sheet_no = start // per_sheet + 1
            sheet = Image.new(
                "RGB", (cols * _CELL, rows_per_sheet * (_CELL + _LABEL_H)), "white"
            )
            draw = ImageDraw.Draw(sheet)
            for cell, rec in enumerate(unique[start : start + per_sheet]):
                with Image.open(io.BytesIO(_render_png_bytes(rec.loader))) as img:
                    thumb = img.convert("RGB")
                thumb.thumbnail((_CELL - 4, _CELL - 4))
                x, y = (cell % cols) * _CELL, (cell // cols) * (_CELL + _LABEL_H)
                sheet.paste(thumb, (x + 2, y + 2))
                draw.text((x + 3, y + _CELL), f"{sheet_no}-{cell}", fill="red")
                writer.writerow(
                    [
                        sheet_no,
                        cell,
                        rec.source,
                        rec.original_sha256,
                        "" if rec.box_index is None else rec.box_index,
                        "",
                        "",
                        "",
                    ]
                )
            sheet.save(out_dir / f"sheet-{sheet_no:03d}.png")
    return csv_path


def _sample_by_group(
    records: Sequence[_BuildRecord], n: int, seed: str
) -> list[_BuildRecord]:
    """First record of each of ``n`` groups, chosen by a seeded hash of the group name."""
    first: dict[str, _BuildRecord] = {}
    for rec in records:
        first.setdefault(rec.group, rec)
    picked = sorted(first, key=lambda g: (_det_hash(seed, g), g))[:n]
    return [first[g] for g in picked]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--classes", required=True, type=Path)
    parser.add_argument("--base-dir", default=Path("."), type=Path)
    parser.add_argument("--source", required=True, action="append", dest="source_ids")
    parser.add_argument("--class", required=True, dest="class_id")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sample", default=None, type=int)
    parser.add_argument("--seed", default="g2-fruit-v3")
    parser.add_argument("--tfdd-raw-dir", default=None, type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)

    classes, deferred = load_classes_config(args.classes)
    sources = load_sources_config(args.sources)
    unknown = sorted(set(args.source_ids) - set(sources))
    if unknown:
        parser.error(f"unknown source: {', '.join(unknown)}")
    records, skipped = collect_fruit_records(
        {sid: sources[sid] for sid in args.source_ids},
        base_dir=args.base_dir,
        active_classes=set(classes),
        deferred_classes=set(deferred),
        tfdd_raw_dir=args.tfdd_raw_dir,
    )
    records = [r for r in records if r.class_id == args.class_id]
    if args.sample is not None:
        records = _sample_by_group(records, args.sample, args.seed)
    csv_path = write_review_pack(records, args.out)
    print(
        json.dumps(
            {
                "event": "fruit_review_pack",
                "review_csv": str(csv_path),
                "records": len(records),
                "skipped": dict(skipped),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
