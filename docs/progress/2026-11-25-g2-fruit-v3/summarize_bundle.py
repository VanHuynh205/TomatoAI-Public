"""Print support Markdown from packaged manifests; optionally write two crop sheets.

Usage: python -I summarize_bundle.py BUNDLE [--provisional BUNDLE] [--crops NEW_DIR]
Run verify_v3.py separately: this report generator does not verify integrity.
"""

from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_v3 import ARCHIVES, COMPONENT_FIELDS, _group_components, observed_support


def manifests(bundle: Path) -> list[dict[str, str]]:
    rows = []
    for name, member, _ in ARCHIVES:
        with (
            ZipFile(bundle / name) as archive,
            io.TextIOWrapper(
                archive.open(member), encoding="utf-8", newline=""
            ) as text,
        ):
            rows.extend(csv.DictReader(text))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--provisional", type=Path)
    parser.add_argument("--crops", type=Path)
    args = parser.parse_args()
    rows = manifests(args.bundle)
    reps = _group_components(rows, COMPONENT_FIELDS, merge_hash_fields=True)
    support = observed_support(rows)
    archived = observed_support(manifests(args.provisional)) if args.provisional else {}
    by_domain: dict[tuple[str, str], set[str]] = defaultdict(set)
    by_source: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        cid, source, domain, group = (
            row[k] for k in ("class_id", "source", "domain", "group")
        )
        split = "test" if row["split"] == "test" else "trainval"
        by_source[cid, source, split].add(reps[group])
        if split == "trainval":
            by_domain[cid, domain].add(reps[group])
    print(
        "| `class_id` | trainval | test | quyết định | cờ |\n| --- | ---: | ---: | --- | --- |"
    )
    for cid, (tv, test) in sorted((archived | support).items()):
        flags = []
        if cid not in support:
            assert tv < 20, f"unexpected class removed: {cid}"
            flags.append("provisional")
        else:
            if (
                len(
                    {s for c, s, split in by_source if c == cid and split == "trainval"}
                )
                == 1
            ):
                flags.append("single_source")
            if any(c == cid and len(gs) > 0.9 * tv for (c, _), gs in by_domain.items()):
                flags.append("domain_confounded")
        decision = "deferred" if tv < 20 else "report-only" if test < 10 else "active"
        print(f"| `{cid}` | {tv} | {test} | {decision} | {', '.join(flags) or '—'} |")
    print(
        "\n## Nhóm theo nguồn\n\n| Lớp | Nguồn | Train/val | Test |\n| --- | --- | ---: | ---: |"
    )
    for cid, source in sorted({(c, s) for c, s, _ in by_source}):
        print(
            f"| {cid} | {source} | {len(by_source[cid, source, 'trainval'])} | {len(by_source[cid, source, 'test'])} |"
        )
    print(
        "\n## Domain của nhóm train/val\n\n| Lớp | Domain | Nhóm | Tỷ lệ |\n| --- | --- | ---: | ---: |"
    )
    for (cid, domain), groups in sorted(by_domain.items()):
        print(
            f"| {cid} | {domain} | {len(groups)} | {len(groups) / support[cid][0]:.2%} |"
        )
    if args.crops:
        args.crops.mkdir(exist_ok=False, parents=True)
        with (
            ZipFile(args.bundle / ARCHIVES[0][0]) as archive,
            (args.crops / "cells.csv").open(
                "x", newline="", encoding="utf-8"
            ) as output,
        ):
            writer = csv.writer(output)
            writer.writerow(["sheet", "cell", "path", "group", "original_sha256"])
            for cid in ("fruit_early_blight", "fruit_blossom_end_rot"):
                candidates = {
                    reps[r["group"]]: r
                    for r in rows
                    if r["class_id"] == cid
                    and r["source"] == "roboflow_1501_v2"
                    and r["split"] == "train"
                }
                selected = random.Random(7).sample(
                    sorted(candidates), min(24, len(candidates))
                )
                assert selected, cid
                sheet = Image.new(
                    "RGB", (1200, 216 * ((len(selected) + 5) // 6)), "white"
                )
                draw = ImageDraw.Draw(sheet)
                for i, g in enumerate(selected):
                    r = candidates[g]
                    x, y = (i % 6) * 200, (i // 6) * 216
                    with archive.open(r["path"]) as stream, Image.open(stream) as raw:
                        size = raw.size
                        image = raw.convert("RGB")
                        image.thumbnail((196, 196))
                        sheet.paste(image, (x + 2, y + 2))
                    draw.text(
                        (x + 2, y + 199), f"{i}: {size[0]}x{size[1]}", fill="black"
                    )
                    writer.writerow([cid, i, r["path"], g, r["original_sha256"]])
                sheet.save(args.crops / f"{cid}.png")


if __name__ == "__main__":
    main()
