from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image

from ai.fruit_review_sheets import write_review_pack
from ai.prepare_fruit import _BuildRecord, _ImageLoader, load_exclusions


def _records(tmp_path: Path, count: int) -> list[_BuildRecord]:
    out = []
    for i in range(count):
        path = tmp_path / f"img_{i:02d}.png"
        Image.new("RGB", (40, 30), (i * 8, 100, 200 - i)).save(path)
        sha = f"{i:064x}"
        out.append(
            _BuildRecord(
                logical_path=f"src/{path.name}",
                class_id="fruit_healthy",
                source="src",
                domain="other",
                group=f"src:{sha}",
                sha256=sha,
                original_sha256=sha,
                license="CC BY 4.0",
                loader=_ImageLoader(kind="file", path=path),
                box_index=0,
            )
        )
    return out


def _rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_write_review_pack_layout(tmp_path: Path) -> None:
    records = _records(tmp_path, 30)
    csv_path = write_review_pack(records + records[:2], tmp_path / "pack")
    rows = _rows(csv_path)
    assert len(rows) == 30
    assert list(rows[0]) == [
        "sheet",
        "cell",
        "source",
        "original_sha256",
        "box_index",
        "decision",
        "reason",
        "reviewer",
    ]
    assert len({(r["sheet"], r["cell"]) for r in rows}) == 30
    assert {r["sheet"] for r in rows} == {"1", "2"}
    assert all(r["decision"] == r["reason"] == r["reviewer"] == "" for r in rows)
    sheets = sorted(p.name for p in (tmp_path / "pack").glob("sheet-*.png"))
    assert sheets == ["sheet-001.png", "sheet-002.png"]


def test_review_csv_rejected_until_decided(tmp_path: Path) -> None:
    csv_path = write_review_pack(_records(tmp_path, 3), tmp_path / "pack")
    with pytest.raises(ValueError, match="decision"):
        load_exclusions([csv_path])
