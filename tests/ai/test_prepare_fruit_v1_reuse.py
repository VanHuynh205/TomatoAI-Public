"""Regression checks for carrying the locked v1 fruit data into a v2 build."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest
from PIL import Image

from ai.prepare_fruit import MANIFEST_COLUMNS, _verified_v1_bundle, run_build


def _png(color: int) -> bytes:
    buf = io.BytesIO()
    with Image.new("RGB", (20, 20), (color, 25, 61)) as im:
        im.save(buf, format="PNG", compress_level=0)
    return buf.getvalue()


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path, bytes]:
    classes = tmp_path / "classes.json"
    classes.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "class_ids": ["fruit_healthy", "not_tomato_fruit"],
                "deferred": {},
            }
        ),
        encoding="utf-8",
    )
    path = tmp_path / "new" / "Healthy"
    path.mkdir(parents=True)
    (path / "new.png").write_bytes(_png(3))
    sources = tmp_path / "sources.json"
    sources.write_text(
        json.dumps(
            {
                "new": {
                    "kind": "folder",
                    "role": "test",
                    "doi": "fixture",
                    "license": "CC BY 4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "attribution": "fixture",
                    "domain": "other",
                    "raw_dir": "new",
                    "label_map": {"Healthy": "fruit_healthy"},
                }
            }
        ),
        encoding="utf-8",
    )
    v1 = tmp_path / "v1"
    v1.mkdir()
    all_rows = []
    digests = {}
    old_test_png = _png(9)
    for filename, header_name, examples in (
        (
            "g2-fruit-data.zip",
            "manifest.csv",
            [("not_tomato_fruit", "train", c) for c in (4, 5, 6, 7)],
        ),
        (
            "g2-fruit-test.zip",
            "test.csv",
            [("fruit_healthy", "test", 9)],
        ),
    ):
        rows = []
        with ZipFile(v1 / filename, "w") as archive:
            for cls, split, color in examples:
                payload = _png(color)
                digest = hashlib.sha256(payload).hexdigest()
                member = f"images/fixture_{color}.png"
                archive.writestr(member, payload)
                rows.append(
                    {
                        "path": member,
                        "class_id": cls,
                        "split": split,
                        "source": "legacy",
                        "domain": "other",
                        "group": f"legacy:g{color}",
                        "sha256": digest,
                        "original_sha256": hashlib.sha256(bytes([color])).hexdigest(),
                        "license": "CC BY 4.0",
                    }
                )
            buf = io.StringIO(newline="")
            writer = csv.DictWriter(buf, MANIFEST_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            archive.writestr(header_name, buf.getvalue())
        digests[filename] = hashlib.sha256((v1 / filename).read_bytes()).hexdigest()
        all_rows.extend(rows)
    (v1 / "bundle-hashes.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": "g2-fruit-v1",
                "classes": ["fruit_healthy", "not_tomato_fruit"],
                "files_sha256": digests,
            }
        ),
        encoding="utf-8",
    )
    manifest = tmp_path / "v1.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)
    return sources, classes, manifest, v1, old_test_png


def _build(
    tmp_path: Path, sources: Path, classes: Path, manifest: Path, v1: Path
) -> dict[str, Any]:
    empty_root = tmp_path / "empty"
    empty_root.mkdir(exist_ok=True)
    return run_build(
        sources,
        tmp_path / "v2",
        classes_path=classes,
        base_dir=tmp_path,
        leaf_manifest=tmp_path / "not-used.csv",
        leaf_data_root=empty_root,
        negative_limit=0,
        seed="g2-fruit-v2",
        v1_manifest=manifest,
        v1_bundle_dir=v1,
        min_test_groups=1,
    )


def test_build_carries_v1_test_png_bytes_into_train_val(tmp_path: Path) -> None:
    sources, classes, manifest, v1, old_test_png = _fixture(tmp_path)
    result = _build(tmp_path, sources, classes, manifest, v1)
    old_sha = hashlib.sha256(old_test_png).hexdigest()
    with ZipFile(result["data_zip"]) as archive:
        rows = list(csv.DictReader(archive.read("manifest.csv").decode().splitlines()))
        (moved,) = [r for r in rows if r["sha256"] == old_sha]
        assert moved["split"] in {"train", "val_select", "val_calib"}
        assert moved["group"] == "legacy:g9"
        assert archive.read(moved["path"]) == old_test_png
    with ZipFile(result["test_zip"]) as archive:
        rows = list(csv.DictReader(archive.read("test.csv").decode().splitlines()))
        assert old_sha not in {r["sha256"] for r in rows}
        assert {r["source"] for r in rows} == {"legacy", "new"}


@pytest.mark.parametrize("corruption", ["archive", "manifest"])
def test_build_refuses_unverified_v1_reuse(tmp_path: Path, corruption: str) -> None:
    sources, classes, manifest, v1, _ = _fixture(tmp_path)
    if corruption == "archive":
        with (v1 / "g2-fruit-test.zip").open("ab") as f:
            f.write(b"unexpected trailer")
    else:
        data = manifest.read_text(encoding="utf-8")
        manifest.write_text(data.replace("legacy:g9", "legacy:fake"), encoding="utf-8")
    with pytest.raises(ValueError, match="v1.+(SHA-256|manifest)"):
        _build(tmp_path, sources, classes, manifest, v1)
    assert not (tmp_path / "v2" / "g2-fruit-data.zip").exists()


def test_refuses_a_v2_output_that_targets_locked_v1_folder(tmp_path: Path) -> None:
    sources, classes, manifest, v1, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="output.*v1 bundle"):
        run_build(
            sources,
            v1,
            classes_path=classes,
            base_dir=tmp_path,
            leaf_manifest=tmp_path / "not-used.csv",
            leaf_data_root=tmp_path,
            negative_limit=0,
            seed="g2-fruit-v2",
            v1_manifest=manifest,
            v1_bundle_dir=v1,
            min_test_groups=1,
        )
    rows, _, _ = _verified_v1_bundle(
        v1, manifest, ("fruit_healthy", "not_tomato_fruit")
    )
    assert len(rows) == 5
