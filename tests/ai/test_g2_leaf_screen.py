import ast
import csv
import io
import tarfile
from collections import Counter
from hashlib import sha256
from importlib import import_module, util
from io import BytesIO
from pathlib import Path
from types import ModuleType
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

from ai.contracts import CLASSES


def _screen() -> ModuleType:
    assert util.find_spec("ai.g2_leaf_screen"), "G2 leaf screen is not implemented"
    return import_module("ai.g2_leaf_screen")


def _encode(image: Image.Image, **metadata: Any) -> bytes:
    out = BytesIO()
    image.save(out, "PNG", **metadata)
    return out.getvalue()


def _scene(seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (460, 360), (51, 115, 73))
    draw = ImageDraw.Draw(image)
    for _ in range(170):
        x, y = rng.integers(0, (425, 325))
        dx, dy = rng.integers(6, 35, size=2)
        color = tuple(int(c) for c in rng.integers(15, 250, size=3))
        draw.ellipse((x, y, x + dx, y + dy), fill=color)
    return image


def test_hashes_distinguish_bytes_pixels_and_mirrored_rotated_candidates() -> None:
    audit = _screen()
    image = _scene(24)
    exif = Image.Exif()
    exif[274] = 6
    full = _encode(image)
    oriented = _encode(image.transpose(Image.Transpose.ROTATE_90), exif=exif)
    transformed = _encode(ImageOps.mirror(image).transpose(Image.Transpose.ROTATE_90))
    fp = audit.fingerprint(full)
    same = audit.fingerprint(oriented)
    transformed_fp = audit.fingerprint(transformed)
    assert fp.byte_sha256 == sha256(full).hexdigest() != same.byte_sha256
    assert fp.pixel_sha256 == same.pixel_sha256 != transformed_fp.pixel_sha256
    assert fp.pixel_sha256 == sha256(b"RGB\x00460x360\x00" + image.tobytes()).hexdigest()
    index = audit.HashIndex([fp, same, audit.fingerprint(_encode(_scene(91)))])
    transformed_hits = index.matches(transformed_fp)
    assert {row["index"] for row in transformed_hits} == {0, 1}
    hit = index.matches(fp)
    assert hit[0]["byte"] is True and hit[1]["pixel"] is True
    assert hit[1]["byte"] is False


def test_geometry_finds_mirrored_recrop_but_not_an_independent_scene() -> None:
    pytest.importorskip("cv2")
    audit = _screen()
    image = _scene(38)
    crop = ImageOps.mirror(image.crop((108, 62, 396, 307))).resize((230, 196))
    query = audit.geometry_features(_encode(crop))
    mirror = audit.geometry_features(_encode(image), mirror=True)
    other = audit.geometry_features(_encode(_scene(2)), mirror=True)
    match = audit.crop_evidence(query, mirror)
    assert match is not None and match["inliers"] >= 15
    assert audit.crop_evidence(query, other) is None


def test_quarantine_propagates_across_groups_and_marks_label_conflicts() -> None:
    audit = _screen()
    rows = [
        {"source": "demo", "group": "p01", "class_id": "healthy"},
        {"source": "demo", "group": "p01", "class_id": "healthy"},
        {"source": "new", "group": "r02", "class_id": "bacterial_spot"},
        {"source": "new", "group": "r02", "class_id": ""},
        {"source": "other", "group": "r02", "class_id": ""},
    ]
    decisions = audit.quarantine_components(rows, [(0, 2)])
    assert set(decisions) == {0, 1, 2, 3}
    assert len({v["component"] for v in decisions.values()}) == 1
    assert all(v["label_conflict"] for v in decisions.values())


def test_archive_rejects_unsafe_member_names(tmp_path: Path) -> None:
    audit = _screen()
    archive = tmp_path / "test.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("../escape.png", b"not an image")
    with ZipFile(archive) as z, pytest.raises(ValueError, match="unsafe member"):
        audit.validate_zip(z)
    assert not (tmp_path.parent / "escape.png").exists()


def test_audit_records_original_byte_match_and_does_not_mistake_it_for_staged_bytes(tmp_path: Path) -> None:
    audit = _screen()
    image = _scene(24)
    source = _encode(image)
    reencoded = _encode(image.resize((320, 250)))
    reference_zip = tmp_path / "dev.zip"
    with ZipFile(reference_zip, "w") as z:
        z.writestr("data/images/a.png", reencoded)
    left = audit.ImageRow(
        "g2_dev", reference_zip, "data/images/a.png", "train", "provider", "healthy", "g1",
        expected_sha256=sha256(reencoded).hexdigest(), original_sha256=sha256(source).hexdigest(),
    )
    source_path = tmp_path / "source.png"
    source_path.write_bytes(source)
    right = audit.ImageRow("candidate", source_path, "source.png", "candidate", "new", "late_blight", "")
    out = tmp_path / "report"
    audit.run_hash_screen([left, right], reference_count=1, output=out, root=tmp_path)
    with (out / "pairs.csv").open(newline="", encoding="utf-8") as f:
        hit, = list(csv.DictReader(f))
    assert "computed_to_recorded_original_byte" in hit["methods"]
    assert "member_byte_equal" not in hit["methods"]
    assert hit["label_disagreement"] == "true"
    with (out / "images.csv").open(newline="", encoding="utf-8") as f:
        assert {r["decision"] for r in csv.DictReader(f)} == {"quarantine_label_conflict"}
    with pytest.raises(FileExistsError):
        audit.run_hash_screen([left, right], reference_count=1, output=out, root=tmp_path)


def test_tar_reader_keeps_duplicate_basenames_separate_and_refuses_links() -> None:
    audit = _screen()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name in ("test/healthy/a.png", "test/early_blight/a.png"):
            info = tarfile.TarInfo(name)
            info.size = 3
            archive.addfile(info, BytesIO(b"xyz"))
        info = tarfile.TarInfo("test/healthy/link.png")
        info.type = tarfile.SYMTYPE
        info.linkname = "a.png"
        archive.addfile(info)
    stream.seek(0)
    images = audit.tar_images(stream)
    assert next(images) == ("test/healthy/a.png", b"xyz")
    assert next(images) == ("test/early_blight/a.png", b"xyz")
    with pytest.raises(ValueError, match="non-regular"):
        next(images)


def test_same_split_edge_preserves_the_quarantine_chain(tmp_path: Path) -> None:
    audit = _screen()
    corpus = tmp_path / "historical.zip"
    rows = [
        audit.ImageRow("g2_dev", corpus, "a.png", "train", "sample", "healthy", "a"),
        audit.ImageRow("g2_dev", corpus, "b.png", "train", "sample", "healthy", "b"),
        audit.ImageRow("demo", corpus, "c.png", "candidate", "new", "bacterial_spot", "c"),
    ]
    bytes_ = [str(i) * 64 for i in range(3)]
    fp = [
        audit.Fingerprint(tag, str(i + 4) * 64, 40, 40, (value,) * 8)
        for i, (tag, value) in enumerate(zip(bytes_, (0x00, 0x0F, 0xFF), strict=True))
    ]
    pairs = audit.hash_pairs(rows, fp, bytes_)
    assert {(p["left"], p["right"]) for p in pairs} == {(0, 1), (1, 2)}
    assert {r["decision"] for r in audit.decision_columns(rows, pairs, set())} == {
        "quarantine_label_conflict"
    }


def test_sheikh_zip_late_blight_join_uses_casefold_but_skips_fruit(tmp_path: Path) -> None:
    audit = import_module("ai.g2_leaf_audit")
    source = tmp_path / "source.zip"
    with ZipFile(source, "w") as archive:
        archive.writestr("Resize Dataset/Late Blight Leaf/a.png", b"fixture")
        archive.writestr("Resize Dataset/Healthy Fruits/a.png", b"fixture")
    metadata = tmp_path / "metadata.csv"
    metadata.write_text("Class_Label,File_Name,Object_ID\nLate Blight leaf,a.png,object7\n", encoding="utf-8")
    row, = audit._sheikh_rows(source, metadata, tmp_path)
    assert row.member == "Resize Dataset/Late Blight Leaf/a.png"
    assert row.class_id == "late_blight" and row.group == "object7"


def test_matching_reverse_orientation_keeps_the_correct_side_and_distance(tmp_path: Path) -> None:
    audit = _screen()
    rows = [audit.ImageRow("fixture", tmp_path / "source.zip", f"{i}.png", "candidate", "demo", "", "") for i in range(2)]
    fp = [
        audit.Fingerprint("a", "1", 40, 40, (0,) * 8),
        audit.Fingerprint("b", "2", 40, 40, (255, 0, 0, 255, 255, 255, 255, 255)),
    ]
    pair, = audit.hash_pairs(rows, fp, ["a", "b"])
    assert pair["dhash_distance"] == 0
    assert pair["orientation"] in {"right:flip_lr", "right:flip_tb"}


def test_multilabel_capture_block_does_not_create_a_duplicate_label_conflict() -> None:
    audit = _screen()
    rows = [
        {"source": "demo", "split_block": "site", "class_id": "healthy"},
        {"source": "demo", "split_block": "site", "class_id": "bacterial_spot"},
        {"source": "new", "class_id": "healthy"},
        {"source": "new", "class_id": "bacterial_spot"},
    ]
    decisions = audit.quarantine_components(rows, [(0, 2), (1, 3)])
    assert set(decisions) == {0, 1, 2, 3}
    assert all(not v["label_conflict"] for v in decisions.values())


def test_local_intake_catalog_keeps_source_pins_and_capture_hints(tmp_path: Path) -> None:
    audit = import_module("ai.g2_leaf_audit")
    fixtures = {
        "hossain_session_hints": "path,sha256,session_hint\nh.png,bbb,session-1\n",
        "hossain_image_pins_metadata": "path,sha256,publisher_label\nh.png,bbb,Bacterial Spot\n",
        "bapari_image_pins_metadata": "path,sha256,class_id,capture_group_candidate,split_block\nb.png,ccc,healthy,burst-1,site-1\n",
        "inat_image_pins_metadata": "path,sha256,class_id,photo_license,group_hint\ni.png,aaa,spider_mites,cc-by,observation-1\n",
        "rutgers_image_pin_metadata": "path,sha256,class_id,rights_status\nr.png,ddd,bacterial_spot,review_required\n",
    }
    paths = {}
    for key, value in fixtures.items():
        paths[key] = tmp_path / f"{key}.csv"
        paths[key].write_text(value, encoding="utf-8")
    rows = {row.corpus: row for row in audit._local_intake_rows(paths, tmp_path)}
    assert set(rows) == {"bapari", "hossain", "inat", "rutgers"}
    assert rows["bapari"].split_block == "site-1"
    assert rows["hossain"].group == "session-1"
    assert rows["inat"].rights == "cc-by" and rows["inat"].expected_sha256 == "aaa"
    assert rows["inat"].group == "observation-1"


def test_bounded_geometry_keeps_hash_quarantine_and_records_unselected_rows(tmp_path: Path) -> None:
    screen = _screen()
    geometry = import_module("ai.g2_leaf_geometry")
    image = _scene(38)
    crop = ImageOps.mirror(image.crop((108, 62, 396, 307))).resize((230, 196))
    rows, records = [], []
    for idx, (source, split, contents) in enumerate([
        ("historical", "train", _encode(image)),
        ("intake", "candidate", _encode(crop)),
        ("intake", "candidate", _encode(_scene(2))),
        ("intake", "candidate", _encode(_scene(91))),
    ]):
        file = tmp_path / f"{idx}.png"
        file.write_bytes(contents)
        rows.append(screen.ImageRow(source, file, file.name, split, source, "healthy", ""))
        records.append({"id": str(idx), "byte_sha256": sha256(contents).hexdigest(), "error": ""})
    records[2]["byte_sha256"] = "0" * 64  # Do not decode a changed source.
    pairs = [
        {"left": "0", "right": "1", "methods": "orientation_dhash128_le4"},
        {"left": "0", "right": "2", "methods": "orientation_dhash128_le4"},
    ]
    image_rows, pair_rows, summary = geometry.screen_pairs(rows, records, pairs, buffered={})
    assert summary["selected_pairs"] == 2
    assert pair_rows[0]["geometry_status"] in {"matched_candidate", "no_match_at_threshold"}
    assert pair_rows[1]["geometry_status"] == "feature_unavailable"
    assert image_rows[2]["decision"] == "quarantine_connected_match"
    assert image_rows[3]["geometry_status"] == "not_selected"


def test_v4_evaluator_reports_garden_mites_without_plantvillage() -> None:
    # The archived script imports removed modules, so only its two pure functions are loaded.
    path = Path(__file__).resolve().parents[2] / (
        "docs/progress/2026-11-30-g2-leaf-v4/eval_v4_diag_ep30.py"
    )
    wanted = {"compute_macro_f1", "eval_test_rar"}
    body: list[ast.stmt] = [
        node
        for node in ast.parse(path.read_text(encoding="utf-8")).body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted)
        or (isinstance(node, ast.ImportFrom) and node.module == "__future__")
    ]
    scope: dict[str, Any] = {
        "Any": Any,
        "CLASSES": CLASSES,
        "TOMATO_CLASSES": CLASSES[:-1],
        "Counter": Counter,
    }
    exec(compile(ast.Module(body, type_ignores=[]), str(path), "exec"), scope)  # noqa: S102
    rows = [
        {
            "rar_member": f"mite-{index}",
            "tag": "L",
            "class_id": "spider_mites",
            "raw_top1": "leaf_mold" if 14 <= index < 19 else "spider_mites",
            "status": "ok",
            "served": "spider_mites",
        }
        for index in range(34)
    ]
    garden = {f"mite-{index}" for index in range(19)}
    result = scope["eval_test_rar"](rows, garden, garden)
    assert result["field_spider_mites_L_19"]["n"] == 19
    assert result["field_spider_mites_L_19"]["raw_correct"] == 14
    assert result["tag_L_per_class"]["spider_mites"]["raw_correct"] == 29
