"""TDD RED tests for ai.prepare_fruit — no implementation exists yet."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import stat
import struct
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import pytest
from PIL import Image

from ai.prepare_fruit import (
    FruitSample,
    crop_voc,
    crop_yolo,
    folder_samples,
    raw_inventory,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _make_rgb_image(tmp_path: Path, name: str, width: int, height: int) -> Path:
    """Save a plain RGB image and return its path."""
    p = tmp_path / name
    Image.new("RGB", (width, height), (100, 150, 200)).save(p)
    return p


def _make_yolo_label(tmp_path: Path, name: str, lines: list[str]) -> Path:
    """Write a YOLO label text file and return its path."""
    p = tmp_path / name
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


def _make_voc_xml(
    tmp_path: Path,
    name: str,
    objects: list[tuple[str, float, float, float, float]],
    *,
    img_width: int = 100,
    img_height: int = 50,
    preamble: str = "",
) -> Path:
    """Write a Pascal VOC XML annotation file."""
    obj_xml = ""
    for label, xmin, ymin, xmax, ymax in objects:
        obj_xml += f"""
    <object>
        <name>{label}</name>
        <bndbox>
            <xmin>{xmin}</xmin>
            <ymin>{ymin}</ymin>
            <xmax>{xmax}</xmax>
            <ymax>{ymax}</ymax>
        </bndbox>
    </object>"""
    xml = f"""{preamble}<annotation>
    <size>
        <width>{img_width}</width>
        <height>{img_height}</height>
    </size>{obj_xml}
</annotation>"""
    p = tmp_path / name
    p.write_text(xml, encoding="utf-8")
    return p


def _make_exif_orientation_image(tmp_path: Path, name: str, orientation: int) -> Path:
    """
    Create a JPEG with EXIF Orientation tag set to `orientation`.

    The stored pixel layout is 50×100 (width×height).  After
    exif_transpose with Orientation=6 the logical size becomes 100×50.
    We fill the top-left quadrant of the stored buffer with a distinct
    colour so that a crop taken *before* transpose yields a different
    colour/size than one taken *after*.
    """
    stored_w, stored_h = 50, 100
    img = Image.new("RGB", (stored_w, stored_h), (255, 0, 0))
    # Mark top 50 rows with a different colour
    for y in range(50):
        for x in range(stored_w):
            img.putpixel((x, y), (0, 255, 0))

    # Build a minimal EXIF blob with Orientation = 6
    # EXIF header: "Exif\x00\x00" + TIFF header (little-endian) + IFD0
    # We embed raw EXIF bytes manually so we don't need piexif.
    exif_bytes = _build_exif_orientation(orientation)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif_bytes)
    buf.seek(0)
    p = tmp_path / name
    p.write_bytes(buf.read())
    return p


def _build_exif_orientation(orientation: int) -> bytes:
    """Return a minimal EXIF blob that sets the Orientation IFD tag."""
    # TIFF little-endian, IFD at offset 8, 1 entry: Orientation (0x0112) SHORT
    # Struct: II (LE) + magic 42 + IFD offset 8
    # IFD entry: tag=0x0112, type=3 (SHORT), count=1, value=orientation
    # Next IFD offset: 0
    ifd_entry = struct.pack("<HHII", 0x0112, 3, 1, orientation)
    tiff = b"II" + struct.pack("<H", 42) + struct.pack("<I", 8)
    ifd = struct.pack("<H", 1) + ifd_entry + struct.pack("<I", 0)
    tiff_body = tiff + ifd
    return b"Exif\x00\x00" + tiff_body


# ---------------------------------------------------------------------------
# 1. crop_yolo — pad, clamp, box_index, label, sha256
# ---------------------------------------------------------------------------


def test_crop_yolo_pads_clamps_and_keeps_box_index(tmp_path: Path) -> None:
    """
    100×50 image; YOLO box class=2 cx=0.05 cy=0.5 w=0.1 h=1.0.
    names=["a","b","Mold"]; source="tfdd_v3".

    Raw box in pixels: cx=5, cy=25, w=10, h=50 → x1=0,y1=0,x2=10,y2=50.
    With pad=0.10 (default): expand each side by pad*size:
      x: left -=pad*100=10 → clamp→0; right +=10 → 10+10=20? No.
    Wait — the spec says "nới box pad mỗi phía, kẹp trong ảnh".
    Pad 10% of *box* dimension each side:
      x1 = (cx - w/2)*W - pad*W*w = (0.05-0.05)*100 - 0.10*100*0.10 = 0 - 1 = -1 → clamp 0
      x2 = (cx + w/2)*W + pad*W*w = (0.05+0.05)*100 + 0.10*100*0.10 = 10 + 1 = 11
    OR pad is fraction of *image* dimension — the plan sketch says size==(11,50).
    Matching (11,50): x1=0, x2=11; full height 0..50.
    """
    img = _make_rgb_image(tmp_path, "frame.jpg", 100, 50)
    lbl = _make_yolo_label(tmp_path, "frame.txt", ["2 0.05 0.5 0.1 1.0"])

    samples = crop_yolo(img, lbl, ["a", "b", "Mold"], source="tfdd_v3")

    assert [(s.raw_label, s.box_index) for s in samples] == [("Mold", 0)]
    assert samples[0].image.size == (11, 50)
    assert samples[0].image.mode == "RGB"
    assert samples[0].source == "tfdd_v3"
    assert samples[0].raw_sha256 == hashlib.sha256(img.read_bytes()).hexdigest()


def test_crop_yolo_raw_path_is_string_of_image(tmp_path: Path) -> None:
    """FruitSample.raw_path should be a string equal to str(image_path)."""
    img = _make_rgb_image(tmp_path, "frame.jpg", 100, 50)
    lbl = _make_yolo_label(tmp_path, "frame.txt", ["2 0.05 0.5 0.1 1.0"])
    samples = crop_yolo(img, lbl, ["a", "b", "Mold"], source="tfdd_v3")
    assert samples[0].raw_path == str(img)


# ---------------------------------------------------------------------------
# 2. crop_yolo — EXIF transpose before crop
# ---------------------------------------------------------------------------


def test_crop_yolo_applies_exif_transpose_before_crop(tmp_path: Path) -> None:
    """
    Stored 50×100 JPEG with Orientation=6 → logical 100×50 after transpose.
    A YOLO label referencing logical coordinates must crop from the
    transposed image, not the raw stored pixels.

    We place a full-height box at cx=0.5, cy=0.5, w=1.0, h=1.0 (whole image).
    With correct transpose the crop covers 100×50; without transpose it
    would cover 50×100.
    """
    img_path = _make_exif_orientation_image(tmp_path, "rotated.jpg", orientation=6)
    # Full-image box in logical (post-transpose) coordinates
    lbl = _make_yolo_label(tmp_path, "rotated.txt", ["0 0.5 0.5 1.0 1.0"])

    samples = crop_yolo(img_path, lbl, ["Mold"], source="tfdd_v3")

    assert len(samples) == 1
    # After exif_transpose the logical size is 100×50; crop of full image
    # with pad clamped stays 100×50 (pad tries to expand beyond border).
    w, h = samples[0].image.size
    # Width should be ~100, height ~50 — not the stored 50×100
    assert w > h, (
        f"Crop size {w}×{h} suggests exif_transpose was NOT applied "
        "(stored orientation 50×100 was used instead of logical 100×50)"
    )


# ---------------------------------------------------------------------------
# 3. crop_yolo — validation errors
# ---------------------------------------------------------------------------


def test_crop_yolo_rejects_class_index_out_of_names(tmp_path: Path) -> None:
    """Class index 9 with names=["a"] must raise ValueError matching 'class index'."""
    img = _make_rgb_image(tmp_path, "img.jpg", 100, 50)
    lbl = _make_yolo_label(tmp_path, "img.txt", ["9 0.5 0.5 0.2 0.2"])

    with pytest.raises(ValueError, match="class index"):
        crop_yolo(img, lbl, ["a"], source="tfdd_v3")


def test_crop_yolo_empty_label_file_returns_empty_list(tmp_path: Path) -> None:
    """Empty label file → [] with no error."""
    img = _make_rgb_image(tmp_path, "img.jpg", 100, 50)
    lbl = _make_yolo_label(tmp_path, "img.txt", [])

    samples = crop_yolo(img, lbl, ["a", "b", "Mold"], source="tfdd_v3")
    assert samples == []


def test_crop_yolo_rejects_wrong_field_count(tmp_path: Path) -> None:
    """Line with 3 fields (not 5) must raise ValueError."""
    img = _make_rgb_image(tmp_path, "img.jpg", 100, 50)
    lbl = _make_yolo_label(tmp_path, "img.txt", ["0 0.5 0.5"])

    with pytest.raises(ValueError):
        crop_yolo(img, lbl, ["a"], source="tfdd_v3")


def test_crop_yolo_accepts_segmentation_polygon_as_bounding_box(tmp_path: Path) -> None:
    """A normalized polygon is reduced to its enclosing box for cropping."""
    img = _make_rgb_image(tmp_path, "img.jpg", 100, 50)
    lbl = _make_yolo_label(
        tmp_path,
        "img.txt",
        ["0 0.1 0.2 0.4 0.2 0.4 0.8 0.1 0.8"],
    )

    samples = crop_yolo(
        img, lbl, ["Mold"], pad=0, source="roboflow_1501_v2", yolo_polygon=True
    )

    assert len(samples) == 1
    assert samples[0].raw_label == "Mold"
    assert samples[0].box_index == 0
    assert samples[0].image.size == (30, 30)


def test_crop_yolo_requires_opt_in_for_polygon(tmp_path: Path) -> None:
    img = _make_rgb_image(tmp_path, "img.jpg", 100, 50)
    lbl = _make_yolo_label(tmp_path, "img.txt", ["0 0.1 0.2 0.4 0.2 0.4 0.8"])

    with pytest.raises(ValueError, match="expected 5 YOLO fields"):
        crop_yolo(img, lbl, ["Mold"], source="tfdd_v3")


@pytest.mark.parametrize(
    "lines",
    [
        ["0 0.5 0.5 0.2 0.2", "0 0.1 0.2 0.4 0.2 0.4 0.8"],  # mixed
        ["0 0.1 0.2 0.4 0.2 0.4"],  # too few coordinates
        ["0 0.1 0.2 0.4 0.2 0.4 0.8 0.1"],  # unpaired final coordinate
        ["0 0.1 0.2 0.4 0.2 0.4 1.1"],  # out of range
        ["0 0.1 0.2 nan 0.2 0.4 0.8"],  # non-finite
        ["0 0.1 0.2 0.1 0.3 0.1 0.4"],  # zero-width bounding box
        ["9 0.1 0.2 0.4 0.2 0.4 0.8"],  # invalid class index
    ],
    ids=["mixed", "too-few", "unpaired", "range", "nan", "zero-width", "class"],
)
def test_crop_yolo_rejects_malformed_segmentation_polygon(
    tmp_path: Path, lines: list[str]
) -> None:
    img = _make_rgb_image(tmp_path, "img.jpg", 100, 50)
    lbl = _make_yolo_label(tmp_path, "img.txt", lines)

    with pytest.raises(ValueError):
        crop_yolo(img, lbl, ["Mold"], source="roboflow_1501_v2", yolo_polygon=True)


def test_crop_yolo_rejects_non_integer_class(tmp_path: Path) -> None:
    """Non-integer class field must raise ValueError."""
    img = _make_rgb_image(tmp_path, "img.jpg", 100, 50)
    lbl = _make_yolo_label(tmp_path, "img.txt", ["cat 0.5 0.5 0.2 0.2"])

    with pytest.raises(ValueError):
        crop_yolo(img, lbl, ["a"], source="tfdd_v3")


def test_crop_yolo_rejects_out_of_range_coords(tmp_path: Path) -> None:
    """Coordinates outside [0,1] must raise ValueError."""
    img = _make_rgb_image(tmp_path, "img.jpg", 100, 50)
    lbl = _make_yolo_label(tmp_path, "img.txt", ["0 1.5 0.5 0.2 0.2"])

    with pytest.raises(ValueError):
        crop_yolo(img, lbl, ["a"], source="tfdd_v3")


def test_crop_yolo_rejects_negative_coords(tmp_path: Path) -> None:
    """Negative normalized coordinates must raise ValueError."""
    img = _make_rgb_image(tmp_path, "img.jpg", 100, 50)
    lbl = _make_yolo_label(tmp_path, "img.txt", ["0 -0.1 0.5 0.2 0.2"])

    with pytest.raises(ValueError):
        crop_yolo(img, lbl, ["a"], source="tfdd_v3")


# ---------------------------------------------------------------------------
# 4. crop_voc — keep only requested names
# ---------------------------------------------------------------------------


def test_crop_voc_keeps_only_requested_names(tmp_path: Path) -> None:
    """
    XML has GrayMold_Fruit and GrayMold_Leaf; keep={'GrayMold_Fruit'}.
    Only GrayMold_Fruit is returned; box_index is an int.
    """
    img = _make_rgb_image(tmp_path, "photo.jpg", 100, 50)
    xml = _make_voc_xml(
        tmp_path,
        "photo.xml",
        [
            ("GrayMold_Fruit", 10.0, 5.0, 40.0, 30.0),
            ("GrayMold_Leaf", 50.0, 10.0, 90.0, 45.0),
        ],
        img_width=100,
        img_height=50,
    )

    samples = crop_voc(img, xml, {"GrayMold_Fruit"}, source="yongbo_liu_v1")

    assert [s.raw_label for s in samples] == ["GrayMold_Fruit"]
    assert isinstance(samples[0].box_index, int)
    assert samples[0].source == "yongbo_liu_v1"
    assert samples[0].image.mode == "RGB"


def test_crop_voc_box_index_is_xml_object_order(tmp_path: Path) -> None:
    """
    When both objects are kept, box_index reflects the order
    they appear in the XML (0-based).
    """
    img = _make_rgb_image(tmp_path, "photo.jpg", 200, 100)
    xml = _make_voc_xml(
        tmp_path,
        "photo.xml",
        [
            ("GrayMold_Fruit", 10.0, 5.0, 60.0, 50.0),
            ("GrayMold_Fruit", 100.0, 20.0, 180.0, 90.0),
        ],
        img_width=200,
        img_height=100,
    )

    samples = crop_voc(img, xml, {"GrayMold_Fruit"}, source="yongbo_liu_v1")

    assert len(samples) == 2
    assert samples[0].box_index == 0
    assert samples[1].box_index == 1


def test_crop_voc_pad_and_clamp(tmp_path: Path) -> None:
    """
    Float bndbox near the image edge.  After pad the box must be clamped
    to [0, image_size) so the cropped image has non-zero area.
    """
    img = _make_rgb_image(tmp_path, "photo.jpg", 100, 50)
    # Box at extreme top-left corner; pad will try to go negative
    xml = _make_voc_xml(
        tmp_path,
        "photo.xml",
        [("GrayMold_Fruit", 0.5, 0.5, 20.5, 20.5)],
        img_width=100,
        img_height=50,
    )

    samples = crop_voc(img, xml, {"GrayMold_Fruit"}, source="yongbo_liu_v1")

    assert len(samples) == 1
    w, h = samples[0].image.size
    assert w > 0 and h > 0


def test_crop_voc_sha256_is_image_file_hash(tmp_path: Path) -> None:
    """raw_sha256 is the hash of the original image file bytes."""
    img = _make_rgb_image(tmp_path, "photo.jpg", 100, 50)
    xml = _make_voc_xml(
        tmp_path,
        "photo.xml",
        [("GrayMold_Fruit", 10.0, 5.0, 40.0, 30.0)],
        img_width=100,
        img_height=50,
    )

    samples = crop_voc(img, xml, {"GrayMold_Fruit"}, source="yongbo_liu_v1")

    expected = hashlib.sha256(img.read_bytes()).hexdigest()
    assert samples[0].raw_sha256 == expected


# ---------------------------------------------------------------------------
# 5. crop_voc — DTD/ENTITY rejection + invalid boxes
# ---------------------------------------------------------------------------

_DOCTYPE_XML = textwrap.dedent("""\
    <!DOCTYPE annotation [
        <!ENTITY xxe SYSTEM "file:///etc/passwd">
    ]>
    <annotation>
        <size><width>100</width><height>50</height></size>
        <object>
            <name>GrayMold_Fruit</name>
            <bndbox>
                <xmin>10</xmin><ymin>5</ymin>
                <xmax>40</xmax><ymax>30</ymax>
            </bndbox>
        </object>
    </annotation>
""")

_ENTITY_XML = textwrap.dedent("""\
    <!DOCTYPE foo [<!ENTITY bar "baz">]>
    <annotation>
        <size><width>100</width><height>50</height></size>
        <object>
            <name>GrayMold_Fruit</name>
            <bndbox>
                <xmin>10</xmin><ymin>5</ymin>
                <xmax>40</xmax><ymax>30</ymax>
            </bndbox>
        </object>
    </annotation>
""")


def test_crop_voc_rejects_xml_with_doctype(tmp_path: Path) -> None:
    """XML containing <!DOCTYPE must raise ValueError (XXE / DTD guard)."""
    img = _make_rgb_image(tmp_path, "photo.jpg", 100, 50)
    xml_p = tmp_path / "bad.xml"
    xml_p.write_text(_DOCTYPE_XML, encoding="utf-8")

    with pytest.raises(ValueError):
        crop_voc(img, xml_p, {"GrayMold_Fruit"}, source="yongbo_liu_v1")


def test_crop_voc_rejects_xml_with_entity(tmp_path: Path) -> None:
    """XML containing <!ENTITY must raise ValueError."""
    img = _make_rgb_image(tmp_path, "photo.jpg", 100, 50)
    xml_p = tmp_path / "bad.xml"
    xml_p.write_text(_ENTITY_XML, encoding="utf-8")

    with pytest.raises(ValueError):
        crop_voc(img, xml_p, {"GrayMold_Fruit"}, source="yongbo_liu_v1")


def test_crop_voc_rejects_xmax_le_xmin(tmp_path: Path) -> None:
    """bndbox where xmax <= xmin must raise ValueError."""
    img = _make_rgb_image(tmp_path, "photo.jpg", 100, 50)
    xml = _make_voc_xml(
        tmp_path,
        "bad.xml",
        [("GrayMold_Fruit", 40.0, 5.0, 10.0, 30.0)],  # xmax < xmin
        img_width=100,
        img_height=50,
    )

    with pytest.raises(ValueError):
        crop_voc(img, xml, {"GrayMold_Fruit"}, source="yongbo_liu_v1")


def test_crop_voc_rejects_ymax_le_ymin(tmp_path: Path) -> None:
    """bndbox where ymax <= ymin must raise ValueError."""
    img = _make_rgb_image(tmp_path, "photo.jpg", 100, 50)
    xml = _make_voc_xml(
        tmp_path,
        "bad.xml",
        [("GrayMold_Fruit", 10.0, 30.0, 40.0, 5.0)],  # ymax < ymin
        img_width=100,
        img_height=50,
    )

    with pytest.raises(ValueError):
        crop_voc(img, xml, {"GrayMold_Fruit"}, source="yongbo_liu_v1")


# ---------------------------------------------------------------------------
# 6. folder_samples — skips unmapped folders, ignores non-images
# ---------------------------------------------------------------------------


def test_folder_samples_skips_unmapped_folders(tmp_path: Path) -> None:
    """
    Directories not in `mapping` are silently skipped.
    Non-image files inside mapped directories are also ignored.
    """
    healthy = tmp_path / "Healthy Fruit"
    healthy.mkdir()
    sunburn = tmp_path / "Sunburn"
    sunburn.mkdir()

    # Mapped directory: one image + one non-image
    Image.new("RGB", (8, 8), (10, 20, 30)).save(healthy / "1.jpg")
    (healthy / "notes.txt").write_text("ignore me", encoding="utf-8")

    # Unmapped directory: one image (must be excluded)
    Image.new("RGB", (8, 8), (40, 50, 60)).save(sunburn / "2.jpg")

    samples = folder_samples(
        tmp_path, {"Healthy Fruit": "fruit_healthy"}, source="tom2024"
    )

    assert [s.raw_label for s in samples] == ["Healthy Fruit"]
    assert samples[0].box_index is None
    assert samples[0].source == "tom2024"
    assert samples[0].image.mode == "RGB"


def test_folder_samples_sha256_matches_file(tmp_path: Path) -> None:
    """raw_sha256 must equal the hash of the image file bytes."""
    d = tmp_path / "Healthy Fruit"
    d.mkdir()
    img_path = d / "1.jpg"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(img_path)

    samples = folder_samples(
        tmp_path, {"Healthy Fruit": "fruit_healthy"}, source="tom2024"
    )

    expected = hashlib.sha256(img_path.read_bytes()).hexdigest()
    assert samples[0].raw_sha256 == expected


def test_folder_samples_empty_mapping_returns_empty(tmp_path: Path) -> None:
    """Empty mapping → []."""
    d = tmp_path / "SomeFolder"
    d.mkdir()
    Image.new("RGB", (8, 8)).save(d / "1.jpg")

    samples = folder_samples(tmp_path, {}, source="tom2024")
    assert samples == []


# ---------------------------------------------------------------------------
# 7. raw_inventory — regular files only, skip junctions/symlinks
# ---------------------------------------------------------------------------


def test_raw_inventory_hashes_regular_files_only(tmp_path: Path) -> None:
    """
    Single regular file x/a.jpg with content b"abc" →
    [{"path": "x/a.jpg", "bytes": "3", "sha256": sha256(b"abc").hexdigest()}].
    """
    xdir = tmp_path / "x"
    xdir.mkdir()
    (xdir / "a.jpg").write_bytes(b"abc")

    rows = raw_inventory(tmp_path)

    expected_hash = hashlib.sha256(b"abc").hexdigest()
    assert rows == [{"path": "x/a.jpg", "bytes": "3", "sha256": expected_hash}]


def test_raw_inventory_skips_windows_junction(tmp_path: Path) -> None:
    """
    A Windows directory junction pointing to an external directory
    must be skipped by raw_inventory (not followed).
    """
    import _winapi  # Windows-only; test will error on non-Windows (expected)

    # External directory with a file inside
    external = tmp_path / "_external"
    external.mkdir()
    (external / "secret.jpg").write_bytes(b"secret")

    # Regular file in the scan root
    root = tmp_path / "root"
    root.mkdir()
    (root / "real.jpg").write_bytes(b"real")

    # Create junction inside root pointing to external
    junction = root / "linked"
    _winapi.CreateJunction(str(external), str(junction))

    rows = raw_inventory(root)

    paths = [r["path"] for r in rows]
    # Only real.jpg should appear; nothing under the junction
    assert "real.jpg" in paths
    assert not any("linked" in p for p in paths), (
        f"Junction was followed; found paths: {paths}"
    )
    assert not any("secret" in p for p in paths)


def test_raw_inventory_skips_symlinks(tmp_path: Path) -> None:
    """Symlinks to files must be skipped (not inventoried)."""
    root = tmp_path / "root"
    root.mkdir()
    real = root / "real.jpg"
    real.write_bytes(b"data")

    try:
        link = root / "link.jpg"
        os.symlink(real, link)
    except OSError:
        pytest.skip("os.symlink not available on this platform/environment")

    rows = raw_inventory(root)
    paths = [r["path"] for r in rows]
    assert "real.jpg" in paths
    assert "link.jpg" not in paths


def test_raw_inventory_multiple_files_sorted(tmp_path: Path) -> None:
    """
    When multiple files exist the returned list is deterministic
    (sorted by relative path).
    """
    for name in ("b.jpg", "a.jpg", "c.jpg"):
        (tmp_path / name).write_bytes(b"x")

    rows = raw_inventory(tmp_path)
    paths = [r["path"] for r in rows]
    assert paths == sorted(paths)


# ---------------------------------------------------------------------------
# 8. Local guard — reject network / URL paths in all public functions
# ---------------------------------------------------------------------------

_UNC_PATH = Path("//server/share/img.jpg")
_URL_PATH = Path("https://example.com/img.jpg")


def _dummy_label(tmp_path: Path) -> Path:
    return _make_yolo_label(tmp_path, "dummy.txt", ["0 0.5 0.5 0.2 0.2"])


def _dummy_xml(tmp_path: Path) -> Path:
    return _make_voc_xml(
        tmp_path,
        "dummy.xml",
        [("GrayMold_Fruit", 10.0, 5.0, 40.0, 30.0)],
    )


@pytest.mark.parametrize("bad_path", [_UNC_PATH, _URL_PATH])
def test_local_guard_crop_yolo_rejects_network_image(
    tmp_path: Path, bad_path: Path
) -> None:
    """crop_yolo must raise ValueError for network/URL image paths."""
    lbl = _dummy_label(tmp_path)
    with pytest.raises(ValueError):
        crop_yolo(bad_path, lbl, ["a"], source="tfdd_v3")


@pytest.mark.parametrize("bad_path", [_UNC_PATH, _URL_PATH])
def test_local_guard_crop_yolo_rejects_network_label(
    tmp_path: Path, bad_path: Path
) -> None:
    """crop_yolo must raise ValueError for network/URL label paths."""
    img = _make_rgb_image(tmp_path, "img.jpg", 100, 50)
    with pytest.raises(ValueError):
        crop_yolo(img, bad_path, ["a"], source="tfdd_v3")


@pytest.mark.parametrize("bad_path", [_UNC_PATH, _URL_PATH])
def test_local_guard_crop_voc_rejects_network_image(
    tmp_path: Path, bad_path: Path
) -> None:
    """crop_voc must raise ValueError for network/URL image paths."""
    xml = _dummy_xml(tmp_path)
    with pytest.raises(ValueError):
        crop_voc(bad_path, xml, {"GrayMold_Fruit"}, source="yongbo_liu_v1")


@pytest.mark.parametrize("bad_path", [_UNC_PATH, _URL_PATH])
def test_local_guard_crop_voc_rejects_network_xml(
    tmp_path: Path, bad_path: Path
) -> None:
    """crop_voc must raise ValueError for network/URL XML paths."""
    img = _make_rgb_image(tmp_path, "img.jpg", 100, 50)
    with pytest.raises(ValueError):
        crop_voc(img, bad_path, {"GrayMold_Fruit"}, source="yongbo_liu_v1")


@pytest.mark.parametrize("bad_path", [_UNC_PATH, _URL_PATH])
def test_local_guard_folder_samples_rejects_network_root(
    bad_path: Path,
) -> None:
    """folder_samples must raise ValueError for network/URL root paths."""
    with pytest.raises(ValueError):
        folder_samples(bad_path, {"Healthy Fruit": "fruit_healthy"}, source="tom2024")


@pytest.mark.parametrize("bad_path", [_UNC_PATH, _URL_PATH])
def test_local_guard_raw_inventory_rejects_network_root(
    bad_path: Path,
) -> None:
    """raw_inventory must raise ValueError for network/URL root paths."""
    with pytest.raises(ValueError):
        raw_inventory(bad_path)


# ---------------------------------------------------------------------------
# 9. Task 2 — audit_counts, TOM2024 review gating, sources config, intake/audit CLI
# ---------------------------------------------------------------------------


def _make_sample(
    source: str,
    raw_sha256: str,
    raw_label: str,
    box_index: int | None = 0,
) -> FruitSample:
    """Build a synthetic FruitSample for audit_counts tests."""
    return FruitSample(
        source=source,
        raw_path=f"{source}/{raw_sha256[:8]}.jpg",
        raw_sha256=raw_sha256,
        box_index=box_index,
        raw_label=raw_label,
        image=Image.new("RGB", (8, 8)),
    )


def _make_colored_rgb(
    directory: Path,
    name: str,
    width: int,
    height: int,
    color: tuple[int, int, int],
) -> Path:
    """Save a solid-color RGB image with a caller-specified color for unique SHA-256."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    Image.new("RGB", (width, height), color).save(path)
    return path


def _tfdd_source_entry(
    *,
    kind: str = "yolo",
    label_map: dict[str, str] | None = None,
    include_doi: bool = True,
) -> dict[str, object]:
    """Build a synthetic source config dict for load_sources_config tests."""
    entry: dict[str, object] = {
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "TFDD v3",
        "raw_dir": "raw/tfdd_v3",
        "kind": kind,
        "domain": "field",
        "names": ["Mold"],
        "label_map": (label_map if label_map is not None else {"Mold": "fruit_mold"}),
    }
    if include_doi:
        entry["doi"] = "10.17632/ktfnhjspjn.3"
    return entry


def test_audit_counts_counts_original_groups_not_crops() -> None:
    """Multiple crops sharing raw_sha256 count as 1 group; distinct hashes count separately."""
    from ai.prepare_fruit import audit_counts

    label_map = {"tfdd_v3": {"Mold": "fruit_mold"}}
    sha_a = "a" * 64
    sha_b = "b" * 64

    same_group = [
        _make_sample("tfdd_v3", sha_a, "Mold", box_index=0),
        _make_sample("tfdd_v3", sha_a, "Mold", box_index=1),
    ]
    assert audit_counts(same_group, label_map) == {"fruit_mold": {"tfdd_v3": 1}}

    two_groups = [
        *same_group,
        _make_sample("tfdd_v3", sha_b, "Mold", box_index=0),
    ]
    assert audit_counts(two_groups, label_map) == {"fruit_mold": {"tfdd_v3": 2}}


def test_audit_rejects_label_without_mapping() -> None:
    """audit_counts must raise ValueError for unmapped raw_label or missing source."""
    from ai.prepare_fruit import audit_counts

    unmapped = [_make_sample("tfdd_v3", "a" * 64, "UnknownLabel")]
    with pytest.raises(ValueError):
        audit_counts(unmapped, {"tfdd_v3": {"Mold": "fruit_mold"}})

    missing_source = [_make_sample("other_source", "b" * 64, "Mold")]
    with pytest.raises(ValueError):
        audit_counts(missing_source, {"tfdd_v3": {"Mold": "fruit_mold"}})


def test_tom2024_ambiguous_folders_need_review_row(tmp_path: Path) -> None:
    """Ambiguous TOM2024 folders cannot be bulk-mapped and require accept rows in review CSV."""
    from ai.prepare_fruit import (
        TOM2024_AMBIGUOUS_FOLDERS,
        audit_counts,
        reviewed_folder_samples,
    )

    assert {"Sunburn", "Alternaria", "Tomato_late_blight"} <= set(
        TOM2024_AMBIGUOUS_FOLDERS
    )

    root = tmp_path / "tom2024"
    _make_colored_rgb(root / "Healthy Fruit", "h1.jpg", 12, 12, (10, 20, 30))
    _make_colored_rgb(root / "Sunburn", "s1.jpg", 12, 12, (40, 50, 60))
    _make_colored_rgb(root / "Sunburn", "s2.jpg", 12, 12, (70, 80, 90))
    _make_colored_rgb(root / "Alternaria", "a1.jpg", 12, 12, (100, 110, 120))

    with pytest.raises(ValueError, match="ambiguous"):
        reviewed_folder_samples(
            root,
            {"Healthy Fruit": "fruit_healthy", "Sunburn": "fruit_sunburn"},
            source="tom2024",
            ambiguous_folders=TOM2024_AMBIGUOUS_FOLDERS,
        )

    review_csv = tmp_path / "tom2024-review.csv"
    review_csv.write_text(
        "path,decision,class_id\n"
        "Sunburn/s1.jpg,accept,fruit_sunburn\n"
        "Sunburn/s2.jpg,reject,\n",
        encoding="utf-8",
    )

    samples, effective_map = reviewed_folder_samples(
        root,
        {"Healthy Fruit": "fruit_healthy"},
        source="tom2024",
        ambiguous_folders=TOM2024_AMBIGUOUS_FOLDERS,
        review_csv=review_csv,
    )

    assert len(samples) == 2
    assert {
        (Path(s.raw_path).relative_to(root).as_posix(), s.raw_label) for s in samples
    } == {
        ("Healthy Fruit/h1.jpg", "Healthy Fruit"),
        ("Sunburn/s1.jpg", "fruit_sunburn"),
    }
    assert all(s.box_index is None and s.source == "tom2024" for s in samples)
    assert "Sunburn" not in effective_map
    assert audit_counts(samples, {"tom2024": effective_map}) == {
        "fruit_healthy": {"tom2024": 1},
        "fruit_sunburn": {"tom2024": 1},
    }


@pytest.mark.parametrize(
    "csv_body",
    [
        "path,decision,class_id\nSunburn/s1.jpg,maybe,fruit_sunburn\n",
        "path,decision,class_id\nSunburn/s1.jpg,accept,fruit_sunburn\nSunburn/s1.jpg,reject,\n",
        "path,decision,class_id\n../x.jpg,accept,fruit_sunburn\n",
        "path,decision,class_id\nSunburn/../../x.jpg,accept,fruit_sunburn\n",
        "path,decision,class_id\n/abs/x.jpg,accept,fruit_sunburn\n",
        "path,decision,class_id\nSunburn/s1.jpg,accept,\n",
        "path,decision,class_id\nSunburn/s1.jpg,accept,Fruit_Sunburn\n",
        "path,decision,class_id\nSunburn/s1.jpg,accept,healthy\n",
        "path,decision\nSunburn/s1.jpg,reject\n",
    ],
    ids=[
        "invalid_decision",
        "duplicate_path",
        "parent_traversal",
        "nested_traversal",
        "absolute_path",
        "accept_missing_class_id",
        "accept_invalid_pattern",
        "accept_non_fruit_class_id",
        "missing_column",
    ],
)
def test_load_review_csv_rejects_invalid_decisions_duplicates_and_bad_class_id(
    tmp_path: Path,
    csv_body: str,
) -> None:
    """load_review_csv must reject invalid decisions, duplicate paths, traversals, and bad class_ids."""
    from ai.prepare_fruit import load_review_csv

    review_path = tmp_path / "review.csv"
    review_path.write_text(csv_body, encoding="utf-8")

    with pytest.raises(ValueError):
        load_review_csv(review_path)


def test_load_review_csv_accepts_header_only_and_valid_rows(tmp_path: Path) -> None:
    """Header-only CSV and valid accept/reject rows load without error."""
    from ai.prepare_fruit import load_review_csv

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("path,decision,class_id\n", encoding="utf-8")
    assert len(load_review_csv(empty_csv)) == 0

    valid_csv = tmp_path / "valid.csv"
    valid_csv.write_text(
        "path,decision,class_id\n"
        "Sunburn/s1.jpg,accept,fruit_sunburn\n"
        "Sunburn/s2.jpg,reject,\n",
        encoding="utf-8",
    )
    assert len(load_review_csv(valid_csv)) >= 1


@pytest.mark.parametrize(
    "entry",
    [
        _tfdd_source_entry(include_doi=False),
        _tfdd_source_entry(kind="coco"),
        _tfdd_source_entry(label_map={"Mold": "Fruit_Mold"}),
        _tfdd_source_entry(label_map={"Mold": "healthy"}),
    ],
    ids=["missing_doi", "invalid_kind", "bad_class_pattern", "non_fruit_class"],
)
def test_load_sources_config_rejects_missing_fields_or_invalid_class_id(
    tmp_path: Path,
    entry: dict[str, object],
) -> None:
    """load_sources_config must reject missing doi, bad kind, or invalid/non-fruit class_id."""
    from ai.prepare_fruit import load_sources_config

    cfg_path = tmp_path / "sources.json"
    cfg_path.write_text(json.dumps({"tfdd_v3": entry}), encoding="utf-8")

    with pytest.raises(ValueError):
        load_sources_config(cfg_path)


def test_load_sources_config_accepts_valid_config(tmp_path: Path) -> None:
    """Valid sources.json returns parsed configuration keyed by source_id."""
    from ai.prepare_fruit import load_sources_config

    cfg_path = tmp_path / "sources.json"
    cfg_path.write_text(
        json.dumps({"tfdd_v3": _tfdd_source_entry()}),
        encoding="utf-8",
    )
    cfg = load_sources_config(cfg_path)
    assert set(cfg) == {"tfdd_v3"}


def test_load_sources_config_role(tmp_path: Path) -> None:
    """role defaults to train, test is kept, anything else is rejected."""
    from ai.prepare_fruit import load_sources_config

    cfg_path = tmp_path / "sources.json"

    def load(**extra: object) -> dict[str, dict[str, object]]:
        cfg_path.write_text(
            json.dumps({"tfdd_v3": {**_tfdd_source_entry(), **extra}}),
            encoding="utf-8",
        )
        return load_sources_config(cfg_path)  # type: ignore[return-value]

    assert load()["tfdd_v3"]["role"] == "train"
    assert load(role="train")["tfdd_v3"]["role"] == "train"
    assert load(role="test")["tfdd_v3"]["role"] == "test"
    for bad in ("holdout", "", 1, None):
        with pytest.raises(ValueError, match="role"):
            load(role=bad)


def test_load_sources_config_crop(tmp_path: Path) -> None:
    """crop defaults to box; whitebg_union is yolo-only, whitebg is folder-only."""
    from ai.prepare_fruit import load_sources_config

    cfg_path = tmp_path / "sources.json"

    def load(kind: str, **extra: object) -> dict[str, dict[str, object]]:
        entry = _tfdd_source_entry(kind=kind)
        if kind != "yolo":
            del entry["names"]
        cfg_path.write_text(json.dumps({"src": {**entry, **extra}}), encoding="utf-8")
        return load_sources_config(cfg_path)  # type: ignore[return-value]

    assert load("yolo")["src"]["crop"] == "box"
    assert load("folder")["src"]["crop"] == "box"
    assert load("yolo", crop="whitebg_union")["src"]["crop"] == "whitebg_union"
    assert load("folder", crop="whitebg")["src"]["crop"] == "whitebg"
    for kind, bad in (
        ("folder", "whitebg_union"),
        ("yolo", "whitebg"),
        ("yolo", "lesion"),
    ):
        with pytest.raises(ValueError, match="crop"):
            load(kind, crop=bad)


@pytest.mark.parametrize(
    ("kind", "value"), [("yolo", "true"), ("yolo", 1), ("yolo", None), ("folder", True)]
)
def test_load_sources_config_rejects_invalid_yolo_polygon_flag(
    tmp_path: Path, kind: str, value: object
) -> None:
    from ai.prepare_fruit import load_sources_config

    entry = _tfdd_source_entry(kind=kind)
    if kind != "yolo":
        del entry["names"]
    entry["yolo_polygon"] = value
    cfg_path = tmp_path / "sources.json"
    cfg_path.write_text(json.dumps({"sample": entry}), encoding="utf-8")

    with pytest.raises(ValueError, match="yolo_polygon"):
        load_sources_config(cfg_path)


@pytest.mark.parametrize("yolo_polygon", [False, True], ids=["detection", "polygon"])
def test_cli_intake_and_audit_write_csv_and_markdown(
    tmp_path: Path, yolo_polygon: bool
) -> None:
    """CLI intake writes raw-inventory.csv and audit writes audit-counts.md with group counts."""
    from ai.prepare_fruit import main

    raw_root = tmp_path / "raw"

    yolo_dir = raw_root / "tfdd_v3"
    yolo_img = _make_colored_rgb(yolo_dir / "images", "f1.jpg", 100, 50, (15, 30, 45))
    (yolo_dir / "labels").mkdir(parents=True, exist_ok=True)
    yolo_lbl = _make_yolo_label(
        yolo_dir / "labels",
        "f1.txt",
        [
            "0 0.15 0.3 0.35 0.3 0.35 0.7",
            "0 0.65 0.3 0.85 0.3 0.85 0.7",
            "1 0 0 1 0 1 1",
        ]
        if yolo_polygon
        else ["0 0.25 0.5 0.2 0.4", "0 0.75 0.5 0.2 0.4", "1 0.5 0.5 1.0 1.0"],
    )

    voc_dir = raw_root / "yongbo_liu_v1"
    voc_img = _make_colored_rgb(voc_dir / "JPEGImages", "g1.jpg", 100, 50, (60, 75, 90))
    (voc_dir / "Annotations").mkdir(parents=True, exist_ok=True)
    voc_xml = _make_voc_xml(
        voc_dir / "Annotations",
        "g1.xml",
        [
            ("GrayMold_Fruit", 10.0, 5.0, 40.0, 30.0),
            ("GrayMold_Leaf", 50.0, 10.0, 90.0, 45.0),
        ],
    )

    tom_dir = raw_root / "tom2024"
    tom_h1 = _make_colored_rgb(
        tom_dir / "Healthy Fruit", "h1.jpg", 16, 16, (105, 120, 135)
    )
    tom_s1 = _make_colored_rgb(tom_dir / "Sunburn", "s1.jpg", 16, 16, (150, 165, 180))
    tom_s2 = _make_colored_rgb(tom_dir / "Sunburn", "s2.jpg", 16, 16, (195, 210, 225))
    tom_a1 = _make_colored_rgb(tom_dir / "Alternaria", "a1.jpg", 16, 16, (240, 20, 40))

    review_csv = tmp_path / "tom2024-review.csv"
    review_csv.write_text(
        "path,decision,class_id\n"
        "Sunburn/s1.jpg,accept,fruit_sunburn\n"
        "Sunburn/s2.jpg,reject,\n",
        encoding="utf-8",
    )

    sources_path = tmp_path / "sources.json"
    sources_payload = {
        "tfdd_v3": {
            "doi": "10.17632/ktfnhjspjn.3",
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": "TFDD v3",
            "raw_dir": "raw/tfdd_v3",
            "kind": "yolo",
            "domain": "field",
            "names": ["Mold", "Unknown"],
            **({"yolo_polygon": True} if yolo_polygon else {}),
            "label_map": {"Mold": "fruit_mold"},
        },
        "yongbo_liu_v1": {
            "doi": "10.17632/c2x8rynybg.1",
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": "Yongbo Liu",
            "license_note": "Mendeley CC BY 4.0 vs paper CC BY-NC 4.0",
            "raw_dir": "raw/yongbo_liu_v1",
            "kind": "voc",
            "domain": "controlled",
            "label_map": {"GrayMold_Fruit": "fruit_gray_mold"},
        },
        "tom2024": {
            "doi": "10.17632/3d4yg89rtr.1",
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": "TOM2024",
            "raw_dir": "raw/tom2024",
            "kind": "folder",
            "domain": "field",
            "ambiguous_folders": ["Sunburn", "Alternaria", "Tomato_late_blight"],
            "review_csv": "tom2024-review.csv",
            "label_map": {"Healthy Fruit": "fruit_healthy"},
        },
    }
    sources_path.write_text(json.dumps(sources_payload), encoding="utf-8")

    out_dir = tmp_path / "out"
    rc_intake = main(
        [
            "intake",
            "--sources",
            str(sources_path),
            "--out",
            str(out_dir),
            "--base-dir",
            str(tmp_path),
        ]
    )
    assert rc_intake == 0

    inv_path = out_dir / "raw-inventory.csv"
    assert inv_path.is_file()
    with inv_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["source", "path", "bytes", "sha256"]
        inv_rows = list(reader)

    expected_files: list[tuple[str, Path]] = [
        ("tfdd_v3", yolo_img),
        ("tfdd_v3", yolo_lbl),
        ("yongbo_liu_v1", voc_img),
        ("yongbo_liu_v1", voc_xml),
        ("tom2024", tom_h1),
        ("tom2024", tom_s1),
        ("tom2024", tom_s2),
        ("tom2024", tom_a1),
    ]
    assert len(inv_rows) == len(expected_files)
    expected_digests = {
        (src, hashlib.sha256(path.read_bytes()).hexdigest()): str(path.stat().st_size)
        for src, path in expected_files
    }
    actual_digests = {(row["source"], row["sha256"]): row["bytes"] for row in inv_rows}
    assert actual_digests == expected_digests
    for row in inv_rows:
        assert len(row["sha256"]) == 64
        assert int(row["bytes"]) > 0
        assert row["path"]
        assert "\\" not in row["path"]

    rc_audit = main(
        [
            "audit",
            "--sources",
            str(sources_path),
            "--out",
            str(out_dir),
            "--base-dir",
            str(tmp_path),
        ]
    )
    assert rc_audit == 0

    md_path = out_dir / "audit-counts.md"
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    table_lines = [
        line.strip() for line in md_text.splitlines() if line.strip().startswith("|")
    ]
    assert len(table_lines) >= 3
    assert "---" in table_lines[1]

    table_rows: list[list[str]] = [
        [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        for line in table_lines[2:]
    ]
    for class_id in (
        "fruit_mold",
        "fruit_gray_mold",
        "fruit_healthy",
        "fruit_sunburn",
    ):
        matching_rows = [cells for cells in table_rows if class_id in cells]
        assert matching_rows, f"Missing {class_id} in audit-counts.md:\n{md_text}"
        non_zero_counts = [
            int(cell)
            for cells in matching_rows
            for cell in cells
            if cell.isdigit() and int(cell) > 0
        ]
        assert non_zero_counts and all(n == 1 for n in non_zero_counts), (
            f"Expected original group count 1 for {class_id}, got {matching_rows}"
        )

    assert not any(
        cell in {"GrayMold_Leaf", "Alternaria"}
        for cells in table_rows
        for cell in cells
    )


# ---------------------------------------------------------------------------
# 10. Task 3 — manifest build, sibling grouping, test lock, negatives, zip bundles
# ---------------------------------------------------------------------------


def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_fruit_row(
    *,
    path: str,
    class_id: str,
    source: str,
    domain: str,
    group: str,
    sha256: str,
    original_sha256: str,
    license_name: str = "CC BY 4.0",
) -> dict[str, str]:
    return {
        "path": path,
        "class_id": class_id,
        "source": source,
        "domain": domain,
        "group": group,
        "sha256": sha256,
        "original_sha256": original_sha256,
        "license": license_name,
    }


def _write_leaf_fixture(
    tmp_path: Path, count: int
) -> tuple[Path, Path, dict[str, dict[str, str]]]:
    data_root = tmp_path / "leaf_data"
    leaf_classes = ("healthy", "early_blight", "bacterial_spot", "not_tomato_leaf")
    manifest_rows: list[dict[str, str]] = []
    by_sha: dict[str, dict[str, str]] = {}

    for i in range(count):
        rel = f"images/leaf_{i:02d}.png"
        color = ((i * 19 + 11) % 256, (i * 47 + 33) % 256, (i * 83 + 55) % 256)
        img_path = _make_colored_rgb(
            data_root / "images", f"leaf_{i:02d}.png", 12, 12, color
        )
        file_sha = hashlib.sha256(img_path.read_bytes()).hexdigest()
        orig_sha = _sha_text(f"leaf-orig-{i}")
        cls_name = leaf_classes[i % len(leaf_classes)]
        source = "openimages_hands" if cls_name == "not_tomato_leaf" else "ghana_ccmt"
        domain = "web" if cls_name == "not_tomato_leaf" else "field"
        group = f"{source}:g_{i:02d}"
        row = {
            "path": rel,
            "class_id": cls_name,
            "group": group,
            "sha256": file_sha,
            "split": "val" if i % 4 == 0 else "train",
            "source": source,
            "domain": domain,
            "original_sha256": orig_sha,
            "attribution": f"Attribution {source}",
        }
        manifest_rows.append(row)
        by_sha[file_sha] = row

    manifest_path = tmp_path / "leaf_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)
    return manifest_path, data_root, by_sha


def test_augmented_siblings_share_group_and_split() -> None:
    """Roboflow .rf.<hash> siblings from one original share original_sha256, group, and split."""
    from ai.prepare_fruit import MANIFEST_COLUMNS, build_rows

    assert MANIFEST_COLUMNS == (
        "path",
        "class_id",
        "split",
        "source",
        "domain",
        "group",
        "sha256",
        "original_sha256",
        "license",
    )

    sib_a_orig = _sha_text("rf-aug-a")
    sib_b_orig = _sha_text("rf-aug-b")
    rows: list[dict[str, str]] = [
        _make_fruit_row(
            path="tfdd_v3/train/images/1065_jpg.rf.7cd4a852c7ccaf8c00c13c4452b4ddc9.jpg",
            class_id="fruit_mold",
            source="tfdd_v3",
            domain="field",
            group=f"tfdd_v3:{sib_a_orig}",
            sha256=_sha_text("crop-sib-a"),
            original_sha256=sib_a_orig,
        ),
        _make_fruit_row(
            path="tfdd_v3/train/images/1065_jpg.rf.c03c23eb13807674d92b94b930659690.jpg",
            class_id="fruit_mold",
            source="tfdd_v3",
            domain="field",
            group=f"tfdd_v3:{sib_b_orig}",
            sha256=_sha_text("crop-sib-b"),
            original_sha256=sib_b_orig,
        ),
    ]
    for i in range(18):
        orig = _sha_text(f"mold-other-{i}")
        rows.append(
            _make_fruit_row(
                path=f"tfdd_v3/train/images/20{i:02d}_jpg.rf.{i:032x}.jpg",
                class_id="fruit_mold",
                source="tfdd_v3",
                domain="field",
                group=f"tfdd_v3:{orig}",
                sha256=_sha_text(f"crop-mold-{i}"),
                original_sha256=orig,
            )
        )
    for i in range(16):
        orig = _sha_text(f"neg-{i}")
        rows.append(
            _make_fruit_row(
                path=f"leaf/images/{i:02d}.jpg",
                class_id="not_tomato_fruit",
                source="ghana_ccmt",
                domain="other",
                group=f"neg:ghana:{i}",
                sha256=_sha_text(f"crop-neg-{i}"),
                original_sha256=orig,
            )
        )

    saw_train_val_sibling = False
    for seed in ("g2-fruit-v1", "sib-seed-1", "sib-seed-2"):
        built = build_rows(
            rows,
            classes=("fruit_mold", "not_tomato_fruit"),
            seed=seed,
            holdout_sources=set(),
        )
        assert len(built) == len(rows)
        assert tuple(built[0]) == MANIFEST_COLUMNS
        sibs = [r for r in built if "1065_jpg.rf." in r["path"]]
        non_sibs = [r for r in built if "2000_jpg.rf." in r["path"]]
        assert len(sibs) == 2
        assert len({r["original_sha256"] for r in sibs}) == 1
        assert len(sibs[0]["original_sha256"]) == 64
        assert len({r["group"] for r in sibs}) == 1
        assert sibs[0]["group"] == f"tfdd_v3:{sibs[0]['original_sha256']}"
        assert sibs[0]["original_sha256"] != non_sibs[0]["original_sha256"]
        assert sibs[0]["group"] != non_sibs[0]["group"]
        assert len({r["split"] for r in sibs}) == 1
        assert {"train", "val_select", "val_calib", "test"} <= {
            r["split"] for r in built
        }
        if sibs[0]["split"] != "test":
            saw_train_val_sibling = True
    assert saw_train_val_sibling


def test_test_groups_never_appear_in_train_manifest() -> None:
    """Train/val and test manifests must have zero overlap on group, original_sha256, and sha256."""
    from ai.prepare_fruit import build_rows

    rows: list[dict[str, str]] = []
    # Whole-source holdout
    for i in range(6):
        orig = _sha_text(f"lf-{i}")
        rows.append(
            _make_fruit_row(
                path=f"lf/target_{i}.jpg",
                class_id="fruit_target_spot",
                source="leaf_fruit_swtt5wy2pr",
                domain="other",
                group=f"leaf_fruit_swtt5wy2pr:{orig}",
                sha256=_sha_text(f"lf-crop-{i}"),
                original_sha256=orig,
            )
        )
    # Multi-crop group in tfdd_v3 + distinct group sharing sha256 with a forced test group
    forced_group = f"tfdd_v3:{_sha_text('tfdd-forced')}"
    shared_crop_sha = _sha_text("shared-crop-bytes")
    rows.append(
        _make_fruit_row(
            path="tfdd/forced.jpg",
            class_id="fruit_mold",
            source="tfdd_v3",
            domain="field",
            group=forced_group,
            sha256=shared_crop_sha,
            original_sha256=_sha_text("tfdd-forced"),
        )
    )
    rows.append(
        _make_fruit_row(
            path="tfdd/dup_sha_other_group.jpg",
            class_id="fruit_mold",
            source="tfdd_v3",
            domain="field",
            group=f"tfdd_v3:{_sha_text('tfdd-dup-orig')}",
            sha256=shared_crop_sha,
            original_sha256=_sha_text("tfdd-dup-orig"),
        )
    )
    for i in range(14):
        orig = _sha_text(f"tfdd-{i}")
        rows.append(
            _make_fruit_row(
                path=f"tfdd/m_{i}_0.jpg",
                class_id="fruit_mold",
                source="tfdd_v3",
                domain="field",
                group=f"tfdd_v3:{orig}",
                sha256=_sha_text(f"tfdd-crop-{i}-0"),
                original_sha256=orig,
            )
        )
        if i == 0:
            rows.append(
                _make_fruit_row(
                    path="tfdd/m_0_1.jpg",
                    class_id="fruit_mold",
                    source="tfdd_v3",
                    domain="field",
                    group=f"tfdd_v3:{orig}",
                    sha256=_sha_text("tfdd-crop-0-1"),
                    original_sha256=orig,
                )
            )
    # tom2024 including one row sharing original_sha256 with the holdout source
    rows.append(
        _make_fruit_row(
            path="tom/dup_orig.jpg",
            class_id="fruit_healthy",
            source="tom2024",
            domain="field",
            group=f"tom2024:{_sha_text('lf-0')}",
            sha256=_sha_text("tom-dup-crop"),
            original_sha256=_sha_text("lf-0"),
        )
    )
    for i in range(15):
        orig = _sha_text(f"tom-{i}")
        rows.append(
            _make_fruit_row(
                path=f"tom/h_{i}.jpg",
                class_id="fruit_healthy",
                source="tom2024",
                domain="field",
                group=f"tom2024:{orig}",
                sha256=_sha_text(f"tom-crop-{i}"),
                original_sha256=orig,
            )
        )
    for i in range(15):
        orig = _sha_text(f"neg-{i}")
        rows.append(
            _make_fruit_row(
                path=f"leaf/{i}.jpg",
                class_id="not_tomato_fruit",
                source="ghana_ccmt",
                domain="other",
                group=f"neg:ghana:{i}",
                sha256=_sha_text(f"neg-crop-{i}"),
                original_sha256=orig,
            )
        )
    # fruit_target_spot also needs train groups outside the holdout source.
    for i in range(15):
        orig = _sha_text(f"ts-{i}")
        rows.append(
            _make_fruit_row(
                path=f"tom/ts_{i}.jpg",
                class_id="fruit_target_spot",
                source="tom2024",
                domain="field",
                group=f"tom2024:{orig}",
                sha256=_sha_text(f"ts-crop-{i}"),
                original_sha256=orig,
            )
        )

    built = build_rows(
        rows,
        classes=(
            "fruit_healthy",
            "fruit_mold",
            "fruit_target_spot",
            "not_tomato_fruit",
        ),
        seed="g2-fruit-v1",
        holdout_sources={"leaf_fruit_swtt5wy2pr"},
        forced_test_groups={forced_group},
    )
    train_val = [r for r in built if r["split"] in {"train", "val_select", "val_calib"}]
    test = [r for r in built if r["split"] == "test"]
    assert len(train_val) + len(test) == len(built)
    assert train_val and test
    assert {"train", "val_select", "val_calib"} <= {r["split"] for r in train_val}
    assert all(
        r["split"] == "test" for r in built if r["source"] == "leaf_fruit_swtt5wy2pr"
    )
    for key in ("group", "original_sha256", "sha256"):
        assert {r[key] for r in train_val}.isdisjoint({r[key] for r in test}), (
            f"Leakage detected between train/val and test on {key}"
        )


def test_lock_test_groups_holds_out_whole_source_and_min_three_groups() -> None:
    """lock_test_groups locks holdout_sources, forced_test_groups, and >=3 groups/class via _det_hash."""
    from ai.prepare_fruit import lock_test_groups

    rows: list[dict[str, str]] = []
    lf_groups = [f"leaf_fruit_swtt5wy2pr:lf_{i}" for i in range(5)]
    for i, grp in enumerate(lf_groups):
        rows.append(
            _make_fruit_row(
                path=f"lf/{i}.jpg",
                class_id="fruit_target_spot",
                source="leaf_fruit_swtt5wy2pr",
                domain="other",
                group=grp,
                sha256=_sha_text(f"lf-{i}"),
                original_sha256=_sha_text(f"lf-o-{i}"),
            )
        )

    sun_groups = [f"tom2024:sun_{i}" for i in range(8)]
    for i, grp in enumerate(sun_groups):
        rows.append(
            _make_fruit_row(
                path=f"tom/sun_{i}.jpg",
                class_id="fruit_sunburn",
                source="tom2024",
                domain="field",
                group=grp,
                sha256=_sha_text(f"sun-{i}"),
                original_sha256=_sha_text(f"sun-o-{i}"),
            )
        )

    hl_groups = [f"tom2024:hl_{i:02d}" for i in range(40)]
    for i, grp in enumerate(hl_groups):
        rows.append(
            _make_fruit_row(
                path=f"tom/hl_{i:02d}.jpg",
                class_id="fruit_healthy",
                source="tom2024",
                domain="field",
                group=grp,
                sha256=_sha_text(f"hl-{i}"),
                original_sha256=_sha_text(f"hl-o-{i}"),
            )
        )

    md_groups = [f"tfdd_v3:md_{i:02d}" for i in range(10)]
    for i, grp in enumerate(md_groups):
        rows.append(
            _make_fruit_row(
                path=f"tfdd/md_{i:02d}.jpg",
                class_id="fruit_mold",
                source="tfdd_v3",
                domain="field",
                group=grp,
                sha256=_sha_text(f"md-{i}"),
                original_sha256=_sha_text(f"md-o-{i}"),
            )
        )
    # Second crop in the same mold group must not count as a second group.
    rows.append(
        _make_fruit_row(
            path="tfdd/md_00_box1.jpg",
            class_id="fruit_mold",
            source="tfdd_v3",
            domain="field",
            group=md_groups[0],
            sha256=_sha_text("md-0-box1"),
            original_sha256=_sha_text("md-o-0"),
        )
    )

    forced = {"tom2024:sun_6", "tom2024:sun_7"}
    locked = lock_test_groups(
        rows,
        seed="g2-fruit-v1",
        holdout_sources={"leaf_fruit_swtt5wy2pr"},
        fraction=0.15,
        forced_test_groups=forced,
    )
    assert all(g in locked for g in lf_groups)
    assert forced <= locked

    groups_by_class: dict[str, set[str]] = {}
    for row in rows:
        groups_by_class.setdefault(row["class_id"], set()).add(row["group"])
    locked_by_class = {
        cls_id: grps & locked for cls_id, grps in groups_by_class.items()
    }
    assert min(len(grps) for grps in locked_by_class.values()) >= 3
    assert len(locked_by_class["fruit_sunburn"]) < len(sun_groups)
    assert len(locked_by_class["fruit_mold"]) == 3
    assert len(locked_by_class["fruit_healthy"]) == 6

    expected_hl = set(
        sorted(
            hl_groups,
            key=lambda g: hashlib.sha256(f"g2-fruit-v1:{g}".encode()).hexdigest(),
        )[:6]
    )
    expected_md = set(
        sorted(
            md_groups,
            key=lambda g: hashlib.sha256(f"g2-fruit-v1:{g}".encode()).hexdigest(),
        )[:3]
    )
    assert locked_by_class["fruit_healthy"] == expected_hl
    assert locked_by_class["fruit_mold"] == expected_md

    assert (
        lock_test_groups(
            list(reversed(rows)),
            seed="g2-fruit-v1",
            holdout_sources={"leaf_fruit_swtt5wy2pr"},
            fraction=0.15,
            forced_test_groups=forced,
        )
        == locked
    )
    other = lock_test_groups(
        rows,
        seed="different-seed",
        holdout_sources={"leaf_fruit_swtt5wy2pr"},
        fraction=0.15,
        forced_test_groups=forced,
    )
    assert other != locked


def test_negative_rows_relabel_leaf_images(tmp_path: Path) -> None:
    """negative_rows samples limit rows deterministically, relabeling to not_tomato_fruit."""
    from ai.prepare_fruit import negative_rows

    leaf_manifest, data_root, by_sha = _write_leaf_fixture(tmp_path, count=16)

    picked_a = negative_rows(leaf_manifest, data_root, limit=4, seed="s")
    picked_b = negative_rows(leaf_manifest, data_root, limit=4, seed="s")
    picked_c = negative_rows(leaf_manifest, data_root, limit=4, seed="other-seed")

    assert len(picked_a) == 4
    assert picked_a == picked_b
    assert {r["sha256"] for r in picked_a} != {r["sha256"] for r in picked_c}
    assert {r["class_id"] for r in picked_a} == {"not_tomato_fruit"}
    assert {r["domain"] for r in picked_a} == {"other"}
    assert all(r["group"].startswith("neg:") for r in picked_a)

    for row in picked_a:
        orig = by_sha[row["sha256"]]
        assert row["original_sha256"] == orig["original_sha256"]
        assert row["group"] == f"neg:{orig['group']}"
        assert (data_root / row["path"]).is_file() or Path(row["path"]).is_file()


def test_manifest_rejects_class_not_in_classes_json() -> None:
    """build_rows must raise ValueError matching 'class_id' for classes outside classes tuple."""
    from ai.prepare_fruit import build_rows

    rows = [
        _make_fruit_row(
            path="a.jpg",
            class_id="fruit_healthy",
            source="tom2024",
            domain="field",
            group=f"tom2024:{_sha_text('a')}",
            sha256=_sha_text("a"),
            original_sha256=_sha_text("a-orig"),
        ),
        _make_fruit_row(
            path="b.jpg",
            class_id="fruit_mold",
            source="tfdd_v3",
            domain="field",
            group=f"tfdd_v3:{_sha_text('b')}",
            sha256=_sha_text("b"),
            original_sha256=_sha_text("b-orig"),
        ),
        _make_fruit_row(
            path="c.jpg",
            class_id="not_tomato_fruit",
            source="ghana_ccmt",
            domain="other",
            group="neg:ghana:0",
            sha256=_sha_text("c"),
            original_sha256=_sha_text("c-orig"),
        ),
    ]

    with pytest.raises(ValueError, match="class_id"):
        build_rows(
            rows,
            classes=("fruit_healthy", "not_tomato_fruit"),
            seed="g2-fruit-v1",
            holdout_sources=set(),
        )


def test_build_rows_rejects_class_left_without_train_rows() -> None:
    """A class whose every group is locked to test must stop the build, not train silently without it."""
    from ai.prepare_fruit import build_rows

    def row(class_id: str, idx: int, source: str, domain: str) -> dict[str, str]:
        sha = _sha_text(f"{class_id}-{idx}")
        return _make_fruit_row(
            path=f"{class_id}/{idx}.png",
            class_id=class_id,
            source=source,
            domain=domain,
            group=f"{source}:{sha}",
            sha256=sha,
            original_sha256=sha,
        )

    rows = (
        [row("fruit_healthy", i, "tfdd_v3", "field") for i in range(60)]
        + [row("fruit_mold", i, "tfdd_v3", "field") for i in range(3)]
        + [row("not_tomato_fruit", i, "g2_leaf_neg", "other") for i in range(40)]
    )

    with pytest.raises(ValueError, match="fruit_mold"):
        build_rows(
            rows,
            classes=("fruit_healthy", "fruit_mold", "not_tomato_fruit"),
            seed="g2-fruit-v1",
        )


def test_load_classes_config_validates_schema(tmp_path: Path) -> None:
    """load_classes_config accepts real classes.json and rejects malformed schemas."""
    from ai.prepare_fruit import load_classes_config

    real_classes = (
        Path(__file__).resolve().parents[2] / "infra/data/fruit-v1/classes.json"
    )
    class_ids, deferred = load_classes_config(real_classes)
    assert class_ids == (
        "fruit_blossom_end_rot",
        "fruit_early_blight",
        "fruit_healthy",
        "fruit_late_blight",
        "fruit_mold",
        "fruit_sunburn",
        "fruit_target_spot",
        "not_tomato_fruit",
    )
    assert class_ids[-1] == "not_tomato_fruit"
    assert set(deferred) == {
        "fruit_anthracnose",
        "fruit_cracking",
        "fruit_fruitworm",
        "fruit_gray_mold",
    }
    assert all(
        isinstance(k, str) and isinstance(v, str) and v for k, v in deferred.items()
    )

    invalid_payloads: list[tuple[str, dict[str, Any]]] = [
        (
            "bad_schema_version",
            {
                "schema_version": 2,
                "class_ids": ["fruit_healthy", "not_tomato_fruit"],
                "deferred": {},
            },
        ),
        (
            "bool_schema_version",
            {
                "schema_version": True,
                "class_ids": ["fruit_healthy", "not_tomato_fruit"],
                "deferred": {},
            },
        ),
        (
            "duplicate_ids",
            {
                "schema_version": 1,
                "class_ids": ["fruit_healthy", "fruit_healthy", "not_tomato_fruit"],
                "deferred": {},
            },
        ),
        (
            "non_negative_last_element",
            {
                "schema_version": 1,
                "class_ids": ["not_tomato_fruit", "fruit_healthy"],
                "deferred": {},
            },
        ),
        (
            "invalid_id_pattern",
            {
                "schema_version": 1,
                "class_ids": ["Fruit_Healthy", "not_tomato_fruit"],
                "deferred": {},
            },
        ),
        (
            "non_fruit_prefix",
            {
                "schema_version": 1,
                "class_ids": ["healthy", "not_tomato_fruit"],
                "deferred": {},
            },
        ),
        (
            "deferred_overlaps_active",
            {
                "schema_version": 1,
                "class_ids": ["fruit_healthy", "not_tomato_fruit"],
                "deferred": {"fruit_healthy": "overlap"},
            },
        ),
    ]
    for name, payload in invalid_payloads:
        bad_path = tmp_path / f"{name}.json"
        bad_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match=r".*"):
            load_classes_config(bad_path)


@pytest.mark.parametrize("yolo_polygon", [False, True], ids=["detection", "polygon"])
def test_run_build_writes_atomic_zips_and_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, yolo_polygon: bool
) -> None:
    """End-to-end synthetic run_build produces safe lossless PNG zips, hashes, and 0 leakage."""
    from ai.prepare_fruit import MANIFEST_COLUMNS, run_build

    raw_root = tmp_path / "raw"
    color_idx = 0

    def next_color() -> tuple[int, int, int]:
        nonlocal color_idx
        color_idx += 1
        return (
            (color_idx * 29 + 13) % 256,
            (color_idx * 53 + 71) % 256,
            (color_idx * 97 + 19) % 256,
        )

    # 1. tfdd_v3 (YOLO): 2 .rf. siblings + 14 singletons Mold + 2 deferred Anthracnose
    tfdd_dir = raw_root / "tfdd_v3"
    (tfdd_dir / "train/labels").mkdir(parents=True, exist_ok=True)
    tfdd_names = [
        "1065_jpg.rf.aaaa1111aaaa1111.jpg",
        "1065_jpg.rf.bbbb2222bbbb2222.jpg",
        *(f"mold_{i:02d}.jpg" for i in range(14)),
    ]
    for name in tfdd_names:
        _make_colored_rgb(tfdd_dir / "train/images", name, 40, 30, next_color())
        _make_yolo_label(
            tfdd_dir / "train/labels",
            Path(name).with_suffix(".txt").name,
            ["0 0.2 0.2 0.8 0.2 0.8 0.8"] if yolo_polygon else ["0 0.5 0.5 0.6 0.6"],
        )
    for i in range(2):
        _make_colored_rgb(
            tfdd_dir / "train/images", f"anth_{i:02d}.jpg", 40, 30, next_color()
        )
        _make_yolo_label(
            tfdd_dir / "train/labels",
            f"anth_{i:02d}.txt",
            ["1 0.2 0.2 0.8 0.2 0.8 0.8"] if yolo_polygon else ["1 0.5 0.5 0.6 0.6"],
        )

    # 2. yongbo_liu_v1 (VOC): 4 GrayMold_Fruit + ignored GrayMold_Leaf
    voc_dir = raw_root / "yongbo_liu_v1"
    (voc_dir / "Annotations").mkdir(parents=True, exist_ok=True)
    for i in range(4):
        _make_colored_rgb(
            voc_dir / "JPEGImages", f"gm_{i:02d}.jpg", 60, 40, next_color()
        )
        _make_voc_xml(
            voc_dir / "Annotations",
            f"gm_{i:02d}.xml",
            [
                ("GrayMold_Fruit", 8.0, 5.0, 32.0, 30.0),
                ("GrayMold_Leaf", 36.0, 5.0, 56.0, 35.0),
            ],
            img_width=60,
            img_height=40,
        )

    # 3. tom2024 (folder + review CSV): 14 Healthy Fruit + 12 accepted Sunburn + 2 rejected + 1 unreviewed
    tom_dir = raw_root / "tom2024"
    for i in range(14):
        _make_colored_rgb(
            tom_dir / "Healthy Fruit", f"h_{i:02d}.jpg", 24, 24, next_color()
        )
    review_lines = ["path,decision,class_id"]
    for i in range(12):
        _make_colored_rgb(tom_dir / "Sunburn", f"s_{i:02d}.jpg", 24, 24, next_color())
        review_lines.append(f"Sunburn/s_{i:02d}.jpg,accept,fruit_sunburn")
    for i in range(2):
        _make_colored_rgb(tom_dir / "Sunburn", f"rej_{i:02d}.jpg", 24, 24, next_color())
        review_lines.append(f"Sunburn/rej_{i:02d}.jpg,reject,")
    _make_colored_rgb(tom_dir / "Alternaria", "alt_00.jpg", 24, 24, next_color())
    review_csv = tmp_path / "tom2024-review.csv"
    review_csv.write_text("\n".join(review_lines) + "\n", encoding="utf-8")

    # 4. leaf_fruit_swtt5wy2pr (folder): 14 Target Spot Fruits with crisp multi-pixel RGB pattern
    lf_dir = raw_root / "leaf_fruit_swtt5wy2pr" / "Target Spot Fruits"
    lf_dir.mkdir(parents=True, exist_ok=True)
    for i in range(14):
        img = Image.new("RGB", (8, 8), (10, 200, (30 + i * 7) % 256))
        img.putpixel((1, 0), (210, 40, (180 + i * 5) % 256))
        img.save(lf_dir / f"ts_{i:02d}.png")

    # 5. Leaf negatives
    leaf_manifest, leaf_root, _ = _write_leaf_fixture(tmp_path, count=14)

    classes_path = tmp_path / "classes.json"
    classes_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "class_ids": [
                    "fruit_healthy",
                    "fruit_mold",
                    "fruit_sunburn",
                    "fruit_target_spot",
                    "not_tomato_fruit",
                ],
                "deferred": {"fruit_anthracnose": "Deferred in synthetic fixture"},
            }
        ),
        encoding="utf-8",
    )

    sources_path = tmp_path / "sources.json"
    sources_path.write_text(
        json.dumps(
            {
                "tfdd_v3": {
                    "doi": "10.17632/ktfnhjspjn.3",
                    "license": "CC BY 4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "attribution": "TFDD v3",
                    "raw_dir": "raw/tfdd_v3",
                    "kind": "yolo",
                    "domain": "field",
                    "names": ["Mold", "Anthracnose"],
                    **({"yolo_polygon": True} if yolo_polygon else {}),
                    "label_map": {
                        "Mold": "fruit_mold",
                        "Anthracnose": "fruit_anthracnose",
                    },
                },
                "yongbo_liu_v1": {
                    "doi": "10.17632/c2x8rynybg.1",
                    "license": "CC BY 4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "attribution": "Yongbo Liu",
                    "raw_dir": "raw/yongbo_liu_v1",
                    "kind": "voc",
                    "domain": "controlled",
                    "label_map": {"GrayMold_Fruit": "fruit_mold"},
                },
                "tom2024": {
                    "doi": "10.17632/3d4yg89rtr.1",
                    "license": "CC BY 4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "attribution": "TOM2024",
                    "raw_dir": "raw/tom2024",
                    "kind": "folder",
                    "domain": "field",
                    "ambiguous_folders": [
                        "Sunburn",
                        "Alternaria",
                        "Tomato_late_blight",
                    ],
                    "review_csv": "tom2024-review.csv",
                    "label_map": {"Healthy Fruit": "fruit_healthy"},
                },
                "leaf_fruit_swtt5wy2pr": {
                    "doi": "10.17632/swtt5wy2pr.1",
                    "license": "CC BY 4.0",
                    "license_url": "https://creativecommons.org/licenses/by/4.0/",
                    "attribution": "Tomato Leaf and Fruit",
                    "raw_dir": "raw/leaf_fruit_swtt5wy2pr",
                    "kind": "folder",
                    "domain": "other",
                    "label_map": {"Target Spot Fruits": "fruit_target_spot"},
                },
            }
        ),
        encoding="utf-8",
    )

    import ai.prepare_fruit as prepare_fruit_mod

    dedupe_calls: list[int] = []

    def _spy_dedupe(records: Any, **_kw: Any) -> dict[str, str]:
        dedupe_calls.append(len(records))
        return {}

    monkeypatch.setattr(prepare_fruit_mod, "cross_source_duplicate_groups", _spy_dedupe)

    build_kwargs: dict[str, Any] = {
        "classes_path": classes_path,
        "base_dir": tmp_path,
        "leaf_manifest": leaf_manifest,
        "leaf_data_root": leaf_root,
        "negative_limit": 12,
        "seed": "g2-fruit-v1",
        "holdout_sources": set(),
    }
    out_dir = tmp_path / "colab-bundle"
    result = run_build(sources_path, out_dir, **build_kwargs)
    # v1 reproducibility: cross-source dedupe is opt-in.
    assert dedupe_calls == []
    run_build(
        sources_path,
        tmp_path / "colab-bundle-dedupe",
        cross_source_dedupe=True,
        **build_kwargs,
    )
    assert len(dedupe_calls) == 1 and dedupe_calls[0] > 0

    data_zip = out_dir / "g2-fruit-data.zip"
    test_zip = out_dir / "g2-fruit-test.zip"
    hashes_path = out_dir / "bundle-hashes.json"
    assert data_zip.is_file()
    assert test_zip.is_file()
    assert hashes_path.is_file()
    assert not list(out_dir.rglob("*.pending"))

    bundle_hashes = json.loads(hashes_path.read_text(encoding="utf-8"))
    assert bundle_hashes["leakage_pairs"] == 0
    assert result["leakage_pairs"] == 0
    assert (
        bundle_hashes["files_sha256"]["g2-fruit-data.zip"]
        == hashlib.sha256(data_zip.read_bytes()).hexdigest()
    )
    assert (
        bundle_hashes["files_sha256"]["g2-fruit-test.zip"]
        == hashlib.sha256(test_zip.read_bytes()).hexdigest()
    )

    def _read_zip_manifest(
        zip_path: Path, csv_name: str, expected_splits: set[str]
    ) -> list[dict[str, str]]:
        with ZipFile(zip_path) as zf:
            entries = zf.infolist()
            assert len(entries) == len({e.filename for e in entries})
            for entry in entries:
                assert not stat.S_ISLNK(entry.external_attr >> 16)
                parts = Path(entry.filename).parts
                assert not entry.filename.startswith("/") and ".." not in parts
            assert csv_name in zf.namelist()
            text = zf.read(csv_name).decode("utf-8")
            reader = csv.DictReader(io.StringIO(text, newline=""))
            assert reader.fieldnames == list(MANIFEST_COLUMNS)
            rows = list(reader)
            assert rows
            for row in rows:
                assert row["split"] in expected_splits
                assert row["class_id"] != "fruit_anthracnose"
                assert row["path"].endswith(".png")
                member_bytes = zf.read(row["path"])
                assert hashlib.sha256(member_bytes).hexdigest() == row["sha256"]
                with Image.open(io.BytesIO(member_bytes)) as im:
                    assert im.format == "PNG"
                    if row["source"] == "tfdd_v3":
                        assert im.size == (30, 22)
                    if row["class_id"] == "fruit_target_spot":
                        p0 = im.getpixel((0, 0))
                        p1 = im.getpixel((1, 0))
                        assert isinstance(p0, tuple) and isinstance(p1, tuple)
                        assert p0[:2] == (10, 200) and p1[:2] == (210, 40)
            return rows

    data_rows = _read_zip_manifest(
        data_zip, "manifest.csv", {"train", "val_select", "val_calib"}
    )
    test_rows = _read_zip_manifest(test_zip, "test.csv", {"test"})

    all_rows = data_rows + test_rows
    assert {"train", "val_select", "val_calib"} <= {r["split"] for r in data_rows}
    assert {r["split"] for r in test_rows} == {"test"}
    assert "not_tomato_fruit" in {r["class_id"] for r in data_rows}
    assert "not_tomato_fruit" in {r["class_id"] for r in test_rows}
    assert "fruit_anthracnose" not in {r["class_id"] for r in all_rows}

    # 16 tfdd Mold images collapse into 15 unique groups (the 2 .rf. siblings share 1 group & split)
    tfdd_mold_rows = [r for r in all_rows if r["source"] == "tfdd_v3"]
    assert len(tfdd_mold_rows) == 16
    group_counts = Counter(r["group"] for r in tfdd_mold_rows)
    assert sorted(group_counts.values()) == [*([1] * 14), 2]
    sibling_group = next(g for g, c in group_counts.items() if c == 2)
    sibling_rows = [r for r in tfdd_mold_rows if r["group"] == sibling_group]
    assert len({r["original_sha256"] for r in sibling_rows}) == 1
    assert len({r["split"] for r in sibling_rows}) == 1

    # Verify zero overlap across all 4 splits on group, original_sha256, sha256, path
    by_split = {
        sp: [r for r in all_rows if r["split"] == sp]
        for sp in ("train", "val_select", "val_calib", "test")
    }
    split_names = list(by_split)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            for field in ("group", "original_sha256", "sha256", "path"):
                a = {r[field] for r in by_split[split_names[i]] if r[field]}
                b = {r[field] for r in by_split[split_names[j]] if r[field]}
                assert not (a & b), (
                    f"Leakage between {split_names[i]} and {split_names[j]} on {field}"
                )


# ---------------------------------------------------------------------------
# Cross-source near-duplicate grouping
# ---------------------------------------------------------------------------


def _textured_scene(seed: int, size: int = 640, *, mirror: bool = False) -> Image.Image:
    """Horizontal gradient (stable dHash) with random blobs (SIFT keypoints)."""
    import random

    from PIL import ImageDraw

    rng = random.Random(seed)
    img = Image.linear_gradient("L").rotate(90).resize((size, size)).convert("RGB")
    if mirror:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    draw = ImageDraw.Draw(img)
    for _ in range(300):
        x, y = rng.randrange(size), rng.randrange(size)
        r = rng.randrange(4, 16)
        pixel = img.getpixel((x, y))
        assert isinstance(pixel, tuple)
        c = max(0, min(255, pixel[0] + rng.choice((-40, 40))))
        box = [x - r, y - r, x + r, y + r]
        if rng.random() < 0.5:
            draw.ellipse(box, fill=(c, c, c))
        else:
            draw.rectangle(box, fill=(c, c, c))
    return img


def test_dhash_stable_under_resize_and_jpeg() -> None:
    from ai.prepare_fruit import dhash64

    original = _textured_scene(1)
    buf = io.BytesIO()
    original.resize((320, 320)).save(buf, format="JPEG", quality=70)
    recompressed = Image.open(io.BytesIO(buf.getvalue()))
    other = _textured_scene(2, mirror=True)

    h = dhash64(original)
    assert 0 <= h < 2**64
    assert (h ^ dhash64(recompressed)).bit_count() <= 6
    assert (h ^ dhash64(other)).bit_count() > 6


def test_cross_source_duplicates_share_group(tmp_path: Path) -> None:
    from ai.prepare_fruit import (
        _BuildRecord,
        _ImageLoader,
        cross_source_duplicate_groups,
    )

    a = _textured_scene(1)
    paths = {
        "a": tmp_path / "a.png",
        "a_crop": tmp_path / "a_crop.png",
        "b": tmp_path / "b.png",
    }
    a.save(paths["a"])
    a.crop((32, 32, 608, 608)).save(paths["a_crop"])  # 90% Roboflow-style crop
    # Same gradient => same dHash bucket as A, so only SIFT can reject it.
    _textured_scene(2).save(paths["b"])

    def rec(name: str, source: str, group: str) -> _BuildRecord:
        return _BuildRecord(
            logical_path=f"{source}/{name}.png",
            class_id="fruit_healthy",
            source=source,
            domain="field",
            group=group,
            sha256=name,
            original_sha256=name,
            license="CC-BY-4.0",
            loader=_ImageLoader(kind="file", path=paths[name]),
            scene_image_path=paths[name],
        )

    records = [
        rec("a", "s_train", "s_train:scene:zzz"),
        rec("a_crop", "s_test", "s_test:scene:aaa"),
        rec("b", "s_train", "s_train:scene:bbb"),
        _BuildRecord(
            logical_path="s_test/none.png",
            class_id="fruit_healthy",
            source="s_test",
            domain="field",
            group="s_test:scene:none",
            sha256="none",
            original_sha256="none",
            license="CC-BY-4.0",
            loader=_ImageLoader(kind="file", path=paths["a"]),
            scene_image_path=None,
        ),
    ]

    remap = cross_source_duplicate_groups(records)
    for r in records:
        r.group = remap.get(r.group, r.group)

    groups = {r.sha256: r.group for r in records}
    assert groups["a"] == groups["a_crop"] == "s_test:scene:aaa"
    assert groups["b"] == "s_train:scene:bbb"
    assert groups["none"] == "s_test:scene:none"


def test_cross_source_candidates_found_when_top_chunk_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai.prepare_fruit as prepare_fruit_mod
    from ai.prepare_fruit import (
        _BuildRecord,
        _ImageLoader,
        cross_source_duplicate_groups,
    )

    a = _textured_scene(3)
    a_path, crop_path = tmp_path / "a.png", tmp_path / "crop.png"
    a.save(a_path)
    a.crop((32, 32, 608, 608)).save(crop_path)

    # Hashes differ by exactly one bit, inside the top 16 bits.
    fake = {640: 0x0123_4567_89AB_CDEF, 576: 0x0123_4567_89AB_CDEF ^ (1 << 60)}
    monkeypatch.setattr(prepare_fruit_mod, "dhash64", lambda im: fake[im.size[0]])

    def rec(path: Path, source: str, group: str) -> _BuildRecord:
        return _BuildRecord(
            logical_path=f"{source}/{path.name}",
            class_id="fruit_healthy",
            source=source,
            domain="field",
            group=group,
            sha256=path.name,
            original_sha256=path.name,
            license="CC-BY-4.0",
            loader=_ImageLoader(kind="file", path=path),
            scene_image_path=path,
        )

    records = [
        rec(a_path, "s_train", "s_train:g2"),
        rec(crop_path, "s_test", "s_test:g1"),
    ]
    assert cross_source_duplicate_groups(records) == {"s_train:g2": "s_test:g1"}


# ---------------------------------------------------------------------------
# v2: test lock by source role, stratified train/val split (Task 3)
# ---------------------------------------------------------------------------


def _v2_row(
    class_id: str, source: str, key: str, *, sha: str | None = None
) -> dict[str, str]:
    digest = sha if sha is not None else _sha_text(f"{source}-{class_id}-{key}")
    return _make_fruit_row(
        path=f"{source}/{class_id}/{key}.png",
        class_id=class_id,
        source=source,
        domain="field",
        group=f"{source}:{class_id}:{key}",
        sha256=digest,
        original_sha256=_sha_text(f"orig-{source}-{class_id}-{key}"),
    )


def test_test_sources_lock_only_pure_components() -> None:
    """Pure s_test components go to test; a component mixing s_test and s_train stays out."""
    from ai.prepare_fruit import lock_test_groups

    pure = [_v2_row("fruit_mold", "s_test", f"p{i}") for i in range(6)]
    shared = _sha_text("shared-scene")
    mixed = [
        _v2_row("fruit_mold", "s_test", "mix", sha=shared),
        _v2_row("fruit_mold", "s_train", "mix", sha=shared),
    ]
    train = [_v2_row("fruit_mold", "s_train", f"t{i}") for i in range(10)]
    rows = pure + mixed + train

    locked = lock_test_groups(
        rows,
        seed="g2-fruit-v2",
        holdout_sources=(),
        test_sources={"s_test"},
        min_test_groups=5,
    )

    assert locked == {r["group"] for r in pure}


def test_pure_test_component_with_v1_test_sha_is_not_locked() -> None:
    """A pure test-role component is denied when one identity belongs to v1 test."""
    from ai.prepare_fruit import lock_test_groups

    rows = [_v2_row("fruit_mold", "s_test", "m0", sha="old-test-sha")]
    locked = lock_test_groups(
        rows,
        seed="g2-fruit-v2",
        test_sources={"s_test"},
        never_test_shas={"old-test-sha"},
        min_test_groups=1,
    )
    assert locked == set()


def test_fallback_requires_exact_v1_train_val_key() -> None:
    """Train-role fallback rows need the exact v1 identity allowlist."""
    from ai.prepare_fruit import lock_test_groups

    row = _v2_row("fruit_sunburn", "s_train", "s0", sha="allow-sha")
    key = (
        row["class_id"],
        row["source"],
        row["sha256"],
        row["original_sha256"],
    )
    locked = lock_test_groups(
        [row],
        seed="g2-fruit-v2",
        test_sources={"s_test"},
        min_test_groups=1,
        v1_train_val_keys={key},
    )
    assert locked == {row["group"]}

    absent = lock_test_groups(
        [row],
        seed="g2-fruit-v2",
        test_sources={"s_test"},
        min_test_groups=1,
        v1_train_val_keys=set(),
    )
    assert absent == set()


def test_cross_field_v1_test_sha_blocks_entire_test_component() -> None:
    from ai.prepare_fruit import lock_test_groups

    first = _v2_row("fruit_mold", "s_test", "m0", sha="shared")
    second = _v2_row("fruit_mold", "s_test", "m1")
    second["original_sha256"] = "shared"
    assert not lock_test_groups(
        [first, second],
        seed="g2-fruit-v2",
        test_sources={"s_test"},
        never_test_shas={first["original_sha256"]},
        min_test_groups=1,
    )


def test_fallback_rejects_unproven_member_and_new_negatives() -> None:
    from ai.prepare_fruit import lock_test_groups

    rows = [
        _v2_row("not_tomato_fruit", "g2_leaf_neg", "proven"),
        _v2_row("not_tomato_fruit", "g2_leaf_neg", "new"),
        _v2_row("not_tomato_fruit", "g2_leaf_neg", "allowed"),
        _v2_row("not_tomato_fruit", "s_test", "new"),
    ]
    rows[1]["group"] = rows[0]["group"]
    keys = {
        (r["class_id"], r["source"], r["sha256"], r["original_sha256"])
        for r in (rows[0], rows[2])
    }
    assert lock_test_groups(
        rows,
        seed="g2-fruit-v2",
        test_sources={"s_test"},
        v1_train_val_keys=keys,
        min_test_groups=2,
    ) == {rows[2]["group"]}


def test_build_rows_keeps_original_sha_for_roboflow_test_denial() -> None:
    from ai.prepare_fruit import build_rows

    rf_rows = [_v2_row("fruit_mold", "s_test", f"m{i}") for i in range(2)]
    for i, row in enumerate(rf_rows):
        row["path"] = f"s_test/scene.rf.0{i}.png"
    train = [_v2_row("fruit_mold", "s_train", "m0")]
    built = build_rows(
        rf_rows + train,
        classes=("fruit_mold",),
        seed="g2-fruit-v2",
        test_sources={"s_test"},
        never_test_shas={rf_rows[0]["original_sha256"]},
        v1_train_val_keys=set(),
        min_test_groups=1,
        report_only_classes={"fruit_mold"},
    )
    rf_built = [row for row in built if row["source"] == "s_test"]
    assert len({row["group"] for row in rf_built}) == 1
    assert {row["original_sha256"] for row in rf_built} == {
        row["original_sha256"] for row in rf_rows
    }
    assert {row["split"] for row in rf_built} != {"test"}


def test_build_rows_counts_connected_test_components() -> None:
    from ai.prepare_fruit import build_rows

    rows = [
        _v2_row("fruit_mold", "s_test", "m0", sha="shared"),
        _v2_row("fruit_mold", "s_test", "m1", sha="shared"),
        _v2_row("fruit_mold", "s_test", "m2"),
    ]
    rows.append(_v2_row("fruit_mold", "s_train", "m0"))
    with pytest.raises(ValueError, match=r"fruit_mold \(2\)"):
        build_rows(
            rows,
            classes=("fruit_mold",),
            seed="g2-fruit-v2",
            test_sources={"s_test"},
            v1_train_val_keys=set(),
            min_test_groups=3,
        )


def test_test_sources_fill_missing_class_excluding_v1_test() -> None:
    """A class absent from test sources is filled to min_test_groups, never from v1 test SHAs."""
    from ai.prepare_fruit import lock_test_groups

    sun = [_v2_row("fruit_sunburn", "s_train", f"s{i}") for i in range(10)]
    never = {sun[0]["sha256"], sun[1]["sha256"], sun[2]["original_sha256"]}
    blocked = {sun[0]["group"], sun[1]["group"], sun[2]["group"]}
    mold = [_v2_row("fruit_mold", "s_test", f"m{i}") for i in range(5)]
    rows = sun + mold

    def run(rows_in: list[dict[str, str]]) -> set[str]:
        return lock_test_groups(
            rows_in,
            seed="g2-fruit-v2",
            holdout_sources=(),
            test_sources={"s_test"},
            never_test_shas=never,
            min_test_groups=5,
        )

    locked = run(rows)
    sun_locked = locked & {r["group"] for r in sun}
    assert len(sun_locked) == 5
    assert sun_locked.isdisjoint(blocked)
    assert {r["group"] for r in mold} <= locked
    assert run(list(reversed(rows))) == locked


def test_test_sources_reject_mixed_holdout_args() -> None:
    """test_sources cannot be combined with holdout_sources or forced_test_groups."""
    from ai.prepare_fruit import lock_test_groups

    rows = [_v2_row("fruit_mold", "s_test", f"m{i}") for i in range(5)]
    with pytest.raises(ValueError, match="holdout_sources"):
        lock_test_groups(
            rows, seed="g2-fruit-v2", holdout_sources={"x"}, test_sources={"s_test"}
        )
    with pytest.raises(ValueError, match="forced_test_groups"):
        lock_test_groups(
            rows,
            seed="g2-fruit-v2",
            holdout_sources=(),
            forced_test_groups={rows[0]["group"]},
            test_sources={"s_test"},
        )


def _min_groups_rows() -> tuple[list[dict[str, str]], set[str]]:
    healthy = [_v2_row("fruit_healthy", "s_test", f"h{i}") for i in range(6)] + [
        _v2_row("fruit_healthy", "s_train", f"h{i}") for i in range(40)
    ]
    mold_train = [_v2_row("fruit_mold", "s_train", f"m{i}") for i in range(6)]
    mold = [_v2_row("fruit_mold", "s_test", f"m{i}") for i in range(4)] + mold_train
    neg = [_v2_row("not_tomato_fruit", "g2_leaf_neg", f"n{i}") for i in range(40)]
    return healthy + mold + neg, {r["sha256"] for r in mold_train}


def test_build_rows_requires_min_test_groups() -> None:
    """A class left with fewer than min_test_groups test groups fails unless report-only."""
    from ai.prepare_fruit import build_rows

    rows, never = _min_groups_rows()
    classes = ("fruit_healthy", "fruit_mold", "not_tomato_fruit")
    kwargs: dict[str, Any] = {
        "classes": classes,
        "seed": "g2-fruit-v2",
        "test_sources": {"s_test"},
        "never_test_shas": never,
        "min_test_groups": 5,
    }

    with pytest.raises(ValueError, match="fruit_mold"):
        build_rows(rows, **kwargs)

    built = build_rows(rows, report_only_classes={"fruit_mold"}, **kwargs)
    test_groups = Counter(
        cid
        for cid, _ in {
            (r["class_id"], r["group"]) for r in built if r["split"] == "test"
        }
    )
    assert test_groups["fruit_mold"] == 4
    assert test_groups["fruit_healthy"] >= 5
    assert test_groups["not_tomato_fruit"] >= 5
    assert not any(r["sha256"] in never and r["split"] == "test" for r in built)

    with pytest.raises(ValueError, match="fruit_unknown"):
        build_rows(rows, report_only_classes={"fruit_unknown"}, **kwargs)


def test_stratified_split_covers_every_stratum() -> None:
    """Every (class, source) stratum with >=3 components gets val_select and val_calib groups."""
    from ai.prepare_fruit import _count_leakage_pairs, stratified_three_way_split

    shared = _sha_text("linked")
    rows = (
        [_v2_row("fruit_mold", "tfdd_v3", f"t{i}") for i in range(4)]
        + [_v2_row("fruit_healthy", "src_a", f"a{i}") for i in range(30)]
        + [_v2_row("fruit_mold", "src_b", f"b{i}") for i in range(20)]
        + [
            _v2_row("fruit_healthy", "src_a", "link1", sha=shared),
            _v2_row("fruit_healthy", "src_a", "link2", sha=shared),
        ]
    )

    split = stratified_three_way_split(rows, seed="g2-fruit-v2")

    assert set(split) == {r["group"] for r in rows}
    tfdd = [split[r["group"]] for r in rows if r["source"] == "tfdd_v3"]
    assert "val_select" in tfdd
    assert "val_calib" in tfdd
    assert "train" in tfdd
    for stratum_src in ("src_a", "src_b"):
        got = {split[r["group"]] for r in rows if r["source"] == stratum_src}
        assert got == {"train", "val_select", "val_calib"}
    assert split["src_a:fruit_healthy:link1"] == split["src_a:fruit_healthy:link2"]
    assert stratified_three_way_split(list(reversed(rows)), seed="g2-fruit-v2") == split
    built = [{**r, "split": split[r["group"]]} for r in rows]
    assert _count_leakage_pairs(built) == 0
    train_share = sum(v == "train" for v in split.values()) / len(split)
    assert 0.6 <= train_share <= 0.8


def test_read_v1_test_shas_collects_test_rows(tmp_path: Path) -> None:
    """--v1-manifest yields sha256 and original_sha256 of split == test rows only."""
    from ai.prepare_fruit import read_v1_test_shas

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "path,split,sha256,original_sha256\n"
        "a.png,test,aaa,bbb\n"
        "b.png,train,ccc,ddd\n"
        "c.png,test,eee,\n",
        encoding="utf-8",
    )
    assert read_v1_test_shas(manifest) == {"aaa", "bbb", "eee"}

    bad = tmp_path / "bad.csv"
    bad.write_text("path,split,sha256\na.png,test,aaa\n", encoding="utf-8")
    with pytest.raises(ValueError, match="original_sha256"):
        read_v1_test_shas(bad)
    with pytest.raises(ValueError, match="does not exist"):
        read_v1_test_shas(tmp_path / "missing.csv")


def test_run_build_passes_test_sources_from_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_build derives test_sources from role == test and forwards v2 test-lock options."""
    import ai.prepare_fruit as prepare_fruit_mod
    from ai.prepare_fruit import run_build

    color = iter(range(1, 200))
    for source in ("s_train", "s_test"):
        for i in range(3):
            c = next(color)
            _make_colored_rgb(
                tmp_path / "raw" / source / "Healthy Fruit",
                f"h_{i}.jpg",
                16,
                16,
                (c * 37 % 256, c * 71 % 256, c * 13 % 256),
            )
    leaf_manifest, leaf_root, _ = _write_leaf_fixture(tmp_path, count=4)
    classes_path = tmp_path / "classes.json"
    classes_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "class_ids": ["fruit_healthy", "not_tomato_fruit"],
                "deferred": {},
            }
        ),
        encoding="utf-8",
    )

    def write_sources(test_role: str) -> Path:
        cfg = {
            source: {
                "doi": "10.0/x",
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "attribution": source,
                "raw_dir": f"raw/{source}",
                "kind": "folder",
                "domain": "field",
                "label_map": {"Healthy Fruit": "fruit_healthy"},
                "role": role,
            }
            for source, role in (("s_train", "train"), ("s_test", test_role))
        }
        path = tmp_path / f"sources-{test_role}.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return path

    v1_manifest = tmp_path / "v1-manifest.csv"
    v1_manifest.write_text(
        "path,class_id,source,split,sha256,original_sha256\n"
        "a.png,fruit_healthy,s_train,test,aaa,bbb\n"
        "b.png,fruit_healthy,s_train,val_calib,ccc,ddd\n",
        encoding="utf-8",
    )

    captured: dict[str, Any] = {}

    class _Stop(Exception):
        pass

    def _spy_build_rows(rows: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        raise _Stop

    monkeypatch.setattr(prepare_fruit_mod, "build_rows", _spy_build_rows)
    common: dict[str, Any] = {
        "classes_path": classes_path,
        "base_dir": tmp_path,
        "leaf_manifest": leaf_manifest,
        "leaf_data_root": leaf_root,
        "negative_limit": 4,
        "seed": "g2-fruit-v2",
    }

    with pytest.raises(_Stop):
        run_build(
            write_sources("test"),
            tmp_path / "out",
            v1_manifest=v1_manifest,
            min_test_groups=7,
            report_only_classes=["fruit_healthy"],
            **common,
        )
    assert captured["test_sources"] == {"s_test"}
    assert captured["never_test_shas"] == {"aaa", "bbb"}
    assert captured["v1_train_val_keys"] == {("fruit_healthy", "s_train", "ccc", "ddd")}
    assert captured["min_test_groups"] == 7
    assert captured["report_only_classes"] == ["fruit_healthy"]

    with pytest.raises(ValueError, match="role 'test'"):
        run_build(
            write_sources("train"),
            tmp_path / "out",
            v1_manifest=v1_manifest,
            **common,
        )

    # v1 path: forced test group names follow the cross-source remap.
    monkeypatch.setattr(
        prepare_fruit_mod,
        "cross_source_duplicate_groups",
        lambda records, **_kw: {"old:group": "new:group"},
    )
    captured.clear()
    with pytest.raises(_Stop):
        run_build(
            write_sources("train"),
            tmp_path / "out",
            cross_source_dedupe=True,
            forced_test_groups=["old:group"],
            **common,
        )
    assert captured["test_sources"] == set()
    assert "new:group" in captured["forced_test_groups"]
    assert "old:group" not in captured["forced_test_groups"]


# ---------------------------------------------------------------------------
# G2-Fruit v3 Task 3: collect_fruit_records and whole-fruit crop policy
# ---------------------------------------------------------------------------


def _v3_fruit_image(
    *, offset: int = 0, color: tuple[int, int, int] = (200, 40, 30)
) -> Image.Image:
    """600x400 white studio photo: grey shadow then a red disc centred at (300+offset, 180)."""
    from PIL import ImageDraw

    img = Image.new("RGB", (600, 400), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.ellipse((200 + offset, 270, 400 + offset, 310), fill=(150, 150, 150))
    draw.ellipse((200 + offset, 80, 400 + offset, 280), fill=color)
    return img


def _v3_source(
    raw_dir: str, kind: str, crop: str, label_map: dict[str, str], **extra: object
) -> dict[str, object]:
    entry: dict[str, object] = {
        "doi": "10.0/x",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "synthetic",
        "raw_dir": raw_dir,
        "kind": kind,
        "domain": "other",
        "label_map": label_map,
        "crop": crop,
        **extra,
    }
    return entry


def _v3_yolo_whitebg_source(tmp_path: Path, *, blank: bool = False) -> dict[str, Any]:
    from ai.prepare_fruit import load_sources_config

    raw = tmp_path / "raw" / "src"
    (raw / "train" / "images").mkdir(parents=True)
    (raw / "train" / "labels").mkdir(parents=True)
    _v3_fruit_image().save(raw / "train" / "images" / "fruit.jpg", quality=95)
    poly = "0 " + " ".join(
        f"{x / 600:.6f} {y / 400:.6f}"
        for x, y in ((375, 155), (425, 155), (425, 205), (375, 205))
    )
    (raw / "train" / "labels" / "fruit.txt").write_text(poly + "\n", encoding="utf-8")
    if blank:
        Image.new("RGB", (300, 300), (245, 245, 245)).save(
            raw / "train" / "images" / "blank.jpg", quality=95
        )
        (raw / "train" / "labels" / "blank.txt").write_text(
            "0 0.3 0.3 0.7 0.3 0.7 0.7 0.3 0.7\n", encoding="utf-8"
        )
    cfg = tmp_path / "sources.json"
    cfg.write_text(
        json.dumps(
            {
                "src": _v3_source(
                    "raw/src",
                    "yolo",
                    "whitebg_union",
                    {"EB": "fruit_early_blight"},
                    names=["EB"],
                    yolo_polygon=True,
                )
            }
        ),
        encoding="utf-8",
    )
    return load_sources_config(cfg)


def test_collect_records_whitebg_union_crops_whole_fruit(tmp_path: Path) -> None:
    from ai.prepare_fruit import collect_fruit_records

    records, counter = collect_fruit_records(
        _v3_yolo_whitebg_source(tmp_path),
        base_dir=tmp_path,
        active_classes={"fruit_early_blight"},
        deferred_classes=set(),
    )
    assert len(records) == 1 and not counter
    rec = records[0]
    assert rec.box_index == 0
    assert rec.loader.kind == "crop_box" and rec.loader.pad == 0.10
    assert rec.loader.box is not None
    x1, y1, x2, y2 = rec.loader.box
    assert x1 <= 204 and y1 <= 84 and x2 >= 396 and y2 >= 276  # whole disc
    assert x1 <= 379 and y1 <= 159 and x2 >= 421 and y2 >= 201  # lesion polygon


def test_collect_records_whitebg_failure_is_counted_and_skipped(tmp_path: Path) -> None:
    from ai.prepare_fruit import collect_fruit_records

    records, counter = collect_fruit_records(
        _v3_yolo_whitebg_source(tmp_path, blank=True),
        base_dir=tmp_path,
        active_classes={"fruit_early_blight"},
        deferred_classes=set(),
    )
    assert [Path(r.logical_path).name for r in records] == ["fruit.jpg"]
    assert counter["src:whitebg_failed"] == 1


def test_collect_records_folder_whitebg_tightens_crop(tmp_path: Path) -> None:
    from ai.prepare_fruit import (
        _render_png_bytes,
        collect_fruit_records,
        load_sources_config,
    )

    folder = tmp_path / "raw" / "lf" / "Target Spot Fruits"
    folder.mkdir(parents=True)
    _v3_fruit_image().save(folder / "ts.jpg", quality=95)
    cfg = tmp_path / "sources.json"
    cfg.write_text(
        json.dumps(
            {
                "lf": _v3_source(
                    "raw/lf",
                    "folder",
                    "whitebg",
                    {"Target Spot Fruits": "fruit_target_spot"},
                )
            }
        ),
        encoding="utf-8",
    )
    records, counter = collect_fruit_records(
        load_sources_config(cfg),
        base_dir=tmp_path,
        active_classes={"fruit_target_spot"},
        deferred_classes=set(),
    )
    assert len(records) == 1 and not counter
    rec = records[0]
    assert rec.box_index is None
    assert rec.loader.kind == "crop_box" and rec.loader.box is not None
    for got, want in zip(rec.loader.box, (200, 80, 400, 280), strict=True):
        assert abs(got - want) <= 4
    assert rec.sha256 == hashlib.sha256(_render_png_bytes(rec.loader)).hexdigest()


def _v3_build_fixture(tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    """Two folder sources (tom: 14 healthy, lf: 14 whitebg target spot + 1 blank)."""
    raw = tmp_path / "raw"
    for i in range(14):
        _make_colored_rgb(
            raw / "tom" / "Healthy Fruit",
            f"h_{i:02d}.jpg",
            24,
            24,
            ((i * 29 + 13) % 256, (i * 53) % 256, 90),
        )
    ts_dir = raw / "lf" / "Target Spot Fruits"
    ts_dir.mkdir(parents=True)
    for i in range(14):
        _v3_fruit_image(offset=i * 5, color=(200, 40 + i, 30)).save(
            ts_dir / f"ts_{i:02d}.png"
        )
    Image.new("RGB", (300, 300), (245, 245, 245)).save(ts_dir / "blank.png")
    leaf_manifest, leaf_root, _ = _write_leaf_fixture(tmp_path, count=14)
    classes_path = tmp_path / "classes.json"
    classes_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "class_ids": ["fruit_healthy", "fruit_target_spot", "not_tomato_fruit"],
                "deferred": {},
            }
        ),
        encoding="utf-8",
    )
    sources_path = tmp_path / "sources.json"
    sources_path.write_text(
        json.dumps(
            {
                "tom": _v3_source(
                    "raw/tom", "folder", "box", {"Healthy Fruit": "fruit_healthy"}
                ),
                "lf": _v3_source(
                    "raw/lf",
                    "folder",
                    "whitebg",
                    {"Target Spot Fruits": "fruit_target_spot"},
                ),
            }
        ),
        encoding="utf-8",
    )
    kwargs: dict[str, Any] = {
        "classes_path": classes_path,
        "base_dir": tmp_path,
        "leaf_manifest": leaf_manifest,
        "leaf_data_root": leaf_root,
        "negative_limit": 12,
        "seed": "g2-fruit-v3",
    }
    return sources_path, kwargs


def test_run_build_receipt_reports_skipped(tmp_path: Path) -> None:
    from ai.prepare_fruit import run_build

    sources_path, kwargs = _v3_build_fixture(tmp_path)
    run_build(sources_path, tmp_path / "bundle", **kwargs)
    receipt = json.loads(
        (tmp_path / "bundle" / "bundle-hashes.json").read_text(encoding="utf-8")
    )
    assert receipt["counts"]["skipped"] == {"lf:whitebg_failed": 1}


# ---------------------------------------------------------------------------
# G2-Fruit v3 Task 4: exclusions and group overrides
# ---------------------------------------------------------------------------


def _v3_record(
    source: str, sha: str, box_index: int | None = None, group: str | None = None
) -> Any:
    from ai.prepare_fruit import _BuildRecord, _ImageLoader

    return _BuildRecord(
        logical_path=f"{source}/{sha}/{box_index}",
        class_id="fruit_healthy",
        source=source,
        domain="other",
        group=group or f"{source}:{sha}",
        sha256=_sha_text(f"{source}{sha}{box_index}"),
        original_sha256=sha,
        license="CC BY 4.0",
        loader=_ImageLoader(kind="file", path=Path("x.png")),
        box_index=box_index,
    )


def _write_csv(path: Path, header: str, rows: list[str]) -> Path:
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def test_load_exclusions_ignores_keep_and_extra_columns(tmp_path: Path) -> None:
    from ai.prepare_fruit import load_exclusions

    csv_path = _write_csv(
        tmp_path / "ex.csv",
        "source,original_sha256,decision,reason,sheet,cell,reviewer",
        [
            f"s,{'a' * 64},keep,,1,0,r",
            f"s,{'b' * 64},exclude,calyx_only,1,1,r",
            f"s,{'c' * 64},uncertain,unclear,1,2,r",
        ],
    )
    assert load_exclusions([csv_path]) == {
        ("s", "b" * 64, None): ("exclude", "calyx_only"),
        ("s", "c" * 64, None): ("uncertain", "unclear"),
    }


def test_load_exclusions_rejects_blank_or_unknown_decision(tmp_path: Path) -> None:
    from ai.prepare_fruit import load_exclusions

    for bad in ("", "relabel"):
        csv_path = _write_csv(
            tmp_path / "bad.csv",
            "source,original_sha256,box_index,decision,reason",
            [f"s,{'a' * 64},,exclude,x", f"s,{'b' * 64},,{bad},x"],
        )
        with pytest.raises(ValueError, match=r"bad\.csv.*3"):
            load_exclusions([csv_path])


def test_load_exclusions_rejects_conflicting_decisions(tmp_path: Path) -> None:
    from ai.prepare_fruit import load_exclusions

    one = _write_csv(
        tmp_path / "one.csv",
        "source,original_sha256,decision,reason",
        [f"s,{'a' * 64},exclude,x"],
    )
    two = _write_csv(
        tmp_path / "two.csv",
        "source,original_sha256,decision,reason",
        [f"s,{'a' * 64},uncertain,y"],
    )
    with pytest.raises(ValueError, match="conflict"):
        load_exclusions([one, two])


def test_apply_exclusions_box_index_none_matches_all_boxes() -> None:
    from ai.prepare_fruit import apply_exclusions

    sha = "a" * 64
    records = [
        _v3_record("s", sha, 0),
        _v3_record("s", sha, 1),
        _v3_record("s", "b" * 64, 0),
    ]
    kept, counts = apply_exclusions(
        records, {("s", sha, None): ("exclude", "calyx_only")}
    )
    assert [(r.original_sha256, r.box_index) for r in kept] == [("b" * 64, 0)]
    assert counts == {"s": {"calyx_only": 2}}
    kept, counts = apply_exclusions(records, {("s", sha, 1): ("uncertain", "unclear")})
    assert [(r.original_sha256, r.box_index) for r in kept] == [
        (sha, 0),
        ("b" * 64, 0),
    ]
    assert counts == {"s": {"unclear": 1}}


def test_apply_exclusions_rejects_stale_row() -> None:
    from ai.prepare_fruit import apply_exclusions

    with pytest.raises(ValueError, match="s.*" + "f" * 64):
        apply_exclusions(
            [_v3_record("s", "a" * 64)], {("s", "f" * 64, None): ("exclude", "x")}
        )


def test_group_overrides_reject_conflict_and_bad_prefix(tmp_path: Path) -> None:
    from ai.prepare_fruit import load_group_overrides

    good = _write_csv(
        tmp_path / "ok.csv",
        "source,original_sha256,group",
        [f"s,{'a' * 64},s:fruit:x", f"s,{'b' * 64},s:fruit:x"],
    )
    assert load_group_overrides(good) == {
        ("s", "a" * 64): "s:fruit:x",
        ("s", "b" * 64): "s:fruit:x",
    }
    conflict = _write_csv(
        tmp_path / "conflict.csv",
        "source,original_sha256,group",
        [f"s,{'a' * 64},s:fruit:x", f"s,{'a' * 64},s:fruit:y"],
    )
    with pytest.raises(ValueError, match="s:fruit"):
        load_group_overrides(conflict)
    prefix = _write_csv(
        tmp_path / "prefix.csv",
        "source,original_sha256,group",
        [f"s,{'a' * 64},other:fruit:x"],
    )
    with pytest.raises(ValueError, match="prefix"):
        load_group_overrides(prefix)


def test_apply_group_overrides_only_merges() -> None:
    from ai.prepare_fruit import apply_group_overrides

    a = _v3_record("src", "a" * 64, group="s1")
    b = _v3_record("src", "b" * 64, group="s1")
    c = _v3_record("src", "c" * 64)
    d = _v3_record("src", "d" * 64)
    apply_group_overrides(
        [a, b, c, d],
        {("src", "a" * 64): "src:fruit:x", ("src", "c" * 64): "src:fruit:x"},
    )
    assert {r.group for r in (a, b, c)} == {"src:fruit:x"}
    assert d.group == f"src:{'d' * 64}"
    with pytest.raises(ValueError, match="e" * 64):
        apply_group_overrides([a], {("src", "e" * 64): "src:fruit:x"})


def test_run_build_applies_exclusions_and_overrides(tmp_path: Path) -> None:
    from ai.prepare_fruit import run_build

    sources_path, kwargs = _v3_build_fixture(tmp_path)
    folder = tmp_path / "raw" / "tom" / "Healthy Fruit"
    sha = [
        hashlib.sha256((folder / f"h_{i:02d}.jpg").read_bytes()).hexdigest()
        for i in range(3)
    ]
    ex = _write_csv(
        tmp_path / "ex.csv",
        "source,original_sha256,decision,reason",
        [f"tom,{sha[0]},exclude,bad_label"],
    )
    ov = _write_csv(
        tmp_path / "ov.csv",
        "source,original_sha256,group",
        [f"tom,{sha[1]},tom:fruit:x", f"tom,{sha[2]},tom:fruit:x"],
    )
    run_build(
        sources_path,
        tmp_path / "bundle",
        exclusions=[ex],
        group_overrides=ov,
        **kwargs,
    )
    rows: list[dict[str, str]] = []
    for name, member in (
        ("g2-fruit-data.zip", "manifest.csv"),
        ("g2-fruit-test.zip", "test.csv"),
    ):
        with ZipFile(tmp_path / "bundle" / name) as zf:
            rows.extend(csv.DictReader(io.StringIO(zf.read(member).decode("utf-8"))))
    assert not [r for r in rows if r["original_sha256"] == sha[0]]
    groups = {r["group"] for r in rows if r["original_sha256"] in sha[1:]}
    assert groups == {"tom:fruit:x"}
    receipt = json.loads(
        (tmp_path / "bundle" / "bundle-hashes.json").read_text(encoding="utf-8")
    )
    assert receipt["counts"]["excluded"] == {"tom": {"bad_label": 1}}


# --- G2-Fruit v3 Task 8: test_fraction / split_sources ---


def test_load_sources_config_test_fraction(tmp_path: Path) -> None:
    """test_fraction in (0, 1) is accepted only with role train."""
    from ai.prepare_fruit import load_sources_config

    cfg_path = tmp_path / "sources.json"

    def load(**extra: object) -> dict[str, dict[str, object]]:
        cfg_path.write_text(
            json.dumps({"tfdd_v3": {**_tfdd_source_entry(), **extra}}),
            encoding="utf-8",
        )
        return load_sources_config(cfg_path)  # type: ignore[return-value]

    assert "test_fraction" not in load()["tfdd_v3"]
    assert load(test_fraction=0.3)["tfdd_v3"]["test_fraction"] == 0.3
    assert load(role="train", test_fraction=0.3)["tfdd_v3"]["test_fraction"] == 0.3
    for bad in (0, 1, 0.0, 1.0, -0.1, "0.3", True, None):
        with pytest.raises(ValueError, match="tfdd_v3"):
            load(test_fraction=bad)
    with pytest.raises(ValueError, match="tfdd_v3"):
        load(role="test", test_fraction=0.3)


def _test_group_reps(rows: list[dict[str, str]], locked: set[str]) -> Counter[str]:
    return Counter(
        cid
        for cid, _ in {
            (r["class_id"], r["group"]) for r in rows if r["group"] in locked
        }
    )


def test_lock_test_groups_split_source_fraction_per_class() -> None:
    """round(fraction * candidates) components per class, deterministic per seed."""
    from ai.prepare_fruit import lock_test_groups

    rows = [_v2_row("fruit_mold", "a", f"x{i}") for i in range(10)] + [
        _v2_row("fruit_healthy", "a", f"y{i}") for i in range(4)
    ]
    kwargs: dict[str, Any] = {"seed": "g2-fruit-v3", "split_sources": {"a": 0.3}}
    locked = lock_test_groups(rows, **kwargs)
    counts = _test_group_reps(rows, locked)
    assert counts["fruit_mold"] == 3
    assert counts["fruit_healthy"] == 1
    assert lock_test_groups(rows, **kwargs) == locked
    assert lock_test_groups(rows, seed="other-seed", split_sources={"a": 0.3}) != locked


def test_lock_test_groups_split_source_never_splits_component() -> None:
    """Groups sharing a hash move together; components touching another source stay out."""
    from ai.prepare_fruit import lock_test_groups

    twin = _sha_text("twin")
    cross = _sha_text("cross")
    base = [_v2_row("fruit_mold", "a", f"x{i}") for i in range(10)]
    twins = [
        _v2_row("fruit_mold", "a", "t1", sha=twin),
        _v2_row("fruit_mold", "a", "t2", sha=twin),
    ]
    mixed = [
        _v2_row("fruit_mold", "a", "m", sha=cross),
        _v2_row("fruit_mold", "b", "m", sha=cross),
    ]
    rows = base + twins + mixed
    for seed in (f"s{i}" for i in range(40)):
        locked = lock_test_groups(rows, seed=seed, split_sources={"a": 0.5})
        assert ("a:fruit_mold:t1" in locked) == ("a:fruit_mold:t2" in locked)
        assert "a:fruit_mold:m" not in locked
        assert "b:fruit_mold:m" not in locked


def test_lock_test_groups_split_source_fills_only_negatives() -> None:
    """A class missing from the split source gets no test; negatives are filled."""
    from ai.prepare_fruit import lock_test_groups

    cross = _sha_text("negative-positive-component")
    rows = (
        [_v2_row("fruit_mold", "a", f"x{i}") for i in range(10)]
        + [_v2_row("fruit_healthy", "b", f"h{i}") for i in range(20)]
        + [_v2_row("not_tomato_fruit", "n", f"n{i}") for i in range(20)]
        + [
            _v2_row("fruit_healthy", "b", "mixed", sha=cross),
            _v2_row("not_tomato_fruit", "n", "mixed", sha=cross),
        ]
    )
    locked = lock_test_groups(
        rows, seed="g2-fruit-v3", split_sources={"a": 0.3}, min_test_groups=5
    )
    counts = _test_group_reps(rows, locked)
    assert counts["fruit_mold"] == 3
    assert counts["fruit_healthy"] == 0
    assert counts["not_tomato_fruit"] == 5
    assert "b:fruit_healthy:mixed" not in locked
    assert "n:not_tomato_fruit:mixed" not in locked
    conflicts: tuple[dict[str, Any], ...] = (
        {"test_sources": {"b"}},
        {"holdout_sources": {"b"}},
        {"forced_test_groups": {"b:fruit_healthy:h0"}},
    )
    for conflict in conflicts:
        with pytest.raises(ValueError, match="split_sources"):
            lock_test_groups(
                rows, seed="g2-fruit-v3", split_sources={"a": 0.3}, **conflict
            )


@pytest.mark.parametrize("other_hash_field", ["original_sha256", "sha256"])
def test_build_rows_split_source_keeps_original_hash_components_together(
    other_hash_field: str,
) -> None:
    from ai.prepare_fruit import build_rows

    first = _v2_row("fruit_healthy", "tom2024", "repeat-a")
    second = _v2_row("fruit_healthy", "tom2024", "repeat-b")
    second[other_hash_field] = first["original_sha256"]
    rows = (
        [first, second]
        + [_v2_row("fruit_healthy", "tom2024", f"fruit{i}") for i in range(10)]
        + [_v2_row("not_tomato_fruit", "n", f"n{i}") for i in range(8)]
    )
    seen_test_statuses: set[bool] = set()
    for seed in (f"split{i}" for i in range(12)):
        built = build_rows(
            rows,
            classes=("fruit_healthy", "not_tomato_fruit"),
            seed=seed,
            split_sources={"tom2024": 0.3},
            min_test_groups=1,
        )
        split_by_group = {r["group"]: r["split"] for r in built}
        assert split_by_group[first["group"]] == split_by_group[second["group"]]
        seen_test_statuses.add(split_by_group[first["group"]] == "test")
    assert seen_test_statuses == {True, False}


def test_build_rows_split_source_short_class_requires_report_only() -> None:
    """With split_sources, a class below min_test_groups fails unless report-only."""
    from ai.prepare_fruit import build_rows

    rows = (
        [_v2_row("fruit_healthy", "a", f"h{i}") for i in range(20)]
        + [_v2_row("fruit_mold", "a", f"m{i}") for i in range(10)]
        + [_v2_row("not_tomato_fruit", "n", f"n{i}") for i in range(20)]
    )
    kwargs: dict[str, Any] = {
        "classes": ("fruit_healthy", "fruit_mold", "not_tomato_fruit"),
        "seed": "g2-fruit-v3",
        "split_sources": {"a": 0.3},
        "min_test_groups": 5,
    }
    with pytest.raises(ValueError, match="fruit_mold"):
        build_rows(rows, **kwargs)

    built = build_rows(rows, report_only_classes={"fruit_mold"}, **kwargs)
    test_groups = Counter(
        cid
        for cid, _ in {
            (r["class_id"], r["group"]) for r in built if r["split"] == "test"
        }
    )
    assert test_groups == {"fruit_healthy": 6, "fruit_mold": 3, "not_tomato_fruit": 5}
    assert {r["split"] for r in built if r["source"] == "a"} >= {"test", "train"}
