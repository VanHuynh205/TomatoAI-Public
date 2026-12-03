"""Offline fruit dataset cropping, folder intake, and raw SHA-256 inventory."""

from __future__ import annotations

import argparse
import csv
import errno
import hashlib
import io
import json
import math
import os
import re
import stat
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal, NoReturn, Required, TypedDict
from xml.parsers import expat
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from PIL import Image, ImageOps

from ai.artifacts import _local
from ai.contracts import CLASS_ID_PATTERN
from ai.data import _decode_rgb
from ai.fruit_crop import union_box, white_background_fruit_box

_LABEL_LIMIT = 1_000_000
_XML_LIMIT = 1_000_000
_JSON_LIMIT = 1_000_000
_CSV_LIMIT = 10_000_000
_IMAGE_ZIP_LIMIT = 50_000_000
_IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
)
_REPARSE_ATTRIBUTE = 0x400
_REVIEW_HEADER = ["path", "decision", "class_id"]
_SOURCE_KINDS = frozenset({"yolo", "voc", "folder"})
_SOURCE_DOMAINS = frozenset({"field", "controlled", "other"})
_ALLOWED_SOURCE_KEYS = frozenset(
    {
        "doi",
        "license",
        "license_url",
        "license_note",
        "attribution",
        "raw_dir",
        "kind",
        "domain",
        "names",
        "yolo_polygon",
        "label_map",
        "ambiguous_folders",
        "review_csv",
        "role",
        "test_fraction",
        "crop",
    }
)
TOM2024_AMBIGUOUS_FOLDERS: frozenset[str] = frozenset(
    {"Sunburn", "Alternaria", "Tomato_late_blight"}
)
MANIFEST_COLUMNS: tuple[str, ...] = (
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
_CLASSES_KEYS = frozenset({"schema_version", "class_ids", "deferred"})
_ROBOFLOW_RE = re.compile(r"^(.*)\.rf\.[0-9a-fA-F]+\.[^.]+$")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_FIXED_ZIP_DATE = (2026, 11, 22, 0, 0, 0)
_A4_LEAF_TRAINVAL_STRATA: tuple[tuple[str, str], ...] = (
    ("Bushy Stunt Virus", "2/1/2026"),
    ("Early Blight Leaf", "07/12/25"),
    ("Healthy Leaf", "13/02/26"),
    ("Leaf Curl Virus", "02/01/26"),
    ("Leaf Curl Virus", "14/02/26"),
)
_A4_LEAF_TEST_STRATA: tuple[tuple[str, str], ...] = (
    ("Healthy Leaf", "06/12/25"),
    ("Early Blight Leaf", "16/02/26"),
    ("Late Blight leaf", "11/02/26"),
)
_TFDD_RAW_FOLDER_ALIASES: dict[str, str] = {
    "blossomendrot": "blossomendroot",
}


class SourceConfig(TypedDict, total=False):
    """Validated dataset source configuration from sources.json."""

    doi: Required[str]
    license: Required[str]
    license_url: Required[str]
    attribution: Required[str]
    raw_dir: Required[str]
    kind: Required[Literal["yolo", "voc", "folder"]]
    domain: Required[str]
    label_map: Required[dict[str, str]]
    role: Required[Literal["train", "test"]]
    crop: Required[Literal["box", "whitebg_union", "whitebg"]]
    test_fraction: float
    license_note: str
    names: list[str]
    yolo_polygon: bool
    ambiguous_folders: list[str]
    review_csv: str


@dataclass(frozen=True)
class FruitSample:
    """Cropped or whole fruit sample tied to immutable raw provenance."""

    source: str
    raw_path: str
    raw_sha256: str
    box_index: int | None
    raw_label: str
    image: Image.Image


def _validate_args(pad: float, source: str) -> None:
    if type(pad) not in (int, float) or not math.isfinite(pad) or pad < 0:
        raise ValueError("pad must be a finite non-negative number")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be non-empty")


def _parse_float(token: str, what: str) -> float:
    if "_" in token:
        raise ValueError(f"{what} must be a finite number")
    try:
        value = float(token)
    except ValueError as error:
        raise ValueError(f"{what} must be a finite number") from error
    if not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number")
    return value


def _is_reparse(entry: Path) -> tuple[bool, os.stat_result]:
    info = entry.lstat()
    reparse = (
        stat.S_ISLNK(info.st_mode)
        or entry.is_junction()
        or bool((getattr(info, "st_file_attributes", 0) or 0) & _REPARSE_ATTRIBUTE)
    )
    return reparse, info


def _require_dir(local_root: Path) -> None:
    try:
        reparse, info = _is_reparse(local_root)
    except OSError as error:
        raise ValueError("root must be a directory") from error
    if reparse or not stat.S_ISDIR(info.st_mode):
        raise ValueError("root must be a directory")


@contextmanager
def _open_regular_file(
    local_path: Path,
) -> Iterator[tuple[io.BufferedReader, os.stat_result]]:
    reparse, linfo = _is_reparse(local_path)
    if reparse or not stat.S_ISREG(linfo.st_mode):
        raise ValueError(f"{local_path.name} is not a regular file")
    nofollow = os.O_NOFOLLOW if hasattr(os, "O_NOFOLLOW") else 0
    try:
        with open(
            local_path,
            "rb",
            opener=lambda path, flags: os.open(path, flags | nofollow),
        ) as stream:
            finfo = os.fstat(stream.fileno())
            if not stat.S_ISREG(finfo.st_mode) or (
                linfo.st_ino
                and (linfo.st_dev, linfo.st_ino) != (finfo.st_dev, finfo.st_ino)
            ):
                raise ValueError(f"{local_path.name} is not a regular file")
            yield stream, finfo
    except OSError as error:
        if error.errno == getattr(errno, "ELOOP", None):
            raise ValueError(f"{local_path.name} is not a regular file") from error
        raise


def _read_bounded(local_path: Path, limit: int) -> bytes:
    with _open_regular_file(local_path) as (stream, info):
        if info.st_size > limit:
            raise ValueError(f"{local_path.name} exceeds size limit")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{local_path.name} exceeds size limit")
    return data


def _read_image_and_sha256(local_path: Path) -> tuple[Image.Image, str]:
    with _open_regular_file(local_path) as (stream, _info):
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        image = _decode_rgb(stream)
    return image, digest


def _crop_box(
    image: Image.Image,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    pad: float,
) -> Image.Image:
    width, height = image.size
    if x2 <= 0 or x1 >= width or y2 <= 0 or y1 >= height:
        raise ValueError("box lies outside image bounds")
    bw = x2 - x1
    bh = y2 - y1
    left = max(0, math.floor(round(x1 - pad * bw, 9)))
    top = max(0, math.floor(round(y1 - pad * bh, 9)))
    right = min(width, math.ceil(round(x2 + pad * bw, 9)))
    bottom = min(height, math.ceil(round(y2 + pad * bh, 9)))
    if right <= left or bottom <= top:
        raise ValueError("cropped box has empty area after clamping")
    return image.crop((left, top, right, bottom))


def _reject_dtd(*_args: object) -> NoReturn:
    raise ValueError("DTD and entities are forbidden in VOC XML")


def _parse_voc_xml(raw: bytes) -> ET.Element:
    parser = expat.ParserCreate()
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartDoctypeDeclHandler = _reject_dtd
    parser.EntityDeclHandler = _reject_dtd
    parser.UnparsedEntityDeclHandler = _reject_dtd
    parser.NotationDeclHandler = _reject_dtd
    parser.ExternalEntityRefHandler = _reject_dtd
    try:
        parser.Parse(raw, True)
    except expat.ExpatError as error:
        raise ValueError(f"invalid VOC XML: {error}") from error
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as error:
        raise ValueError(f"invalid VOC XML: {error}") from error
    if root.tag != "annotation":
        raise ValueError("VOC XML root must be <annotation>")
    return root


def crop_yolo(
    image_path: Path,
    label_path: Path,
    names: Sequence[str],
    *,
    pad: float = 0.10,
    source: str,
    yolo_polygon: bool = False,
) -> list[FruitSample]:
    """Crop normalized detection boxes, or polygon bounds if opted in."""
    local_image = _local(image_path)
    local_label = _local(label_path)
    _validate_args(pad, source)
    if isinstance(names, (str, bytes)):
        raise TypeError("names must be a sequence of class names")

    boxes = _parse_yolo_boxes(local_label, names, yolo_polygon=yolo_polygon)
    rgb, raw_sha256 = _read_image_and_sha256(local_image)
    raw_path = str(image_path)
    samples: list[FruitSample] = []
    with rgb:
        width, height = rgb.size
        for box_index, raw_label, cx, cy, w, h in boxes:
            x1 = (cx - w / 2.0) * width
            y1 = (cy - h / 2.0) * height
            x2 = (cx + w / 2.0) * width
            y2 = (cy + h / 2.0) * height
            samples.append(
                FruitSample(
                    source=source,
                    raw_path=raw_path,
                    raw_sha256=raw_sha256,
                    box_index=box_index,
                    raw_label=raw_label,
                    image=_crop_box(rgb, x1, y1, x2, y2, pad),
                )
            )
    return samples


def crop_voc(
    image_path: Path,
    xml_path: Path,
    keep: set[str],
    *,
    pad: float = 0.10,
    source: str,
) -> list[FruitSample]:
    """Crop selected Pascal VOC objects from an EXIF-oriented RGB image."""
    local_image = _local(image_path)
    local_xml = _local(xml_path)
    _validate_args(pad, source)

    tree = _parse_voc_xml(_read_bounded(local_xml, _XML_LIMIT))
    boxes: list[tuple[int, str, float, float, float, float]] = []
    for box_index, obj in enumerate(tree.findall("object")):
        raw_name = obj.findtext("name")
        if raw_name is None or not raw_name.strip():
            raise ValueError("VOC object missing <name>")
        label = raw_name.strip()
        if label not in keep:
            continue
        bndbox = obj.find("bndbox")
        if bndbox is None:
            raise ValueError(f"VOC object {label!r} missing <bndbox>")
        coords: list[float] = []
        for tag in ("xmin", "ymin", "xmax", "ymax"):
            text = bndbox.findtext(tag)
            if text is None:
                raise ValueError(f"VOC <bndbox> missing <{tag}>")
            coords.append(_parse_float(text, f"VOC <{tag}>"))
        xmin, ymin, xmax, ymax = coords
        if xmax <= xmin or ymax <= ymin:
            raise ValueError("VOC <bndbox> must have xmax > xmin and ymax > ymin")
        boxes.append((box_index, label, xmin, ymin, xmax, ymax))

    rgb, raw_sha256 = _read_image_and_sha256(local_image)
    raw_path = str(image_path)
    samples: list[FruitSample] = []
    with rgb:
        for box_index, label, xmin, ymin, xmax, ymax in boxes:
            samples.append(
                FruitSample(
                    source=source,
                    raw_path=raw_path,
                    raw_sha256=raw_sha256,
                    box_index=box_index,
                    raw_label=label,
                    image=_crop_box(rgb, xmin, ymin, xmax, ymax, pad),
                )
            )
    return samples


def folder_samples(
    root: Path,
    mapping: Mapping[str, str],
    *,
    source: str,
) -> list[FruitSample]:
    """Load RGB images from mapped subdirectories, skipping unmapped and reparse entries."""
    local_root = _local(root)
    _require_dir(local_root)
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be non-empty")
    if not mapping:
        return []

    candidates: list[tuple[str, str, Path]] = []
    for subdir in sorted(local_root.iterdir(), key=lambda p: p.name):
        if subdir.name not in mapping:
            continue
        reparse, dir_info = _is_reparse(subdir)
        if reparse or not stat.S_ISDIR(dir_info.st_mode):
            continue
        raw_label = subdir.name
        pending = [subdir]
        while pending:
            current = pending.pop()
            for entry in sorted(current.iterdir(), key=lambda p: p.name):
                entry_reparse, info = _is_reparse(entry)
                if entry_reparse:
                    continue
                if stat.S_ISDIR(info.st_mode):
                    pending.append(entry)
                    continue
                if (
                    stat.S_ISREG(info.st_mode)
                    and entry.suffix.lower() in _IMAGE_EXTENSIONS
                ):
                    rel = entry.relative_to(local_root).as_posix()
                    candidates.append((rel, raw_label, entry))

    candidates.sort(key=lambda item: item[0])
    samples: list[FruitSample] = []
    for rel, raw_label, entry in candidates:
        rgb, raw_sha256 = _read_image_and_sha256(entry)
        samples.append(
            FruitSample(
                source=source,
                raw_path=str(root / rel),
                raw_sha256=raw_sha256,
                box_index=None,
                raw_label=raw_label,
                image=rgb,
            )
        )
    return samples


def raw_inventory(root: Path) -> list[dict[str, str]]:
    """Return sorted SHA-256 inventory for regular files under root, skipping reparse points."""
    local_root = _local(root)
    _require_dir(local_root)

    rows: list[dict[str, str]] = []
    pending = [local_root]
    while pending:
        current = pending.pop()
        for entry in sorted(current.iterdir(), key=lambda p: p.name):
            reparse, info = _is_reparse(entry)
            if reparse:
                continue
            if stat.S_ISDIR(info.st_mode):
                pending.append(entry)
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            try:
                with _open_regular_file(entry) as (stream, finfo):
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
            except ValueError:
                continue
            rows.append(
                {
                    "path": entry.relative_to(local_root).as_posix(),
                    "bytes": str(finfo.st_size),
                    "sha256": digest,
                }
            )
    rows.sort(key=lambda row: row["path"])
    return rows


def _require_non_empty_str(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    return value.strip()


def _validate_class_id(value: object, what: str = "class_id") -> str:
    if not isinstance(value, str) or re.fullmatch(CLASS_ID_PATTERN, value) is None:
        raise ValueError(f"{what} does not match CLASS_ID_PATTERN: {value!r}")
    if not (value.startswith("fruit_") or value == "not_tomato_fruit"):
        raise ValueError(
            f"{what} must start with 'fruit_' or equal 'not_tomato_fruit': {value!r}"
        )
    return value


def _validate_rel_path(value: object, what: str) -> str:
    text = _require_non_empty_str(value, what)
    if (
        "\x00" in text
        or "://" in text
        or text.startswith(("/", "\\"))
        or PureWindowsPath(text).drive != ""
        or PurePosixPath(text).is_absolute()
        or PureWindowsPath(text).is_absolute()
    ):
        raise ValueError(f"{what} must be a safe relative path: {value!r}")
    parts = text.replace("\\", "/").split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(
            f"{what} must not contain empty, '.' or '..' segments: {value!r}"
        )
    return "/".join(parts)


def _resolve_under_base(base: Path, rel: str, what: str) -> Path:
    rel_norm = _validate_rel_path(rel, what)
    candidate = _local(base / rel_norm)
    if not candidate.is_relative_to(base):
        raise ValueError(f"{what} escapes base directory: {rel!r}")
    return candidate


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _write_text_atomic(target: Path, content: str) -> Path:
    local_target = _local(target)
    parent = local_target.parent
    parent.mkdir(parents=True, exist_ok=True)
    parent = _local(parent)
    _require_dir(parent)
    try:
        reparse, info = _is_reparse(local_target)
    except FileNotFoundError:
        pass
    else:
        if reparse or not stat.S_ISREG(info.st_mode):
            raise ValueError(f"output target is not a regular file: {local_target}")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=parent,
            prefix=f".{local_target.name}.",
            suffix=".pending",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, local_target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return local_target


def audit_counts(
    samples: Iterable[FruitSample],
    label_map: Mapping[str, Mapping[str, str]],
) -> dict[str, dict[str, int]]:
    """Count unique original images (raw_sha256) per canonical class_id and source."""
    groups: dict[str, dict[str, set[str]]] = {}
    for sample in samples:
        if sample.source not in label_map:
            raise ValueError(f"missing label_map for source {sample.source!r}")
        source_map = label_map[sample.source]
        if sample.raw_label not in source_map:
            raise ValueError(
                f"unmapped raw_label {sample.raw_label!r} for source {sample.source!r}"
            )
        class_id = _validate_class_id(
            source_map[sample.raw_label],
            f"label_map[{sample.source!r}][{sample.raw_label!r}]",
        )
        if not sample.raw_sha256:
            raise ValueError("sample.raw_sha256 must be non-empty")
        groups.setdefault(class_id, {}).setdefault(sample.source, set()).add(
            sample.raw_sha256
        )
    return {
        class_id: {source: len(hashes) for source, hashes in sorted(by_source.items())}
        for class_id, by_source in sorted(groups.items())
    }


def load_review_csv(
    review_csv: Path,
) -> dict[str, tuple[Literal["accept", "reject"], str | None]]:
    """Load and validate a manual review CSV with exact header path,decision,class_id."""
    local_path = _local(review_csv)
    try:
        text = _read_bounded(local_path, _CSV_LIMIT).decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("review CSV must be valid UTF-8") from error

    reader = csv.reader(io.StringIO(text, newline=""))
    header = next(reader, None)
    if header != _REVIEW_HEADER:
        raise ValueError(
            f"review CSV header must be {_REVIEW_HEADER!r}, got {header!r}"
        )

    rows: dict[str, tuple[Literal["accept", "reject"], str | None]] = {}
    for line_no, row in enumerate(reader, start=2):
        if len(row) != 3:
            raise ValueError(f"review CSV line {line_no}: expected 3 columns")
        rel = _validate_rel_path(row[0], f"review CSV line {line_no} path")
        if rel in rows:
            raise ValueError(f"duplicate review CSV path: {rel!r}")
        decision = row[1].strip()
        raw_class_id = row[2].strip()
        if decision == "accept":
            class_id = _validate_class_id(
                raw_class_id, f"review CSV line {line_no} class_id"
            )
            rows[rel] = ("accept", class_id)
        elif decision == "reject":
            rows[rel] = ("reject", None)
        else:
            raise ValueError(f"review CSV line {line_no}: invalid decision {row[1]!r}")
    return rows


_EXCLUSION_DECISIONS = frozenset({"keep", "exclude", "uncertain"})


def _read_decision_csv(
    path: Path, required: Sequence[str]
) -> list[tuple[int, dict[str, str]]]:
    local_path = _local(path)
    try:
        text = _read_bounded(local_path, _CSV_LIMIT).decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path.name}: CSV must be valid UTF-8") from error
    reader = csv.DictReader(io.StringIO(text, newline=""))
    missing = [col for col in required if col not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"{path.name}: missing columns {', '.join(missing)}")
    return [
        (line_no, {k: (v or "").strip() for k, v in row.items() if k is not None})
        for line_no, row in enumerate(reader, start=2)
    ]


def _require_sha(value: str, where: str) -> str:
    if _HEX64_RE.fullmatch(value) is None:
        raise ValueError(f"{where}: original_sha256 must be 64 lowercase hex chars")
    return value


def load_exclusions(
    paths: Sequence[Path],
) -> dict[tuple[str, str, int | None], tuple[str, str]]:
    """Load adjudication CSVs: ``(source, original_sha256, box_index) -> (decision, reason)``.

    ``keep`` rows and extra columns (sheet, cell, reviewer) are ignored; an empty
    ``box_index`` means every box of the image.
    """
    result: dict[tuple[str, str, int | None], tuple[str, str]] = {}
    for path in paths:
        rows = _read_decision_csv(
            path, ("source", "original_sha256", "decision", "reason")
        )
        for line_no, row in rows:
            where = f"{path.name} line {line_no}"
            decision = row["decision"]
            if decision not in _EXCLUSION_DECISIONS:
                raise ValueError(f"{where}: invalid decision {decision!r}")
            if decision == "keep":
                continue
            source = _require_non_empty_str(row["source"], f"{where} source")
            sha = _require_sha(row["original_sha256"], where)
            raw_box = row.get("box_index", "")
            if raw_box == "":
                box_index: int | None = None
            elif raw_box.isdigit():
                box_index = int(raw_box)
            else:
                raise ValueError(f"{where}: box_index must be empty or an integer")
            reason = _require_non_empty_str(row["reason"], f"{where} reason")
            key = (source, sha, box_index)
            if key in result and result[key] != (decision, reason):
                raise ValueError(
                    f"{where}: conflicting decision for {source} {sha} box {box_index}"
                )
            result[key] = (decision, reason)
    return result


def apply_exclusions(
    records: Sequence[_BuildRecord],
    exclusions: Mapping[tuple[str, str, int | None], tuple[str, str]],
) -> tuple[list[_BuildRecord], dict[str, dict[str, int]]]:
    """Drop excluded/uncertain records; return the rest and counts by source and reason."""
    used: set[tuple[str, str, int | None]] = set()
    kept: list[_BuildRecord] = []
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for rec in records:
        hit = None
        for key in (
            (rec.source, rec.original_sha256, rec.box_index),
            (rec.source, rec.original_sha256, None),
        ):
            if key in exclusions:
                hit = key
                break
        if hit is None:
            kept.append(rec)
            continue
        used.add(hit)
        counts[rec.source][exclusions[hit][1]] += 1
    stale = sorted(set(exclusions) - used, key=lambda k: (k[0], k[1], k[2] or -1))
    if stale:
        source, sha, box = stale[0]
        raise ValueError(
            f"exclusion matches no record: source={source} original_sha256={sha} "
            f"box_index={box} ({len(stale)} stale rows)"
        )
    return kept, {src: dict(sorted(c.items())) for src, c in sorted(counts.items())}


def load_group_overrides(path: Path) -> dict[tuple[str, str], str]:
    """Load physical-fruit group overrides ``(source, original_sha256) -> group``."""
    result: dict[tuple[str, str], str] = {}
    for line_no, row in _read_decision_csv(
        path, ("source", "original_sha256", "group")
    ):
        where = f"{path.name} line {line_no}"
        source = _require_non_empty_str(row["source"], f"{where} source")
        sha = _require_sha(row["original_sha256"], where)
        group = row["group"]
        if not group.startswith(f"{source}:fruit:") or group == f"{source}:fruit:":
            raise ValueError(f"{where}: group must have prefix {source}:fruit:")
        key = (source, sha)
        if key in result and result[key] != group:
            raise ValueError(
                f"{where}: {source} {sha} assigned to {result[key]} and {group}"
            )
        result[key] = group
    return result


def apply_group_overrides(
    records: Sequence[_BuildRecord], overrides: Mapping[tuple[str, str], str]
) -> None:
    """Merge current groups into override targets in place; never split a group."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    matched: set[tuple[str, str]] = set()
    for rec in records:
        target = overrides.get((rec.source, rec.original_sha256))
        if target is None:
            continue
        matched.add((rec.source, rec.original_sha256))
        a, b = find(rec.group), find(target)
        if a != b:
            parent[max(a, b)] = min(a, b)
    stale = sorted(set(overrides) - matched)
    if stale:
        source, sha = stale[0]
        raise ValueError(
            f"group override matches no record: source={source} original_sha256={sha}"
        )
    # Name each merged component after its smallest override target.
    name: dict[str, str] = {}
    for target in sorted(set(overrides.values())):
        name.setdefault(find(target), target)
    for rec in records:
        if rec.group in parent:
            rec.group = name.get(find(rec.group), rec.group)


def reviewed_folder_samples(
    root: Path,
    mapping: Mapping[str, str],
    *,
    source: str,
    ambiguous_folders: Collection[str] = (),
    review_csv: Path | None = None,
) -> tuple[list[FruitSample], dict[str, str]]:
    """Load folder samples while blocking bulk-mapping of ambiguous folders."""
    ambiguous = set(ambiguous_folders)
    overlap = sorted(ambiguous.intersection(mapping))
    if overlap:
        raise ValueError(
            f"ambiguous folders cannot be bulk-mapped: {', '.join(overlap)}"
        )

    samples = folder_samples(root, mapping, source=source)
    effective_map = dict(mapping)
    if review_csv is None:
        return samples, effective_map

    local_root = _local(root)
    reviews = load_review_csv(review_csv)
    for rel_path, (decision, class_id) in sorted(reviews.items()):
        top_folder = PurePosixPath(rel_path).parts[0]
        if top_folder in mapping:
            raise ValueError(
                f"review path {rel_path!r} overlaps bulk-mapped folder {top_folder!r}"
            )
        if ambiguous and top_folder not in ambiguous:
            raise ValueError(f"review path {rel_path!r} is outside ambiguous folders")
        if decision != "accept" or class_id is None:
            continue

        current = local_root
        for part in PurePosixPath(rel_path).parts:
            current = current / part
            try:
                reparse, _info = _is_reparse(current)
            except FileNotFoundError as error:
                raise ValueError(f"review file not found: {rel_path!r}") from error
            if reparse:
                raise ValueError(f"review path traverses reparse point: {rel_path!r}")
        if not current.is_relative_to(local_root):
            raise ValueError(f"review path escapes root: {rel_path!r}")

        rgb, raw_sha256 = _read_image_and_sha256(current)
        existing = effective_map.get(class_id)
        if existing is not None and existing != class_id:
            raise ValueError(f"review class_id {class_id!r} conflicts with mapping")
        effective_map[class_id] = class_id
        samples.append(
            FruitSample(
                source=source,
                raw_path=str(root / rel_path),
                raw_sha256=raw_sha256,
                box_index=None,
                raw_label=class_id,
                image=rgb,
            )
        )

    samples.sort(key=lambda item: item.raw_path)
    return samples, effective_map


def load_sources_config(sources_path: Path) -> dict[str, SourceConfig]:
    """Load and validate bounded fruit dataset source definitions from JSON."""
    local_path = _local(sources_path)
    try:
        text = _read_bounded(local_path, _JSON_LIMIT).decode("utf-8-sig")
        raw_obj = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ValueError(f"invalid sources JSON: {error}") from error
    if not isinstance(raw_obj, dict) or not raw_obj:
        raise ValueError("sources config must be a non-empty JSON object")

    configs: dict[str, SourceConfig] = {}
    for source_id, raw_entry in raw_obj.items():
        if (
            not isinstance(source_id, str)
            or re.fullmatch(CLASS_ID_PATTERN, source_id) is None
        ):
            raise ValueError(f"invalid source_id: {source_id!r}")
        if not isinstance(raw_entry, dict) or not raw_entry:
            raise ValueError(f"source {source_id!r} must be a non-empty JSON object")
        unknown = sorted(set(raw_entry) - _ALLOWED_SOURCE_KEYS)
        if unknown:
            raise ValueError(
                f"source {source_id!r} has unknown keys: {', '.join(unknown)}"
            )

        doi = _require_non_empty_str(raw_entry.get("doi"), f"{source_id}.doi")
        license_name = _require_non_empty_str(
            raw_entry.get("license"), f"{source_id}.license"
        )
        license_url = _require_non_empty_str(
            raw_entry.get("license_url"), f"{source_id}.license_url"
        )
        if not license_url.startswith(("https://", "http://")):
            raise ValueError(f"{source_id}.license_url must be http(s)")
        attribution = _require_non_empty_str(
            raw_entry.get("attribution"), f"{source_id}.attribution"
        )
        raw_dir = _validate_rel_path(raw_entry.get("raw_dir"), f"{source_id}.raw_dir")
        domain = _require_non_empty_str(raw_entry.get("domain"), f"{source_id}.domain")
        if domain not in _SOURCE_DOMAINS:
            raise ValueError(
                f"{source_id}.domain must be one of {sorted(_SOURCE_DOMAINS)}, got {domain!r}"
            )

        raw_kind = raw_entry.get("kind")
        if not isinstance(raw_kind, str) or raw_kind not in _SOURCE_KINDS:
            raise ValueError(
                f"{source_id}.kind must be one of {sorted(_SOURCE_KINDS)}, got {raw_kind!r}"
            )
        kind: Literal["yolo", "voc", "folder"]
        if raw_kind == "yolo":
            kind = "yolo"
        elif raw_kind == "voc":
            kind = "voc"
        else:
            kind = "folder"

        raw_label_map = raw_entry.get("label_map")
        if not isinstance(raw_label_map, dict) or not raw_label_map:
            raise ValueError(f"{source_id}.label_map must be a non-empty object")
        label_map: dict[str, str] = {}
        for raw_label, target_class in raw_label_map.items():
            clean_label = _require_non_empty_str(
                raw_label, f"{source_id}.label_map key"
            )
            label_map[clean_label] = _validate_class_id(
                target_class, f"{source_id}.label_map[{clean_label!r}]"
            )

        raw_role = raw_entry.get("role", "train")
        if raw_role == "train":
            role: Literal["train", "test"] = "train"
        elif raw_role == "test":
            role = "test"
        else:
            raise ValueError(
                f"{source_id}.role must be 'train' or 'test', got {raw_role!r}"
            )

        raw_crop = raw_entry.get("crop", "box")
        crop: Literal["box", "whitebg_union", "whitebg"]
        if raw_crop == "box":
            crop = "box"
        elif raw_crop == "whitebg_union" and kind == "yolo":
            crop = "whitebg_union"
        elif raw_crop == "whitebg" and kind == "folder":
            crop = "whitebg"
        else:
            raise ValueError(
                f"{source_id}.crop must be 'box', 'whitebg_union' (yolo) or "
                f"'whitebg' (folder), got {raw_crop!r} for kind {kind!r}"
            )

        entry: SourceConfig = {
            "role": role,
            "crop": crop,
            "doi": doi,
            "license": license_name,
            "license_url": license_url,
            "attribution": attribution,
            "raw_dir": raw_dir,
            "kind": kind,
            "domain": domain,
            "label_map": label_map,
        }
        if "test_fraction" in raw_entry:
            raw_fraction = raw_entry["test_fraction"]
            if (
                type(raw_fraction) is not float
                or not 0.0 < raw_fraction < 1.0
                or role != "train"
            ):
                raise ValueError(
                    f"{source_id}.test_fraction must be a float in (0, 1) on a "
                    f"role 'train' source, got {raw_fraction!r} with role {role!r}"
                )
            entry["test_fraction"] = raw_fraction

        if "license_note" in raw_entry:
            entry["license_note"] = _require_non_empty_str(
                raw_entry["license_note"], f"{source_id}.license_note"
            )

        if kind == "yolo":
            raw_names = raw_entry.get("names")
            if not isinstance(raw_names, list) or not raw_names:
                raise ValueError(f"{source_id}.names must be a non-empty list for yolo")
            names = [
                _require_non_empty_str(item, f"{source_id}.names[{idx}]")
                for idx, item in enumerate(raw_names)
            ]
            unknown_labels = sorted(set(label_map) - set(names))
            if unknown_labels:
                raise ValueError(
                    f"{source_id}.label_map references unknown YOLO names: "
                    f"{', '.join(unknown_labels)}"
                )
            entry["names"] = names
        elif "names" in raw_entry:
            raise ValueError(f"{source_id}.names is only valid for kind='yolo'")

        if "yolo_polygon" in raw_entry:
            yolo_polygon = raw_entry["yolo_polygon"]
            if kind != "yolo" or not isinstance(yolo_polygon, bool):
                raise ValueError(
                    f"{source_id}.yolo_polygon must be a boolean for kind='yolo'"
                )
            entry["yolo_polygon"] = yolo_polygon

        if "ambiguous_folders" in raw_entry:
            raw_ambiguous = raw_entry["ambiguous_folders"]
            if not isinstance(raw_ambiguous, list):
                raise ValueError(f"{source_id}.ambiguous_folders must be a list")
            ambiguous = [
                _require_non_empty_str(item, f"{source_id}.ambiguous_folders[{idx}]")
                for idx, item in enumerate(raw_ambiguous)
            ]
            overlap = sorted(set(ambiguous).intersection(label_map))
            if overlap:
                raise ValueError(
                    f"{source_id}: ambiguous folders cannot appear in label_map: "
                    f"{', '.join(overlap)}"
                )
            entry["ambiguous_folders"] = ambiguous

        if "review_csv" in raw_entry:
            entry["review_csv"] = _validate_rel_path(
                raw_entry["review_csv"], f"{source_id}.review_csv"
            )

        configs[source_id] = entry
    return configs


def format_audit_markdown(
    counts: Mapping[str, Mapping[str, int]],
    sources: Sequence[str] | None = None,
) -> str:
    """Format canonical class x source original-image counts as a Markdown table."""
    source_cols = sorted(
        set(sources or ()).union(*(by_source.keys() for by_source in counts.values()))
    )
    headers = ["class_id", *source_cols, "total"]
    lines = [
        "# Fruit Dataset Audit Counts",
        "",
        "Original-image group counts (`raw_sha256`) per class and source.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for class_id in sorted(counts):
        by_source = counts[class_id]
        row_counts = [by_source.get(src, 0) for src in source_cols]
        cells = [
            f"`{class_id}`",
            *(str(count) for count in row_counts),
            str(sum(row_counts)),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _walk_regular_files(local_root: Path) -> list[Path]:
    files: list[Path] = []
    pending = [local_root]
    while pending:
        current = pending.pop()
        for entry in sorted(current.iterdir(), key=lambda p: p.name):
            reparse, info = _is_reparse(entry)
            if reparse:
                continue
            if stat.S_ISDIR(info.st_mode):
                pending.append(entry)
            elif stat.S_ISREG(info.st_mode):
                files.append(entry)
    files.sort(key=lambda p: p.relative_to(local_root).as_posix())
    return files


def _yolo_pairs(local_root: Path) -> list[tuple[Path, Path]]:
    images = [
        path
        for path in _walk_regular_files(local_root)
        if path.suffix.lower() in _IMAGE_EXTENSIONS
    ]
    pairs: list[tuple[Path, Path]] = []
    for img_path in images:
        rel = img_path.relative_to(local_root)
        parts = list(rel.parts)
        candidates: list[Path] = []
        if "images" in parts:
            idx = len(parts) - 1 - parts[::-1].index("images")
            label_parts = [*parts[:idx], "labels", *parts[idx + 1 :]]
            candidates.append(local_root.joinpath(*label_parts).with_suffix(".txt"))
        candidates.append(img_path.with_suffix(".txt"))

        matched: Path | None = None
        for cand in candidates:
            try:
                reparse, info = _is_reparse(cand)
            except FileNotFoundError:
                continue
            if reparse or not stat.S_ISREG(info.st_mode):
                raise ValueError(f"YOLO label is not a regular file: {cand}")
            matched = cand
            break
        if matched is None:
            raise ValueError(f"missing YOLO label file for {rel.as_posix()!r}")
        pairs.append((img_path, matched))
    return pairs


def _find_image_for_stem(directory: Path, stem: str) -> Path | None:
    try:
        reparse, info = _is_reparse(directory)
    except FileNotFoundError:
        return None
    if reparse or not stat.S_ISDIR(info.st_mode):
        return None
    for entry in sorted(directory.iterdir(), key=lambda p: p.name):
        entry_reparse, entry_info = _is_reparse(entry)
        if entry_reparse or not stat.S_ISREG(entry_info.st_mode):
            continue
        if entry.stem == stem and entry.suffix.lower() in _IMAGE_EXTENSIONS:
            return entry
    return None


def _voc_pairs(local_root: Path) -> list[tuple[Path, Path]]:
    xmls = [
        path
        for path in _walk_regular_files(local_root)
        if path.suffix.lower() == ".xml"
    ]
    pairs: list[tuple[Path, Path]] = []
    for xml_path in xmls:
        rel = xml_path.relative_to(local_root)
        parts = list(rel.parts)
        candidate_dirs: list[Path] = []
        if "Annotations" in parts:
            idx = len(parts) - 1 - parts[::-1].index("Annotations")
            for folder_name in ("JPEGImages", "images"):
                img_dir = local_root.joinpath(
                    *parts[:idx], folder_name, *parts[idx + 1 : -1]
                )
                candidate_dirs.append(img_dir)
        candidate_dirs.append(xml_path.parent)

        matched: Path | None = None
        for directory in candidate_dirs:
            found = _find_image_for_stem(directory, xml_path.stem)
            if found is not None:
                matched = found
                break
        if matched is None:
            raise ValueError(f"missing VOC image file for {rel.as_posix()!r}")
        pairs.append((matched, xml_path))
    return pairs


def run_intake(
    sources_path: Path,
    out_dir: Path,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Hash all regular files under configured raw_dirs and write raw-inventory.csv."""
    local_base = _local(base_dir if base_dir is not None else Path.cwd())
    _require_dir(local_base)
    local_out = _local(out_dir)
    sources = load_sources_config(sources_path)

    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["source", "path", "bytes", "sha256"])
    for source_id in sorted(sources):
        raw_dir = _resolve_under_base(
            local_base, sources[source_id]["raw_dir"], f"{source_id}.raw_dir"
        )
        for row in raw_inventory(raw_dir):
            writer.writerow([source_id, row["path"], row["bytes"], row["sha256"]])
    return _write_text_atomic(local_out / "raw-inventory.csv", buf.getvalue())


def run_audit(
    sources_path: Path,
    out_dir: Path,
    *,
    base_dir: Path | None = None,
) -> Path:
    """Audit original-image group counts across configured sources and write audit-counts.md."""
    local_base = _local(base_dir if base_dir is not None else Path.cwd())
    _require_dir(local_base)
    local_out = _local(out_dir)
    sources = load_sources_config(sources_path)

    all_samples: list[FruitSample] = []
    effective_label_maps: dict[str, dict[str, str]] = {}
    for source_id in sorted(sources):
        cfg = sources[source_id]
        raw_dir = _resolve_under_base(
            local_base, cfg["raw_dir"], f"{source_id}.raw_dir"
        )
        _require_dir(raw_dir)
        kind = cfg["kind"]
        batch: list[FruitSample] = []
        if kind == "yolo":
            names = cfg["names"]
            label_map = cfg["label_map"]
            yolo_polygon = cfg.get("yolo_polygon", False)
            for img_path, label_path in _yolo_pairs(raw_dir):
                for sample in crop_yolo(
                    img_path,
                    label_path,
                    names,
                    source=source_id,
                    yolo_polygon=yolo_polygon,
                ):
                    sample.image.close()
                    if sample.raw_label in label_map:
                        all_samples.append(sample)
            effective_label_maps[source_id] = label_map
        elif kind == "voc":
            keep = set(cfg["label_map"])
            for img_path, xml_path in _voc_pairs(raw_dir):
                batch.extend(crop_voc(img_path, xml_path, keep, source=source_id))
            effective_label_maps[source_id] = dict(cfg["label_map"])
        else:
            ambiguous = cfg.get("ambiguous_folders", [])
            review_rel = cfg.get("review_csv")
            review_path = (
                _resolve_under_base(local_base, review_rel, f"{source_id}.review_csv")
                if review_rel is not None
                else None
            )
            batch, effective_map = reviewed_folder_samples(
                raw_dir,
                cfg["label_map"],
                source=source_id,
                ambiguous_folders=ambiguous,
                review_csv=review_path,
            )
            effective_label_maps[source_id] = effective_map

        for sample in batch:
            sample.image.close()
        all_samples.extend(batch)

    counts = audit_counts(all_samples, effective_label_maps)
    markdown = format_audit_markdown(counts, sorted(sources))
    return _write_text_atomic(local_out / "audit-counts.md", markdown)


def _det_hash(seed: str, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def load_classes_config(
    classes_path: Path,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Load and validate fruit classes schema from bounded JSON."""
    local_path = _local(classes_path)
    try:
        text = _read_bounded(local_path, _JSON_LIMIT).decode("utf-8-sig")
        raw_obj = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ValueError(f"invalid classes JSON: {error}") from error
    if not isinstance(raw_obj, dict) or set(raw_obj) != _CLASSES_KEYS:
        raise ValueError(
            "classes config must be a JSON object with exact keys "
            f"{sorted(_CLASSES_KEYS)}"
        )

    schema_version = raw_obj["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise ValueError(
            f"classes schema_version must be integer 1, got {schema_version!r}"
        )

    raw_class_ids = raw_obj["class_ids"]
    if not isinstance(raw_class_ids, list) or not 2 <= len(raw_class_ids) <= 64:
        raise ValueError("class_ids must be a list of 2..64 unique class IDs")
    class_ids = [
        _validate_class_id(item, f"class_ids[{idx}]")
        for idx, item in enumerate(raw_class_ids)
    ]
    if len(set(class_ids)) != len(class_ids):
        raise ValueError("class_ids must not contain duplicates")
    if class_ids[-1] != "not_tomato_fruit" or any(
        not cid.startswith("fruit_") for cid in class_ids[:-1]
    ):
        raise ValueError(
            "class_ids must end with 'not_tomato_fruit' and all preceding IDs must start with 'fruit_'"
        )

    raw_deferred = raw_obj["deferred"]
    if not isinstance(raw_deferred, dict):
        raise ValueError("deferred must be a JSON object")  # noqa: TRY004
    deferred: dict[str, str] = {}
    active_set = set(class_ids)
    for key, reason in raw_deferred.items():
        cid = _validate_class_id(key, f"deferred[{key!r}]")
        if cid in active_set:
            raise ValueError(f"deferred class_id {cid!r} overlaps active class_ids")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"deferred[{cid!r}] reason must be a non-empty string")
        deferred[cid] = reason

    return tuple(class_ids), deferred


def _group_components(
    rows: Sequence[Mapping[str, str]],
    fields: Sequence[str],
    *,
    merge_hash_fields: bool = False,
) -> dict[str, str]:
    """Map each group to its connected component's smallest group name (union-find on shared field values)."""
    groups = sorted({row["group"] for row in rows})
    if any(not isinstance(g, str) or not g for g in groups):
        raise ValueError("every row must define a non-empty group")
    group_idx = {g: i for i, g in enumerate(groups)}
    parent = list(range(len(groups)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen_keys: dict[tuple[str, str], int] = {}
    for row in rows:
        idx = group_idx[row["group"]]
        for field in fields:
            val = row.get(field, "")
            if val:
                namespace = (
                    "sha256"
                    if merge_hash_fields and field.endswith("sha256")
                    else field
                )
                prev = seen_keys.setdefault((namespace, val), idx)
                ra, rb = find(idx), find(prev)
                if ra != rb:
                    parent[rb] = ra

    # groups are sorted, so the first group seen per root is the smallest name.
    rep_by_root: dict[int, str] = {}
    return {g: rep_by_root.setdefault(find(i), g) for g, i in group_idx.items()}


def _v1_row_key(row: Mapping[str, str]) -> tuple[str, str, str, str]:
    return (
        row["class_id"],
        row.get("source", ""),
        row.get("sha256", ""),
        row.get("original_sha256", ""),
    )


def lock_test_groups(
    rows: Sequence[Mapping[str, str]],
    *,
    seed: str,
    holdout_sources: Collection[str] = (),
    fraction: float = 0.15,
    forced_test_groups: Collection[str] = (),
    test_sources: Collection[str] = (),
    never_test_shas: Collection[str] = (),
    v1_train_val_keys: Collection[tuple[str, str, str, str]] | None = None,
    min_test_groups: int = 5,
    split_sources: Mapping[str, float] | None = None,
) -> set[str]:
    """Deterministically lock connected test groups.

    v1 (no test_sources): holdout sources, forced groups, then >=3 groups/class.
    v2 (test_sources): components made only of test-source rows, then classes
    with fewer than min_test_groups locked groups are filled from components
    that touch no test source and no never_test_shas SHA.
    v3 (split_sources): per source and class, round(fraction * candidates) of the
    components made only of that source's rows; components touching a split
    source and any other source never go to test; only not_tomato_fruit is
    filled up to min_test_groups.
    """
    _require_non_empty_str(seed, "seed")
    if (
        type(fraction) not in (int, float)
        or not math.isfinite(fraction)
        or not 0.0 <= fraction <= 1.0
    ):
        raise ValueError("fraction must be a finite number in [0, 1]")
    test_set = set(test_sources)
    split = dict(split_sources or {})
    if split and (test_set or holdout_sources or forced_test_groups):
        raise ValueError(
            "split_sources cannot be combined with test_sources, holdout_sources "
            "or forced_test_groups"
        )
    if split and (type(min_test_groups) is not int or min_test_groups < 1):
        raise ValueError("min_test_groups must be a positive integer")
    comp_mode = bool(test_set or split)
    if test_set:
        if holdout_sources:
            raise ValueError("test_sources cannot be combined with holdout_sources")
        if forced_test_groups:
            raise ValueError("test_sources cannot be combined with forced_test_groups")
        if type(min_test_groups) is not int or min_test_groups < 1:
            raise ValueError("min_test_groups must be a positive integer")
    if not rows:
        return set()

    rep_of = _group_components(
        rows,
        ("group", "original_sha256", "sha256", "path"),
        merge_hash_fields=comp_mode,
    )
    comp_members: dict[str, set[str]] = defaultdict(set)
    for g, rep in rep_of.items():
        comp_members[rep].add(g)

    locked: set[str] = set()
    locked_reps: set[str] = set()

    def lock_component(group_name: str) -> None:
        rep = rep_of[group_name]
        locked_reps.add(rep)
        locked.update(comp_members[rep])

    blocked: set[str] = set()
    if test_set:
        never_set = set(never_test_shas)
        train_val_keys = set(v1_train_val_keys or ())
        train_val_shas = {value for key in train_val_keys for value in key[2:] if value}
        comp_sources: dict[str, set[str]] = defaultdict(set)
        old_train_val: set[str] = set()
        negative: set[str] = set()
        unproven: set[str] = set()
        for row in rows:
            rep = rep_of[row["group"]]
            key = _v1_row_key(row)
            comp_sources[rep].add(key[1])
            shas = key[2:]
            if any(sha in never_set for sha in shas):
                blocked.add(rep)
            if any(sha in train_val_shas for sha in shas):
                old_train_val.add(rep)
            if key[0] == "not_tomato_fruit":
                negative.add(rep)
            if v1_train_val_keys is not None and key not in train_val_keys:
                unproven.add(rep)
        for rep, srcs in comp_sources.items():
            if rep in blocked:
                continue
            if srcs <= test_set and rep not in old_train_val and rep not in negative:
                lock_component(rep)
            elif srcs & test_set or rep in unproven:
                blocked.add(rep)
        min_groups = min_test_groups
    elif split:
        never_set = set(never_test_shas)
        comp_sources = defaultdict(set)
        comp_classes: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            rep = rep_of[row["group"]]
            comp_sources[rep].add(row["source"])
            comp_classes[rep].add(row["class_id"])
            if any(row[f] in never_set for f in ("sha256", "original_sha256")):
                blocked.add(rep)
        for source_id, source_fraction in sorted(split.items()):
            by_class: dict[str, list[str]] = defaultdict(list)
            for rep, srcs in comp_sources.items():
                classes_here = comp_classes[rep]
                if (
                    srcs == {source_id}
                    and rep not in blocked
                    and "not_tomato_fruit" not in classes_here
                ):
                    for class_id in classes_here:
                        by_class[class_id].append(rep)
            for class_id in sorted(by_class):
                ranked = sorted(
                    by_class[class_id], key=lambda r: (_det_hash(seed, r), r)
                )
                for rep in ranked[: round(source_fraction * len(ranked))]:
                    lock_component(rep)
        for rep, srcs in comp_sources.items():
            if srcs & split.keys() and rep not in locked_reps:
                blocked.add(rep)
        min_groups = min_test_groups
    else:
        holdout_set = set(holdout_sources)
        forced_set = set(forced_test_groups)
        for row in rows:
            if row.get("source", "") in holdout_set or row["group"] in forced_set:
                lock_component(row["group"])
        min_groups = 3

    groups_by_class: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        groups_by_class[row["class_id"]].add(row["group"])

    for class_id in sorted(groups_by_class):
        if split and class_id != "not_tomato_fruit":
            continue
        cls_groups = groups_by_class[class_id]
        if comp_mode:
            cls_groups = {rep_of[g] for g in cls_groups}
        locked_groups = locked_reps if comp_mode else locked
        if comp_mode and len(cls_groups & locked_groups) >= min_groups:
            continue
        target = min(
            len(cls_groups), max(min_groups, round(fraction * len(cls_groups)))
        )
        candidates = sorted(
            (
                g
                for g in cls_groups - locked_groups
                if rep_of[g] not in blocked
                and (not split or comp_classes[rep_of[g]] == {"not_tomato_fruit"})
            ),
            key=lambda g: (_det_hash(seed, g), g),
        )
        for cand in candidates:
            if len(cls_groups & locked_groups) >= target:
                break
            if cand not in locked_groups:
                lock_component(cand)

    return locked


def _safe_zip_members(zf: ZipFile) -> dict[str, ZipInfo]:
    members: dict[str, ZipInfo] = {}
    for info in zf.infolist():
        if info.is_dir():
            continue
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError(f"zip archive contains symlink entry: {info.filename!r}")
        norm = _validate_rel_path(info.filename, "zip member")
        if norm in members:
            raise ValueError(f"zip archive contains duplicate entry: {norm!r}")
        members[norm] = info
    return members


def _read_zip_bounded(zf: ZipFile, info: ZipInfo, limit: int) -> bytes:
    if info.file_size > limit:
        raise ValueError(f"zip member {info.filename!r} exceeds size limit")
    with zf.open(info, "r") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"zip member {info.filename!r} exceeds size limit")
    return data


def _verify_local_regular(local_root: Path, rel_path: str) -> Path:
    rel_norm = _validate_rel_path(rel_path, "manifest path")
    current = local_root
    for part in PurePosixPath(rel_norm).parts:
        current = current / part
        try:
            reparse, info = _is_reparse(current)
        except FileNotFoundError as error:
            raise ValueError(f"manifest image not found: {rel_norm!r}") from error
        if reparse:
            raise ValueError(f"manifest path traverses reparse point: {rel_norm!r}")
    if not current.is_relative_to(local_root) or not stat.S_ISREG(info.st_mode):
        raise ValueError(f"manifest image is not a regular file: {rel_norm!r}")
    return current


def _resolve_zip_image_member(
    members: Mapping[str, ZipInfo], rel_path: str
) -> str | None:
    if rel_path in members:
        return rel_path
    prefixed = f"data/{rel_path}"
    if prefixed in members:
        return prefixed
    return None


def negative_rows(
    leaf_manifest: Path,
    data_root: Path,
    *,
    limit: int,
    seed: str,
    exclude_sources: Collection[str] = (),
    source_override: Mapping[str, str] | str | None = None,
    stratify_nonleaf: bool = False,
) -> list[dict[str, str]]:
    """Deterministically sample leaf/non-leaf negatives relabeled to not_tomato_fruit."""
    if type(limit) is not int or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    _require_non_empty_str(seed, "seed")
    if limit == 0:
        return []

    local_root = _local(data_root)
    try:
        root_reparse, root_info = _is_reparse(local_root)
    except OSError as error:
        raise ValueError(f"invalid data_root: {data_root}") from error
    if root_reparse:
        raise ValueError(f"data_root must not be a reparse point: {data_root}")

    is_zip = stat.S_ISREG(root_info.st_mode) and local_root.suffix.lower() == ".zip"
    exclude_set = set(exclude_sources)
    candidates: list[tuple[dict[str, str], str]] = []

    if is_zip:
        with ZipFile(local_root, "r") as zf:
            members = _safe_zip_members(zf)
            manifest_text: str | None = None
            local_manifest = _local(leaf_manifest)
            try:
                m_reparse, m_info = _is_reparse(local_manifest)
            except OSError:
                m_reparse, m_info = False, None
            if m_info is not None and not m_reparse and stat.S_ISREG(m_info.st_mode):
                manifest_text = _read_bounded(local_manifest, _CSV_LIMIT).decode(
                    "utf-8-sig"
                )
            else:
                rel_manifest = _validate_rel_path(
                    leaf_manifest.as_posix().lstrip("/"), "leaf_manifest"
                )
                member_name = _resolve_zip_image_member(members, rel_manifest)
                if member_name is None:
                    raise ValueError(
                        f"leaf_manifest {rel_manifest!r} not found in {local_root.name}"
                    )
                manifest_text = _read_zip_bounded(
                    zf, members[member_name], _CSV_LIMIT
                ).decode("utf-8-sig")

            for orig in csv.DictReader(io.StringIO(manifest_text, newline="")):
                orig_source = (orig.get("source") or "").strip()
                if orig_source in exclude_set:
                    continue
                rel = _validate_rel_path(orig.get("path"), "leaf manifest path")
                if _resolve_zip_image_member(members, rel) is None:
                    raise ValueError(
                        f"leaf image {rel!r} missing from archive {local_root.name}"
                    )
                candidates.append((orig, rel))
    else:
        _require_dir(local_root)
        local_manifest = _local(leaf_manifest)
        try:
            manifest_text = _read_bounded(local_manifest, _CSV_LIMIT).decode(
                "utf-8-sig"
            )
        except UnicodeDecodeError as error:
            raise ValueError("leaf manifest must be valid UTF-8") from error
        for orig in csv.DictReader(io.StringIO(manifest_text, newline="")):
            orig_source = (orig.get("source") or "").strip()
            if orig_source in exclude_set:
                continue
            rel = _validate_rel_path(orig.get("path"), "leaf manifest path")
            _verify_local_regular(local_root, rel)
            candidates.append((orig, rel))

    def sort_key(item: tuple[dict[str, str], str]) -> tuple[str, str, str, str]:
        orig, rel = item
        g = (orig.get("group") or "").strip()
        s = (orig.get("sha256") or "").strip()
        return (_det_hash(seed, f"{g}:{s}:{rel}"), g, s, rel)

    if stratify_nonleaf:
        nonleaf = sorted(
            (
                item
                for item in candidates
                if (item[0].get("class_id") or "").strip() == "not_tomato_leaf"
            ),
            key=sort_key,
        )
        leaf = sorted(
            (
                item
                for item in candidates
                if (item[0].get("class_id") or "").strip() != "not_tomato_leaf"
            ),
            key=sort_key,
        )
        nonleaf_quota = min(limit // 3, len(nonleaf))
        picked = list(nonleaf[:nonleaf_quota])
        picked.extend(leaf[: max(0, limit - len(picked))])
        if len(picked) < limit:
            picked.extend(
                nonleaf[nonleaf_quota : nonleaf_quota + (limit - len(picked))]
            )
        picked.sort(key=sort_key)
    else:
        candidates.sort(key=sort_key)
        picked = candidates[:limit]

    result: list[dict[str, str]] = []
    for orig, rel in picked:
        orig_class = (orig.get("class_id") or "").strip()
        orig_source = _require_non_empty_str(orig.get("source"), "leaf manifest source")
        orig_group = _require_non_empty_str(orig.get("group"), "leaf manifest group")
        orig_sha = _require_non_empty_str(orig.get("sha256"), "leaf manifest sha256")
        orig_orig_sha = (orig.get("original_sha256") or "").strip() or orig_sha
        if isinstance(source_override, str):
            out_source = source_override
        elif isinstance(source_override, Mapping):
            out_source = (
                source_override.get(orig_class)
                or source_override.get(orig_source)
                or source_override.get("*")
                or orig_source
            )
        else:
            out_source = orig_source
        license_val = (
            (orig.get("license") or "").strip()
            or (orig.get("attribution") or "").strip()
            or "see-source"
        )
        result.append(
            {
                "path": rel,
                "class_id": "not_tomato_fruit",
                "source": out_source,
                "domain": "other",
                "group": f"neg:{orig_group}",
                "sha256": orig_sha,
                "original_sha256": orig_orig_sha,
                "license": license_val,
            }
        )
    return result


def _count_leakage_pairs(rows: Sequence[Mapping[str, str]]) -> int:
    by_split: dict[str, list[Mapping[str, str]]] = {
        sp: [] for sp in ("train", "val_select", "val_calib", "test")
    }
    for row in rows:
        sp = row.get("split", "")
        if sp in by_split:
            by_split[sp].append(row)
    split_names = list(by_split)
    leakage = 0
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            rows_a = by_split[split_names[i]]
            rows_b = by_split[split_names[j]]
            for field in ("group", "original_sha256", "sha256", "path"):
                vals_a = {r[field] for r in rows_a if r.get(field)}
                vals_b = {r[field] for r in rows_b if r.get(field)}
                leakage += len(vals_a & vals_b)
    return leakage


_SPLIT_ORDER = ("train", "val_select", "val_calib")


def stratified_three_way_split(
    rows: Sequence[Mapping[str, str]],
    *,
    seed: str,
    ratios: tuple[float, float, float] = (0.74, 0.13, 0.13),
) -> dict[str, str]:
    """Assign leak-free train/val_select/val_calib per group, stratified by (class_id, source).

    Components join on sha256/original_sha256/normalized_sha256/path like
    build_three_way_split. A component counts toward every stratum its rows
    touch. Each stratum with >=3 components gets >=1 component in each val
    split; the rest follow the ratios greedily in _det_hash(seed, rep) order.
    """
    _require_non_empty_str(seed, "seed")
    if not rows:
        raise ValueError("rows must not be empty")
    if (
        len(ratios) != 3
        or any(r <= 0 or not math.isfinite(r) for r in ratios)
        or not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-6)
    ):
        raise ValueError("ratios must be three positive numbers summing to 1")

    rep_of = _group_components(
        rows,
        ("sha256", "original_sha256", "normalized_sha256", "path"),
        merge_hash_fields=True,
    )
    comp_strata: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for row in rows:
        comp_strata[rep_of[row["group"]]].add((row["class_id"], row.get("source", "")))
    order = sorted(comp_strata, key=lambda rep: (_det_hash(seed, rep), rep))
    members: dict[tuple[str, str], list[str]] = defaultdict(list)
    for rep in order:
        for stratum in comp_strata[rep]:
            members[stratum].append(rep)

    assigned: dict[str, str] = {}
    counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

    def assign(rep: str, split: str) -> None:
        assigned[rep] = split
        for stratum in comp_strata[rep]:
            counts[stratum][split] += 1

    for stratum in sorted(members):
        reps = members[stratum]
        if len(reps) < 3:
            continue
        for split in ("val_select", "val_calib"):
            if counts[stratum][split]:
                continue
            free = next((rep for rep in reps if rep not in assigned), None)
            if free is None:
                raise ValueError(f"stratum {stratum!r} cannot get a {split} component")
            assign(free, split)

    for rep in order:
        if rep in assigned:
            continue

        def score(split_idx: int, rep: str = rep) -> float:
            return sum(
                ratios[split_idx] * (sum(counts[st].values()) + 1)
                - counts[st][_SPLIT_ORDER[split_idx]]
                for st in comp_strata[rep]
            )

        best = max(range(3), key=lambda i: (score(i), -i))
        assign(rep, _SPLIT_ORDER[best])

    return {g: assigned[rep] for g, rep in rep_of.items()}


def read_v1_test_shas(manifest_path: Path) -> set[str]:
    """Collect sha256/original_sha256 of every split == test row in a v1 manifest CSV."""
    return _read_v1_provenance(manifest_path, include_train_val=False)[0]


def _read_v1_provenance(
    manifest_path: Path, *, include_train_val: bool = True
) -> tuple[set[str], set[tuple[str, str, str, str]]]:
    """Read the v1 test denyset and exact train/val row identities."""
    local = _local(manifest_path)
    if not local.is_file():
        raise ValueError(f"v1 manifest does not exist: {manifest_path}")
    with local.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"split", "sha256", "original_sha256"}
        if include_train_val:
            required.update(("class_id", "source"))
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"v1 manifest lacks columns: {', '.join(sorted(missing))}")
        test_shas: set[str] = set()
        train_val_keys: set[tuple[str, str, str, str]] = set()
        for row in reader:
            if row["split"] == "test":
                test_shas.update(
                    val for val in (row["sha256"], row["original_sha256"]) if val
                )
            elif include_train_val and row["split"] in _SPLIT_ORDER:
                key = _v1_row_key(row)
                if not all(key):
                    raise ValueError(
                        f"v1 manifest has incomplete provenance on line {reader.line_num}"
                    )
                train_val_keys.add(key)
        return test_shas, train_val_keys


def build_rows(
    rows: Sequence[Mapping[str, str]],
    *,
    classes: Sequence[str],
    seed: str,
    holdout_sources: Collection[str] = (),
    forced_test_groups: Collection[str] = (),
    test_fraction: float = 0.15,
    test_sources: Collection[str] = (),
    never_test_shas: Collection[str] = (),
    v1_train_val_keys: Collection[tuple[str, str, str, str]] | None = None,
    min_test_groups: int = 5,
    report_only_classes: Collection[str] = (),
    split_sources: Mapping[str, float] | None = None,
) -> list[dict[str, str]]:
    """Collapse Roboflow siblings, lock test groups, and assign leak-free 4-way splits."""
    if isinstance(classes, (str, bytes)) or not classes:
        raise ValueError("classes must be a non-empty sequence of class IDs")
    _require_non_empty_str(seed, "seed")
    if not rows:
        raise ValueError("rows must not be empty")
    classes_set = set(classes)
    comp_mode = bool(test_sources) or bool(split_sources)
    unknown_report_only = sorted(set(report_only_classes) - classes_set)
    if unknown_report_only:
        raise ValueError(
            f"report_only_classes not in classes: {', '.join(unknown_report_only)}"
        )

    norm_rows: list[dict[str, str]] = []
    for row in rows:
        class_id = row.get("class_id", "")
        if class_id not in classes_set:
            raise ValueError(f"row class_id {class_id!r} is not in classes")
        norm_rows.append(
            {
                "path": row["path"],
                "class_id": class_id,
                "source": row["source"],
                "domain": row["domain"],
                "group": row["group"],
                "sha256": row["sha256"],
                "original_sha256": row["original_sha256"],
                "license": row["license"],
            }
        )

    rf_buckets: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for idx, row in enumerate(norm_rows):
        posix_path = PurePosixPath(row["path"].replace("\\", "/"))
        match = _ROBOFLOW_RE.match(posix_path.name)
        if match is not None:
            rf_buckets[
                (
                    row["source"],
                    row["class_id"],
                    posix_path.parent.as_posix(),
                    match.group(1),
                )
            ].append(idx)

    group_remap: dict[str, str] = {}
    for (source, class_id, posix_parent, rf_prefix), indices in rf_buckets.items():
        if len(indices) <= 1:
            continue
        if any(norm_rows[i]["group"].startswith(f"{source}:scene:") for i in indices):
            continue
        orig_shas = {norm_rows[i]["original_sha256"] for i in indices}
        grp_names = {norm_rows[i]["group"] for i in indices}
        already_unified = (
            len(orig_shas) == 1
            and len(grp_names) == 1
            and bool(next(iter(grp_names)))
            and _HEX64_RE.fullmatch(next(iter(orig_shas))) is not None
        )
        if already_unified:
            continue
        canon_orig = hashlib.sha256(
            f"{source}:{class_id}:{posix_parent}:rf:{rf_prefix}".encode()
        ).hexdigest()
        canon_group = f"{source}:{canon_orig}"
        for idx in indices:
            group_remap[norm_rows[idx]["group"]] = canon_group
            if comp_mode:
                norm_rows[idx]["_rf_group"] = canon_group
            else:
                norm_rows[idx]["original_sha256"] = canon_orig
                norm_rows[idx]["group"] = canon_group

    if comp_mode and group_remap:
        rep_by_group = _group_components(norm_rows, ("_rf_group",))
        for row in norm_rows:
            row["group"] = rep_by_group[row["group"]]
    effective_forced = {group_remap.get(g, g) for g in forced_test_groups}
    test_groups = lock_test_groups(
        norm_rows,
        seed=seed,
        holdout_sources=holdout_sources,
        fraction=test_fraction,
        forced_test_groups=effective_forced,
        test_sources=test_sources,
        never_test_shas=never_test_shas,
        v1_train_val_keys=v1_train_val_keys,
        min_test_groups=min_test_groups,
        split_sources=split_sources,
    )
    if comp_mode:
        test_rows = [row for row in norm_rows if row["group"] in test_groups]
        test_reps = _group_components(
            test_rows, ("original_sha256", "sha256", "path"), merge_hash_fields=True
        )
        test_group_counts = Counter(
            cid
            for cid, _ in {
                (row["class_id"], test_reps[row["group"]]) for row in test_rows
            }
        )
        short = [
            f"{cid} ({test_group_counts[cid]})"
            for cid in classes
            if test_group_counts[cid] < min_test_groups
            and cid not in report_only_classes
        ]
        if short:
            raise ValueError(
                f"classes with fewer than {min_test_groups} test groups: {', '.join(short)}"
            )

    train_val_rows = [row for row in norm_rows if row["group"] not in test_groups]
    if not train_val_rows:
        three_way = {}
    elif comp_mode:
        three_way = stratified_three_way_split(train_val_rows, seed=seed)
    else:
        from ai.cnn_gru_train import build_three_way_split

        three_way = build_three_way_split(train_val_rows, seed=seed)

    built: list[dict[str, str]] = []
    for row in norm_rows:
        split = "test" if row["group"] in test_groups else three_way[row["group"]]
        built.append(
            {
                "path": row["path"],
                "class_id": row["class_id"],
                "split": split,
                "source": row["source"],
                "domain": row["domain"],
                "group": row["group"],
                "sha256": row["sha256"],
                "original_sha256": row["original_sha256"],
                "license": row["license"],
            }
        )

    leakage = _count_leakage_pairs(built)
    if leakage != 0:
        raise ValueError(f"split leakage detected across 4 splits ({leakage} pairs)")
    # A class with <= 3 groups is locked to test entirely; training would skip it silently.
    trained = {row["class_id"] for row in built if row["split"] == "train"}
    untrained = sorted({row["class_id"] for row in built} - trained)
    if untrained:
        raise ValueError(
            f"classes without train rows after test lock: {', '.join(untrained)}"
        )
    return built


@dataclass(frozen=True)
class _ImageLoader:
    kind: Literal["file", "crop_box", "zip_member", "png_member"]
    path: Path
    box: tuple[float, float, float, float] | None = None
    pad: float = 0.10
    member: str | None = None


@dataclass
class _BuildRecord:
    logical_path: str
    class_id: str
    source: str
    domain: str
    group: str
    sha256: str
    original_sha256: str
    license: str
    loader: _ImageLoader
    scene_image_path: Path | None = None
    capture_date: str | None = None
    exif_ts: float | None = None
    box_index: int | None = None


def _encode_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _render_png_bytes(
    loader: _ImageLoader,
    zip_cache: dict[Path, ZipFile] | None = None,
) -> bytes:
    if loader.kind in {"zip_member", "png_member"}:
        assert loader.member is not None
        if zip_cache is not None:
            zf = zip_cache.get(loader.path)
            if zf is None:
                zf = ZipFile(loader.path, "r")
                zip_cache[loader.path] = zf
            info = zf.getinfo(loader.member)
            raw_bytes = _read_zip_bounded(zf, info, _IMAGE_ZIP_LIMIT)
        else:
            with ZipFile(loader.path, "r") as zf:
                info = zf.getinfo(loader.member)
                raw_bytes = _read_zip_bounded(zf, info, _IMAGE_ZIP_LIMIT)
        if loader.kind == "png_member":
            return raw_bytes
        rgb = _decode_rgb(io.BytesIO(raw_bytes))
        with rgb:
            return _encode_png_bytes(rgb)

    with _open_regular_file(loader.path) as (stream, _info):
        rgb = _decode_rgb(stream)
    with rgb:
        if loader.kind == "crop_box":
            assert loader.box is not None
            x1, y1, x2, y2 = loader.box
            cropped = _crop_box(rgb, x1, y1, x2, y2, loader.pad)
            with cropped:
                return _encode_png_bytes(cropped)
        return _encode_png_bytes(rgb)


def _extract_exif_timestamp(local_path: Path) -> float | None:
    try:
        with (
            _open_regular_file(local_path) as (stream, _info),
            Image.open(stream) as im,
        ):
            exif = im.getexif()
            if not exif:
                return None
            raw_dt: object = None
            try:
                exif_ifd = exif.get_ifd(0x8769)
                if isinstance(exif_ifd, Mapping):
                    raw_dt = exif_ifd.get(36867) or exif_ifd.get(36868)
            except (AttributeError, KeyError, ValueError):
                raw_dt = None
            if not raw_dt:
                raw_dt = exif.get(36867) or exif.get(306)
    except (OSError, ValueError):
        return None
    if not isinstance(raw_dt, str) or not raw_dt.strip():
        return None
    text = raw_dt.strip().rstrip("\x00")
    try:
        return (
            datetime.strptime(text, "%Y:%m:%d %H:%M:%S").replace(tzinfo=UTC).timestamp()
        )
    except ValueError:
        return None


def _black_corner_score(local_path: Path) -> float:
    with _open_regular_file(local_path) as (stream, _info):
        rgb = _decode_rgb(stream)
    with rgb:
        w, h = rgb.size
        patch = min(16, w, h)
        dark = 0
        total = 0
        corners = ((0, 0), (w - patch, 0), (0, h - patch), (w - patch, h - patch))
        for cx, cy in corners:
            crop = rgb.crop((cx, cy, cx + patch, cy + patch))
            with crop:
                data = crop.tobytes()
            for idx in range(0, len(data), 3):
                total += 1
                if data[idx] < 8 and data[idx + 1] < 8 and data[idx + 2] < 8:
                    dark += 1
    return dark / max(total, 1)


def _parse_yolo_boxes(
    local_label: Path,
    names: Sequence[str],
    *,
    yolo_polygon: bool = False,
) -> list[tuple[int, str, float, float, float, float]]:
    try:
        text = _read_bounded(local_label, _LABEL_LIMIT).decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("YOLO label file must be valid UTF-8") from error

    boxes: list[tuple[int, str, float, float, float, float]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if yolo_polygon:
            if len(parts) < 7 or len(parts) % 2 == 0:
                raise ValueError("expected a class and at least 3 YOLO polygon points")
        elif len(parts) != 5:
            raise ValueError(f"expected 5 YOLO fields, got {len(parts)}")
        cls_token = parts[0]
        if re.fullmatch(r"[0-9]+", cls_token) is None:
            raise ValueError(f"invalid class index: {cls_token!r}")
        cls_idx = int(cls_token)
        if not 0 <= cls_idx < len(names):
            raise ValueError(
                f"class index {cls_idx} out of range for {len(names)} names"
            )
        label = names[cls_idx]
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"class index {cls_idx} maps to an empty label")
        values = [_parse_float(token, "YOLO coordinates") for token in parts[1:]]
        if yolo_polygon:
            if not all(0.0 <= value <= 1.0 for value in values):
                raise ValueError("YOLO normalized coordinates out of range")
            xs, ys = values[::2], values[1::2]
            x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
            w, h = x_max - x_min, y_max - y_min
            if w <= 0.0 or h <= 0.0:
                raise ValueError(
                    "YOLO polygon bounds must have positive width and height"
                )
            cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
        else:
            cx, cy, w, h = values
            if not (
                0.0 <= cx <= 1.0
                and 0.0 <= cy <= 1.0
                and 0.0 < w <= 1.0
                and 0.0 < h <= 1.0
            ):
                raise ValueError("YOLO normalized coordinates out of range")
        boxes.append((len(boxes), label, cx, cy, w, h))
    return boxes


def _norm_folder_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _sift_extract(
    local_path: Path, nfeatures: int, *, hflip: bool = False
) -> tuple[Any, Any, tuple[int, int], float] | None:
    import cv2
    import numpy as np

    with _open_regular_file(local_path) as (stream, _info):
        rgb = _decode_rgb(stream)
    with rgb:
        w, h = rgb.size
        scale = min(1.0, 640.0 / max(w, h))
        src = ImageOps.mirror(rgb) if hflip else rgb
        try:
            if scale < 1.0:
                resized = src.resize(
                    (max(1, round(w * scale)), max(1, round(h * scale))),
                    Image.Resampling.BILINEAR,
                )
                with resized:
                    gray = cv2.cvtColor(np.asarray(resized), cv2.COLOR_RGB2GRAY)
            else:
                gray = cv2.cvtColor(np.asarray(src), cv2.COLOR_RGB2GRAY)
        finally:
            if hflip:
                src.close()
    sift = cv2.SIFT.create(nfeatures=nfeatures)
    kp, des = sift.detectAndCompute(gray, None)
    if des is None or len(kp) < 15:
        return None
    pts = np.array([k.pt for k in kp], dtype=np.float32)
    return pts, des, (w, h), scale


def _verify_sift_homography(
    feat1: tuple[Any, Any, tuple[int, int], float],
    feat2: tuple[Any, Any, tuple[int, int], float],
    bf: Any,
    *,
    min_inliers: int = 15,
) -> tuple[int, Any] | None:
    import cv2
    import numpy as np

    pts1_all, des1, _, s1 = feat1
    pts2_all, des2, _, s2 = feat2
    raw_matches = bf.knnMatch(des1, des2, k=2)
    best_by_train: dict[int, Any] = {}
    for pair in raw_matches:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            m = pair[0]
            prev = best_by_train.get(m.trainIdx)
            if prev is None or m.distance < prev.distance:
                best_by_train[m.trainIdx] = m
    good = list(best_by_train.values())
    if len(good) < min_inliers:
        return None
    pts1 = np.array([pts1_all[m.queryIdx] for m in good], dtype=np.float32).reshape(
        -1, 1, 2
    )
    pts2 = np.array([pts2_all[m.trainIdx] for m in good], dtype=np.float32).reshape(
        -1, 1, 2
    )
    cv2.setRNGSeed(0)
    homography, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0)
    if homography is None or mask is None:
        return None
    inliers = int(mask.sum())
    if inliers < min_inliers or abs(float(homography[2, 2])) < 1e-9:
        return None
    h_norm = homography / homography[2, 2]
    affine = h_norm[:2, :2]
    det = float(np.linalg.det(affine))
    sv = np.linalg.svd(affine, compute_uv=False)
    if not (
        0.04 <= det <= 25.0
        and float(sv[1]) >= 0.2
        and float(sv[0]) <= 5.0
        and float(sv[0]) / float(sv[1]) <= 4.0
    ):
        return None
    h_full = np.diag([1.0 / s2, 1.0 / s2, 1.0]) @ h_norm @ np.diag([s1, s1, 1.0])
    return inliers, h_full


def _project_box_homography(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    homography: Any,
    dst_size: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    import cv2
    import numpy as np

    corners = np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
    ).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(corners, homography).reshape(-1, 2)
    w_dst, h_dst = dst_size
    px1 = max(0.0, min(float(w_dst), float(proj[:, 0].min())))
    py1 = max(0.0, min(float(h_dst), float(proj[:, 1].min())))
    px2 = max(0.0, min(float(w_dst), float(proj[:, 0].max())))
    py2 = max(0.0, min(float(h_dst), float(proj[:, 1].max())))
    if px2 <= px1 or py2 <= py1:
        return None
    return (px1, py1, px2, py2)


def _load_tfdd_recovered(
    raw_dir: Path,
    tfdd_raw_dir: Path,
    cfg: SourceConfig,
    kept_map: Mapping[str, str],
) -> list[_BuildRecord]:
    import cv2

    local_tfdd_raw = _local(tfdd_raw_dir)
    _require_dir(local_tfdd_raw)
    raw_data_root = local_tfdd_raw / "Raw Data"
    try:
        rd_reparse, rd_info = _is_reparse(raw_data_root)
    except FileNotFoundError:
        raw_data_root = local_tfdd_raw
    else:
        if rd_reparse or not stat.S_ISDIR(rd_info.st_mode):
            raise ValueError(f"invalid TFDD Raw Data directory: {raw_data_root}")

    raw_folders: dict[str, list[Path]] = {}
    for entry in sorted(raw_data_root.iterdir(), key=lambda p: p.name):
        reparse, info = _is_reparse(entry)
        if reparse or not stat.S_ISDIR(info.st_mode):
            continue
        files = [
            f
            for f in _walk_regular_files(entry)
            if f.suffix.lower() in _IMAGE_EXTENSIONS
        ]
        raw_folders[_norm_folder_key(entry.name)] = files

    def folder_files_for_label(raw_label: str) -> list[Path]:
        key = _norm_folder_key(raw_label)
        if key in raw_folders:
            return raw_folders[key]
        alias = _TFDD_RAW_FOLDER_ALIASES.get(key)
        if alias and alias in raw_folders:
            return raw_folders[alias]
        return []

    raw_sha_cache: dict[Path, str] = {}

    def get_raw_sha(path: Path) -> str:
        digest = raw_sha_cache.get(path)
        if digest is None:
            with _open_regular_file(path) as (stream, _info):
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            raw_sha_cache[path] = digest
        return digest

    sift_cache: dict[
        tuple[Path, bool], tuple[Any, Any, tuple[int, int], float] | None
    ] = {}

    def get_sift(
        path: Path, *, hflip: bool = False
    ) -> tuple[Any, Any, tuple[int, int], float] | None:
        key = (path, hflip)
        if key not in sift_cache:
            sift_cache[key] = _sift_extract(path, nfeatures=600, hflip=hflip)
        return sift_cache[key]

    names = cfg["names"]
    by_prefix: dict[
        tuple[str, str, tuple[str, ...]],
        list[
            tuple[
                int,
                float,
                str,
                Path,
                list[tuple[int, str, float, float, float, float]],
            ]
        ],
    ] = defaultdict(list)

    for img_path, label_path in _yolo_pairs(raw_dir):
        all_boxes = _parse_yolo_boxes(
            label_path, names, yolo_polygon=cfg.get("yolo_polygon", False)
        )
        kept_boxes = [b for b in all_boxes if b[1] in kept_map]
        if not kept_boxes:
            continue
        rel = img_path.relative_to(raw_dir).as_posix()
        top_part = PurePosixPath(rel).parts[0].lower()
        split_prio = 0 if top_part in {"valid", "test"} else 1
        rf_match = _ROBOFLOW_RE.match(img_path.name)
        rf_prefix = rf_match.group(1) if rf_match is not None else img_path.stem
        black_score = _black_corner_score(img_path)
        label_tuple = tuple(sorted({b[1] for b in kept_boxes}))
        by_prefix[(top_part, rf_prefix, label_tuple)].append(
            (split_prio, black_score, rel, img_path, kept_boxes)
        )

    bf = cv2.BFMatcher(cv2.NORM_L2)
    canonical_entries: dict[
        tuple[str, str],
        tuple[
            tuple[int, float, int, str],
            Path | None,
            Any,
            Path,
            str,
            list[tuple[int, str, float, float, float, float]],
            str,
            bool,
        ],
    ] = {}

    for bucket_key in sorted(by_prefix):
        top_part, rf_prefix, label_tuple = bucket_key
        copies = sorted(
            by_prefix[bucket_key], key=lambda item: (item[0], item[1], item[2])
        )
        if not copies:
            continue
        cand_stem = re.sub(
            r"_(?:jpe?g|png|bmp|webp)$", "", rf_prefix, flags=re.IGNORECASE
        ).lower()
        raw_labels = list(label_tuple)
        candidate_raws: list[Path] = []
        seen_raw: set[Path] = set()
        for lbl in raw_labels:
            for rf in folder_files_for_label(lbl):
                if rf not in seen_raw:
                    seen_raw.add(rf)
                    candidate_raws.append(rf)
        exact_raws = [rf for rf in candidate_raws if rf.stem.lower() == cand_stem]

        matched_result: (
            tuple[
                tuple[int, float, int, str],
                Path,
                Any,
                Path,
                str,
                list[tuple[int, str, float, float, float, float]],
                bool,
            ]
            | None
        ) = None

        for split_prio, black_score, rel, img_path, kept_boxes in copies:
            for hflip in (False, True):
                feat_y = get_sift(img_path, hflip=hflip)
                if feat_y is None:
                    continue
                for raw_file in exact_raws:
                    feat_r = get_sift(raw_file)
                    if feat_r is None:
                        continue
                    verified = _verify_sift_homography(
                        feat_y, feat_r, bf, min_inliers=15
                    )
                    if verified is not None:
                        inliers, h_full = verified
                        rank = (split_prio, black_score, -inliers, rel)
                        if matched_result is None or rank < matched_result[0]:
                            matched_result = (
                                rank,
                                raw_file,
                                h_full,
                                img_path,
                                rel,
                                kept_boxes,
                                hflip,
                            )
            if matched_result is not None:
                break

        if matched_result is None:
            for split_prio, black_score, rel, img_path, kept_boxes in copies:
                best_for_copy: tuple[int, Path, Any, bool] | None = None
                for hflip in (False, True):
                    feat_y = get_sift(img_path, hflip=hflip)
                    if feat_y is None:
                        continue
                    for raw_file in candidate_raws:
                        feat_r = get_sift(raw_file)
                        if feat_r is None:
                            continue
                        verified = _verify_sift_homography(
                            feat_y, feat_r, bf, min_inliers=15
                        )
                        if verified is not None:
                            inliers, h_full = verified
                            if best_for_copy is None or inliers > best_for_copy[0]:
                                best_for_copy = (inliers, raw_file, h_full, hflip)
                if best_for_copy is not None:
                    inliers, raw_file, h_full, hflip = best_for_copy
                    matched_result = (
                        (split_prio, black_score, -inliers, rel),
                        raw_file,
                        h_full,
                        img_path,
                        rel,
                        kept_boxes,
                        hflip,
                    )
                    break

        if matched_result is not None:
            rank, raw_file, h_full, img_path, rel, kept_boxes, matched_hflip = (
                matched_result
            )
            raw_sha = get_raw_sha(raw_file)
            canon_key = ("RAW", raw_sha)
            existing = canonical_entries.get(canon_key)
            if existing is None or rank < existing[0]:
                canonical_entries[canon_key] = (
                    rank,
                    raw_file,
                    h_full,
                    img_path,
                    rel,
                    kept_boxes,
                    rf_prefix,
                    matched_hflip,
                )
        else:
            split_prio, black_score, rel, img_path, kept_boxes = copies[0]
            noraw_id = f"{top_part}:{rf_prefix}:{','.join(label_tuple)}"
            canon_key = ("NORAW", noraw_id)
            rank = (split_prio, black_score, 0, rel)
            existing = canonical_entries.get(canon_key)
            if existing is None or rank < existing[0]:
                canonical_entries[canon_key] = (
                    rank,
                    None,
                    None,
                    img_path,
                    rel,
                    kept_boxes,
                    noraw_id,
                    False,
                )

    records: list[_BuildRecord] = []
    for canon_key in sorted(canonical_entries):
        (
            _rank,
            matched_raw,
            h_full,
            img_path,
            rel,
            kept_boxes,
            rf_prefix,
            matched_hflip,
        ) = canonical_entries[canon_key]
        with _open_regular_file(img_path) as (stream, _info):
            yolo_rgb = _decode_rgb(stream)
        with yolo_rgb:
            y_w, y_h = yolo_rgb.size

        if canon_key[0] == "RAW" and matched_raw is not None and h_full is not None:
            orig_sha = canon_key[1]
            exif_ts = _extract_exif_timestamp(matched_raw)
            with _open_regular_file(matched_raw) as (stream, _info):
                raw_rgb = _decode_rgb(stream)
            with raw_rgb:
                r_size = raw_rgb.size
                for box_idx, raw_label, cx, cy, bw, bh in kept_boxes:
                    x1 = (cx - bw / 2.0) * y_w
                    y1 = (cy - bh / 2.0) * y_h
                    x2 = (cx + bw / 2.0) * y_w
                    y2 = (cy + bh / 2.0) * y_h
                    mx1, mx2 = (y_w - x2, y_w - x1) if matched_hflip else (x1, x2)
                    proj = _project_box_homography(mx1, y1, mx2, y2, h_full, r_size)
                    if proj is not None:
                        loader = _ImageLoader(
                            kind="crop_box", path=matched_raw, box=proj, pad=0.10
                        )
                        cropped = _crop_box(raw_rgb, *proj, 0.10)
                        with cropped:
                            png_sha = hashlib.sha256(
                                _encode_png_bytes(cropped)
                            ).hexdigest()
                    else:
                        loader = _ImageLoader(
                            kind="crop_box",
                            path=img_path,
                            box=(x1, y1, x2, y2),
                            pad=0.10,
                        )
                        png_sha = hashlib.sha256(_render_png_bytes(loader)).hexdigest()
                    records.append(
                        _BuildRecord(
                            logical_path=f"tfdd_v3/box{box_idx}/{rel}",
                            class_id=kept_map[raw_label],
                            source="tfdd_v3",
                            domain=cfg["domain"],
                            group=f"tfdd_v3:{orig_sha}",
                            sha256=png_sha,
                            original_sha256=orig_sha,
                            license=cfg["license"],
                            loader=loader,
                            scene_image_path=matched_raw,
                            exif_ts=exif_ts,
                        )
                    )
        else:
            orig_sha = hashlib.sha256(f"tfdd_v3:noraw:{rf_prefix}".encode()).hexdigest()
            with _open_regular_file(img_path) as (stream, _info):
                clean_rgb = _decode_rgb(stream)
            with clean_rgb:
                for box_idx, raw_label, cx, cy, bw, bh in kept_boxes:
                    x1 = (cx - bw / 2.0) * y_w
                    y1 = (cy - bh / 2.0) * y_h
                    x2 = (cx + bw / 2.0) * y_w
                    y2 = (cy + bh / 2.0) * y_h
                    loader = _ImageLoader(
                        kind="crop_box",
                        path=img_path,
                        box=(x1, y1, x2, y2),
                        pad=0.10,
                    )
                    cropped = _crop_box(clean_rgb, x1, y1, x2, y2, 0.10)
                    with cropped:
                        png_sha = hashlib.sha256(_encode_png_bytes(cropped)).hexdigest()
                    records.append(
                        _BuildRecord(
                            logical_path=f"tfdd_v3/box{box_idx}/{rel}",
                            class_id=kept_map[raw_label],
                            source="tfdd_v3",
                            domain=cfg["domain"],
                            group=f"tfdd_v3:{orig_sha}",
                            sha256=png_sha,
                            original_sha256=orig_sha,
                            license=cfg["license"],
                            loader=loader,
                            scene_image_path=img_path,
                            exif_ts=None,
                        )
                    )
    return records


def _cluster_physical_scenes(
    records: Sequence[_BuildRecord],
    *,
    group_prefix: str | None = None,
) -> None:
    import cv2

    buckets: dict[tuple[str, str], list[_BuildRecord]] = defaultdict(list)
    for rec in records:
        if rec.scene_image_path is not None:
            buckets[(rec.source, rec.class_id)].append(rec)

    sift_cache: dict[Path, tuple[Any, Any, tuple[int, int], float] | None] = {}

    def get_sift(path: Path) -> tuple[Any, Any, tuple[int, int], float] | None:
        if path not in sift_cache:
            sift_cache[path] = _sift_extract(path, nfeatures=500)
        return sift_cache[path]

    bf = cv2.BFMatcher(cv2.NORM_L2)
    for (source, _class_id), bucket in sorted(buckets.items()):
        by_orig: dict[str, list[_BuildRecord]] = defaultdict(list)
        for rec in bucket:
            by_orig[rec.original_sha256].append(rec)
        orig_shas = sorted(by_orig)
        n = len(orig_shas)
        parent = list(range(n))

        def find(i: int, p: list[int] = parent) -> int:
            while p[i] != i:
                p[i] = p[p[i]]
                i = p[i]
            return i

        def union(a: int, b: int, p: list[int] = parent) -> None:
            ra, rb = find(a, p), find(b, p)
            if ra != rb:
                p[rb] = ra

        if source == "tfdd_v3":
            timed: list[tuple[float, int]] = []
            for idx, orig_sha in enumerate(orig_shas):
                ts_vals = [
                    r.exif_ts for r in by_orig[orig_sha] if r.exif_ts is not None
                ]
                if ts_vals:
                    timed.append((min(ts_vals), idx))
            timed.sort()
            for k in range(len(timed) - 1):
                if abs(timed[k + 1][0] - timed[k][0]) <= 20.0:
                    union(timed[k][1], timed[k + 1][1])

        feats: list[tuple[Any, Any, tuple[int, int], float] | None] = []
        for orig_sha in orig_shas:
            scene_path = by_orig[orig_sha][0].scene_image_path
            feats.append(get_sift(scene_path) if scene_path is not None else None)

        for i in range(n):
            f1 = feats[i]
            if f1 is None:
                continue
            for j in range(i + 1, n):
                if find(i) == find(j):
                    continue
                f2 = feats[j]
                if f2 is None:
                    continue
                if _verify_sift_homography(f1, f2, bf, min_inliers=15) is not None:
                    union(i, j)

        comp_shas: dict[int, list[str]] = defaultdict(list)
        for idx, orig_sha in enumerate(orig_shas):
            comp_shas[find(idx)].append(orig_sha)

        prefix = group_prefix if group_prefix is not None else f"{source}:scene"
        for shas in comp_shas.values():
            rep_sha = min(shas)
            group_name = f"{prefix}:{rep_sha}"
            for orig_sha in shas:
                for rec in by_orig[orig_sha]:
                    rec.group = group_name


def dhash64(image: Image.Image) -> int:
    with image.convert("L").resize((9, 8), Image.Resampling.LANCZOS) as small:
        px = small.tobytes()
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | int(px[y * 9 + x] > px[y * 9 + x + 1])
    return bits


def cross_source_duplicate_groups(
    records: Sequence[_BuildRecord], *, max_hamming: int = 6
) -> dict[str, str]:
    """Map group -> merged group for near-duplicate scenes across sources."""
    scenes: dict[tuple[str, Path], set[str]] = defaultdict(set)
    for rec in records:
        if rec.scene_image_path is not None:
            scenes[(rec.source, rec.scene_image_path)].add(rec.group)
    keys = sorted(scenes, key=lambda k: (k[0], str(k[1])))

    hashes: dict[Path, int] = {}
    buckets: dict[tuple[int, int], list[tuple[str, Path]]] = defaultdict(list)
    for source, path in keys:
        if path not in hashes:
            with _open_regular_file(path) as (stream, _info):
                rgb = _decode_rgb(stream)
            with rgb:
                hashes[path] = dhash64(rgb)
        # shortcut: pigeonhole over 4x16-bit chunks finds every pair with Hamming <= 3; pairs with Hamming 4-6 whose flipped bits touch all 4 chunks are missed.
        for chunk in range(4):
            value = (hashes[path] >> (48 - 16 * chunk)) & 0xFFFF
            buckets[(chunk, value)].append((source, path))

    parent: dict[str, str] = {g: g for groups in scenes.values() for g in groups}

    def find(g: str) -> str:
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    candidates: set[tuple[tuple[str, Path], tuple[str, Path]]] = set()
    for bucket in buckets.values():
        for i, first in enumerate(bucket):
            for second in bucket[i + 1 :]:
                if first[0] != second[0]:
                    candidates.add((first, second))

    sift_cache: dict[Path, tuple[Any, Any, tuple[int, int], float] | None] = {}
    bf: Any = None
    for (src1, p1), (src2, p2) in sorted(
        candidates, key=lambda c: (c[0][0], str(c[0][1]), c[1][0], str(c[1][1]))
    ):
        if (hashes[p1] ^ hashes[p2]).bit_count() > max_hamming:
            continue
        members = scenes[(src1, p1)] | scenes[(src2, p2)]
        if len({find(g) for g in members}) == 1:
            continue
        if bf is None:
            import cv2

            bf = cv2.BFMatcher(cv2.NORM_L2)
        for p in (p1, p2):
            if p not in sift_cache:
                sift_cache[p] = _sift_extract(p, nfeatures=500)
        f1, f2 = sift_cache[p1], sift_cache[p2]
        if f1 is None or f2 is None:
            continue
        if _verify_sift_homography(f1, f2, bf, min_inliers=15) is not None:
            anchor = min(members)
            for g in members:
                union(anchor, g)

    return {g: find(g) for g in parent if find(g) != g}


def _load_leaf_fruit_metadata(raw_dir: Path) -> dict[tuple[str, str], str]:
    meta_path = raw_dir / "MetaData (Raw Dataset).csv"
    try:
        reparse, info = _is_reparse(meta_path)
    except FileNotFoundError:
        return {}
    if reparse or not stat.S_ISREG(info.st_mode):
        return {}
    text = _read_bounded(meta_path, _CSV_LIMIT).decode("utf-8-sig")
    out: dict[tuple[str, str], str] = {}
    for row in csv.DictReader(io.StringIO(text, newline="")):
        cls_lbl = (row.get("Class_Label") or "").strip()
        fname = (row.get("File_Name") or "").strip()
        cdate = (row.get("Capture_Date") or "").strip()
        if cls_lbl and fname and cdate:
            out[(cls_lbl, fname)] = cdate
    return out


def _iter_reviewed_folder_entries(
    root: Path,
    mapping: Mapping[str, str],
    *,
    ambiguous_folders: Collection[str] = (),
    review_csv: Path | None = None,
) -> list[tuple[Path, str, str, str]]:
    local_root = _local(root)
    _require_dir(local_root)
    ambiguous = set(ambiguous_folders)
    overlap = sorted(ambiguous.intersection(mapping))
    if overlap:
        raise ValueError(
            f"ambiguous folders cannot be bulk-mapped: {', '.join(overlap)}"
        )

    entries: list[tuple[Path, str, str, str]] = []
    for subdir in sorted(local_root.iterdir(), key=lambda p: p.name):
        if subdir.name not in mapping:
            continue
        reparse, dir_info = _is_reparse(subdir)
        if reparse or not stat.S_ISDIR(dir_info.st_mode):
            continue
        raw_label = subdir.name
        class_id = mapping[raw_label]
        for file_path in _walk_regular_files(subdir):
            if file_path.suffix.lower() in _IMAGE_EXTENSIONS:
                rel = file_path.relative_to(local_root).as_posix()
                entries.append((file_path, rel, raw_label, class_id))

    if review_csv is not None:
        reviews = load_review_csv(review_csv)
        for rel_path, (decision, rev_class_id) in sorted(reviews.items()):
            top_folder = PurePosixPath(rel_path).parts[0]
            if top_folder in mapping:
                raise ValueError(
                    f"review path {rel_path!r} overlaps bulk-mapped folder {top_folder!r}"
                )
            if ambiguous and top_folder not in ambiguous:
                raise ValueError(
                    f"review path {rel_path!r} is outside ambiguous folders"
                )
            if decision != "accept" or rev_class_id is None:
                continue
            file_path = _verify_local_regular(local_root, rel_path)
            entries.append((file_path, rel_path, top_folder, rev_class_id))

    entries.sort(key=lambda item: item[1])
    return entries


def _load_a4_leaf_negatives(
    raw_dir: Path,
    *,
    license_name: str,
    seed: str,
    strata: Sequence[tuple[str, str]],
    limit: int,
    tag: str,
    exclude_shas: set[str],
    scene_cluster: bool,
) -> list[_BuildRecord]:
    if limit <= 0:
        return []
    metadata = _load_leaf_fruit_metadata(raw_dir)
    if not metadata:
        raise ValueError(
            f"MetaData (Raw Dataset).csv required for A4 leaf negatives in {raw_dir}"
        )

    pools: list[list[tuple[str, Path, str, str]]] = []
    for folder_name, target_date in strata:
        subdir = raw_dir / folder_name
        try:
            reparse, info = _is_reparse(subdir)
        except FileNotFoundError:
            pools.append([])
            continue
        if reparse or not stat.S_ISDIR(info.st_mode):
            pools.append([])
            continue
        seen_folder_sha: set[str] = set()
        items: list[tuple[str, Path, str, str]] = []
        for file_path in _walk_regular_files(subdir):
            if file_path.suffix.lower() not in _IMAGE_EXTENSIONS:
                continue
            if metadata.get((folder_name, file_path.name)) != target_date:
                continue
            with _open_regular_file(file_path) as (stream, _finfo):
                raw_sha = hashlib.file_digest(stream, "sha256").hexdigest()
            if raw_sha in seen_folder_sha or raw_sha in exclude_shas:
                continue
            seen_folder_sha.add(raw_sha)
            rel = file_path.relative_to(raw_dir).as_posix()
            items.append((raw_sha, file_path, rel, target_date))
        items.sort(
            key=lambda it: (
                _det_hash(seed, f"{tag}:{folder_name}:{target_date}:{it[0]}"),
                it[0],
                it[2],
            )
        )
        pools.append(items)

    picked: list[tuple[str, Path, str, str, str]] = []
    used_sha: set[str] = set()
    cursors = [0] * len(pools)
    while len(picked) < limit:
        progressed = False
        for idx, pool in enumerate(pools):
            if len(picked) >= limit:
                break
            while cursors[idx] < len(pool):
                raw_sha, file_path, rel, cdate = pool[cursors[idx]]
                cursors[idx] += 1
                if raw_sha in used_sha:
                    continue
                used_sha.add(raw_sha)
                picked.append((raw_sha, file_path, rel, cdate, strata[idx][0]))
                progressed = True
                break
        if not progressed:
            break

    records: list[_BuildRecord] = []
    by_stratum: dict[tuple[str, str], list[_BuildRecord]] = defaultdict(list)
    for raw_sha, file_path, rel, cdate, folder_name in picked:
        loader = _ImageLoader(kind="file", path=file_path)
        png_sha = hashlib.sha256(_render_png_bytes(loader)).hexdigest()
        rec = _BuildRecord(
            logical_path=f"neg/leaf_fruit_a4_neg/{tag}/{rel}",
            class_id="not_tomato_fruit",
            source="leaf_fruit_a4_neg",
            domain="other",
            group=f"neg:leaf_fruit_a4:{raw_sha}",
            sha256=png_sha,
            original_sha256=raw_sha,
            license=license_name,
            loader=loader,
            scene_image_path=file_path,
            capture_date=cdate,
        )
        records.append(rec)
        by_stratum[(folder_name, cdate)].append(rec)

    if scene_cluster:
        for stratum_recs in by_stratum.values():
            if len(stratum_recs) > 1:
                _cluster_physical_scenes(
                    stratum_recs, group_prefix="neg:leaf_fruit_a4:scene"
                )
    return records


def _zip_info(arcname: str, *, compress_type: int) -> ZipInfo:
    info = ZipInfo(filename=arcname, date_time=_FIXED_ZIP_DATE)
    info.compress_type = compress_type
    info.external_attr = (stat.S_IFREG | 0o644) << 16
    return info


def _write_zip_atomic(
    target: Path,
    manifest_name: str,
    rows: Sequence[Mapping[str, str]],
    loaders: Mapping[str, _ImageLoader],
) -> str:
    local_target = _local(target)
    parent = local_target.parent
    parent.mkdir(parents=True, exist_ok=True)
    parent = _local(parent)
    _require_dir(parent)
    try:
        reparse, info = _is_reparse(local_target)
    except FileNotFoundError:
        pass
    else:
        if reparse or not stat.S_ISREG(info.st_mode):
            raise ValueError(f"output target is not a regular file: {local_target}")

    csv_buf = io.StringIO(newline="")
    writer = csv.DictWriter(
        csv_buf, fieldnames=list(MANIFEST_COLUMNS), lineterminator="\n"
    )
    writer.writeheader()
    for row in rows:
        writer.writerow({col: row[col] for col in MANIFEST_COLUMNS})
    csv_bytes = csv_buf.getvalue().encode("utf-8")

    tmp_path: Path | None = None
    zip_cache: dict[Path, ZipFile] = {}
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=parent,
            prefix=f".{local_target.name}.",
            suffix=".pending",
            delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            with ZipFile(stream, mode="w") as zf:
                zf.writestr(
                    _zip_info(manifest_name, compress_type=ZIP_DEFLATED), csv_bytes
                )
                for row in rows:
                    arcname = _validate_rel_path(row["path"], "archive image path")
                    png_bytes = _render_png_bytes(loaders[arcname], zip_cache=zip_cache)
                    actual_sha = hashlib.sha256(png_bytes).hexdigest()
                    if actual_sha != row["sha256"]:
                        raise ValueError(
                            f"PNG SHA-256 mismatch for {arcname}: "
                            f"expected {row['sha256']}, got {actual_sha}"
                        )
                    zf.writestr(_zip_info(arcname, compress_type=ZIP_STORED), png_bytes)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, local_target)
        tmp_path = None
    finally:
        for zf_open in zip_cache.values():
            zf_open.close()
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    with _open_regular_file(local_target) as (stream, _info):
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verified_v1_bundle(
    bundle_dir: Path, manifest_path: Path, classes: Sequence[str]
) -> tuple[list[dict[str, str]], dict[str, Path], dict[str, str]]:
    """Check both locked archives against their receipt and the combined v1 CSV."""
    local = _local(bundle_dir)
    _require_dir(local)
    expected = json.loads(
        _read_bounded(local / "bundle-hashes.json", _JSON_LIMIT).decode("utf-8-sig"),
        object_pairs_hook=_no_duplicate_keys,
    )
    if (
        not isinstance(expected, dict)
        or expected.get("schema_version") != 1
        or expected.get("seed") != "g2-fruit-v1"
        or expected.get("classes") != list(classes)
        or not isinstance(expected.get("files_sha256"), dict)
    ):
        raise ValueError("invalid v1 bundle receipt (schema, seed, classes or hashes)")

    def read_rows(text: str) -> list[dict[str, str]]:
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if tuple(reader.fieldnames or ()) != MANIFEST_COLUMNS:
            raise ValueError("invalid v1 bundle manifest columns")
        rows = []
        for row in reader:
            if (
                None in row
                or any(not value for value in row.values())
                or row["class_id"] not in classes
                or row["domain"] not in _SOURCE_DOMAINS
                or not _HEX64_RE.fullmatch(row["sha256"])
                or not _HEX64_RE.fullmatch(row["original_sha256"])
            ):
                raise ValueError("invalid v1 bundle manifest row")
            rows.append(row)
        if not rows:
            raise ValueError("empty v1 bundle manifest")
        return rows

    rows = []
    archive_by_split = {}
    hashes = {}
    for filename, member, splits in (
        ("g2-fruit-data.zip", "manifest.csv", _SPLIT_ORDER),
        ("g2-fruit-test.zip", "test.csv", ("test",)),
    ):
        archive = local / filename
        with _open_regular_file(archive) as (stream, info):
            if not 0 < info.st_size <= 4_000_000_000:
                raise ValueError(f"v1 bundle {filename} exceeds size limit")
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != expected["files_sha256"].get(filename):
                raise ValueError(f"v1 bundle {filename} SHA-256 mismatch")
            hashes[filename] = digest
            stream.seek(0)
            with ZipFile(stream) as zf:
                members = _safe_zip_members(zf)
                if member not in members:
                    raise ValueError(f"v1 bundle lacks {member}")
                part = read_rows(
                    _read_zip_bounded(zf, members.pop(member), _CSV_LIMIT).decode(
                        "utf-8-sig"
                    )
                )
                for row in part:
                    path = _validate_rel_path(row["path"], "v1 bundle image path")
                    entry = members.pop(path, None)
                    if (
                        row["split"] not in splits
                        or not path.startswith("images/")
                        or not path.endswith(".png")
                        or entry is None
                        or not 0 < entry.file_size <= _IMAGE_ZIP_LIMIT
                    ):
                        raise ValueError(
                            f"invalid entry in v1 bundle manifest {member}"
                        )
                    raw = _read_zip_bounded(zf, entry, _IMAGE_ZIP_LIMIT)
                    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                        raise ValueError(f"v1 bundle member is not PNG: {path}")
                    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                        raise ValueError(f"v1 bundle image SHA-256 mismatch: {path}")
                if members:
                    raise ValueError(f"v1 bundle has unlisted members in {filename}")
                rows.extend(part)
        archive_by_split.update(dict.fromkeys(splits, archive))
    combined = read_rows(
        _read_bounded(_local(manifest_path), _CSV_LIMIT).decode("utf-8-sig")
    )
    if rows != combined or len({_v1_row_key(r) for r in rows}) != len(rows):
        raise ValueError("v1 combined manifest does not match the locked ZIP manifests")
    return rows, archive_by_split, hashes


def _reuse_v1_records(
    records: list[_BuildRecord],
    legacy_rows: Sequence[Mapping[str, str]],
    archive_by_split: Mapping[str, Path],
) -> tuple[list[_BuildRecord], Counter[str]]:
    """Keep current data, recover missing v1 PNGs and retain old scene links."""
    by_identity = {_v1_row_key(row): row for row in legacy_rows}
    seen: set[tuple[str, str, str, str]] = set()
    combined = []
    imported: Counter[str] = Counter()
    for rec in records:
        key = (rec.class_id, rec.source, rec.sha256, rec.original_sha256)
        if key in by_identity:
            if key in seen:
                continue
            seen.add(key)
        combined.append(rec)
    for key, row in by_identity.items():
        if key in seen:
            continue
        split = row["split"]
        combined.append(
            _BuildRecord(
                logical_path=f"legacy-v1/{split}/{row['path']}",
                class_id=row["class_id"],
                source=row["source"],
                domain=row["domain"],
                group=row["group"],
                sha256=row["sha256"],
                original_sha256=row["original_sha256"],
                license=row["license"],
                loader=_ImageLoader(
                    kind="png_member", path=archive_by_split[split], member=row["path"]
                ),
            )
        )
        imported[split] += 1

    # Legacy group aliases join through SHA without replacing live scene edges.
    links = [
        {
            "group": rec.group,
            "sha256": rec.sha256,
            "original_sha256": rec.original_sha256,
        }
        for rec in combined
    ]
    links.extend({**row, "group": f"v1:{row['group']}"} for row in legacy_rows)
    rep_of = _group_components(
        links, ("sha256", "original_sha256"), merge_hash_fields=True
    )
    for rec in combined:
        rec.group = rep_of[rec.group]
    return combined, imported


def collect_fruit_records(
    sources: Mapping[str, SourceConfig],
    *,
    base_dir: Path,
    active_classes: Collection[str],
    deferred_classes: Collection[str],
    tfdd_raw_dir: Path | None = None,
    scene_cluster: bool = False,
) -> tuple[list[_BuildRecord], Counter[str]]:
    """Read every fruit source into build records with the configured crop policy.

    Returns the records and a counter of skipped images keyed
    ``"<source_id>:whitebg_failed"``.
    """
    local_base = _local(base_dir)
    skipped: Counter[str] = Counter()
    fruit_records: list[_BuildRecord] = []
    for source_id in sorted(sources):
        cfg = sources[source_id]
        raw_dir = _resolve_under_base(
            local_base, cfg["raw_dir"], f"{source_id}.raw_dir"
        )
        _require_dir(raw_dir)
        kept_map: dict[str, str] = {}
        for raw_label, mapped in cfg["label_map"].items():
            if mapped in deferred_classes:
                continue
            if mapped not in active_classes:
                raise ValueError(
                    f"source {source_id!r} maps {raw_label!r} to class_id {mapped!r} not in classes"
                )
            kept_map[raw_label] = mapped

        kind = cfg["kind"]
        if kind == "yolo":
            if tfdd_raw_dir is not None and source_id == "tfdd_v3":
                fruit_records.extend(
                    _load_tfdd_recovered(raw_dir, tfdd_raw_dir, cfg, kept_map)
                )
            else:
                names = cfg["names"]
                for img_path, label_path in _yolo_pairs(raw_dir):
                    boxes = [
                        b
                        for b in _parse_yolo_boxes(
                            label_path,
                            names,
                            yolo_polygon=cfg.get("yolo_polygon", False),
                        )
                        if b[1] in kept_map
                    ]
                    if not boxes:
                        continue
                    rel = img_path.relative_to(raw_dir).as_posix()
                    rgb, raw_sha = _read_image_and_sha256(img_path)
                    with rgb:
                        w, h = rgb.size
                        fruit_box = None
                        if cfg["crop"] == "whitebg_union":
                            fruit_box = white_background_fruit_box(rgb)
                            if fruit_box is None:
                                skipped[f"{source_id}:whitebg_failed"] += 1
                                continue
                        for box_idx, raw_label, cx, cy, bw, bh in boxes:
                            x1 = (cx - bw / 2.0) * w
                            y1 = (cy - bh / 2.0) * h
                            x2 = (cx + bw / 2.0) * w
                            y2 = (cy + bh / 2.0) * h
                            if fruit_box is not None:
                                x1, y1, x2, y2 = union_box(fruit_box, (x1, y1, x2, y2))
                            cropped = _crop_box(rgb, x1, y1, x2, y2, 0.10)
                            with cropped:
                                png_sha = hashlib.sha256(
                                    _encode_png_bytes(cropped)
                                ).hexdigest()
                            fruit_records.append(
                                _BuildRecord(
                                    logical_path=f"{source_id}/box{box_idx}/{rel}",
                                    class_id=kept_map[raw_label],
                                    source=source_id,
                                    domain=cfg["domain"],
                                    group=f"{source_id}:{raw_sha}",
                                    sha256=png_sha,
                                    original_sha256=raw_sha,
                                    license=cfg["license"],
                                    loader=_ImageLoader(
                                        kind="crop_box",
                                        path=img_path,
                                        box=(x1, y1, x2, y2),
                                        pad=0.10,
                                    ),
                                    scene_image_path=img_path,
                                    box_index=box_idx,
                                )
                            )
        elif kind == "voc":
            keep_voc = set(kept_map)
            for img_path, xml_path in _voc_pairs(raw_dir):
                tree = _parse_voc_xml(_read_bounded(xml_path, _XML_LIMIT))
                voc_boxes: list[tuple[int, str, float, float, float, float]] = []
                for box_idx, obj in enumerate(tree.findall("object")):
                    raw_name = obj.findtext("name")
                    if raw_name is None or not raw_name.strip():
                        raise ValueError("VOC object missing <name>")
                    label = raw_name.strip()
                    if label not in keep_voc:
                        continue
                    bndbox = obj.find("bndbox")
                    if bndbox is None:
                        raise ValueError(f"VOC object {label!r} missing <bndbox>")
                    coords = [
                        _parse_float(bndbox.findtext(tag) or "", f"VOC <{tag}>")
                        for tag in ("xmin", "ymin", "xmax", "ymax")
                    ]
                    xmin, ymin, xmax, ymax = coords
                    if xmax <= xmin or ymax <= ymin:
                        raise ValueError(
                            "VOC <bndbox> must have xmax > xmin and ymax > ymin"
                        )
                    voc_boxes.append((box_idx, label, xmin, ymin, xmax, ymax))
                if not voc_boxes:
                    continue
                rel = img_path.relative_to(raw_dir).as_posix()
                rgb, raw_sha = _read_image_and_sha256(img_path)
                with rgb:
                    for box_idx, label, xmin, ymin, xmax, ymax in voc_boxes:
                        cropped = _crop_box(rgb, xmin, ymin, xmax, ymax, 0.10)
                        with cropped:
                            png_sha = hashlib.sha256(
                                _encode_png_bytes(cropped)
                            ).hexdigest()
                        fruit_records.append(
                            _BuildRecord(
                                logical_path=f"{source_id}/box{box_idx}/{rel}",
                                class_id=kept_map[label],
                                source=source_id,
                                domain=cfg["domain"],
                                group=f"{source_id}:{raw_sha}",
                                sha256=png_sha,
                                original_sha256=raw_sha,
                                license=cfg["license"],
                                loader=_ImageLoader(
                                    kind="crop_box",
                                    path=img_path,
                                    box=(xmin, ymin, xmax, ymax),
                                    pad=0.10,
                                ),
                                scene_image_path=img_path,
                                box_index=box_idx,
                            )
                        )
        else:
            ambiguous = cfg.get("ambiguous_folders", [])
            review_rel = cfg.get("review_csv")
            review_path = (
                _resolve_under_base(local_base, review_rel, f"{source_id}.review_csv")
                if review_rel is not None
                else None
            )
            metadata = _load_leaf_fruit_metadata(raw_dir) if scene_cluster else {}
            entries = _iter_reviewed_folder_entries(
                raw_dir,
                kept_map,
                ambiguous_folders=ambiguous,
                review_csv=review_path,
            )
            seen_folder_shas: dict[str, set[str]] = defaultdict(set)
            for file_path, rel, raw_label, class_id in entries:
                if class_id in deferred_classes:
                    continue
                if class_id not in active_classes:
                    raise ValueError(
                        f"source {source_id!r} resolved class_id {class_id!r} not in classes"
                    )
                rgb, raw_sha = _read_image_and_sha256(file_path)
                with rgb:
                    if scene_cluster:
                        folder_bucket = seen_folder_shas[raw_label]
                        if raw_sha in folder_bucket:
                            continue
                        folder_bucket.add(raw_sha)
                    loader = _ImageLoader(kind="file", path=file_path)
                    if cfg["crop"] == "whitebg":
                        fruit_box = white_background_fruit_box(rgb)
                        if fruit_box is None:
                            skipped[f"{source_id}:whitebg_failed"] += 1
                            continue
                        loader = _ImageLoader(
                            kind="crop_box",
                            path=file_path,
                            box=(
                                float(fruit_box[0]),
                                float(fruit_box[1]),
                                float(fruit_box[2]),
                                float(fruit_box[3]),
                            ),
                            pad=0.10,
                        )
                        with _crop_box(rgb, *fruit_box, 0.10) as cropped:
                            png_sha = hashlib.sha256(
                                _encode_png_bytes(cropped)
                            ).hexdigest()
                    else:
                        png_sha = hashlib.sha256(_encode_png_bytes(rgb)).hexdigest()
                cdate = metadata.get((raw_label, file_path.name))
                fruit_records.append(
                    _BuildRecord(
                        logical_path=f"{source_id}/{rel}",
                        class_id=class_id,
                        source=source_id,
                        domain=cfg["domain"],
                        group=f"{source_id}:{raw_sha}",
                        sha256=png_sha,
                        original_sha256=raw_sha,
                        license=cfg["license"],
                        loader=loader,
                        scene_image_path=file_path,
                        capture_date=cdate,
                    )
                )

    return fruit_records, skipped


def run_build(
    sources_path: Path,
    out_dir: Path,
    *,
    classes_path: Path,
    base_dir: Path | None = None,
    leaf_manifest: Path,
    leaf_data_root: Path,
    negative_limit: int,
    seed: str = "g2-fruit-v1",
    holdout_sources: Collection[str] = (),
    forced_test_groups: Collection[str] = (),
    test_leaf_manifest: Path | None = None,
    test_leaf_data_root: Path | None = None,
    test_negative_limit: int = 0,
    a4_leaf_trainval_limit: int = 0,
    a4_leaf_test_limit: int = 0,
    tfdd_raw_dir: Path | None = None,
    scene_cluster: bool = False,
    cross_source_dedupe: bool = False,
    target_spot_test_date: str | None = None,
    healthy_a4_train_cap: int | None = None,
    force_test_tfdd_mold: bool = False,
    v1_manifest: Path | None = None,
    v1_bundle_dir: Path | None = None,
    min_test_groups: int = 5,
    report_only_classes: Collection[str] = (),
    exclusions: Sequence[Path] = (),
    group_overrides: Path | None = None,
) -> dict[str, Any]:
    """Build leak-free lossless PNG fruit training/test zip bundles and SHA-256 receipt."""
    local_base = _local(base_dir if base_dir is not None else Path.cwd())
    _require_dir(local_base)
    local_out = _local(out_dir)
    _require_non_empty_str(seed, "seed")
    if healthy_a4_train_cap is not None and (
        type(healthy_a4_train_cap) is not int or healthy_a4_train_cap < 0
    ):
        raise ValueError("healthy_a4_train_cap must be a non-negative integer or None")

    classes, deferred = load_classes_config(classes_path)
    active_classes = set(classes)
    deferred_classes = set(deferred)
    sources = load_sources_config(sources_path)
    test_sources = {sid for sid, cfg in sources.items() if cfg["role"] == "test"}
    split_sources = {
        sid: cfg["test_fraction"]
        for sid, cfg in sources.items()
        if "test_fraction" in cfg
    }
    if v1_manifest is not None and not test_sources:
        raise ValueError("v1_manifest requires at least one source with role 'test'")
    never_test_shas, v1_train_val_keys = (
        _read_v1_provenance(v1_manifest) if v1_manifest is not None else (set(), set())
    )
    legacy_rows: list[dict[str, str]] = []
    legacy_archives: dict[str, Path] = {}
    if v1_bundle_dir is not None:
        if v1_manifest is None:
            raise ValueError("v1_bundle_dir requires v1_manifest")
        if local_out == _local(v1_bundle_dir):
            raise ValueError("output must not overwrite the v1 bundle directory")
        legacy_rows, legacy_archives, _ = _verified_v1_bundle(
            v1_bundle_dir, v1_manifest, classes
        )

    fruit_records, skipped = collect_fruit_records(
        sources,
        base_dir=local_base,
        active_classes=active_classes,
        deferred_classes=deferred_classes,
        tfdd_raw_dir=tfdd_raw_dir,
        scene_cluster=scene_cluster,
    )
    fruit_records, excluded = apply_exclusions(
        fruit_records, load_exclusions(exclusions)
    )

    if scene_cluster:
        _cluster_physical_scenes(fruit_records)
    if group_overrides is not None:
        apply_group_overrides(fruit_records, load_group_overrides(group_overrides))
    effective_forced: set[str] = set(forced_test_groups)
    if cross_source_dedupe:
        group_remap = cross_source_duplicate_groups(fruit_records)
        for rec in fruit_records:
            rec.group = group_remap.get(rec.group, rec.group)
        effective_forced = {group_remap.get(g, g) for g in effective_forced}
    if target_spot_test_date is not None:
        for rec in fruit_records:
            if (
                rec.class_id == "fruit_target_spot"
                and rec.capture_date == target_spot_test_date
            ):
                effective_forced.add(rec.group)

    if force_test_tfdd_mold:
        tfdd_mold_counts = Counter(
            rec.group
            for rec in fruit_records
            if rec.source == "tfdd_v3" and rec.class_id == "fruit_mold"
        )
        if tfdd_mold_counts:
            cand_mold = [
                g for g, c in tfdd_mold_counts.items() if 6 <= c <= 12
            ] or list(tfdd_mold_counts)
            picked_mold = min(
                cand_mold,
                key=lambda g: (_det_hash(seed, g), -tfdd_mold_counts[g], g),
            )
            effective_forced.add(picked_mold)

    def _records_from_neg_rows(
        neg_list: Sequence[Mapping[str, str]],
        data_root_path: Path,
        tag: str,
    ) -> list[_BuildRecord]:
        local_neg_root = _local(data_root_path)
        r_reparse, r_info = _is_reparse(local_neg_root)
        if r_reparse:
            raise ValueError(f"data_root must not be a reparse point: {data_root_path}")
        neg_is_zip = (
            stat.S_ISREG(r_info.st_mode) and local_neg_root.suffix.lower() == ".zip"
        )
        zip_members: dict[str, ZipInfo] = {}
        zip_cache: dict[Path, ZipFile] = {}
        out_recs: list[_BuildRecord] = []
        try:
            if neg_is_zip:
                zf = ZipFile(local_neg_root, "r")
                zip_cache[local_neg_root] = zf
                zip_members = _safe_zip_members(zf)
            for idx, nrow in enumerate(neg_list):
                rel = nrow["path"]
                if neg_is_zip:
                    member = _resolve_zip_image_member(zip_members, rel)
                    assert member is not None
                    loader = _ImageLoader(
                        kind="zip_member", path=local_neg_root, member=member
                    )
                else:
                    loader = _ImageLoader(
                        kind="file", path=_verify_local_regular(local_neg_root, rel)
                    )
                png_sha = hashlib.sha256(
                    _render_png_bytes(loader, zip_cache=zip_cache)
                ).hexdigest()
                out_recs.append(
                    _BuildRecord(
                        logical_path=f"neg/{tag}/{idx:05d}/{rel}",
                        class_id=nrow["class_id"],
                        source=nrow["source"],
                        domain=nrow["domain"],
                        group=nrow["group"],
                        sha256=png_sha,
                        original_sha256=nrow["original_sha256"],
                        license=nrow["license"],
                        loader=loader,
                    )
                )
        finally:
            for zf_open in zip_cache.values():
                zf_open.close()
        return out_recs

    real_neg_mode = negative_limit > 100
    primary_neg_rows = negative_rows(
        leaf_manifest,
        leaf_data_root,
        limit=negative_limit,
        seed=seed,
        exclude_sources={"bapari_2025_v1", "hossain_v1"} if real_neg_mode else (),
        source_override=(
            {"not_tomato_leaf": "g2_nonleaf_neg", "*": "g2_leaf_neg"}
            if real_neg_mode
            else None
        ),
        stratify_nonleaf=real_neg_mode,
    )
    neg_records = _records_from_neg_rows(primary_neg_rows, leaf_data_root, "primary")

    used_neg_shas: set[str] = {
        val
        for r in primary_neg_rows
        for val in (r["sha256"], r["original_sha256"])
        if val
    }
    used_neg_shas.update(r.sha256 for r in neg_records)
    used_neg_shas.update(r.original_sha256 for r in neg_records)
    used_neg_groups: set[str] = {r.group for r in neg_records}

    if (
        a4_leaf_trainval_limit > 0 or a4_leaf_test_limit > 0
    ) and "leaf_fruit_swtt5wy2pr" in sources:
        lf_cfg = sources["leaf_fruit_swtt5wy2pr"]
        lf_raw_dir = _resolve_under_base(
            local_base, lf_cfg["raw_dir"], "leaf_fruit_swtt5wy2pr.raw_dir"
        )
        a4_tv = _load_a4_leaf_negatives(
            lf_raw_dir,
            license_name=lf_cfg["license"],
            seed=seed,
            strata=_A4_LEAF_TRAINVAL_STRATA,
            limit=a4_leaf_trainval_limit,
            tag="tv",
            exclude_shas=used_neg_shas,
            scene_cluster=scene_cluster,
        )
        neg_records.extend(a4_tv)
        for rec in a4_tv:
            used_neg_shas.add(rec.sha256)
            used_neg_shas.add(rec.original_sha256)
            used_neg_groups.add(rec.group)

        a4_test = _load_a4_leaf_negatives(
            lf_raw_dir,
            license_name=lf_cfg["license"],
            seed=seed,
            strata=_A4_LEAF_TEST_STRATA,
            limit=a4_leaf_test_limit,
            tag="test",
            exclude_shas=used_neg_shas,
            scene_cluster=scene_cluster,
        )
        neg_records.extend(a4_test)
        for rec in a4_test:
            used_neg_shas.add(rec.sha256)
            used_neg_shas.add(rec.original_sha256)
            used_neg_groups.add(rec.group)
            effective_forced.add(rec.group)

    if (
        test_negative_limit > 0
        and test_leaf_manifest is not None
        and test_leaf_data_root is not None
    ):
        all_test_candidates = negative_rows(
            test_leaf_manifest,
            test_leaf_data_root,
            limit=max(
                test_negative_limit * 4, test_negative_limit + len(used_neg_shas)
            ),
            seed=f"{seed}:test_neg",
            stratify_nonleaf=True,
        )
        disjoint_test_rows: list[dict[str, str]] = []
        for cand in all_test_candidates:
            if (
                cand["sha256"] in used_neg_shas
                or cand["original_sha256"] in used_neg_shas
                or cand["group"] in used_neg_groups
            ):
                continue
            disjoint_test_rows.append(cand)
            if len(disjoint_test_rows) >= test_negative_limit:
                break
        test_neg_recs = _records_from_neg_rows(
            disjoint_test_rows, test_leaf_data_root, "test_field"
        )
        for rec in test_neg_recs:
            if rec.sha256 in used_neg_shas or rec.original_sha256 in used_neg_shas:
                continue
            used_neg_shas.add(rec.sha256)
            used_neg_shas.add(rec.original_sha256)
            used_neg_groups.add(rec.group)
            neg_records.append(rec)
            effective_forced.add(rec.group)

    all_records = fruit_records + neg_records
    if legacy_rows:
        all_records, _ = _reuse_v1_records(all_records, legacy_rows, legacy_archives)
    loader_by_logical = {rec.logical_path: rec.loader for rec in all_records}
    raw_rows = [
        {
            "path": rec.logical_path,
            "class_id": rec.class_id,
            "source": rec.source,
            "domain": rec.domain,
            "group": rec.group,
            "sha256": rec.sha256,
            "original_sha256": rec.original_sha256,
            "license": rec.license,
        }
        for rec in all_records
    ]

    built_rows = build_rows(
        raw_rows,
        classes=classes,
        seed=seed,
        holdout_sources=holdout_sources,
        forced_test_groups=effective_forced,
        test_sources=test_sources,
        never_test_shas=never_test_shas,
        v1_train_val_keys=v1_train_val_keys,
        min_test_groups=min_test_groups,
        report_only_classes=report_only_classes,
        split_sources=split_sources,
    )

    if healthy_a4_train_cap is not None:
        a4_train_groups = sorted(
            {
                r["group"]
                for r in built_rows
                if r["split"] == "train"
                and r["source"] == "leaf_fruit_swtt5wy2pr"
                and r["class_id"] == "fruit_healthy"
            },
            key=lambda g: (_det_hash(seed, g), g),
        )
        old_test_keys = {_v1_row_key(r) for r in legacy_rows if r["split"] == "test"}
        protected = {
            r["group"]
            for r in built_rows
            if r["split"] == "train" and _v1_row_key(r) in old_test_keys
        }
        keep_a4_train = protected | set(
            [g for g in a4_train_groups if g not in protected][
                : max(
                    0,
                    healthy_a4_train_cap - len(protected.intersection(a4_train_groups)),
                )
            ]
        )
        built_rows = [
            r
            for r in built_rows
            if not (
                r["split"] == "train"
                and r["source"] == "leaf_fruit_swtt5wy2pr"
                and r["class_id"] == "fruit_healthy"
                and r["group"] not in keep_a4_train
            )
        ]

    loader_by_arcname: dict[str, _ImageLoader] = {}
    final_rows: list[dict[str, str]] = []
    for idx, row in enumerate(built_rows):
        arcname = f"images/{idx:05d}_{row['sha256'][:12]}.png"
        loader_by_arcname[arcname] = loader_by_logical[row["path"]]
        updated = dict(row)
        updated["path"] = arcname
        final_rows.append(updated)

    leakage_pairs = _count_leakage_pairs(final_rows)
    if leakage_pairs != 0:
        raise ValueError(f"split leakage detected after packaging ({leakage_pairs})")

    data_rows = [
        r for r in final_rows if r["split"] in {"train", "val_select", "val_calib"}
    ]
    test_rows = [r for r in final_rows if r["split"] == "test"]
    if not data_rows or not test_rows:
        raise ValueError("build must produce non-empty train/val and test splits")

    data_zip_path = local_out / "g2-fruit-data.zip"
    test_zip_path = local_out / "g2-fruit-test.zip"
    data_zip_sha = _write_zip_atomic(
        data_zip_path, "manifest.csv", data_rows, loader_by_arcname
    )
    test_zip_sha = _write_zip_atomic(
        test_zip_path, "test.csv", test_rows, loader_by_arcname
    )

    splits_order = ("train", "val_select", "val_calib", "test")
    by_split_counts = {
        sp: sum(1 for r in final_rows if r["split"] == sp) for sp in splits_order
    }
    by_class_split = {
        cid: {
            sp: {
                "rows": sum(
                    1 for r in final_rows if r["class_id"] == cid and r["split"] == sp
                ),
                "groups": len(
                    {
                        r["group"]
                        for r in final_rows
                        if r["class_id"] == cid and r["split"] == sp
                    }
                ),
            }
            for sp in splits_order
        }
        for cid in classes
    }
    by_source_split = {
        src: {
            sp: sum(1 for r in final_rows if r["source"] == src and r["split"] == sp)
            for sp in splits_order
        }
        for src in sorted({r["source"] for r in final_rows})
    }
    counts: dict[str, Any] = {
        "total_rows": len(final_rows),
        "by_split": by_split_counts,
        "by_class_split": by_class_split,
        "by_source_split": by_source_split,
        "skipped": dict(sorted(skipped.items())),
        "excluded": excluded,
    }

    files_sha256 = {
        "g2-fruit-data.zip": data_zip_sha,
        "g2-fruit-test.zip": test_zip_sha,
    }
    bundle_payload: dict[str, Any] = {
        "schema_version": 1,
        "seed": seed,
        "classes": list(classes),
        "leakage_pairs": leakage_pairs,
        "files_sha256": files_sha256,
        "counts": counts,
    }
    hashes_path = _write_text_atomic(
        local_out / "bundle-hashes.json",
        json.dumps(bundle_payload, indent=2, sort_keys=False) + "\n",
    )

    return {
        "leakage_pairs": leakage_pairs,
        "files_sha256": files_sha256,
        "counts": counts,
        "data_zip": str(data_zip_path),
        "test_zip": str(test_zip_path),
        "bundle_hashes": str(hashes_path),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for offline fruit dataset intake, auditing, and manifest builds."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("intake", "audit"):
        sub = commands.add_parser(name)
        sub.add_argument("--sources", required=True, type=Path)
        sub.add_argument("--out", required=True, type=Path)
        sub.add_argument("--base-dir", default=None, type=Path)

    build_cmd = commands.add_parser("build")
    build_cmd.add_argument("--sources", required=True, type=Path)
    build_cmd.add_argument("--classes", required=True, type=Path)
    build_cmd.add_argument("--out", required=True, type=Path)
    build_cmd.add_argument("--base-dir", default=None, type=Path)
    build_cmd.add_argument("--leaf-manifest", required=True, type=Path)
    build_cmd.add_argument("--leaf-data-root", required=True, type=Path)
    build_cmd.add_argument("--negative-limit", required=True, type=int)
    build_cmd.add_argument("--seed", default="g2-fruit-v1", type=str)
    build_cmd.add_argument(
        "--holdout-source", action="append", default=[], dest="holdout_sources"
    )
    build_cmd.add_argument(
        "--forced-test-group", action="append", default=[], dest="forced_test_groups"
    )
    build_cmd.add_argument("--test-leaf-manifest", default=None, type=Path)
    build_cmd.add_argument("--test-leaf-data-root", default=None, type=Path)
    build_cmd.add_argument("--test-negative-limit", default=0, type=int)
    build_cmd.add_argument("--a4-leaf-trainval-limit", default=0, type=int)
    build_cmd.add_argument("--a4-leaf-test-limit", default=0, type=int)
    build_cmd.add_argument("--tfdd-raw-dir", default=None, type=Path)
    build_cmd.add_argument("--scene-cluster", action="store_true")
    build_cmd.add_argument("--cross-source-dedupe", action="store_true")
    build_cmd.add_argument("--target-spot-test-date", default=None, type=str)
    build_cmd.add_argument("--healthy-a4-train-cap", default=None, type=int)
    build_cmd.add_argument("--force-test-tfdd-mold", action="store_true")
    build_cmd.add_argument("--v1-manifest", default=None, type=Path)
    build_cmd.add_argument("--v1-bundle-dir", default=None, type=Path)
    build_cmd.add_argument("--min-test-groups", default=5, type=int)
    build_cmd.add_argument(
        "--report-only-class",
        action="append",
        default=[],
        dest="report_only_classes",
    )
    build_cmd.add_argument(
        "--exclusions", action="append", default=[], type=Path, dest="exclusions"
    )
    build_cmd.add_argument("--group-overrides", default=None, type=Path)

    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "intake":
            output = run_intake(args.sources, args.out, base_dir=args.base_dir)
            payload: dict[str, Any] = {"event": "fruit_intake", "output": str(output)}
        elif args.command == "audit":
            output = run_audit(args.sources, args.out, base_dir=args.base_dir)
            payload = {"event": "fruit_audit", "output": str(output)}
        else:
            build_result = run_build(
                args.sources,
                args.out,
                classes_path=args.classes,
                base_dir=args.base_dir,
                leaf_manifest=args.leaf_manifest,
                leaf_data_root=args.leaf_data_root,
                negative_limit=args.negative_limit,
                seed=args.seed,
                holdout_sources=args.holdout_sources,
                forced_test_groups=args.forced_test_groups,
                test_leaf_manifest=args.test_leaf_manifest,
                test_leaf_data_root=args.test_leaf_data_root,
                test_negative_limit=args.test_negative_limit,
                a4_leaf_trainval_limit=args.a4_leaf_trainval_limit,
                a4_leaf_test_limit=args.a4_leaf_test_limit,
                tfdd_raw_dir=args.tfdd_raw_dir,
                scene_cluster=args.scene_cluster,
                cross_source_dedupe=args.cross_source_dedupe,
                target_spot_test_date=args.target_spot_test_date,
                healthy_a4_train_cap=args.healthy_a4_train_cap,
                force_test_tfdd_mold=args.force_test_tfdd_mold,
                v1_manifest=args.v1_manifest,
                v1_bundle_dir=args.v1_bundle_dir,
                min_test_groups=args.min_test_groups,
                report_only_classes=args.report_only_classes,
                exclusions=args.exclusions,
                group_overrides=args.group_overrides,
            )
            payload = {"event": "fruit_build", **build_result}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(payload), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
