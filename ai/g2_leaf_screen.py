"""Fingerprint archived leaf images and flag duplicate hypotheses for human review."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import stat
import tarfile
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, BinaryIO, cast
from zipfile import ZipFile

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError

from ai.contracts import MAX_PIXELS


def _decode_rgb(stream: BinaryIO) -> Image.Image:
    """Return detached, oriented RGB pixels within the shared decode budget."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(stream) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise Image.DecompressionBombError("pixel_limit")
                image.load()
                with ImageOps.exif_transpose(image) as oriented:
                    return oriented.convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ValueError("pixel_limit") from error
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        ValueError,
        EOFError,
        NotImplementedError,
    ) as error:
        raise ValueError("decode_error") from error

ORIENTATIONS = (
    ("identity", None),
    ("flip_lr", Image.Transpose.FLIP_LEFT_RIGHT),
    ("flip_tb", Image.Transpose.FLIP_TOP_BOTTOM),
    ("rotate_90", Image.Transpose.ROTATE_90),
    ("rotate_180", Image.Transpose.ROTATE_180),
    ("rotate_270", Image.Transpose.ROTATE_270),
    ("transpose", Image.Transpose.TRANSPOSE),
    ("transverse", Image.Transpose.TRANSVERSE),
)
DHASH_DISTANCE = 4
MAX_IMAGE_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class Fingerprint:
    byte_sha256: str
    pixel_sha256: str
    width: int
    height: int
    hashes: tuple[int, ...]


def _dhash(horizontal: Image.Image, vertical: Image.Image) -> int:
    h, v = horizontal.tobytes(), vertical.tobytes()
    bits = [h[i] > h[i + 1] for i in range(72) if i % 9 != 8]
    bits.extend(v[i] > v[i + 8] for i in range(64))
    return int("".join("1" if bit else "0" for bit in bits), 2)


def describe(image: Image.Image, byte_sha256: str) -> Fingerprint:
    digest = hashlib.sha256(f"RGB\0{image.width}x{image.height}\0".encode("ascii"))
    digest.update(image.tobytes())
    with (
        image.convert("L") as gray,
        gray.resize((9, 8), Image.Resampling.LANCZOS) as h,
        gray.resize((8, 9), Image.Resampling.LANCZOS) as v,
    ):
        hashes = [_dhash(h, v)]
        for _, operation in ORIENTATIONS[1:]:
            assert operation is not None
            left, right = (h, v) if operation in (
                Image.Transpose.FLIP_LEFT_RIGHT,
                Image.Transpose.FLIP_TOP_BOTTOM,
                Image.Transpose.ROTATE_180,
            ) else (v, h)
            with left.transpose(operation) as a, right.transpose(operation) as b:
                hashes.append(_dhash(a, b))
    return Fingerprint(byte_sha256, digest.hexdigest(), image.width, image.height, tuple(hashes))


def fingerprint(data: bytes) -> Fingerprint:
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image_byte_limit")
    with _decode_rgb(BytesIO(data)) as image:
        return describe(image, hashlib.sha256(data).hexdigest())


def _blocks(value: int) -> Iterable[tuple[int, int]]:
    # Eight disjoint blocks guarantee a shared block at Hamming distance <= 4.
    return ((offset, (value >> offset) & 0xFFFF) for offset in range(0, 128, 16))


class HashIndex:
    def __init__(self, fingerprints: Sequence[Fingerprint | None]):
        self.items = tuple(fingerprints)
        self.raw: dict[str, list[int]] = defaultdict(list)
        self.pixels: dict[str, list[int]] = defaultdict(list)
        self.blocks: dict[tuple[int, int], list[int]] = defaultdict(list)
        for index, item in enumerate(self.items):
            if item is None:
                continue
            self.raw[item.byte_sha256].append(index)
            self.pixels[item.pixel_sha256].append(index)
            for block in _blocks(item.hashes[0]):
                self.blocks[block].append(index)

    def matches(self, query: Fingerprint, *, start: int = 0) -> list[dict[str, int | bool | str]]:
        exact = set(self.raw.get(query.byte_sha256, ())) | set(self.pixels.get(query.pixel_sha256, ()))
        near: dict[int, tuple[int, str]] = {}
        for (name, _), value in zip(ORIENTATIONS, query.hashes, strict=True):
            pool = {i for block in _blocks(value) for i in self.blocks.get(block, ()) if i >= start}
            for index in pool:
                candidate = self.items[index]
                assert candidate is not None
                distance = (value ^ candidate.hashes[0]).bit_count()
                if distance <= DHASH_DISTANCE and distance < near.get(index, (DHASH_DISTANCE + 1, ""))[0]:
                    near[index] = (distance, name)
        results: list[dict[str, int | bool | str]] = []
        for index in sorted(exact | near.keys()):
            if index < start:
                continue
            item = self.items[index]
            assert item is not None
            result: dict[str, int | bool | str] = {
                "index": index,
                "byte": query.byte_sha256 == item.byte_sha256,
                "pixel": query.pixel_sha256 == item.pixel_sha256,
            }
            if index in near:
                result["dhash_distance"], result["orientation"] = near[index]
            results.append(result)
        return results


@dataclass(frozen=True)
class Geometry:
    points: NDArray[np.float32]
    descriptors: NDArray[np.float32]
    width: int
    height: int


def geometry_features(data: bytes, *, mirror: bool = False) -> Geometry:
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image_byte_limit")
    with _decode_rgb(BytesIO(data)) as image, image.convert("L") as gray:
        gray.thumbnail((640, 640), Image.Resampling.LANCZOS)
        values = np.asarray(gray)
        if mirror:
            values = np.ascontiguousarray(values[:, ::-1])
        sift = cast(Any, cv2).SIFT_create(nfeatures=600)
        keypoints, descriptors = sift.detectAndCompute(values, None)
        if descriptors is None or len(keypoints) < 15:
            raise ValueError("insufficient_features")
        points = np.asarray([keypoint.pt for keypoint in keypoints], dtype=np.float32)
        return Geometry(points, descriptors, gray.width, gray.height)


def crop_evidence(first: Geometry, second: Geometry) -> dict[str, int | float] | None:
    good: dict[int, cv2.DMatch] = {}
    for pair in cv2.BFMatcher().knnMatch(first.descriptors, second.descriptors, k=2):
        if len(pair) != 2:
            continue
        match, next_best = pair
        previous = good.get(match.trainIdx)
        if match.distance < 0.75 * next_best.distance and (previous is None or match.distance < previous.distance):
            good[match.trainIdx] = match
    if len(good) < 15:
        return None
    points1 = np.asarray([first.points[m.queryIdx] for m in good.values()], dtype=np.float32)
    points2 = np.asarray([second.points[m.trainIdx] for m in good.values()], dtype=np.float32)
    matrix, mask = cv2.findHomography(points1, points2, cv2.RANSAC, 3.0)
    if matrix is None or mask is None or not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-9:
        return None
    inliers = int(mask.sum())
    fraction = inliers / len(good)
    if inliers < 15 or fraction < 0.40:
        return None
    normalized = matrix / matrix[2, 2]
    affine = normalized[:2, :2]
    det = float(np.linalg.det(affine))
    high, low = np.linalg.svd(affine, compute_uv=False)
    if not (0.04 <= det <= 25 and 0.2 <= low <= high <= 5 and high / low <= 4):
        return None
    selected = mask.ravel().astype(bool)
    coverage = []
    for frame, points in ((first, points1), (second, points2)):
        hull = cv2.convexHull(points[selected])
        coverage.append(cv2.contourArea(hull) / (frame.width * frame.height))
    if min(coverage) < 0.015 or max(coverage) < 0.05:
        return None
    return {
        "inliers": inliers,
        "ratio_matches": len(good),
        "inlier_fraction": round(fraction, 5),
        "coverage_first": round(coverage[0], 5),
        "coverage_second": round(coverage[1], 5),
    }


def quarantine_components(
    rows: Sequence[dict[str, str]], edges: Iterable[tuple[int, int]],
) -> dict[int, dict[str, int | str | bool]]:
    parent = list(range(len(rows)))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        left, right = sorted((find(left), find(right)))
        parent[right] = left

    seeds: set[int] = set()
    for left, right in edges:
        if left != right:
            union(left, right)
            seeds.update((left, right))
    # Check labels on match paths before merging capture groups that may contain multiple classes.
    labels: dict[int, set[str]] = defaultdict(set)
    for idx in seeds:
        if value := rows[idx].get("class_id"):
            labels[find(idx)].add(value)
    conflicts = {idx for idx, values in labels.items() if len(values) > 1}

    group_owner: dict[tuple[str, str, str], int] = {}
    for idx, row in enumerate(rows):
        for key in ("group", "split_block"):
            if value := row.get(key):
                union(idx, group_owner.setdefault((key, row.get("source", ""), value), idx))
    touched = {find(idx) for idx in seeds}
    conflict_groups = {find(idx) for idx in conflicts}
    decisions: dict[int, dict[str, int | str | bool]] = {}
    for idx in range(len(rows)):
        if (root := find(idx)) in touched:
            decisions[idx] = {"component": root, "quarantine": True, "label_conflict": root in conflict_groups}
    return decisions


def safe_member(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if not re.fullmatch(r"[^\\:\x00-\x1f]+", name) or PureWindowsPath(name).drive or path.is_absolute() or any(
        segment in {"", ".", ".."} for segment in name.rstrip("/").split("/")
    ):
        raise ValueError(f"unsafe member: {name!r}")
    return path


def validate_zip(archive: ZipFile) -> None:
    members = set()
    for info in archive.infolist():
        safe_member(info.filename)
        if info.filename in members or stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError(f"duplicate or linked member: {info.filename!r}")
        members.add(info.filename)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageRow:
    corpus: str
    container: Path
    member: str
    split: str
    source: str
    class_id: str
    group: str
    expected_sha256: str = ""
    original_sha256: str = ""
    normalized_sha256: str = ""
    split_block: str = ""
    source_file: str = ""
    source_id: str = ""
    source_label: str = ""
    domain: str = ""
    provenance_ref: str = ""
    rights: str = ""
    review_status: str = ""


def tar_images(stream: BinaryIO) -> Iterator[tuple[str, bytes]]:
    seen = set()
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for info in archive:
            path = safe_member(info.name)
            if info.name in seen:
                raise ValueError(f"duplicate TAR member: {info.name!r}")
            seen.add(info.name)
            if info.isdir():
                continue
            if not info.isfile():
                raise ValueError(f"non-regular TAR member: {info.name!r}")
            if path.suffix.lower() in IMAGE_SUFFIXES:
                if info.size < 0 or info.size > MAX_IMAGE_BYTES:
                    raise ValueError(f"image_byte_limit: {info.name!r}")
                member = archive.extractfile(info)
                if member is None:
                    raise ValueError(f"unreadable TAR member: {info.name!r}")
                with member:
                    data = member.read(MAX_IMAGE_BYTES + 1)
                if len(data) != info.size:
                    raise ValueError(f"short TAR member: {info.name!r}")
                yield (info.name, data)


def regular_path(path: Path) -> None:
    for part in (path.absolute(), *path.absolute().parents):
        info = part.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400):
            raise ValueError(f"reparse point is not an audit input: {part}")
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"not a regular file: {path}")


class ImageReader:
    def __init__(self, resources: ExitStack, buffered: dict[tuple[Path, str], bytes] | None = None):
        self.resources = resources
        self.archives: dict[Path, ZipFile] = {}
        self.buffered = {} if buffered is None else buffered

    def read(self, row: ImageRow) -> bytes:
        safe_member(row.member)
        if (row.container, row.member) in self.buffered:
            return self.buffered[row.container, row.member]
        if row.container.suffix.casefold() == ".zip":
            if row.container not in self.archives:
                regular_path(row.container)
                archive = self.resources.enter_context(ZipFile(row.container))
                validate_zip(archive)
                self.archives[row.container] = archive
            archive = self.archives[row.container]
            entry = archive.getinfo(row.member)
            if entry.is_dir() or entry.file_size > MAX_IMAGE_BYTES:
                raise ValueError("invalid_image_member_size")
            with archive.open(entry) as stream:
                data = stream.read(MAX_IMAGE_BYTES + 1)
            if len(data) != entry.file_size:
                raise ValueError("invalid_image_member_size")
            return data
        regular_path(row.container)
        with row.container.open("rb") as stream:
            data = stream.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError("image_byte_limit")
        return data


def write_rows(path: Path, rows: Sequence[dict[str, object]], fields: Sequence[str]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, value: dict[str, object]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


PAIR_FIELDS = (
    "left", "right", "methods", "dhash_distance", "orientation", "label_disagreement",
    "left_corpus", "right_corpus", "left_split", "right_split", "left_class", "right_class",
)
IMAGE_FIELDS = (
    "id", "corpus", "container", "member", "split", "source", "class_id", "group", "expected_sha256",
    "original_sha256", "normalized_sha256", "split_block", "source_file", "source_id", "source_label", "domain",
    "provenance_ref", "rights", "review_status", "width", "height", "byte_sha256", "pixel_sha256", "dhash128",
    "verify_status", "decode_status", "error", "participating_pairs", "component", "label_conflict", "decision",
)


def _pair(rows: Sequence[ImageRow], left: int, right: int, methods: set[str], hit: dict[str, int | bool | str]) -> dict[str, object]:
    a, b = rows[left], rows[right]
    return {
        "left": left, "right": right, "methods": "|".join(sorted(methods)),
        "dhash_distance": hit.get("dhash_distance", ""), "orientation": hit.get("orientation", ""),
        "label_disagreement": str(bool(a.class_id and b.class_id and a.class_id != b.class_id)).lower(),
        "left_corpus": a.corpus, "right_corpus": b.corpus, "left_split": a.split, "right_split": b.split,
        "left_class": a.class_id, "right_class": b.class_id,
    }


def hash_pairs(
    rows: Sequence[ImageRow], fingerprints: Sequence[Fingerprint | None], byte_hashes: Sequence[str],
) -> list[dict[str, object]]:
    image_hashes = HashIndex(fingerprints)
    pair_hits: dict[int, dict[int, dict[str, int | bool | str]]] = defaultdict(dict)
    for query, item in enumerate(fingerprints):
        if item is None:
            continue
        for hit in image_hashes.matches(item):
            other = int(hit["index"])
            if query == other:
                continue
            left, right = sorted((query, other))
            previous = pair_hits[left].get(right, {})
            distance = int(hit.get("dhash_distance", DHASH_DISTANCE + 1))
            if previous and distance >= int(previous.get("dhash_distance", DHASH_DISTANCE + 1)):
                continue
            if "orientation" in hit:
                side = "left" if query == left else "right"
                hit["orientation"] = f"{side}:{hit['orientation']}"
            pair_hits[left][right] = hit
    original: dict[str, list[int]] = defaultdict(list)
    raw: dict[str, list[int]] = defaultdict(list)
    sources: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        if row.original_sha256:
            original[row.original_sha256].append(i)
        if byte_hashes[i]:
            raw[byte_hashes[i]].append(i)
        for name in ("source_id", "source_file"):
            if value := getattr(row, name):
                sources[row.source, name, value].append(i)
    pairs = []
    for left, a in enumerate(rows):
        hits = pair_hits.get(left, {})
        evidence: dict[int, set[str]] = defaultdict(set)
        for right, hit in hits.items():
            methods = evidence[right]
            if hit["pixel"]:
                methods.add("exif_rgb_pixel_equal")
            if "dhash_distance" in hit:
                methods.add("orientation_dhash128_le4")
        byte = byte_hashes[left]
        if byte:
            for right in raw.get(byte, ()):
                if right > left:
                    evidence[right].add("member_byte_equal")
            for right in original.get(byte, ()):
                if right > left:
                    evidence[right].add("computed_to_recorded_original_byte")
        if a.original_sha256:
            for right in raw.get(a.original_sha256, ()):
                if right > left:
                    evidence[right].add("computed_to_recorded_original_byte")
            for right in original.get(a.original_sha256, ()):
                if right > left:
                    evidence[right].add("recorded_original_byte_equal")
        for name in ("source_id", "source_file"):
            if value := getattr(a, name):
                for right in sources[a.source, name, value]:
                    if right > left:
                        evidence[right].add(f"same_recorded_{name}")
        for right, methods in sorted(evidence.items()):
            # Keep same-split edges: quarantine must propagate before split locking.
            pairs.append(_pair(rows, left, right, methods, hits.get(right, {})))
    return pairs


def decision_columns(
    rows: Sequence[ImageRow], pairs: Sequence[dict[str, object]], scan_errors: set[int],
) -> list[dict[str, object]]:
    links = [(int(str(pair["left"])), int(str(pair["right"]))) for pair in pairs]
    hits = Counter(i for link in links for i in link)
    decisions = quarantine_components([asdict(row) for row in rows], links)
    result: list[dict[str, object]] = []
    for idx, row in enumerate(rows):
        flag = decisions.get(idx, {})
        conflict = bool(flag.get("label_conflict", False))
        decision = (
            "quarantine_label_conflict" if conflict else "quarantine_connected_match" if flag
            else "exclude_unverified_bytes_or_decode" if idx in scan_errors
            else "exclude_pending_rights_labels_and_capture_review"
        )
        if row.corpus == "rar" and not flag and idx not in scan_errors:
            decision = "exclude_historically_exposed_rar"
        result.append({
            "participating_pairs": hits[idx], "component": flag.get("component", ""),
            "label_conflict": str(conflict).lower(), "decision": decision,
        })
    return result


def run_hash_screen(
    rows: Sequence[ImageRow], *, reference_count: int, output: Path, root: Path,
    buffered: dict[tuple[Path, str], bytes] | None = None, input_pins: dict[str, str] | None = None,
) -> dict[str, object]:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    fingerprints: list[Fingerprint | None] = []
    byte_hashes: list[str] = []
    manifest: list[dict[str, object]] = []
    scan_errors: set[int] = set()
    with ExitStack() as resources:
        reader = ImageReader(resources, buffered)
        for i, row in enumerate(rows):
            fp = None
            byte = ""
            verification, decode, error = "unavailable", "not_run", ""
            try:
                data = reader.read(row)
                byte = hashlib.sha256(data).hexdigest()
                verification = "computed_only" if not row.expected_sha256 else "matched" if byte == row.expected_sha256 else "mismatch"
                if verification == "mismatch":
                    error = "expected_sha256_mismatch"
                else:
                    try:
                        with _decode_rgb(BytesIO(data)) as image:
                            fp = describe(image, byte)
                    except ValueError as exc:
                        decode, error = "failed", str(exc)
                    else:
                        decode = "decoded"
            except (OSError, KeyError, ValueError, tarfile.TarError) as exc:
                error = f"{type(exc).__name__}: {exc}"
            if error:
                scan_errors.add(i)
            fingerprints.append(fp)
            byte_hashes.append(byte)
            record = asdict(row)
            record["container"] = row.container.relative_to(root).as_posix() if row.container.is_relative_to(root) else row.container.as_posix()
            record.update({
                "id": i, "width": fp.width if fp else "", "height": fp.height if fp else "",
                "byte_sha256": byte, "pixel_sha256": fp.pixel_sha256 if fp else "",
                "dhash128": f"{fp.hashes[0]:032x}" if fp else "", "verify_status": verification, "decode_status": decode, "error": error,
            })
            manifest.append(record)
    pairs = hash_pairs(rows, fingerprints, byte_hashes)
    for record, columns in zip(manifest, decision_columns(rows, pairs, scan_errors), strict=True):
        record.update(columns)
    output.mkdir(parents=True)
    write_rows(output / "images.csv", manifest, IMAGE_FIELDS)
    write_rows(output / "pairs.csv", pairs, PAIR_FIELDS)
    counts: dict[str, Counter[object]] = defaultdict(Counter)
    for record in manifest:
        stats = counts[str(record["corpus"])]
        stats["rows"] += 1
        stats[str(record["verify_status"])] += 1
        stats[str(record["decode_status"])] += 1
        stats[str(record["decision"])] += 1
    summary: dict[str, object] = {
        "schema_version": 1, "status": "screened_not_cleared", "checked_utc": datetime.now(UTC).isoformat(),
        "reference_rows": reference_count, "candidate_rows": len(rows) - reference_count,
        "counts": counts, "pairs": len(pairs), "pair_label_disagreements": sum(p["label_disagreement"] == "true" for p in pairs),
        "pair_methods": Counter(m for p in pairs for m in str(p["methods"]).split("|")),
        "input_pins": input_pins or {}, "pixel_hash_convention": "EXIF/RGB; SHA256 of RGB\\0<width>x<height>\\0 + pixels",
        "orientations": [name for name, _ in ORIENTATIONS], "dhash_max_distance": DHASH_DISTANCE,
        "limitations": [
            "Hash/perceptual candidates only; no geometry in this pass. No-match is not clearance.",
            "Across reference images, same split and same or unknown label pairs are not emitted; comparisons still cover every reference row for candidate matches.",
            "Recorded original byte hashes and source identifiers are metadata evidence, not recomputed from originals unless separately present as candidate bytes.",
            "Missing and unsupported images remain excluded, and group labels are inherited hints rather than attested capture independence.",
        ],
    }
    write_summary(output / "summary.json", summary)
    return summary
