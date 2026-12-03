"""Task 2: Unlock Group A (A1/A2/A3/Q5) and selective Group B (Q1) sources for G2-Leaf v3."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
import requests
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parents[3]
THIS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_ROOT), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import screen_v3_dedup as s3d

from ai.data import CLASSES as _BASE_CLASSES
from ai.data import MAX_PIXELS
from ai.g2_leaf_audit import _paths as audit_paths
from ai.g2_leaf_audit import _rar as load_rar
from ai.g2_leaf_screen import (
    Fingerprint,
    Geometry,
    HashIndex,
    ImageReader,
    ImageRow,
    crop_evidence,
    fingerprint,
    geometry_features,
    write_rows,
)

G2_CLASSES: tuple[str, ...] = (*(cid for cid, _, _ in _BASE_CLASSES), "not_tomato_leaf")
VALID_CLASSES = frozenset(G2_CLASSES)
MANIFEST_FIELDS = (
    "path",
    "local_path",
    "sha256",
    "original_sha256",
    "class_id",
    "source",
    "domain",
    "group",
    "split_block",
    "license",
    "attribution",
    "qa_verdict",
    "split",
)
BG_POOL_FIELDS = ("path", "sha256", "original_sha256", "source", "group", "split_block")

SCRATCH_ROOT = REPO_ROOT / ".scratch/g2-leaf-v3-20261129"
RAW_DIR = SCRATCH_ROOT / "raw"
SOURCES_DIR = SCRATCH_ROOT / "sources"
MANIFESTS_DIR = SCRATCH_ROOT / "manifests"
TRIAGE_DIR = SCRATCH_ROOT / "triage_sheets"
BG_POOL_DIR = SCRATCH_ROOT / "bg_pool"

DEFAULT_SIGNOFF_JSON = THIS_DIR / "user-signoff-v3.json"
DEFAULT_V4_IMAGES = SCRATCH_ROOT / "hash_screen_v4/images.csv"
DEFAULT_V2_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v2-20261128/manifests/train-val-calib-v2.csv"
DEFAULT_OUTPUT_INDEX = MANIFESTS_DIR / "unlocked-sources-index.csv"

SCIDB_DOWNLOADS_ZIP = Path(r"C:\Users\admin\Downloads\多模态番茄病害数据集.zip")
SCIDB_TARGET_ZIP = RAW_DIR / "scidb_multimodal_2026/多模态番茄病害数据集.zip"

ATTRIBUTION_BY_SOURCE: dict[str, str] = {
    "soilclass": "Dhal et al. (2026), SoilClass Mendeley Data v1 (DOI 10.17632/6mx34nshm4.1), CC BY 4.0",
    "bapari_2025_v1": "Bapari et al. (2025), High-Resolution Tomato Leaf Dataset v1 (DOI 10.17632/74zvtzx9pr.1), CC BY 4.0",
    "fieldplant_v11": "Moupojou et al. (2023), FieldPlant v11 (Roboflow v11; IEEE Access DOI 10.1109/ACCESS.2023.3263042), CC BY 4.0",
    "wur_spidermite_v1": "Wageningen University & Research (WUR), 4TU Tomato Spider-Mite Damage v1 (UUID 2f504942-4d23-462f-a3a9-ded817017bbb), CC0-1.0",
    "sheikh_v1": "Sheikh et al. (2026), Tomato Leaf and Fruit Disease Dataset v1 (DOI 10.17632/swtt5wy2pr.1), CC BY 4.0",
    "tomato_greenhouse_burusa": "akshaykburusa, Tomato Greenhouse Dataset (GitHub akshaykburusa/tomato_greenhouse_dataset), CC BY 4.0",
    "scidb_multimodal_tomato_2026": "Chu Yichao et al. (2026), Multimodal Tomato Disease Dataset (ScienceDB DOI 10.57760/sciencedb.j00001.01797), CC BY 4.0",
    "barak_valley_tomato_2026": "AAU Jorhat Authors (2026), Paired Tomato Leaf Images and Nine-Channel Field Sensor Data (Zenodo DOI 10.5281/zenodo.23969986), CC BY 4.0",
    "ad_dataset_uae_2026": "Muhammad Shafay (2026), AD Dataset Greenhouse Tomato Leaf Disease (Figshare DOI 10.6084/m9.figshare.31145998.v2), CC BY 4.0",
    "dadlptl_2025": "Kobra Nazari (2025), DADLPTL Tomato Leaves (Zenodo DOI 10.5281/zenodo.17273189), CC BY 4.0",
    "plantseg_v7": "Wei et al. (2025), PlantSeg v7 (Zenodo DOI 10.5281/zenodo.17719108; Scientific Data 10.1038/s41597-025-06513-4), CC BY-NC 4.0 (non-commercial academic Q1)",
    "chen_tomato_disease_2025": "Zijian Chen (2025), Tomato-Disease Dataset (Zenodo DOI 10.5281/zenodo.15868289, PMC13211076), archive CC BY 4.0 (web-curated under Q1/Q2 academic scope)",
    "potato_stagewise_lb_2026": "Stage-wise Late Blight Potato Leaf Dataset (Zenodo DOI 10.5281/zenodo.22059910), CC BY 4.0",
    "eggplant_realfield_bd_2026": "Real-Field Eggplant Leaf Dataset Bangladesh (Mendeley Data DOI 10.17632/pwvpb658rm.1), CC BY 4.0",
    "slif_brinjal_2026": "SLIF-Brinjal Field Eggplant Leaf Dataset (Mendeley Data DOI 10.17632/6yg6vktrc2.1), CC BY 4.0",
    "yeesi_tanzania_2022": "YEESI Tanzania Bell Pepper Fusarium Wilt Field Dataset (Zenodo DOI 10.5281/zenodo.7893938), CC BY 4.0",
    "potato_bari_2026": "BARI Potato Leaf Disease Dataset (Mendeley Data DOI 10.17632/d5b3fzpw3g.1), CC BY 4.0",
}

GROUP_B_SOURCES = frozenset({
    "plantseg_v7",
    "chen_tomato_disease_2025",
    "agmmu_v1_extension",
    "inat_ccbync_subset",
})


@dataclass(frozen=True)
class ZipSourceSpec:
    slug: str
    url: str
    class_folders: dict[str, str]
    license_name: str
    attribution: str
    domain: str
    max_per_class: int = 16


# ---------------------------------------------------------------------------
# Core helpers: HTTP Range ZIP reader, bbox clamping, normalization, sheets
# ---------------------------------------------------------------------------


class HttpRangeFile(io.RawIOBase):
    """Seekable file-like object backed by bounded HTTP Range 206 requests with caching."""

    def __init__(self, session: requests.Session, url: str, block_size: int = 1_048_576) -> None:
        super().__init__()
        self.session = session
        self.source_url = url
        self.block_size = block_size
        r0 = session.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=30)
        if r0.status_code not in (200, 206):
            raise OSError(f"HTTP {r0.status_code} probing {url}")
        self.url = r0.url
        cr = r0.headers.get("Content-Range", "")
        if "/" in cr:
            self._size = int(cr.split("/")[-1])
        else:
            self._size = int(r0.headers.get("Content-Length", 0))
        if self._size <= 0:
            raise OSError(f"Could not determine size for {url}")
        self._etag = r0.headers.get("ETag")
        self._pos = 0
        self._cache: dict[int, bytes] = {}
        self.bytes_fetched = len(r0.content)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        base = (0, self._pos, self._size)[whence]
        nxt = base + offset
        if nxt < 0:
            raise ValueError("negative seek")
        self._pos = min(nxt, self._size)
        return self._pos

    def _fetch_range(self, start: int, end_excl: int) -> bytes:
        for attempt in range(4):
            try:
                target = self.source_url if attempt > 0 else self.url
                r = self.session.get(
                    target,
                    headers={"Range": f"bytes={start}-{end_excl - 1}", "Accept-Encoding": "identity"},
                    allow_redirects=True,
                    timeout=(15, 60),
                )
                if r.status_code in (400, 401, 403):
                    # Presigned R2/S3/GCS URLs expire quickly; re-resolve source_url.
                    r = self.session.get(
                        self.source_url,
                        headers={"Range": f"bytes={start}-{end_excl - 1}", "Accept-Encoding": "identity"},
                        allow_redirects=True,
                        timeout=(15, 60),
                    )
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (2**attempt))
                    continue
                if r.status_code != 206:
                    raise OSError(f"Expected 206, got {r.status_code} on {target}")
                self.url = r.url
                raw = r.content
                self.bytes_fetched += len(raw)
                if len(raw) != end_excl - start:
                    raise OSError(f"Short range read: {len(raw)} vs {end_excl - start}")
                return raw
            except (OSError, requests.RequestException):
                if attempt == 3:
                    raise
                time.sleep(1.5 * (2**attempt))
        raise OSError(f"Exhausted retries on {self.source_url}")

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        end = self._size if size < 0 else min(self._size, self._pos + size)
        if end - self._pos > 4 * 1024 * 1024:
            data = self._fetch_range(self._pos, end)
            self._pos = end
            return data
        out = bytearray()
        cur = self._pos
        while cur < end:
            blk = cur // self.block_size
            blk_start = blk * self.block_size
            blk_end = min(self._size, blk_start + self.block_size)
            buf = self._cache.get(blk)
            if buf is None:
                buf = self._fetch_range(blk_start, blk_end)
                if len(self._cache) > 32:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[blk] = buf
            off = cur - blk_start
            take = min(end - cur, len(buf) - off)
            out.extend(buf[off : off + take])
            cur += take
        self._pos = end
        return bytes(out)

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        n = len(data)
        buffer[:n] = data
        return n


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> None:
    """Safely overwrite a CSV strictly inside SCRATCH_ROOT using ai.g2_leaf_screen.write_rows."""
    resolved = path.resolve()
    if not resolved.is_relative_to(SCRATCH_ROOT.resolve()):
        raise ValueError(f"Refusing to overwrite CSV outside SCRATCH_ROOT: {path}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.unlink(missing_ok=True)
    dict_rows: list[dict[str, object]] = [dict(r) for r in rows]
    write_rows(resolved, dict_rows, list(fieldnames))


def clamp_bbox(
    bbox: Sequence[float],
    img_w: int,
    img_h: int,
    *,
    min_side: float = 96.0,
) -> tuple[float, float, float, float] | None:
    """Clamp bbox coordinates into [0, W] x [0, H] and enforce minimum side length."""
    x, y, w, h = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    x1 = max(0.0, min(float(img_w), x))
    y1 = max(0.0, min(float(img_h), y))
    x2 = max(0.0, min(float(img_w), x + w))
    y2 = max(0.0, min(float(img_h), y + h))
    if (x2 - x1) < min_side or (y2 - y1) < min_side:
        return None
    return (x1, y1, x2, y2)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def decode_and_normalize_bytes(
    raw_bytes: bytes,
    *,
    crop_box: tuple[int, int, int, int] | None = None,
    max_pixels: int = 16_000_000,
) -> Image.Image:
    """Decode raw bytes with EXIF transpose, optional crop, and pixel cap < MAX_PIXELS."""
    with Image.open(io.BytesIO(raw_bytes)) as im_raw:
        im = ImageOps.exif_transpose(im_raw).convert("RGB")
    if crop_box is not None:
        x1, y1, x2, y2 = crop_box
        x1 = max(0, min(im.width - 1, x1))
        y1 = max(0, min(im.height - 1, y1))
        x2 = max(x1 + 1, min(im.width, x2))
        y2 = max(y1 + 1, min(im.height, y2))
        im = im.crop((x1, y1, x2, y2))
    pixels = im.width * im.height
    if pixels > min(max_pixels, MAX_PIXELS):
        scale = (min(max_pixels, MAX_PIXELS) / float(pixels)) ** 0.5
        nw = max(1, int(im.width * scale))
        nh = max(1, int(im.height * scale))
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    return im


def save_normalized_jpeg(
    raw_bytes: bytes,
    out_path: Path,
    *,
    crop_box: tuple[int, int, int, int] | None = None,
    max_pixels: int = 16_000_000,
    quality: int = 95,
) -> tuple[str, str]:
    """Save normalized RGB JPEG atomically and return (saved_sha256, original_sha256)."""
    orig_sha = sha256_bytes(raw_bytes)
    im = decode_and_normalize_bytes(raw_bytes, crop_box=crop_box, max_pixels=max_pixels)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    payload = buf.getvalue()
    tmp = out_path.with_name(out_path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, out_path)
    return sha256_bytes(payload), orig_sha


def render_contact_sheet(
    items: Sequence[tuple[str, bytes]],
    out_path: Path,
    *,
    cols: int = 4,
    tile_size: int = 280,
    title: str = "",
) -> None:
    """Render a crisp labeled contact sheet PNG from (label, image_bytes) pairs."""
    if not items:
        return
    rows_n = (len(items) + cols - 1) // cols
    header_h = 34 if title else 8
    label_h = 28
    pad = 8
    cell_w = tile_size + pad
    cell_h = tile_size + label_h + pad
    canvas = Image.new("RGB", (cols * cell_w + pad, header_h + rows_n * cell_h + pad), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    if title:
        draw.text((10, 8), title[:140], fill=(240, 240, 240))
    for idx, (label, data) in enumerate(items):
        r, c = divmod(idx, cols)
        x0 = pad + c * cell_w
        y0 = header_h + r * cell_h
        try:
            with Image.open(io.BytesIO(data)) as im_raw:
                im = ImageOps.exif_transpose(im_raw).convert("RGB")
                dims = f"{im.width}x{im.height}"
                im.thumbnail((tile_size, tile_size), Image.Resampling.LANCZOS)
                ox = x0 + (tile_size - im.width) // 2
                oy = y0 + (tile_size - im.height) // 2
                canvas.paste(im, (ox, oy))
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            dims = f"ERR:{type(exc).__name__}"
        draw.rectangle([x0, y0 + tile_size, x0 + tile_size, y0 + tile_size + label_h - 2], fill=(38, 42, 48))
        draw.text((x0 + 4, y0 + tile_size + 4), f"{label} ({dims})"[:42], fill=(230, 235, 240))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp.png")
    canvas.save(tmp, format="PNG")
    os.replace(tmp, out_path)


def validate_signoff_gates(
    rows: Sequence[dict[str, str]],
    signoff: dict[str, Any],
) -> None:
    """Enforce Phase 0 signoff constraints and zero missing attributions."""
    if signoff.get("tlid_v2_policy") == "drop_all":
        tlid_cnt = sum(1 for r in rows if r["source"] == "tlid_v2")
        if tlid_cnt:
            raise ValueError(f"tlid_v2_policy=drop_all violated: {tlid_cnt} rows")
    if not signoff.get("sichuan_fruit_stem_neg", False):
        sic_cnt = sum(1 for r in rows if r["source"] == "sichuan")
        if sic_cnt:
            raise ValueError(f"sichuan_fruit_stem_neg=false violated: {sic_cnt} rows")
    scope = signoff.get("license_scope", "")
    if scope == "group_a_only":
        gb = [r["source"] for r in rows if r["source"] in GROUP_B_SOURCES]
        if gb:
            raise ValueError(f"group_a_only violated by Group B rows: {Counter(gb)}")
    elif scope != "group_b_academic":
        raise ValueError(f"Unsupported license_scope: {scope!r}")
    for r in rows:
        if r["class_id"] not in VALID_CLASSES:
            raise ValueError(f"Invalid class_id {r['class_id']!r} on {r['path']}")
        if not r.get("attribution", "").strip():
            raise ValueError(f"Empty attribution on {r['source']} {r['path']}")
        if r["source"] == "bapari_2025_v1" and "train" in r.get("qa_verdict", ""):
            raise ValueError("bapari_2025_v1 must never be marked train")
        if r["source"] == "wur_spidermite_v1" and r["domain"] != "greenhouse":
            raise ValueError("wur_spidermite_v1 must have domain='greenhouse'")


def build_bg_pool(
    soilclass_rows: Sequence[dict[str, str]],
    fieldplant_rows: Sequence[dict[str, str]],
    *,
    bg_pool_dir: Path,
    root: Path = REPO_ROOT,
    min_total: int = 400,
    max_side: int = 768,
    jpeg_quality: int = 88,
    max_total_bytes: int = 120 * 1024 * 1024,
) -> list[dict[str, str]]:
    """Generate downscaled train-only RGB JPEGs (max_side<=768) for bg_pool/ preserving original_sha256."""
    bg_rows: list[dict[str, str]] = []
    if bg_pool_dir.exists():
        shutil.rmtree(bg_pool_dir)
    bg_pool_dir.mkdir(parents=True, exist_ok=True)
    val_shas: set[str] = set()
    for r in [*soilclass_rows, *fieldplant_rows]:
        if "val" in r.get("qa_verdict", "") or r.get("split", "") in {"val_select", "val_calib"}:
            val_shas.add(r["sha256"])
            if r.get("original_sha256"):
                val_shas.add(r["original_sha256"])

    eligible = [
        r
        for r in [*soilclass_rows, *fieldplant_rows]
        if r["class_id"] == "not_tomato_leaf"
        and "train" in r.get("qa_verdict", "")
        and "val" not in r.get("qa_verdict", "")
        and r.get("split", "") not in {"val_select", "val_calib"}
    ]
    total_bytes = 0
    used_dsts: set[Path] = set()
    for r in eligible:
        if r["sha256"] in val_shas or (r.get("original_sha256") and r["original_sha256"] in val_shas):
            raise ValueError(f"bg_pool candidate overlaps val SHA: {r['local_path']}")
        src_p = root / r["local_path"]
        dst_p = bg_pool_dir / r["source"] / f"{src_p.stem}.jpg"
        if dst_p in used_dsts:
            dst_p = bg_pool_dir / r["source"] / f"{src_p.stem}_{len(bg_rows):04d}.jpg"
        used_dsts.add(dst_p)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src_p) as im_raw:
            im = ImageOps.exif_transpose(im_raw).convert("RGB")
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
        payload = buf.getvalue()
        derived_sha = sha256_bytes(payload)
        if derived_sha in val_shas:
            raise ValueError(f"bg_pool derived JPEG overlaps val SHA: {r['local_path']}")
        tmp = dst_p.with_name(dst_p.name + ".tmp")
        tmp.write_bytes(payload)
        os.replace(tmp, dst_p)
        total_bytes += len(payload)
        rel = dst_p.relative_to(root).as_posix()
        bg_rows.append({
            "path": rel,
            "sha256": derived_sha,
            "original_sha256": r.get("original_sha256") or r["sha256"],
            "source": r["source"],
            "group": r["group"],
            "split_block": r["split_block"],
        })
    if len(bg_rows) < min_total:
        raise ValueError(f"bg_pool count {len(bg_rows)} < required {min_total}")
    if total_bytes > max_total_bytes:
        raise ValueError(f"bg_pool total bytes {total_bytes} exceeds cap {max_total_bytes}")
    return bg_rows


# ---------------------------------------------------------------------------
# Holdout Guard: HashIndex + global SIFT/RANSAC against all holdouts
# ---------------------------------------------------------------------------


class HoldoutGuard:
    """Fast hash + SIFT/RANSAC deduplication guard against protected holdouts."""

    def __init__(
        self,
        v4_images_csv: Path = DEFAULT_V4_IMAGES,
        *,
        extra_holdout_rows: Sequence[tuple[str, Path, str]] = (),
        root: Path = REPO_ROOT,
    ) -> None:
        self.root = root
        records = s3d._read_csv(v4_images_csv)
        self.hold_recs = [
            r for r in records if r["corpus"] in s3d.PROTECTED_HOLDOUT_CORPORA and r.get("decode_status") == "decoded"
        ]
        fps: list[Fingerprint | None] = []
        self.meta: list[tuple[str, str, str, str]] = []
        self._extra_holdout_rows = list(extra_holdout_rows)
        for r in self.hold_recs:
            fps.append(s3d._fp_from_record(r))
            self.meta.append((r["corpus"], r["source"], r["source_file"] or r["member"], r["pixel_sha256"]))
        for corpus, img_path, source in self._extra_holdout_rows:
            data = img_path.read_bytes()
            fp = fingerprint(data)
            fps.append(fp)
            self.meta.append((corpus, source, img_path.as_posix(), fp.pixel_sha256))
        self.hash_index = HashIndex(fps)
        self._built_corpora: set[str] = set()
        self._geom_cache: dict[int, Geometry] = {}
        self._rar_cache: dict[tuple[Path, str], bytes] = {}
        self._flann_by_corpus: dict[str, tuple[Any, NDArray[np.int32]]] = {}

    def _safe_fingerprint_bytes(self, data: bytes) -> tuple[bytes, Fingerprint]:
        """Compute Fingerprint even for >MAX_PIXELS images by normalizing a downscaled RGB copy."""
        try:
            return data, fingerprint(data)
        except ValueError as exc:
            if "pixel_limit" not in str(exc):
                raise
            im = decode_and_normalize_bytes(data, max_pixels=16_000_000)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=95)
            norm = buf.getvalue()
            return norm, fingerprint(norm)

    def hash_match(self, data: bytes, orig_sha: str = "") -> list[dict[str, Any]]:
        _, fp = self._safe_fingerprint_bytes(data)
        hits = self.hash_index.matches(fp)
        out: list[dict[str, Any]] = []
        for h in hits:
            corpus, src, label, _ = self.meta[int(h["index"])]
            out.append({"corpus": corpus, "source": src, "label": label, "method": "hash", "hit": h})
        if orig_sha and orig_sha in self.hash_index.raw:
            for idx in self.hash_index.raw[orig_sha]:
                corpus, src, label, _ = self.meta[idx]
                out.append({"corpus": corpus, "source": src, "label": label, "method": "orig_sha", "hit": {"index": idx}})
        return out

    def _build_sift_index(
        self,
        corpora: frozenset[str] = frozenset(s3d.PROTECTED_HOLDOUT_CORPORA) | frozenset({"new_unseen_holdout"}),
    ) -> None:
        missing = corpora - self._built_corpora
        if not missing:
            return
        print(f"[sift] building holdout SIFT index for {sorted(missing)}...", flush=True)
        paths, _ = audit_paths()
        rar_path = paths["rar_candidate"]
        if rar_path.is_file() and not self._rar_cache:
            self._rar_cache = load_rar(rar_path)
        seen_pix: set[str] = set()
        rows_by_corpus: dict[str, list[tuple[int, Geometry]]] = defaultdict(list)
        with ExitStack() as stack:
            reader = ImageReader(stack, self._rar_cache)
            for idx, r in enumerate(self.hold_recs):
                corpus = r["corpus"]
                if corpus not in missing:
                    continue
                pix = r["pixel_sha256"]
                if pix in seen_pix:
                    continue
                seen_pix.add(pix)
                text = r["container"]
                container = rar_path if text == rar_path.as_posix() else s3d._resolve_local_path(text, self.root)
                row = ImageRow(
                    corpus=corpus,
                    container=container,
                    member=r["member"],
                    split=r["split"],
                    source=r["source"],
                    class_id=r["class_id"],
                    group=r["group"],
                )
                try:
                    geom = geometry_features(reader.read(row))
                    self._geom_cache[idx] = geom
                    rows_by_corpus[corpus].append((idx, geom))
                except (ValueError, OSError, cv2.error):
                    continue
        base_idx = len(self.hold_recs)
        for offset, (corpus, img_path, _) in enumerate(self._extra_holdout_rows):
            if corpus not in missing:
                continue
            try:
                geom = geometry_features(img_path.read_bytes())
                hid = base_idx + offset
                self._geom_cache[hid] = geom
                rows_by_corpus[corpus].append((hid, geom))
            except (ValueError, OSError, cv2.error):
                continue
        for corpus, items in rows_by_corpus.items():
            if not items:
                continue
            desc_list = [g.descriptors for _, g in items]
            idx_map = np.concatenate([np.full(len(g.descriptors), idx, dtype=np.int32) for idx, g in items])
            all_desc = np.vstack(desc_list).astype(np.float32)
            flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 32})
            flann.add([all_desc])
            flann.train()
            self._flann_by_corpus[corpus] = (flann, idx_map)
        self._built_corpora.update(missing)
        print(f"[sift] index ready ({len(self._geom_cache)} holdout images across {len(self._built_corpora)} corpora)", flush=True)

    def sift_match(
        self,
        data: bytes,
        *,
        corpora: frozenset[str] = frozenset(s3d.PROTECTED_HOLDOUT_CORPORA) | frozenset({"new_unseen_holdout"}),
    ) -> list[dict[str, Any]]:
        self._build_sift_index(corpora=corpora)
        norm_data, _ = self._safe_fingerprint_bytes(data)
        matches: list[dict[str, Any]] = []
        for mirror in (False, True):
            try:
                q_geom = geometry_features(norm_data, mirror=mirror)
            except (ValueError, cv2.error):
                continue
            cand_indices: set[int] = set()
            for corpus in corpora:
                entry = self._flann_by_corpus.get(corpus)
                if entry is None:
                    continue
                flann, idx_map = entry
                knn = flann.knnMatch(q_geom.descriptors, k=12)
                vote_counts: Counter[int] = Counter()
                for nbrs in knn:
                    seen_img: set[int] = set()
                    for m in nbrs:
                        hid = int(idx_map[m.trainIdx])
                        if hid not in seen_img:
                            seen_img.add(hid)
                            vote_counts[hid] += 1
                for hid, cnt in vote_counts.most_common(12):
                    if cnt >= 10:
                        cand_indices.add(hid)
            for hid in sorted(cand_indices):
                ev = crop_evidence(q_geom, self._geom_cache[hid])
                if ev is not None:
                    corpus, src, label, _ = self.meta[hid]
                    matches.append({
                        "corpus": corpus,
                        "source": src,
                        "label": label,
                        "mirror": mirror,
                        **ev,
                    })
        return matches


# ---------------------------------------------------------------------------
# Stage 1: HTTP Range & Local Triage Contact Sheets (before full downloads/moves)
# ---------------------------------------------------------------------------


def _sample_zip_via_range(
    session: requests.Session,
    spec: ZipSourceSpec,
    out_raw_dir: Path,
) -> tuple[dict[str, int], dict[str, list[tuple[str, bytes]]]]:
    """Inspect a remote ZIP central directory via HTTP Range and fetch <=16 samples/class."""
    hr = HttpRangeFile(session, spec.url)
    folder_counts: Counter[str] = Counter()
    samples_by_cls: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    with ZipFile(hr) as zf:
        by_folder: dict[str, list[str]] = defaultdict(list)
        for info in zf.infolist():
            if info.is_dir():
                continue
            suf = Path(info.filename).suffix.lower()
            if suf not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            parent = "/".join(info.filename.split("/")[:-1])
            folder_counts[parent] += 1
            for prefix, cls_id in spec.class_folders.items():
                if info.filename.startswith(prefix) or parent == prefix or parent.endswith("/" + prefix):
                    by_folder[cls_id].append(info.filename)
                    break
        for cls_id, members in sorted(by_folder.items()):
            members_sorted = sorted(members)
            step = max(1, len(members_sorted) // spec.max_per_class)
            chosen = members_sorted[::step][: spec.max_per_class]
            cls_dir = out_raw_dir / spec.slug / cls_id
            cls_dir.mkdir(parents=True, exist_ok=True)
            for idx, m in enumerate(chosen, start=1):
                raw = zf.read(m)
                fname = f"{idx:02d}_{Path(m).name}"
                (cls_dir / fname).write_bytes(raw)
                samples_by_cls[cls_id].append((f"{idx:02d}:{Path(m).stem[:18]}", raw))
    return dict(folder_counts), samples_by_cls


def _fetch_a2_triage(session: requests.Session, guard: HoldoutGuard) -> dict[str, Any]:
    """Fetch Group A2 large/original samples + API attributions + Burusa crops for visual QA."""
    a2_tiles: list[tuple[str, bytes]] = []
    a2_meta: list[dict[str, Any]] = []

    # 1. iNaturalist curated observations (large.jpg + user.name attribution)
    inat_targets = [
        ("inat_pathogens_open", 195427704, "septoria_leaf_spot", [343803521, 343803443, 343803430, 343803432]),
        ("inat_pathogens_open", 170945803, "septoria_leaf_spot", [296572290]),
        ("inat_pathogens_open", 213628660, "septoria_leaf_spot", [102099726]),
        ("inat_pathogens_open", 361296440, "septoria_leaf_spot", [659346056]),
        ("inat_pathogens_open", 389981240, "septoria_leaf_spot", [714408017]),
        ("inat_pathogens_open", 124242956, "leaf_mold", [210567161]),
        ("inat_pathogens_open", 127743983, "leaf_mold", [216896518]),
        ("inat_pathogens_open", 401344795, "early_blight", [736621616]),
        ("inat_pathogens_open", 392148779, "not_tomato_leaf", [718623087]),
        ("inat_pathogens_open", 416811644, "not_tomato_leaf", [767680785]),
        ("inat_wikimedia_open_p1p2", 301716889, "spider_mites", [543708559, 543708534]),
        ("inat_wikimedia_open_p1p2", 9560727, "spider_mites", [13048580, 13048582]),
        ("inat_wikimedia_open_p1p2", 318314684, "not_tomato_leaf", [575282935]),
    ]
    obs_ids = ",".join(str(x[1]) for x in inat_targets)
    obs_resp = session.get(f"https://api.inaturalist.org/v1/observations?id={obs_ids}&per_page=50", timeout=30).json()
    obs_by_id = {int(o["id"]): o for o in obs_resp.get("results", [])}

    for src, obs_id, cls_id, pids in inat_targets:
        obs = obs_by_id.get(obs_id, {})
        user_name = (obs.get("user") or {}).get("name") or (obs.get("user") or {}).get("login") or f"obs={obs_id}"
        photos_by_id = {int(p["id"]): p for p in obs.get("photos", [])}
        for pid in pids:
            pobj = photos_by_id.get(pid, {})
            lic = (pobj.get("license_code") or "cc0").upper()
            url = str(pobj.get("url") or "").replace("square.", "large.")
            if not url:
                url = f"https://inaturalist-open-data.s3.amazonaws.com/photos/{pid}/large.jpg"
            r = session.get(url, timeout=30)
            if r.status_code != 200 and url.endswith(".jpg"):
                r = session.get(url[:-4] + ".jpeg", timeout=30)
            r.raise_for_status()
            raw = r.content
            attr = f"(c) {user_name}, iNaturalist obs={obs_id} photo={pid}, {lic}" if lic != "CC0" else f"iNaturalist obs={obs_id} photo={pid}, CC0-1.0"
            hits = guard.hash_match(raw)
            a2_tiles.append((f"{obs_id}:{cls_id[:4]}", raw))
            a2_meta.append({"source": src, "obs_id": obs_id, "photo_id": pid, "class_id": cls_id, "attribution": attr, "hits": len(hits)})

    # 2. Wikimedia Commons A2 photos (extmetadata.Artist)
    wiki_headers = {
        "User-Agent": "TomatoAI-DatasetAudit/1.0 (https://commons.wikimedia.org; academic dataset curation)"
    }
    wiki_targets = [
        ("inat_wikimedia_open_p1p2", "File:Solanum_lycopersicum_-_spider_mite_-Clemson_University_-_USDA.jpg", "spider_mites"),
        ("wikimedia_tomato_p3p5", "File:Alternaria_solani_a1_(2).jpg", "early_blight"),
        ("wikimedia_tomato_p3p5", "File:Alternaria_solani_a1_(3).jpg", "early_blight"),
        ("wikimedia_tomato_p3p5", "File:Passalora_fulva_a1_(1).jpg", "leaf_mold"),
        ("wikimedia_tomato_p3p5", "File:Passalora_fulva_a1_(5).jpg", "leaf_mold"),
        ("wikimedia_tomato_p3p5", "File:Toomato_late_blight_leaf_curling_(5816170789).jpg", "late_blight"),
        ("wikimedia_tomato_p3p5", "File:Alternaria_solani_IMG_1661.jpg", "not_tomato_leaf"),
        ("wikimedia_tomato_p3p5", "File:Yellow_curl_leaf_disease_Pj_IMG_3162.jpg", "not_tomato_leaf"),
    ]
    for src, title, cls_id in wiki_targets:
        time.sleep(0.6)
        r_api = session.get(
            "https://commons.wikimedia.org/w/api.php",
            params={"action": "query", "titles": title, "prop": "imageinfo", "iiprop": "extmetadata|url", "format": "json"},
            headers=wiki_headers,
            timeout=30,
        )
        r_api.raise_for_status()
        pages = next(iter(r_api.json()["query"]["pages"].values()))
        ii = pages["imageinfo"][0]
        ext = ii.get("extmetadata", {})
        artist_raw = ext.get("Artist", {}).get("value", "Wikimedia Commons contributor")
        artist = re.sub(r"<[^>]+>", "", artist_raw).strip()
        lic = ext.get("LicenseShortName", {}).get("value", "CC BY-SA 4.0")
        img_raw = b""
        for attempt in range(4):
            r_img = session.get(ii["url"], headers=wiki_headers, timeout=30)
            if r_img.status_code == 200 and "image" in r_img.headers.get("Content-Type", ""):
                img_raw = r_img.content
                break
            time.sleep(1.5 * (2**attempt))
        if not img_raw:
            raise OSError(f"Wikimedia image fetch failed for {title}: {ii['url']}")
        if "Clemson" in title:
            # Crop bottom 6% banner (UGA1234228) on Clemson image
            with Image.open(io.BytesIO(img_raw)) as im_c:
                im_rgb = im_c.convert("RGB")
                cropped = im_rgb.crop((0, 0, im_rgb.width, int(im_rgb.height * 0.94)))
                b = io.BytesIO()
                cropped.save(b, format="JPEG", quality=95)
                img_disp = b.getvalue()
        else:
            img_disp = img_raw
        a2_tiles.append((f"W:{cls_id[:4]}:{title[5:16]}", img_disp))
        a2_meta.append({"source": src, "title": title, "class_id": cls_id, "attribution": f"{artist}, Wikimedia Commons ({title}), {lic}"})

    render_contact_sheet(a2_tiles, TRIAGE_DIR / "inat_a2_review.png", cols=5, tile_size=260, title="A2 iNat + Wikimedia Large Visual QA")

    # 3. Burusa greenhouse fruit-only (category 1380661889) tight square-ish crops preview
    ann_json = session.get("https://raw.githubusercontent.com/akshaykburusa/tomato_greenhouse_dataset/main/annotations.json", timeout=60).json()
    imgs_b = {im["id"]: im for im in ann_json["images"]}
    anns_b: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in ann_json["annotations"]:
        if int(a["category_id"]) == 1380661889:
            anns_b[int(a["image_id"])].append(a)
    bur_tiles: list[tuple[str, bytes]] = []
    sample_ids = sorted(anns_b.keys())[:16]
    for iid in sample_ids:
        fn = imgs_b[iid]["file_name"]
        raw = session.get(f"https://raw.githubusercontent.com/akshaykburusa/tomato_greenhouse_dataset/main/images/{fn}", timeout=30).content
        with Image.open(io.BytesIO(raw)) as im_raw:
            im = im_raw.convert("RGB")
            for a in anns_b[iid][:2]:
                cl = clamp_bbox(a["bbox"], im.width, im.height, min_side=96.0)
                if cl is None:
                    continue
                cw, ch = cl[2] - cl[0], cl[3] - cl[1]
                if not (0.65 <= (cw / ch) <= 1.55):
                    continue
                crop = im.crop((int(cl[0]), int(cl[1]), int(cl[2]), int(cl[3])))
                buf = io.BytesIO()
                crop.save(buf, format="JPEG", quality=92)
                bur_tiles.append((f"fruit:{iid}:{a['id']}", buf.getvalue()))
    render_contact_sheet(bur_tiles[:24], TRIAGE_DIR / "burusa_crops_preview.png", cols=6, tile_size=220, title="Burusa Greenhouse Fruit-Only Tight Crops")
    return {"a2_photos_checked": len(a2_meta), "burusa_crops_previewed": len(bur_tiles[:24]), "a2_meta": a2_meta}


def run_http_range_triage(guard: HoldoutGuard, *, only_chen_a2: bool = False) -> dict[str, Any]:
    """Generate all pre-commit visual QA contact sheets without moving Downloads ZIP or full A3 downloads."""
    TRIAGE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "g2-leaf-v3-triage/1.0"})
    report: dict[str, Any] = {"generated_utc": datetime.now(UTC).isoformat(), "only_chen_a2": only_chen_a2, "checks": {}}

    # 1. SciDB (READ-ONLY from Downloads ZIP — DO NOT MOVE YET!)
    scidb_map = {
        "番茄细菌性斑疹病": ("bacterial_spot", "scidb_bs.png"),
        "番茄叶霉病": ("leaf_mold", "scidb_lm.png"),
        "番茄晚疫病": ("late_blight", "scidb_lb.png"),
    }
    scidb_hits: list[dict[str, Any]] = []
    scidb_counts: dict[str, int] = {}
    with ZipFile(SCIDB_DOWNLOADS_ZIP) as zf:
        by_folder: dict[str, list[str]] = defaultdict(list)
        for info in zf.infolist():
            if info.is_dir() or "/文本描述/" not in info.filename:
                continue
            if Path(info.filename).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            parts = info.filename.split("/")
            if len(parts) >= 3 and parts[2] in scidb_map:
                by_folder[parts[2]].append(info.filename)
        for zh_cls, (en_cls, sheet_name) in scidb_map.items():
            members = sorted(by_folder[zh_cls])
            scidb_counts[en_cls] = len(members)
            step = max(1, len(members) // 16)
            sample_members = set(members[::step][:16])
            tiles: list[tuple[str, bytes]] = []
            for m in members:
                raw = zf.read(m)
                hits = guard.hash_match(raw)
                if hits:
                    scidb_hits.append({"member": m, "class_id": en_cls, "hits": hits})
                if m in sample_members:
                    tiles.append((Path(m).name, raw))
            render_contact_sheet(tiles, TRIAGE_DIR / sheet_name, cols=4, tile_size=280, title=f"SciDB {en_cls} ({len(members)} raw)")
    report["checks"]["scidb_multimodal_tomato_2026"] = {"counts": scidb_counts, "holdout_hash_hits": scidb_hits}

    # 2. Bapari blind BS vs SLS triage sheets (exclude both 343.jpg, keep 1 per 14 byte-dup groups)
    bap_root = REPO_ROOT / "infra/derived/dinov2-next-test-v1/raw-bapari/TOMATO_LEAF_DATASET"
    bap_by_sha: dict[str, Path] = {}
    for p in sorted(bap_root.rglob("*")):
        if not p.is_file() or p.name == "343.jpg":
            continue
        sha = sha256_file(p)
        if sha not in bap_by_sha:
            bap_by_sha[sha] = p
    bap_disease = [
        (sha, p)
        for sha, p in bap_by_sha.items()
        if p.parent.name in {"Bacterial_Spot", "Septoria_Leaf_Spot"}
    ]
    bap_disease.sort(key=lambda item: hashlib.sha256(f"bapari-blind-2026|{item[0]}".encode()).hexdigest())
    blind_key_rows: list[dict[str, object]] = []
    bap_tiles: list[tuple[str, bytes]] = []
    bap_zoom_tiles: list[tuple[str, bytes]] = []
    for idx, (sha, p) in enumerate(bap_disease, start=1):
        bid = f"B{idx:03d}"
        raw = p.read_bytes()
        bap_tiles.append((bid, raw))
        # Center 50% crop to inspect tiny BS specks vs clean leaves without downscale blur
        with Image.open(io.BytesIO(raw)) as im_b:
            im_rgb = ImageOps.exif_transpose(im_b).convert("RGB")
            x1, y1 = int(im_rgb.width * 0.25), int(im_rgb.height * 0.25)
            x2, y2 = int(im_rgb.width * 0.75), int(im_rgb.height * 0.75)
            zb = io.BytesIO()
            im_rgb.crop((x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))).save(zb, format="JPEG", quality=90)
            bap_zoom_tiles.append((f"{bid}z", zb.getvalue()))
        blind_key_rows.append({
            "blind_id": bid,
            "sha256": sha,
            "orig_folder": p.parent.name,
            "orig_class": "bacterial_spot" if p.parent.name == "Bacterial_Spot" else "septoria_leaf_spot",
            "rel_path": p.relative_to(REPO_ROOT).as_posix(),
        })
    _write_csv(MANIFESTS_DIR / "bapari_blind_key.csv", blind_key_rows, ("blind_id", "sha256", "orig_folder", "orig_class", "rel_path"))
    for page, start in enumerate(range(0, len(bap_tiles), 42), start=1):
        render_contact_sheet(
            bap_tiles[start : start + 42],
            TRIAGE_DIR / f"bapari_bs_sls_blind_p{page}.png",
            cols=6,
            tile_size=220,
            title=f"Bapari Blind BS+SLS Page {page} ({start+1}-{min(len(bap_tiles), start+42)})",
        )
        render_contact_sheet(
            bap_zoom_tiles[start : start + 42],
            TRIAGE_DIR / f"bapari_bs_sls_zoom_p{page}.png",
            cols=6,
            tile_size=220,
            title=f"Bapari Center-50% Zoom Page {page} ({start+1}-{min(len(bap_tiles), start+42)})",
        )
    render_contact_sheet(bap_tiles, TRIAGE_DIR / "bapari_bs_sls_blind.png", cols=12, tile_size=140, title="Bapari Blind BS+SLS All 162")
    bap_hlt = sorted(p for _, p in bap_by_sha.items() if p.parent.name in {"Healthy", "Disease_Free"})
    hlt_sample = bap_hlt[:: max(1, len(bap_hlt) // 36)][:36]
    render_contact_sheet(
        [(p.name, p.read_bytes()) for p in hlt_sample],
        TRIAGE_DIR / "bapari_healthy_sample.png",
        cols=6,
        tile_size=220,
        title=f"Bapari Healthy Sample (36/{len(bap_hlt)})",
    )
    report["checks"]["bapari_2025_v1"] = {
        "total_unique_clean": len(bap_by_sha),
        "disease_blind_count": len(bap_tiles),
        "healthy_clean_count": len(bap_hlt),
    }

    if not only_chen_a2:
        # 3. Sheikh Raw Late Blight watermark check (8 samples via Range)
        sheikh_raw_url = "https://data.mendeley.com/public-files/datasets/swtt5wy2pr/files/f4d2ef5a-8260-4502-a6ff-3d932f354512/file_downloaded"
        hr_sh = HttpRangeFile(session, sheikh_raw_url)
        with ZipFile(hr_sh) as zf:
            lb_members = sorted(n for n in zf.namelist() if n.startswith("Raw Dataset/Late Blight leaf/") and not n.endswith("/"))
            sample_lb = lb_members[:: max(1, len(lb_members) // 8)][:8]
            sh_tiles = [(Path(m).name, zf.read(m)) for m in sample_lb]
        render_contact_sheet(sh_tiles, TRIAGE_DIR / "sheikh_lb_watermark_check.png", cols=4, tile_size=320, title="Sheikh Raw Late Blight Watermark Check")
        report["checks"]["sheikh_raw_lb"] = {"members_found": len(lb_members), "bytes_fetched": hr_sh.bytes_fetched}

        # 4. Remote A3 Range checks: Barak Valley, AD Dataset UAE, DADLPTL
        a3_specs = [
            ZipSourceSpec(
                "barak_valley_tomato_2026",
                "https://zenodo.org/api/records/23969986/files/tomato_dataset_barak_valley_assam.zip/content",
                {"early_blight": "early_blight", "late_blight": "late_blight", "healthy": "healthy"},
                "CC BY 4.0",
                ATTRIBUTION_BY_SOURCE["barak_valley_tomato_2026"],
                "field",
                16,
            ),
            ZipSourceSpec(
                "ad_dataset_uae_2026",
                "https://ndownloader.figshare.com/files/61331008",
                {"AD/Bacterial Spot": "bacterial_spot", "AD/Early Blight": "early_blight", "AD/Healthy": "healthy"},
                "CC BY 4.0",
                ATTRIBUTION_BY_SOURCE["ad_dataset_uae_2026"],
                "greenhouse",
                16,
            ),
            ZipSourceSpec(
                "dadlptl_orig",
                "https://zenodo.org/api/records/17273189/files/Images%20of%20Original%20Leaves.zip/content",
                {"Images of Original Leaves": "early_blight"},
                "CC BY 4.0",
                ATTRIBUTION_BY_SOURCE["dadlptl_2025"],
                "greenhouse",
                16,
            ),
            ZipSourceSpec(
                "dadlptl_hlt",
                "https://zenodo.org/api/records/17273189/files/Images%20of%20healthy%20Leaves.zip/content",
                {"healthy leaf": "healthy"},
                "CC BY 4.0",
                ATTRIBUTION_BY_SOURCE["dadlptl_2025"],
                "greenhouse",
                16,
            ),
        ]
        sample_raw_dir = RAW_DIR / "_http_range_samples"
        for spec in a3_specs:
            print(f"[triage] sampling {spec.slug}...", flush=True)
            try:
                fc, smps = _sample_zip_via_range(session, spec, sample_raw_dir)
                a3_hits: list[dict[str, Any]] = []
                for cls_id, tiles in smps.items():
                    for lbl, raw in tiles:
                        h = guard.hash_match(raw)
                        if h:
                            a3_hits.append({"cls": cls_id, "lbl": lbl, "hits": h})
                    render_contact_sheet(tiles, TRIAGE_DIR / f"{spec.slug}_{cls_id}.png", cols=4, tile_size=280, title=f"{spec.slug} {cls_id}")
                report["checks"][spec.slug] = {"folder_counts": fc, "sampled": {k: len(v) for k, v in smps.items()}, "holdout_hits": a3_hits}
            except (OSError, ValueError, requests.RequestException, BadZipFile, KeyError) as exc:
                report["checks"][spec.slug] = {"error": f"{type(exc).__name__}: {exc}"}

        # 5. Wave-3 Solanaceae negatives (16-image Range checks)
        neg_specs = [
            ZipSourceSpec("potato_bari_2026", "https://data.mendeley.com/public-files/datasets/d5b3fzpw3g/files/3696ddd4-6e96-4682-b778-5187d088f624/file_downloaded", {"": "not_tomato_leaf"}, "CC BY 4.0", "BARI Potato", "field", 16),
            ZipSourceSpec("tfdd_tomato_fruit_2025", "https://data.mendeley.com/public-files/datasets/ktfnhjspjn/files/6021e699-ee1d-4e57-85d1-49f8c8616893/file_downloaded", {"": "not_tomato_leaf"}, "CC BY 4.0", "TFDD Fruit", "field", 16),
            ZipSourceSpec("potato_stagewise_lb_2026", "https://zenodo.org/api/records/22059910/files/Stage-wise_Late_Blight_Supporting_Data_Repository.zip/content", {"": "not_tomato_leaf"}, "CC BY 4.0", "Stage-wise Potato", "field", 16),
            ZipSourceSpec("chili_yellow_video_2026", "https://zenodo.org/api/records/23322122/files/Yellow_Leaf_3283.zip/content", {"": "not_tomato_leaf"}, "CC BY 4.0", "Chili Yellow", "field", 16),
            ZipSourceSpec("beldd_2026", "https://zenodo.org/api/records/24170299/files/Preproccessed_eggplant_dataset.zip/content", {"": "not_tomato_leaf"}, "CC BY 4.0", "BELDD", "field", 16),
            ZipSourceSpec("slif_brinjal_2026", "https://data.mendeley.com/public-files/datasets/6yg6vktrc2/files/dffbcc2f-04aa-482e-9860-646db0c35f4f/file_downloaded", {"": "not_tomato_leaf"}, "CC BY 4.0", "SLIF-Brinjal", "field", 16),
            ZipSourceSpec("eggplant_realfield_bd_2026", "https://data.mendeley.com/public-files/datasets/pwvpb658rm/files/831323b6-d1b1-42d7-b78e-12eb57aff831/file_downloaded", {"": "not_tomato_leaf"}, "CC BY 4.0", "Eggplant RealField", "field", 16),
            ZipSourceSpec("chilli_bd_8814_2025", "https://data.mendeley.com/public-files/datasets/tm3v4zmh7c/files/f2901ee9-65fa-4cdd-8f86-ef348963f71c/file_downloaded", {"": "not_tomato_leaf"}, "CC BY 4.0", "Chilli BD 8814", "field", 16),
            ZipSourceSpec("yeesi_tanzania_2022", "https://zenodo.org/api/records/7893938/files/bell_pepper_fusarium_wilt.zip/content", {"": "not_tomato_leaf"}, "CC BY 4.0", "YEESI", "field", 16),
            ZipSourceSpec("olid_i_2023_non_mite_check", "https://zenodo.org/api/records/8105154/files/ash_gourd__part_1.zip/content", {"": "not_tomato_leaf"}, "CC BY 4.0", "OLID I", "field", 12),
        ]
        for spec in neg_specs:
            try:
                hr = HttpRangeFile(session, spec.url)
                folder_counts: Counter[str] = Counter()
                candidates: list[str] = []
                with ZipFile(hr) as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        bname = Path(info.filename).name
                        if bname.startswith("._") or "__MACOSX" in info.filename:
                            continue
                        if Path(info.filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                            continue
                        low = info.filename.lower()
                        if "augment" in low or "_aug" in low or "aug_" in low:
                            continue
                        parent = "/".join(info.filename.split("/")[:-1])
                        folder_counts[parent] += 1
                        candidates.append(info.filename)
                    candidates.sort()
                    step = max(1, len(candidates) // spec.max_per_class)
                    chosen = candidates[::step][: spec.max_per_class]
                    tiles = []
                    out_d = sample_raw_dir / spec.slug
                    out_d.mkdir(parents=True, exist_ok=True)
                    for idx, m in enumerate(chosen, start=1):
                        raw = zf.read(m)
                        (out_d / f"{idx:02d}_{Path(m).name}").write_bytes(raw)
                        tiles.append((f"{idx:02d}:{Path(m).stem[:18]}", raw))
                render_contact_sheet(tiles, TRIAGE_DIR / f"wave3_neg_{spec.slug}.png", cols=4, tile_size=260, title=f"Wave3 Neg {spec.slug}")
                report["checks"][spec.slug] = {"non_aug_folder_counts": dict(folder_counts.most_common(12)), "sampled": len(tiles)}
            except (OSError, ValueError, requests.RequestException, BadZipFile, KeyError) as exc:
                report["checks"][spec.slug] = {"error": f"{type(exc).__name__}: {exc}"}
    else:
        # Hash-check already downloaded remote samples if present
        sample_raw_dir = RAW_DIR / "_http_range_samples"
        remote_hits: list[dict[str, Any]] = []
        if sample_raw_dir.is_dir():
            for p in sorted(sample_raw_dir.rglob("*")):
                if (
                    p.is_file()
                    and not p.name.startswith("._")
                    and "_._" not in p.name
                    and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
                ):
                    try:
                        hits = guard.hash_match(p.read_bytes())
                    except (OSError, ValueError, UnidentifiedImageError) as exc:
                        remote_hits.append({"path": p.relative_to(sample_raw_dir).as_posix(), "decode_error": f"{type(exc).__name__}: {exc}"})
                        continue
                    if hits:
                        remote_hits.append({"path": p.relative_to(sample_raw_dir).as_posix(), "hits": hits})
        report["checks"]["cached_http_range_samples_hash_hits"] = remote_hits

    # 6. A2 samples + Burusa preview
    print("[triage] fetching A2 open + Burusa fruit crops...", flush=True)
    report["checks"]["a2_open"] = _fetch_a2_triage(session, guard)

    # 7. Group B: PlantSeg 240 baseline audit + Chen selective SM/YLCV/LM/EB (dHash + SIFT/RANSAC vs 6 holdouts)
    ps_precheck_csv = MANIFESTS_DIR / "plantseg_240_precheck.csv"
    if only_chen_a2 and ps_precheck_csv.is_file() and (TRIAGE_DIR / "plantseg_240_audit.png").is_file():
        ps_prev = s3d._read_csv(ps_precheck_csv)
        report["checks"]["plantseg_v7_240"] = dict(Counter(r["proposed_verdict"] for r in ps_prev))
    else:
        v2_rows = s3d._read_csv(DEFAULT_V2_MANIFEST)
        ps_v2 = [r for r in v2_rows if r["source"] == "plantseg_v7"]
        ps_tiles: list[tuple[str, bytes]] = []
        ps_audit_rows: list[dict[str, object]] = []
        with ZipFile(REPO_ROOT / "infra/derived/dinov2-next-test-v1/plantseg-v7.zip") as zf:
            for idx, r in enumerate(ps_v2, start=1):
                member = r["source_file"].split("!")[-1]
                raw = zf.read(member)
                h_hits = guard.hash_match(raw, orig_sha=r.get("original_sha256", ""))
                s_hits = [] if h_hits else guard.sift_match(raw)
                is_bad_eb_url = "tomato_septoria_leaf_spot_google_0068" in member
                verdict = "drop_holdout_collision" if (h_hits or s_hits) else ("fix_or_drop_val_select_early_blight_url" if is_bad_eb_url else "keep_baseline")
                ps_audit_rows.append({
                    "idx": idx,
                    "split": r["split"],
                    "class_id": r["class_id"],
                    "member": member,
                    "sha256": r["sha256"],
                    "hash_hits": json.dumps(h_hits, ensure_ascii=False),
                    "sift_hits": json.dumps(s_hits, ensure_ascii=False),
                    "proposed_verdict": verdict,
                })
                if verdict != "keep_baseline" or idx <= 24:
                    ps_tiles.append((f"PS{idx:03d}:{r['class_id'][:4]}:{r['split'][:3]}", raw))
        _write_csv(
            ps_precheck_csv,
            ps_audit_rows,
            ("idx", "split", "class_id", "member", "sha256", "hash_hits", "sift_hits", "proposed_verdict"),
        )
        render_contact_sheet(ps_tiles[:48], TRIAGE_DIR / "plantseg_240_audit.png", cols=6, tile_size=220, title="PlantSeg 240 Audit (Collisions + Sample)")
        report["checks"]["plantseg_v7_240"] = dict(Counter(str(r["proposed_verdict"]) for r in ps_audit_rows))

    chen_intake = s3d._read_csv(REPO_ROOT / "infra/derived/dinov2-next-test-v1/chen-test-intake.csv")
    chen_target_cls = {"spider_mites", "yellow_leaf_curl", "leaf_mold", "early_blight"}
    chen_clean = [
        r for r in chen_intake
        if r["class_id"] in chen_target_cls and r["review_status"] != "quarantine_overlap"
    ]
    chen_screen_rows: list[dict[str, object]] = []
    chen_tiles_by_cls: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    with ZipFile(REPO_ROOT / "infra/derived/dinov2-next-test-v1/chen-2025-tomato-disease.zip") as zf:
        seen_stems: set[str] = set()
        for r in chen_clean:
            m = r["archive_member"]
            if Path(m).name.startswith("._"):
                continue
            stem = Path(m).name.split(".rf.")[0]
            if stem in seen_stems:
                continue
            seen_stems.add(stem)
            if len(seen_stems) % 200 == 0:
                print(f"[triage] chen SIFT checked {len(seen_stems)} unique stems...", flush=True)
            raw = zf.read(m)
            orig_sha = r.get("sha256") or sha256_bytes(raw)
            h_hits = guard.hash_match(raw, orig_sha=orig_sha)
            s_hits = [] if h_hits else guard.sift_match(raw)
            keep_cand = not h_hits and not s_hits
            chen_screen_rows.append({
                "archive_member": m,
                "stem": stem,
                "class_id": r["class_id"],
                "sha256": orig_sha,
                "hash_hits": json.dumps(h_hits, ensure_ascii=False),
                "sift_hits": json.dumps(s_hits, ensure_ascii=False),
                "sift_clean": str(keep_cand).lower(),
            })
            if keep_cand:
                chen_tiles_by_cls[r["class_id"]].append((f"{len(chen_tiles_by_cls[r['class_id']])+1:03d}:{stem[:16]}", raw))
    _write_csv(
        MANIFESTS_DIR / "chen_sift_precheck.csv",
        chen_screen_rows,
        ("archive_member", "stem", "class_id", "sha256", "hash_hits", "sift_hits", "sift_clean"),
    )
    for cls_id, tiles in chen_tiles_by_cls.items():
        short = {"spider_mites": "sm", "yellow_leaf_curl": "ylcv", "leaf_mold": "lm", "early_blight": "eb"}[cls_id]
        for p_idx, start in enumerate(range(0, min(len(tiles), 120), 40), start=1):
            suffix = "" if p_idx == 1 else f"_p{p_idx}"
            render_contact_sheet(
                tiles[start : start + 40],
                TRIAGE_DIR / f"chen_{short}{suffix}.png",
                cols=5,
                tile_size=220,
                title=f"Chen {cls_id} SIFT-clean stems ({start+1}-{min(len(tiles), start+40)}/{len(tiles)})",
            )
    report["checks"]["chen_tomato_disease_2025"] = {
        "unique_stems_checked": len(chen_screen_rows),
        "sift_clean_by_class": {k: len(v) for k, v in chen_tiles_by_cls.items()},
    }

    (MANIFESTS_DIR / "http-range-triage-summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


# ---------------------------------------------------------------------------
# Stage 1B: Extra Visual QA Sheets & FieldPlant Unused Clean Extraction
# ---------------------------------------------------------------------------


def _cluster_fieldplant_split_blocks(
    items: Sequence[tuple[str, str, Fingerprint]],
    *,
    max_hamming: int = 12,
) -> dict[str, str]:
    """Cluster FieldPlant records into split_blocks by (capture_date, dhash <= max_hamming)."""
    by_date: dict[str, list[tuple[str, Fingerprint]]] = defaultdict(list)
    for rec_id, date_tag, fp in items:
        by_date[date_tag].append((rec_id, fp))
    out: dict[str, str] = {}
    for date_tag, entries in sorted(by_date.items()):
        n = len(entries)
        parent = list(range(n))

        def find(x: int, p: list[int] = parent) -> int:
            while p[x] != x:
                p[x] = p[p[x]]
                x = p[x]
            return x

        for i in range(n):
            hi = entries[i][1].hashes[0]
            for j in range(i + 1, n):
                if min((hi ^ hj).bit_count() for hj in entries[j][1].hashes) <= max_hamming:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[max(ri, rj)] = min(ri, rj)
        root_to_cid: dict[int, int] = {}
        for idx, (rec_id, _) in enumerate(entries):
            root = find(idx)
            cid = root_to_cid.setdefault(root, len(root_to_cid) + 1)
            out[rec_id] = f"fpv3:{date_tag}:c{cid:04d}"
    return out


def run_extra_triage_sheets() -> dict[str, Any]:
    """Render Bapari Disease_Free, Chen non-PlantVillage EB, and Burusa all-image fruit sheets."""
    TRIAGE_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "g2-leaf-v3-triage/1.0"})

    # 1. Bapari Disease_Free sample (36/274)
    bap_root = REPO_ROOT / "infra/derived/dinov2-next-test-v1/raw-bapari/TOMATO_LEAF_DATASET/Disease_Free"
    bap_by_sha: dict[str, Path] = {}
    for p in sorted(bap_root.rglob("*")):
        if p.is_file():
            sha = sha256_file(p)
            bap_by_sha.setdefault(sha, p)
    bap_hlt = sorted(bap_by_sha.values())
    hlt_sample = bap_hlt[:: max(1, len(bap_hlt) // 36)][:36]
    render_contact_sheet(
        [(p.name, p.read_bytes()) for p in hlt_sample],
        TRIAGE_DIR / "bapari_healthy_sample.png",
        cols=6,
        tile_size=220,
        title=f"Bapari Disease_Free Sample (36/{len(bap_hlt)})",
    )

    # 2. Chen non-PlantVillage SIFT-clean Early Blight stems
    chen_pre = s3d._read_csv(MANIFESTS_DIR / "chen_sift_precheck.csv")
    non_pv_eb = [
        r for r in chen_pre
        if r["class_id"] == "early_blight"
        and r["sift_clean"] == "true"
        and not r["stem"].startswith("Early-Blight-")
    ]
    eb_tiles: list[tuple[str, bytes]] = []
    with ZipFile(REPO_ROOT / "infra/derived/dinov2-next-test-v1/chen-2025-tomato-disease.zip") as zf:
        for idx, r in enumerate(non_pv_eb, start=1):
            eb_tiles.append((f"{idx:03d}:{r['stem'][:16]}", zf.read(r["archive_member"])))
    for p_idx, start in enumerate(range(0, len(eb_tiles), 40), start=1):
        suf = "" if p_idx == 1 else f"_p{p_idx}"
        render_contact_sheet(
            eb_tiles[start : start + 40],
            TRIAGE_DIR / f"chen_eb_non_pv{suf}.png",
            cols=5,
            tile_size=220,
            title=f"Chen EB Non-PlantVillage SIFT-Clean ({start+1}-{min(len(eb_tiles), start+40)}/{len(eb_tiles)})",
        )

    # 3. Burusa fruit-only (1380661889) tight square-ish >=96px crops across all 756 images (target 36 preview tiles)
    ann_json = session.get("https://raw.githubusercontent.com/akshaykburusa/tomato_greenhouse_dataset/main/annotations.json", timeout=60).json()
    imgs_b = {im["id"]: im for im in ann_json["images"]}
    anns_b: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in ann_json["annotations"]:
        if int(a["category_id"]) == 1380661889:
            _, _, bw, bh = a["bbox"]
            if min(bw, bh) >= 100.0 and 0.65 <= (bw / max(1.0, bh)) <= 1.55:
                anns_b[int(a["image_id"])].append(a)
    bur_tiles: list[tuple[str, bytes]] = []
    cand_iids = sorted(anns_b.keys())
    step = max(1, len(cand_iids) // 36)
    for iid in cand_iids[::step]:
        fn = imgs_b[iid]["file_name"]
        raw = session.get(f"https://raw.githubusercontent.com/akshaykburusa/tomato_greenhouse_dataset/main/images/{fn}", timeout=30).content
        with Image.open(io.BytesIO(raw)) as im_raw:
            im = im_raw.convert("RGB")
            best = max(anns_b[iid], key=lambda a: min(a["bbox"][2], a["bbox"][3]))
            cl = clamp_bbox(best["bbox"], im.width, im.height, min_side=100.0)
            if cl is None:
                continue
            crop = im.crop((int(cl[0]), int(cl[1]), int(cl[2]), int(cl[3])))
            buf = io.BytesIO()
            crop.save(buf, format="JPEG", quality=92)
            bur_tiles.append((f"fruit:{iid}:{best['id']}", buf.getvalue()))
        if len(bur_tiles) >= 36:
            break
    render_contact_sheet(bur_tiles, TRIAGE_DIR / "burusa_fruit_all_preview.png", cols=6, tile_size=220, title=f"Burusa Fruit Tight >=100px ({len(cand_iids)} eligible imgs)")
    out = {
        "bapari_disease_free": len(bap_hlt),
        "chen_non_pv_eb_count": len(eb_tiles),
        "burusa_fruit_eligible_imgs": len(cand_iids),
        "burusa_previewed": len(bur_tiles),
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def run_fieldplant_triage(guard: HoldoutGuard) -> dict[str, Any]:
    """Stream unused clean FieldPlant v11 images via Kaggle Range, save >=96px crops, and render sheets."""
    TRIAGE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    sm = json.loads((REPO_ROOT / "infra/derived/yolo26s-fieldplant-source-audit-v1/source-manifest.json").read_text(encoding="utf-8"))
    cr = json.loads((REPO_ROOT / "infra/derived/yolo26s-fieldplant-source-audit-v1/conflict-resolution.json").read_text(encoding="utf-8"))
    v2_rows = s3d._read_csv(DEFAULT_V2_MANIFEST)
    used_members = {r["source_file"].split("!")[-1].split("#")[0] for r in v2_rows if "fieldplant" in r["source"]}

    rec_status: dict[str, str] = {}
    for g in cr["groups"].values():
        for rid, st in g["records"].items():
            rec_status[str(rid)] = str(st)

    # Tomato Brown Spots is an unspeciated Cameroon catch-all (mixes BS/SLS/EB/Cercospora/abiotic);
    # never bulk-map it to early_blight without per-crop morphological verification.
    label_map = {
        "Tomato blight leaf": "late_blight",
        "Tomato leaf yellow virus": "yellow_leaf_curl",
        "Tomato healthy": "healthy",
    }
    selected: list[tuple[dict[str, Any], list[tuple[int, str, tuple[float, float, float, float]]]]] = []
    for rec in sm["records"]:
        rid = str(rec["id"])
        if rec_status.get(rid) not in {"disease_visual_review_candidate", "negative_visual_review_candidate"}:
            continue
        if rec.get("direct_exclusion_reasons") or rec.get("group_exclusion_reasons"):
            continue
        if rec["archive_member"] in used_members or rid == "fieldplant-17":
            continue
        img_w = int(rec["image"]["width"])
        img_h = int(rec["image"]["height"])
        valid_anns: list[tuple[int, str, tuple[float, float, float, float]]] = []
        for ann in rec["annotations"]:
            cls_id = label_map.get(str(ann["source_label"]))
            if cls_id is None:
                continue
            cl = clamp_bbox(ann["bbox"], img_w, img_h, min_side=96.0)
            if cl is not None:
                valid_anns.append((int(ann["id"]), cls_id, cl))
        if valid_anns:
            selected.append((rec, valid_anns))

    selected.sort(key=lambda item: int(item[0]["zip_entry"]["local_record_start"]))
    print(f"[fieldplant] streaming {len(selected)} clean unused records via Kaggle Range...", flush=True)

    kaggle_url = str(sm["archive"]["url"])
    session = requests.Session()
    session.headers.update({"User-Agent": "g2-leaf-v3-fieldplant/1.0"})
    hr = HttpRangeFile(session, kaggle_url, block_size=1_048_576)

    fp_dir = SOURCES_DIR / "fieldplant_v11_unused"
    cand_rows: list[dict[str, object]] = []
    cluster_inputs: list[tuple[str, str, Fingerprint]] = []
    hits_found: list[dict[str, Any]] = []

    with ZipFile(hr) as zf:
        for idx, (rec, valid_anns) in enumerate(selected, start=1):
            if idx % 100 == 0 or idx == len(selected):
                print(f"[fieldplant] processed {idx}/{len(selected)} images ({hr.bytes_fetched / 1048576:.1f} MiB)...", flush=True)
            rid = str(rec["id"])
            img_id = int(rec["image"]["id"])
            member = str(rec["archive_member"])
            date_tag = str(rec["image"].get("date_captured") or "")[:10] or "unknown"
            raw = zf.read(member)
            orig_sha = sha256_bytes(raw)
            _, full_fp = guard._safe_fingerprint_bytes(raw)
            cluster_inputs.append((rid, date_tag, full_fp))

            full_hits = guard.hash_match(raw, orig_sha=orig_sha)
            if full_hits:
                hits_found.append({"record_id": rid, "scope": "full_image", "hits": full_hits})

            with Image.open(io.BytesIO(raw)) as im_raw:
                exp_wh = (int(rec["image"]["width"]), int(rec["image"]["height"]))
                im_rgb = (im_raw if im_raw.size == exp_wh else ImageOps.exif_transpose(im_raw)).convert("RGB")
                for ann_id, cls_id, (x1, y1, x2, y2) in valid_anns:
                    crop_im = im_rgb.crop((int(x1), int(y1), int(x2), int(y2)))
                    buf = io.BytesIO()
                    crop_im.save(buf, format="JPEG", quality=95)
                    crop_bytes = buf.getvalue()
                    crop_hits = guard.hash_match(crop_bytes)
                    if crop_hits:
                        hits_found.append({"record_id": rid, "ann_id": ann_id, "scope": "crop", "hits": crop_hits})
                    out_p = fp_dir / cls_id / f"fp_{img_id}_{ann_id}.jpg"
                    saved_sha, _ = save_normalized_jpeg(crop_bytes, out_p)
                    cand_rows.append({
                        "record_id": rid,
                        "image_id": img_id,
                        "ann_id": ann_id,
                        "archive_member": member,
                        "date_captured": date_tag,
                        "class_id": cls_id,
                        "local_path": out_p.relative_to(REPO_ROOT).as_posix(),
                        "sha256": saved_sha,
                        "original_sha256": orig_sha,
                        "width": crop_im.width,
                        "height": crop_im.height,
                        "holdout_hit": str(bool(full_hits or crop_hits)).lower(),
                        "split_block": "",
                    })

    split_blocks = _cluster_fieldplant_split_blocks(cluster_inputs, max_hamming=12)
    by_cls_tiles: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    for row in cand_rows:
        rid = str(row["record_id"])
        row["split_block"] = split_blocks[rid]
        p = REPO_ROOT / str(row["local_path"])
        cls_id = str(row["class_id"])
        by_cls_tiles[cls_id].append((f"{p.stem}:{split_blocks[rid][-5:]}", p.read_bytes()))

    _write_csv(
        MANIFESTS_DIR / "fieldplant_unused_candidates.csv",
        cand_rows,
        ("record_id", "image_id", "ann_id", "archive_member", "date_captured", "class_id", "local_path", "sha256", "original_sha256", "width", "height", "holdout_hit", "split_block"),
    )

    short_map = {"early_blight": "eb", "late_blight": "lb", "yellow_leaf_curl": "ylcv", "healthy": "hlt"}
    for cls_id, tiles in sorted(by_cls_tiles.items()):
        short = short_map[cls_id]
        step = max(1, len(tiles) // 120) if len(tiles) > 120 else 1
        shown = tiles[::step][:120]
        for p_idx, start in enumerate(range(0, len(shown), 40), start=1):
            suf = "" if p_idx == 1 else f"_p{p_idx}"
            render_contact_sheet(
                shown[start : start + 40],
                TRIAGE_DIR / f"fieldplant_{short}{suf}.png",
                cols=5,
                tile_size=220,
                title=f"FieldPlant v11 Unused {cls_id} ({start+1}-{min(len(shown), start+40)}/{len(tiles)} boxes)",
            )

    summary = {
        "selected_records": len(selected),
        "crops_extracted": len(cand_rows),
        "crops_by_class": dict(Counter(str(r["class_id"]) for r in cand_rows)),
        "unique_split_blocks": len(set(split_blocks.values())),
        "holdout_hits": hits_found,
        "bytes_fetched_mib": round(hr.bytes_fetched / 1048576, 2),
    }
    (MANIFESTS_DIR / "fieldplant-triage-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 2: Full Build & Unlock (--build-all)
# ---------------------------------------------------------------------------


def _make_row(
    *,
    rel_path: str,
    sha256: str,
    original_sha256: str,
    class_id: str,
    source: str,
    domain: str,
    group: str,
    split_block: str,
    license_name: str,
    attribution: str,
    qa_verdict: str,
    split: str,
) -> dict[str, str]:
    return {
        "path": rel_path,
        "local_path": rel_path,
        "sha256": sha256,
        "original_sha256": original_sha256,
        "class_id": class_id,
        "source": source,
        "domain": domain,
        "group": group,
        "split_block": split_block,
        "license": license_name,
        "attribution": attribution,
        "qa_verdict": qa_verdict,
        "split": split,
    }


def _download_zip(session: requests.Session, url: str, dest: Path) -> Path:
    """Download a ZIP to dest atomically if not already valid on disk."""
    if dest.is_file() and dest.stat().st_size > 0:
        try:
            with ZipFile(dest) as zf:
                if zf.infolist():
                    return dest
        except BadZipFile:
            dest.unlink(missing_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(4):
        try:
            with session.get(url, stream=True, allow_redirects=True, timeout=(20, 120)) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            with ZipFile(tmp) as zf:
                if not zf.infolist():
                    raise BadZipFile(f"Empty zip from {url}")
            tmp.replace(dest)
            return dest
        except (OSError, requests.RequestException, BadZipFile):
            tmp.unlink(missing_ok=True)
            if attempt == 3:
                raise
            time.sleep(2.0 * (2**attempt))
    return dest


def _resolve_live_attribution(session: requests.Session, slug: str, fallback: str) -> str:
    """Enrich Wave-3 attribution from Zenodo/Mendeley JSON API when reachable."""
    zenodo_ids = {"potato_stagewise_lb_2026": "22059910", "yeesi_tanzania_2022": "7893938"}
    mendeley_ids = {"eggplant_realfield_bd_2026": "pwvpb658rm", "slif_brinjal_2026": "6yg6vktrc2", "potato_bari_2026": "d5b3fzpw3g"}
    try:
        if slug in zenodo_ids:
            zid = zenodo_ids[slug]
            data = session.get(f"https://zenodo.org/api/records/{zid}", timeout=20).json()
            md = data.get("metadata", {})
            creators = [c.get("name", "") for c in md.get("creators", []) if c.get("name")]
            lead = f"{creators[0]} et al." if len(creators) > 1 else (creators[0] if creators else "Zenodo Contributors")
            title = str(md.get("title") or slug).strip()
            pub = str(md.get("publication_date") or "2026")[:4]
            lic = str((md.get("license") or {}).get("id") or "CC-BY-4.0").upper()
            return f"{lead} ({pub}), {title} (Zenodo DOI 10.5281/zenodo.{zid}), {lic}"
        if slug in mendeley_ids:
            mid = mendeley_ids[slug]
            data = session.get(f"https://data.mendeley.com/api/datasets/{mid}", timeout=20).json()
            contribs = [f"{c.get('first_name', '')} {c.get('last_name', '')}".strip() for c in data.get("contributors", [])]
            contribs = [c for c in contribs if c]
            lead = f"{contribs[0]} et al." if len(contribs) > 1 else (contribs[0] if contribs else "Mendeley Contributors")
            name = str(data.get("name") or slug).strip()
            ver = int(data.get("version") or 1)
            return f"{lead}, {name} v{ver} (Mendeley Data DOI 10.17632/{mid}.{ver}), CC BY 4.0"
    except (OSError, ValueError, KeyError, requests.RequestException):
        pass
    return fallback


def _safe_stem(name: str, idx: int) -> str:
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem).strip("._-") or "img"
    return f"{idx:04d}_{clean[:48]}"


def _extract_ad_dataset_uae(session: requests.Session, base_guard: HoldoutGuard) -> list[dict[str, str]]:
    """Unlock AD Dataset UAE (new_unseen_holdout ONLY; 0 rows in train/val)."""
    zip_p = _download_zip(session, "https://ndownloader.figshare.com/files/61331008", RAW_DIR / "ad_dataset_uae_2026/AD_Dataset.zip")
    class_map = {"AD/Bacterial Spot": "bacterial_spot", "AD/Early Blight": "early_blight", "AD/Healthy": "healthy"}
    rows: list[dict[str, str]] = []
    seen_pix: set[str] = set()
    with ZipFile(zip_p) as zf:
        members = sorted(
            i.filename
            for i in zf.infolist()
            if not i.is_dir() and Path(i.filename).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        )
        for idx, m in enumerate(members, start=1):
            parent = "/".join(m.split("/")[:-1])
            cls_id = next((c for p, c in class_map.items() if parent == p or parent.endswith("/" + p)), None)
            if cls_id is None:
                continue
            raw = zf.read(m)
            if base_guard.hash_match(raw):
                continue
            norm_b, fp = base_guard._safe_fingerprint_bytes(raw)
            if fp.pixel_sha256 in seen_pix:
                continue
            seen_pix.add(fp.pixel_sha256)
            out_p = SOURCES_DIR / "ad_dataset_uae_2026" / cls_id / f"{_safe_stem(m, idx)}.jpg"
            saved_sha, _ = save_normalized_jpeg(norm_b, out_p)
            rows.append(
                _make_row(
                    rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                    sha256=saved_sha,
                    original_sha256=sha256_bytes(raw),
                    class_id=cls_id,
                    source="ad_dataset_uae_2026",
                    domain="greenhouse",
                    group="ad_uae:greenhouse_holdout",
                    split_block="ad_uae:greenhouse_holdout",
                    license_name="CC BY 4.0",
                    attribution=ATTRIBUTION_BY_SOURCE["ad_dataset_uae_2026"],
                    qa_verdict="admit_new_unseen_holdout",
                    split="new_unseen_holdout",
                )
            )
    print(f"[build] ad_dataset_uae_2026: {len(rows)} new_unseen_holdout rows", flush=True)
    return rows


def _extract_scidb_and_move(guard: HoldoutGuard) -> list[dict[str, str]]:
    """Verify SciDB vs all holdouts (incl. new_unseen_holdout), extract 313 rows, and move Downloads ZIP."""
    src_zip = SCIDB_DOWNLOADS_ZIP if SCIDB_DOWNLOADS_ZIP.is_file() else SCIDB_TARGET_ZIP
    if not src_zip.is_file():
        raise FileNotFoundError(f"SciDB ZIP missing at both {SCIDB_DOWNLOADS_ZIP} and {SCIDB_TARGET_ZIP}")
    zh_map = {"番茄细菌性斑疹病": "bacterial_spot", "番茄叶霉病": "leaf_mold", "番茄晚疫病": "late_blight"}
    rows: list[dict[str, str]] = []
    seen_pix: set[str] = set()
    with ZipFile(src_zip) as zf:
        members = sorted(
            i.filename
            for i in zf.infolist()
            if not i.is_dir() and "/文本描述/" in i.filename and Path(i.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        for idx, m in enumerate(members, start=1):
            parts = m.split("/")
            cls_id = zh_map.get(parts[2]) if len(parts) >= 3 else None
            if cls_id is None:
                continue
            raw = zf.read(m)
            if guard.hash_match(raw) or guard.sift_match(raw, corpora=frozenset({"new_unseen_holdout"})):
                continue
            norm_b, fp = guard._safe_fingerprint_bytes(raw)
            if fp.pixel_sha256 in seen_pix:
                continue
            seen_pix.add(fp.pixel_sha256)
            out_p = SOURCES_DIR / "scidb_multimodal_tomato_2026" / cls_id / f"{_safe_stem(m, idx)}.jpg"
            saved_sha, _ = save_normalized_jpeg(norm_b, out_p)
            rows.append(
                _make_row(
                    rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                    sha256=saved_sha,
                    original_sha256=sha256_bytes(raw),
                    class_id=cls_id,
                    source="scidb_multimodal_tomato_2026",
                    domain="greenhouse",
                    group="scidb:greenhouse_cohort",
                    split_block="scidb:greenhouse_cohort",
                    license_name="CC BY 4.0",
                    attribution=ATTRIBUTION_BY_SOURCE["scidb_multimodal_tomato_2026"],
                    qa_verdict="admit_train_greenhouse",
                    split="train",
                )
            )
    if SCIDB_DOWNLOADS_ZIP.is_file() and len(rows) >= 300:
        expected_sha = sha256_file(SCIDB_DOWNLOADS_ZIP)
        SCIDB_TARGET_ZIP.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(SCIDB_DOWNLOADS_ZIP), str(SCIDB_TARGET_ZIP))
        if sha256_file(SCIDB_TARGET_ZIP) != expected_sha:
            raise OSError("SciDB ZIP SHA256 mismatch after move!")
    print(f"[build] scidb_multimodal_tomato_2026: {len(rows)} rows (moved={SCIDB_TARGET_ZIP.is_file()})", flush=True)
    return rows


def _extract_sheikh_raw_lb(session: requests.Session, guard: HoldoutGuard) -> list[dict[str, str]]:
    """Stream Sheikh Raw Late Blight PNGs via Range, drop any rar/holdout collisions, and normalize."""
    url = "https://data.mendeley.com/public-files/datasets/swtt5wy2pr/files/f4d2ef5a-8260-4502-a6ff-3d932f354512/file_downloaded"
    raw_dir = RAW_DIR / "sheikh_raw_lb"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    seen_pix: set[str] = set()
    existing = sorted(raw_dir.glob("*.png"))
    if len(existing) < 500:
        hr = HttpRangeFile(session, url, block_size=1_048_576)
        with ZipFile(hr) as zf:
            members = sorted(n for n in zf.namelist() if n.startswith("Raw Dataset/Late Blight leaf/") and not n.endswith("/"))
            for idx, m in enumerate(members, start=1):
                if idx % 100 == 0 or idx == len(members):
                    print(f"[build] sheikh_raw_lb streamed {idx}/{len(members)}...", flush=True)
                target = raw_dir / Path(m).name
                if not target.is_file():
                    target.write_bytes(zf.read(m))
        existing = sorted(raw_dir.glob("*.png"))

    for idx, p in enumerate(existing, start=1):
        raw = p.read_bytes()
        orig_sha = sha256_bytes(raw)
        if guard.hash_match(raw, orig_sha=orig_sha):
            continue
        norm_b, fp = guard._safe_fingerprint_bytes(raw)
        if fp.pixel_sha256 in seen_pix:
            continue
        seen_pix.add(fp.pixel_sha256)
        out_p = SOURCES_DIR / "sheikh_v1_raw_lb" / "late_blight" / f"{p.stem}.jpg"
        saved_sha, _ = save_normalized_jpeg(norm_b, out_p)
        rows.append(
            _make_row(
                rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                sha256=saved_sha,
                original_sha256=orig_sha,
                class_id="late_blight",
                source="sheikh_v1",
                domain="lab",
                group="sheikh:raw_lb",
                split_block="sheikh:raw_lb",
                license_name="CC BY 4.0",
                attribution=ATTRIBUTION_BY_SOURCE["sheikh_v1"],
                qa_verdict="admit_train_lab_detached",
                split="train",
            )
        )
    print(f"[build] sheikh_v1 raw LB: {len(rows)} rows", flush=True)
    return rows


def _extract_barak_valley(session: requests.Session, guard: HoldoutGuard) -> list[dict[str, str]]:
    """Download Barak Valley Assam field dataset and admit EB/LB/Healthy (skip leaf_miner)."""
    zip_p = _download_zip(
        session,
        "https://zenodo.org/api/records/23969986/files/tomato_dataset_barak_valley_assam.zip/content",
        RAW_DIR / "barak_valley_tomato_2026/tomato_dataset_barak_valley_assam.zip",
    )
    folder_map = {"early_blight": "early_blight", "late_blight": "late_blight", "healthy": "healthy"}
    rows: list[dict[str, str]] = []
    seen_pix: set[str] = set()
    with ZipFile(zip_p) as zf:
        members = sorted(
            i.filename
            for i in zf.infolist()
            if not i.is_dir() and not Path(i.filename).name.startswith("._") and Path(i.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        for idx, m in enumerate(members, start=1):
            parent = Path(m).parent.name.lower()
            cls_id = folder_map.get(parent)
            if cls_id is None:
                continue
            raw = zf.read(m)
            if guard.hash_match(raw):
                continue
            norm_b, fp = guard._safe_fingerprint_bytes(raw)
            if fp.pixel_sha256 in seen_pix:
                continue
            seen_pix.add(fp.pixel_sha256)
            stem = Path(m).stem
            match = re.match(r"^([A-Za-z]+(?:_field)?_\d+)", stem)
            sb = f"barak:{match.group(1)}" if match else f"barak:{stem.split('_')[0]}"
            out_p = SOURCES_DIR / "barak_valley_tomato_2026" / cls_id / f"{_safe_stem(m, idx)}.jpg"
            saved_sha, _ = save_normalized_jpeg(norm_b, out_p)
            rows.append(
                _make_row(
                    rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                    sha256=saved_sha,
                    original_sha256=sha256_bytes(raw),
                    class_id=cls_id,
                    source="barak_valley_tomato_2026",
                    domain="field",
                    group=sb,
                    split_block=sb,
                    license_name="CC BY 4.0",
                    attribution=ATTRIBUTION_BY_SOURCE["barak_valley_tomato_2026"],
                    qa_verdict="admit_nonlab_field",
                    split="candidate",
                )
            )
    print(f"[build] barak_valley_tomato_2026: {len(rows)} rows", flush=True)
    return rows


def _extract_local_a1_and_group_b(
    guard: HoldoutGuard,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Unlock local Group A1 (soilclass, fieldplant v2+unused, bapari, wur) and Group B (plantseg, chen)."""
    v2_rows = s3d._read_csv(DEFAULT_V2_MANIFEST)

    # 1. SoilClass (463 v2 rows from soilclass-v1.zip)
    soil_rows: list[dict[str, str]] = []
    with ZipFile(REPO_ROOT / "infra/derived/dinov3-field-v1/raw/soilclass-v1.zip") as zf:
        for idx, r in enumerate([x for x in v2_rows if x["source"] == "soilclass"], start=1):
            member = r["source_file"].split("!")[-1]
            raw = zf.read(member)
            if guard.hash_match(raw, orig_sha=r.get("original_sha256", "")):
                continue
            sp = r["split"]
            out_p = SOURCES_DIR / "soilclass" / sp / f"{_safe_stem(member, idx)}.jpg"
            saved_sha, orig_sha = save_normalized_jpeg(raw, out_p)
            verdict = "admit_train_bg_pool_eligible" if sp == "train" else "admit_val_only_exclude_bg_pool"
            soil_rows.append(
                _make_row(
                    rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                    sha256=saved_sha,
                    original_sha256=orig_sha,
                    class_id=r["class_id"],
                    source="soilclass",
                    domain="soil_capture",
                    group=r["group"],
                    split_block=r["split_block"],
                    license_name="CC BY 4.0",
                    attribution=ATTRIBUTION_BY_SOURCE["soilclass"],
                    qa_verdict=verdict,
                    split=sp,
                )
            )

    # 2. FieldPlant v2 (523) + unused clean (1665 from triage_decisions_fieldplant.csv)
    fp_rows: list[dict[str, str]] = []
    for idx, r in enumerate([x for x in v2_rows if x["source"] == "fieldplant_v11"], start=1):
        src_p = REPO_ROOT / r["local_path"]
        raw = src_p.read_bytes()
        if guard.hash_match(raw, orig_sha=r.get("original_sha256", "")):
            continue
        sp = r["split"]
        cls_id = r["class_id"]
        out_p = SOURCES_DIR / "fieldplant_v11_v2" / sp / cls_id / src_p.name
        saved_sha, orig_sha = save_normalized_jpeg(raw, out_p)
        if sp == "train" and cls_id == "not_tomato_leaf":
            verdict = "admit_train_bg_pool_eligible"
        elif sp in {"val_select", "val_calib"}:
            verdict = "admit_val_only"
        else:
            verdict = "admit_train_field_v2"
        fp_rows.append(
            _make_row(
                rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                sha256=saved_sha,
                original_sha256=r.get("original_sha256") or orig_sha,
                class_id=cls_id,
                source="fieldplant_v11",
                domain="field",
                group=r["group"],
                split_block=r["split_block"],
                license_name="CC BY 4.0",
                attribution=ATTRIBUTION_BY_SOURCE["fieldplant_v11"],
                qa_verdict=verdict,
                split=sp,
            )
        )
    fp_dec = s3d._read_csv(MANIFESTS_DIR / "triage_decisions_fieldplant.csv")
    for r in fp_dec:
        if r["keep"] != "true":
            continue
        if r["class_id"] == "early_blight" and not r.get("qa_verdict", "").startswith("admit_morphologically_verified_"):
            raise ValueError(f"Refusing unverified FieldPlant Tomato Brown Spots early_blight row: {r['local_path']}")
        p = REPO_ROOT / r["local_path"]
        raw = p.read_bytes()
        if guard.hash_match(raw, orig_sha=r.get("original_sha256", "")):
            continue
        fp_rows.append(
            _make_row(
                rel_path=r["local_path"],
                sha256=r["sha256"],
                original_sha256=r["original_sha256"],
                class_id=r["class_id"],
                source="fieldplant_v11",
                domain="field",
                group=r["split_block"],
                split_block=r["split_block"],
                license_name="CC BY 4.0",
                attribution=ATTRIBUTION_BY_SOURCE["fieldplant_v11"],
                qa_verdict=r.get("qa_verdict") or "admit_train_field_unused",
                split="train",
            )
        )

    # 3. Bapari (triage_decisions_bapari.csv, val_select_or_calib only)
    bap_rows: list[dict[str, str]] = []
    bap_out_root = SOURCES_DIR / "bapari_2025_v1"
    if bap_out_root.exists():
        shutil.rmtree(bap_out_root)
    bap_dec = s3d._read_csv(MANIFESTS_DIR / "triage_decisions_bapari.csv")
    for r in bap_dec:
        if r["keep"] != "true":
            continue
        src_p = REPO_ROOT / r["rel_path"]
        raw = src_p.read_bytes()
        orig_sha = sha256_bytes(raw)
        if guard.hash_match(raw, orig_sha=orig_sha):
            continue
        v_cls = r["verified_class"]
        out_p = SOURCES_DIR / "bapari_2025_v1" / v_cls / f"{r['blind_id']}.jpg"
        saved_sha, _ = save_normalized_jpeg(raw, out_p)
        bap_rows.append(
            _make_row(
                rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                sha256=saved_sha,
                original_sha256=orig_sha,
                class_id=v_cls,
                source="bapari_2025_v1",
                domain="field",
                group="bapari:nazirpur",
                split_block="bapari:nazirpur",
                license_name="CC BY 4.0",
                attribution=ATTRIBUTION_BY_SOURCE["bapari_2025_v1"],
                qa_verdict="admit_val_select_calib_field",
                split="val_select_or_calib",
            )
        )

    # 4. WUR Spidermite (1109 v2 rows re-tagged greenhouse single split_block, train-only)
    wur_rows: list[dict[str, str]] = []
    for r in [x for x in v2_rows if x["source"] == "wur_spidermite_v1"]:
        src_p = REPO_ROOT / r["local_path"]
        raw = src_p.read_bytes()
        if guard.hash_match(raw, orig_sha=r.get("original_sha256", "")):
            continue
        out_p = SOURCES_DIR / "wur_spidermite_v1" / r["class_id"] / src_p.name
        saved_sha, orig_sha = save_normalized_jpeg(raw, out_p)
        wur_rows.append(
            _make_row(
                rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                sha256=saved_sha,
                original_sha256=r.get("original_sha256") or orig_sha,
                class_id=r["class_id"],
                source="wur_spidermite_v1",
                domain="greenhouse",
                group="wur:greenhouse_single_block",
                split_block="wur:greenhouse_single_block",
                license_name="CC0-1.0",
                attribution=ATTRIBUTION_BY_SOURCE["wur_spidermite_v1"],
                qa_verdict="admit_train_greenhouse_single_block",
                split="train",
            )
        )

    # 5. PlantSeg 222 clean baseline (triage_decisions_plantseg.csv + re-check vs ALL holdouts incl new_unseen_holdout)
    ps_rows: list[dict[str, str]] = []
    ps_dec = s3d._read_csv(MANIFESTS_DIR / "triage_decisions_plantseg.csv")
    ps_v2_by_member = {r["source_file"].split("!")[-1]: r for r in v2_rows if r["source"] == "plantseg_v7"}
    with ZipFile(REPO_ROOT / "infra/derived/dinov2-next-test-v1/plantseg-v7.zip") as zf:
        for idx, r in enumerate(ps_dec, start=1):
            if r["keep"] != "true":
                continue
            m = r["member"]
            raw = zf.read(m)
            base_r = ps_v2_by_member[m]
            if guard.hash_match(raw, orig_sha=base_r.get("original_sha256", "")) or guard.sift_match(raw):
                continue
            sp = r["split"]
            cls_id = r["class_id"]
            out_p = SOURCES_DIR / "plantseg_v7" / sp / cls_id / f"{_safe_stem(m, idx)}.jpg"
            saved_sha, orig_sha = save_normalized_jpeg(raw, out_p)
            ps_rows.append(
                _make_row(
                    rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                    sha256=saved_sha,
                    original_sha256=base_r.get("original_sha256") or orig_sha,
                    class_id=cls_id,
                    source="plantseg_v7",
                    domain=base_r["domain"],
                    group=base_r["group"],
                    split_block=base_r["split_block"],
                    license_name="CC BY-NC 4.0",
                    attribution=ATTRIBUTION_BY_SOURCE["plantseg_v7"],
                    qa_verdict="admit_group_b_academic",
                    split=sp,
                )
            )

    # 6. Chen curated clean stems (triage_decisions_chen.csv + check vs new_unseen_holdout)
    chen_rows: list[dict[str, str]] = []
    chen_dec = s3d._read_csv(MANIFESTS_DIR / "triage_decisions_chen.csv")
    with ZipFile(REPO_ROOT / "infra/derived/dinov2-next-test-v1/chen-2025-tomato-disease.zip") as zf:
        for idx, r in enumerate(chen_dec, start=1):
            if r["keep"] != "true":
                continue
            raw = zf.read(r["archive_member"])
            orig_sha = r.get("sha256") or sha256_bytes(raw)
            if guard.hash_match(raw, orig_sha=orig_sha) or guard.sift_match(raw, corpora=frozenset({"new_unseen_holdout"})):
                continue
            cls_id = r["class_id"]
            stem = r["stem"]
            sb = "chen:lm_v006" if stem.startswith("V006_") else f"chen:{cls_id}:{stem[:16]}"
            out_p = SOURCES_DIR / "chen_tomato_disease_2025" / cls_id / f"{_safe_stem(stem, idx)}.jpg"
            saved_sha, _ = save_normalized_jpeg(raw, out_p)
            chen_rows.append(
                _make_row(
                    rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                    sha256=saved_sha,
                    original_sha256=orig_sha,
                    class_id=cls_id,
                    source="chen_tomato_disease_2025",
                    domain="field",
                    group=sb,
                    split_block=sb,
                    license_name="CC BY 4.0 (archive; web-curated Q1/Q2 academic)",
                    attribution=ATTRIBUTION_BY_SOURCE["chen_tomato_disease_2025"],
                    qa_verdict="admit_group_b_academic",
                    split="train",
                )
            )

    print(
        f"[build] local A1+B: soil={len(soil_rows)}, fp={len(fp_rows)}, bapari={len(bap_rows)}, "
        f"wur={len(wur_rows)}, plantseg={len(ps_rows)}, chen={len(chen_rows)}",
        flush=True,
    )
    return soil_rows, fp_rows, bap_rows, wur_rows, ps_rows, chen_rows


def _extract_a2_and_burusa(session: requests.Session, guard: HoldoutGuard) -> tuple[list[dict[str, str]], dict[str, int]]:
    """Curate Group A2 iNaturalist/Wikimedia open photos (full hash + SIFT/RANSAC vs 6 holdouts) + Burusa fruits."""
    rows: list[dict[str, str]] = []
    seen_pix: set[str] = set()
    a2_stats: dict[str, int] = {"a2_sift_screened": 0, "a2_sift_dropped": 0}
    inat_targets = [
        ("inat_pathogens_open", 195427704, "septoria_leaf_spot", [343803521, 343803443, 343803430, 343803432]),
        ("inat_pathogens_open", 170945803, "septoria_leaf_spot", [296572290]),
        ("inat_pathogens_open", 361296440, "septoria_leaf_spot", [659346056]),
        ("inat_pathogens_open", 124242956, "leaf_mold", [210567161]),
        ("inat_pathogens_open", 127743983, "leaf_mold", [216896518]),
        ("inat_pathogens_open", 401344795, "early_blight", [736621616]),
        ("inat_pathogens_open", 392148779, "not_tomato_leaf", [718623087]),
        ("inat_pathogens_open", 416811644, "not_tomato_leaf", [767680785]),
        ("inat_wikimedia_open_p1p2", 301716889, "spider_mites", [543708559, 543708534]),
        ("inat_wikimedia_open_p1p2", 9560727, "spider_mites", [13048580, 13048582]),
        ("inat_wikimedia_open_p1p2", 318314684, "not_tomato_leaf", [575282935]),
    ]
    obs_ids = ",".join(str(x[1]) for x in inat_targets)
    obs_resp = session.get(f"https://api.inaturalist.org/v1/observations?id={obs_ids}&per_page=50", timeout=30).json()
    obs_by_id = {int(o["id"]): o for o in obs_resp.get("results", [])}
    for src, obs_id, cls_id, pids in inat_targets:
        obs = obs_by_id.get(obs_id, {})
        user_name = (obs.get("user") or {}).get("name") or (obs.get("user") or {}).get("login") or f"obs={obs_id}"
        photos_by_id = {int(p["id"]): p for p in obs.get("photos", [])}
        for pid in pids:
            pobj = photos_by_id.get(pid, {})
            lic = (pobj.get("license_code") or "cc0").upper()
            url = str(pobj.get("url") or "").replace("square.", "large.") or f"https://inaturalist-open-data.s3.amazonaws.com/photos/{pid}/large.jpg"
            r = session.get(url, timeout=30)
            if r.status_code != 200 and url.endswith(".jpg"):
                r = session.get(url[:-4] + ".jpeg", timeout=30)
            r.raise_for_status()
            raw = r.content
            a2_stats["a2_sift_screened"] += 1
            if guard.hash_match(raw) or guard.sift_match(raw):
                a2_stats["a2_sift_dropped"] += 1
                continue
            norm_b, fp = guard._safe_fingerprint_bytes(raw)
            if fp.pixel_sha256 in seen_pix:
                continue
            seen_pix.add(fp.pixel_sha256)
            attr = f"(c) {user_name}, iNaturalist obs={obs_id} photo={pid}, {lic}" if lic != "CC0" else f"iNaturalist obs={obs_id} photo={pid}, CC0-1.0"
            out_p = SOURCES_DIR / src / cls_id / f"inat_{obs_id}_{pid}.jpg"
            saved_sha, _ = save_normalized_jpeg(norm_b, out_p)
            rows.append(
                _make_row(
                    rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                    sha256=saved_sha,
                    original_sha256=sha256_bytes(raw),
                    class_id=cls_id,
                    source=src,
                    domain="field",
                    group=f"inat:obs_{obs_id}",
                    split_block=f"inat:obs_{obs_id}",
                    license_name="CC0-1.0" if lic == "CC0" else lic,
                    attribution=attr,
                    qa_verdict="admit_train_open_curated",
                    split="train",
                )
            )

    wiki_headers = {"User-Agent": "TomatoAI-DatasetAudit/1.0 (https://commons.wikimedia.org; academic dataset curation)"}
    wiki_targets = [
        ("inat_wikimedia_open_p1p2", "File:Solanum_lycopersicum_-_spider_mite_-Clemson_University_-_USDA.jpg", "spider_mites"),
        ("wikimedia_tomato_p3p5", "File:Alternaria_solani_a1_(2).jpg", "early_blight"),
        ("wikimedia_tomato_p3p5", "File:Alternaria_solani_a1_(3).jpg", "early_blight"),
        ("wikimedia_tomato_p3p5", "File:Passalora_fulva_a1_(1).jpg", "leaf_mold"),
        ("wikimedia_tomato_p3p5", "File:Passalora_fulva_a1_(5).jpg", "leaf_mold"),
        ("wikimedia_tomato_p3p5", "File:Toomato_late_blight_leaf_curling_(5816170789).jpg", "late_blight"),
        ("wikimedia_tomato_p3p5", "File:Alternaria_solani_IMG_1661.jpg", "not_tomato_leaf"),
        ("wikimedia_tomato_p3p5", "File:Yellow_curl_leaf_disease_Pj_IMG_3162.jpg", "not_tomato_leaf"),
    ]
    for idx, (src, title, cls_id) in enumerate(wiki_targets, start=1):
        time.sleep(0.5)
        r_api = session.get(
            "https://commons.wikimedia.org/w/api.php",
            params={"action": "query", "titles": title, "prop": "imageinfo", "iiprop": "extmetadata|url", "format": "json"},
            headers=wiki_headers,
            timeout=30,
        )
        r_api.raise_for_status()
        ii = next(iter(r_api.json()["query"]["pages"].values()))["imageinfo"][0]
        ext = ii.get("extmetadata", {})
        artist = re.sub(r"<[^>]+>", "", ext.get("Artist", {}).get("value", "Wikimedia Commons contributor")).strip()
        lic = ext.get("LicenseShortName", {}).get("value", "CC BY-SA 4.0")
        raw = b""
        for attempt in range(4):
            r_img = session.get(ii["url"], headers=wiki_headers, timeout=30)
            if r_img.status_code == 200 and "image" in r_img.headers.get("Content-Type", ""):
                raw = r_img.content
                break
            time.sleep(1.5 * (2**attempt))
        if not raw:
            continue
        a2_stats["a2_sift_screened"] += 1
        if guard.hash_match(raw) or guard.sift_match(raw):
            a2_stats["a2_sift_dropped"] += 1
            continue
        crop_box: tuple[int, int, int, int] | None = None
        if "Clemson" in title:
            with Image.open(io.BytesIO(raw)) as im_c:
                crop_box = (0, 0, im_c.width, int(im_c.height * 0.94))
        out_p = SOURCES_DIR / src / cls_id / f"wiki_{_safe_stem(title[5:], idx)}.jpg"
        saved_sha, _ = save_normalized_jpeg(raw, out_p, crop_box=crop_box)
        if crop_box is not None and (guard.hash_match(out_p.read_bytes()) or guard.sift_match(out_p.read_bytes())):
            out_p.unlink(missing_ok=True)
            a2_stats["a2_sift_dropped"] += 1
            continue
        rows.append(
            _make_row(
                rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                sha256=saved_sha,
                original_sha256=sha256_bytes(raw),
                class_id=cls_id,
                source=src,
                domain="field",
                group=f"wiki:{title[5:32]}",
                split_block=f"wiki:{title[5:32]}",
                license_name=lic,
                attribution=f"{artist}, Wikimedia Commons ({title}), {lic}",
                qa_verdict="admit_train_open_curated",
                split="train",
            )
        )

    # Burusa greenhouse fruit-only tight crops (category_id == 1380661889, min_side >= 100, aspect in [0.65, 1.55], 1/img <= 200)
    ann_json = session.get("https://raw.githubusercontent.com/akshaykburusa/tomato_greenhouse_dataset/main/annotations.json", timeout=60).json()
    imgs_b = {im["id"]: im for im in ann_json["images"]}
    anns_b: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in ann_json["annotations"]:
        if int(a["category_id"]) == 1380661889:
            _, _, bw, bh = a["bbox"]
            if min(bw, bh) >= 100.0 and 0.65 <= (bw / max(1.0, bh)) <= 1.55:
                anns_b[int(a["image_id"])].append(a)
    bur_iids = sorted(anns_b.keys())
    step = max(1, len(bur_iids) // 200)
    for iid in bur_iids[::step][:200]:
        fn = imgs_b[iid]["file_name"]
        raw = session.get(f"https://raw.githubusercontent.com/akshaykburusa/tomato_greenhouse_dataset/main/images/{fn}", timeout=30).content
        with Image.open(io.BytesIO(raw)) as im_raw:
            best = max(anns_b[iid], key=lambda a: min(a["bbox"][2], a["bbox"][3]))
            cl = clamp_bbox(best["bbox"], im_raw.width, im_raw.height, min_side=100.0)
            if cl is None:
                continue
            crop_box = (int(cl[0]), int(cl[1]), int(cl[2]), int(cl[3]))
        out_p = SOURCES_DIR / "tomato_greenhouse_burusa" / "not_tomato_leaf" / f"burusa_fruit_{iid}_{best['id']}.jpg"
        saved_sha, orig_sha = save_normalized_jpeg(raw, out_p, crop_box=crop_box)
        if guard.hash_match(out_p.read_bytes()):
            out_p.unlink(missing_ok=True)
            continue
        rows.append(
            _make_row(
                rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                sha256=saved_sha,
                original_sha256=orig_sha,
                class_id="not_tomato_leaf",
                source="tomato_greenhouse_burusa",
                domain="greenhouse",
                group="burusa:greenhouse_cohort",
                split_block="burusa:greenhouse_cohort",
                license_name="CC BY 4.0",
                attribution=ATTRIBUTION_BY_SOURCE["tomato_greenhouse_burusa"],
                qa_verdict="admit_train_greenhouse_fruit_neg",
                split="train",
            )
        )
    print(f"[build] a2_open + burusa: {len(rows)} rows (a2_sift={a2_stats})", flush=True)
    return rows, a2_stats


def _extract_wave3_negatives(session: requests.Session, guard: HoldoutGuard) -> list[dict[str, str]]:
    """Download/stream clean visually verified on-plant field Solanaceae archives (target ~1,800 rows)."""
    specs = [
        ("potato_stagewise_lb_2026", "https://zenodo.org/api/records/22059910/files/Stage-wise_Late_Blight_Supporting_Data_Repository.zip/content", 800, True),
        ("yeesi_tanzania_2022", "https://zenodo.org/api/records/7893938/files/bell_pepper_fusarium_wilt.zip/content", 175, True),
        ("potato_bari_2026", "https://data.mendeley.com/public-files/datasets/d5b3fzpw3g/files/3696ddd4-6e96-4682-b778-5187d088f624/file_downloaded", 84, True),
        ("eggplant_realfield_bd_2026", "https://data.mendeley.com/public-files/datasets/pwvpb658rm/files/831323b6-d1b1-42d7-b78e-12eb57aff831/file_downloaded", 300, False),
        ("slif_brinjal_2026", "https://data.mendeley.com/public-files/datasets/6yg6vktrc2/files/dffbcc2f-04aa-482e-9860-646db0c35f4f/file_downloaded", 450, False),
    ]
    rows: list[dict[str, str]] = []
    seen_pix: set[str] = set()
    for slug, url, cap, download_full in specs:
        attr = _resolve_live_attribution(session, slug, ATTRIBUTION_BY_SOURCE[slug])
        lic = "CC BY 4.0"
        archive_src: Path | HttpRangeFile = (
            _download_zip(session, url, RAW_DIR / slug / f"{slug}.zip") if download_full else HttpRangeFile(session, url, block_size=1_048_576)
        )
        added = 0
        with ZipFile(archive_src) as zf:
            cands = sorted(
                i.filename
                for i in zf.infolist()
                if not i.is_dir()
                and not Path(i.filename).name.startswith("._")
                and "__MACOSX" not in i.filename
                and Path(i.filename).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
                and not any(tok in i.filename.lower() for tok in ("augment", "_aug", "aug_"))
            )
            step = max(1, len(cands) // cap) if len(cands) > cap else 1
            chosen = cands[::step][:cap]
            print(f"[build] wave3 {slug}: streaming {len(chosen)}/{len(cands)}...", flush=True)
            for idx, m in enumerate(chosen, start=1):
                if idx % 100 == 0:
                    print(f"[build] wave3 {slug} {idx}/{len(chosen)}...", flush=True)
                raw = zf.read(m)
                if guard.hash_match(raw):
                    continue
                norm_b, fp = guard._safe_fingerprint_bytes(raw)
                if fp.pixel_sha256 in seen_pix:
                    continue
                seen_pix.add(fp.pixel_sha256)
                out_p = SOURCES_DIR / slug / "not_tomato_leaf" / f"{_safe_stem(m, idx)}.jpg"
                saved_sha, _ = save_normalized_jpeg(norm_b, out_p)
                parent_blk = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(m).parent.name).strip("_") or "root"
                rows.append(
                    _make_row(
                        rel_path=out_p.relative_to(REPO_ROOT).as_posix(),
                        sha256=saved_sha,
                        original_sha256=sha256_bytes(raw),
                        class_id="not_tomato_leaf",
                        source=slug,
                        domain="field",
                        group=f"{slug}:{parent_blk}",
                        split_block=f"{slug}:{parent_blk}",
                        license_name=lic,
                        attribution=attr,
                        qa_verdict="admit_train_field_solanaceae_neg",
                        split="train",
                    )
                )
                added += 1
        print(f"[build] wave3 {slug}: kept {added} clean rows", flush=True)
    return rows


def run_build_all(signoff: dict[str, Any]) -> dict[str, Any]:
    """Build complete unlocked G2-Leaf v3 corpus, bg_pool/, and unlocked-sources-index.csv."""
    for req_csv in (
        "triage_decisions_bapari.csv",
        "triage_decisions_fieldplant.csv",
        "triage_decisions_plantseg.csv",
        "triage_decisions_chen.csv",
    ):
        if not (MANIFESTS_DIR / req_csv).is_file():
            raise FileNotFoundError(f"Required visual QA decision CSV missing: {MANIFESTS_DIR / req_csv}")

    session = requests.Session()
    session.headers.update({"User-Agent": "g2-leaf-v3-builder/1.0"})
    base_guard = HoldoutGuard()

    # 1. AD Dataset UAE (new_unseen_holdout) first, then add into HoldoutGuard!
    ad_uae_rows = _extract_ad_dataset_uae(session, base_guard)
    extra_hold = [("new_unseen_holdout", REPO_ROOT / r["local_path"], "ad_dataset_uae_2026") for r in ad_uae_rows]
    guard = HoldoutGuard(extra_holdout_rows=extra_hold)

    # 2. Extract Group A1, Group A2, Group A3, Wave-3 negatives, and Group B selective
    scidb_rows = _extract_scidb_and_move(guard)
    sheikh_rows = _extract_sheikh_raw_lb(session, guard)
    barak_rows = _extract_barak_valley(session, guard)
    soil_rows, fp_rows, bap_rows, wur_rows, ps_rows, chen_rows = _extract_local_a1_and_group_b(guard)
    a2_rows, a2_stats = _extract_a2_and_burusa(session, guard)
    wave3_rows = _extract_wave3_negatives(session, guard)

    # 3. Combine & deduplicate identical saved SHA256 (prioritize new_unseen_holdout > val > candidate > train)
    def _prio(r: dict[str, str]) -> int:
        sp = r["split"]
        if sp == "new_unseen_holdout":
            return 0
        if "val" in sp:
            return 1
        if sp == "candidate":
            return 2
        return 3

    combined = [*ad_uae_rows, *bap_rows, *soil_rows, *fp_rows, *wur_rows, *scidb_rows, *sheikh_rows, *barak_rows, *a2_rows, *wave3_rows, *ps_rows, *chen_rows]
    combined.sort(key=_prio)
    all_rows: list[dict[str, str]] = []
    seen_sha: set[str] = set()
    dup_dropped = 0
    for r in combined:
        if r["sha256"] in seen_sha:
            dup_dropped += 1
            continue
        seen_sha.add(r["sha256"])
        all_rows.append(r)

    # 4. Signoff & bg_pool gates
    validate_signoff_gates(all_rows, signoff)
    soil_kept = [r for r in all_rows if r["source"] == "soilclass"]
    fp_kept = [r for r in all_rows if r["source"] == "fieldplant_v11"]
    bg_rows = build_bg_pool(soil_kept, fp_kept, bg_pool_dir=BG_POOL_DIR, root=REPO_ROOT, min_total=400)
    _write_csv(MANIFESTS_DIR / "bg-pool-index.csv", bg_rows, BG_POOL_FIELDS)
    _write_csv(DEFAULT_OUTPUT_INDEX, all_rows, MANIFEST_FIELDS)

    bg_total_bytes = sum((REPO_ROOT / r["path"]).stat().st_size for r in bg_rows)
    summary = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "total_rows": len(all_rows),
        "cross_source_sha_dups_dropped": dup_dropped,
        "a2_sift_screened": a2_stats["a2_sift_screened"],
        "a2_sift_dropped": a2_stats["a2_sift_dropped"],
        "bg_pool_rows": len(bg_rows),
        "bg_pool_total_bytes": bg_total_bytes,
        "bg_pool_by_source": dict(Counter(r["source"] for r in bg_rows)),
        "by_source": dict(Counter(r["source"] for r in all_rows)),
        "by_class": dict(Counter(r["class_id"] for r in all_rows)),
        "by_split": dict(Counter(r["split"] for r in all_rows)),
        "scidb_downloads_removed": not SCIDB_DOWNLOADS_ZIP.is_file(),
        "scidb_target_exists": SCIDB_TARGET_ZIP.is_file(),
    }
    (MANIFESTS_DIR / "build-all-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Self-check (synthetic unit coverage)
# ---------------------------------------------------------------------------


def _self_check() -> None:
    """Deterministic unit checks for bbox clamping, bg_pool isolation, attribution, and Group A/B gates."""
    assert clamp_bbox([-0.4, -0.2, 200.6, 150.4], 200, 150, min_side=96.0) == (0.0, 0.0, 200.0, 150.0)
    assert clamp_bbox([0.0, 0.0, 95.5, 120.0], 200, 150, min_side=96.0) is None

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        src_dir = tp / "sources"
        bg_dir = tp / "bg_pool"
        src_dir.mkdir()
        soil_rows: list[dict[str, str]] = []
        fp_rows: list[dict[str, str]] = []
        for i in range(420):
            p = src_dir / f"s_{i}.jpg"
            dims = (1024, 900) if i == 10 else (64, 64)
            im = Image.new("RGB", dims, (i % 256, (i // 256) * 100 + 30, (i * 13) % 256))
            im.putpixel((i % 64, (i // 64) % 64), (255, i % 256, (i // 2) % 256))
            im.save(p)
            sha = sha256_file(p)
            verdict = "admit_val_only_exclude_bg_pool" if i < 10 else "admit_train_bg_pool_eligible"
            soil_rows.append({
                "path": f"sources/s_{i}.jpg",
                "local_path": f"sources/s_{i}.jpg",
                "sha256": sha,
                "original_sha256": sha,
                "class_id": "not_tomato_leaf",
                "source": "soilclass",
                "domain": "soil_capture",
                "group": f"g_{i}",
                "split_block": f"sb_{i}",
                "license": "CC BY 4.0",
                "attribution": "ok",
                "qa_verdict": verdict,
                "split": "val_select" if i < 10 else "train",
            })
        bg_rows = build_bg_pool(soil_rows, fp_rows, bg_pool_dir=bg_dir, root=tp, min_total=400)
        assert len(bg_rows) == 410
        val_shas = {r["sha256"] for r in soil_rows[:10]}
        assert not ({r["sha256"] for r in bg_rows} & val_shas)
        assert not ({r["original_sha256"] for r in bg_rows} & val_shas)
        assert bg_rows[0]["original_sha256"] == soil_rows[10]["original_sha256"]
        with Image.open(tp / bg_rows[0]["path"]) as check_im:
            assert max(check_im.size) <= 768

    base_row = {
        "path": "a.jpg", "local_path": "a.jpg", "sha256": "0" * 64, "original_sha256": "0" * 64,
        "class_id": "healthy", "source": "soilclass", "domain": "soil_capture", "group": "g",
        "split_block": "sb", "license": "CC BY 4.0", "attribution": "Dhal et al.", "qa_verdict": "admit_train_only", "split": "train",
    }
    validate_signoff_gates([base_row], {"tlid_v2_policy": "drop_all", "sichuan_fruit_stem_neg": False, "license_scope": "group_a_only"})

    for bad_mut in (
        {"attribution": ""},
        {"source": "tlid_v2"},
        {"source": "sichuan"},
        {"source": "plantseg_v7"},
        {"source": "bapari_2025_v1", "qa_verdict": "admit_train_only"},
        {"source": "wur_spidermite_v1", "domain": "field"},
    ):
        row = {**base_row, **bad_mut}
        failed = False
        try:
            validate_signoff_gates([row], {"tlid_v2_policy": "drop_all", "sichuan_fruit_stem_neg": False, "license_scope": "group_a_only"})
        except ValueError:
            failed = True
        assert failed, f"Expected ValueError for {bad_mut}"
    validate_signoff_gates(
        [{**base_row, "source": "plantseg_v7"}],
        {"tlid_v2_policy": "drop_all", "sichuan_fruit_stem_neg": False, "license_scope": "group_b_academic"},
    )
    print("SELF_CHECK_OK")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unlock G2-Leaf v3 sources with visual QA and dedup gates.")
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--http-range-check", action="store_true")
    parser.add_argument("--only-chen-a2", action="store_true")
    parser.add_argument("--extra-sheets", action="store_true")
    parser.add_argument("--fieldplant-triage", action="store_true")
    parser.add_argument("--build-all", action="store_true")
    parser.add_argument("--signoff", type=Path, default=DEFAULT_SIGNOFF_JSON)
    args = parser.parse_args(argv)

    if args.self_check:
        _self_check()
        return 0
    if args.http_range_check:
        guard = HoldoutGuard()
        run_http_range_triage(guard, only_chen_a2=bool(args.only_chen_a2))
        return 0
    if args.extra_sheets:
        run_extra_triage_sheets()
    if args.fieldplant_triage:
        guard = HoldoutGuard()
        run_fieldplant_triage(guard)
    if args.build_all:
        signoff = json.loads(args.signoff.read_text(encoding="utf-8"))
        run_build_all(signoff)
    if args.extra_sheets or args.fieldplant_triage or args.build_all:
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
