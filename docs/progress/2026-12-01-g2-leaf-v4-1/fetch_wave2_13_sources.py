"""Fetch, crop, stage, and build Visual QA contact sheets for all 13 Wave 2 sources (G2-Leaf v4.1)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import tarfile
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRATCH_ROOT = REPO_ROOT / ".scratch" / "g2-leaf-v4-1-20261201"
RAW_DIR = SCRATCH_ROOT / "raw_wave2"
STAGED_DIR = SCRATCH_ROOT / "staged_wave2"
SHEETS_DIR = SCRATCH_ROOT / "qa_sheets_wave2"
CANDIDATES_CSV = STAGED_DIR / "wave2_candidates_index.csv"
EPPO_META_JSON = STAGED_DIR / "eppo_metadata.json"

V4_MANIFEST = REPO_ROOT / ".scratch" / "g2-leaf-v4-20261130" / "manifests" / "train-val-calib-v4.csv"
YLCV_HOLDOUT_CSV = REPO_ROOT / ".scratch" / "g2-leaf-v4-20261130" / "manifests" / "ylcv-clean-holdout.csv"
V4_QA_MENDELEY = REPO_ROOT / "docs" / "progress" / "2026-11-30-g2-leaf-v4" / "qa-mendeley-accepted.csv"
V3_RIGHTS_MD = REPO_ROOT / "docs" / "data" / "g2-v3-rights-receipts.md"

LOCKED_SEED = 20261201

# Hard-blocked holdout IDs (MUST NEVER be downloaded or staged)
HARD_BLOCK_EPPO_IDS = {10213, 10607, 10609, 10611, 15974, 15975, 5146, 5147, 5149}
HARD_BLOCK_DIGIGREEN_FILES = {"00633.jpg", "00744.jpg"}
HARD_BLOCK_INAT_OBS_IDS = {"29766425", "74376904"}

# Source #1: agmmu_v1_extension (exact 22 QA'd BS images across 8 FAQs)
AGMMU_BS_FAQS: dict[int, list[int]] = {
    870435: [1, 2, 3],
    801546: [1, 2, 3],
    762974: [1],
    662971: [2, 4, 6],
    653355: [1, 2, 3],
    764267: [1, 2],
    752073: [1, 2],
    657876: [3, 4, 5, 6, 8],
}

# Source #2: us_extension_bs_galleries (4 NCSU + 1 UW-Madison)
US_EXT_BS_URLS = [
    ("ncsu_trt12", "https://content.ces.ncsu.edu/media/images/Trt12_vMfiDxw.JPG", "greenhouse", "us_ext_ncsu", 0, "NC State Extension (Bacterial Spot of Pepper and Tomato, https://content.ces.ncsu.edu/bacterial-spot-of-pepper-and-tomato)"),
    ("ncsu_trt18", "https://content.ces.ncsu.edu/media/images/Trt18.JPG", "greenhouse", "us_ext_ncsu", 0, "NC State Extension (Bacterial Spot of Pepper and Tomato, https://content.ces.ncsu.edu/bacterial-spot-of-pepper-and-tomato)"),
    ("ncsu_kj7082", "https://content.ces.ncsu.edu/media/images/K_Johnson_7082.JPG", "field", "us_ext_ncsu", 0, "NC State Extension / K. Johnson (Bacterial Spot of Pepper and Tomato, https://content.ces.ncsu.edu/bacterial-spot-of-pepper-and-tomato)"),
    ("ncsu_0036", "https://content.ces.ncsu.edu/media/images/IMG_0036_XL2NBYs.JPG", "field", "us_ext_ncsu", 0, "NC State Extension (Bacterial Spot of Pepper and Tomato, https://content.ces.ncsu.edu/bacterial-spot-of-pepper-and-tomato)"),
    ("wisc_2", "https://hort.extension.wisc.edu/files/2017/03/Bacterial-spot-on-tomato-leaves-e1721249493890.jpg", "field", "us_ext_uwmadison", 4, "UW-Madison Horticulture Extension (Bacterial Spot of Tomato, https://hort.extension.wisc.edu/articles/bacterial-spot-of-tomato/)"),
]

# Source #6: digigreen_ylcv_rem
DIGIGREEN_KEEP_FILES = [
    "00446.jpg", "00795.jpg", "00973.jpg", "00531.jpg", "00536.jpg",
    "00183.jpg", "00011.jpg", "00568.jpg", "00047.jpg",
]
DIGIGREEN_WATERMARK_CROP = {"00973.jpg", "00531.jpg", "00183.jpg"}

# Source #7: eppo_tylcv0_rem
EPPO_CANDIDATE_IDS = [10212, 10608, 10612, 10613, 1686, 1687, 1688, 18534, 18535]

CSV_FIELDS = [
    "provider",
    "source",
    "source_record_id",
    "class_id",
    "domain",
    "split_hint",
    "split_block",
    "oos_bucket",
    "pathogen_taxon",
    "host_taxon",
    "obs_id",
    "session_group",
    "path",
    "sha256_raw",
    "sha256_cropped",
    "license",
    "attribution",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "TomatoAI-G2Leaf-v4.1-ResearchFetcher/1.0 (academic project)"})
    return s


def http_get(session: requests.Session, url: str, *, params: dict[str, Any] | None = None, timeout: int = 45, retries: int = 4) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"HTTP GET failed after {retries} retries: {url} ({last_err})")


def load_excluded_inat_obs_ids() -> set[str]:
    excluded = set(HARD_BLOCK_INAT_OBS_IDS)
    obs_re = re.compile(r"(\d{6,10})")
    if V4_MANIFEST.exists():
        with V4_MANIFEST.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if "inat" in row.get("source", "").lower() or "inat" in row.get("group", "").lower():
                    for field in (row.get("group", ""), row.get("split_block", ""), row.get("source_id", ""), row.get("path", "")):
                        m = obs_re.search(field)
                        if m:
                            excluded.add(m.group(1))
    if V4_QA_MENDELEY.exists():
        with V4_QA_MENDELEY.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if "inat" in row.get("source", "").lower():
                    for field in (row.get("group", ""), row.get("source_id", "")):
                        m = obs_re.search(field)
                        if m:
                            excluded.add(m.group(1))
    if V3_RIGHTS_MD.exists():
        txt = V3_RIGHTS_MD.read_text(encoding="utf-8")
        for m in re.finditer(r"obs=(\d{6,10})", txt):
            excluded.add(m.group(1))
    return excluded


def save_raw_and_stage(
    raw_bytes: bytes,
    raw_path: Path,
    staged_path: Path,
    *,
    crop_border_px: int = 0,
    crop_bottom_px: int = 0,
    crop_bottom_frac: float = 0.0,
) -> tuple[str, str]:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_bytes(raw_bytes)
    raw_sha = sha256_bytes(raw_bytes)

    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        left, top, right, bottom = 0, 0, w, h
        if crop_border_px > 0:
            left = crop_border_px
            top = crop_border_px
            right = w - crop_border_px
            bottom = h - crop_border_px
        if crop_bottom_px > 0:
            bottom = min(bottom, h - crop_bottom_px)
        if crop_bottom_frac > 0.0:
            bottom = min(bottom, round(h * (1.0 - crop_bottom_frac)))
        assert right > left + 16 and bottom > top + 16, f"Invalid crop box {(left, top, right, bottom)} for {(w, h)}"
        needs_crop = (left, top, right, bottom) != (0, 0, w, h)
        if needs_crop:
            cropped = im.crop((left, top, right, bottom))
            cropped.save(staged_path, format="JPEG", quality=95)
            cropped_sha = sha256_file(staged_path)
        else:
            # Keep exact raw bytes when no crop is needed so sha256_raw == sha256_cropped
            if raw_path.suffix.lower() in (".jpg", ".jpeg") and raw_bytes[:2] == b"\xff\xd8":
                staged_path.write_bytes(raw_bytes)
                cropped_sha = raw_sha
            else:
                im.save(staged_path, format="JPEG", quality=95)
                cropped_sha = sha256_file(staged_path)
    return raw_sha, cropped_sha


def rel_path(p: Path) -> str:
    return p.relative_to(REPO_ROOT).as_posix()


def _extract_agmmu_targets(session: requests.Session) -> tuple[dict[str, str], dict[str, str]]:
    """Return (bs_targets, sls_targets) as {image_basename: faq_id} from AgMMU_v1 metadata."""
    meta_path = RAW_DIR / "agmmu_v1_sls" / "agmmu_ft_hf1.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if not meta_path.exists():
        print("  Downloading AgMMU/AgMMU_v1 agmmu_ft_hf1.json...")
        r = http_get(session, "https://huggingface.co/datasets/AgMMU/AgMMU_v1/resolve/main/agmmu_ft_hf1.json", timeout=120)
        meta_path.write_bytes(r.content)
    data = json.loads(meta_path.read_text(encoding="utf-8"))

    bs_targets: dict[str, str] = {}
    for fid, idxs in AGMMU_BS_FAQS.items():
        for idx in idxs:
            bs_targets[f"{fid}_{idx}.jpg"] = str(fid)
    assert len(bs_targets) == 22

    pure_labels = {"septoria leaf spot", "septoria", "septoria blight"}
    sls_targets: dict[str, str] = {}
    sls_faqs: set[str] = set()
    for item in data:
        qa = item.get("finetuning qa") or {}
        species = str((qa.get("species") or {}).get("a", "")).strip().lower()
        disease = str((qa.get("disease/issue identification") or {}).get("a", "")).strip().lower()
        if "tomato" in species and disease in pure_labels:
            faq_id = str(item["faq-id"])
            sls_faqs.add(faq_id)
            for img in item.get("images") or []:
                sls_targets[Path(str(img)).name] = faq_id
    print(f"  AgMMU targets parsed: {len(bs_targets)} BS (8 FAQs), {len(sls_targets)} pure SLS ({len(sls_faqs)} FAQs)")
    assert len(sls_targets) == 92 and len(sls_faqs) == 38, (
        f"Expected strictly 92 pure SLS images / 38 FAQs, got {len(sls_targets)} images / {len(sls_faqs)} FAQs"
    )
    return bs_targets, sls_targets


def fetch_sources_1_and_3_agmmu(session: requests.Session) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    print("[1 & 3/13] Fetching agmmu_v1_extension (22 BS) + agmmu_v1_sls (STRICTLY 92 pure SLS / 38 FAQs) via single tar stream...")
    bs_targets, sls_targets = _extract_agmmu_targets(session)

    bs_raw = RAW_DIR / "agmmu_v1_extension"
    bs_stg = STAGED_DIR / "agmmu_v1_extension"
    sls_raw = RAW_DIR / "agmmu_v1_sls" / "images"
    sls_stg = STAGED_DIR / "agmmu_v1_sls"
    for d in (bs_raw, bs_stg, sls_raw, sls_stg):
        d.mkdir(parents=True, exist_ok=True)

    missing_bs = {bn for bn in bs_targets if not (bs_raw / bn).exists() or not (bs_stg / bn).exists()}
    missing_sls = {bn for bn in sls_targets if not (sls_raw / bn).exists() or not (sls_stg / bn).exists()}
    all_missing = missing_bs | missing_sls
    total_want = len(bs_targets) + len(sls_targets)

    if all_missing and len(all_missing) > 20:
        tar_url = "https://huggingface.co/datasets/shreyansh24/AgMMU_85k-images_768px/resolve/main/images_768px_131k.tar.gz"
        print(f"  Streaming {tar_url} ONCE for {len(all_missing)} missing images (22 BS + 92 pure SLS)...")
        with session.get(tar_url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
                scanned = 0
                for member in tf:
                    scanned += 1
                    if not member.isfile():
                        continue
                    bn = Path(member.name).name
                    if bn in all_missing:
                        fobj = tf.extractfile(member)
                        if fobj is None:
                            continue
                        raw_bytes = fobj.read()
                        if bn in missing_bs:
                            save_raw_and_stage(raw_bytes, bs_raw / bn, bs_stg / bn)
                            missing_bs.remove(bn)
                        if bn in missing_sls:
                            save_raw_and_stage(raw_bytes, sls_raw / bn, sls_stg / bn)
                            missing_sls.remove(bn)
                        all_missing.remove(bn)
                        done = total_want - len(all_missing)
                        if done % 15 == 0 or not all_missing:
                            print(f"    extracted {done}/{total_want} (scanned {scanned} tar entries)")
                        if not all_missing:
                            break

    # Fetch any remaining AgMMU images directly from ask.extension.org <img src="/file.php?...">
    if all_missing:
        print(f"  Fetching {len(all_missing)} remaining AgMMU images directly from ask.extension.org <img> tags...")
        by_faq: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for bn in sorted(all_missing):
            stem = Path(bn).stem
            fid_str, idx_str = stem.rsplit("_", 1)
            by_faq[fid_str].append((bn, int(idx_str)))
        for fid_str, items in sorted(by_faq.items()):
            faq_url = f"https://ask.extension.org/kb/faq.php?id={fid_str}"
            html = http_get(session, faq_url).text
            img_urls: list[str] = []
            for m in re.finditer(r'<img[^>]+src=["\']([^"\']*file\.php\?[^"\']+)["\']', html, flags=re.IGNORECASE):
                u = urljoin("https://ask.extension.org/", m.group(1).replace("&amp;", "&"))
                if u not in img_urls:
                    img_urls.append(u)
            for bn, idx in items:
                if idx < 1 or idx > len(img_urls):
                    print(f"    WARNING: FAQ {fid_str} has {len(img_urls)} <img> links, missing index {idx} ({bn})")
                    continue
                raw_bytes = http_get(session, img_urls[idx - 1]).content
                if bn in missing_bs:
                    save_raw_and_stage(raw_bytes, bs_raw / bn, bs_stg / bn)
                    missing_bs.remove(bn)
                if bn in missing_sls:
                    save_raw_and_stage(raw_bytes, sls_raw / bn, sls_stg / bn)
                    missing_sls.remove(bn)
                all_missing.remove(bn)
        if all_missing:
            print(f"  WARNING: {len(all_missing)} AgMMU images still missing: {sorted(all_missing)}")

    bs_rows: list[dict[str, str]] = []
    for bn in sorted(bs_targets):
        faq_id = bs_targets[bn]
        raw_p, stg_p = bs_raw / bn, bs_stg / bn
        if not stg_p.exists():
            continue
        bs_rows.append({
            "provider": "agmmu_ask_extension",
            "source": "agmmu_v1_extension",
            "source_record_id": f"faq{Path(bn).stem}",
            "class_id": "bacterial_spot",
            "domain": "field",
            "split_hint": "val_select",
            "split_block": f"agmmu_faq_{faq_id}",
            "oos_bucket": "",
            "pathogen_taxon": "Xanthomonas spp.",
            "host_taxon": "Solanum lycopersicum",
            "obs_id": "",
            "session_group": f"agmmu_faq_{faq_id}",
            "path": rel_path(stg_p),
            "sha256_raw": sha256_file(raw_p),
            "sha256_cropped": sha256_file(stg_p),
            "license": "CC (AgMMU v1 / USDA Ask Extension, Group B)",
            "attribution": f"USDA Cooperative Extension Ask Extension FAQ {faq_id} via AgMMU/AgMMU_v1 & shreyansh24/AgMMU_85k-images_768px (https://ask.extension.org/kb/faq.php?id={faq_id})",
        })

    sls_rows: list[dict[str, str]] = []
    for bn in sorted(sls_targets):
        faq_id = sls_targets[bn]
        raw_p, stg_p = sls_raw / bn, sls_stg / bn
        if not stg_p.exists():
            continue
        sls_rows.append({
            "provider": "agmmu_ask_extension",
            "source": "agmmu_v1_sls",
            "source_record_id": Path(bn).stem,
            "class_id": "septoria_leaf_spot",
            "domain": "field",
            "split_hint": "train_or_val_select",
            "split_block": f"agmmu_faq_{faq_id}",
            "oos_bucket": "",
            "pathogen_taxon": "Septoria lycopersici",
            "host_taxon": "Solanum lycopersicum",
            "obs_id": "",
            "session_group": f"agmmu_faq_{faq_id}",
            "path": rel_path(stg_p),
            "sha256_raw": sha256_file(raw_p),
            "sha256_cropped": sha256_file(stg_p),
            "license": "CC / Extension Research Attribution (AgMMU v1, Group B)",
            "attribution": f"USDA Ask Extension FAQ {faq_id} via AgMMU/AgMMU_v1 & shreyansh24/AgMMU_85k-images_768px",
        })
    assert len(bs_rows) == 22, f"Expected 22 agmmu_v1_extension images, got {len(bs_rows)}"
    assert len(sls_rows) <= 92
    print(f"  -> {len(bs_rows)} BS + {len(sls_rows)} pure SLS images ready.")
    return bs_rows, sls_rows


def fetch_source_2_us_ext_bs(session: requests.Session) -> list[dict[str, str]]:
    print("[2/13] Fetching us_extension_bs_galleries (5 images)...")
    rows: list[dict[str, str]] = []
    for rec_id, url, domain, split_block, border_px, attribution in US_EXT_BS_URLS:
        raw_p = RAW_DIR / "us_extension_bs_galleries" / f"{rec_id}.jpg"
        stg_p = STAGED_DIR / "us_extension_bs_galleries" / f"{rec_id}.jpg"
        if raw_p.exists() and stg_p.exists():
            raw_sha, crop_sha = sha256_file(raw_p), sha256_file(stg_p)
        else:
            data = http_get(session, url).content
            raw_sha, crop_sha = save_raw_and_stage(data, raw_p, stg_p, crop_border_px=border_px)
        rows.append({
            "provider": "us_university_extension",
            "source": "us_extension_bs_galleries",
            "source_record_id": rec_id,
            "class_id": "bacterial_spot",
            "domain": domain,
            "split_hint": "val_select",
            "split_block": split_block,
            "oos_bucket": "",
            "pathogen_taxon": "Xanthomonas spp.",
            "host_taxon": "Solanum lycopersicum",
            "obs_id": "",
            "session_group": split_block,
            "path": rel_path(stg_p),
            "sha256_raw": raw_sha,
            "sha256_cropped": crop_sha,
            "license": "US University Extension Educational/Research (Group B)",
            "attribution": f"{attribution} — {url}",
        })
    assert len(rows) == 5
    print(f"  -> {len(rows)} images ready.")
    return rows


def _inat_query_observations(
    session: requests.Session,
    params: dict[str, Any],
    *,
    max_pages: int = 5,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        p = dict(params)
        p["page"] = page
        r = http_get(session, "https://api.inaturalist.org/v1/observations", params=p)
        payload = r.json()
        batch = payload.get("results", [])
        results.extend(batch)
        total = int(payload.get("total_results", 0))
        if len(results) >= total or not batch:
            break
        time.sleep(0.8)
    return results


def _inat_photo_large_url(photo: dict[str, Any]) -> str:
    url = str(photo.get("url", ""))
    return re.sub(r"/square(\.[a-zA-Z0-9]+)$", r"/large\1", url)


def _inat_normalize_license(lic: str | None) -> str:
    if not lic:
        return ""
    return lic.strip().lower()


ALLOWED_INAT_GROUP_AB = {"cc0", "cc-by", "cc-by-sa", "cc-by-nc", "cc-by-nc-sa"}
ALLOWED_INAT_GROUP_A = {"cc0", "cc-by", "cc-by-sa"}


def fetch_source_4_inat_sls(session: requests.Session, excluded_obs: set[str]) -> list[dict[str, str]]:
    print("[4/13] Fetching inat_sls_new (taxon_id=360230 minus all v3/v4 obs_ids)...")
    obs_list = _inat_query_observations(
        session,
        {
            "taxon_id": 360230,
            "photos": "true",
            "photo_license": "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa",
            "per_page": 200,
            "order_by": "id",
            "order": "desc",
        },
        max_pages=5,
    )
    rows: list[dict[str, str]] = []
    for obs in obs_list:
        oid = str(obs["id"])
        if oid in excluded_obs:
            continue
        user_login = str((obs.get("user") or {}).get("login") or "unknown")
        obs_date = str(obs.get("observed_on") or "nodate")
        sess_grp = f"inat_user_{user_login}_{obs_date}"
        for ph in obs.get("photos") or []:
            lic = _inat_normalize_license(ph.get("license_code"))
            if lic not in ALLOWED_INAT_GROUP_AB:
                continue
            pid = str(ph["id"])
            rec_id = f"inat_{oid}_{pid}"
            raw_p = RAW_DIR / "inat_sls_new" / f"{rec_id}.jpg"
            stg_p = STAGED_DIR / "inat_sls_new" / f"{rec_id}.jpg"
            if raw_p.exists() and stg_p.exists():
                raw_sha, crop_sha = sha256_file(raw_p), sha256_file(stg_p)
            else:
                url = _inat_photo_large_url(ph)
                data = http_get(session, url).content
                raw_sha, crop_sha = save_raw_and_stage(data, raw_p, stg_p)
            attr = str(ph.get("attribution") or f"iNaturalist user {user_login}, obs={oid}, photo={pid}, {lic.upper()}")
            rows.append({
                "provider": "inaturalist",
                "source": "inat_sls_new",
                "source_record_id": rec_id,
                "class_id": "septoria_leaf_spot",
                "domain": "field",
                "split_hint": "train_or_val_select",
                "split_block": f"inat_{oid}",
                "oos_bucket": "",
                "pathogen_taxon": "Septoria lycopersici",
                "host_taxon": "Solanum lycopersicum",
                "obs_id": oid,
                "session_group": sess_grp,
                "path": rel_path(stg_p),
                "sha256_raw": raw_sha,
                "sha256_cropped": crop_sha,
                "license": lic.upper(),
                "attribution": f"{attr} (https://www.inaturalist.org/observations/{oid})",
            })
    print(f"  -> {len(rows)} new iNat SLS images ready.")
    return rows


def fetch_source_5_ucipm_ylc(session: requests.Session) -> list[dict[str, str]]:
    print("[5/13] Fetching ucipm_tylcv_field (11 images D-TO-TYLV-FO.001..011.jpg)...")
    rows: list[dict[str, str]] = []
    for idx in range(1, 12):
        fname = f"D-TO-TYLV-FO.{idx:03d}.jpg"
        url = f"https://ipm.ucanr.edu/PMG/IMAGES/T/{fname}"
        split_hint = "train" if idx <= 7 else "val_select"
        split_block = "ucipm_tylcv_train" if idx <= 7 else "ucipm_tylcv_val"
        raw_p = RAW_DIR / "ucipm_tylcv_field" / fname
        stg_p = STAGED_DIR / "ucipm_tylcv_field" / fname
        if raw_p.exists() and stg_p.exists():
            raw_sha, crop_sha = sha256_file(raw_p), sha256_file(stg_p)
        else:
            data = http_get(session, url).content
            raw_sha, crop_sha = save_raw_and_stage(data, raw_p, stg_p)
        rows.append({
            "provider": "uc_ipm",
            "source": "ucipm_tylcv_field",
            "source_record_id": f"D-TO-TYLV-FO.{idx:03d}",
            "class_id": "yellow_leaf_curl",
            "domain": "field",
            "split_hint": split_hint,
            "split_block": split_block,
            "oos_bucket": "",
            "pathogen_taxon": "Tomato yellow leaf curl virus",
            "host_taxon": "Solanum lycopersicum",
            "obs_id": "",
            "session_group": split_block,
            "path": rel_path(stg_p),
            "sha256_raw": raw_sha,
            "sha256_cropped": crop_sha,
            "license": "UC Regents Educational/Research with attribution (Group B)",
            "attribution": f"UC IPM / UC Regents ({url})",
        })
    assert len(rows) == 11
    print(f"  -> {len(rows)} images ready.")
    return rows


def fetch_source_6_digigreen_ylc(session: requests.Session) -> list[dict[str, str]]:
    print("[6/13] Fetching digigreen_ylcv_rem (9 images, hard-blocking 00633/00744)...")
    rows: list[dict[str, str]] = []
    for fname in DIGIGREEN_KEEP_FILES:
        assert fname not in HARD_BLOCK_DIGIGREEN_FILES, f"HARD BLOCK VIOLATION: {fname}"
        url = f"https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images/resolve/main/images/{fname}"
        raw_p = RAW_DIR / "digigreen_ylcv_rem" / fname
        stg_p = STAGED_DIR / "digigreen_ylcv_rem" / fname
        # Crop bottom 12% on watermarked phone shots (00973, 00531, 00183) to strip bottom-left device watermark
        crop_frac = 0.12 if fname in DIGIGREEN_WATERMARK_CROP else 0.0
        if raw_p.exists() and stg_p.exists():
            raw_sha, crop_sha = sha256_file(raw_p), sha256_file(stg_p)
        else:
            data = http_get(session, url).content
            raw_sha, crop_sha = save_raw_and_stage(data, raw_p, stg_p, crop_bottom_frac=crop_frac)
        rec_id = f"digigreen_{Path(fname).stem}"
        rows.append({
            "provider": "huggingface_digigreen",
            "source": "digigreen_ylcv_rem",
            "source_record_id": rec_id,
            "class_id": "yellow_leaf_curl",
            "domain": "field",
            "split_hint": "train_only",
            "split_block": f"digigreen:{rec_id}",
            "oos_bucket": "",
            "pathogen_taxon": "Tomato yellow leaf curl virus",
            "host_taxon": "Solanum lycopersicum",
            "obs_id": "",
            "session_group": f"digigreen:{rec_id}",
            "path": rel_path(stg_p),
            "sha256_raw": raw_sha,
            "sha256_cropped": crop_sha,
            "license": "CC BY 4.0",
            "attribution": f"DigiGreen/Crop_Disease_Images (HuggingFace, CC BY 4.0) — images/{fname}",
        })
    assert len(rows) == 9
    print(f"  -> {len(rows)} images ready.")
    return rows


def scrape_eppo_metadata(session: requests.Session) -> dict[str, dict[str, str]]:
    html = http_get(session, "https://gd.eppo.int/taxon/TYLCV0/photos").text
    meta: dict[str, dict[str, str]] = {}
    blocks = re.split(r'<div class="element[^"]*">', html)[1:]
    for blk in blocks:
        m_id = re.search(r'data-id="(\d+)"', blk)
        if not m_id:
            continue
        eid = m_id.group(1)
        m_cap = re.search(r"<p>(.*?)</p>", blk, flags=re.DOTALL)
        m_auth = re.search(r"Courtesy:</strong>\s*(.*?)</small>", blk, flags=re.DOTALL)
        cap = re.sub(r"<[^>]+>", "", m_cap.group(1)).strip() if m_cap else ""
        auth = re.sub(r"<[^>]+>", "", m_auth.group(1)).strip() if m_auth else ""
        meta[eid] = {"caption": " ".join(cap.split()), "author": " ".join(auth.split())}
    EPPO_META_JSON.parent.mkdir(parents=True, exist_ok=True)
    EPPO_META_JSON.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def fetch_source_7_eppo_ylc(session: requests.Session) -> list[dict[str, str]]:
    print("[7/13] Fetching eppo_tylcv0_rem (9 candidates + metadata scrape + 24px bottom crop)...")
    eppo_meta = scrape_eppo_metadata(session)
    rows: list[dict[str, str]] = []
    for eid in EPPO_CANDIDATE_IDS:
        assert eid not in HARD_BLOCK_EPPO_IDS, f"HARD BLOCK VIOLATION: EPPO {eid}"
        url = f"https://gd.eppo.int/media/data/taxon/T/TYLCV0/pics/1024x0/{eid}.jpg"
        raw_p = RAW_DIR / "eppo_tylcv0_rem" / f"eppo_{eid}.jpg"
        stg_p = STAGED_DIR / "eppo_tylcv0_rem" / f"eppo_{eid}.jpg"
        if raw_p.exists() and stg_p.exists():
            raw_sha, crop_sha = sha256_file(raw_p), sha256_file(stg_p)
        else:
            data = http_get(session, url).content
            raw_sha, crop_sha = save_raw_and_stage(data, raw_p, stg_p, crop_bottom_px=24)
        m = eppo_meta.get(str(eid), {"caption": "", "author": ""})
        author_slug = re.sub(r"[^a-z0-9]+", "_", m["author"].lower()).strip("_") or "unknown"
        rows.append({
            "provider": "eppo_global_database",
            "source": "eppo_tylcv0_rem",
            "source_record_id": f"eppo_{eid}",
            "class_id": "yellow_leaf_curl",
            "domain": "field",
            "split_hint": "train_only",
            "split_block": f"eppo_tylcv0:{eid}",
            "oos_bucket": "",
            "pathogen_taxon": "Tomato yellow leaf curl virus",
            "host_taxon": "Solanum lycopersicum",
            "obs_id": "",
            "session_group": f"eppo_{author_slug}",
            "path": rel_path(stg_p),
            "sha256_raw": raw_sha,
            "sha256_cropped": crop_sha,
            "license": "EPPO Academic/Non-Commercial with attribution (Group B)",
            "attribution": f"EPPO Global Database TYLCV0 photo {eid} ({m['author']}; {m['caption']}; https://gd.eppo.int/taxon/TYLCV0/photos)",
        })
    assert len(rows) == 9
    print(f"  -> {len(rows)} EPPO candidates ready (metadata scraped for {len(eppo_meta)} total EPPO TYLCV0 photos).")
    return rows


def fetch_source_8_inat_eb(session: requests.Session, excluded_obs: set[str]) -> list[dict[str, str]]:
    print("[8/13] Fetching inat_alternaria_eb (species-level ONLY: A. tomatophila + A. solani)...")
    rows: list[dict[str, str]] = []
    seen_rec: set[str] = set()
    for taxon_name in ("Alternaria tomatophila", "Alternaria solani"):
        obs_list = _inat_query_observations(
            session,
            {
                "taxon_name": taxon_name,
                "photos": "true",
                "photo_license": "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa",
                "per_page": 200,
                "order_by": "id",
                "order": "desc",
            },
            max_pages=5,
        )
        for obs in obs_list:
            oid = str(obs["id"])
            if oid in excluded_obs:
                continue
            obs_taxon = str((obs.get("taxon") or {}).get("name") or "")
            if obs_taxon not in ("Alternaria tomatophila", "Alternaria solani"):
                continue
            user_login = str((obs.get("user") or {}).get("login") or "unknown")
            obs_date = str(obs.get("observed_on") or "nodate")
            sess_grp = f"inat_user_{user_login}_{obs_date}"
            tag = "tom" if "tomatophila" in obs_taxon else "sol"
            for ph in obs.get("photos") or []:
                lic = _inat_normalize_license(ph.get("license_code"))
                if lic not in ALLOWED_INAT_GROUP_AB:
                    continue
                pid = str(ph["id"])
                rec_id = f"{tag}_{oid}_{pid}"
                if rec_id in seen_rec:
                    continue
                seen_rec.add(rec_id)
                raw_p = RAW_DIR / "inat_alternaria_eb" / f"{rec_id}.jpg"
                stg_p = STAGED_DIR / "inat_alternaria_eb" / f"{rec_id}.jpg"
                if raw_p.exists() and stg_p.exists():
                    raw_sha, crop_sha = sha256_file(raw_p), sha256_file(stg_p)
                else:
                    url = _inat_photo_large_url(ph)
                    data = http_get(session, url).content
                    raw_sha, crop_sha = save_raw_and_stage(data, raw_p, stg_p)
                attr = str(ph.get("attribution") or f"iNaturalist user {user_login}, obs={oid}, photo={pid}, {lic.upper()}")
                rows.append({
                    "provider": "inaturalist",
                    "source": "inat_alternaria_eb",
                    "source_record_id": rec_id,
                    "class_id": "early_blight",
                    "domain": "field",
                    "split_hint": "train_or_val_select",
                    "split_block": f"inat_{oid}",
                    "oos_bucket": "",
                    "pathogen_taxon": obs_taxon,
                    "host_taxon": "Solanum lycopersicum",
                    "obs_id": oid,
                    "session_group": sess_grp,
                    "path": rel_path(stg_p),
                    "sha256_raw": raw_sha,
                    "sha256_cropped": crop_sha,
                    "license": lic.upper(),
                    "attribution": f"{attr} (https://www.inaturalist.org/observations/{oid})",
                })
    print(f"  -> {len(rows)} iNat Alternaria EB images ready.")
    return rows


def fetch_source_9_shabrina_potato(session: requests.Session) -> list[dict[str, str]]:
    print("[9/13] Fetching shabrina_potato_field_2024 (60/class x 3 disease classes = 180, train_only)...")
    ds = "Project-AgML/potato_leaf_disease_classification"
    target_labels = {0: "Bacteria", 1: "Fungi", 5: "Phytopthora"}
    by_label: dict[int, list[tuple[int, str]]] = defaultdict(list)
    total_rows = 3076
    for off in range(0, total_rows, 100):
        r = http_get(
            session,
            "https://datasets-server.huggingface.co/rows",
            params={"dataset": ds, "config": "default", "split": "train", "offset": off, "length": 100},
        )
        for item in r.json()["rows"]:
            lbl = int(item["row"]["label"])
            if lbl in target_labels:
                by_label[lbl].append((int(item["row_idx"]), str(item["row"]["image"]["src"])))
        time.sleep(0.15)

    rng = random.Random(LOCKED_SEED)
    rows: list[dict[str, str]] = []
    for lbl in (0, 1, 5):
        pool = sorted(by_label[lbl], key=lambda x: x[0])
        assert len(pool) >= 60, f"Potato label {lbl} has only {len(pool)} rows"
        chosen = sorted(rng.sample(pool, 60), key=lambda x: x[0])
        lbl_name = target_labels[lbl]
        for row_idx, img_url in chosen:
            rec_id = f"potato_{lbl_name.lower()}_{row_idx:05d}"
            raw_p = RAW_DIR / "shabrina_potato_field_2024" / f"{rec_id}.jpg"
            stg_p = STAGED_DIR / "shabrina_potato_field_2024" / f"{rec_id}.jpg"
            if raw_p.exists() and stg_p.exists():
                raw_sha, crop_sha = sha256_file(raw_p), sha256_file(stg_p)
            else:
                data = http_get(session, img_url).content
                raw_sha, crop_sha = save_raw_and_stage(data, raw_p, stg_p)
            rows.append({
                "provider": "huggingface_project_agml",
                "source": "shabrina_potato_field_2024",
                "source_record_id": rec_id,
                "class_id": "not_tomato_leaf",
                "domain": "field",
                "split_hint": "train_only",
                "split_block": "shabrina_potato_field_2024:train_cohort",
                "oos_bucket": "M",
                "pathogen_taxon": f"Potato_{lbl_name}",
                "host_taxon": "Solanum tuberosum",
                "obs_id": "",
                "session_group": f"shabrina_{lbl_name.lower()}",
                "path": rel_path(stg_p),
                "sha256_raw": raw_sha,
                "sha256_cropped": crop_sha,
                "license": "CC BY 4.0",
                "attribution": f"Shabrina et al. (2024), Potato Leaf Disease in Uncontrolled Environment (DOI 10.17632/ptz377bwb8.1 / HF {ds}, row {row_idx}), CC BY 4.0",
            })
    assert len(rows) == 180
    print(f"  -> {len(rows)} potato OOS-M images ready.")
    return rows


def fetch_source_10_makerere_ibean(session: requests.Session) -> list[dict[str, str]]:
    print("[10/13] Fetching makerere_ibean_field (40 angular_leaf_spot + 40 bean_rust = 80, val_calib_only)...")
    zip_path = RAW_DIR / "makerere_ibean_field" / "train.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        r = http_get(session, "https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/main/data/train.zip", timeout=120)
        zip_path.write_bytes(r.content)

    by_cls: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(zip_path) as zf:
        for name in sorted(zf.namelist()):
            low = name.lower()
            if not low.endswith((".jpg", ".jpeg", ".png")):
                continue
            if "angular_leaf_spot/" in low:
                by_cls["angular_leaf_spot"].append(name)
            elif "bean_rust/" in low:
                by_cls["bean_rust"].append(name)

        rng = random.Random(LOCKED_SEED)
        rows: list[dict[str, str]] = []
        for cls_name in ("angular_leaf_spot", "bean_rust"):
            pool = sorted(by_cls[cls_name])
            assert len(pool) >= 40, f"iBean {cls_name} has only {len(pool)} images"
            chosen = sorted(rng.sample(pool, 40))
            for member in chosen:
                stem = Path(member).stem
                rec_id = f"ibean_{cls_name}_{stem}"
                raw_p = RAW_DIR / "makerere_ibean_field" / f"{rec_id}.jpg"
                stg_p = STAGED_DIR / "makerere_ibean_field" / f"{rec_id}.jpg"
                if raw_p.exists() and stg_p.exists():
                    raw_sha, crop_sha = sha256_file(raw_p), sha256_file(stg_p)
                else:
                    data = zf.read(member)
                    raw_sha, crop_sha = save_raw_and_stage(data, raw_p, stg_p)
                rows.append({
                    "provider": "huggingface_makerere",
                    "source": "makerere_ibean_field",
                    "source_record_id": rec_id,
                    "class_id": "not_tomato_leaf",
                    "domain": "field",
                    "split_hint": "val_calib_only",
                    "split_block": "makerere_ibean_field:val_calib_cohort",
                    "oos_bucket": "M",
                    "pathogen_taxon": cls_name,
                    "host_taxon": "Phaseolus vulgaris",
                    "obs_id": "",
                    "session_group": f"makerere_{cls_name}",
                    "path": rel_path(stg_p),
                    "sha256_raw": raw_sha,
                    "sha256_cropped": crop_sha,
                    "license": "MIT",
                    "attribution": f"Makerere AI Lab iBean Dataset (HF AI-Lab-Makerere/beans, {member}), MIT",
                })
    assert len(rows) == 80
    print(f"  -> {len(rows)} iBean OOS-M images ready.")
    return rows


def fetch_source_11_inat_nontomato(session: requests.Session, excluded_obs: set[str]) -> list[dict[str, str]]:
    print("[11/13] Fetching inat_nontomato_leaf_spots (110 train_only vs 60 val_calib_only, disjoint taxon/obs/session)...")
    # Train taxa quotas sum to 110; val_calib taxa quotas sum to 60 (we fetch exact target + small buffer if needed, capped after QA)
    train_plan = [
        ("Cercospora beticola", "Beta vulgaris", 62),
        ("Pseudocercospora griseola", "Phaseolus vulgaris", 22),
        ("Cercospora capsici", "Capsicum annuum", 16),
        ("Alternaria cucumerina", "Cucumis/Cucurbita", 10),
    ]
    calib_plan = [
        ("Septoria apiicola", "Apium graveolens", 30),
        ("Pseudoperonospora cubensis", "Cucumis sativus", 30),
    ]

    rng = random.Random(LOCKED_SEED)
    used_obs: set[str] = set(excluded_obs)
    train_sessions: set[str] = set()
    calib_sessions: set[str] = set()
    rows: list[dict[str, str]] = []

    def _collect(plan: list[tuple[str, str, int]], split_hint: str, own_sessions: set[str], other_sessions: set[str]) -> list[dict[str, str]]:
        # First query all taxa in plan to gather eligible photos (1 photo per obs preferred for diversity, then extra photos if needed)
        collected: list[dict[str, str]] = []
        pools: dict[str, list[dict[str, Any]]] = {}
        for taxon, host, quota in plan:
            obs_list = _inat_query_observations(
                session,
                {
                    "taxon_name": taxon,
                    "photos": "true",
                    "photo_license": "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa",
                    "per_page": 200,
                    "order_by": "id",
                    "order": "desc",
                },
                max_pages=3,
            )
            elig: list[dict[str, Any]] = []
            for obs in obs_list:
                oid = str(obs["id"])
                if oid in used_obs:
                    continue
                user_login = str((obs.get("user") or {}).get("login") or "unknown")
                obs_date = str(obs.get("observed_on") or "nodate")
                sess_grp = f"inat_user_{user_login}_{obs_date}"
                if sess_grp in other_sessions:
                    continue
                for ph in obs.get("photos") or []:
                    lic = _inat_normalize_license(ph.get("license_code"))
                    if lic not in ALLOWED_INAT_GROUP_AB:
                        continue
                    elig.append({"obs": obs, "photo": ph, "lic": lic, "oid": oid, "sess": sess_grp, "taxon": taxon, "host": host})
            pools[taxon] = elig

        # Fill quotas; if a small taxon has fewer than its target, top up from the largest taxon in the same split
        deficit = 0
        chosen_items: list[dict[str, Any]] = []
        for idx_t, (taxon, host, quota) in enumerate(plan):
            elig = pools[taxon]
            # Sort deterministically by (obs_id, photo_id), pick 1 per obs first then additional if needed
            elig.sort(key=lambda x: (int(x["oid"]), int(x["photo"]["id"])))
            first_per_obs: list[dict[str, Any]] = []
            extra_photos: list[dict[str, Any]] = []
            seen_o: set[str] = set()
            for item in elig:
                if item["oid"] not in seen_o:
                    seen_o.add(item["oid"])
                    first_per_obs.append(item)
                else:
                    extra_photos.append(item)
            rng.shuffle(first_per_obs)
            rng.shuffle(extra_photos)
            ordered = first_per_obs + extra_photos
            take = ordered[:quota]
            if len(take) < quota:
                deficit += quota - len(take)
            chosen_items.extend(take)
            for it in take:
                used_obs.add(it["oid"])
                own_sessions.add(it["sess"])
            # Save remaining in pools for top-up
            taken_pids = {str(it["photo"]["id"]) for it in take}
            pools[taxon] = [it for it in ordered if str(it["photo"]["id"]) not in taken_pids]

        if deficit > 0:
            # Top up from remaining eligible photos in the SAME split taxa
            rem_all = [it for taxon, _, _ in plan for it in pools[taxon]]
            for it in rem_all:
                if deficit <= 0:
                    break
                if it["sess"] in other_sessions:
                    continue
                chosen_items.append(it)
                used_obs.add(it["oid"])
                own_sessions.add(it["sess"])
                deficit -= 1

        for it in chosen_items:
            oid = it["oid"]
            ph = it["photo"]
            pid = str(ph["id"])
            lic = it["lic"]
            taxon = it["taxon"]
            host = it["host"]
            sess_grp = it["sess"]
            tx_slug = re.sub(r"[^a-z]+", "_", taxon.lower()).strip("_")
            rec_id = f"{tx_slug}_{oid}_{pid}"
            raw_p = RAW_DIR / "inat_nontomato_leaf_spots" / split_hint / f"{rec_id}.jpg"
            stg_p = STAGED_DIR / "inat_nontomato_leaf_spots" / split_hint / f"{rec_id}.jpg"
            if raw_p.exists() and stg_p.exists():
                raw_sha, crop_sha = sha256_file(raw_p), sha256_file(stg_p)
            else:
                url = _inat_photo_large_url(ph)
                data = http_get(session, url).content
                raw_sha, crop_sha = save_raw_and_stage(data, raw_p, stg_p)
            user_login = str((it["obs"].get("user") or {}).get("login") or "unknown")
            attr = str(ph.get("attribution") or f"iNaturalist user {user_login}, obs={oid}, photo={pid}, {lic.upper()}")
            collected.append({
                "provider": "inaturalist",
                "source": "inat_nontomato_leaf_spots",
                "source_record_id": rec_id,
                "class_id": "not_tomato_leaf",
                "domain": "field",
                "split_hint": split_hint,
                "split_block": f"inat_{oid}",
                "oos_bucket": "M",
                "pathogen_taxon": taxon,
                "host_taxon": host,
                "obs_id": oid,
                "session_group": sess_grp,
                "path": rel_path(stg_p),
                "sha256_raw": raw_sha,
                "sha256_cropped": crop_sha,
                "license": lic.upper(),
                "attribution": f"{attr} (https://www.inaturalist.org/observations/{oid})",
            })
        return collected

    tr_rows = _collect(train_plan, "train_only", train_sessions, calib_sessions)
    ca_rows = _collect(calib_plan, "val_calib_only", calib_sessions, train_sessions)
    # Disjointness self-checks
    assert not ({r["obs_id"] for r in tr_rows} & {r["obs_id"] for r in ca_rows})
    assert not ({r["session_group"] for r in tr_rows} & {r["session_group"] for r in ca_rows})
    assert not ({r["pathogen_taxon"] for r in tr_rows} & {r["pathogen_taxon"] for r in ca_rows})
    rows.extend(tr_rows)
    rows.extend(ca_rows)
    print(f"  -> {len(tr_rows)} train_only + {len(ca_rows)} val_calib_only = {len(rows)} iNat non-tomato OOS-M images ready.")
    return rows


def fetch_source_12_deepweeds(session: requests.Session) -> list[dict[str, str]]:
    print("[12/13] Fetching deepweeds_field (20/class x 9 classes = 180, train_only)...")
    ds = "Project-AgML/DeepWeeds_classification"
    by_label: dict[int, list[tuple[int, str, str]]] = defaultdict(list)
    # Deterministic stride across shuffled 17,509-row dataset until every class 0..8 has >= 30 candidates
    for off in range(0, 17500, 350):
        r = http_get(
            session,
            "https://datasets-server.huggingface.co/rows",
            params={"dataset": ds, "config": "default", "split": "train", "offset": off, "length": 100},
        )
        for item in r.json()["rows"]:
            lbl = int(item["row"]["label"])
            sp = str(item["row"].get("species", f"weed_class_{lbl}"))
            by_label[lbl].append((int(item["row_idx"]), str(item["row"]["image"]["src"]), sp))
        if all(len(by_label[c]) >= 30 for c in range(9)):
            break
        time.sleep(0.15)

    rng = random.Random(LOCKED_SEED)
    rows: list[dict[str, str]] = []
    for lbl in range(9):
        pool = sorted(by_label[lbl], key=lambda x: x[0])
        assert len(pool) >= 20, f"DeepWeeds class {lbl} has only {len(pool)} candidates"
        chosen = sorted(rng.sample(pool, 20), key=lambda x: x[0])
        for row_idx, img_url, sp in chosen:
            rec_id = f"deepweeds_c{lbl}_{row_idx:05d}"
            raw_p = RAW_DIR / "deepweeds_field" / f"{rec_id}.jpg"
            stg_p = STAGED_DIR / "deepweeds_field" / f"{rec_id}.jpg"
            if raw_p.exists() and stg_p.exists():
                raw_sha, crop_sha = sha256_file(raw_p), sha256_file(stg_p)
            else:
                data = http_get(session, img_url).content
                raw_sha, crop_sha = save_raw_and_stage(data, raw_p, stg_p)
            rows.append({
                "provider": "huggingface_project_agml",
                "source": "deepweeds_field",
                "source_record_id": rec_id,
                "class_id": "not_tomato_leaf",
                "domain": "field",
                "split_hint": "train_only",
                "split_block": "deepweeds_field:train_cohort",
                "oos_bucket": "X",
                "pathogen_taxon": "",
                "host_taxon": sp,
                "obs_id": "",
                "session_group": f"deepweeds_c{lbl}",
                "path": rel_path(stg_p),
                "sha256_raw": raw_sha,
                "sha256_cropped": crop_sha,
                "license": "CC BY 4.0 / Apache-2.0",
                "attribution": f"Olsen et al. (2019), DeepWeeds (Scientific Reports 9:2058 / Zenodo 10.5281/zenodo.7939060 / HF {ds}, row {row_idx}), CC BY 4.0 / Apache-2.0",
            })
    assert len(rows) == 180
    print(f"  -> {len(rows)} DeepWeeds OOS-X images ready.")
    return rows


def fetch_source_13_inat_solanaceae_weeds(session: requests.Session, excluded_obs: set[str]) -> list[dict[str, str]]:
    print("[13/13] Fetching inat_solanaceae_weeds (130 train_only vs 70 val_calib_only, research-grade Group A)...")
    train_plan = [("Solanum nigrum", 65), ("Amaranthus retroflexus", 65)]
    calib_plan = [("Solanum dulcamara", 35), ("Datura stramonium", 35)]

    rng = random.Random(LOCKED_SEED)
    used_obs: set[str] = set(excluded_obs)
    train_sessions: set[str] = set()
    calib_sessions: set[str] = set()

    def _collect(plan: list[tuple[str, int]], split_hint: str, own_sessions: set[str], other_sessions: set[str]) -> list[dict[str, str]]:
        collected: list[dict[str, str]] = []
        for host, quota in plan:
            obs_list = _inat_query_observations(
                session,
                {
                    "taxon_name": host,
                    "quality_grade": "research",
                    "photos": "true",
                    "photo_license": "cc0,cc-by,cc-by-sa",
                    "per_page": 200,
                    "order_by": "id",
                    "order": "desc",
                },
                max_pages=2,
            )
            elig: list[dict[str, Any]] = []
            for obs in obs_list:
                oid = str(obs["id"])
                if oid in used_obs:
                    continue
                user_login = str((obs.get("user") or {}).get("login") or "unknown")
                obs_date = str(obs.get("observed_on") or "nodate")
                sess_grp = f"inat_user_{user_login}_{obs_date}"
                if sess_grp in other_sessions:
                    continue
                # Pick 1 photo per observation for maximum diversity
                for ph in obs.get("photos") or []:
                    lic = _inat_normalize_license(ph.get("license_code"))
                    if lic in ALLOWED_INAT_GROUP_A:
                        elig.append({"obs": obs, "photo": ph, "lic": lic, "oid": oid, "sess": sess_grp, "host": host})
                        break
            elig.sort(key=lambda x: int(x["oid"]))
            assert len(elig) >= quota, f"{host} has only {len(elig)} eligible research-grade Group A obs"
            chosen = sorted(rng.sample(elig, quota), key=lambda x: int(x["oid"]))
            host_slug = re.sub(r"[^a-z]+", "_", host.lower()).strip("_")
            for it in chosen:
                oid = it["oid"]
                ph = it["photo"]
                pid = str(ph["id"])
                lic = it["lic"]
                sess_grp = it["sess"]
                used_obs.add(oid)
                own_sessions.add(sess_grp)
                rec_id = f"{host_slug}_{oid}_{pid}"
                raw_p = RAW_DIR / "inat_solanaceae_weeds" / split_hint / f"{rec_id}.jpg"
                stg_p = STAGED_DIR / "inat_solanaceae_weeds" / split_hint / f"{rec_id}.jpg"
                if raw_p.exists() and stg_p.exists():
                    raw_sha, crop_sha = sha256_file(raw_p), sha256_file(stg_p)
                else:
                    url = _inat_photo_large_url(ph)
                    data = http_get(session, url).content
                    raw_sha, crop_sha = save_raw_and_stage(data, raw_p, stg_p)
                user_login = str((it["obs"].get("user") or {}).get("login") or "unknown")
                attr = str(ph.get("attribution") or f"iNaturalist user {user_login}, obs={oid}, photo={pid}, {lic.upper()}")
                collected.append({
                    "provider": "inaturalist",
                    "source": "inat_solanaceae_weeds",
                    "source_record_id": rec_id,
                    "class_id": "not_tomato_leaf",
                    "domain": "field",
                    "split_hint": split_hint,
                    "split_block": f"inat_{oid}",
                    "oos_bucket": "X",
                    "pathogen_taxon": "",
                    "host_taxon": host,
                    "obs_id": oid,
                    "session_group": sess_grp,
                    "path": rel_path(stg_p),
                    "sha256_raw": raw_sha,
                    "sha256_cropped": crop_sha,
                    "license": lic.upper(),
                    "attribution": f"{attr} (https://www.inaturalist.org/observations/{oid})",
                })
        return collected

    tr_rows = _collect(train_plan, "train_only", train_sessions, calib_sessions)
    ca_rows = _collect(calib_plan, "val_calib_only", calib_sessions, train_sessions)
    assert len(tr_rows) == 130 and len(ca_rows) == 70
    assert not ({r["obs_id"] for r in tr_rows} & {r["obs_id"] for r in ca_rows})
    assert not ({r["session_group"] for r in tr_rows} & {r["session_group"] for r in ca_rows})
    assert not ({r["host_taxon"] for r in tr_rows} & {r["host_taxon"] for r in ca_rows})
    rows = tr_rows + ca_rows
    print(f"  -> {len(tr_rows)} train_only + {len(ca_rows)} val_calib_only = {len(rows)} iNat Solanaceae weeds OOS-X images ready.")
    return rows


def render_contact_sheet(
    items: list[tuple[Path, str]],
    out_path: Path,
    *,
    cols: int = 5,
    tile_w: int = 280,
    tile_h: int = 240,
    label_h: int = 44,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(items)
    rows = math.ceil(n / cols)
    canvas = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for idx, (img_path, label) in enumerate(items):
        r, c = divmod(idx, cols)
        x0, y0 = c * tile_w, r * (tile_h + label_h)
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            im.thumbnail((tile_w - 6, tile_h - 6))
            ox = x0 + (tile_w - im.width) // 2
            oy = y0 + (tile_h - im.height) // 2
            canvas.paste(im, (ox, oy))
        draw.rectangle([x0, y0 + tile_h, x0 + tile_w, y0 + tile_h + label_h], fill=(15, 15, 15))
        draw.text((x0 + 4, y0 + tile_h + 3), label[:44], fill=(255, 255, 180), font=font)
        if len(label) > 44:
            draw.text((x0 + 4, y0 + tile_h + 20), label[44:88], fill=(200, 230, 255), font=font)
    canvas.save(out_path, format="PNG")


def build_all_qa_sheets() -> None:
    print("Building Visual QA contact sheets (<=25 tiles/sheet)...")
    with CANDIDATES_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_src: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)

    # (a) EPPO 9 candidates vs 9 EPPO holdouts side-by-side (2 sheets: 9 candidates + 9 holdouts clearly paired)
    eppo_meta = json.loads(EPPO_META_JSON.read_text(encoding="utf-8")) if EPPO_META_JSON.exists() else {}
    eppo_holdouts: list[tuple[Path, str]] = []
    with YLCV_HOLDOUT_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["source"] == "ylcv_eppo_tylcv0":
                eid = r["source_id"].replace("eppo_", "")
                m = eppo_meta.get(eid, {"author": "?", "caption": ""})
                eppo_holdouts.append((REPO_ROOT / r["path"], f"HOLD {eid} | {m['author'][:26]}\n{m['caption'][:42]}"))
    eppo_cands: list[tuple[Path, str]] = []
    for r in by_src["eppo_tylcv0_rem"]:
        eid = r["source_record_id"].replace("eppo_", "")
        m = eppo_meta.get(eid, {"author": "?", "caption": ""})
        eppo_cands.append((REPO_ROOT / r["path"], f"CAND {eid} | {m['author'][:26]}\n{m['caption'][:42]}"))
    # Combine 9 candidates (rows 1-3) + 9 holdouts (rows 4-6) in a 3-col high-res sheet (18 tiles <= 25)
    render_contact_sheet(
        eppo_cands + eppo_holdouts,
        SHEETS_DIR / "eppo_9cand_vs_9holdout.png",
        cols=3,
        tile_w=420,
        tile_h=300,
        label_h=48,
    )

    # Small sanity sheets for cropped/direct sources
    for src_name, sheet_name in [
        ("agmmu_v1_extension", "agmmu_bs_22.png"),
        ("digigreen_ylcv_rem", "digigreen_ylc_09.png"),
        ("us_extension_bs_galleries", "us_ext_bs_05.png"),
        ("ucipm_tylcv_field", "ucipm_ylc_11.png"),
    ]:
        items = [(REPO_ROOT / r["path"], f"{r['source_record_id']} ({r['split_hint']})") for r in by_src[src_name]]
        render_contact_sheet(items, SHEETS_DIR / sheet_name, cols=5, tile_w=300, tile_h=240)

    # Paginated sheets (<=25 tiles/sheet) for mandatory full Visual QA sources
    for src_name, prefix in [
        ("agmmu_v1_sls", "agmmu_sls"),
        ("inat_sls_new", "inat_sls"),
        ("inat_alternaria_eb", "inat_eb"),
        ("inat_nontomato_leaf_spots", "inat_nontomato"),
    ]:
        src_rows = by_src[src_name]
        per_sheet = 25
        for page_idx in range(0, len(src_rows), per_sheet):
            chunk = src_rows[page_idx : page_idx + per_sheet]
            items = [
                (
                    REPO_ROOT / r["path"],
                    f"{r['source_record_id']} | {r['split_hint'][:5]} {r['pathogen_taxon'][:18]}",
                )
                for r in chunk
            ]
            out_p = SHEETS_DIR / f"{prefix}_{(page_idx // per_sheet) + 1:02d}.png"
            render_contact_sheet(items, out_p, cols=5, tile_w=280, tile_h=230, label_h=40)
    print(f"Sheets written to {SHEETS_DIR}")


def run_fetch() -> None:
    session = make_session()
    excluded_obs = load_excluded_inat_obs_ids()
    print(f"Loaded {len(excluded_obs)} excluded iNat obs_ids from v3/v4/holdouts.")

    all_rows: list[dict[str, str]] = []
    agmmu_bs_rows, agmmu_sls_rows = fetch_sources_1_and_3_agmmu(session)
    all_rows.extend(agmmu_bs_rows)
    all_rows.extend(fetch_source_2_us_ext_bs(session))
    all_rows.extend(agmmu_sls_rows)
    sls_rows = fetch_source_4_inat_sls(session, excluded_obs)
    all_rows.extend(sls_rows)
    excluded_obs.update(r["obs_id"] for r in sls_rows if r["obs_id"])

    all_rows.extend(fetch_source_5_ucipm_ylc(session))
    all_rows.extend(fetch_source_6_digigreen_ylc(session))
    all_rows.extend(fetch_source_7_eppo_ylc(session))

    eb_rows = fetch_source_8_inat_eb(session, excluded_obs)
    all_rows.extend(eb_rows)
    excluded_obs.update(r["obs_id"] for r in eb_rows if r["obs_id"])

    all_rows.extend(fetch_source_9_shabrina_potato(session))
    all_rows.extend(fetch_source_10_makerere_ibean(session))

    nontom_rows = fetch_source_11_inat_nontomato(session, excluded_obs)
    all_rows.extend(nontom_rows)
    excluded_obs.update(r["obs_id"] for r in nontom_rows if r["obs_id"])

    all_rows.extend(fetch_source_12_deepweeds(session))
    all_rows.extend(fetch_source_13_inat_solanaceae_weeds(session, excluded_obs))

    # Global hard-block & schema self-checks
    for r in all_rows:
        assert r["sha256_raw"] and r["sha256_cropped"], f"Missing SHA in {r}"
        assert r["license"] and r["attribution"], f"Missing attribution/license in {r}"
        assert r["obs_id"] not in HARD_BLOCK_INAT_OBS_IDS, f"HARD BLOCK iNat {r['obs_id']}"
        assert Path(r["path"]).name not in HARD_BLOCK_DIGIGREEN_FILES, f"HARD BLOCK DigiGreen {r['path']}"
        if r["source"] == "eppo_tylcv0_rem":
            eid = int(r["source_record_id"].replace("eppo_", ""))
            assert eid not in HARD_BLOCK_EPPO_IDS

    STAGED_DIR.mkdir(parents=True, exist_ok=True)
    with CANDIDATES_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(all_rows)
    print(f"Wrote {len(all_rows)} candidate rows to {CANDIDATES_CSV}")


QA_DECISIONS_CSV = SCRATCH_ROOT / "qa_decisions_wave2.csv"

# Visually verified quarantine decisions across all 28 contact sheets (before any model predictions)
QA_QUARANTINE_REASONS: dict[str, dict[str, str]] = {
    "eppo_tylcv0_rem": {
        "eppo_10212": "same_plant_and_author_as_holdout_10213_camille_picard_israel_2019",
        "eppo_10608": "same_author_session_as_holdout_10607_10609_10611_salvatore_davino",
        "eppo_10612": "same_author_session_as_holdout_10607_10609_10611_salvatore_davino",
        "eppo_10613": "same_author_session_as_holdout_10607_10609_10611_salvatore_davino",
    },
    "agmmu_v1_sls": {
        "653933_1": "full_bush_distant",
        "653933_2": "minimal_symptoms_ambiguous",
        "653933_3": "minimal_symptoms_ambiguous",
        "715620_1": "large_necrotic_blotch_not_classic_sls",
        "715620_2": "minimal_symptoms_ambiguous",
        "753696_2": "full_bush_distant",
        "757642_1": "full_bush_distant",
        "757642_3": "full_bush_distant",
        "761337_1": "stem_only_no_leaf_spots",
        "763708_1": "full_bush_distant",
        "763708_2": "full_bush_distant",
        "763708_3": "full_bush_distant",
        "790223_1": "powdery_mildew_non_sls",
        "790223_2": "squash_leaf_non_tomato",
        "798963_1": "full_bush_distant",
        "798963_2": "full_bush_distant",
        "798963_3": "full_bush_distant",
        "798963_4": "harvested_fruit_kitchen_non_leaf",
        "798963_5": "full_bush_distant",
        "798963_6": "full_bush_distant",
        "798963_7": "harvested_fruit_kitchen_non_leaf",
        "798963_8": "full_bush_distant",
        "798963_9": "full_bush_distant",
        "801929_1": "full_bush_distant",
        "801929_2": "full_bush_distant",
        "805185_2": "full_bush_distant",
        "806723_4": "garden_row_distant",
        "811299_1": "dead_shriveled_leaf_unusable",
        "811299_3": "cucurbit_powdery_mildew_non_tomato",
        "819445_1": "full_bush_distant",
        "832851_2": "pepper_leaf_non_tomato",
        "832851_3": "pepper_leaf_non_tomato",
        "843097_1": "full_bush_distant",
        "843707_2": "maple_powdery_mildew_non_tomato",
        "843806_2": "full_plant_with_red_ruler_text",
        "858171_1": "full_bush_overhead_cage",
        "858171_2": "full_bush_overhead_cage",
        "858171_3": "full_bush_overhead_cage",
        "868898_2": "seedling_on_soil_distant",
        "873743_1": "full_plant_distant_yellowing",
        "873743_2": "full_plant_distant_yellowing",
    },
    "inat_sls_new": {
        "inat_319006211_576602900": "microscope_spore_shot",
        "inat_317899695_574488014": "hand_dead_leaf_ambiguous",
        "inat_317899695_574488227": "fruit_and_hand_dominant",
        "inat_317899695_574488501": "hand_dominant_minimal_spots",
        "inat_134474715_229218689": "green_fruit_dominant",
        "inat_134474715_229218892": "green_fruit_dominant",
        "inat_88322185_145711089": "macro_transilluminated_stem",
        "inat_88322185_145711093": "macro_transilluminated_microscope_style",
        "inat_88322185_145711097": "macro_transilluminated_microscope_style",
        "inat_88322185_145711111": "macro_transilluminated_microscope_style",
        "inat_61533714_98477099": "spider_mite_like_stippling_ambiguous",
        "inat_61533714_98477078": "minimal_symptoms_ambiguous",
        "inat_56794445_90533818": "non_tomato_broadleaf_host",
        "inat_55460187_88313744": "wild_solanum_spiny_weed_non_tomato",
        "inat_55460187_88313778": "wild_solanum_spiny_weed_non_tomato",
        "inat_55460187_88313802": "wild_solanum_spiny_weed_non_tomato",
        "inat_27526402_42837061": "full_bush_distant",
        "inat_27462862_42732181": "fruit_cluster_dominant",
    },
    "inat_alternaria_eb": {
        "tom_375173434_685828731": "microscope_extreme_macro",
        "tom_375173434_685828773": "microscope_extreme_macro",
        "tom_375173434_685828826": "microscope_extreme_macro",
        "tom_317177599_573115240": "microscope_spore_shot",
        "tom_330094159_598494056": "yellow_leaf_no_clear_eb_rings",
        "tom_297249482_535318741": "distant_canopy",
        "tom_231342059_410874929": "small_white_spots_looks_like_sls",
        "tom_129868551_220762003": "distant_canopy",
        "sol_411539147_757101333": "potato_field_non_tomato",
        "sol_411539147_757101339": "potato_field_non_tomato",
        "sol_411539147_757101341": "potato_field_non_tomato",
        "sol_408899934_751723710": "potato_field_non_tomato",
        "sol_408899934_751723785": "potato_field_non_tomato",
        "sol_408899934_751723803": "potato_field_non_tomato",
        "sol_408232422_750372072": "fruit_only",
        "sol_394397954_723037855": "lab_potted_seedlings_distant",
        "sol_389758330_713964800": "small_spots_ambiguous",
        "sol_389758330_713964812": "loupe_circle_small_spots",
        "sol_389040900_712572622": "microscope_spore_shot",
        "sol_389040900_712572662": "microscope_spore_shot",
        "sol_388469987_711477078": "potato_leaf_non_tomato",
        "sol_388469987_711476999": "potato_leaf_non_tomato",
        "sol_388469987_711476968": "potato_leaf_non_tomato",
        "sol_388469987_711476979": "potato_leaf_non_tomato",
        "sol_341196316_621073677": "potato_leaf_non_tomato",
        "sol_321613588_581664176": "potato_leaf_non_tomato",
        "sol_321613588_584894335": "potato_field_non_tomato",
        "sol_307609550_554862384": "fruit_and_stem_only",
        "sol_307609550_554862397": "stem_only",
        "sol_307609550_554862376": "stem_only",
        "sol_307609550_554862423": "stem_only",
        "sol_307609550_554862381": "stem_only",
        "sol_307609550_554862456": "loupe_circle_macro",
        "sol_307609550_554862474": "loupe_circle_macro",
        "sol_307609550_554862458": "loupe_circle_macro",
        "sol_307609550_554862494": "loupe_circle_macro",
        "sol_307609550_554862476": "loupe_circle_macro",
        "sol_307609550_554862489": "green_fruit_only",
        "sol_306949637_553594483": "pepper_or_non_tomato_leaf",
        "sol_302546688_545258529": "rotten_fruit_only",
        "sol_295690096_532337549": "non_tomato_leaf",
        "sol_295690096_532337508": "non_tomato_leaf",
        "sol_295690096_532337467": "non_tomato_leaf",
        "sol_295690096_532337506": "non_tomato_leaf",
        "sol_250434547_447893977": "potato_leaf_non_tomato",
        "sol_250434547_447893980": "potato_field_non_tomato",
        "sol_250434547_447893985": "potato_field_non_tomato",
        "sol_244220232_435609879": "brassica_weed_non_tomato",
        "sol_244220232_435609922": "brassica_weed_non_tomato",
        "sol_244220232_435609875": "brassica_flower_non_tomato",
        "sol_244220232_435610001": "microscope_spore_shot",
        "sol_244220232_435610045": "microscope_spore_shot",
        "sol_244220232_435610112": "microscope_spore_shot",
        "sol_244220232_438157606": "microscope_spore_shot",
        "sol_244220232_438157623": "microscope_spore_shot",
        "sol_242373357_432095703": "fruit_plate_only",
        "sol_203395683_359353549": "tiny_white_edema_not_eb_rings",
        "sol_203395683_359353545": "tiny_white_edema_not_eb_rings",
        "sol_203395683_359353556": "tiny_white_edema_not_eb_rings",
        "sol_203395683_359353566": "tiny_white_edema_not_eb_rings",
        "sol_203395683_359353572": "tiny_white_edema_not_eb_rings",
        "sol_203395683_359353494": "tiny_white_edema_not_eb_rings",
        "sol_202179157_357026810": "stem_canker_only",
        "sol_192863048_338667484": "microscope_spore_shot",
        "sol_192863048_338667486": "microscope_spore_shot",
        "sol_192863048_338667497": "herbarium_white_sheet",
        "sol_192863048_338667496": "herbarium_white_sheet",
        "sol_192863048_338667513": "distant_canopy",
        "sol_192863048_338667526": "distant_canopy",
        "sol_183133408_319443564": "fruit_rot_only",
        "sol_181808987_316871039": "soil_extreme_macro",
        "sol_181808987_316872719": "microscope_spore_shot",
        "sol_181808987_316872715": "microscope_spore_shot",
        "sol_181808987_316872744": "microscope_spore_shot",
        "sol_181808987_316872743": "microscope_spore_shot",
        "sol_181808987_316872824": "microscope_spore_shot",
        "sol_178810114_311211564": "distant_canopy",
        "sol_178784620_311161057": "small_specks_looks_like_bs_not_eb",
        "sol_178784620_311161085": "small_specks_looks_like_bs_not_eb",
        "sol_178784620_311161122": "small_specks_looks_like_bs_not_eb",
        "sol_169176042_293275791": "petiole_base_tiny_spot",
        "sol_153128852_264437920": "rotten_fruit_only",
        "sol_153128852_264438011": "rotten_fruit_only",
        "sol_139354570_238455031": "small_spots_ambiguous",
        "sol_139354570_238455036": "distant_small_spots_ambiguous",
        "sol_139354570_238455041": "full_plant_distant",
        "sol_139354570_238455046": "greenhouse_exterior_non_leaf",
        "sol_130324446_221616676": "eggplant_fruit_only",
        "sol_130324446_221618299": "eggplant_fruit_only",
        "sol_130324446_221618326": "microscope_spore_shot",
        "sol_130324446_221618332": "microscope_spore_shot",
        "sol_130324446_221618328": "microscope_spore_shot",
        "sol_130324446_221618331": "microscope_spore_shot",
        "sol_130324446_221618333": "microscope_spore_shot",
        "sol_130324446_221618339": "microscope_spore_shot",
        "sol_130324446_221618346": "microscope_spore_shot",
        "sol_130324446_221618349": "microscope_spore_shot",
        "sol_130324446_221618352": "microscope_spore_shot",
        "sol_130324446_221618353": "microscope_spore_shot",
        "sol_130324446_221618357": "microscope_spore_shot",
        "sol_130324446_221618359": "microscope_spore_shot",
        "sol_130324446_221618365": "microscope_spore_shot",
        "sol_128551488_218363615": "bell_pepper_fruit_only",
        "sol_128551488_218367460": "microscope_spore_shot",
        "sol_128551488_218367459": "microscope_spore_shot",
        "sol_128551488_218367461": "microscope_spore_shot",
        "sol_128551488_218367462": "microscope_spore_shot",
        "sol_128551488_218367466": "microscope_spore_shot",
        "sol_128551488_218367468": "microscope_spore_shot",
        "sol_128551488_218367471": "microscope_spore_shot",
        "sol_128551488_218367476": "microscope_spore_shot",
        "sol_128551488_218367474": "microscope_spore_shot",
        "sol_128551488_218367478": "microscope_spore_shot",
        "sol_128551488_218367477": "microscope_spore_shot",
        "sol_128551488_218367479": "microscope_spore_shot",
        "sol_128551488_218367486": "microscope_spore_shot",
        "sol_128551488_219011113": "microscope_spore_shot",
        "sol_128551488_219011109": "microscope_spore_shot",
        "sol_128551488_219011115": "microscope_spore_shot",
        "sol_128551488_219011118": "microscope_spore_shot",
        "sol_128551488_219011116": "microscope_spore_shot",
        "sol_128551488_219011114": "microscope_spore_shot",
        "sol_128551488_219011131": "microscope_spore_shot",
        "sol_128551488_219011140": "microscope_spore_shot",
        "sol_110710000_186804967": "microscope_spore_shot",
        "sol_110710000_186804977": "microscope_spore_shot",
        "sol_110710000_186804964": "microscope_spore_shot",
        "sol_110710000_186804982": "microscope_spore_shot",
        "sol_110710000_186804943": "microscope_spore_shot",
        "sol_110710000_186804960": "microscope_spore_shot",
        "sol_82551986_135500040": "underside_faint_ambiguous",
        "sol_74535003_121827052": "distant_healthy_looking",
        "sol_74535003_121827068": "healthy_looking_no_clear_eb",
        "sol_62025920_99326959": "potato_field_non_tomato",
        "sol_62025920_99326981": "potato_field_non_tomato",
        "sol_62025920_99327009": "potato_field_non_tomato",
        "sol_61981421_99246580": "potato_tuber_kitchen",
        "sol_45449193_72069297": "purple_blotches_ambiguous",
        "sol_45449193_72069309": "purple_blotches_ambiguous",
        "sol_45449193_72069432": "flowers_and_stem_non_lesion",
        "sol_44173069_70034946": "potato_leaf_small_spots_non_tomato",
        "sol_44173069_70034977": "potato_leaf_small_spots_non_tomato",
        "sol_44173069_70035007": "potato_leaf_small_spots_non_tomato",
        "sol_42901403_68122947": "potato_leaf_non_tomato",
        "sol_42369977_67271942": "potato_leaf_non_tomato",
        "sol_42369977_67271950": "potato_leaf_non_tomato",
        "sol_42369977_67271960": "potato_leaf_non_tomato",
        "sol_42369977_67271969": "leaf_edge_extreme_macro",
        "sol_42369977_67271979": "microscope_macro_on_white",
        "sol_42369977_67271987": "potato_leaf_non_tomato",
        "sol_37427306_59331436": "microscope_spore_shot",
        "sol_34553917_54384163": "bean_pod_non_tomato",
        "sol_31267702_48923280": "distant_canopy",
        "sol_31267702_48923606": "distant_canopy",
        "sol_27526421_42837111": "green_fruit_only",
        "sol_27526421_42837093": "green_fruit_only",
    },
    "inat_nontomato_leaf_spots": {
        "pseudocercospora_griseola_319006216_576602907": "microscope_spore_shot",
        "pseudocercospora_griseola_203293315_359149240": "microscope_spore_shot",
        "pseudocercospora_griseola_149971738_258513905": "microscope_macro_synnemata",
        "pseudocercospora_griseola_149971738_258513941": "petri_dish_culture",
        "pseudocercospora_griseola_149971738_258513915": "microscope_macro_synnemata",
        "pseudocercospora_griseola_149971738_258513942": "petri_dish_culture",
        "cercospora_capsici_378243868_691763400": "microscope_spore_shot",
        "cercospora_capsici_397605465_736258339": "microscope_loupe_circle",
        "alternaria_cucumerina_319069726_576729705": "microscope_spore_shot",
        "alternaria_cucumerina_319069726_576729725": "microscope_spore_shot",
        "alternaria_cucumerina_319069726_576729783": "microscope_extreme_macro",
        "septoria_apiicola_270841424_487128948": "microscope_extreme_macro_pycnidia",
        "septoria_apiicola_68433084_110806188": "microscope_extreme_macro_pycnidia",
        "pseudoperonospora_cubensis_187536079_327982424": "microscope_slide_shot",
        "pseudoperonospora_cubensis_20771878_32032724": "microscope_sporangiophore_shot",
        "pseudoperonospora_cubensis_187536074_327980661": "microscope_transilluminated_slide",
    },
}


def write_qa_decisions() -> None:
    with CANDIDATES_CSV.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Verify every quarantined ID in QA_QUARANTINE_REASONS actually matches a fetched record
    present_by_src: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        present_by_src[r["source"]].add(r["source_record_id"])
    for src, qmap in QA_QUARANTINE_REASONS.items():
        unknown = set(qmap) - present_by_src[src]
        assert not unknown, f"Unknown record IDs in QA_QUARANTINE_REASONS[{src}]: {sorted(unknown)}"

    out_fields = [*CSV_FIELDS, "qa_verdict", "qa_reason"]
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"fetched": 0, "kept": 0, "quarantined": 0})
    out_rows: list[dict[str, str]] = []
    for r in rows:
        src = r["source"]
        rec_id = r["source_record_id"]
        reason = QA_QUARANTINE_REASONS.get(src, {}).get(rec_id, "")
        verdict = "QUARANTINE" if reason else "KEEP"
        if not reason:
            reason = "visual_qa_pass" if src in QA_QUARANTINE_REASONS or src in (
                "agmmu_v1_extension", "us_extension_bs_galleries", "ucipm_tylcv_field", "digigreen_ylcv_rem"
            ) else "stratified_pool_pass"
        counts[src]["fetched"] += 1
        counts[src]["kept" if verdict == "KEEP" else "quarantined"] += 1
        out_rows.append({**r, "qa_verdict": verdict, "qa_reason": reason})

    with QA_DECISIONS_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out_fields)
        w.writeheader()
        w.writerows(out_rows)

    print(f"Wrote {len(out_rows)} QA decision rows to {QA_DECISIONS_CSV}")
    tot_f = tot_k = tot_q = 0
    for src, c in counts.items():
        tot_f += c["fetched"]
        tot_k += c["kept"]
        tot_q += c["quarantined"]
        print(f"  {src:30s}: fetched={c['fetched']:4d}  kept={c['kept']:4d}  quarantined={c['quarantined']:4d}")
    print(f"  {'TOTAL':30s}: fetched={tot_f:4d}  kept={tot_k:4d}  quarantined={tot_q:4d}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--sheets", action="store_true")
    ap.add_argument("--apply-qa", action="store_true")
    args = ap.parse_args()
    if args.fetch:
        run_fetch()
    if args.sheets:
        build_all_qa_sheets()
    if args.apply_qa:
        write_qa_decisions()
    if not (args.fetch or args.sheets or args.apply_qa):
        run_fetch()
        build_all_qa_sheets()
        write_qa_decisions()


if __name__ == "__main__":
    main()
