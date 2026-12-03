"""Generate self-contained 3-cell Colab notebook and helpers for G2-Leaf v4.2 Option (c) pilot."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard

RUN_ID = "g2-leaf-v4-2-20261203"
BASE_DATA_RUN_ID = "g2-leaf-v4-1-20261201"
BASE_DATA_ZIP_NAME = "g2-leaf-v4-1-data.zip"
OVERLAY_ZIP_NAME = "g2-leaf-v4-2-overlay.zip"
DEFAULT_WORKDIR = "/content/g2-leaf-v4-2-run"
CTRL_EXPERIMENT = "G2_v4_2_ctrl_v4base"
TREAT_EXPERIMENT = "G2_v4_2_treat_bs_loss"

CTRL_HARD_PAIRS: tuple[tuple[str, str], ...] = (
    ("late_blight", "early_blight"),
    ("early_blight", "late_blight"),
    ("bacterial_spot", "septoria_leaf_spot"),
    ("septoria_leaf_spot", "bacterial_spot"),
    ("early_blight", "bacterial_spot"),
    ("bacterial_spot", "early_blight"),
)
OPTION_2B_HARD_PAIRS: tuple[tuple[str, str], ...] = (
    ("late_blight", "early_blight"),
    ("early_blight", "late_blight"),
    ("bacterial_spot", "septoria_leaf_spot"),
    ("septoria_leaf_spot", "bacterial_spot"),
    ("early_blight", "bacterial_spot"),
    ("bacterial_spot", "early_blight"),
    ("bacterial_spot", "spider_mites"),
    ("bacterial_spot", "healthy"),
    ("bacterial_spot", "late_blight"),
)
OPTION_2B_HARD_PAIR_WEIGHTS: tuple[float, ...] = (
    0.12,
    0.12,
    0.2,
    0.12,
    0.12,
    0.2,
    0.12,
    0.12,
    0.12,
)
EXPECTED_COUNTS: dict[str, int] = {
    "train": 14658,
    "val_select": 1493,
    "val_calib": 1592,
}
ALLOWED_DIFF_KEYS = frozenset(
    {"hard_pairs", "hard_pair_weight", "hard_pair_reduction", "hard_pair_weights"}
)
BG_POOL_EXPECTED_COUNT = 557
OOS_STRESS_EXPECTED_COUNT = 55
L4_CU_PER_HOUR = 2.4

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REPO_ROOT = Path(__file__).resolve().parents[3]
_PROGRESS_DIR = Path(__file__).resolve().parent
DEFAULT_BUNDLE_HASHES_PATH = _REPO_ROOT / ".scratch" / RUN_ID / "bundle/bundle-hashes.json"
DEFAULT_NOTEBOOK_PATH = _PROGRESS_DIR / "g2-leaf-v4-2-pilot-colab.ipynb"
DEFAULT_DRIVE_STAGING_DIR = _REPO_ROOT / ".scratch" / RUN_ID / "drive-staging" / RUN_ID


def _is_finite_number(value: Any) -> TypeGuard[int | float]:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def _is_strict_int(value: Any) -> TypeGuard[int]:
    return type(value) is int


def _sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".pending")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _normalize_pairs(raw: Any, label: str) -> tuple[tuple[str, str], ...]:
    if not isinstance(raw, list) or not all(
        isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in raw
    ):
        raise ValueError(f"{label}: hard_pairs must be a list of [src, dst] pairs")
    pairs = tuple((str(pair[0]), str(pair[1])) for pair in raw)
    if len(set(pairs)) != len(pairs):
        raise ValueError(f"{label}: duplicate pairs in hard_pairs")
    return pairs


def validate_v4_2_registration_preflight(reg: dict[str, Any]) -> None:
    """Validate G2-Leaf v4.2 Option (c) single-variable registration invariants."""
    if not isinstance(reg, dict):
        raise TypeError("registration must be a dict")
    if reg.get("run_mode") != "v4-2-option-c-pilot":
        raise ValueError(
            f"Invalid run_mode={reg.get('run_mode')!r}; expected 'v4-2-option-c-pilot'"
        )
    if type(reg.get("promotion_eligible")) is not bool or reg["promotion_eligible"] is not False:
        raise ValueError(
            f"registration.promotion_eligible must be False, got {reg.get('promotion_eligible')!r}"
        )
    counts = reg.get("counts")
    if (
        not isinstance(counts, dict)
        or set(counts.keys()) != set(EXPECTED_COUNTS.keys())
        or any(
            not _is_strict_int(counts[k]) or counts[k] != expected
            for k, expected in EXPECTED_COUNTS.items()
        )
    ):
        raise ValueError(f"registration.counts={counts!r}; expected {EXPECTED_COUNTS!r}")

    experiments = reg.get("experiments")
    if not isinstance(experiments, dict):
        raise TypeError("registration.experiments must be a dict")
    for exp_id in (CTRL_EXPERIMENT, TREAT_EXPERIMENT):
        if exp_id not in experiments or not isinstance(experiments[exp_id], dict):
            raise ValueError(f"Missing experiment dict {exp_id!r} in registration.experiments")

    ctrl = experiments[CTRL_EXPERIMENT]
    treat = experiments[TREAT_EXPERIMENT]

    all_keys = (set(ctrl) | set(treat)) - {"name", "model_version"}
    diff_keys = {k for k in all_keys if ctrl.get(k) != treat.get(k)}
    if diff_keys != ALLOWED_DIFF_KEYS:
        raise ValueError(
            f"Control vs Treatment diff keys={sorted(diff_keys)}; "
            f"expected exact 4 keys {sorted(ALLOWED_DIFF_KEYS)}"
        )

    for exp_id, cfg in ((CTRL_EXPERIMENT, ctrl), (TREAT_EXPERIMENT, treat)):
        if not _is_strict_int(cfg.get("pilot_epochs")) or cfg["pilot_epochs"] != 8:
            raise ValueError(f"{exp_id}: pilot_epochs must be 8, got {cfg.get('pilot_epochs')!r}")
        if not _is_strict_int(cfg.get("epochs")) or cfg["epochs"] != 30:
            raise ValueError(f"{exp_id}: epochs must be 30, got {cfg.get('epochs')!r}")
        if type(cfg.get("verify_hashes")) is not bool or cfg["verify_hashes"] is not True:
            raise ValueError(f"{exp_id}: verify_hashes must be True, got {cfg.get('verify_hashes')!r}")

    ctrl_pairs = _normalize_pairs(ctrl.get("hard_pairs"), CTRL_EXPERIMENT)
    if ctrl_pairs != CTRL_HARD_PAIRS:
        raise ValueError(f"{CTRL_EXPERIMENT}: hard_pairs must match 6 v4 pairs, got {ctrl_pairs!r}")
    if ctrl.get("hard_pair_reduction") != "concat_mean":
        raise ValueError(
            f"{CTRL_EXPERIMENT}: hard_pair_reduction must be 'concat_mean', "
            f"got {ctrl.get('hard_pair_reduction')!r}"
        )
    if not _is_finite_number(ctrl.get("hard_pair_weight")) or abs(float(ctrl["hard_pair_weight"]) - 0.08) > 1e-12:
        raise ValueError(
            f"{CTRL_EXPERIMENT}: hard_pair_weight must be 0.08, got {ctrl.get('hard_pair_weight')!r}"
        )
    if ctrl.get("hard_pair_weights") is not None:
        raise ValueError(
            f"{CTRL_EXPERIMENT}: hard_pair_weights must be None, got {ctrl.get('hard_pair_weights')!r}"
        )

    treat_pairs = _normalize_pairs(treat.get("hard_pairs"), TREAT_EXPERIMENT)
    if treat_pairs != OPTION_2B_HARD_PAIRS:
        raise ValueError(
            f"{TREAT_EXPERIMENT}: hard_pairs must match 9 Option 2b pairs, got {treat_pairs!r}"
        )
    if treat.get("hard_pair_reduction") != "batch_mean":
        raise ValueError(
            f"{TREAT_EXPERIMENT}: hard_pair_reduction must be 'batch_mean', "
            f"got {treat.get('hard_pair_reduction')!r}"
        )
    if not _is_finite_number(treat.get("hard_pair_weight")) or float(treat["hard_pair_weight"]) != 0.0:
        raise ValueError(
            f"{TREAT_EXPERIMENT}: hard_pair_weight must be 0.0, got {treat.get('hard_pair_weight')!r}"
        )
    raw_weights = treat.get("hard_pair_weights")
    if (
        not isinstance(raw_weights, list)
        or len(raw_weights) != len(OPTION_2B_HARD_PAIR_WEIGHTS)
        or any(not _is_finite_number(w) for w in raw_weights)
        or any(
            abs(float(actual) - expected) > 1e-12
            for actual, expected in zip(raw_weights, OPTION_2B_HARD_PAIR_WEIGHTS, strict=True)
        )
    ):
        raise ValueError(
            f"{TREAT_EXPERIMENT}: hard_pair_weights={raw_weights!r}; "
            f"expected {list(OPTION_2B_HARD_PAIR_WEIGHTS)!r}"
        )


def validate_stage_resume_gate(
    stage: str,
    gate_path: Path | None,
    *,
    expected_manifest_sha: str | None = None,
    expected_ckpt_shas: Mapping[str, str] | None = None,
) -> tuple[bool, int | None]:
    """Validate stage name and cryptographically bound GO gate JSON before resuming."""
    if stage == "pilot_ep8":
        return False, 8
    if stage == "mid_ep16":
        prev_epoch, stop_after = 8, 16
    elif stage == "full_ep30":
        prev_epoch, stop_after = 16, None
    else:
        raise ValueError(
            f"Unknown stage={stage!r}; expected one of ('pilot_ep8', 'mid_ep16', 'full_ep30')"
        )
    if gate_path is None or not gate_path.is_file():
        raise RuntimeError(
            f"STAGE GATE: missing required gate verdict file for {stage}: {gate_path}"
        )
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if not isinstance(gate, dict):
        raise TypeError(f"STAGE GATE: {gate_path} must contain a JSON object")
    verdict = gate.get("verdict")
    if verdict != "GO":
        raise RuntimeError(
            f"STAGE GATE: {stage} blocked because {gate_path.name} has verdict={verdict!r} (must be 'GO')"
        )
    nested = gate.get("gates")
    if not isinstance(nested, dict) or nested.get("verdict") != "GO":
        raise RuntimeError(
            f"STAGE GATE: {stage} blocked because {gate_path.name} missing/non-GO 'gates' object"
        )
    if type(gate.get("replay_mode")) is not bool or gate["replay_mode"] is not False:
        raise RuntimeError(
            f"STAGE GATE: {stage} blocked because replay_mode={gate.get('replay_mode')!r} (must be False)"
        )
    gate_epoch = gate.get("expected_epoch")
    if not _is_strict_int(gate_epoch) or gate_epoch != prev_epoch:
        raise RuntimeError(
            f"STAGE GATE: {stage} requires expected_epoch={prev_epoch}, got {gate_epoch!r}"
        )
    manifest_sha = gate.get("manifest_sha256")
    if not isinstance(manifest_sha, str) or not _SHA256_RE.match(manifest_sha.strip().lower()):
        raise RuntimeError(
            f"STAGE GATE: {gate_path.name} missing valid 64-hex manifest_sha256: {manifest_sha!r}"
        )
    if (
        expected_manifest_sha is not None
        and manifest_sha.strip().lower() != expected_manifest_sha.strip().lower()
    ):
        raise RuntimeError(
            f"STAGE GATE: manifest_sha256 mismatch ({manifest_sha!r} != {expected_manifest_sha!r})"
        )
    checkpoints = gate.get("checkpoints")
    if not isinstance(checkpoints, dict):
        raise TypeError(f"STAGE GATE: {gate_path.name} missing 'checkpoints' binding")
    bound_shas: dict[str, str] = {}
    for role in ("control", "treatment"):
        entry = checkpoints.get(role)
        if not isinstance(entry, dict):
            raise TypeError(f"STAGE GATE: checkpoints.{role} missing in {gate_path.name}")
        ckpt_sha = entry.get("checkpoint_sha256")
        if not isinstance(ckpt_sha, str) or not _SHA256_RE.match(ckpt_sha.strip().lower()):
            raise RuntimeError(
                f"STAGE GATE: checkpoints.{role}.checkpoint_sha256 invalid: {ckpt_sha!r}"
            )
        entry_ep = entry.get("epoch")
        if not _is_strict_int(entry_ep) or entry_ep != prev_epoch:
            raise RuntimeError(
                f"STAGE GATE: checkpoints.{role}.epoch={entry_ep!r} != {prev_epoch}"
            )
        bound_shas[role] = ckpt_sha.strip().lower()
    if expected_ckpt_shas is not None:
        for role, exp_id in (("control", CTRL_EXPERIMENT), ("treatment", TREAT_EXPERIMENT)):
            actual = expected_ckpt_shas.get(role)
            if actual is None:
                actual = expected_ckpt_shas.get(exp_id)
            if actual is not None and actual.strip().lower() != bound_shas[role]:
                raise RuntimeError(
                    f"STAGE GATE: {role} checkpoint_sha256 mismatch "
                    f"({actual.strip().lower()} != {bound_shas[role]})"
                )
    return True, stop_after


def run_streaming_command(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    log_path: Path,
) -> int:
    """Run a subprocess unbuffered, teeing every line live to stdout and log_path."""
    run_env = dict(os.environ if env is None else env)
    run_env["PYTHONUNBUFFERED"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            list(cmd),
            cwd=cwd,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_file.write(line)
            log_file.flush()
            print(line, end="", flush=True)
        return int(proc.wait())


def _extract_archive_specs(bundle_hashes: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_base = bundle_hashes.get("base_data_zip") or bundle_hashes.get("base_data_archive")
    if not isinstance(raw_base, Mapping):
        raise TypeError("bundle-hashes.json missing 'base_data_zip' metadata")
    raw_overlay = bundle_hashes.get("overlay_zip")
    if not isinstance(raw_overlay, Mapping):
        raise TypeError("bundle-hashes.json missing 'overlay_zip' metadata")

    base_name = str(raw_base.get("filename") or raw_base.get("name") or BASE_DATA_ZIP_NAME)
    base_rel = str(
        raw_base.get("drive_relpath") or f"TomatoAI/{BASE_DATA_RUN_ID}/{base_name}"
    )
    base_bytes = int(raw_base.get("bytes") if "bytes" in raw_base else raw_base["total_bytes"])
    base_sha = str(raw_base["sha256"]).strip().lower()

    overlay_name = str(raw_overlay.get("name") or raw_overlay.get("filename") or OVERLAY_ZIP_NAME)
    overlay_rel = str(
        raw_overlay.get("drive_relpath") or f"TomatoAI/{RUN_ID}/{overlay_name}"
    )
    overlay_bytes = int(
        raw_overlay.get("bytes") if "bytes" in raw_overlay else raw_overlay["total_bytes"]
    )
    overlay_sha = str(raw_overlay["sha256"]).strip().lower()

    for label, sha, size in (
        ("base_data_zip", base_sha, base_bytes),
        ("overlay_zip", overlay_sha, overlay_bytes),
    ):
        if not _SHA256_RE.match(sha):
            raise ValueError(f"{label} invalid sha256: {sha!r}")
        if size <= 0:
            raise ValueError(f"{label} invalid byte size: {size!r}")

    return (
        {
            "name": base_name,
            "drive_relpath": base_rel,
            "bytes": base_bytes,
            "sha256": base_sha,
        },
        {
            "name": overlay_name,
            "drive_relpath": overlay_rel,
            "bytes": overlay_bytes,
            "sha256": overlay_sha,
        },
    )


def _build_cell1_preflight(
    base_spec: Mapping[str, Any],
    overlay_spec: Mapping[str, Any],
) -> str:
    return f'''import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch

RUN_ID = {RUN_ID!r}
BASE_DATA_RUN_ID = {BASE_DATA_RUN_ID!r}
WORKDIR = Path({DEFAULT_WORKDIR!r})
BASE_DATA_SPEC = {json.dumps(dict(base_spec), indent=2)}
OVERLAY_SPEC = {json.dumps(dict(overlay_spec), indent=2)}

def sha256_file(path: Path) -> str:
    with path.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()

drive_root = Path("/content/drive/MyDrive")
if not drive_root.is_dir():
    from google.colab import drive
    drive.mount("/content/drive")
assert drive_root.is_dir(), f"Google Drive not mounted at {{drive_root}}"

assert torch.cuda.is_available(), "Colab GPU runtime required"
gpu_name = torch.cuda.get_device_name(0)
assert "NVIDIA L4" in gpu_name, f"Expected NVIDIA L4 GPU, got {{gpu_name}}"

disk_free = shutil.disk_usage("/content").free
assert disk_free >= 28 * 1024**3, f"Need >= 28 GiB free on /content, got {{disk_free / 1024**3:.2f}} GiB"

WORKDIR.mkdir(parents=True, exist_ok=True)
runtime_deps = WORKDIR / "runtime-deps"
runtime_deps.mkdir(parents=True, exist_ok=True)
subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "--quiet",
        "--disable-pip-version-check", "--no-input", "--no-deps",
        "--target", str(runtime_deps), "Pillow==13.0.0",
    ],
    check=True,
)
env = os.environ.copy()
env["PYTHONPATH"] = str(runtime_deps) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
probe = (
    "import importlib.metadata as m, json, numpy, PIL, torch, torchvision, safetensors; "
    "assert m.version('Pillow') == '13.0.0'; "
    "print(json.dumps({{'pillow': PIL.__version__, 'numpy': numpy.__version__, "
    "'torch': torch.__version__, 'torchvision': torchvision.__version__, "
    "'safetensors': safetensors.__version__}}, sort_keys=True))"
)
versions = json.loads(subprocess.check_output([sys.executable, "-c", probe], env=env, text=True))

verified_drive = {{}}
base_drive_path = drive_root / BASE_DATA_SPEC["drive_relpath"]
assert base_drive_path.is_file(), f"Missing Drive archive base_data_zip: {{base_drive_path}}"
base_actual_bytes = base_drive_path.stat().st_size
assert base_actual_bytes == int(BASE_DATA_SPEC["bytes"]), (
    f"base_data_zip size mismatch: {{base_actual_bytes}} != {{BASE_DATA_SPEC['bytes']}}"
)
# Full SHA-256 of the 7.29 GB base zip runs once on local /content in Cell 2 to avoid redundant FUSE reads.
verified_drive["base_data_zip"] = {{
    "path": str(base_drive_path),
    "bytes": base_actual_bytes,
    "expected_sha256": BASE_DATA_SPEC["sha256"],
    "sha256_verified_locally_in_cell2": True,
}}

overlay_drive_path = drive_root / OVERLAY_SPEC["drive_relpath"]
assert overlay_drive_path.is_file(), f"Missing Drive archive overlay_zip: {{overlay_drive_path}}"
overlay_actual_bytes = overlay_drive_path.stat().st_size
assert overlay_actual_bytes == int(OVERLAY_SPEC["bytes"]), (
    f"overlay_zip size mismatch: {{overlay_actual_bytes}} != {{OVERLAY_SPEC['bytes']}}"
)
overlay_actual_sha = sha256_file(overlay_drive_path)
assert overlay_actual_sha == OVERLAY_SPEC["sha256"], (
    f"overlay_zip SHA-256 mismatch: {{overlay_actual_sha}} != {{OVERLAY_SPEC['sha256']}}"
)
verified_drive["overlay_zip"] = {{
    "path": str(overlay_drive_path),
    "bytes": overlay_actual_bytes,
    "sha256": overlay_actual_sha,
}}

drive_run = drive_root / "TomatoAI" / RUN_ID
drive_run.mkdir(parents=True, exist_ok=True)

info = {{
    "run_id": RUN_ID,
    "base_data_run_id": BASE_DATA_RUN_ID,
    "run_nonce": secrets.token_hex(8),
    "checked_utc": datetime.now(UTC).isoformat(),
    "gpu": gpu_name,
    "disk_free_bytes": disk_free,
    "drive_run_dir": str(drive_run),
    "packages": versions,
    "verified_drive_archives": verified_drive,
}}
(WORKDIR / "preflight.json").write_text(json.dumps(info, indent=2) + "\\n", encoding="utf-8")
print("G2_LEAF_V4_2_PREFLIGHT_OK", json.dumps(info, sort_keys=True), flush=True)
'''


def _build_cell2_stage(
    base_spec: Mapping[str, Any],
    overlay_spec: Mapping[str, Any],
) -> str:
    return f'''import hashlib  # noqa: F811
import json
import os
import shutil
import stat
from pathlib import Path
from zipfile import ZipFile

RUN_ID = {RUN_ID!r}
WORKDIR = Path({DEFAULT_WORKDIR!r})
DATA_DIR = Path({f"{DEFAULT_WORKDIR}/data"!r})
CODE_DIR = WORKDIR / "code"
CONTENT = Path("/content")
DRIVE_ROOT = Path("/content/drive/MyDrive")
BASE_DATA_SPEC = {json.dumps(dict(base_spec), indent=2)}
OVERLAY_SPEC = {json.dumps(dict(overlay_spec), indent=2)}
CTRL_EXPERIMENT = {CTRL_EXPERIMENT!r}
TREAT_EXPERIMENT = {TREAT_EXPERIMENT!r}
OPTION_2B_HARD_PAIR_WEIGHTS = {list(OPTION_2B_HARD_PAIR_WEIGHTS)!r}
OPTION_2B_HARD_PAIRS = {[list(p) for p in OPTION_2B_HARD_PAIRS]!r}
CTRL_HARD_PAIRS = {[list(p) for p in CTRL_HARD_PAIRS]!r}
BG_POOL_EXPECTED = {BG_POOL_EXPECTED_COUNT}
IMAGE_EXTS = {{".jpg", ".jpeg", ".png", ".webp"}}

def sha256_file(path: Path) -> str:
    with path.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()

def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".pending")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)

def safe_unzip(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()
    with ZipFile(archive) as zf:
        entries = zf.infolist()
        assert len(entries) == len({{e.filename for e in entries}}), f"Duplicate entry in {{archive.name}}"
        for e in entries:
            assert not stat.S_ISLNK(e.external_attr >> 16), f"Symlink blocked: {{e.filename}}"
            assert (dest / e.filename).resolve().is_relative_to(dest_resolved), f"Path traversal blocked: {{e.filename}}"
        zf.extractall(dest)

def stage_archive(spec: dict, *, verify_drive_sha: bool = True) -> Path:
    dst = CONTENT / spec["name"]
    exp_bytes, exp_sha = int(spec["bytes"]), str(spec["sha256"])
    if dst.is_file() and dst.stat().st_size == exp_bytes and sha256_file(dst) == exp_sha:
        print("ARCHIVE_REUSED", dst.name, exp_sha, flush=True)
        return dst
    src = DRIVE_ROOT / spec["drive_relpath"]
    assert src.is_file() and src.stat().st_size == exp_bytes, f"Missing or wrong-size Drive archive {{src}}"
    if verify_drive_sha:
        assert sha256_file(src) == exp_sha, f"Corrupt Drive archive {{src}}"
    atomic_copy(src, dst)
    actual_sha = sha256_file(dst)
    if actual_sha != exp_sha:
        dst.unlink(missing_ok=True)
        raise AssertionError(f"Copied archive SHA mismatch for {{dst}}: {{actual_sha}} != {{exp_sha}}")
    print("ARCHIVE_COPIED_AND_VERIFIED", dst.name, exp_sha, flush=True)
    return dst

base_zip = stage_archive(BASE_DATA_SPEC, verify_drive_sha=False)
overlay_zip = stage_archive(OVERLAY_SPEC, verify_drive_sha=True)

base_marker = DATA_DIR / ".v4_1_base_extracted_ok"
if base_marker.is_file() and base_marker.read_text(encoding="utf-8").strip() == BASE_DATA_SPEC["sha256"]:
    print("BASE_DATA_REUSED", str(DATA_DIR), flush=True)
else:
    safe_unzip(base_zip, DATA_DIR)
    tmp_marker = base_marker.with_name(base_marker.name + ".pending")
    tmp_marker.write_text(BASE_DATA_SPEC["sha256"] + "\\n", encoding="utf-8")
    os.replace(tmp_marker, base_marker)
    print("BASE_DATA_EXTRACTED", str(DATA_DIR), flush=True)

if CODE_DIR.exists():
    shutil.rmtree(CODE_DIR)
safe_unzip(overlay_zip, CODE_DIR)

bh = json.loads((CODE_DIR / "bundle-hashes.json").read_text(encoding="utf-8"))
files_sha = bh.get("files_sha256")
assert isinstance(files_sha, dict) and files_sha, "bundle-hashes.json missing files_sha256"
for rel, exp_sha in sorted(files_sha.items()):
    target = CODE_DIR / rel
    assert target.is_file(), f"Missing overlay file: {{rel}}"
    assert sha256_file(target) == exp_sha, f"bundle-hashes.json mismatch for {{rel}}"

reg = json.loads((CODE_DIR / "registration-v4-2.json").read_text(encoding="utf-8"))
inputs_sha = reg["inputs_sha256"]
manifest_checks = (
    ("train-val-calib-v4-2.csv", "train_val_calib_v4_2_csv"),
    ("oos-stress-inat-spots.csv", "oos_stress_inat_spots_csv"),
    ("eval-fresh-v4-2-supp.csv", "eval_fresh_v4_2_supp_csv"),
)
for fname, sha_key in manifest_checks:
    src_csv = CODE_DIR / "manifests" / fname
    dst_csv = DATA_DIR / "manifests" / fname
    assert src_csv.is_file(), f"Missing overlay manifest {{src_csv}}"
    atomic_copy(src_csv, dst_csv)
    actual_sha = sha256_file(dst_csv)
    assert actual_sha == inputs_sha[sha_key], f"Manifest SHA mismatch for {{fname}}: {{actual_sha}}"

bg_pool_dir = DATA_DIR / "bg_pool"
bg_images = [p for p in bg_pool_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
assert len(bg_images) == BG_POOL_EXPECTED, f"bg_pool count={{len(bg_images)}} != {{BG_POOL_EXPECTED}}"

assert reg["run_mode"] == "v4-2-option-c-pilot", reg["run_mode"]
assert reg["promotion_eligible"] is False, reg["promotion_eligible"]
assert reg["counts"] == {{"train": 14658, "val_select": 1493, "val_calib": 1592}}, reg["counts"]
ctrl = reg["experiments"][CTRL_EXPERIMENT]
treat = reg["experiments"][TREAT_EXPERIMENT]
diff_keys = {{k for k in (set(ctrl) | set(treat)) - {{"name", "model_version"}} if ctrl.get(k) != treat.get(k)}}
assert diff_keys == {{"hard_pairs", "hard_pair_weight", "hard_pair_reduction", "hard_pair_weights"}}, diff_keys
assert ctrl["hard_pairs"] == CTRL_HARD_PAIRS and ctrl["hard_pair_reduction"] == "concat_mean"
assert ctrl["hard_pair_weight"] == 0.08 and ctrl["hard_pair_weights"] is None
assert treat["hard_pairs"] == OPTION_2B_HARD_PAIRS and treat["hard_pair_reduction"] == "batch_mean"
assert treat["hard_pair_weight"] == 0.0 and treat["hard_pair_weights"] == OPTION_2B_HARD_PAIR_WEIGHTS
for eid, cfg in ((CTRL_EXPERIMENT, ctrl), (TREAT_EXPERIMENT, treat)):
    assert cfg["pilot_epochs"] == 8 and cfg["epochs"] == 30 and cfg["verify_hashes"] is True, eid

print(
    "G2_LEAF_V4_2_STAGE_OK",
    json.dumps({{
        "run_id": RUN_ID,
        "data_dir": str(DATA_DIR),
        "code_dir": str(CODE_DIR),
        "bg_pool_count": len(bg_images),
        "overlay_files_verified": len(files_sha),
        "treat_hard_pair_weights": treat["hard_pair_weights"],
    }}, sort_keys=True),
    flush=True,
)
'''


def _build_cell3_train_and_export() -> str:
    return f'''import csv
import hashlib  # noqa: F811
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

STAGE = "pilot_ep8"  # "pilot_ep8" | "mid_ep16" | "full_ep30"
EXPERIMENTS = ({CTRL_EXPERIMENT!r}, {TREAT_EXPERIMENT!r})
ALLOW_OVERWRITE = False

RUN_ID = {RUN_ID!r}
CTRL_EXPERIMENT = {CTRL_EXPERIMENT!r}
TREAT_EXPERIMENT = {TREAT_EXPERIMENT!r}
WORKDIR = Path({DEFAULT_WORKDIR!r})
CODE_DIR = WORKDIR / "code"
DATA_DIR = Path({f"{DEFAULT_WORKDIR}/data"!r})
MANIFEST_PATH = DATA_DIR / "manifests/train-val-calib-v4-2.csv"
OOS_MANIFEST_PATH = DATA_DIR / "manifests/oos-stress-inat-spots.csv"
BG_POOL_DIR = DATA_DIR / "bg_pool"
REG_PATH = CODE_DIR / "registration-v4-2.json"
DRIVE_RUN = Path("/content/drive/MyDrive/TomatoAI") / RUN_ID
L4_CU_PER_HOUR = {L4_CU_PER_HOUR}
SHA256_RE = re.compile(r"^[0-9a-f]{{64}}$")

def sha256_file(path: Path) -> str:
    with path.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()

def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".pending")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)

def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".pending")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    os.replace(tmp, path)

def run_streaming(cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> int:
    run_env = dict(env)
    run_env["PYTHONUNBUFFERED"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_file.write(line)
            log_file.flush()
            print(line, end="", flush=True)
        return int(proc.wait())

def resolve_stage(
    stage: str,
    expected_manifest_sha: str,
) -> tuple[bool, int | None, int | None, dict[str, str]]:
    if stage == "pilot_ep8":
        return False, 8, 8, {{}}
    if stage == "mid_ep16":
        gate_name = "pilot-ep8-gate-verdict.json"
        prev_ep, stop_ep, export_ep = 8, 16, 16
    elif stage == "full_ep30":
        gate_name = "mid-ep16-gate-verdict.json"
        prev_ep, stop_ep, export_ep = 16, None, None
    else:
        raise ValueError(f"Unknown STAGE={{stage!r}}; expected 'pilot_ep8', 'mid_ep16', or 'full_ep30'")
    gate_path = DRIVE_RUN / gate_name
    if not gate_path.is_file():
        gate_path = WORKDIR / gate_name
    if not gate_path.is_file():
        raise RuntimeError(f"STAGE GATE: missing {{gate_name}} in {{DRIVE_RUN}} or {{WORKDIR}}")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if not isinstance(gate, dict) or gate.get("verdict") != "GO":
        raise RuntimeError(f"STAGE GATE: {{stage}} refused ({{gate_name}} verdict={{gate.get('verdict')!r}})")
    nested_gates = gate.get("gates")
    if not isinstance(nested_gates, dict) or nested_gates.get("verdict") != "GO":
        raise RuntimeError(f"STAGE GATE: {{stage}} refused (missing/non-GO gates in {{gate_name}})")
    if type(gate.get("replay_mode")) is not bool or gate["replay_mode"] is not False:
        raise RuntimeError(f"STAGE GATE: {{stage}} refused (replay_mode={{gate.get('replay_mode')!r}} != False)")
    if type(gate.get("expected_epoch")) is not int or gate["expected_epoch"] != prev_ep:
        raise RuntimeError(f"STAGE GATE: {{stage}} requires expected_epoch={{prev_ep}}, got {{gate.get('expected_epoch')!r}}")
    if str(gate.get("manifest_sha256") or "").strip().lower() != expected_manifest_sha:
        raise RuntimeError(f"STAGE GATE: {{stage}} manifest_sha256 mismatch in {{gate_name}}")
    ckpts = gate.get("checkpoints")
    if not isinstance(ckpts, dict):
        raise TypeError(f"STAGE GATE: {{gate_name}} missing 'checkpoints' binding")
    bound_shas = {{}}
    for role, eid in (("control", CTRL_EXPERIMENT), ("treatment", TREAT_EXPERIMENT)):
        entry = ckpts.get(role)
        if not isinstance(entry, dict):
            raise TypeError(f"STAGE GATE: missing checkpoints.{{role}} in {{gate_name}}")
        csha = str(entry.get("checkpoint_sha256") or "").strip().lower()
        if not SHA256_RE.match(csha):
            raise RuntimeError(f"STAGE GATE: invalid checkpoints.{{role}}.checkpoint_sha256 in {{gate_name}}")
        cep = entry.get("epoch")
        if type(cep) is not int or cep != prev_ep:
            raise RuntimeError(f"STAGE GATE: checkpoints.{{role}}.epoch={{cep!r}} != {{prev_ep}}")
        bound_shas[eid] = csha
    return True, stop_ep, export_ep, bound_shas

assert REG_PATH.is_file() and MANIFEST_PATH.is_file() and OOS_MANIFEST_PATH.is_file() and BG_POOL_DIR.is_dir()

reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
tvc_manifest_sha = sha256_file(MANIFEST_PATH)
oos_manifest_sha = sha256_file(OOS_MANIFEST_PATH)
assert tvc_manifest_sha == reg["inputs_sha256"]["train_val_calib_v4_2_csv"]
assert oos_manifest_sha == reg["inputs_sha256"]["oos_stress_inat_spots_csv"]
resume_flag, stop_after_epoch, export_epoch, gate_ckpt_shas = resolve_stage(STAGE, tvc_manifest_sha)

for exp_id in EXPERIMENTS:
    assert exp_id in reg["experiments"], f"Unknown experiment {{exp_id}}"

# Upfront guard across ALL arms before burning CU on arm 1.
if STAGE == "pilot_ep8":
    all_stale = []
    for exp_id in EXPERIMENTS:
        for cand in (WORKDIR / "runs" / exp_id / "last.pt", DRIVE_RUN / exp_id / "last.pt"):
            if cand.is_file():
                all_stale.append(cand)
    if all_stale and not ALLOW_OVERWRITE:
        raise RuntimeError(
            f"Fresh pilot_ep8 refused: stale last.pt exists at {{[str(p) for p in all_stale]}}. "
            "Set ALLOW_OVERWRITE = True explicitly to reset."
        )
    if ALLOW_OVERWRITE:
        for exp_id in EXPERIMENTS:
            for base in (WORKDIR / "runs" / exp_id, DRIVE_RUN / exp_id):
                for nm in ("last.pt", "history.json", "train.log"):
                    (base / nm).unlink(missing_ok=True)
                stale_logits = base / "ep8_ema_logits"
                if stale_logits.exists():
                    shutil.rmtree(stale_logits)
else:
    for exp_id in EXPERIMENTS:
        out_dir = WORKDIR / "runs" / exp_id
        drive_exp = DRIVE_RUN / exp_id
        out_dir.mkdir(parents=True, exist_ok=True)
        drive_exp.mkdir(parents=True, exist_ok=True)
        if not (out_dir / "last.pt").is_file() and (drive_exp / "last.pt").is_file():
            atomic_copy(drive_exp / "last.pt", out_dir / "last.pt")
            for nm in ("history.json", "train.log"):
                if (drive_exp / nm).is_file() and not (out_dir / nm).is_file():
                    atomic_copy(drive_exp / nm, out_dir / nm)
            last_state = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
            for art_name, exp_sha in dict(last_state.get("artifacts", {{}})).items():
                atomic_copy(drive_exp / art_name, out_dir / art_name)
                assert sha256_file(out_dir / art_name) == exp_sha, f"Artifact SHA mismatch: {{art_name}}"
        elif (drive_exp / "train.log").is_file() and not (out_dir / "train.log").is_file():
            atomic_copy(drive_exp / "train.log", out_dir / "train.log")
        assert (out_dir / "last.pt").is_file(), f"Missing last.pt for {{STAGE}} resume: {{out_dir / 'last.pt'}}"
        actual_last_sha = sha256_file(out_dir / "last.pt")
        assert actual_last_sha == gate_ckpt_shas[exp_id], (
            f"STAGE GATE: {{exp_id}} last.pt SHA mismatch ({{actual_last_sha}} != {{gate_ckpt_shas[exp_id]}})"
        )

env = os.environ.copy()
extra_py = os.pathsep.join([str(WORKDIR / "runtime-deps"), str(CODE_DIR)])
env["PYTHONPATH"] = extra_py + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
env["PYTHONUNBUFFERED"] = "1"

for p in (str(CODE_DIR), str(WORKDIR / "runtime-deps")):
    if p not in sys.path:
        sys.path.insert(0, p)

from ai.cnn_gru_model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    build_cnn_gru_model,
    cnn_gru_eval_transform,
)
from ai.cnn_gru_train import CnnGruImageDataset, collect_tta_logits
from ai.dinov3_field import CLASSES


def export_ema_logits(exp_id: str, out_dir: Path, drive_exp: Path, target_epoch: int) -> dict:
    last_pt = out_dir / "last.pt"
    ckpt_sha = sha256_file(last_pt)
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=True)
    ckpt_ep = int(ckpt["epoch"])
    assert ckpt_ep == target_epoch, f"Expected epoch {{target_epoch}}, got {{ckpt_ep}}"
    assert "ema_model" in ckpt, "Missing ema_model in last.pt"
    run_cfg = ckpt["run"]
    size = int(run_cfg["size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_cnn_gru_model(
        architecture=str(run_cfg["architecture"]),
        class_count=len(CLASSES),
        proj_dim=int(run_cfg["proj_dim"]),
        hidden_dim=int(run_cfg["hidden_dim"]),
        use_gru_head=bool(run_cfg.get("use_gru_head", True)),
        stochastic_depth_prob=float(run_cfg.get("stochastic_depth_prob", 0.2)),
        pretrained_weights=None,
    )
    model.load_state_dict(ckpt["ema_model"], strict=True)
    model = model.to(device).eval().requires_grad_(False)
    eval_tf = cnn_gru_eval_transform(size, IMAGENET_MEAN, IMAGENET_STD)

    with MANIFEST_PATH.open(encoding="utf-8", newline="") as f:
        tvc_rows = list(csv.DictReader(f))
    with OOS_MANIFEST_PATH.open(encoding="utf-8", newline="") as f:
        oos_rows = list(csv.DictReader(f))

    slices = (
        ("val_select", [r for r in tvc_rows if r["split"] == "val_select"], 1493, tvc_manifest_sha),
        ("val_calib", [r for r in tvc_rows if r["split"] == "val_calib"], 1592, tvc_manifest_sha),
        ("oos_stress_55", oos_rows, {OOS_STRESS_EXPECTED_COUNT}, oos_manifest_sha),
    )
    local_dir = out_dir / f"ep{{ckpt_ep}}_ema_logits"
    drive_dir = drive_exp / f"ep{{ckpt_ep}}_ema_logits"
    local_dir.mkdir(parents=True, exist_ok=True)
    drive_dir.mkdir(parents=True, exist_ok=True)
    exported = {{}}
    for slice_name, rows, expected_n, slice_manifest_sha in slices:
        assert len(rows) == expected_n, f"{{slice_name}} count={{len(rows)}} != {{expected_n}}"
        for r in rows:
            img_path = DATA_DIR / r["path"]
            assert sha256_file(img_path) == r["sha256"].strip().lower(), f"Image SHA mismatch: {{r['path']}}"
        ds = CnnGruImageDataset(DATA_DIR, rows, eval_tf, classes=CLASSES)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
        logits, _ = collect_tta_logits(model, loader, device)
        assert logits.shape == (expected_n, len(CLASSES)) and logits.dtype == np.float64
        assert bool(np.isfinite(logits).all()), f"Non-finite logits in {{slice_name}}"
        stem = f"{{exp_id}}_ep{{ckpt_ep}}_ema_{{slice_name}}"
        npy_path = local_dir / f"{{stem}}.npy"
        tmp_npy = local_dir / f"{{stem}}.pending.npy"
        with tmp_npy.open("wb") as fh:
            np.save(fh, logits)
        os.replace(tmp_npy, npy_path)
        npy_sha = sha256_file(npy_path)
        order_hash = hashlib.sha256(
            "\\n".join(
                f"{{r['path'].strip().replace('\\\\', '/')}}:{{r['sha256'].strip().lower()}}"
                for r in rows
            ).encode("utf-8")
        ).hexdigest()
        meta = {{
            "experiment": exp_id,
            "experiment_id": exp_id,
            "stage": STAGE,
            "epoch": ckpt_ep,
            "ema_updates": int(ckpt.get("ema_updates", 0)),
            "checkpoint_sha256": ckpt_sha,
            "manifest_sha256": slice_manifest_sha,
            "slice_name": slice_name,
            "split_order_hash": order_hash,
            "input_size": size,
            "tta": "2view_hflip_fp32",
            "shape": list(logits.shape),
            "dtype": str(logits.dtype),
            "npy_sha256": npy_sha,
            "exported_utc": datetime.now(UTC).isoformat(),
        }}
        meta_path = local_dir / f"{{stem}}.meta.json"
        atomic_write_json(meta_path, meta)
        atomic_copy(npy_path, drive_dir / npy_path.name)
        atomic_copy(meta_path, drive_dir / meta_path.name)
        assert sha256_file(drive_dir / npy_path.name) == npy_sha
        exported[slice_name] = {{"npy_sha256": npy_sha, "shape": list(logits.shape)}}
        print("LOGITS_EXPORTED", exp_id, slice_name, logits.shape, npy_sha, flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return exported

stage_summary = {{}}
for exp_id in EXPERIMENTS:
    out_dir = WORKDIR / "runs" / exp_id
    drive_exp = DRIVE_RUN / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    drive_exp.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-u", "-m", "ai.cnn_gru_train",
        "--registration", str(REG_PATH),
        "--experiment", exp_id,
        "--data", str(DATA_DIR),
        "--manifest", str(MANIFEST_PATH),
        "--output", str(out_dir),
        "--drive-dir", str(drive_exp),
        "--bg-pool-dir", str(BG_POOL_DIR),
        "--verify-hashes",
    ]
    if resume_flag:
        cmd.append("--resume")
    if stop_after_epoch is not None:
        cmd.extend(["--stop-after-epoch", str(stop_after_epoch)])

    arm_wall_t0 = time.perf_counter()
    log_path = out_dir / "train.log"
    print("START_ARM", STAGE, exp_id, " ".join(cmd), flush=True)
    rc = run_streaming(cmd, cwd=CODE_DIR, env=env, log_path=log_path)
    for nm in ("train.log", "history.json"):
        if (out_dir / nm).is_file():
            atomic_copy(out_dir / nm, drive_exp / nm)

    if STAGE == "full_ep30" and rc == 2:
        for nm in ("selection-hold.json", "calibration.json"):
            if (out_dir / nm).is_file():
                atomic_copy(out_dir / nm, drive_exp / nm)
        print("G2_LEAF_V4_2_HOLD", exp_id, "exit_code=2", flush=True)
    elif rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)

    export_t0 = time.perf_counter()
    exported_logits = (
        export_ema_logits(exp_id, out_dir, drive_exp, export_epoch)
        if export_epoch is not None
        else {{}}
    )
    export_seconds = round(time.perf_counter() - export_t0, 2)
    stage_wall_seconds = round(time.perf_counter() - arm_wall_t0, 2)

    history = json.loads((out_dir / "history.json").read_text(encoding="utf-8"))
    ep_secs = [float(r.get("epoch_seconds", 0.0)) for r in history]
    peak_vram = max((float(r.get("peak_cuda_allocated_mib", 0.0)) for r in history), default=0.0)
    total_sec = (
        sum(
            float(r.get("epoch_seconds", 0.0))
            + float(r.get("save_checkpoint_seconds", 0.0))
            + float(r.get("drive_mirror_seconds", 0.0))
            for r in history
        )
        + export_seconds
    )
    est_cu = round(total_sec * L4_CU_PER_HOUR / 3600.0, 4)

    stage_summary[exp_id] = {{
        "returncode": rc,
        "epochs_completed": int(history[-1]["epoch"]) if history else 0,
        "peak_cuda_allocated_mib": round(peak_vram, 2),
        "epoch_seconds": [round(s, 2) for s in ep_secs],
        "export_seconds": export_seconds,
        "stage_wall_seconds": stage_wall_seconds,
        "estimated_cu_cumulative": est_cu,
        "exported_logits": exported_logits,
    }}

print(
    "G2_LEAF_V4_2_STAGE_COMPLETE",
    json.dumps({{"run_id": RUN_ID, "stage": STAGE, "arms": stage_summary}}, sort_keys=True),
    flush=True,
)
'''


def build_notebook_dict(
    *,
    bundle_hashes_path: Path = DEFAULT_BUNDLE_HASHES_PATH,
) -> dict[str, Any]:
    """Build nbformat 4 notebook JSON with 3 AST-verified code cells (zero holdout cells)."""
    bh = json.loads(bundle_hashes_path.read_text(encoding="utf-8"))
    base_spec, overlay_spec = _extract_archive_specs(bh)
    cells_src = [
        _build_cell1_preflight(base_spec, overlay_spec),
        _build_cell2_stage(base_spec, overlay_spec),
        _build_cell3_train_and_export(),
    ]
    for idx, src in enumerate(cells_src, 1):
        ast.parse(src, filename=f"v4_2_cell_{idx}.py")
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "id": f"v4-2-cell-{i}",
                "metadata": {},
                "outputs": [],
                "source": src.splitlines(keepends=True),
            }
            for i, src in enumerate(cells_src, 1)
        ],
    }


def write_notebook(
    out_path: Path = DEFAULT_NOTEBOOK_PATH,
    *,
    bundle_hashes_path: Path = DEFAULT_BUNDLE_HASHES_PATH,
    stage_copy_dir: Path | None = DEFAULT_DRIVE_STAGING_DIR,
) -> dict[str, Any]:
    """Write notebook atomically and mirror atomically into Drive staging if present."""
    nb = build_notebook_dict(bundle_hashes_path=bundle_hashes_path)
    text = json.dumps(nb, indent=2) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".pending")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, out_path)
    sha = _sha256_file(out_path)
    staged_path: str | None = None
    if stage_copy_dir is not None and stage_copy_dir.is_dir():
        dst = stage_copy_dir / out_path.name
        _atomic_copy(out_path, dst)
        if _sha256_file(dst) != sha:
            raise RuntimeError(f"Staged notebook SHA mismatch at {dst}")
        staged_path = dst.as_posix()
    return {"notebook_path": out_path.as_posix(), "sha256": sha, "staged_copy": staged_path}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-notebook", action="store_true")
    parser.add_argument("--bundle-hashes", type=Path, default=DEFAULT_BUNDLE_HASHES_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_NOTEBOOK_PATH)
    parser.add_argument("--stage-copy-dir", type=Path, default=DEFAULT_DRIVE_STAGING_DIR)
    args = parser.parse_args(argv)
    if args.write_notebook:
        info = write_notebook(
            args.out,
            bundle_hashes_path=args.bundle_hashes,
            stage_copy_dir=args.stage_copy_dir,
        )
        print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
