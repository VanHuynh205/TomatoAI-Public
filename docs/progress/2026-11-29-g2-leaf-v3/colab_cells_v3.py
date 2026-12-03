"""Generate self-contained Colab notebook cells for G2-Leaf v3 training and holdout eval."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

RUN_ID = "g2-leaf-v3-20261129"
DEFAULT_RUN_ID = RUN_ID
DEFAULT_WORKDIR = "/content/g2-leaf-v3-run"
DEFAULT_EXPERIMENTS = ("G2_v3_A_cont", "G2_v3_B_recipe")
DEFAULT_HOLDOUT_DATASETS = (
    "legacy",
    "external",
    "plantdisease",
    "new_unseen_holdout",
)
_REPO_ROOT = Path(__file__).resolve().parents[3]

_PREFLIGHT_PROBE = """import importlib.metadata as meta, json, PIL, safetensors, torch, torchvision, numpy
assert meta.version("Pillow") == "13.0.0", meta.version("Pillow")
assert PIL.__version__ == "13.0.0", PIL.__version__
print(json.dumps({
    "pillow": PIL.__version__,
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "safetensors": safetensors.__version__,
    "numpy": numpy.__version__,
}, sort_keys=True))
"""

_PREFLIGHT_BODY = """
run_id = __RUN_ID__
workdir = Path(__WORKDIR__)
workdir.mkdir(parents=True, exist_ok=True)
runtime_deps = workdir / "runtime-deps"
runtime_deps.mkdir(parents=True, exist_ok=True)
run_nonce = secrets.token_hex(8)
assert torch.cuda.is_available(), "Colab GPU runtime required"
gpu_name = torch.cuda.get_device_name(0)
assert "NVIDIA L4" in gpu_name, f"Expected NVIDIA L4 GPU, got {gpu_name}"
disk_free = shutil.disk_usage("/content").free
MIN_DISK_FREE_BYTES = 28 * 1024**3
assert disk_free >= MIN_DISK_FREE_BYTES, (
    f"Need >= 28 GiB free on /content, got {disk_free / 1024**3:.2f} GiB"
)

pip_log = workdir / "setup-pip.log"
with pip_log.open("w", encoding="utf-8") as log:
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "--quiet",
            "--disable-pip-version-check", "--no-input", "--no-deps",
            "--target", str(runtime_deps), "Pillow==13.0.0",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        check=True,
    )

env = os.environ.copy()
env["PYTHONPATH"] = str(runtime_deps) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
probe = __PROBE__
versions = json.loads(subprocess.check_output([sys.executable, "-c", probe], env=env, text=True))
info = {
    "run_id": run_id,
    "run_nonce": run_nonce,
    "checked_utc": datetime.now(timezone.utc).isoformat(),
    "python": sys.version.split()[0],
    "gpu": gpu_name,
    "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
    "disk_free_bytes": disk_free,
    "runtime_deps": str(runtime_deps),
    "packages": versions,
}
(workdir / "preflight.json").write_text(json.dumps(info, indent=2) + "\\n", encoding="utf-8")
print("G2_LEAF_V3_PREFLIGHT", json.dumps(info, sort_keys=True), flush=True)
"""

_DRIVE_GUARD = """
ALLOW_NO_DRIVE = False


def ensure_drive_mounted(drive_root: Path = Path("/content/drive/MyDrive")) -> bool:
    if drive_root.is_dir():
        return True
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except ImportError:
        pass
    if drive_root.is_dir():
        return True
    if not ALLOW_NO_DRIVE:
        raise RuntimeError(
            f"Google Drive not mounted at {drive_root}. "
            "Mount Drive or set ALLOW_NO_DRIVE = True explicitly."
        )
    return False
"""

_STAGE_BODY = """
MAX_PART_BYTES = 52_428_800
run_id = __RUN_ID__
target = Path(__TARGET_DIR__)
assert str(target) == "/content", f"Expected target_dir='/content', got {target}"
drive_root = Path("/content/drive/MyDrive")
drive_mounted = ensure_drive_mounted(drive_root)
drive_dir = drive_root / "TomatoAI" / run_id
archives = __ARCHIVES__
code_spec = __CODE_SPEC__


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def copy_from_drive(name: str, expected_bytes: int | None, expected_sha: str | None) -> bool:
    dst = target / name
    if dst.is_file() and (expected_bytes is None or dst.stat().st_size == expected_bytes):
        if expected_sha is None or sha256_file(dst) == expected_sha:
            return True
    src = drive_dir / name
    if drive_mounted and drive_dir.is_dir() and src.is_file():
        if expected_bytes is not None and src.stat().st_size != expected_bytes:
            return False
        if expected_sha is not None and sha256_file(src) != expected_sha:
            return False
        tmp = dst.with_name(dst.name + ".pending")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
        return True
    return False


for spec in archives:
    archive_name = spec["archive_name"]
    total_bytes = spec["total_bytes"]
    archive_sha = spec["sha256"]
    archive_path = target / archive_name
    if copy_from_drive(archive_name, total_bytes, archive_sha):
        print("ARCHIVE_READY", archive_name, total_bytes, archive_sha, flush=True)
        continue
    part_paths = []
    for part in spec["parts"]:
        pname = part["part_name"]
        pbytes = part["bytes"]
        psha = part["sha256"]
        assert pbytes <= MAX_PART_BYTES, f"{pname} exceeds 50 MiB limit: {pbytes}"
        ppath = target / pname
        if not copy_from_drive(pname, pbytes, psha):
            from google.colab import files
            while not (ppath.is_file() and ppath.stat().st_size == pbytes and sha256_file(ppath) == psha):
                if ppath.exists():
                    ppath.unlink()
                print("UPLOAD_PART_WAIT", pname, pbytes, flush=True)
                _ = files.upload(target_dir="/content")
        assert ppath.stat().st_size == pbytes and sha256_file(ppath) == psha, pname
        part_paths.append(ppath)
    tmp_zip = archive_path.with_name(archive_name + ".pending")
    with tmp_zip.open("wb") as out:
        for ppath in part_paths:
            with ppath.open("rb") as src:
                shutil.copyfileobj(src, out, length=1024 * 1024)
    os.replace(tmp_zip, archive_path)
    assert archive_path.stat().st_size == total_bytes and sha256_file(archive_path) == archive_sha, archive_name
    for ppath in part_paths:
        ppath.unlink(missing_ok=True)
    print("ARCHIVE_ASSEMBLED", archive_name, total_bytes, archive_sha, flush=True)

cname = code_spec["name"]
cbytes = code_spec.get("bytes")
csha = code_spec.get("sha256")
cpath = target / cname
if not copy_from_drive(cname, cbytes, csha):
    from google.colab import files
    while not (
        cpath.is_file()
        and (cbytes is None or cpath.stat().st_size == cbytes)
        and (csha is None or sha256_file(cpath) == csha)
    ):
        if cpath.exists():
            cpath.unlink()
        print("UPLOAD_CODE_WAIT", cname, flush=True)
        _ = files.upload(target_dir="/content")
assert cpath.is_file()
if cbytes is not None:
    assert cpath.stat().st_size == cbytes, cname
if csha is not None:
    assert sha256_file(cpath) == csha, cname
print("UPLOAD_ALL_VERIFIED", cname, cpath.stat().st_size, sha256_file(cpath), flush=True)
"""

_FROZEN_INPUT_CHECK = """
ALLOW_LOW_NEG_REJECTION = False
MIN_NEGATIVE_REJECTION_RATE = 0.95


def check_frozen_inputs(lock, experiment, registration_path, manifest_path):
    if (
        lock.get("experiment_id") != experiment
        or lock.get("registration_sha256") != sha256_file(registration_path)
        or lock.get("manifest_sha256") != sha256_file(manifest_path)
    ):
        raise ValueError(f"Conflicting frozen experiment inputs: {experiment}")


def verify_calibration_gate(
    calib_path: Path,
    exp_id: str,
    *,
    expected_sha256: str | None = None,
    require_sha256: bool = False,
    context: str = "holdout",
) -> float:
    assert calib_path.is_file(), f"Missing calibration.json for {exp_id}: {calib_path}"
    actual_sha = sha256_file(calib_path)
    if require_sha256 and not expected_sha256:
        raise ValueError(f"{exp_id}: phase1-frozen-lock.json missing calibration_sha256")
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(
            f"{exp_id}: calibration.json SHA-256 mismatch ({actual_sha} != {expected_sha256})"
        )
    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    neg_rej = calib.get("negative_rejection_rate_at_threshold")
    if (
        neg_rej is None
        or isinstance(neg_rej, bool)
        or not isinstance(neg_rej, (int, float))
        or not math.isfinite(float(neg_rej))
        or not 0.0 <= float(neg_rej) <= 1.0
    ):
        raise ValueError(
            f"{exp_id}: invalid negative_rejection_rate_at_threshold={neg_rej!r} "
            "(must be finite float in [0.0, 1.0])"
        )
    rate = float(neg_rej)
    if rate < MIN_NEGATIVE_REJECTION_RATE and not ALLOW_LOW_NEG_REJECTION:
        raise RuntimeError(
            f"STOP GATE ({context}): {exp_id} negative_rejection_rate_at_threshold={rate:.4f} "
            f"< {MIN_NEGATIVE_REJECTION_RATE} "
            "(set ALLOW_LOW_NEG_REJECTION = True to override)"
        )
    return rate
"""

_TRAIN_BODY = """
CONTENT = Path("/content")
RUN_ID = __RUN_ID__
WORKDIR = Path(__WORKDIR__)
EXPERIMENTS = __EXPERIMENTS__
CNN_GRU_FILES = ("leaf-classifier.json", "model.safetensors", "cnn-gru-release.json")
MAX_WEIGHT_BYTES = 256_000_000
ALLOW_CONTINUE_ON_A_GUARDRAIL_FAIL = False
PILOT_MODE = False


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_unzip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zf:
        entries = zf.infolist()
        assert len(entries) == len({e.filename for e in entries}), archive.name
        for entry in entries:
            assert not stat.S_ISLNK(entry.external_attr >> 16), entry.filename
            target = (dest / entry.filename).resolve()
            assert target.is_relative_to(dest_resolved), entry.filename
        zf.extractall(dest)


def atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".pending")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def is_colab_phase1_lock(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(data, dict) and data.get("status") == "frozen_before_holdout_prediction"


drive_root = Path("/content/drive/MyDrive")
drive_mounted = ensure_drive_mounted(drive_root)
drive_run = drive_root / "TomatoAI" / RUN_ID

code_dir = WORKDIR / "code"
safe_unzip(CONTENT / "g2-leaf-v3-code.zip", code_dir)
reg_path = code_dir / "registration-v3.json"
reg = json.loads(reg_path.read_text(encoding="utf-8"))
bundle_hashes = json.loads((code_dir / "bundle-hashes.json").read_text(encoding="utf-8"))
for rel, expected in bundle_hashes["files_sha256"].items():
    assert sha256_file(code_dir / rel) == expected, rel

data_dir = WORKDIR / "data"
data_zip_path = CONTENT / "g2-leaf-v3-data.zip"
if not (data_dir / ".extracted_ok").is_file():
    assert sha256_file(data_zip_path) == reg["inputs_sha256"]["g2_leaf_v3_data_zip"]
    safe_unzip(data_zip_path, data_dir)
    (data_dir / ".extracted_ok").write_text("ok\\n", encoding="utf-8")
if drive_mounted and (drive_run / data_zip_path.name).is_file() and data_zip_path.is_file():
    data_zip_path.unlink(missing_ok=True)

runtime_deps = WORKDIR / "runtime-deps"
env = os.environ.copy()
env["PYTHONPATH"] = os.pathsep.join([str(runtime_deps), str(code_dir)]) + (
    os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
)
subprocess.run(
    [sys.executable, "-c", "import importlib.metadata as m; assert m.version('Pillow') == '13.0.0'"],
    env=env,
    check=True,
)

if PILOT_MODE:
    pilot_root = WORKDIR / "pilot_runs"
    pilot_root.mkdir(parents=True, exist_ok=True)
    pilot_summary = {}
    for exp_id in EXPERIMENTS:
        exp_cfg = reg["experiments"][exp_id]
        manifest_rel = exp_cfg.get("manifest_relpath", "manifests/train-val-calib-v3.csv")
        manifest_key = exp_cfg.get("manifest_sha256_key", "train_val_calib_v3_csv")
        manifest_dst = data_dir / Path(manifest_rel).name
        atomic_copy(code_dir / manifest_rel, manifest_dst)
        assert sha256_file(manifest_dst) == reg["inputs_sha256"][manifest_key], manifest_key

        out_dir = pilot_root / exp_id
        out_dir.mkdir(parents=True, exist_ok=True)
        stop_after = int(exp_cfg.get("stage1_epochs", 1)) + 1

        data_resolved = data_dir.resolve()
        init_ckpt_path = None
        init_rel = exp_cfg.get("init_checkpoint_relpath")
        if init_rel:
            init_ckpt_path = (data_dir / init_rel).resolve()
            assert init_ckpt_path.is_relative_to(data_resolved) and init_ckpt_path.is_file(), init_rel
            init_key = exp_cfg.get("init_checkpoint_sha256_key")
            assert init_key and init_key in reg["inputs_sha256"], (exp_id, init_key)
            assert sha256_file(init_ckpt_path) == reg["inputs_sha256"][init_key], init_key

        bg_pool_path = None
        bg_rel = exp_cfg.get("bg_pool_relpath")
        if bg_rel:
            bg_pool_path = (data_dir / bg_rel).resolve()
            assert bg_pool_path.is_relative_to(data_resolved) and bg_pool_path.is_dir(), bg_rel

        cmd = [
            sys.executable, "-u", "-m", "ai.cnn_gru_train",
            "--registration", str(reg_path),
            "--experiment", exp_id,
            "--data", str(data_dir),
            "--manifest", str(manifest_dst),
            "--output", str(out_dir),
            "--verify-hashes",
            "--stop-after-epoch", str(stop_after),
        ]
        if init_ckpt_path is not None:
            cmd.extend(["--init-checkpoint", str(init_ckpt_path)])
        if bg_pool_path is not None:
            cmd.extend(["--bg-pool-dir", str(bg_pool_path)])
        if exp_cfg.get("grad_accum") is not None:
            cmd.extend(["--grad-accum", str(int(exp_cfg["grad_accum"]))])
        with (out_dir / "pilot.log").open("a", encoding="utf-8") as log:
            with subprocess.Popen(
                cmd, cwd=code_dir, env=env, text=True, bufsize=1,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                rc = proc.wait()
                if rc:
                    raise subprocess.CalledProcessError(rc, cmd)
        pilot_summary[exp_id] = {"stop_after_epoch": stop_after, "output_dir": str(out_dir)}
    print("G2_LEAF_V3_PILOT_DONE", json.dumps(pilot_summary, sort_keys=True), flush=True)
else:
    runs_dir = WORKDIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    frozen_all = {"status": "frozen_before_holdout_prediction", "run_id": RUN_ID, "experiments": {}}

    for exp_id in EXPERIMENTS:
        exp_cfg = reg["experiments"][exp_id]
        manifest_rel = exp_cfg.get("manifest_relpath", "manifests/train-val-calib-v3.csv")
        manifest_key = exp_cfg.get("manifest_sha256_key", "train_val_calib_v3_csv")
        manifest_dst = data_dir / Path(manifest_rel).name
        atomic_copy(code_dir / manifest_rel, manifest_dst)
        assert sha256_file(manifest_dst) == reg["inputs_sha256"][manifest_key], manifest_key

        out_dir = runs_dir / exp_id
        out_dir.mkdir(parents=True, exist_ok=True)
        drive_exp = drive_run / exp_id
        lock_path = out_dir / "phase1-frozen-lock.json"
        legacy_lock_path = out_dir / "frozen-model.json"
        if drive_mounted and not lock_path.is_file() and drive_exp.is_dir():
            if (drive_exp / "phase1-frozen-lock.json").is_file() or is_colab_phase1_lock(
                drive_exp / "frozen-model.json"
            ):
                for item in drive_exp.iterdir():
                    if item.is_file():
                        atomic_copy(item, out_dir / item.name)
                if (drive_exp / "model").is_dir():
                    for sub in (drive_exp / "model").iterdir():
                        if sub.is_file():
                            atomic_copy(sub, out_dir / "model" / sub.name)
            elif (drive_exp / "last.pt").is_file() and not (out_dir / "last.pt").is_file():
                for item in drive_exp.iterdir():
                    if item.is_file():
                        atomic_copy(item, out_dir / item.name)
        active_lock_path = (
            lock_path
            if lock_path.is_file()
            else (legacy_lock_path if is_colab_phase1_lock(legacy_lock_path) else None)
        )
        if active_lock_path is not None:
            frozen_exp = json.loads(active_lock_path.read_text(encoding="utf-8"))
            check_frozen_inputs(frozen_exp, exp_id, reg_path, manifest_dst)
            model_dir = out_dir / "model"
            if (
                frozen_exp.get("status") == "frozen_before_holdout_prediction"
                and all(
                    (model_dir / fname).is_file()
                    and sha256_file(model_dir / fname) == frozen_exp.get("sha256", {}).get(fname)
                    for fname in CNN_GRU_FILES
                )
            ):
                verify_calibration_gate(
                    out_dir / "calibration.json",
                    exp_id,
                    expected_sha256=frozen_exp.get("calibration_sha256"),
                    require_sha256=True,
                    context="A->B" if exp_id == "G2_v3_A_cont" else "resume",
                )
                frozen_all["experiments"][exp_id] = {
                    "frozen_model_sha256": sha256_file(active_lock_path),
                    "lock_file": active_lock_path.name,
                    **frozen_exp,
                }
                print("G2_LEAF_V3_SKIP_FROZEN", exp_id, frozen_exp.get("selected_epoch"), frozen_exp.get("selected_variant"), flush=True)
                if (
                    exp_id == "G2_v3_A_cont"
                    and not frozen_exp.get("guardrail_passed")
                    and not ALLOW_CONTINUE_ON_A_GUARDRAIL_FAIL
                ):
                    raise RuntimeError(
                        "STOP GATE: G2_v3_A_cont failed guardrail_passed; refusing to launch G2_v3_B_recipe "
                        "(set ALLOW_CONTINUE_ON_A_GUARDRAIL_FAIL = True to override)"
                    )
                continue

        data_resolved = data_dir.resolve()
        init_ckpt_path = None
        init_rel = exp_cfg.get("init_checkpoint_relpath")
        if init_rel:
            init_ckpt_path = (data_dir / init_rel).resolve()
            assert init_ckpt_path.is_relative_to(data_resolved) and init_ckpt_path.is_file(), init_rel
            init_key = exp_cfg.get("init_checkpoint_sha256_key")
            assert init_key and init_key in reg["inputs_sha256"], (exp_id, init_key)
            assert sha256_file(init_ckpt_path) == reg["inputs_sha256"][init_key], init_key

        bg_pool_path = None
        bg_rel = exp_cfg.get("bg_pool_relpath")
        if bg_rel:
            bg_pool_path = (data_dir / bg_rel).resolve()
            assert bg_pool_path.is_relative_to(data_resolved) and bg_pool_path.is_dir(), bg_rel

        cmd = [
            sys.executable, "-u", "-m", "ai.cnn_gru_train",
            "--registration", str(reg_path),
            "--experiment", exp_id,
            "--data", str(data_dir),
            "--manifest", str(manifest_dst),
            "--output", str(out_dir),
            "--verify-hashes",
        ]
        if init_ckpt_path is not None:
            cmd.extend(["--init-checkpoint", str(init_ckpt_path)])
        if bg_pool_path is not None:
            cmd.extend(["--bg-pool-dir", str(bg_pool_path)])
        if exp_cfg.get("grad_accum") is not None:
            cmd.extend(["--grad-accum", str(int(exp_cfg["grad_accum"]))])
        if drive_mounted:
            cmd.extend(["--drive-dir", str(drive_exp)])
        if (out_dir / "last.pt").is_file():
            cmd.append("--resume")
        with (out_dir / "train.log").open("a", encoding="utf-8") as log:
            with subprocess.Popen(
                cmd, cwd=code_dir, env=env, text=True, bufsize=1,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            ) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                rc = proc.wait()
                if rc:
                    raise subprocess.CalledProcessError(rc, cmd)
        model_dir = out_dir / "model"
        found_files = tuple(sorted(p.name for p in model_dir.iterdir() if p.is_file()))
        assert found_files == tuple(sorted(CNN_GRU_FILES)), found_files
        weights_path = model_dir / "model.safetensors"
        assert 0 < weights_path.stat().st_size <= MAX_WEIGHT_BYTES
        leaf_meta = json.loads((model_dir / "leaf-classifier.json").read_text(encoding="utf-8"))
        selected_epoch = leaf_meta["selected_epoch"]
        selected_variant = leaf_meta["selected_variant"]
        assert (out_dir / f"best-epoch-{selected_epoch}-{selected_variant}.pt").is_file()
        assert (out_dir / "last.pt").is_file()
        calib_path = out_dir / "calibration.json"
        assert calib_path.is_file(), f"Missing calibration.json for {exp_id}: {calib_path}"
        calib_sha = sha256_file(calib_path)
        frozen_exp = {
            "status": "frozen_before_holdout_prediction",
            "experiment_id": exp_id,
            "name": exp_cfg["name"],
            "selected_epoch": selected_epoch,
            "selected_variant": selected_variant,
            "guardrail_passed": leaf_meta["guardrail_passed"],
            "calibration_sha256": calib_sha,
            "sha256": {name: sha256_file(model_dir / name) for name in CNN_GRU_FILES},
            "registration_sha256": sha256_file(reg_path),
            "manifest_sha256": sha256_file(manifest_dst),
            "init_checkpoint_sha256": sha256_file(init_ckpt_path) if init_ckpt_path is not None else None,
            "frozen_utc": datetime.now(timezone.utc).isoformat(),
        }
        tmp_f = lock_path.with_suffix(".pending")
        tmp_f.write_text(json.dumps(frozen_exp, indent=2) + "\\n", encoding="utf-8")
        os.replace(tmp_f, lock_path)
        frozen_all["experiments"][exp_id] = {
            "frozen_model_sha256": sha256_file(lock_path),
            "lock_file": lock_path.name,
            **frozen_exp,
        }
        if drive_mounted:
            for fname in CNN_GRU_FILES:
                atomic_copy(model_dir / fname, drive_exp / "model" / fname)
            for name in ("phase1-frozen-lock.json", "frozen-model.json", "history.json", "calibration.json", "train.log"):
                if (out_dir / name).is_file():
                    atomic_copy(out_dir / name, drive_exp / name)
        if exp_id == "G2_v3_A_cont":
            if not leaf_meta["guardrail_passed"] and not ALLOW_CONTINUE_ON_A_GUARDRAIL_FAIL:
                raise RuntimeError(
                    "STOP GATE: G2_v3_A_cont failed guardrail_passed; refusing to launch G2_v3_B_recipe "
                    "(set ALLOW_CONTINUE_ON_A_GUARDRAIL_FAIL = True to override)"
                )
            verify_calibration_gate(
                calib_path,
                exp_id,
                expected_sha256=calib_sha,
                require_sha256=True,
                context="A->B",
            )

    frozen_root = WORKDIR / "frozen-model.json"
    tmp_root = frozen_root.with_suffix(".pending")
    tmp_root.write_text(json.dumps(frozen_all, indent=2) + "\\n", encoding="utf-8")
    os.replace(tmp_root, frozen_root)

    train_zip = CONTENT / "g2-leaf-v3-train-results.zip"
    with ZipFile(train_zip.with_suffix(".pending"), "w", ZIP_STORED) as zf:
        zf.write(frozen_root, "frozen-model.json")
        for exp_id in EXPERIMENTS:
            out_dir = runs_dir / exp_id
            for name in CNN_GRU_FILES:
                zf.write(out_dir / "model" / name, f"{exp_id}/model/{name}")
            for name in ("phase1-frozen-lock.json", "frozen-model.json", "history.json", "calibration.json", "train.log"):
                if (out_dir / name).is_file():
                    zf.write(out_dir / name, f"{exp_id}/{name}")
    os.replace(train_zip.with_suffix(".pending"), train_zip)
    if drive_mounted:
        atomic_copy(train_zip, drive_run / train_zip.name)
    print("G2_LEAF_V3_PHASE1_FROZEN", train_zip.name, sha256_file(train_zip), flush=True)
"""

_HOLDOUT_EVAL_SCRIPT = """import csv, hashlib, importlib.metadata as meta, json, sys
from pathlib import Path
from PIL import Image
import torch
from ai.cnn_gru_inference import CnnGruPredictor, validate_cnn_gru_export
from ai.cnn_gru_model import cnn_gru_eval_transform
from ai.dinov2_field import summarize
from ai.dinov3_field import CLASSES
from ai.dinov3_inference import prediction_from_logits

assert meta.version("Pillow") == "13.0.0", meta.version("Pillow")
assert torch.cuda.is_available()
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

workdir = Path(sys.argv[1])
experiments = sys.argv[2].split(",")
holdout_names = [n for n in sys.argv[3].split(",") if n]
holdout = workdir / "holdout"
datasets = {}
for name in holdout_names:
    root = holdout / name
    rows = list(csv.DictReader((root / "test.csv").open(encoding="utf-8", newline="")))
    assert rows and {r["split"] for r in rows} == {"test"}, name
    for r in rows:
        with (root / r["path"]).open("rb") as s:
            assert hashlib.file_digest(s, "sha256").hexdigest() == r["sha256"], r["path"]
    datasets[name] = (root, rows)

parity_dir = workdir / "parity-png"
parity_dir.mkdir(parents=True, exist_ok=True)
parity_candidates = (
    [(ds_name, datasets[ds_name][1][0]) for ds_name in holdout_names]
    + [(ds_name, datasets[ds_name][1][-1]) for ds_name in holdout_names]
)
parity_inputs = []
for idx, (ds_name, row) in enumerate(parity_candidates[:5]):
    src = holdout / ds_name / row["path"]
    png_path = parity_dir / f"parity-{idx:02d}-{ds_name}.png"
    with Image.open(src) as im:
        im.convert("RGB").save(png_path, format="PNG", compress_level=0)
    with png_path.open("rb") as s:
        png_sha = hashlib.file_digest(s, "sha256").hexdigest()
    parity_inputs.append({
        "index": idx, "dataset": ds_name, "source_path": row["path"],
        "class_id": row["class_id"], "png_name": png_path.name, "png_sha256": png_sha,
        "png_path": str(png_path),
    })

device = torch.device("cuda")
for exp_id in experiments:
    exp_dir = workdir / "runs" / exp_id
    model_dir = exp_dir / "model"
    meta_cfg = validate_cnn_gru_export(model_dir, require_trained=True)
    leaf_cfg = json.loads((model_dir / "leaf-classifier.json").read_text(encoding="utf-8"))
    size = int(meta_cfg.get("size") or leaf_cfg.get("size") or 288)
    prep = (
        meta_cfg.get("preprocessing")
        or leaf_cfg.get("preprocessing")
        or {
            "mean": meta_cfg.get("mean") or leaf_cfg["mean"],
            "std": meta_cfg.get("std") or leaf_cfg["std"],
        }
    )
    temp = float(meta_cfg["temperature"])
    thresh = float(meta_cfg["threshold"])
    ver = str(meta_cfg["model_version"])
    cpu_pred = CnnGruPredictor(model_dir, require_trained=True)
    gpu_pred = CnnGruPredictor(model_dir, require_trained=True)
    gpu_model = gpu_pred._model.to(device).eval()
    transform = cnn_gru_eval_transform(size, prep["mean"], prep["std"])

    holdout_metrics = {}
    for ds_name, (root, rows) in datasets.items():
        records, labels = [], []
        with torch.inference_mode():
            for start in range(0, len(rows), 32):
                batch_rows = rows[start : start + 32]
                tensors = []
                for r in batch_rows:
                    with Image.open(root / r["path"]) as im:
                        im.load()
                        tensors.append(transform(im))
                x = torch.stack(tensors).to(device=device, dtype=torch.float32)
                logits = 0.5 * (gpu_model(x).float() + gpu_model(torch.flip(x, dims=[-1])).float())
                for r, row_logits in zip(batch_rows, logits.cpu(), strict=True):
                    pred = prediction_from_logits(row_logits.unsqueeze(0), ver, temperature=temp, threshold=thresh)
                    top = pred.top_k[0].class_id if pred.top_k else CLASSES[int(row_logits.argmax().item())]
                    conf = pred.top_k[0].score if pred.top_k else 0.0
                    raw_top = CLASSES[int(row_logits.argmax().item())]
                    labels.append(raw_top)
                    records.append({
                        **r, "prediction": pred.class_id or "uncertain",
                        "raw_top1": raw_top, "top1_positive": top, "confidence": conf, "status": pred.status,
                        "logits": json.dumps([round(float(v), 7) for v in row_logits.tolist()]),
                    })
        pred_csv = exp_dir / f"{exp_id}-{ds_name}-predictions.csv"
        with pred_csv.open("w", encoding="utf-8", newline="") as stream:
            fields = ("path", "sha256", "class_id", "source", "domain", "group",
                      "prediction", "raw_top1", "top1_positive", "confidence", "status", "logits")
            writer = csv.DictWriter(stream, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records)
        holdout_metrics[ds_name] = summarize(rows, labels)
    (exp_dir / "holdout-metrics.json").write_text(json.dumps(holdout_metrics, indent=2) + "\\n", encoding="utf-8")

    parity_rows = []
    max_abs = 0.0
    for item in parity_inputs:
        with Image.open(item["png_path"]) as im:
            im.load()
            cpu_out = cpu_pred.predict(im)
            x_cpu = transform(im).unsqueeze(0).to(dtype=torch.float32)
            x_gpu = x_cpu.to(device=device)
            with torch.inference_mode():
                gpu_logits = 0.5 * (gpu_model(x_gpu).float() + gpu_model(torch.flip(x_gpu, dims=[-1])).float())
                cpu_logits = 0.5 * (cpu_pred._model(x_cpu).float() + cpu_pred._model(torch.flip(x_cpu, dims=[-1])).float())
            diff = float((gpu_logits.cpu() - cpu_logits).abs().max().item())
            max_abs = max(max_abs, diff)
            assert diff < 1e-5, f"Parity diff {diff} >= 1e-5 on {item['png_name']}"
            gpu_pred_out = prediction_from_logits(gpu_logits.cpu(), ver, temperature=temp, threshold=thresh)
            assert gpu_pred_out.class_id == cpu_out.class_id and gpu_pred_out.status == cpu_out.status
            parity_rows.append({
                "index": item["index"], "dataset": item["dataset"], "png_name": item["png_name"],
                "png_sha256": item["png_sha256"], "source_path": item["source_path"],
                "true_class_id": item["class_id"],
                "cpu_status": cpu_out.status, "cpu_class_id": cpu_out.class_id,
                "cpu_logits_fp32": cpu_logits.squeeze(0).tolist(),
                "gpu_logits_fp32": gpu_logits.squeeze(0).cpu().tolist(),
                "max_abs_diff_gpu_vs_cpu": diff,
            })
    (exp_dir / "parity-png-fp32.json").write_text(
        json.dumps({"max_abs_diff": max_abs, "samples": parity_rows}, indent=2) + "\\n",
        encoding="utf-8",
    )
    del cpu_pred, gpu_pred, gpu_model
    torch.cuda.empty_cache()
    print("HOLDOUT_AND_PARITY_OK", exp_id, "max_abs_diff", max_abs, flush=True)
"""

_HOLDOUT_BODY = """
CONTENT = Path("/content")
RUN_ID = __RUN_ID__
WORKDIR = Path(__WORKDIR__)
EXPERIMENTS = __EXPERIMENTS__
EXPECTED_HOLDOUTS = __EXPECTED_HOLDOUTS__


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_unzip(archive: Path, dest: Path) -> None:
    dest_resolved = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as zf:
        entries = zf.infolist()
        assert len(entries) == len({e.filename for e in entries}), archive.name
        for entry in entries:
            assert not stat.S_ISLNK(entry.external_attr >> 16), entry.filename
            target = (dest / entry.filename).resolve()
            assert target.is_relative_to(dest_resolved), entry.filename
        zf.extractall(dest)


drive_root = Path("/content/drive/MyDrive")
drive_mounted = ensure_drive_mounted(drive_root)

code_dir = WORKDIR / "code"
reg_path = code_dir / "registration-v3.json"
reg = json.loads(reg_path.read_text(encoding="utf-8"))
frozen_root = json.loads((WORKDIR / "frozen-model.json").read_text(encoding="utf-8"))
assert frozen_root["status"] == "frozen_before_holdout_prediction"
for exp_id in EXPERIMENTS:
    exp_cfg = reg["experiments"][exp_id]
    manifest_rel = exp_cfg.get("manifest_relpath", "manifests/train-val-calib-v3.csv")
    manifest_dst = WORKDIR / "data" / Path(manifest_rel).name
    lock_path = WORKDIR / "runs" / exp_id / "phase1-frozen-lock.json"
    f_path = lock_path if lock_path.is_file() else (WORKDIR / "runs" / exp_id / "frozen-model.json")
    assert sha256_file(f_path) == frozen_root["experiments"][exp_id]["frozen_model_sha256"], exp_id
    f_exp = json.loads(f_path.read_text(encoding="utf-8"))
    check_frozen_inputs(f_exp, exp_id, reg_path, manifest_dst)
    assert f_exp["status"] == "frozen_before_holdout_prediction", exp_id
    for fname, expected in f_exp["sha256"].items():
        assert sha256_file(WORKDIR / "runs" / exp_id / "model" / fname) == expected, (exp_id, fname)
    verify_calibration_gate(
        WORKDIR / "runs" / exp_id / "calibration.json",
        exp_id,
        expected_sha256=f_exp.get("calibration_sha256"),
        require_sha256=True,
        context="holdout",
    )

holdout_dir = WORKDIR / "holdout"
assert sha256_file(CONTENT / "g2-leaf-v3-holdout.zip") == reg["inputs_sha256"]["g2_leaf_v3_holdout_zip"]
safe_unzip(CONTENT / "g2-leaf-v3-holdout.zip", holdout_dir)
holdout_names = list(reg.get("holdout_datasets", EXPECTED_HOLDOUTS))
assert set(EXPECTED_HOLDOUTS).issubset(holdout_names), holdout_names
for name in holdout_names:
    assert sha256_file(holdout_dir / name / "test.csv") == reg["inputs_sha256"][f"{name}_test_csv"], name

eval_script = __EVAL_SCRIPT__
eval_path = WORKDIR / "run_holdout_eval.py"
eval_path.write_text(eval_script, encoding="utf-8")
runtime_deps = WORKDIR / "runtime-deps"
env = os.environ.copy()
env["PYTHONPATH"] = os.pathsep.join([str(runtime_deps), str(code_dir)]) + (
    os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
)
subprocess.run(
    [sys.executable, "-u", str(eval_path), str(WORKDIR), ",".join(EXPERIMENTS), ",".join(holdout_names)],
    env=env,
    check=True,
)

test_zip = CONTENT / "g2-leaf-v3-test-results.zip"
with ZipFile(test_zip.with_suffix(".pending"), "w", ZIP_STORED) as zf:
    zf.write(WORKDIR / "frozen-model.json", "frozen-model.json")
    for png in sorted((WORKDIR / "parity-png").glob("*.png")):
        zf.write(png, f"parity-png/{png.name}")
    for exp_id in EXPERIMENTS:
        exp_dir = WORKDIR / "runs" / exp_id
        for item in sorted(exp_dir.glob("*.csv")) + sorted(exp_dir.glob("*.json")):
            zf.write(item, f"{exp_id}/{item.name}")
os.replace(test_zip.with_suffix(".pending"), test_zip)
if drive_mounted:
    drive_run = drive_root / "TomatoAI" / RUN_ID
    drive_run.mkdir(parents=True, exist_ok=True)
    tmp_drive = drive_run / (test_zip.name + ".pending")
    shutil.copy2(test_zip, tmp_drive)
    os.replace(tmp_drive, drive_run / test_zip.name)
print("G2_LEAF_V3_PHASE2_DONE", test_zip.name, sha256_file(test_zip), flush=True)
"""


def _render(header: str, body: str, replacements: dict[str, str]) -> str:
    text = header + body.lstrip("\n")
    for key, value in replacements.items():
        text = text.replace(key, value)
    return text


def preflight_cell(
    run_id: str = DEFAULT_RUN_ID,
    workdir: str = DEFAULT_WORKDIR,
) -> str:
    """Return Colab preflight cell checking NVIDIA L4, >=28 GiB disk, and isolated Pillow==13.0.0."""
    header = (
        'if not __debug__: raise RuntimeError("Assertions required")\n'
        "import json\nimport os\nimport secrets\nimport shutil\n"
        "import subprocess\nimport sys\n"
        "from datetime import datetime, timezone\nfrom pathlib import Path\n"
        "import torch\n\n"
    )
    return _render(
        header,
        _PREFLIGHT_BODY,
        {
            "__RUN_ID__": repr(run_id),
            "__WORKDIR__": repr(workdir),
            "__PROBE__": repr(_PREFLIGHT_PROBE),
        },
    )


def stage_cell(
    manifest_parts: dict[str, Any] | None = None,
    *,
    code_bundle: dict[str, Any] | None = None,
    run_id: str = DEFAULT_RUN_ID,
    target_dir: str = "/content",
) -> str:
    """Return Colab staging cell supporting Drive auto-mount/copy and <=50 MiB chunked files.upload."""
    bundle_dir = _REPO_ROOT / ".scratch" / run_id / "bundle"
    if manifest_parts is None:
        mp_path = bundle_dir / "parts/manifest-parts.json"
        if mp_path.is_file():
            manifest_parts = json.loads(mp_path.read_text(encoding="utf-8"))
    if code_bundle is None:
        bh_path = bundle_dir / "bundle-hashes.json"
        if bh_path.is_file():
            bh = json.loads(bh_path.read_text(encoding="utf-8"))
            if isinstance(bh.get("code_zip"), dict):
                code_bundle = bh["code_zip"]
    archives = (manifest_parts or {}).get("archives", [])
    code_spec = code_bundle or {
        "name": "g2-leaf-v3-code.zip",
        "bytes": None,
        "sha256": None,
    }
    header = (
        'if not __debug__: raise RuntimeError("Assertions required")\n'
        "import hashlib\nimport os\nimport shutil\n"
        "from pathlib import Path\n\n"
    )
    return _render(
        header,
        _DRIVE_GUARD + _STAGE_BODY,
        {
            "__RUN_ID__": repr(run_id),
            "__TARGET_DIR__": repr(target_dir),
            "__ARCHIVES__": repr(archives),
            "__CODE_SPEC__": repr(code_spec),
        },
    )


upload_cell = stage_cell


def train_cell(
    experiments: tuple[str, ...] = DEFAULT_EXPERIMENTS,
    *,
    run_id: str = DEFAULT_RUN_ID,
    workdir: str = DEFAULT_WORKDIR,
) -> str:
    """Return Colab Phase 1 training + calibration + phase1-frozen-lock cell."""
    header = (
        'if not __debug__: raise RuntimeError("Assertions required")\n'
        "import hashlib\nimport json\nimport math\nimport os\nimport shutil\nimport stat\n"
        "import subprocess\nimport sys\n"
        "from datetime import datetime, timezone\nfrom pathlib import Path\n"
        "from zipfile import ZIP_STORED, ZipFile\n\n"
    )
    return _render(
        header,
        _DRIVE_GUARD + _FROZEN_INPUT_CHECK + _TRAIN_BODY,
        {
            "__RUN_ID__": repr(run_id),
            "__WORKDIR__": repr(workdir),
            "__EXPERIMENTS__": repr(tuple(experiments)),
        },
    )


def holdout_eval_cell(
    experiments: tuple[str, ...] = DEFAULT_EXPERIMENTS,
    *,
    run_id: str = DEFAULT_RUN_ID,
    workdir: str = DEFAULT_WORKDIR,
) -> str:
    """Return Colab Phase 2 holdout evaluation + 5 lossless PNG FP32 parity cell."""
    header = (
        'if not __debug__: raise RuntimeError("Assertions required")\n'
        "import hashlib\nimport json\nimport math\nimport os\nimport shutil\nimport stat\n"
        "import subprocess\nimport sys\n"
        "from pathlib import Path\n"
        "from zipfile import ZIP_STORED, ZipFile\n\n"
    )
    return _render(
        header,
        _DRIVE_GUARD + _FROZEN_INPUT_CHECK + _HOLDOUT_BODY,
        {
            "__RUN_ID__": repr(run_id),
            "__WORKDIR__": repr(workdir),
            "__EXPERIMENTS__": repr(tuple(experiments)),
            "__EXPECTED_HOLDOUTS__": repr(DEFAULT_HOLDOUT_DATASETS),
            "__EVAL_SCRIPT__": repr(_HOLDOUT_EVAL_SCRIPT),
        },
    )


def build_notebook(
    *,
    run_id: str = DEFAULT_RUN_ID,
    workdir: str = DEFAULT_WORKDIR,
    experiments: tuple[str, ...] = DEFAULT_EXPERIMENTS,
    manifest_parts: dict[str, Any] | None = None,
    code_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a 4-code-cell Colab notebook JSON dict referencing colab_cells_v3."""
    cells_src = [
        preflight_cell(run_id=run_id, workdir=workdir),
        stage_cell(
            manifest_parts,
            code_bundle=code_bundle,
            run_id=run_id,
        ),
        train_cell(experiments, run_id=run_id, workdir=workdir),
        holdout_eval_cell(experiments, run_id=run_id, workdir=workdir),
    ]
    intro = {
        "cell_type": "markdown",
        "id": "g2leafv3_00",
        "metadata": {},
        "source": [
            "# G2-Leaf v3: ConvNeXt-Tiny + Axial-BiGRU A/B on Colab L4\n",
            "\n",
            f"Run ID: `{run_id}` | Experiments: `{', '.join(experiments)}`.\n",
            "\n",
            "1. Preflight `NVIDIA L4`, `>= 28 GiB` disk on `/content`, and isolated `Pillow==13.0.0`.\n",
            f"2. Auto-mount Drive and stage archives from `MyDrive/TomatoAI/{run_id}/` (cleaning temporary parts after verification).\n",
            "3. Train & calibrate Branch A (`init_checkpoint`) and Branch B (`v3_field` + `bg_pool`) with `--verify-hashes`, enforce A guardrail gate, freeze `phase1-frozen-lock.json` & `frozen-model.json`.\n",
            "4. Verify Phase 1 freeze & `negative_rejection_rate_at_threshold >= 0.95`, then evaluate locked holdouts (`legacy`, `external`, `plantdisease`, `new_unseen_holdout`) & FP32 CPU/GPU parity.\n",
        ],
    }
    nb_cells: list[dict[str, Any]] = [intro]
    for idx, src in enumerate(cells_src, start=1):
        nb_cells.append(
            {
                "cell_type": "code",
                "id": f"g2leafv3_{idx:02d}",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in src.rstrip("\n").splitlines()],
            }
        )
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": []},
            "kernelspec": {
                "display_name": "Python 3",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "cells": nb_cells,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cell",
        choices=("preflight", "stage", "upload", "train", "holdout"),
        required=True,
    )
    args = parser.parse_args()
    builders: dict[str, Callable[[], str]] = {
        "preflight": preflight_cell,
        "stage": stage_cell,
        "upload": upload_cell,
        "train": train_cell,
        "holdout": holdout_eval_cell,
    }
    print(builders[args.cell]())


if __name__ == "__main__":
    main()
