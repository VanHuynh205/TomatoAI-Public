"""Regression tests for G2-Leaf v3 Colab operational gates and fail-closed packaging."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Self
from zipfile import ZipFile

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PROGRESS_DIR = REPO_ROOT / "docs/progress/2026-11-29-g2-leaf-v3"
PACKAGE_V3_PATH = PROGRESS_DIR / "package_v3.py"
COLAB_CELLS_V3_PATH = PROGRESS_DIR / "colab_cells_v3.py"
CNN_GRU_FILES = ("leaf-classifier.json", "model.safetensors", "cnn-gru-release.json")


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _setup_split_lock_fixtures(tmp_path: Path) -> dict[str, Path]:
    manifests = tmp_path / "manifests"
    hs = tmp_path / "hash_screen"
    manifests.mkdir(parents=True)
    hs.mkdir(parents=True)

    manifest_csv = manifests / "train-val-calib-v3.csv"
    _write_csv(
        manifest_csv,
        ["path", "sha256", "class_id", "split"],
        [{"path": "a.jpg", "sha256": "1" * 64, "class_id": "healthy", "split": "train"}],
    )
    holdout_csv = manifests / "new-unseen-holdout.csv"
    _write_csv(
        holdout_csv,
        ["path", "sha256", "class_id", "split"],
        [{"path": "h.jpg", "sha256": "2" * 64, "class_id": "healthy", "split": "test"}],
    )
    bg_index_csv = manifests / "bg-pool-index.csv"
    _write_csv(
        bg_index_csv,
        ["path", "sha256", "original_sha256"],
        [{"path": "bg/0.jpg", "sha256": "3" * 64, "original_sha256": "4" * 64}],
    )
    (hs / "summary.json").write_text(
        json.dumps({"corpora": {"plantdisease": {"rows": 210}}}), encoding="utf-8"
    )
    _write_csv(
        hs / "images.csv",
        ["corpus", "path", "expected_sha256"],
        [{"corpus": "plantdisease", "path": "p.jpg", "expected_sha256": "5" * 64}],
    )
    _write_csv(
        hs / "pairs.csv",
        ["corpus_a", "corpus_b", "match_type"],
        [],
    )
    signoff_json = tmp_path / "user-signoff-v3.json"
    signoff_json.write_text(
        json.dumps(
            {
                "license_scope": "group_b_academic",
                "signed_off_utc": "2026-11-29T12:00:00Z",
                "promotion_criteria_approved": True,
                "colab_budget_authorized_cu": 12.0,
            }
        ),
        encoding="utf-8",
    )
    hist_zip = tmp_path / "historical-holdout.zip"
    with ZipFile(hist_zip, "w") as zf:
        zf.writestr("legacy/test.csv", "path,sha256,class_id,split\nl.jpg," + "6" * 64 + ",healthy,test\n")

    return {
        "manifest": manifest_csv,
        "holdout": holdout_csv,
        "hash_screen": hs,
        "bg_index": bg_index_csv,
        "signoff": signoff_json,
        "hist_zip": hist_zip,
    }


@pytest.mark.parametrize(
    "missing_rel",
    [
        "hash_screen/images.csv",
        "hash_screen/pairs.csv",
        "manifests/bg-pool-index.csv",
        "user-signoff-v3.json",
    ],
)
def test_packaging_split_lock_rejects_missing_required_artifacts(
    tmp_path: Path, missing_rel: str
) -> None:
    pkg = _load_module("package_v3", PACKAGE_V3_PATH)
    fx = _setup_split_lock_fixtures(tmp_path)
    (tmp_path / missing_rel).unlink()

    with pytest.raises(FileNotFoundError):
        pkg._validate_split_lock_before_packaging(
            fx["manifest"],
            fx["holdout"],
            fx["hash_screen"],
            fx["hist_zip"],
            bg_pool_index_csv=fx["bg_index"],
            signoff_path=fx["signoff"],
        )


def test_packaging_split_lock_forwards_all_required_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = _load_module("package_v3", PACKAGE_V3_PATH)
    fx = _setup_split_lock_fixtures(tmp_path)
    captured: dict[str, Any] = {}

    class _FakeMod:
        @staticmethod
        def validate_v3_split_lock(rows: Any, **kwargs: Any) -> dict[str, Any]:
            captured["rows"] = rows
            captured.update(kwargs)
            return {"status": "ok"}

    monkeypatch.setattr(pkg, "_load_local_module", lambda *_a, **_kw: _FakeMod)
    report = pkg._validate_split_lock_before_packaging(
        fx["manifest"],
        fx["holdout"],
        fx["hash_screen"],
        fx["hist_zip"],
        bg_pool_index_csv=fx["bg_index"],
        signoff_path=fx["signoff"],
    )
    assert report == {"status": "ok"}
    assert captured["hash_screen_images"] is not None and len(captured["hash_screen_images"]) == 1
    assert captured["hash_screen_pairs"] is not None
    assert captured["bg_pool_rows"] is not None and len(captured["bg_pool_rows"]) == 1
    assert captured["signoff"]["license_scope"] == "group_b_academic"


def test_registration_pins_branch_b_pretrained_sha256_and_max_domain_shares() -> None:
    pkg = _load_module("package_v3", PACKAGE_V3_PATH)
    cfg_a = pkg._branch_a_experiment_config()
    cfg_b = pkg._branch_b_experiment_config()

    assert cfg_a["pretrained_sha256"] is None
    assert cfg_b["pretrained_sha256"] == pkg.PRETRAINED_SHA256
    assert len(cfg_b["pretrained_sha256"]) == 64
    assert all(ch in "0123456789abcdef" for ch in cfg_b["pretrained_sha256"])
    assert cfg_a["max_domain_shares"] == {"greenhouse": 0.43}
    assert cfg_b["max_domain_shares"] == {"greenhouse": 0.43}


def test_preflight_requires_28_gib_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    cells = _load_module("colab_cells_v3", COLAB_CELLS_V3_PATH)
    src = cells.preflight_cell(workdir=str(tmp_path / "wd"))
    assert "28 * 1024**3" in src
    pf_path = tmp_path / "preflight.py"
    pf_path.write_text(src.replace('"/content"', repr(str(tmp_path))), encoding="utf-8")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx=0: "NVIDIA L4")
    usage_cls = type(shutil.disk_usage(str(tmp_path)))
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _p: usage_cls(50 * 1024**3, 30 * 1024**3, 20 * 1024**3)
    )
    with pytest.raises(AssertionError, match="28 GiB"):
        runpy.run_path(str(pf_path))


def test_stage_cell_drive_guard_and_part_cleanup(tmp_path: Path) -> None:
    cells = _load_module("colab_cells_v3", COLAB_CELLS_V3_PATH)
    content = tmp_path / "content"
    content.mkdir()
    drive_root = tmp_path / "drive"

    part0 = b"hello-"
    part1 = b"world!"
    full = part0 + part1
    code_bytes = b"PK\x05\x06" + b"\x00" * 18

    manifest_parts = {
        "archives": [
            {
                "archive_name": "g2-leaf-v3-data.zip",
                "total_bytes": len(full),
                "sha256": hashlib.sha256(full).hexdigest(),
                "parts": [
                    {
                        "part_name": "g2-leaf-v3-data.part-00.bin",
                        "bytes": len(part0),
                        "sha256": hashlib.sha256(part0).hexdigest(),
                    },
                    {
                        "part_name": "g2-leaf-v3-data.part-01.bin",
                        "bytes": len(part1),
                        "sha256": hashlib.sha256(part1).hexdigest(),
                    },
                ],
            }
        ]
    }
    code_bundle = {
        "name": "g2-leaf-v3-code.zip",
        "bytes": len(code_bytes),
        "sha256": hashlib.sha256(code_bytes).hexdigest(),
    }

    script = cells.stage_cell(
        manifest_parts=manifest_parts,
        code_bundle=code_bundle,
        target_dir=str(content),
    )
    script = script.replace('assert str(target) == "/content"', "assert True")
    script = script.replace(
        'Path("/content/drive/MyDrive")', f"Path({str(drive_root)!r})"
    )
    stage_path = tmp_path / "stage.py"
    stage_path.write_text(script, encoding="utf-8")

    # 1. Fail-closed when Drive is not mounted and ALLOW_NO_DRIVE is False
    with pytest.raises(RuntimeError, match="Google Drive not mounted"):
        runpy.run_path(str(stage_path))

    # 2. Succeeds when Drive is mounted, assembles archive, and unlinks temporary parts
    drive_run = drive_root / "TomatoAI" / cells.DEFAULT_RUN_ID
    drive_run.mkdir(parents=True)
    (drive_run / "g2-leaf-v3-data.part-00.bin").write_bytes(part0)
    (drive_run / "g2-leaf-v3-data.part-01.bin").write_bytes(part1)
    (drive_run / "g2-leaf-v3-code.zip").write_bytes(code_bytes)

    runpy.run_path(str(stage_path))
    assert (content / "g2-leaf-v3-data.zip").read_bytes() == full
    assert not (content / "g2-leaf-v3-data.part-00.bin").exists()
    assert not (content / "g2-leaf-v3-data.part-01.bin").exists()


def _make_code_zip(
    tmp_path: Path, experiments: dict[str, dict[str, Any]], data_zip_sha: str = ""
) -> tuple[Path, bytes, bytes]:
    code_src = tmp_path / "code_src"
    (code_src / "manifests").mkdir(parents=True)
    manifest_bytes = b"path,sha256,class_id,split\na.jpg," + b"1" * 64 + b",healthy,train\n"
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    (code_src / "manifests/train-val-calib-v3.csv").write_bytes(manifest_bytes)
    reg_bytes = json.dumps(
        {
            "inputs_sha256": {
                "train_val_calib_v3_csv": manifest_sha,
                "g2_leaf_v3_data_zip": data_zip_sha,
            },
            "experiments": experiments,
        }
    ).encode("utf-8")
    (code_src / "registration-v3.json").write_bytes(reg_bytes)
    (code_src / "bundle-hashes.json").write_text('{"files_sha256": {}}', encoding="utf-8")
    code_zip = tmp_path / "g2-leaf-v3-code.zip"
    with ZipFile(code_zip, "w") as zf:
        for p in code_src.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(code_src))
    return code_zip, reg_bytes, manifest_bytes


def test_train_cell_resumes_cleanly_after_trainer_frozen_model_json_and_cleans_data_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulate interruption right after calibrate_and_export writes out_dir/frozen-model.json."""
    cells = _load_module("colab_cells_v3", COLAB_CELLS_V3_PATH)
    drive_root = tmp_path / "drive"
    drive_run = drive_root / "TomatoAI" / cells.DEFAULT_RUN_ID
    drive_run.mkdir(parents=True)

    # Create data.zip in both /content (tmp_path) and Drive to test post-extract cleanup
    data_zip = tmp_path / "g2-leaf-v3-data.zip"
    with ZipFile(data_zip, "w") as zf:
        zf.writestr("dummy.txt", "ok")
    data_zip_sha = hashlib.sha256(data_zip.read_bytes()).hexdigest()
    shutil.copy2(data_zip, drive_run / data_zip.name)

    _make_code_zip(
        tmp_path,
        {"G2_v3_A_cont": {"name": "a_cont"}},
        data_zip_sha=data_zip_sha,
    )

    # Simulate interruption right after ai/cnn_gru_train.py's calibrate_and_export wrote
    # out_dir/frozen-model.json (schema v1 export receipt) + last.pt, BEFORE Cell 3 wrote phase1-frozen-lock.json
    out_dir = tmp_path / "runs/G2_v3_A_cont"
    out_dir.mkdir(parents=True)
    trainer_receipt = {
        "schema_version": 1,
        "frozen_at_utc": "2026-11-29T18:00:00+00:00",
        "model_version": "convnext_tiny_axial_bigru_v3_a_cont",
        "architecture": "convnext_tiny",
        "selected_epoch": 1,
        "selected_variant": "ema",
        "temperature": 1.1,
        "threshold": 0.65,
        "bundle_dir": str(out_dir / "model"),
        "files_sha256": {name: "0" * 64 for name in CNN_GRU_FILES},
    }
    raw_trainer_receipt = json.dumps(trainer_receipt, indent=2).encode("utf-8")
    (out_dir / "frozen-model.json").write_bytes(raw_trainer_receipt)
    (out_dir / "last.pt").write_bytes(b"ckpt")

    seen_cmds: list[list[str]] = []

    class _FakeProc:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            seen_cmds.append(cmd)
            self.stdout = io.StringIO("RESUMED_OK\n")

        def __enter__(self) -> Self:
            model_dir = out_dir / "model"
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "leaf-classifier.json").write_text(
                json.dumps(
                    {
                        "selected_epoch": 1,
                        "selected_variant": "ema",
                        "guardrail_passed": True,
                    }
                ),
                encoding="utf-8",
            )
            (model_dir / "model.safetensors").write_bytes(b"weights")
            (model_dir / "cnn-gru-release.json").write_text("{}", encoding="utf-8")
            (out_dir / "best-epoch-1-ema.pt").write_bytes(b"best")
            (out_dir / "calibration.json").write_text(
                json.dumps({"negative_rejection_rate_at_threshold": 0.97}),
                encoding="utf-8",
            )
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: None)
    monkeypatch.setattr(subprocess, "Popen", _FakeProc)

    script = cells.train_cell(("G2_v3_A_cont",), workdir=str(tmp_path))
    script = script.replace('Path("/content")', f"Path({str(tmp_path)!r})")
    script = script.replace(
        'Path("/content/drive/MyDrive")', f"Path({str(drive_root)!r})"
    )
    cell_path = tmp_path / "train_cell.py"
    cell_path.write_text(script, encoding="utf-8")

    # Must NOT raise ValueError("Conflicting frozen experiment inputs")!
    runpy.run_path(str(cell_path))

    assert len(seen_cmds) == 1
    assert "--resume" in seen_cmds[0]
    assert (out_dir / "phase1-frozen-lock.json").is_file()
    # Trainer's frozen-model.json must remain untouched
    assert (out_dir / "frozen-model.json").read_bytes() == raw_trainer_receipt
    # Combined root lock must exist
    root_lock = json.loads((tmp_path / "frozen-model.json").read_text(encoding="utf-8"))
    assert root_lock["experiments"]["G2_v3_A_cont"]["lock_file"] == "phase1-frozen-lock.json"
    # Local /content/g2-leaf-v3-data.zip must be unlinked after .extracted_ok when Drive copy exists
    assert (tmp_path / "data/.extracted_ok").is_file()
    assert not data_zip.exists()


def test_train_cell_stops_before_branch_b_when_branch_a_guardrail_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cells = _load_module("colab_cells_v3", COLAB_CELLS_V3_PATH)
    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    _make_code_zip(
        tmp_path,
        {
            "G2_v3_A_cont": {"name": "a_cont"},
            "G2_v3_B_recipe": {"name": "b_recipe"},
        },
    )
    (tmp_path / "data").mkdir()
    (tmp_path / "data/.extracted_ok").touch()

    launched_exps: list[str] = []

    class _FakeProc:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            exp_idx = cmd.index("--experiment") + 1
            self.exp_id = cmd[exp_idx]
            launched_exps.append(self.exp_id)
            self.stdout = io.StringIO("DONE\n")

        def __enter__(self) -> Self:
            out_dir = tmp_path / "runs" / self.exp_id
            model_dir = out_dir / "model"
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "leaf-classifier.json").write_text(
                json.dumps(
                    {
                        "selected_epoch": 1,
                        "selected_variant": "ema",
                        "guardrail_passed": False,
                    }
                ),
                encoding="utf-8",
            )
            (model_dir / "model.safetensors").write_bytes(b"weights")
            (model_dir / "cnn-gru-release.json").write_text("{}", encoding="utf-8")
            (out_dir / "best-epoch-1-ema.pt").write_bytes(b"best")
            (out_dir / "last.pt").write_bytes(b"last")
            (out_dir / "calibration.json").write_text(
                json.dumps({"negative_rejection_rate_at_threshold": 0.97}),
                encoding="utf-8",
            )
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: None)
    monkeypatch.setattr(subprocess, "Popen", _FakeProc)

    script = cells.train_cell(
        ("G2_v3_A_cont", "G2_v3_B_recipe"), workdir=str(tmp_path)
    )
    script = script.replace('Path("/content")', f"Path({str(tmp_path)!r})")
    script = script.replace(
        'Path("/content/drive/MyDrive")', f"Path({str(drive_root)!r})"
    )
    cell_path = tmp_path / "train_gate.py"
    cell_path.write_text(script, encoding="utf-8")

    with pytest.raises(RuntimeError, match="STOP GATE: G2_v3_A_cont failed guardrail_passed"):
        runpy.run_path(str(cell_path))
    assert launched_exps == ["G2_v3_A_cont"]


@pytest.mark.parametrize(
    ("bad_rate", "exc_type", "allow_override"),
    [
        (0.94, RuntimeError, False),
        (float("nan"), ValueError, True),
    ],
)
def test_holdout_cell_stops_before_unzip_when_neg_rejection_invalid_or_below_95(
    tmp_path: Path,
    bad_rate: float,
    exc_type: type[Exception],
    allow_override: bool,
) -> None:
    cells = _load_module("colab_cells_v3", COLAB_CELLS_V3_PATH)
    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    _, reg_bytes, manifest_bytes = _make_code_zip(
        tmp_path, {"G2_v3_A_cont": {"name": "a_cont"}}
    )
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "registration-v3.json").write_bytes(reg_bytes)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train-val-calib-v3.csv").write_bytes(manifest_bytes)

    run_dir = tmp_path / "runs/G2_v3_A_cont"
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True)
    hashes: dict[str, str] = {}
    for fname in CNN_GRU_FILES:
        (model_dir / fname).write_bytes(b"fixture")
        hashes[fname] = hashlib.sha256(b"fixture").hexdigest()

    calib_bytes = json.dumps(
        {"negative_rejection_rate_at_threshold": bad_rate}, allow_nan=True
    ).encode("utf-8")
    (run_dir / "calibration.json").write_bytes(calib_bytes)
    lock = {
        "status": "frozen_before_holdout_prediction",
        "experiment_id": "G2_v3_A_cont",
        "registration_sha256": hashlib.sha256(reg_bytes).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "calibration_sha256": hashlib.sha256(calib_bytes).hexdigest(),
        "sha256": hashes,
    }
    raw_lock = json.dumps(lock).encode("utf-8")
    (run_dir / "phase1-frozen-lock.json").write_bytes(raw_lock)
    (tmp_path / "frozen-model.json").write_text(
        json.dumps(
            {
                "status": "frozen_before_holdout_prediction",
                "run_id": cells.DEFAULT_RUN_ID,
                "experiments": {
                    "G2_v3_A_cont": {
                        "frozen_model_sha256": hashlib.sha256(raw_lock).hexdigest(),
                        "lock_file": "phase1-frozen-lock.json",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    script = cells.holdout_eval_cell(("G2_v3_A_cont",), workdir=str(tmp_path))
    script = script.replace('Path("/content")', f"Path({str(tmp_path)!r})")
    script = script.replace(
        'Path("/content/drive/MyDrive")', f"Path({str(drive_root)!r})"
    )
    if allow_override:
        script = script.replace(
            "ALLOW_LOW_NEG_REJECTION = False", "ALLOW_LOW_NEG_REJECTION = True"
        )
    cell_path = tmp_path / "holdout_gate.py"
    cell_path.write_text(script, encoding="utf-8")

    with pytest.raises(exc_type, match="negative_rejection_rate_at_threshold"):
        runpy.run_path(str(cell_path))
    assert not (tmp_path / "holdout").exists()


def test_train_cell_pilot_mode_uses_stop_after_epoch_and_does_not_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cells = _load_module("colab_cells_v3", COLAB_CELLS_V3_PATH)
    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    _make_code_zip(
        tmp_path,
        {
            "G2_v3_A_cont": {"name": "a_cont", "stage1_epochs": 1},
            "G2_v3_B_recipe": {"name": "b_recipe", "stage1_epochs": 2},
        },
    )
    (tmp_path / "data").mkdir()
    (tmp_path / "data/.extracted_ok").touch()

    seen_cmds: list[list[str]] = []

    class _FakePilotProc:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            seen_cmds.append(cmd)
            self.stdout = io.StringIO("PILOT_OK\n")

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: None)
    monkeypatch.setattr(subprocess, "Popen", _FakePilotProc)

    script = cells.train_cell(
        ("G2_v3_A_cont", "G2_v3_B_recipe"), workdir=str(tmp_path)
    )
    script = script.replace("PILOT_MODE = False", "PILOT_MODE = True")
    script = script.replace('Path("/content")', f"Path({str(tmp_path)!r})")
    script = script.replace(
        'Path("/content/drive/MyDrive")', f"Path({str(drive_root)!r})"
    )
    cell_path = tmp_path / "train_pilot.py"
    cell_path.write_text(script, encoding="utf-8")

    runpy.run_path(str(cell_path))

    assert len(seen_cmds) == 2
    stop_map = {
        cmd[cmd.index("--experiment") + 1]: (
            cmd[cmd.index("--stop-after-epoch") + 1],
            cmd[cmd.index("--output") + 1],
        )
        for cmd in seen_cmds
    }
    assert stop_map["G2_v3_A_cont"][0] == "2"
    assert stop_map["G2_v3_B_recipe"][0] == "3"
    assert "pilot_runs" in stop_map["G2_v3_A_cont"][1]
    assert "pilot_runs" in stop_map["G2_v3_B_recipe"][1]
    assert not (tmp_path / "frozen-model.json").exists()
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "g2-leaf-v3-train-results.zip").exists()


@pytest.mark.parametrize("mode", ["fresh", "resume"])
@pytest.mark.parametrize(
    ("bad_rate", "exc_type"),
    [(0.94, RuntimeError), (float("nan"), ValueError)],
)
def test_train_cell_blocks_branch_b_on_bad_neg_rejection_fresh_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    bad_rate: float,
    exc_type: type[Exception],
) -> None:
    cells = _load_module("colab_cells_v3", COLAB_CELLS_V3_PATH)
    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    _, reg_bytes, manifest_bytes = _make_code_zip(
        tmp_path,
        {
            "G2_v3_A_cont": {"name": "a_cont"},
            "G2_v3_B_recipe": {"name": "b_recipe"},
        },
    )
    (tmp_path / "data").mkdir()
    (tmp_path / "data/.extracted_ok").touch()

    calib_bytes = json.dumps(
        {"negative_rejection_rate_at_threshold": bad_rate}, allow_nan=True
    ).encode("utf-8")

    if mode == "resume":
        out_dir = tmp_path / "runs/G2_v3_A_cont"
        model_dir = out_dir / "model"
        model_dir.mkdir(parents=True)
        hashes: dict[str, str] = {}
        for fname in CNN_GRU_FILES:
            (model_dir / fname).write_bytes(b"fixture")
            hashes[fname] = hashlib.sha256(b"fixture").hexdigest()
        (out_dir / "calibration.json").write_bytes(calib_bytes)
        lock = {
            "status": "frozen_before_holdout_prediction",
            "experiment_id": "G2_v3_A_cont",
            "guardrail_passed": True,
            "registration_sha256": hashlib.sha256(reg_bytes).hexdigest(),
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "calibration_sha256": hashlib.sha256(calib_bytes).hexdigest(),
            "sha256": hashes,
        }
        (out_dir / "phase1-frozen-lock.json").write_text(
            json.dumps(lock), encoding="utf-8"
        )

    launched_exps: list[str] = []

    class _FakeProc:
        def __init__(self, cmd: list[str], **_kw: Any) -> None:
            self.exp_id = cmd[cmd.index("--experiment") + 1]
            launched_exps.append(self.exp_id)
            self.stdout = io.StringIO("DONE\n")

        def __enter__(self) -> Self:
            out_dir = tmp_path / "runs" / self.exp_id
            model_dir = out_dir / "model"
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "leaf-classifier.json").write_text(
                json.dumps(
                    {
                        "selected_epoch": 1,
                        "selected_variant": "ema",
                        "guardrail_passed": True,
                    }
                ),
                encoding="utf-8",
            )
            (model_dir / "model.safetensors").write_bytes(b"weights")
            (model_dir / "cnn-gru-release.json").write_text("{}", encoding="utf-8")
            (out_dir / "best-epoch-1-ema.pt").write_bytes(b"best")
            (out_dir / "last.pt").write_bytes(b"last")
            (out_dir / "calibration.json").write_bytes(calib_bytes)
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: None)
    monkeypatch.setattr(subprocess, "Popen", _FakeProc)

    script = cells.train_cell(
        ("G2_v3_A_cont", "G2_v3_B_recipe"), workdir=str(tmp_path)
    )
    script = script.replace('Path("/content")', f"Path({str(tmp_path)!r})")
    script = script.replace(
        'Path("/content/drive/MyDrive")', f"Path({str(drive_root)!r})"
    )
    cell_path = tmp_path / "train_neg_gate.py"
    cell_path.write_text(script, encoding="utf-8")

    with pytest.raises(exc_type, match="negative_rejection_rate_at_threshold"):
        runpy.run_path(str(cell_path))
    assert "G2_v3_B_recipe" not in launched_exps


@pytest.mark.parametrize("phase", ["train_cell", "holdout_eval_cell"])
def test_tampered_calibration_json_fails_calibration_sha256_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    cells = _load_module("colab_cells_v3", COLAB_CELLS_V3_PATH)
    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    _, reg_bytes, manifest_bytes = _make_code_zip(
        tmp_path, {"G2_v3_A_cont": {"name": "a_cont"}}
    )
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "registration-v3.json").write_bytes(reg_bytes)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / ".extracted_ok").touch()
    (data_dir / "train-val-calib-v3.csv").write_bytes(manifest_bytes)

    run_dir = tmp_path / "runs/G2_v3_A_cont"
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True)
    hashes: dict[str, str] = {}
    for fname in CNN_GRU_FILES:
        (model_dir / fname).write_bytes(b"fixture")
        hashes[fname] = hashlib.sha256(b"fixture").hexdigest()

    orig_calib = json.dumps({"negative_rejection_rate_at_threshold": 0.90}).encode("utf-8")
    tampered_calib = json.dumps({"negative_rejection_rate_at_threshold": 0.99}).encode("utf-8")
    (run_dir / "calibration.json").write_bytes(tampered_calib)

    lock = {
        "status": "frozen_before_holdout_prediction",
        "experiment_id": "G2_v3_A_cont",
        "guardrail_passed": True,
        "registration_sha256": hashlib.sha256(reg_bytes).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "calibration_sha256": hashlib.sha256(orig_calib).hexdigest(),
        "sha256": hashes,
    }
    raw_lock = json.dumps(lock).encode("utf-8")
    (run_dir / "phase1-frozen-lock.json").write_bytes(raw_lock)
    (tmp_path / "frozen-model.json").write_text(
        json.dumps(
            {
                "status": "frozen_before_holdout_prediction",
                "run_id": cells.DEFAULT_RUN_ID,
                "experiments": {
                    "G2_v3_A_cont": {
                        "frozen_model_sha256": hashlib.sha256(raw_lock).hexdigest(),
                        "lock_file": "phase1-frozen-lock.json",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: None)
    script = getattr(cells, phase)(("G2_v3_A_cont",), workdir=str(tmp_path))
    script = script.replace('Path("/content")', f"Path({str(tmp_path)!r})")
    script = script.replace(
        'Path("/content/drive/MyDrive")', f"Path({str(drive_root)!r})"
    )
    cell_path = tmp_path / "tamper_cell.py"
    cell_path.write_text(script, encoding="utf-8")

    with pytest.raises(ValueError, match="calibration.json SHA-256 mismatch"):
        runpy.run_path(str(cell_path))


@pytest.mark.parametrize("phase", ["train_cell", "holdout_eval_cell"])
@pytest.mark.parametrize("missing_calib_file", [False, True])
def test_legacy_frozen_model_lock_without_calibration_sha256_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    missing_calib_file: bool,
) -> None:
    cells = _load_module("colab_cells_v3", COLAB_CELLS_V3_PATH)
    drive_root = tmp_path / "drive"
    drive_root.mkdir()
    _, reg_bytes, manifest_bytes = _make_code_zip(
        tmp_path, {"G2_v3_A_cont": {"name": "a_cont"}}
    )
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    (code_dir / "registration-v3.json").write_bytes(reg_bytes)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / ".extracted_ok").touch()
    (data_dir / "train-val-calib-v3.csv").write_bytes(manifest_bytes)

    run_dir = tmp_path / "runs/G2_v3_A_cont"
    model_dir = run_dir / "model"
    model_dir.mkdir(parents=True)
    hashes: dict[str, str] = {}
    for fname in CNN_GRU_FILES:
        (model_dir / fname).write_bytes(b"fixture")
        hashes[fname] = hashlib.sha256(b"fixture").hexdigest()

    if not missing_calib_file:
        (run_dir / "calibration.json").write_text(
            json.dumps({"negative_rejection_rate_at_threshold": 0.98}),
            encoding="utf-8",
        )

    # Legacy frozen-model.json lock (no phase1-frozen-lock.json, no calibration_sha256)
    legacy_lock = {
        "status": "frozen_before_holdout_prediction",
        "experiment_id": "G2_v3_A_cont",
        "guardrail_passed": True,
        "registration_sha256": hashlib.sha256(reg_bytes).hexdigest(),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "sha256": hashes,
    }
    raw_lock = json.dumps(legacy_lock).encode("utf-8")
    (run_dir / "frozen-model.json").write_bytes(raw_lock)
    (tmp_path / "frozen-model.json").write_text(
        json.dumps(
            {
                "status": "frozen_before_holdout_prediction",
                "run_id": cells.DEFAULT_RUN_ID,
                "experiments": {
                    "G2_v3_A_cont": {
                        "frozen_model_sha256": hashlib.sha256(raw_lock).hexdigest(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: None)
    script = getattr(cells, phase)(("G2_v3_A_cont",), workdir=str(tmp_path))
    script = script.replace('Path("/content")', f"Path({str(tmp_path)!r})")
    script = script.replace(
        'Path("/content/drive/MyDrive")', f"Path({str(drive_root)!r})"
    )
    cell_path = tmp_path / "legacy_lock_cell.py"
    cell_path.write_text(script, encoding="utf-8")

    if missing_calib_file:
        with pytest.raises(AssertionError, match="Missing calibration.json"):
            runpy.run_path(str(cell_path))
    else:
        with pytest.raises(ValueError, match="missing calibration_sha256"):
            runpy.run_path(str(cell_path))
