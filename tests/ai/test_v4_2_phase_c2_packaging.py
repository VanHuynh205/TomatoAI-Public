"""Packaging and Colab notebook tests for G2-Leaf v4.2 Option (c) Phase C2."""

from __future__ import annotations

import ast
import copy
import csv
import hashlib
import importlib.util
import json
import stat
import sys
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROGRESS_DIR = ROOT / "docs/progress/2026-12-03-g2-leaf-v4-2"
SCRATCH_DIR = ROOT / ".scratch/g2-leaf-v4-2-20261203"
BUNDLE_DIR = SCRATCH_DIR / "bundle"
STAGING_DIR = SCRATCH_DIR / "drive-staging/g2-leaf-v4-2-20261203"
REG_PATH = PROGRESS_DIR / "registration-v4-2.json"
NOTEBOOK_PATH = PROGRESS_DIR / "g2-leaf-v4-2-pilot-colab.ipynb"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pkg = _load_module("package_v4_2_overlay", PROGRESS_DIR / "package_v4_2_overlay.py")
colab = _load_module("colab_cells_v4_2", PROGRESS_DIR / "colab_cells_v4_2.py")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "class_id", "sha256", "split"])
        writer.writeheader()
        writer.writerows(rows)


def _setup_synthetic_overlay_env(
    tmp_path: Path,
    *,
    corrupt_member_sha: bool = False,
    include_bg_pool: bool = True,
) -> dict[str, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    img_a = b"synthetic-train-image-a"
    img_b = b"synthetic-oos-image-b"
    img_bg = b"synthetic-bg-pool-image"

    base_zip = tmp_path / "g2-leaf-v4-1-data.zip"
    with ZipFile(base_zip, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr("images/train_a.jpg", img_a)
        zf.writestr("images/oos_b.jpg", img_b)
        if include_bg_pool:
            zf.writestr("bg_pool/sub/bg1.jpg", img_bg)

    manifests_dir = tmp_path / "manifests"
    sha_a = hashlib.sha256(img_a).hexdigest()
    sha_b = hashlib.sha256(img_b).hexdigest()
    if corrupt_member_sha:
        sha_a = "0" * 64
    _write_csv(
        manifests_dir / "train-val-calib-v4-2.csv",
        [{"path": "images/train_a.jpg", "class_id": "healthy", "sha256": sha_a, "split": "train"}],
    )
    _write_csv(
        manifests_dir / "oos-stress-inat-spots.csv",
        [
            {
                "path": "images/oos_b.jpg",
                "class_id": "not_tomato_leaf",
                "sha256": sha_b,
                "split": "val_calib",
            }
        ],
    )
    _write_csv(
        manifests_dir / "eval-fresh-v4-2-supp.csv",
        [{"path": "images/fresh_c.jpg", "class_id": "bacterial_spot", "sha256": "1" * 64, "split": "eval"}],
    )

    inventory_path = tmp_path / "scratch-inventory-v4-2.json"
    inventory_path.write_text(
        json.dumps(
            {
                "rules": [
                    {"pattern": f".scratch/{pkg.RUN_ID}/bundle/**", "label": "DISPOSABLE"},
                    {"pattern": f".scratch/{pkg.RUN_ID}/drive-staging/**", "label": "DISPOSABLE"},
                ]
            }
        ),
        encoding="utf-8",
    )
    return {
        "base_zip": base_zip,
        "manifests_dir": manifests_dir,
        "bundle_dir": tmp_path / "bundle",
        "staging_dir": tmp_path / "staging",
        "inventory_path": inventory_path,
    }


def test_check_zip_safe_rejects_traversal_symlink_and_duplicate(tmp_path: Path) -> None:
    traversal_zip = tmp_path / "traversal.zip"
    with ZipFile(traversal_zip, "w") as zf:
        zf.writestr("../escape.txt", b"bad")
    with pytest.raises(ValueError, match="Unsafe ZIP member path"):
        pkg._check_zip_safe(traversal_zip)

    symlink_zip = tmp_path / "symlink.zip"
    with ZipFile(symlink_zip, "w") as zf:
        info = ZipInfo("link.txt")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, b"target.txt")
    with pytest.raises(ValueError, match="Symlink"):
        pkg._check_zip_safe(symlink_zip)

    dup_zip = tmp_path / "dup.zip"
    with ZipFile(dup_zip, "w") as zf:
        zf.writestr("a.txt", b"1")
        with pytest.warns(UserWarning, match="Duplicate name"):
            zf.writestr("a.txt", b"2")
    with pytest.raises(ValueError, match="Duplicate"):
        pkg._check_zip_safe(dup_zip)


def test_package_overlay_synthetic_fail_closed_and_valid(tmp_path: Path) -> None:
    bad_sha_env = _setup_synthetic_overlay_env(tmp_path / "bad_sha", corrupt_member_sha=True)
    with pytest.raises(ValueError, match="Member SHA-256 mismatch"):
        pkg.package_overlay(
            base_data_zip=bad_sha_env["base_zip"],
            registration_path=REG_PATH,
            manifests_dir=bad_sha_env["manifests_dir"],
            bundle_dir=bad_sha_env["bundle_dir"],
            staging_dir=bad_sha_env["staging_dir"],
            inventory_path=bad_sha_env["inventory_path"],
            verify_base_zip_sha=False,
            verify_member_hashes=True,
        )

    no_bg_env = _setup_synthetic_overlay_env(tmp_path / "no_bg", include_bg_pool=False)
    with pytest.raises(ValueError, match="bg_pool"):
        pkg.package_overlay(
            base_data_zip=no_bg_env["base_zip"],
            registration_path=REG_PATH,
            manifests_dir=no_bg_env["manifests_dir"],
            bundle_dir=no_bg_env["bundle_dir"],
            staging_dir=no_bg_env["staging_dir"],
            inventory_path=no_bg_env["inventory_path"],
            verify_base_zip_sha=False,
            verify_member_hashes=True,
        )

    ok_env = _setup_synthetic_overlay_env(tmp_path / "ok")
    summary = pkg.package_overlay(
        base_data_zip=ok_env["base_zip"],
        registration_path=REG_PATH,
        manifests_dir=ok_env["manifests_dir"],
        bundle_dir=ok_env["bundle_dir"],
        staging_dir=ok_env["staging_dir"],
        inventory_path=ok_env["inventory_path"],
        verify_base_zip_sha=False,
        verify_member_hashes=True,
    )
    overlay_zip = ok_env["bundle_dir"] / pkg.OVERLAY_ZIP_NAME
    hashes_path = ok_env["bundle_dir"] / "bundle-hashes.json"
    assert overlay_zip.is_file()
    assert hashes_path.is_file()
    pkg._check_zip_safe(overlay_zip)

    bh = json.loads(hashes_path.read_text(encoding="utf-8"))
    assert bh["overlay_zip"]["sha256"] == _sha256_file(overlay_zip)
    assert bh["overlay_zip"]["bytes"] == overlay_zip.stat().st_size
    assert summary["verified_member_counts"]["bg_pool_files"] == 1
    assert _sha256_file(ok_env["staging_dir"] / pkg.OVERLAY_ZIP_NAME) == bh["overlay_zip"]["sha256"]
    assert _sha256_file(ok_env["staging_dir"] / "bundle-hashes.json") == _sha256_file(hashes_path)


def test_real_overlay_bundle_and_hashes_integrity() -> None:
    overlay_zip = BUNDLE_DIR / pkg.OVERLAY_ZIP_NAME
    hashes_path = BUNDLE_DIR / "bundle-hashes.json"
    assert overlay_zip.is_file()
    assert hashes_path.is_file()
    pkg._check_zip_safe(overlay_zip)

    size_bytes = overlay_zip.stat().st_size
    assert 0 < size_bytes < 20 * 1024 * 1024

    bh = json.loads(hashes_path.read_text(encoding="utf-8"))
    assert bh["overlay_zip"]["bytes"] == size_bytes
    assert bh["overlay_zip"]["sha256"] == _sha256_file(overlay_zip)
    assert _sha256_file(STAGING_DIR / pkg.OVERLAY_ZIP_NAME) == bh["overlay_zip"]["sha256"]
    assert _sha256_file(STAGING_DIR / "bundle-hashes.json") == _sha256_file(hashes_path)

    expected_members = {
        *pkg.BASE_AI_FILES,
        *pkg.CNN_GRU_AI_FILES,
        "registration-v4-2.json",
        "manifests/train-val-calib-v4-2.csv",
        "manifests/oos-stress-inat-spots.csv",
        "manifests/eval-fresh-v4-2-supp.csv",
        "bundle-hashes.json",
    }
    assert len(expected_members) == 18

    with ZipFile(overlay_zip) as zf:
        actual_members = set(zf.namelist())
        assert actual_members == expected_members
        files_sha = bh["files_sha256"]
        assert set(files_sha.keys()) == expected_members - {"bundle-hashes.json"}
        for rel, exp_sha in files_sha.items():
            assert hashlib.sha256(zf.read(rel)).hexdigest() == exp_sha


def test_validate_v4_2_registration_preflight() -> None:
    reg = json.loads(REG_PATH.read_text(encoding="utf-8"))
    colab.validate_v4_2_registration_preflight(reg)

    bad_promo = copy.deepcopy(reg)
    bad_promo["promotion_eligible"] = True
    with pytest.raises(ValueError, match="promotion_eligible"):
        colab.validate_v4_2_registration_preflight(bad_promo)

    bad_mode = copy.deepcopy(reg)
    bad_mode["run_mode"] = "v4-1-fresh384"
    with pytest.raises(ValueError, match="run_mode"):
        colab.validate_v4_2_registration_preflight(bad_mode)

    bad_counts = copy.deepcopy(reg)
    bad_counts["counts"]["val_calib"] = 1647
    with pytest.raises(ValueError, match="counts"):
        colab.validate_v4_2_registration_preflight(bad_counts)

    bad_diff = copy.deepcopy(reg)
    bad_diff["experiments"][colab.TREAT_EXPERIMENT]["bg_composite_prob"] = 0.18
    with pytest.raises(ValueError, match="diff keys"):
        colab.validate_v4_2_registration_preflight(bad_diff)

    bad_weights = copy.deepcopy(reg)
    bad_weights["experiments"][colab.TREAT_EXPERIMENT]["hard_pair_weights"][0] = 0.99
    with pytest.raises(ValueError, match="hard_pair_weights"):
        colab.validate_v4_2_registration_preflight(bad_weights)


def _make_gate_report(
    *,
    verdict: str = "GO",
    nested_verdict: str | None = "GO",
    replay_mode: bool = False,
    expected_epoch: int = 8,
    manifest_sha256: str = "a" * 64,
    ctrl_sha: str = "b" * 64,
    treat_sha: str = "c" * 64,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "verdict": verdict,
        "replay_mode": replay_mode,
        "expected_epoch": expected_epoch,
        "manifest_sha256": manifest_sha256,
        "checkpoints": {
            "control": {
                "experiment": colab.CTRL_EXPERIMENT,
                "epoch": expected_epoch,
                "checkpoint_sha256": ctrl_sha,
            },
            "treatment": {
                "experiment": colab.TREAT_EXPERIMENT,
                "epoch": expected_epoch,
                "checkpoint_sha256": treat_sha,
            },
        },
    }
    if nested_verdict is not None:
        payload["gates"] = {"verdict": nested_verdict, "failed_checks": []}
    return payload


def test_validate_stage_resume_gate(tmp_path: Path) -> None:
    assert colab.validate_stage_resume_gate("pilot_ep8", None) == (False, 8)

    missing = tmp_path / "missing-verdict.json"
    with pytest.raises(RuntimeError, match="missing required gate verdict"):
        colab.validate_stage_resume_gate("mid_ep16", missing)

    # Bare {"verdict": "GO"} must be rejected (no gates, replay_mode, epoch, manifest, or checkpoints)
    bare_go = tmp_path / "bare-go.json"
    bare_go.write_text(json.dumps({"verdict": "GO"}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="gates"):
        colab.validate_stage_resume_gate("mid_ep16", bare_go)

    # Missing gates rejected even when all other fields are valid
    no_gates = tmp_path / "no-gates.json"
    no_gates.write_text(json.dumps(_make_gate_report(nested_verdict=None)), encoding="utf-8")
    with pytest.raises(RuntimeError, match="gates"):
        colab.validate_stage_resume_gate("mid_ep16", no_gates)

    # NO_GO rejected
    nogo = tmp_path / "nogo.json"
    nogo.write_text(json.dumps(_make_gate_report(verdict="NO_GO", nested_verdict="NO_GO")), encoding="utf-8")
    with pytest.raises(RuntimeError, match="blocked"):
        colab.validate_stage_resume_gate("mid_ep16", nogo)

    # Nested gates.verdict mismatch rejected even if top-level verdict is GO
    bad_nested = tmp_path / "bad-nested.json"
    bad_nested.write_text(json.dumps(_make_gate_report(verdict="GO", nested_verdict="NO_GO")), encoding="utf-8")
    with pytest.raises(RuntimeError, match="gates"):
        colab.validate_stage_resume_gate("mid_ep16", bad_nested)

    # replay_mode=True, missing replay_mode, and string replay_mode all rejected
    for label, mutate in (
        ("true", lambda d: d.__setitem__("replay_mode", True)),
        ("missing", lambda d: d.pop("replay_mode")),
        ("str_false", lambda d: d.__setitem__("replay_mode", "false")),
        ("str_true", lambda d: d.__setitem__("replay_mode", "true")),
    ):
        bad_replay_data = _make_gate_report()
        mutate(bad_replay_data)
        bad_replay = tmp_path / f"replay-{label}.json"
        bad_replay.write_text(json.dumps(bad_replay_data), encoding="utf-8")
        with pytest.raises(RuntimeError, match="replay_mode"):
            colab.validate_stage_resume_gate("mid_ep16", bad_replay)

    # Wrong or missing checkpoints["control"]["epoch"] rejected
    bad_ctrl_ep_data = _make_gate_report(expected_epoch=8)
    bad_ctrl_ep_data["checkpoints"]["control"]["epoch"] = 16
    bad_ctrl_ep = tmp_path / "bad-ctrl-ep.json"
    bad_ctrl_ep.write_text(json.dumps(bad_ctrl_ep_data), encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"checkpoints\.control\.epoch"):
        colab.validate_stage_resume_gate("mid_ep16", bad_ctrl_ep)

    missing_treat_ep_data = _make_gate_report(expected_epoch=8)
    missing_treat_ep_data["checkpoints"]["treatment"].pop("epoch")
    missing_treat_ep = tmp_path / "missing-treat-ep.json"
    missing_treat_ep.write_text(json.dumps(missing_treat_ep_data), encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"checkpoints\.treatment\.epoch"):
        colab.validate_stage_resume_gate("mid_ep16", missing_treat_ep)

    # Valid eval_v4_2_pilot_gate.py-format ep8 GO report unlocks mid_ep16, rejected for full_ep30
    ep8_go = tmp_path / "pilot-ep8-gate-verdict.json"
    ep8_go.write_text(json.dumps(_make_gate_report(expected_epoch=8)), encoding="utf-8")
    assert (
        colab.validate_stage_resume_gate(
            "mid_ep16",
            ep8_go,
            expected_manifest_sha="a" * 64,
            expected_ckpt_shas={colab.CTRL_EXPERIMENT: "b" * 64, colab.TREAT_EXPERIMENT: "c" * 64},
        )
        == (True, 16)
    )
    with pytest.raises(RuntimeError, match="expected_epoch=16"):
        colab.validate_stage_resume_gate("full_ep30", ep8_go)

    # Mismatched manifest_sha256 rejected
    with pytest.raises(RuntimeError, match="manifest_sha256 mismatch"):
        colab.validate_stage_resume_gate("mid_ep16", ep8_go, expected_manifest_sha="f" * 64)

    # Mismatched checkpoint_sha256 rejected (both role key and experiment ID key)
    with pytest.raises(RuntimeError, match="control checkpoint_sha256 mismatch"):
        colab.validate_stage_resume_gate("mid_ep16", ep8_go, expected_ckpt_shas={"control": "e" * 64})
    with pytest.raises(RuntimeError, match="treatment checkpoint_sha256 mismatch"):
        colab.validate_stage_resume_gate(
            "mid_ep16", ep8_go, expected_ckpt_shas={colab.TREAT_EXPERIMENT: "d" * 64}
        )

    # Valid ep16 GO report unlocks full_ep30
    ep16_go = tmp_path / "mid-ep16-gate-verdict.json"
    ep16_go.write_text(json.dumps(_make_gate_report(expected_epoch=16)), encoding="utf-8")
    assert (
        colab.validate_stage_resume_gate(
            "full_ep30",
            ep16_go,
            expected_manifest_sha="a" * 64,
            expected_ckpt_shas={"control": "b" * 64, "treatment": "c" * 64},
        )
        == (True, None)
    )

    with pytest.raises(ValueError, match="Unknown stage"):
        colab.validate_stage_resume_gate("unknown_stage", ep8_go)


def test_run_streaming_command_tees_stdout_and_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script = tmp_path / "emit.py"
    script.write_text(
        "import os, sys\n"
        "print('LINE_1', os.environ.get('PYTHONUNBUFFERED'))\n"
        "print('LINE_2_ERR', file=sys.stderr)\n",
        encoding="utf-8",
    )
    log_path = tmp_path / "runs/train.log"
    rc = colab.run_streaming_command([sys.executable, str(script)], cwd=tmp_path, log_path=log_path)
    assert rc == 0
    captured = capsys.readouterr().out
    logged = log_path.read_text(encoding="utf-8")
    assert "LINE_1 1" in captured
    assert "LINE_2_ERR" in captured
    assert logged == captured


def test_real_colab_notebook_structure_and_holdout_isolation() -> None:
    assert NOTEBOOK_PATH.is_file()
    raw_text = NOTEBOOK_PATH.read_text(encoding="utf-8")
    nb = json.loads(raw_text)
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) == 3

    sources: list[str] = []
    for idx, cell in enumerate(cells, 1):
        assert cell["cell_type"] == "code"
        src = "".join(cell["source"])
        ast.parse(src, filename=f"cell_{idx}.py")
        sources.append(src)

    combined = "\n".join(sources)
    for required_token in (
        "--stop-after-epoch",
        "--verify-hashes",
        "/content/g2-leaf-v4-2-run/data",
        "PYTHONUNBUFFERED",
        "collect_tta_logits",
        '"experiment": exp_id',
        '"npy_sha256": npy_sha',
        '"replay_mode"',
        '"expected_epoch"',
        "replace('\\\\', '/')}:" ,
        "verify_drive_sha=False",
        "ep8_ema_logits",
        "export_seconds",
    ):
        assert required_token in combined, f"Missing {required_token!r} in notebook"

    # Cell 1 avoids hashing the 7.29 GB base zip over FUSE; Cell 3 runs upfront checks before training & CU after export
    cell1, _cell2, cell3 = sources
    assert "sha256_file(base_drive_path)" not in cell1
    assert cell3.index("export_ema_logits(") < cell3.index("est_cu = round(")
    assert cell3.index("all_stale = []") < cell3.index("stage_summary = {}")
    assert cell3.index("actual_last_sha == gate_ckpt_shas[exp_id]") < cell3.index("stage_summary = {}")
    assert '"train.log"' in cell3 and "atomic_copy(drive_exp / nm, out_dir / nm)" in cell3

    lowered = raw_text.lower()
    for forbidden in (
        "g2-leaf-v4-1-holdout.zip",
        "test_rar",
        "slif",
        "new_unseen_holdout",
        "ylcv_clean_holdout",
    ):
        assert forbidden not in lowered, f"Forbidden holdout reference found: {forbidden!r}"

    staged_nb = STAGING_DIR / NOTEBOOK_PATH.name
    assert staged_nb.is_file()
    assert _sha256_file(staged_nb) == _sha256_file(NOTEBOOK_PATH)
