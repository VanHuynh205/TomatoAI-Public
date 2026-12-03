"""Phase 3 packaging, preflight, HOLD cleanup, diagnostic reports, and notebook tests for G2-Leaf v4."""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from ai.cnn_gru_inference import validate_cnn_gru_export
from ai.cnn_gru_train import _resolve_registration_experiment

REPO_ROOT = Path(__file__).resolve().parents[2]
PROGRESS_DIR = REPO_ROOT / "docs/progress/2026-11-30-g2-leaf-v4"
COLAB_CELLS_V4_PATH = PROGRESS_DIR / "colab_cells_v4.py"
REGISTRATION_V4_PATH = PROGRESS_DIR / "registration-v4.json"
NOTEBOOK_V4_PATH = PROGRESS_DIR / "g2-leaf-v4-colab.ipynb"
SCRATCH_V4_DIR = REPO_ROOT / ".scratch/g2-leaf-v4-20261130"
BUNDLE_HASHES_PATH = SCRATCH_V4_DIR / "bundle/bundle-hashes.json"
SMOKE_MODEL_DIR = SCRATCH_V4_DIR / "smoke/G2_v4_B_fresh384/model"
EXP_ID = "G2_v4_B_fresh384"


def _load_colab_v4() -> Any:
    spec = importlib.util.spec_from_file_location("colab_cells_v4", COLAB_CELLS_V4_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["colab_cells_v4"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_registration() -> dict[str, Any]:
    assert REGISTRATION_V4_PATH.is_file(), f"Missing {REGISTRATION_V4_PATH}"
    data = json.loads(REGISTRATION_V4_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_registration_v4_roundtrip_holdouts_slices_and_version_length() -> None:
    reg = _load_registration()
    resolved = _resolve_registration_experiment(REGISTRATION_V4_PATH, EXP_ID)
    assert reg["experiments"][EXP_ID]["name"] == "convnext_tiny_axial_bigru_v4_b_fresh384"
    assert len(str(reg["experiments"][EXP_ID]["name"])) <= 64
    assert len(str(resolved["model_version"])) <= 64
    assert resolved["threshold_scope"] == "nonlab_in_domain"
    assert resolved["select_cooldown_only"] is True
    assert resolved["min_neg_rejection"] == 0.96
    assert resolved["target_coverage"] == 0.80
    assert resolved["bg_composite_prob"] == 0.25
    assert resolved["hard_pair_weight"] == 0.08
    assert len(resolved["hard_pairs"]) == 6

    colab_raw = reg["holdout_datasets"]
    colab_names = set(colab_raw.keys() if isinstance(colab_raw, dict) else colab_raw)
    assert {
        "legacy",
        "external",
        "plantdisease",
        "new_unseen_holdout",
        "ylcv_clean_holdout",
    }.issubset(colab_names)

    local_raw = reg["local_only_holdout_datasets"]
    local_names = set(local_raw.keys() if isinstance(local_raw, dict) else local_raw)
    assert {"slif", "test_rar"}.issubset(local_names)

    slices = reg["registered_eval_slices"]
    for name, expected in (
        ("tag_L_unexposed", 136),
        ("tag_L_clean_unexposed", 121),
        ("external_unexposed", 459),
    ):
        raw_slice = slices[name]
        count = (
            raw_slice["count"]
            if isinstance(raw_slice, dict) and "count" in raw_slice
            else len(raw_slice.get("ids", raw_slice) if isinstance(raw_slice, dict) else raw_slice)
        )
        assert count == expected, (name, count)


def test_validate_v4_registration_preflight_passes_on_real_registration() -> None:
    mod = _load_colab_v4()
    reg = _load_registration()
    mod.validate_v4_registration_preflight(reg, exp_id=EXP_ID)


@pytest.mark.parametrize(
    "mutator,match",
    [
        (
            lambda r: r["experiments"][EXP_ID].__setitem__("threshold_scope", "all_in_domain"),
            "threshold_scope",
        ),
        (
            lambda r: r["experiments"][EXP_ID]["guardrail_thresholds"].__setitem__(
                "min_bs_nonlab_f1", 1.05
            ),
            "guardrail_thresholds",
        ),
        (
            lambda r: r["experiments"][EXP_ID]["guardrail_thresholds"].__setitem__(
                "min_negative_recall", True
            ),
            "guardrail_thresholds",
        ),
        (
            lambda r: r["experiments"][EXP_ID]["guardrail_thresholds"].pop("min_bs_nonlab_f1"),
            "missing keys",
        ),
        (
            lambda r: r["experiments"][EXP_ID]["sampler_domain_shares"].__setitem__("field", 0.7),
            "sampler_domain_shares",
        ),
        (
            lambda r: r.__setitem__("run_mode", "v3-legacy"),
            "run_mode",
        ),
    ],
)
def test_validate_v4_registration_preflight_rejects_invalid_configs(
    mutator: Any, match: str
) -> None:
    mod = _load_colab_v4()
    reg = copy.deepcopy(_load_registration())
    mutator(reg)
    with pytest.raises(ValueError, match=match):
        mod.validate_v4_registration_preflight(reg, exp_id=EXP_ID)


def test_handle_hold_cleanup_purges_stale_exports_and_mirrors_hold_evidence(
    tmp_path: Path,
) -> None:
    mod = _load_colab_v4()
    out_dir = tmp_path / "local_out"
    drive_exp = tmp_path / "drive_exp"
    for base in (out_dir, drive_exp):
        (base / "model").mkdir(parents=True)
        (base / "model/model.safetensors").write_bytes(b"stale")
        (base / "phase1-frozen-lock.json").write_text('{"status":"frozen"}\n', encoding="utf-8")
        (base / "frozen-model.json").write_text('{"status":"frozen"}\n', encoding="utf-8")

    (out_dir / "selection-hold.json").write_text(
        '{"status":"HOLD","reason":"NO_COOLDOWN_GUARDRAIL_CHECKPOINT"}\n', encoding="utf-8"
    )
    (out_dir / "calibration.json").write_text(
        '{"calibration_status":"INFEASIBLE_BOTH"}\n', encoding="utf-8"
    )
    (out_dir / "train.log").write_text("epoch 30 HOLD\n", encoding="utf-8")

    mod.handle_hold_cleanup(out_dir, drive_exp)

    for base in (out_dir, drive_exp):
        assert not (base / "phase1-frozen-lock.json").exists()
        assert not (base / "frozen-model.json").exists()
        assert not (base / "model").exists()

    assert (drive_exp / "selection-hold.json").read_text(encoding="utf-8") == (
        out_dir / "selection-hold.json"
    ).read_text(encoding="utf-8")
    assert (drive_exp / "calibration.json").read_text(encoding="utf-8") == (
        out_dir / "calibration.json"
    ).read_text(encoding="utf-8")
    assert (drive_exp / "train.log").read_text(encoding="utf-8") == "epoch 30 HOLD\n"


def test_build_phase3_diagnostic_reports_exact_counts() -> None:
    mod = _load_colab_v4()
    val_select_rows = [
        {"class_id": "bacterial_spot", "source": "field_a", "domain": "field"},
        {"class_id": "bacterial_spot", "source": "field_a", "domain": "field"},
        {"class_id": "spider_mites", "source": "field_a", "domain": "field"},
        {"class_id": "septoria_leaf_spot", "source": "lab_b", "domain": "controlled"},
        {"class_id": "early_blight", "source": "field_a", "domain": "field"},
        {"class_id": "healthy", "source": "lab_b", "domain": "controlled"},
    ]
    val_select_preds = [
        "bacterial_spot",      # TP for BS (field_a, nonlab)
        "spider_mites",        # BS->SM (field_a, nonlab)
        "bacterial_spot",      # SM->BS (field_a, nonlab)
        "early_blight",        # SLS->EB (lab_b, controlled)
        "septoria_leaf_spot",  # EB->SLS (field_a, nonlab)
        "healthy",             # TP for healthy (lab_b, controlled)
    ]
    val_calib_rows = [
        {"class_id": "not_tomato_leaf", "oos_bucket": "F"},
        {"class_id": "not_tomato_leaf", "oos_bucket": "F"},
        {"class_id": "not_tomato_leaf", "oos_bucket": "S"},
        {"class_id": "not_tomato_leaf", "oos_bucket": "M"},
        {"class_id": "not_tomato_leaf", "oos_bucket": "X"},
        {"class_id": "not_tomato_leaf", "oos_bucket": ""},
        {"class_id": "healthy", "oos_bucket": ""},
    ]
    val_calib_preds = [
        "not_tomato_leaf",  # F: raw neg TP, rejected
        "healthy",          # F: raw neg FN, rejected by threshold
        "not_tomato_leaf",  # S: raw neg TP, rejected
        "early_blight",     # M: raw neg FN, falsely accepted
        "not_tomato_leaf",  # X: raw neg TP, rejected
        "not_tomato_leaf",  # baseline: raw neg TP, rejected
        "healthy",          # positive row (excluded from OOS buckets)
    ]
    val_calib_accepted = [False, False, False, True, False, False, True]
    calib_summary = {
        "tau_neg": 0.72,
        "tau_cov": 0.85,
        "feasible_interval": [0.72, 0.85],
        "calibration_status": "OK",
    }

    reports = mod.build_phase3_diagnostic_reports(
        val_select_rows,
        val_select_preds,
        val_calib_rows,
        val_calib_preds,
        val_calib_accepted,
        calib_summary,
        classes=mod.DEFAULT_CLASSES,
    )

    # 1. Per-source TP/FP/FN
    bs_field = reports["val_select_per_source_report"]["sources"]["field_a"]["per_class"][
        "bacterial_spot"
    ]
    assert (bs_field["tp"], bs_field["fp"], bs_field["fn"]) == (1, 1, 1)
    assert bs_field["precision"] == 0.5
    assert bs_field["recall"] == 0.5
    assert bs_field["f1"] == 0.5

    # 2. Directional pair confusion (all vs nonlab)
    all_pairs = reports["val_select_pair_confusion"]["all"]["directional_pairs"]
    assert all_pairs == {
        "bacterial_spot->spider_mites": 1,
        "spider_mites->bacterial_spot": 1,
        "septoria_leaf_spot->early_blight": 1,
        "early_blight->septoria_leaf_spot": 1,
    }
    nonlab_pairs = reports["val_select_pair_confusion"]["nonlab"]["directional_pairs"]
    assert nonlab_pairs == {
        "bacterial_spot->spider_mites": 1,
        "spider_mites->bacterial_spot": 1,
        "septoria_leaf_spot->early_blight": 0,  # controlled row excluded
        "early_blight->septoria_leaf_spot": 1,
    }
    assert len(reports["val_select_pair_confusion"]["all"]["matrix_9x9"]) == 9

    # 3. Hard-OOS by bucket (F/S/M/X/baseline)
    oos = reports["val_calib_hard_oos_by_bucket"]
    assert oos["buckets"]["F"]["count"] == 2
    assert oos["buckets"]["F"]["neg_rej_rate"] == 1.0
    assert oos["buckets"]["F"]["raw_negative_recall"] == 0.5
    assert oos["buckets"]["S"]["neg_rej_rate"] == 1.0
    assert oos["buckets"]["M"]["neg_rej_rate"] == 0.0
    assert oos["buckets"]["M"]["raw_negative_recall"] == 0.0
    assert oos["buckets"]["X"]["neg_rej_rate"] == 1.0
    assert oos["buckets"]["baseline"]["neg_rej_rate"] == 1.0
    assert oos["tau_neg"] == 0.72
    assert oos["tau_cov"] == 0.85
    assert oos["feasible_interval"] == [0.72, 0.85]
    assert oos["calibration_status"] == "OK"


def test_notebook_v4_valid_nbformat_ast_and_bundle_hashes() -> None:
    assert NOTEBOOK_V4_PATH.is_file(), f"Missing {NOTEBOOK_V4_PATH}"
    nb = json.loads(NOTEBOOK_V4_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 4

    joined_sources: list[str] = []
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"g2-leaf-v4-cell-{idx}.py")
        joined_sources.append(src)

    # Also syntax-check embedded helper scripts in colab_cells_v4
    mod = _load_colab_v4()
    ast.parse(mod._DIAGNOSTICS_SCRIPT, filename="run_v4_diagnostics.py")
    ast.parse(mod._HOLDOUT_EVAL_SCRIPT, filename="run_holdout_eval_v4.py")

    # Verify exact SHA-256 match against bundle-hashes.json in Cell 2
    assert BUNDLE_HASHES_PATH.is_file(), f"Missing {BUNDLE_HASHES_PATH}"
    bh = json.loads(BUNDLE_HASHES_PATH.read_text(encoding="utf-8"))
    stage_src = joined_sources[1]
    assert bh["code_zip"]["sha256"] in stage_src
    for key in ("g2-leaf-v4-data.zip", "g2-leaf-v4-holdout.zip"):
        for entry in bh.get("archives", {}).values() if isinstance(bh.get("archives"), dict) else []:
            if isinstance(entry, dict) and entry.get("name") == key:
                assert entry["sha256"] in stage_src
    # Also check top-level zip entries if keyed by zip name
    for k in ("data_zip", "holdout_zip"):
        if isinstance(bh.get(k), dict) and "sha256" in bh[k]:
            assert bh[k]["sha256"] in stage_src

    # Verify key v4 markers across cells
    assert "NVIDIA L4" in joined_sources[0]
    assert "UPLOAD_ALL_VERIFIED" in stage_src
    assert "PILOT_MODE = True" in joined_sources[2]
    assert "G2_LEAF_V4_PILOT_OK" in joined_sources[2]
    assert "G2_LEAF_V4_HOLD" in joined_sources[2]
    assert "ylcv_clean_holdout" in joined_sources[3]
    assert "DISCONNECT & DELETE L4 RUNTIME" in joined_sources[3]


def test_smoke_model_export_validates_as_trained() -> None:
    assert SMOKE_MODEL_DIR.is_dir(), f"Missing smoke model export dir: {SMOKE_MODEL_DIR}"
    meta = validate_cnn_gru_export(SMOKE_MODEL_DIR, require_trained=True)
    assert len(str(meta["model_version"])) <= 64
