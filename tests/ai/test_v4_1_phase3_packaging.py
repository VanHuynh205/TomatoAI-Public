"""Phase 3 packaging, preflight, Pilot Stop Gate, pre-pilot evaluator, and CPU E2E tests for G2-Leaf v4.1."""

from __future__ import annotations

import ast
import copy
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from ai.cnn_gru_train import _resolve_registration_experiment, train_cnn_gru

REPO_ROOT = Path(__file__).resolve().parents[2]
PROGRESS_DIR = REPO_ROOT / "docs/progress/2026-12-01-g2-leaf-v4-1"
COLAB_CELLS_PATH = PROGRESS_DIR / "colab_cells_v4_1.py"
EVAL_BENCH_PATH = PROGRESS_DIR / "eval_v4_1_benchmark.py"
REGISTRATION_PATH = PROGRESS_DIR / "registration-v4-1.json"
NOTEBOOK_PATH = PROGRESS_DIR / "g2-leaf-v4-1-colab.ipynb"
STAGED_NOTEBOOK_PATH = (
    REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/drive-staging/g2-leaf-v4-1-20261201/g2-leaf-v4-1-colab.ipynb"
)
V4_DIAG_BENCH_PATH = REPO_ROOT / "docs/progress/2026-11-30-g2-leaf-v4/diag-ep30-ema-benchmark.json"
EXP_ID = "G2_v4_1_fresh384"


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_reg() -> dict[str, Any]:
    data = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def test_registration_v4_1_roundtrip_and_preflight() -> None:
    mod = _load_mod("colab_cells_v4_1", COLAB_CELLS_PATH)
    reg = _load_reg()
    mod.validate_v4_1_registration_preflight(reg, exp_id=EXP_ID)
    resolved = _resolve_registration_experiment(REGISTRATION_PATH, EXP_ID)
    assert resolved["model_version"] == "g2-leaf-v4-1-20261201-fresh384"
    assert len(str(resolved["model_version"])) <= 64
    assert resolved["bg_composite_prob"] == 0.18
    assert resolved["bg_composite_prob_by_class"] == {"bacterial_spot": 0.35, "yellow_leaf_curl": 0.30}
    assert resolved["class_desat_prob"] == {"yellow_leaf_curl": 0.25}
    assert resolved["hard_pair_reduction"] == "batch_mean"
    assert resolved["hard_pair_weight"] == 0.0
    assert len(resolved["hard_pairs"]) == 8
    assert len(resolved["hard_pair_weights"]) == 8
    assert reg["total_rows"] == 18731
    assert reg["counts"] == {"train": 15591, "val_select": 1493, "val_calib": 1647}
    assert reg["val_select_mode"] == "exploratory_29_clean"
    assert reg["promotion_eligible"] is False
    assert reg["min_bs_support"] == 25


@pytest.mark.parametrize(
    "mutator,match",
    [
        (lambda r: r["experiments"][EXP_ID].__setitem__("bg_composite_prob", 0.25), "bg_composite_prob"),
        (lambda r: r["experiments"][EXP_ID].__setitem__("hard_pair_weight", 0.08), "hard_pair_weight"),
        (lambda r: r["experiments"][EXP_ID].__setitem__("hard_pair_reduction", "concat_mean"), "hard_pair_reduction"),
        (lambda r: r["experiments"][EXP_ID].__setitem__("hard_pairs", r["experiments"][EXP_ID]["hard_pairs"][:6]), "length 8"),
        (lambda r: r["experiments"][EXP_ID]["guardrail_thresholds"].__setitem__("min_eb_nonlab_precision", 0.5), "exact 3 core keys"),
        (lambda r: r["experiments"][EXP_ID]["sampler_domain_shares"].__setitem__("field", 0.60), "sampler_domain_shares"),
        (lambda r: r["experiments"][EXP_ID].__setitem__("threshold_scope", "all_in_domain"), "threshold_scope"),
        (lambda r: r["hard_regression_floors"][-1].__setitem__("min_correct", 60), "53/91"),
        (lambda r: r.__setitem__("promotion_eligible", "false"), "promotion_eligible"),
    ],
)
def test_validate_v4_1_registration_preflight_rejects_mutations(mutator: Any, match: str) -> None:
    mod = _load_mod("colab_cells_v4_1", COLAB_CELLS_PATH)
    reg = copy.deepcopy(_load_reg())
    mutator(reg)
    with pytest.raises((ValueError, TypeError), match=match):
        mod.validate_v4_1_registration_preflight(reg, exp_id=EXP_ID)


def test_notebook_ast_zero_stale_v4_and_staged_sha_parity() -> None:
    assert NOTEBOOK_PATH.is_file()
    assert STAGED_NOTEBOOK_PATH.is_file()
    assert _sha256_file(NOTEBOOK_PATH) == _sha256_file(STAGED_NOTEBOOK_PATH)
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 4
    full_src = ""
    for idx, cell in enumerate(nb["cells"], 1):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"cell_{idx}.py")
        full_src += src + "\n"
    assert "G2_v4_B_fresh384" not in full_src
    assert "registration-v4.json" not in full_src
    assert "bg_composite_prob\"] == 0.25" not in full_src
    assert "pilot-stop-gate.json" in full_src
    assert "ALLOW_PILOT_OVERWRITE" in full_src
    assert "bundle-hashes.json" in full_src
    assert "val_select_per_source_report.json" in full_src
    assert "val_select_pair_confusion.json" in full_src
    assert "val_calib_hard_oos_by_bucket.json" in full_src
    assert "val_calib_counts" in full_src
    assert 'pr_o.status == "ok"' in full_src
    assert '== "predicted"' not in full_src
    assert 'actual_sha == lock["sha256"][fn]' in full_src


def test_pilot_stop_gate_boundaries_stale_checkpoint_and_resume_binding(tmp_path: Path) -> None:
    mod = _load_mod("colab_cells_v4_1", COLAB_CELLS_PATH)
    m_sha = "a" * 64
    ckpt = tmp_path / "last.pt"
    ckpt.write_bytes(b"pilot-ep3-ckpt")
    ckpt_sha = _sha256_file(ckpt)

    # Fresh pilot rejects stale last.pt unless explicitly allowed
    with pytest.raises(RuntimeError, match="stale checkpoint"):
        mod.check_fresh_pilot_no_stale_checkpoint(tmp_path, None, allow_overwrite=False)

    # Passing Pilot Stop Gate (v4 reference timings: ep3=258.764s, save=4.0s, mirror=5.0s -> ~5.15 CU <= 7.00)
    hist_ok = [
        {"epoch": 3, "stage1": False, "peak_cuda_allocated_mib": 5100.0,
         "epoch_seconds": 258.764, "save_checkpoint_seconds": 4.0, "drive_mirror_seconds": 5.0}
    ]
    gate = mod.evaluate_pilot_stop_gate(hist_ok, experiment_id=EXP_ID, manifest_sha256=m_sha, last_pt_sha256=ckpt_sha)
    assert gate["passed"] is True
    assert 5.0 < gate["projected_cu"] < 5.3

    # Failing CU > 7.00
    hist_slow = [{**hist_ok[0], "epoch_seconds": 370.0}]
    gate_slow = mod.evaluate_pilot_stop_gate(hist_slow, experiment_id=EXP_ID, manifest_sha256=m_sha, last_pt_sha256=ckpt_sha)
    assert gate_slow["passed"] is False and any("projected_cu_exceeds_limit" in r for r in gate_slow["reasons"])

    # Failing missing/NaN timings, stage1=True, VRAM > 6656
    for bad_patch in (
        {"save_checkpoint_seconds": None},
        {"drive_mirror_seconds": float("nan")},
        {"stage1": True},
        {"peak_cuda_allocated_mib": 6700.0},
    ):
        g_bad = mod.evaluate_pilot_stop_gate(
            [{**hist_ok[0], **bad_patch}], experiment_id=EXP_ID, manifest_sha256=m_sha, last_pt_sha256=ckpt_sha
        )
        assert g_bad["passed"] is False

    # Resume gate strict validation
    gate_path = tmp_path / "pilot-stop-gate.json"
    gate_path.write_text(json.dumps(gate), encoding="utf-8")
    mod.validate_pilot_stop_gate_for_resume(
        gate_path, experiment_id=EXP_ID, manifest_sha256=m_sha, last_pt_path=ckpt, last_pt_epoch=3
    )

    # Reject non-bool passed ("true", 1, False), experiment/manifest/SHA mismatch
    for bad_gate in (
        {**gate, "passed": "true"},
        {**gate, "passed": 1},
        {**gate, "passed": False},
        {**gate, "experiment_id": "WRONG"},
        {**gate, "manifest_sha256": "b" * 64},
        {**gate, "last_pt_sha256": "c" * 64},
    ):
        gate_path.write_text(json.dumps(bad_gate), encoding="utf-8")
        with pytest.raises((RuntimeError, ValueError)):
            mod.validate_pilot_stop_gate_for_resume(
                gate_path, experiment_id=EXP_ID, manifest_sha256=m_sha, last_pt_path=ckpt, last_pt_epoch=3
            )


def test_pre_pilot_evaluator_boundaries_against_real_v4_diag_benchmark() -> None:
    ev = _load_mod("eval_v4_1_benchmark", EVAL_BENCH_PATH)
    reg = _load_reg()
    real_v4 = json.loads(V4_DIAG_BENCH_PATH.read_text(encoding="utf-8"))

    # Banned legacy misnamed slice_id MUST raise
    with pytest.raises(ValueError, match="Banned misnamed"):
        ev.extract_slice_observation(real_v4, "field_spider_mites_L_19")

    # On real v4 diag-ep30-ema-benchmark.json: ALL 13 floors & ALL 23 promotion gates grade cleanly (0 KeyErrors)
    floors_v4 = ev.grade_hard_regression_floors(real_v4, reg["hard_regression_floors"])
    gates_v4 = ev.grade_promotion_gates(real_v4, reg["promotion_gates"])
    assert gates_v4["total"] == 23
    viol_ids = {v["slice_id"] for v in floors_v4["violations"]}
    assert "plantdisease.per_class.late_blight" in viol_ids
    assert "plantdisease.per_class.healthy" in viol_ids
    assert "test_rar.tag_L_clean_unexposed.per_class.spider_mites" not in viol_ids  # 14/19 passes!

    # Malformed float support 91.9 MUST fail closed with TypeError (never truncated to 91)
    bad_float = copy.deepcopy(real_v4)
    bad_float["holdouts"]["plantdisease"]["per_class"]["late_blight"]["support"] = 91.9
    with pytest.raises(TypeError, match="must be an int"):
        ev.grade_hard_regression_floors(bad_float, reg["hard_regression_floors"])

    # Boundary mutations: 53/91 passes, 13/19 fails, N=34 fails, reverse max_fp boundaries
    patched = copy.deepcopy(real_v4)
    patched["holdouts"]["plantdisease"]["per_class"]["late_blight"]["tp"] = 53
    patched["holdouts"]["plantdisease"]["per_class"]["healthy"]["tp"] = 101
    assert ev.grade_hard_regression_floors(patched, reg["hard_regression_floors"])["all_passed"] is True

    bad_sm = copy.deepcopy(patched)
    bad_sm["holdouts"]["test_rar"]["tag_L_clean_unexposed"]["per_class"]["spider_mites"]["tp"] = 13
    assert ev.grade_hard_regression_floors(bad_sm, reg["hard_regression_floors"])["all_passed"] is False

    bad_n = copy.deepcopy(patched)
    bad_n["holdouts"]["test_rar"]["tag_L_clean_unexposed"]["per_class"]["spider_mites"]["support"] = 34
    res_n = ev.grade_hard_regression_floors(bad_n, reg["hard_regression_floors"])
    assert res_n["all_passed"] is False
    assert any("denominator_mismatch" in r for v in res_n["violations"] for r in v["reasons"])

    # Reverse max_fp boundaries: tag_L_eb_fp <= 18 vs 19, uae_unseen.bs_to_sm <= 15 vs 16, tom2024_healthy to_ylc <= 5 vs 6
    eb_gate = next(g for g in reg["promotion_gates"] if g["slice_id"] == "test_rar.tag_L_eb_fp")
    uae_gate = next(g for g in reg["promotion_gates"] if g["slice_id"] == "uae_unseen.bs_to_sm")
    tom_floor = next(f for f in reg["hard_regression_floors"] if f["slice_id"] == "external.tom2024_healthy")

    for val, expected in ((18, True), (19, False)):
        b = copy.deepcopy(patched)
        b["holdouts"]["test_rar"]["tag_L_eb_fp"] = {"total": val}
        assert ev._grade_rule(eb_gate, b)["passed"] is expected
    for val, expected in ((15, True), (16, False)):
        b = copy.deepcopy(patched)
        b["holdouts"]["new_unseen_holdout"]["uae_bs_to_sm"] = val
        assert ev._grade_rule(uae_gate, b)["passed"] is expected
    for val, expected in ((5, True), (6, False)):
        b = copy.deepcopy(patched)
        b["holdouts"]["external"]["tom2024_hlt_to_ylc"] = val
        assert ev._grade_rule(tom_floor, b)["passed"] is expected


def _make_tiny_dataset(tmp_path: Path) -> tuple[Path, Path, tuple[str, ...]]:
    data_dir = tmp_path / "data"
    tiny_classes = ("bacterial_spot", "healthy", "not_tomato_leaf")
    rows: list[dict[str, str]] = []
    colors = ((240, 20, 20), (20, 240, 20), (20, 20, 240))
    for split in ("train", "val_select", "val_calib"):
        for ci, cls_name in enumerate(tiny_classes):
            for idx in range(3):
                rel = f"imgs/{split}_{cls_name}_{idx}.jpg"
                p = data_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 32), color=colors[ci]).save(p)
                rows.append(
                    {
                        "path": rel,
                        "class_id": cls_name,
                        "group": f"{split}:{cls_name}:{idx}",
                        "sha256": _sha256_file(p),
                        "split": split,
                        "source": "agmmu_v1_extension" if cls_name == "bacterial_spot" else "synth",
                        "domain": "negative" if cls_name == "not_tomato_leaf" else "field",
                    }
                )
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["path", "class_id", "group", "sha256", "split", "source", "domain"]
        )
        w.writeheader()
        w.writerows(rows)
    return manifest, data_dir, tiny_classes


def test_cpu_continuous_vs_resumed_2epoch_equivalence_and_hold_cleanup(tmp_path: Path) -> None:
    """Verify Pilot (ep 1) + Resumed (ep 2) matches continuous 2-epoch training + HOLD cleanup purges stale ZIP."""
    mod = _load_mod("colab_cells_v4_1", COLAB_CELLS_PATH)
    manifest, data_dir, tiny_classes = _make_tiny_dataset(tmp_path)
    common_kwargs: dict[str, Any] = {
        "architecture": "resnet50",
        "use_gru_head": False,
        "hidden_dim": 16,
        "proj_dim": 32,
        "pretrained_weights": None,
        "size": 64,
        "epochs": 2,
        "stage1_epochs": 1,
        "cooldown_epochs": 1,
        "ema_start_epoch": 2,
        "samples": 6,
        "batch_size": 3,
        "workers": 0,
        "seed": 7,
        "classes": tiny_classes,
        "select_cooldown_only": True,
        "guardrail_thresholds": {
            "min_healthy_nonlab_recall": 0.0,
            "min_negative_recall": 0.0,
            "min_bs_nonlab_f1": 0.0,
        },
        "min_neg_rejection": None,
        "target_coverage": 0.5,
    }

    # 1. Continuous 2-epoch run (OK)
    out_cont = tmp_path / "cont"
    res_cont = train_cnn_gru(manifest, data_dir, out_cont, **common_kwargs)
    assert res_cont["status"] == "completed"

    # 2. Pilot (stop_after_epoch=1) + Resume to epoch 2 (OK + equivalence)
    out_res = tmp_path / "resumed"
    drive_res = tmp_path / "drive_res"
    p1 = train_cnn_gru(
        manifest, data_dir, out_res, stop_after_epoch=1, drive_dir=drive_res, **common_kwargs
    )
    assert p1["status"] == "paused"
    p2 = train_cnn_gru(manifest, data_dir, out_res, drive_dir=drive_res, **common_kwargs)
    assert p2["status"] == "completed"

    # Verify step, epoch, ema_updates, train_loss, and final model weights parity
    assert len(res_cont["history"]) == len(p2["history"]) == 2
    assert res_cont["history"][-1]["global_step"] == p2["history"][-1]["global_step"]
    assert res_cont["history"][-1]["ema_updates"] == p2["history"][-1]["ema_updates"]
    assert res_cont["history"][-1]["train_loss"] == pytest.approx(
        p2["history"][-1]["train_loss"], rel=1e-4, abs=1e-4
    )
    ckpt_c = torch.load(out_cont / "last.pt", map_location="cpu", weights_only=False)
    ckpt_r = torch.load(out_res / "last.pt", map_location="cpu", weights_only=False)
    assert ckpt_c["epoch"] == ckpt_r["epoch"] == 2
    assert ckpt_c["global_step"] == ckpt_r["global_step"]
    assert set(ckpt_c["model"].keys()) == set(ckpt_r["model"].keys())
    for k, tc in ckpt_c["model"].items():
        tr = ckpt_r["model"][k]
        assert tc.shape == tr.shape and torch.isfinite(tr).all()
        assert torch.allclose(tc.float(), tr.float(), rtol=1e-4, atol=1e-4), f"Weight drift on {k}"

    # Verify ep 1 timing fields survive --resume in BOTH local and Drive history.json (Astra R4 IMPORTANT #3)
    for hp in (out_res / "history.json", drive_res / "history.json"):
        h_disk = json.loads(hp.read_text(encoding="utf-8"))
        assert len(h_disk) == 2
        assert "save_checkpoint_seconds" in h_disk[0] and h_disk[0]["save_checkpoint_seconds"] >= 0.0
        assert "drive_mirror_seconds" in h_disk[0] and h_disk[0]["drive_mirror_seconds"] >= 0.0
        assert "save_checkpoint_seconds" in h_disk[1] and "drive_mirror_seconds" in h_disk[1]

    # 2b. INFEASIBLE_BOTH -> HOLD
    out_inf = tmp_path / "infeasible_run"
    res_inf = train_cnn_gru(
        manifest,
        data_dir,
        out_inf,
        **{**common_kwargs, "min_neg_rejection": 0.99, "target_coverage": 0.99},
    )
    assert res_inf["status"] == "HOLD"
    assert res_inf["hold_reason"] == "INFEASIBLE_BOTH"

    # 3. NO_COOLDOWN_GUARDRAIL_CHECKPOINT -> HOLD + OK -> HOLD stale bundle/ZIP cleanup
    out_hold = tmp_path / "hold_run"
    drive_hold = tmp_path / "drive_hold"
    drive_run = tmp_path / "drive_run"
    drive_run.mkdir()
    # Seed stale export & ZIP before HOLD
    (out_hold / "model").mkdir(parents=True)
    (out_hold / "model/model.safetensors").write_bytes(b"stale")
    (out_hold / "phase1-frozen-lock.json").write_text("{}", encoding="utf-8")
    stale_zip_local = tmp_path / mod.TRAIN_RESULTS_ZIP_NAME
    stale_zip_local.write_bytes(b"stale-zip")
    (drive_run / mod.TRAIN_RESULTS_ZIP_NAME).write_bytes(b"stale-drive-zip")

    res_hold = train_cnn_gru(
        manifest,
        data_dir,
        out_hold,
        drive_dir=drive_hold,
        **{
            **common_kwargs,
            "guardrail_thresholds": {
                "min_healthy_nonlab_recall": 1.0,
                "min_negative_recall": 1.0,
                "min_bs_nonlab_f1": 1.0,
            },
        },
    )
    assert res_hold["status"] == "HOLD"
    assert res_hold["hold_reason"] == "NO_COOLDOWN_GUARDRAIL_CHECKPOINT"
    mod.handle_hold_cleanup(
        out_hold, drive_hold, train_zip_local=stale_zip_local, drive_run=drive_run
    )
    assert not (out_hold / "model").exists()
    assert not (out_hold / "phase1-frozen-lock.json").exists()
    assert not stale_zip_local.exists()
    assert not (drive_run / mod.TRAIN_RESULTS_ZIP_NAME).exists()


def test_expanded_phase3_diagnostic_reports() -> None:
    mod = _load_mod("colab_cells_v4_1", COLAB_CELLS_PATH)
    sel_rows = [
        {"class_id": "bacterial_spot", "source": "agmmu_v1_extension", "domain": "field", "split_block": "agmmu_faq_1"},
        {"class_id": "bacterial_spot", "source": "us_extension_bs_galleries", "domain": "field", "split_block": "us_1"},
        {"class_id": "early_blight", "source": "inat_alternaria_eb", "domain": "field", "split_block": "eb_1"},
        {"class_id": "yellow_leaf_curl", "source": "bapari_2025_v1", "domain": "field", "split_block": "bapari:nazirpur"},
    ]
    sel_preds = ["bacterial_spot", "spider_mites", "early_blight", "yellow_leaf_curl"]
    cal_rows = [
        {"class_id": "not_tomato_leaf", "source": "makerere_ibean_field", "oos_bucket": "M"},
        {"class_id": "not_tomato_leaf", "source": "inat_solanaceae_weeds", "oos_bucket": "X"},
        {"class_id": "bacterial_spot", "source": "plantdoc", "oos_bucket": ""},
    ]
    cal_preds = ["not_tomato_leaf", "healthy", "bacterial_spot"]
    cal_acc = [False, False, True]
    rep = mod.build_phase3_diagnostic_reports(
        sel_rows, sel_preds, cal_rows, cal_preds, cal_acc, {"calibration_status": "OK", "tau_neg": 0.4, "tau_cov": 0.6}
    )
    vs = rep["val_select_per_source_report"]
    assert "agmmu_v1_extension" in vs["leave_one_source_out_bs_nonlab_f1"]
    assert "agmmu_faq_1" in vs["agmmu_faq_bs_recall"]
    assert vs["eb_nonlab_log_only"]["tp"] == 1
    assert vs["bapari_ablation"]["with_bapari_nonlab_count"] == 4
    assert vs["bapari_ablation"]["without_bapari_nonlab_count"] == 3
    assert rep["val_select_pair_confusion"]["nonlab"]["directional_pairs"]["bacterial_spot->spider_mites"] == 1
    vc = rep["val_calib_hard_oos_by_bucket"]
    assert vc["buckets"]["M"]["count"] == 1 and vc["buckets"]["X"]["count"] == 1
    assert vc["positive_coverage_by_source"]["plantdoc"]["coverage"] == 1.0


def test_prediction_from_logits_status_ok_and_cell4_to_grader_e2e_contract(tmp_path: Path) -> None:
    """Astra R4/R5 IMPORTANT #1/#2 regression: prediction_from_logits returns 'ok', and Cell 4 + local merge grades all 36 rules."""
    from ai.dinov3_inference import prediction_from_logits

    logits = torch.tensor([[6.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0]], dtype=torch.float32)
    pred = prediction_from_logits(logits, "g2-leaf-v4-1-20261201-fresh384", temperature=1.0, threshold=0.5)
    assert pred.status == "ok" and pred.class_id == "bacterial_spot"

    mod = _load_mod("colab_cells_v4_1", COLAB_CELLS_PATH)
    ev = _load_mod("eval_v4_1_benchmark", EVAL_BENCH_PATH)
    reg = _load_reg()
    exp_id = "G2_v4_1_fresh384"
    bundle_shas = {
        "leaf-classifier.json": "a" * 64,
        "model.safetensors": "b" * 64,
        "cnn-gru-release.json": "c" * 64,
    }

    # Build synthetic Cell 4 records for all 5 Colab holdouts with exact registered counts
    leg_recs = (
        [{"class_id": "spider_mites", "raw_top1": "spider_mites", "source": "plantvillage", "domain": "controlled", "status": "ok"} for _ in range(75)]
        + [{"class_id": "leaf_mold", "raw_top1": "leaf_mold", "source": "plantvillage", "domain": "controlled", "status": "ok"} for _ in range(77)]
        + [{"class_id": "late_blight", "raw_top1": "late_blight", "source": "rachin", "domain": "field", "status": "ok"} for _ in range(196)]
        + [{"class_id": "yellow_leaf_curl", "raw_top1": "yellow_leaf_curl", "source": "rachin", "domain": "field", "status": "ok"} for _ in range(309)]
        + [{"class_id": "not_tomato_leaf", "raw_top1": "not_tomato_leaf", "source": "soilclass", "domain": "negative", "status": "uncertain"} for _ in range(296)]
        + [{"class_id": "early_blight", "raw_top1": "early_blight", "source": "rachin", "domain": "field", "status": "ok"} for _ in range(1225)]
        + [{"class_id": "healthy", "raw_top1": "healthy", "source": "plantvillage", "domain": "controlled", "status": "ok"} for _ in range(469)]
    )
    ext_recs = (
        [{"class_id": "healthy", "raw_top1": "healthy", "source": "tom2024", "domain": "field", "status": "ok"} for _ in range(77)]
        + [{"class_id": "bacterial_spot", "raw_top1": "bacterial_spot", "source": "taiwan_tomato", "domain": "controlled", "status": "ok"} for _ in range(110)]
        + [{"class_id": "late_blight", "raw_top1": "late_blight", "source": "taiwan_tomato", "domain": "controlled", "status": "ok"} for _ in range(97)]
        + [{"class_id": "early_blight", "raw_top1": "early_blight", "source": "tom2024", "domain": "field", "status": "ok"} for _ in range(62)]
        + [{"class_id": "septoria_leaf_spot", "raw_top1": "septoria_leaf_spot", "source": "taiwan_tomato", "domain": "controlled", "status": "ok"} for _ in range(114)]
    )
    pd_recs = (
        [{"class_id": "healthy", "raw_top1": "healthy", "source": "plantdisease", "domain": "controlled", "status": "ok"} for _ in range(119)]
        + [{"class_id": "late_blight", "raw_top1": "late_blight", "source": "plantdisease", "domain": "controlled", "status": "ok"} for _ in range(91)]
    )
    uae_recs = (
        [{"class_id": "healthy", "raw_top1": "healthy", "source": "uae", "domain": "field", "status": "ok"} for _ in range(104)]
        + [{"class_id": "bacterial_spot", "raw_top1": "bacterial_spot", "source": "uae", "domain": "field", "status": "ok"} for _ in range(96)]
        + [{"class_id": "early_blight", "raw_top1": "early_blight", "source": "uae", "domain": "field", "status": "ok"} for _ in range(11)]
    )
    ylcv_recs = [
        {"class_id": "yellow_leaf_curl", "raw_top1": "yellow_leaf_curl", "source": "ylcv_eppo_tylcv0", "domain": "field", "status": "ok"}
        for _ in range(15)
    ]

    cell4_payload = {
        "experiment_id": exp_id,
        "bundle_sha256": dict(bundle_shas),
        "fp32_cpu_gpu_2view_tta_max_abs_diff": 0.0,
        "holdouts": {
            "legacy": mod.summarize_holdout_predictions(leg_recs, "legacy"),
            "external": mod.summarize_holdout_predictions(ext_recs, "external"),
            "plantdisease": mod.summarize_holdout_predictions(pd_recs, "plantdisease"),
            "new_unseen_holdout": mod.summarize_holdout_predictions(uae_recs, "new_unseen_holdout"),
            "ylcv_clean_holdout": mod.summarize_holdout_predictions(ylcv_recs, "ylcv_clean_holdout"),
        },
    }

    # 1. Merge Cell 4 output with real v4 local-only test_rar + slif blocks -> all 36 rules grade without KeyError
    v4_diag = json.loads(V4_DIAG_BENCH_PATH.read_text(encoding="utf-8"))
    local_from_v4 = {
        "experiment_id": exp_id,
        "bundle_sha256": dict(bundle_shas),
        "holdouts": {
            "test_rar": v4_diag["holdouts"]["test_rar"],
            "slif": v4_diag["holdouts"]["slif"],
        },
    }
    merged_v4 = ev.merge_colab_and_local_benchmarks(
        cell4_payload, local_from_v4, expected_experiment_id=exp_id
    )
    rep_v4 = ev.evaluate_v4_1_benchmark_report(
        merged_v4, reg, guardrail_passed=True, calibration_status="OK"
    )
    assert rep_v4["hard_regression_floors"]["total"] == 13
    assert rep_v4["promotion_gates"]["total"] == 23
    colab_prefixes = ("legacy.", "external.", "plantdisease.", "uae_unseen.", "ylcv_clean_holdout.")
    for item in (
        *rep_v4["hard_regression_floors"]["results"],
        *rep_v4["promotion_gates"]["results"],
    ):
        if str(item["slice_id"]).startswith(colab_prefixes):
            assert item["passed"] is True, item

    # 2. Same-run passing local-only test_rar + slif merged via CLI -> 13/13 floors, 23/23 gates pass
    local_passing = {
        "experiment_id": exp_id,
        "bundle_sha256": dict(bundle_shas),
        "holdouts": {
            "test_rar": {
                "tag_L_173": {"n": 173, "raw_correct": 150, "raw_macro_f1": 0.85},
                "tag_L_clean_unexposed": {
                    "n": 121,
                    "raw_correct": 100,
                    "raw_macro_f1": 0.82,
                    "per_class": {"spider_mites": {"support": 19, "tp": 17, "fp": 0}},
                },
                "tag_L_per_class": {
                    "spider_mites": {"support": 34, "tp": 31, "fp": 1},
                    "leaf_mold": {"support": 33, "tp": 28, "fp": 0},
                    "healthy": {"support": 20, "tp": 20, "fp": 0},
                    "late_blight": {"support": 13, "tp": 12, "fp": 0},
                    "bacterial_spot": {"support": 19, "tp": 14, "fp": 1},
                    "septoria_leaf_spot": {"support": 28, "tp": 22, "fp": 1},
                    "early_blight": {"support": 22, "tp": 18, "fp": 2},
                },
                "tag_L_eb_fp": {"total": 10},
                "out_of_scope_56": {"n": 56, "rejected_uncertain": 52, "raw_not_tomato_leaf": 40},
            },
            "slif": {
                "n": 21,
                "per_class": {"bacterial_spot": {"support": 21, "tp": 14, "fp": 0}},
            },
        },
    }
    colab_p = tmp_path / "colab-5holdout-results.json"
    local_p = tmp_path / "local-2holdout-results.json"
    out_p = tmp_path / "merged-grade-report.json"
    colab_p.write_text(json.dumps(cell4_payload), encoding="utf-8")
    local_p.write_text(json.dumps(local_passing), encoding="utf-8")
    rc = ev.main(
        [
            "--benchmark-json",
            str(colab_p),
            "--local-benchmark-json",
            str(local_p),
            "--registration",
            str(REGISTRATION_PATH),
            "--guardrail-passed",
            "--out",
            str(out_p),
        ]
    )
    assert rc == 0
    cli_rep = json.loads(out_p.read_text(encoding="utf-8"))
    assert cli_rep["hard_regression_floors"]["passed_count"] == 13
    assert cli_rep["hard_regression_floors"]["all_passed"] is True
    assert cli_rep["promotion_gates"]["passed_count"] == 23
    assert cli_rep["promotion_gates"]["all_passed"] is True
    assert cli_rep["verdict"] == "EXPLORATORY_PASS_NOT_PROMOTION_ELIGIBLE"

    # 3. Fail-closed merge guards reject mismatched runs, missing datasets, leaks, and overlaps
    bad_exp = {**local_passing, "experiment_id": "G2_v4_wrong"}
    with pytest.raises(ValueError, match="experiment_id mismatch"):
        ev.merge_colab_and_local_benchmarks(cell4_payload, bad_exp, expected_experiment_id=exp_id)

    bad_sha = {
        **local_passing,
        "bundle_sha256": {**bundle_shas, "model.safetensors": "f" * 64},
    }
    with pytest.raises(ValueError, match="bundle_sha256 mismatch"):
        ev.merge_colab_and_local_benchmarks(cell4_payload, bad_sha, expected_experiment_id=exp_id)

    missing_slif = {
        **local_passing,
        "holdouts": {"test_rar": local_passing["holdouts"]["test_rar"]},
    }
    with pytest.raises(ValueError, match="missing required datasets"):
        ev.merge_colab_and_local_benchmarks(cell4_payload, missing_slif, expected_experiment_id=exp_id)

    leaked_colab = {
        **cell4_payload,
        "holdouts": {**cell4_payload["holdouts"], "test_rar": local_passing["holdouts"]["test_rar"]},
    }
    with pytest.raises(ValueError, match="must not appear in colab_payload"):
        ev.merge_colab_and_local_benchmarks(leaked_colab, local_passing, expected_experiment_id=exp_id)

    overlap_local = {
        **local_passing,
        "holdouts": {**local_passing["holdouts"], "legacy": cell4_payload["holdouts"]["legacy"]},
    }
    with pytest.raises(ValueError, match="Overlapping holdout keys"):
        ev.merge_colab_and_local_benchmarks(cell4_payload, overlap_local, expected_experiment_id=exp_id)

    # 4. CLI rejects unregistered experiment_id even when --experiment-id matches both payloads
    unreg_id = "unregistered_round6"
    unreg_colab_p = tmp_path / "unreg-colab.json"
    unreg_local_p = tmp_path / "unreg-local.json"
    unreg_colab_p.write_text(
        json.dumps({**cell4_payload, "experiment_id": unreg_id}), encoding="utf-8"
    )
    unreg_local_p.write_text(
        json.dumps({**local_passing, "experiment_id": unreg_id}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="not registered"):
        ev.main(
            [
                "--benchmark-json",
                str(unreg_colab_p),
                "--local-benchmark-json",
                str(unreg_local_p),
                "--experiment-id",
                unreg_id,
                "--registration",
                str(REGISTRATION_PATH),
                "--guardrail-passed",
            ]
        )
    with pytest.raises(ValueError, match="does not match expected"):
        ev.main(
            [
                "--benchmark-json",
                str(unreg_colab_p),
                "--local-benchmark-json",
                str(unreg_local_p),
                "--registration",
                str(REGISTRATION_PATH),
                "--guardrail-passed",
            ]
        )


