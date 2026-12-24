"""Tests for CNN-GRU 3-way splitting, water-filling sampler, C0 schedule, calibration & atomic export."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from ai.bundle_io import _name
from ai.cnn_gru_inference import (
    CNN_GRU_FILES,
    MAX_WEIGHT_BYTES,
    CnnGruPredictor,
    validate_cnn_gru_export,
)
from ai.cnn_gru_model import IMAGENET_MEAN, IMAGENET_STD, build_cnn_gru_model
from ai.cnn_gru_train import (
    _GUARDRAIL_METRIC_MAP,
    CnnGruImageDataset,
    _CnnGruTrainTransform,
    _compute_val_select_metrics,
    _cuda_transfer_and_amp,
    _download_pretrained_url,
    _load_manifest_rows,
    _resolve_registration_experiment,
    build_three_way_split,
    calibrate_and_export,
    cnn_bigru_weights_strict,
    continuous_c0_lr,
    ema_decay,
    prior_matched_ce_loss,
    selection_key,
    train_cnn_gru,
)
from ai.cnn_gru_train import (
    main as train_main,
)
from ai.contracts import CLASSES


def _make_split_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    idx = 0

    def add_row(
        *,
        source: str,
        domain: str,
        class_id: str,
        group: str,
        sha: str | None = None,
        orig_sha: str | None = None,
        norm_sha: str | None = None,
        split_block: str = "",
    ) -> None:
        nonlocal idx
        idx += 1
        digest = sha or hashlib.sha256(f"img-{idx}".encode()).hexdigest()
        rows.append(
            {
                "path": f"images/{idx:05d}.jpg",
                "class_id": class_id,
                "group": group,
                "sha256": digest,
                "original_sha256": orig_sha
                or hashlib.sha256(f"orig-{idx}".encode()).hexdigest(),
                "normalized_sha256": norm_sha
                or hashlib.sha256(f"norm-{idx}".encode()).hexdigest(),
                "source": source,
                "domain": domain,
                "split_block": split_block,
            }
        )

    # hossain_v1 must go 100% to train
    for g in range(4):
        add_row(
            source="hossain_v1",
            domain="controlled",
            class_id="early_blight",
            group=f"hossain:{g}",
            split_block="hossain:single_session",
        )

    # bapari_2025_v1 must be 100% excluded from train and split between val_select & val_calib
    for g in range(10):
        add_row(
            source="bapari_2025_v1",
            domain="capture_unverified",
            class_id=("healthy", "bacterial_spot", "septoria_leaf_spot")[g % 3],
            group=f"bapari:{g}",
            split_block="bapari:nazirpur",
        )

    # Small stratum (< 6 groups) stays in train
    for g in range(3):
        add_row(
            source="imtiaz",
            domain="field",
            class_id="leaf_mold",
            group=f"imtiaz:{g}",
        )

    # Large stratum (>= 6 groups) splits 74/13/13; include two distinct groups sharing split_block & sha
    for g in range(30):
        sb = "shared_block_A" if g in (0, 1) else f"block_{g}"
        shared_sha = "f" * 64 if g in (2, 3) else None
        add_row(
            source="plantcity",
            domain="field",
            class_id="healthy",
            group=f"pc:{g}",
            sha=shared_sha,
            split_block=sb,
        )
    return rows


def test_three_way_split_blocks_leakage_and_separates_bapari_hossain() -> None:
    rows = _make_split_rows()
    assignment = build_three_way_split(rows, seed="tomato-cnn-bigru-v1")
    assert set(assignment.values()) == {"train", "val_select", "val_calib"}

    splits: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        splits[assignment[row["group"]]].append(row)

    assert all(
        assignment[r["group"]] == "train" for r in rows if r["source"] == "hossain_v1"
    )
    assert all(
        assignment[r["group"]] in {"val_select", "val_calib"}
        for r in rows
        if r["source"] == "bapari_2025_v1"
    )
    assert {r["split_block"] for r in splits["train"] if r["split_block"]}.isdisjoint(
        {
            r["split_block"]
            for r in splits["val_select"] + splits["val_calib"]
            if r["split_block"]
        }
    )

    # Verify zero overlap across all 3 sets on group, sha256, original_sha256, normalized_sha256, path
    names = ("train", "val_select", "val_calib")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            for key in (
                "group",
                "sha256",
                "original_sha256",
                "normalized_sha256",
                "path",
            ):
                a = {r[key] for r in splits[names[i]] if r.get(key)}
                b = {r[key] for r in splits[names[j]] if r.get(key)}
                assert not (a & b), (
                    f"Overlap on {key} between {names[i]} and {names[j]}"
                )

    # Shared non-bapari split_block and shared sha256 stay in the same split
    assert assignment["pc:0"] == assignment["pc:1"]
    assert assignment["pc:2"] == assignment["pc:3"]

    # Order-invariant under reversed rows and blocks cross-group path collisions even without hashes
    assert (
        build_three_way_split(list(reversed(rows)), seed="tomato-cnn-bigru-v1")
        == assignment
    )
    path_rows = [
        {
            "path": "shared.jpg",
            "class_id": "healthy",
            "group": f"g{i}",
            "source": "plantcity",
            "domain": "field",
        }
        for i in range(8)
    ]
    for i in range(8, 20):
        path_rows.append(
            {
                "path": f"uniq_{i}.jpg",
                "class_id": "healthy",
                "group": f"g{i}",
                "source": "plantcity",
                "domain": "field",
            }
        )
    path_assign = build_three_way_split(path_rows, seed="tomato-cnn-bigru-v1")
    assert len({path_assign[f"g{i}"] for i in range(8)}) == 1


def test_water_filling_weights_and_prior_matched_loss_zero_bias() -> None:
    rows: list[dict[str, str]] = []
    # Imbalanced 9-class synthetic dataset: spider_mites & yellow_leaf_curl hit caps
    for cls_idx, cls_name in enumerate(CLASSES):
        if cls_name == "not_tomato_leaf":
            for i in range(40):
                rows.append(
                    {
                        "class_id": cls_name,
                        "domain": "negative",
                        "source": "soil",
                        "group": f"neg:{i}",
                    }
                )
        elif cls_name == "spider_mites":
            for i in range(10):
                rows.append(
                    {
                        "class_id": cls_name,
                        "domain": "controlled",
                        "source": "pv",
                        "group": f"sm:{i}",
                    }
                )
        else:
            for d, n in (("field", 25), ("other", 6), ("controlled", 20)):
                for i in range(n):
                    rows.append(
                        {
                            "class_id": cls_name,
                            "domain": d,
                            "source": f"src_{d}_{cls_idx}",
                            "group": f"{cls_name}:{d}:{i}",
                        }
                    )

    caps = {"field": 1.40, "other": 1.50, "controlled": 0.85, "negative": 1.05}
    samples = 270
    weights, delta = cnn_bigru_weights_strict(rows, samples=samples, caps=caps)
    assert len(weights) == len(rows)
    assert len(delta) == len(CLASSES)
    assert sum(weights) == pytest.approx(samples, rel=1e-9, abs=1e-9)

    for row, w in zip(rows, weights, strict=True):
        dom = (
            "negative"
            if row["class_id"] == "not_tomato_leaf"
            else row["domain"]
            if row["domain"] in ("field", "controlled")
            else "other"
        )
        assert 0.0 < w <= caps[dom] + 1e-12

    # Check exact log prior match: delta_k == ln(K * pi_k)
    pi = torch.zeros(len(CLASSES), dtype=torch.float64)
    for row, w in zip(rows, weights, strict=True):
        pi[CLASSES.index(row["class_id"])] += w / samples
    expected_delta = torch.log(len(CLASSES) * pi)
    np.testing.assert_allclose(delta, expected_delta.numpy(), atol=1e-10)

    # Optimize raw logits z against class-prior-distributed targets -> wrong classes uniform (<1e-5)
    delta_t = torch.tensor(delta, dtype=torch.float64)
    z = torch.zeros(1, len(CLASSES), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([z], lr=1.0, max_iter=50)
    probs_pi = torch.softmax(delta_t, dim=0)

    def closure() -> torch.Tensor:
        opt.zero_grad()
        total = torch.tensor(0.0, dtype=torch.float64)
        for k in range(len(CLASSES)):
            target = torch.tensor([k], dtype=torch.long)
            total = total + probs_pi[k] * prior_matched_ce_loss(
                z, target, delta_t, label_smoothing=0.02
            )
        torch.autograd.backward(total)
        return total

    opt.step(closure)  # type: ignore[no-untyped-call]
    z_centered = z.detach()[0] - z.detach()[0].mean()
    assert float(z_centered.abs().max().item()) < 1e-5

    # Also verify single fixed target y=0 leaves all 8 wrong raw logits uniform (< 1e-5)
    z_single = torch.zeros(1, len(CLASSES), dtype=torch.float64, requires_grad=True)
    opt2 = torch.optim.LBFGS(
        [z_single],
        lr=1.0,
        max_iter=80,
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    def closure_single() -> torch.Tensor:
        opt2.zero_grad()
        loss = prior_matched_ce_loss(
            z_single, torch.tensor([0]), delta_t, label_smoothing=0.02
        )
        torch.autograd.backward(loss)
        return loss

    opt2.step(closure_single)  # type: ignore[no-untyped-call]
    wrong = z_single.detach()[0, 1:]
    assert float((wrong.max() - wrong.min()).item()) < 1e-5


def test_continuous_c0_lr_has_no_jump_at_stage_boundaries() -> None:
    backbone_lrs = {"stage4": 8e-5, "stage3": 2.5e-5, "stage2": 1e-5}
    for total_steps, g3_boundary in ((2700, 2250), (3300, 2850)):
        at_450 = continuous_c0_lr(450, total_steps, 8e-4, 3e-4, backbone_lrs)
        at_451 = continuous_c0_lr(451, total_steps, 8e-4, 3e-4, backbone_lrs)
        assert at_450["head"] == pytest.approx(3e-4, rel=1e-9)
        assert abs(at_451["head"] - at_450["head"]) < 1e-6
        assert at_450["stage4"] == 0.0
        assert 0.0 < at_451["stage4"] <= backbone_lrs["stage4"] / 150 + 1e-12

        at_600 = continuous_c0_lr(600, total_steps, 8e-4, 3e-4, backbone_lrs)
        at_601 = continuous_c0_lr(601, total_steps, 8e-4, 3e-4, backbone_lrs)
        assert at_600["stage4"] == pytest.approx(backbone_lrs["stage4"], rel=1e-9)
        assert abs(at_601["stage4"] - at_600["stage4"]) < 1e-7

        before_g3 = continuous_c0_lr(g3_boundary, total_steps, 8e-4, 3e-4, backbone_lrs)
        after_g3 = continuous_c0_lr(
            g3_boundary + 1, total_steps, 8e-4, 3e-4, backbone_lrs
        )
        for key in ("head", "stage4", "stage3", "stage2"):
            assert abs(after_g3[key] - before_g3[key]) < 1e-6

        final_lr = continuous_c0_lr(total_steps, total_steps, 8e-4, 3e-4, backbone_lrs)
        assert final_lr["head"] == pytest.approx(0.05 * 3e-4, rel=1e-6)
        assert final_lr["stage4"] == pytest.approx(
            0.05 * backbone_lrs["stage4"], rel=1e-6
        )

    assert ema_decay(0) == pytest.approx(0.1)
    assert ema_decay(10000) == pytest.approx(0.993)
    assert ema_decay(10000, max_decay=0.992) == pytest.approx(0.992)

    # Short/mid schedules where stage1_steps <= warmup_steps or total_steps == stage1_steps + warmup_steps
    import math

    for total_steps, s1, w in ((1500, 150, 150), (4, 2, 2), (600, 450, 150)):
        at_s1 = continuous_c0_lr(
            s1, total_steps, 8e-4, 3e-4, backbone_lrs, stage1_steps=s1, warmup_steps=w
        )
        after_s1 = continuous_c0_lr(
            s1 + 1,
            total_steps,
            8e-4,
            3e-4,
            backbone_lrs,
            stage1_steps=s1,
            warmup_steps=w,
        )
        assert at_s1["head"] == pytest.approx(3e-4, rel=1e-9)
        expected_after_head = 3e-4 * (
            0.05 + 0.5 * 0.95 * (1.0 + math.cos(math.pi / (total_steps - s1)))
        )
        assert after_s1["head"] == pytest.approx(expected_after_head, rel=1e-9)
        if total_steps >= 600:
            assert abs(after_s1["head"] - at_s1["head"]) < 1e-6
        assert at_s1["stage4"] == 0.0
        assert after_s1["stage4"] == pytest.approx(backbone_lrs["stage4"] / w, rel=1e-9)


def test_selection_key_never_returns_none_even_when_guardrail_fails() -> None:
    failing_a = {
        "s_select": 0.91,
        "recall_nonlab_healthy": 0.84,  # fails >= 0.85
        "precision_nonlab_bs": 0.80,
        "recall_negative": 0.95,
    }
    failing_b = {
        "s_select": 0.72,
        "recall_nonlab_healthy": 0.90,
        "precision_nonlab_bs": None,  # no BS predictions -> 0.0
        "recall_negative": 0.80,  # fails >= 0.90
    }
    passing = {
        "s_select": 0.65,
        "recall_nonlab_healthy": 0.85,
        "precision_nonlab_bs": 0.70,
        "recall_negative": 0.90,
    }
    k_fa = selection_key(failing_a)
    k_fb = selection_key(failing_b)
    k_pass = selection_key(passing)
    assert k_fa is not None and k_fb is not None and k_pass is not None
    assert k_fa[0] is False
    assert k_fb[0] is False and k_fb[3] == 0.0
    assert k_pass[0] is True
    assert k_pass > k_fa > k_fb


def test_calibration_splits_indomain_and_negative_masks(tmp_path: Path) -> None:
    model = build_cnn_gru_model("resnet50", 9, use_gru_head=False)
    rng = np.random.default_rng(123)
    # 70 in-domain rows (0..7) + 30 negative rows (8)
    logits = rng.normal(scale=0.5, size=(100, 9))
    targets = np.array([i % 8 for i in range(70)] + [8] * 30, dtype=np.int64)
    for i in range(70):
        logits[i, targets[i]] += 2.8
    for i in range(70, 100):
        logits[i, 8] += 4.0

    result = calibrate_and_export(
        model,
        logits,
        targets,
        tmp_path / "run",
        model_version="calib-test-v1",
        target_coverage=0.85,
        artifact_kind="trained",
    )
    assert 0.05 <= result["temperature"] <= 20.0
    assert 0.0 <= result["threshold"] <= 1.0
    assert result["in_domain_count"] == 70
    assert result["negative_count"] == 30
    assert result["in_domain_coverage"] >= 0.85 - 1e-12
    assert result["negative_rejection_rate"] > 0.9
    export_dir = tmp_path / "run/model"
    assert {p.name for p in export_dir.iterdir()} == set(CNN_GRU_FILES)

    # extra_metadata must not clobber locked schema/calibration fields
    import json

    calibrate_and_export(
        model,
        logits,
        targets,
        tmp_path / "run_extra",
        model_version="calib-test-v2",
        target_coverage=0.85,
        artifact_kind="trained",
        extra_metadata={
            "model_version": "tampered",
            "schema_version": 99,
            "note": "ok",
        },
    )
    exported_meta = json.loads(
        (tmp_path / "run_extra/model/leaf-classifier.json").read_text(encoding="utf-8")
    )
    assert exported_meta["model_version"] == "calib-test-v2"
    assert exported_meta["schema_version"] == 1
    assert exported_meta["note"] == "ok"


@pytest.mark.parametrize(
    ("targets", "message"),
    [([0, 0], "negative sample"), ([0.0, 8.9], "integer class indices")],
)
def test_calibration_rejects_unqualified_targets_before_export(
    tmp_path: Path, targets: list[float], message: str
) -> None:
    model = build_cnn_gru_model("resnet50", 9, use_gru_head=False)
    logits = np.zeros((2, 9))
    logits[:, 0] = 10.0
    output = tmp_path / "run"

    with pytest.raises(ValueError, match=message):
        calibrate_and_export(
            model, logits, np.asarray(targets), output, model_version="calib-v1"
        )

    assert not output.exists()


@pytest.mark.parametrize(
    "options",
    [{"guardrail_passed": "false"}, {"extra_metadata": {"guardrail_passed": True}}],
)
def test_export_requires_explicit_boolean_selection(
    tmp_path: Path, options: dict[str, Any]
) -> None:
    model = build_cnn_gru_model("resnet50", 9, use_gru_head=False)
    logits = np.eye(9)[[0, 8]]
    with pytest.raises(ValueError, match="guardrail_passed"):
        calibrate_and_export(
            model, logits, [0, 8], tmp_path / "run", model_version="guard-v1", **options
        )
    assert not (tmp_path / "run").exists()


def test_atomic_resume_and_export_bundle_contains_exactly_three_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rows: list[dict[str, str]] = []
    for split, n_per_class in (("train", 2), ("val_select", 1), ("val_calib", 2)):
        for c_idx, c_name in enumerate(CLASSES):
            for k in range(n_per_class):
                rel = f"imgs/{split}_{c_idx}_{k}.png"
                img_path = data_dir / rel
                img_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 32), ((c_idx * 25) % 255, 110, 40)).save(img_path)
                rows.append(
                    {
                        "path": rel,
                        "class_id": c_name,
                        "group": f"{split}:{c_idx}:{k}",
                        "sha256": hashlib.sha256(img_path.read_bytes()).hexdigest(),
                        "source": "plantcity" if c_idx != 8 else "soil",
                        "domain": "field" if c_idx != 8 else "negative",
                        "split": split,
                    }
                )
    manifest_csv = data_dir / "train-val-calib.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    out_dir = tmp_path / "out"
    config: dict[str, Any] = {
        "architecture": "resnet50",
        "use_gru_head": True,
        "hidden_dim": 16,
        "proj_dim": 32,
        "model_version": "smoke-cnn-gru-v1",
        "size": 64,
        "epochs": 2,
        "samples": 16,
        "batch_size": 4,
        "grad_accum": 2,
        "workers": 0,
        "seed": 7,
        "ema_start_epoch": 1,
        "ema_max_decay": 0.993,
        "artifact_kind": "trained",
    }

    # Phase A: run epoch 1 and verify last.pt has ema_model & ema_updates, and BN stayed eval.
    res1 = train_cnn_gru(
        manifest_csv, data_dir, out_dir, **{**config, "stop_after_epoch": 1}
    )
    last_state = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
    assert last_state["epoch"] == 1
    assert "ema_model" in last_state
    assert last_state["ema_updates"] > 0
    assert res1["bn_all_eval"] is True

    # Verify 2-phase atomic failure on epoch 2 leaves last.pt pointing at epoch 1 best
    replace_orig = os.replace
    with monkeypatch.context() as patch:

        def interrupt_last(src: Path, dst: Path) -> None:
            if dst == out_dir / "last.pt":
                raise OSError("simulated power loss before last.pt commit")
            replace_orig(src, dst)

        patch.setattr(os, "replace", interrupt_last)
        with pytest.raises(OSError, match="simulated power loss"):
            train_cnn_gru(manifest_csv, data_dir, out_dir, **config)

    still_ep1 = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
    assert still_ep1["epoch"] == 1

    # Phase B: resume cleanly to epoch 2 & export exact 3 files
    res2 = train_cnn_gru(manifest_csv, data_dir, out_dir, **config)
    assert res2["bn_all_eval"] is True
    assert len(res2["history"]) == 2
    export_dir = out_dir / "model"
    assert {p.name for p in export_dir.iterdir()} == set(CNN_GRU_FILES)
    assert not (export_dir / "LICENSE.md").exists()
    assert (export_dir / "model.safetensors").stat().st_size <= MAX_WEIGHT_BYTES
    assert (out_dir / "frozen-models.json").is_file()
    validate_cnn_gru_export(export_dir, require_trained=True)
    predictor = CnnGruPredictor(export_dir, require_trained=True)
    pred = predictor.predict(Image.new("RGB", (40, 30), (20, 120, 40)))
    assert pred.model_version == "smoke-cnn-gru-v1"

    # Resuming with altered hyperparameters or invalid backbone_lrs must fail closed
    with pytest.raises(ValueError, match="configuration differs"):
        train_cnn_gru(
            manifest_csv, data_dir, out_dir, **{**config, "head_peak_lr": 1e-3}
        )
    with pytest.raises(ValueError, match="backbone_lrs"):
        train_cnn_gru(
            manifest_csv,
            data_dir,
            tmp_path / "bad_lrs",
            **{**config, "backbone_lrs": {"stage4": 1e-4}},
        )


def test_registration_cli_resolves_g0_g3_downloads_g2_and_syncs_drive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_reg = (
        Path(__file__).resolve().parents[2]
        / "docs/progress/2026-11-18-cnn-bigru/registration.json"
    )
    g0 = _resolve_registration_experiment(real_reg, "G0")
    g1 = _resolve_registration_experiment(real_reg, "G1")
    g2 = _resolve_registration_experiment(real_reg, "G2")
    g3 = _resolve_registration_experiment(real_reg, "G3")
    assert g0["architecture"] == "resnet50" and g0["use_gru_head"] is False
    assert g0["pretrained_weights"] == "IMAGENET1K_V2" and g0["pretrained_url"] is None
    assert g1["use_gru_head"] is True and g1["ema_max_decay"] == pytest.approx(0.992)
    assert g2["pretrained_weights"] is None and str(g2["pretrained_url"]).endswith(
        "convnext_tiny_22k_1k_384.pth"
    )
    assert g2["mixstyle"] is True and g2["mixstyle_p"] == pytest.approx(0.35)
    assert g2["freeze_bn_eval"] is False and g2["stochastic_depth_prob"] == 0.15
    assert g3["architecture"] == "efficientnet_v2_s"
    assert g3["pretrained_weights"] == "IMAGENET1K_V1"

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rows: list[dict[str, str]] = []
    for split, n_per_class in (("train", 1), ("val_select", 1), ("val_calib", 1)):
        for c_idx, c_name in enumerate(CLASSES):
            rel = f"imgs/{split}_{c_idx}.png"
            img_path = data_dir / rel
            img_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), ((c_idx * 25) % 255, 110, 40)).save(img_path)
            rows.append(
                {
                    "path": rel,
                    "class_id": c_name,
                    "group": f"{split}:{c_idx}",
                    "sha256": hashlib.sha256(img_path.read_bytes()).hexdigest(),
                    "source": "plantcity" if c_idx != 8 else "soil",
                    "domain": "field" if c_idx != 8 else "negative",
                    "split": split,
                }
            )
    manifest_csv = data_dir / "train-val-calib.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    tiny_reg = tmp_path / "registration.json"
    reg_payload = json.loads(real_reg.read_text(encoding="utf-8"))
    reg_payload["experiments"]["G2"].update(
        {
            "input_size": 64,
            "epochs": 2,
            "cooldown_epochs": 1,
            "samples_per_epoch": 8,
            "batch_size": 4,
            "proj_dim": 32,
            "hidden_dim": 16,
            "ema_start_epoch": 1,
        }
    )
    tiny_reg.write_text(json.dumps(reg_payload), encoding="utf-8")

    # Stage a tiny valid ConvNeXt state_dict without touching remote URLs.
    from torchvision import models as tv_models  # type: ignore[import-untyped]

    ref_sd = tv_models.convnext_tiny(weights=None).state_dict()
    downloaded_urls: list[str] = []

    def fake_download(url: str, dst: str, progress: bool = True) -> None:
        downloaded_urls.append(url)
        torch.save({"model": ref_sd}, dst)

    monkeypatch.setattr(torch.hub, "download_url_to_file", fake_download)

    out_dir = tmp_path / "runs/G2"
    drive_dir = tmp_path / "drive/G2"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai.cnn_gru_train",
            "--registration",
            str(tiny_reg),
            "--experiment",
            "G2",
            "--manifest",
            str(manifest_csv),
            "--data",
            str(data_dir),
            "--output",
            str(out_dir),
            "--drive-dir",
            str(drive_dir),
            "--workers",
            "0",
        ],
    )
    train_main()
    assert len(downloaded_urls) == 1
    assert (out_dir.parent / "_pretrained/convnext_tiny_22k_1k_384.pth").is_file()
    leaf_meta = json.loads((out_dir / "model/leaf-classifier.json").read_text("utf-8"))
    assert type(leaf_meta["guardrail_passed"]) is bool
    assert (
        leaf_meta["model_version"] == "cnn-bigru-20261118-g2-convnext_tiny_axial_bigru"
    )
    assert (drive_dir / "last.pt").is_file()
    assert (drive_dir / "history.json").is_file()

    # --resume uses existing cached weights & completed epochs cleanly without re-downloading.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai.cnn_gru_train",
            "--registration",
            str(tiny_reg),
            "--experiment",
            "G2",
            "--manifest",
            str(manifest_csv),
            "--data",
            str(data_dir),
            "--output",
            str(out_dir),
            "--drive-dir",
            str(drive_dir),
            "--workers",
            "0",
            "--resume",
        ],
    )
    train_main()
    assert len(downloaded_urls) == 1


def test_efficientnet_disables_cuda_fp16_amp_while_preserving_pin_memory() -> None:
    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")
    assert _cuda_transfer_and_amp(cuda_dev, "efficientnet_v2_s") == (True, False)
    assert _cuda_transfer_and_amp(cuda_dev, "resnet50") == (True, True)
    assert _cuda_transfer_and_amp(cuda_dev, "convnext_tiny") == (True, True)
    assert _cuda_transfer_and_amp(cpu_dev, "efficientnet_v2_s") == (False, False)
    assert _cuda_transfer_and_amp(cpu_dev, "resnet50") == (False, False)


FRUIT: tuple[str, ...] = (
    "fruit_healthy",
    "fruit_mold",
    "fruit_sunburn",
    "not_tomato_fruit",
)


def _write_fruit_manifest(
    root: Path,
    *,
    classes: tuple[str, ...] = FRUIT,
    train_per_class: int = 3,
    val_per_class: int = 1,
) -> tuple[Path, Path]:
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    splits = (
        ("train", train_per_class),
        ("val_select", val_per_class),
        ("val_calib", val_per_class),
    )
    for split, n_per_class in splits:
        for c_idx, c_name in enumerate(classes):
            is_neg = c_idx == len(classes) - 1
            for k in range(n_per_class):
                rel = f"imgs/{split}_{c_idx}_{k}.png"
                img_path = data_dir / rel
                img_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 32), ((c_idx * 50) % 255, 110, 40)).save(img_path)
                rows.append(
                    {
                        "path": rel,
                        "class_id": c_name,
                        "group": f"{split}:{c_idx}:{k}",
                        "sha256": hashlib.sha256(img_path.read_bytes()).hexdigest(),
                        "source": "leaf_neg" if is_neg else "tfdd_v3",
                        "domain": "other" if is_neg else "field",
                        "split": split,
                    }
                )
    manifest_csv = data_dir / "train-val-calib.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest_csv, data_dir


def _fruit_registration_payload(
    *, classes: Any = FRUIT, include_classes: bool = True
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "run_id": "g2-fruit-test-v1",
        "target_coverage": 0.85,
        "experiments": {
            "F0": {
                "name": "resnet50_gap_fixture",
                "architecture": "resnet50",
                "use_gru_head": False,
                "pretrained_source": "torchvision:ResNet50_Weights.IMAGENET1K_V2",
                "backbone_lrs": {"stage4": 8e-5, "stage3": 2.5e-5, "stage2": 1e-5},
                "freeze_bn_eval": True,
                "mixstyle": False,
                "input_size": 64,
                "epochs": 1,
                "cooldown_epochs": 1,
                "samples_per_epoch": 8,
                "batch_size": 4,
                "head_peak_lr": 8e-4,
                "head_main_lr": 3e-4,
                "label_smoothing": 0.02,
                "ema_max_decay": 0.992,
                "ema_start_epoch": 1,
            }
        },
    }
    if include_classes:
        payload["classes"] = list(FRUIT) if classes is FRUIT else classes
    return payload


def test_registration_classes_flow_into_export(tmp_path: Path) -> None:
    reg_path = tmp_path / "registration.json"
    reg_path.write_text(
        json.dumps(_fruit_registration_payload()),
        encoding="utf-8",
    )
    resolved = _resolve_registration_experiment(reg_path, "F0")
    assert resolved["classes"] == FRUIT

    manifest_csv, data_dir = _write_fruit_manifest(tmp_path)
    out_dir = tmp_path / "out"
    result = train_cnn_gru(
        manifest_csv,
        data_dir,
        out_dir,
        **{**resolved, "pretrained_weights": None},
        artifact_kind="fixture",
        device_name="cpu",
        workers=0,
    )
    assert result["status"] == "completed"
    assert len(result["history"]) == 1
    assert result["history"][0]["global_step"] == 2

    export_dir = out_dir / "model"
    meta = json.loads((export_dir / "leaf-classifier.json").read_text(encoding="utf-8"))
    assert meta["class_ids"] == list(FRUIT)
    validated = validate_cnn_gru_export(export_dir, class_ids=None)
    assert validated["class_ids"] == FRUIT
    with pytest.raises(ValueError, match="metadata"):
        validate_cnn_gru_export(export_dir)

    calib = json.loads((out_dir / "calibration.json").read_text(encoding="utf-8"))
    assert calib["temperature_fit_scope"] == "in_domain_4logits"


def test_weights_strict_treats_not_tomato_fruit_as_negative_bucket() -> None:
    rows: list[dict[str, str]] = []
    for cls_name in FRUIT[:-1]:
        for i in range(10):
            rows.append(
                {
                    "class_id": cls_name,
                    "domain": "field",
                    "source": f"src_{cls_name}",
                    "group": f"{cls_name}:{i}",
                }
            )
    # Mix domain="other" and domain="field" on not_tomato_fruit; both must use the "negative" cap (1.05).
    for i in range(8):
        rows.append(
            {
                "class_id": "not_tomato_fruit",
                "domain": "other" if i < 4 else "field",
                "source": "leaf_neg",
                "group": f"neg:{i}",
            }
        )

    weights, deltas = cnn_bigru_weights_strict(rows, samples=40, classes=FRUIT)
    assert len(weights) == len(rows)
    assert len(deltas) == len(FRUIT)
    assert sum(weights) == pytest.approx(40.0, rel=1e-9, abs=1e-9)

    neg_weights = [
        w
        for row, w in zip(rows, weights, strict=True)
        if row["class_id"] == "not_tomato_fruit"
    ]
    # 8 rows * negative cap 1.05 = 8.4 < base 10.0, so every negative row saturates at 1.05 (not 1.40 or 1.50).
    assert all(w == pytest.approx(1.05, rel=1e-9, abs=1e-9) for w in neg_weights)
    assert deltas[-1] == pytest.approx(math.log(0.84), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("leaf_class", ["healthy", "not_tomato_leaf"])
def test_manifest_rejects_leaf_class_in_fruit_run(
    tmp_path: Path, leaf_class: str
) -> None:
    img_path = tmp_path / "img.png"
    Image.new("RGB", (32, 32), (10, 120, 40)).save(img_path)
    manifest_csv = tmp_path / "manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["path", "class_id", "split"])
        writer.writeheader()
        writer.writerow(
            {"path": "img.png", "class_id": "fruit_healthy", "split": "train"}
        )
        writer.writerow({"path": "img.png", "class_id": leaf_class, "split": "train"})

    with pytest.raises(ValueError):
        _load_manifest_rows(manifest_csv, tmp_path, classes=FRUIT)


def test_val_metrics_fruit_healthy_recall_and_bs_neutral() -> None:
    rows = [
        {"class_id": "fruit_healthy", "domain": "field", "source": "tfdd_v3"},
        {"class_id": "fruit_healthy", "domain": "field", "source": "tfdd_v3"},
        {"class_id": "fruit_healthy", "domain": "controlled", "source": "tom2024"},
        {"class_id": "fruit_mold", "domain": "field", "source": "tfdd_v3"},
        {"class_id": "fruit_sunburn", "domain": "field", "source": "tfdd_v3"},
        {"class_id": "not_tomato_fruit", "domain": "other", "source": "leaf_neg"},
        {"class_id": "not_tomato_fruit", "domain": "other", "source": "leaf_neg"},
    ]
    preds = [
        "fruit_healthy",
        "fruit_mold",
        "fruit_healthy",
        "fruit_mold",
        "fruit_sunburn",
        "not_tomato_fruit",
        "fruit_mold",
    ]

    metrics = _compute_val_select_metrics(rows, preds, classes=FRUIT)

    assert metrics["recall_nonlab_healthy"] == pytest.approx(0.5)
    assert metrics["precision_nonlab_bs"] == 1.0
    assert metrics["recall_negative"] == pytest.approx(0.5)
    assert metrics["tomato_macro_f1"] == pytest.approx((0.8 + 0.5 + 1.0) / 3.0)


def test_resolve_registration_experiment_validates_classes(tmp_path: Path) -> None:
    absent_path = tmp_path / "absent.json"
    absent_path.write_text(
        json.dumps(_fruit_registration_payload(include_classes=False)),
        encoding="utf-8",
    )
    resolved_default = _resolve_registration_experiment(absent_path, "F0")
    assert resolved_default["classes"] == CLASSES
    assert isinstance(resolved_default["classes"], tuple)

    fruit_path = tmp_path / "fruit.json"
    fruit_path.write_text(
        json.dumps(_fruit_registration_payload(classes=list(FRUIT))),
        encoding="utf-8",
    )
    resolved_fruit = _resolve_registration_experiment(fruit_path, "F0")
    assert resolved_fruit["classes"] == FRUIT
    assert isinstance(resolved_fruit["classes"], tuple)

    invalid_cases: list[Any] = [
        ["fruit_healthy", "fruit_mold", "fruit_sunburn"],
        ["fruit_healthy", "not_tomato_fruit"],
        ["fruit_healthy", "fruit_healthy", "not_tomato_fruit"],
        "fruit_healthy",
        ["Fruit_Healthy", "fruit_mold", "not_tomato_fruit"],
    ]
    for idx, bad_classes in enumerate(invalid_cases):
        bad_path = tmp_path / f"bad_{idx}.json"
        bad_path.write_text(
            json.dumps(_fruit_registration_payload(classes=bad_classes)),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            _resolve_registration_experiment(bad_path, "F0")


def test_resume_rejects_different_classes(tmp_path: Path) -> None:
    manifest_csv, data_dir = _write_fruit_manifest(tmp_path)
    out_dir = tmp_path / "out"
    config: dict[str, Any] = {
        "architecture": "resnet50",
        "use_gru_head": False,
        "model_version": "fruit-resume-test-v1",
        "size": 64,
        "epochs": 2,
        "cooldown_epochs": 1,
        "samples": 8,
        "batch_size": 4,
        "workers": 0,
        "seed": 42,
        "ema_start_epoch": 1,
        "artifact_kind": "fixture",
        "device_name": "cpu",
    }
    paused = train_cnn_gru(
        manifest_csv,
        data_dir,
        out_dir,
        **config,
        classes=FRUIT,
        stop_after_epoch=1,
    )
    assert paused["status"] == "paused"
    assert (out_dir / "last.pt").is_file()

    # Reordered tuple keeps all manifest class_ids valid, isolating the checkpoint classes check.
    reordered_fruit = (
        "fruit_mold",
        "fruit_healthy",
        "fruit_sunburn",
        "not_tomato_fruit",
    )
    with pytest.raises(ValueError, match="configuration differs|classes"):
        train_cnn_gru(
            manifest_csv,
            data_dir,
            out_dir,
            **config,
            classes=reordered_fruit,
        )


def test_cli_verify_hashes_and_weight_decay_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg_payload = _fruit_registration_payload(classes=list(CLASSES))
    reg_payload["target_coverage"] = 0.1
    reg_payload["experiments"]["F0"]["weight_decay"] = 0.03
    reg_path = tmp_path / "registration.json"
    reg_path.write_text(json.dumps(reg_payload), encoding="utf-8")
    resolved = _resolve_registration_experiment(reg_path, "F0")
    assert resolved["weight_decay"] == pytest.approx(0.03)

    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=CLASSES, train_per_class=1, val_per_class=1
    )
    for extra_args, out_name in (
        (
            [
                "--architecture",
                "resnet50",
                "--no-gru-head",
                "--size",
                "64",
                "--epochs",
                "1",
                "--samples",
                "4",
                "--batch-size",
                "2",
                "--target-coverage",
                "0.1",
            ],
            "direct_ok",
        ),
        (["--registration", str(reg_path), "--experiment", "F0"], "reg_ok"),
    ):
        out_dir = tmp_path / out_name
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "ai.cnn_gru_train",
                "--manifest",
                str(manifest_csv),
                "--data",
                str(data_dir),
                "--output",
                str(out_dir),
                "--workers",
                "0",
                "--verify-hashes",
                *extra_args,
            ],
        )
        train_main()
        assert (out_dir / "model/leaf-classifier.json").is_file()

    # Tamper one image byte: --verify-hashes fails closed, while default False stays backward-compatible.
    first_img = data_dir / "imgs/train_0_0.png"
    first_img.write_bytes(first_img.read_bytes() + b"\x00")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai.cnn_gru_train",
            "--manifest",
            str(manifest_csv),
            "--data",
            str(data_dir),
            "--output",
            str(tmp_path / "default_no_verify"),
            "--registration",
            str(reg_path),
            "--experiment",
            "F0",
            "--workers",
            "0",
        ],
    )
    train_main()
    assert (tmp_path / "default_no_verify/model/leaf-classifier.json").is_file()

    for extra_args, out_name in (
        (["--architecture", "resnet50", "--no-gru-head"], "direct_tampered"),
        (["--registration", str(reg_path), "--experiment", "F0"], "reg_tampered"),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "ai.cnn_gru_train",
                "--manifest",
                str(manifest_csv),
                "--data",
                str(data_dir),
                "--output",
                str(tmp_path / out_name),
                "--workers",
                "0",
                "--verify-hashes",
                *extra_args,
            ],
        )
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            train_main()


def test_water_filling_max_class_ratio_and_max_source_share_invariants() -> None:
    rows: list[dict[str, str]] = []
    # Class bacterial_spot has plantcity (400 field) + bapari (50 field) + fieldplant (50 field)
    for i in range(400):
        rows.append(
            {
                "class_id": "bacterial_spot",
                "domain": "field",
                "source": "plantcity",
                "group": f"pc:{i}",
            }
        )
    for src in ("bapari", "fieldplant"):
        for i in range(50):
            rows.append(
                {
                    "class_id": "bacterial_spot",
                    "domain": "field",
                    "source": src,
                    "group": f"{src}:{i}",
                }
            )
    # Class spider_mites mirrors real v3 counts scaled 0.25x: WUR greenhouse (130) + PV controlled (110) + outdoor field (2)
    for i in range(130):
        rows.append(
            {
                "class_id": "spider_mites",
                "domain": "greenhouse",
                "source": "wur_spidermite_v1",
                "group": f"w:{i}",
            }
        )
    for i in range(110):
        rows.append(
            {
                "class_id": "spider_mites",
                "domain": "controlled",
                "source": "plantvillage",
                "group": f"pv:{i}",
            }
        )
    for i in range(2):
        rows.append(
            {
                "class_id": "spider_mites",
                "domain": "field",
                "source": "inat_wikimedia",
                "group": f"in:{i}",
            }
        )
    # Remaining 7 classes with balanced field/negative rows
    for cls_name in CLASSES:
        if cls_name in ("bacterial_spot", "spider_mites"):
            continue
        dom = "negative" if cls_name == "not_tomato_leaf" else "field"
        n = 100 if cls_name == "yellow_leaf_curl" else 400
        for i in range(n):
            rows.append(
                {
                    "class_id": cls_name,
                    "domain": dom,
                    "source": f"src_{cls_name}",
                    "group": f"{cls_name}:{i}",
                }
            )

    caps = {
        "field": 1.60,
        "greenhouse": 0.55,
        "other": 1.50,
        "controlled": 0.85,
        "negative": 1.05,
    }
    samples = 1800
    weights, deltas = cnn_bigru_weights_strict(
        rows,
        samples=samples,
        caps=caps,
        max_class_ratio=1.10,
        max_source_share=0.50,
    )
    assert sum(weights) == pytest.approx(samples, rel=1e-9, abs=1e-9)
    # No class exceeds 1.10 * base (220.0)
    by_cls: defaultdict[str, float] = defaultdict(float)
    by_bs_src: defaultdict[str, float] = defaultdict(float)
    sm_greenhouse = 0.0
    for r, w in zip(rows, weights, strict=True):
        by_cls[r["class_id"]] += w
        if r["class_id"] == "bacterial_spot" and r["domain"] == "field":
            by_bs_src[r["source"]] += w
        if r["class_id"] == "spider_mites" and r["domain"] == "greenhouse":
            sm_greenhouse += w
    assert max(by_cls.values()) <= 1.10 * (samples / len(CLASSES)) + 1e-6
    # plantcity is capped at <= 50% of bacterial_spot field draws instead of monopolizing
    assert by_bs_src["plantcity"] / sum(by_bs_src.values()) <= 0.50 + 1e-6
    # WUR greenhouse share stays within <= 45% of spider_mites draws (09 §5.1)
    assert 0 < sm_greenhouse / by_cls["spider_mites"] <= 0.45 + 1e-6
    # Deltas match exact log(K * p_train)
    for i, c in enumerate(CLASSES):
        assert deltas[i] == pytest.approx(
            math.log(len(CLASSES) * (by_cls[c] / samples)), rel=1e-9
        )

    # Edge case: tight max_class_ratio + tiny secondary source still preserves exact sum(weights) == samples
    tight_rows: list[dict[str, str]] = []
    for i in range(200):
        tight_rows.append(
            {
                "class_id": "bacterial_spot",
                "domain": "field",
                "source": "plantcity",
                "group": f"pc:{i}",
            }
        )
    for i in range(3):
        tight_rows.append(
            {
                "class_id": "bacterial_spot",
                "domain": "field",
                "source": "imtiaz",
                "group": f"im:{i}",
            }
        )
    for i in range(100):
        tight_rows.append(
            {
                "class_id": "bacterial_spot",
                "domain": "controlled",
                "source": "pv",
                "group": f"pv:{i}",
            }
        )
    for cls_name in CLASSES:
        if cls_name == "bacterial_spot":
            continue
        dom = "negative" if cls_name == "not_tomato_leaf" else "field"
        n = 5 if cls_name in ("spider_mites", "yellow_leaf_curl", "leaf_mold") else 150
        for i in range(n):
            tight_rows.append(
                {
                    "class_id": cls_name,
                    "domain": dom,
                    "source": f"only_{cls_name}",
                    "group": f"{cls_name}:{i}",
                }
            )
    tight_w, tight_d = cnn_bigru_weights_strict(
        tight_rows,
        samples=900,
        caps=caps,
        max_class_ratio=1.10,
        max_source_share=0.50,
    )
    assert sum(tight_w) == pytest.approx(900.0, rel=1e-9, abs=1e-9)
    tight_cls: defaultdict[str, float] = defaultdict(float)
    for r, w in zip(tight_rows, tight_w, strict=True):
        tight_cls[r["class_id"]] += w
    for i, c in enumerate(CLASSES):
        assert tight_d[i] == pytest.approx(
            math.log(len(CLASSES) * (tight_cls[c] / 900.0)), rel=1e-9
        )


def test_prior_matched_ce_hard_pair_penalty() -> None:
    logits = torch.tensor([[0.1, 2.5, 0.2], [0.2, 0.1, 2.4]], dtype=torch.float32)
    target = torch.tensor([0, 2], dtype=torch.long)
    offset = torch.zeros(3, dtype=torch.float32)
    base = prior_matched_ce_loss(logits, target, offset, label_smoothing=0.02)
    same = prior_matched_ce_loss(
        logits,
        target,
        offset,
        label_smoothing=0.02,
        hard_pairs=[(0, 1)],
        hard_pair_weight=0.0,
    )
    assert torch.allclose(base, same)
    penalized = prior_matched_ce_loss(
        logits,
        target,
        offset,
        label_smoothing=0.02,
        hard_pairs=[(0, 1)],
        hard_pair_weight=0.08,
    )
    assert float(penalized) > float(base)
    assert torch.isfinite(penalized)
    # Pair with no matching targets in batch leaves loss finite and equal to base
    unmatched = prior_matched_ce_loss(
        logits,
        target,
        offset,
        label_smoothing=0.02,
        hard_pairs=[(1, 2)],
        hard_pair_weight=0.08,
    )
    assert torch.allclose(base, unmatched)


def test_val_select_v3_metrics_and_guardrail_support_floor() -> None:
    # 30 nonlab BS (20 TP, 10 FN), 30 nonlab healthy (27 TP, 2 BS FP, 1 EB FP -> nonlab BS prec=20/22=0.909, rec=0.667, f1=0.769), 20 neg (19 TP)
    rows: list[dict[str, str]] = []
    preds: list[str] = []
    for i in range(30):
        rows.append(
            {
                "class_id": "bacterial_spot",
                "domain": "field",
                "source": "bapari" if i < 20 else "fieldplant",
            }
        )
        preds.append("bacterial_spot" if i < 20 else "septoria_leaf_spot")
    for i in range(30):
        rows.append({"class_id": "healthy", "domain": "field", "source": "bapari"})
        preds.append(
            "healthy" if i < 27 else "bacterial_spot" if i < 29 else "early_blight"
        )
    for i in range(20):
        rows.append(
            {
                "class_id": "not_tomato_leaf",
                "domain": "soil_capture",
                "source": "soilclass",
            }
        )
        preds.append("not_tomato_leaf" if i < 19 else "bacterial_spot")
    m = _compute_val_select_metrics(
        rows, preds, s_select_version="v3", min_class_support=10
    )
    assert m["support_nonlab_bs"] == 30
    assert m["precision_nonlab_bs"] == pytest.approx(20 / 22)
    assert m["recall_nonlab_bs"] == pytest.approx(20 / 30)
    assert m["f1_nonlab_bs"] == pytest.approx(40 / 52)
    expected_s = (
        0.45 * m["nonlab_class_macro_f1"]
        + 0.30 * m["source_macro_f1_nonlab"]
        + 0.15 * m["tomato_macro_f1"]
        + 0.10 * m["recall_negative"]
    )
    assert m["s_select"] == pytest.approx(expected_s)
    v3_guard = {
        "min_healthy_nonlab_recall": 0.82,
        "min_negative_recall": 0.92,
        "min_bs_nonlab_f1": 0.55,
    }
    assert selection_key(m, guardrail_thresholds=v3_guard, min_bs_support=25)[0] is True
    # Fail-closed when support_nonlab_bs < min_bs_support
    assert (
        selection_key(
            {**m, "support_nonlab_bs": 7},
            guardrail_thresholds=v3_guard,
            min_bs_support=25,
        )[0]
        is False
    )
    # Model predicting zero BS fails f1_nonlab_bs guardrail even if precision were stubbed
    assert (
        selection_key(
            {
                **m,
                "f1_nonlab_bs": 0.0,
                "precision_nonlab_bs": 1.0,
                "recall_nonlab_bs": 0.0,
            },
            guardrail_thresholds=v3_guard,
            min_bs_support=25,
        )[0]
        is False
    )
    with pytest.raises(ValueError, match="Unknown guardrail_thresholds"):
        selection_key(m, guardrail_thresholds={"unknown_metric": 0.5})


def _make_tiny_v3_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    data_root = tmp_path / "v3_data"
    data_root.mkdir(parents=True, exist_ok=True)
    bg_dir = data_root / "bg_pool"
    bg_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (110, 85, 60)).save(bg_dir / "soil_0.jpg")
    Image.new("RGB", (64, 64), (95, 75, 50)).save(bg_dir / "soil_1.jpg")

    rows: list[dict[str, str]] = []
    for split, n_per_class in (("train", 2), ("val_select", 1), ("val_calib", 2)):
        for c_idx, c_name in enumerate(CLASSES):
            is_neg = c_name == "not_tomato_leaf"
            for k in range(n_per_class):
                rel = f"imgs/{split}_{c_idx}_{k}.png"
                img_path = data_root / rel
                img_path.parent.mkdir(parents=True, exist_ok=True)
                color = (
                    (20, 20, 220)
                    if is_neg
                    else ((c_idx * 28 + 10) % 255, 130, (k * 40 + 30) % 255)
                )
                Image.new("RGB", (48, 48), color).save(img_path)
                if is_neg:
                    dom, src = "soil_capture", "soilclass"
                elif k % 2 == 0:
                    dom, src = "field", "bapari"
                else:
                    dom, src = "controlled", "plantvillage"
                rows.append(
                    {
                        "path": rel,
                        "class_id": c_name,
                        "group": f"{split}:{c_idx}:{k}",
                        "sha256": hashlib.sha256(img_path.read_bytes()).hexdigest(),
                        "source": src,
                        "domain": dom,
                        "split": split,
                    }
                )
    manifest_csv = data_root / "train-val-calib-v3.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return manifest_csv, data_root, bg_dir


def test_v3_field_transform_and_bg_compositing_bounds(tmp_path: Path) -> None:
    bg = tmp_path / "soil.jpg"
    Image.new("RGB", (128, 128), (110, 85, 60)).save(bg)
    # Isolate bg compositing deterministically (rrc_prob=0, no blur/jpeg/shadow/gamma) to assert corner pixel replacement
    tf_main = _CnnGruTrainTransform(
        96,
        IMAGENET_MEAN,
        IMAGENET_STD,
        cooldown=False,
        aug_profile="v3_field",
        rrc_prob=0.0,
        bg_pool_paths=[bg],
        bg_composite_prob=1.0,
        gamma_range=(1.0, 1.0),
        shadow_prob=0.0,
        blur_prob=0.0,
        jpeg_prob=0.0,
    )
    tf_cool = _CnnGruTrainTransform(
        96,
        IMAGENET_MEAN,
        IMAGENET_STD,
        cooldown=True,
        aug_profile="v3_field",
        rrc_prob=0.0,
        bg_pool_paths=[bg],
        bg_composite_prob=1.0,
        gamma_range=(1.0, 1.0),
        shadow_prob=0.0,
        blur_prob=0.0,
        jpeg_prob=0.0,
    )
    # Leaf centered on uniform bright grey studio background (controlled)
    leaf = Image.new("RGB", (128, 128), (220, 220, 220))
    for y in range(36, 92):
        for x in range(36, 92):
            leaf.putpixel((x, y), (40, 140, 45))
    torch.manual_seed(0)
    t_main = tf_main(leaf, is_controlled=True)
    torch.manual_seed(0)
    t_cool = tf_cool(leaf, is_controlled=True)
    assert t_main.shape == (3, 96, 96) and torch.isfinite(t_main).all()
    assert t_cool.shape == (3, 96, 96) and torch.isfinite(t_cool).all()
    # Background compositing darkens bright studio border in main mode, but stays disabled in cooldown
    assert float(t_main[:, :8, :8].mean()) < float(t_cool[:, :8, :8].mean()) - 0.3
    with pytest.raises(ValueError, match="rrc_scale"):
        _CnnGruTrainTransform(
            96,
            IMAGENET_MEAN,
            IMAGENET_STD,
            aug_profile="v3_field",
            rrc_scale=(0.08, 1.0),
        )


def test_calibrate_and_export_nonlab_weighted_and_curve(tmp_path: Path) -> None:
    model = build_cnn_gru_model("convnext_tiny", 9, hidden_dim=16, proj_dim=32)
    # 20 easy controlled rows (high confidence) + 8 harder field/web rows + 4 negatives
    logits = np.zeros((32, 9), dtype=np.float64)
    targets = np.zeros(32, dtype=np.int64)
    domains = ["controlled"] * 20 + ["field"] * 4 + ["web"] * 4 + ["soil_capture"] * 4
    sources = ["plantvillage"] * 20 + ["bapari"] * 4 + ["plantdoc"] * 4 + ["soilclass"] * 4
    logits[:20, 0] = 6.0  # super-confident controlled
    logits[20:28, 0] = [1.8, 1.6, 1.4, 1.2, 1.0, 0.9, 0.8, 0.7]
    targets[20:28] = [0, 0, 0, 1, 0, 1, 0, 1]  # harder OOD errors
    logits[28:, 8] = 5.0
    targets[28:] = 8

    summary_v2 = calibrate_and_export(
        model,
        logits,
        targets,
        tmp_path / "v2",
        model_version="v2-test",
        eval_size=64,
        target_coverage=0.75,
        artifact_kind="fixture",
    )
    summary_v3 = calibrate_and_export(
        model,
        logits,
        targets,
        tmp_path / "v3",
        model_version="v3-test",
        eval_size=64,
        target_coverage=0.75,
        artifact_kind="fixture",
        val_calib_domains=domains,
        val_calib_sources=sources,
        calib_domain_weights={"nonlab": 0.85, "controlled": 0.15},
        threshold_scope="nonlab_in_domain",
    )
    assert summary_v3["temperature"] > summary_v2["temperature"]
    assert summary_v3["threshold"] < summary_v2["threshold"]
    assert len(summary_v3["risk_coverage_curve"]) == 7
    validate_cnn_gru_export(tmp_path / "v3/model")

    # Edge cases: mismatched domains length & empty nonlab slice fail closed
    with pytest.raises(ValueError, match="val_calib_domains"):
        calibrate_and_export(
            model,
            logits,
            targets,
            tmp_path / "bad_len",
            model_version="v3-bad",
            eval_size=64,
            target_coverage=0.75,
            artifact_kind="fixture",
            val_calib_domains=domains[:-1],
            threshold_scope="nonlab_in_domain",
        )
    with pytest.raises(ValueError, match="empty"):
        calibrate_and_export(
            model,
            logits,
            targets,
            tmp_path / "empty_nonlab",
            model_version="v3-empty",
            eval_size=64,
            target_coverage=0.75,
            artifact_kind="fixture",
            val_calib_domains=["controlled"] * 28 + ["soil_capture"] * 4,
            threshold_scope="nonlab_in_domain",
        )


def test_train_cnn_gru_v3_warm_start_and_cooldown_mixstyle_toggle(
    tmp_path: Path,
) -> None:
    # Build tiny synthetic 9-class manifest + images, train 1-epoch fixture -> use its model.safetensors as init_checkpoint
    manifest_csv, data_root, bg_dir = _make_tiny_v3_dataset(tmp_path)
    seed_out = tmp_path / "seed_run"
    train_cnn_gru(
        manifest_csv,
        data_root,
        seed_out,
        architecture="convnext_tiny",
        hidden_dim=16,
        proj_dim=32,
        model_version="seed-v2",
        size=64,
        epochs=1,
        cooldown_epochs=0,
        samples=18,
        batch_size=6,
        target_coverage=0.5,
        artifact_kind="fixture",
        device_name="cpu",
    )
    init_ckpt = seed_out / "model/model.safetensors"

    # Mutual exclusion: init_checkpoint cannot combine with pretrained_url
    with pytest.raises(ValueError, match="init_checkpoint"):
        train_cnn_gru(
            manifest_csv,
            data_root,
            tmp_path / "conflict",
            architecture="convnext_tiny",
            hidden_dim=16,
            proj_dim=32,
            model_version="conflict-v3",
            init_checkpoint=init_ckpt,
            pretrained_url="https://example.com/convnext.pth",
            size=64,
            epochs=1,
            samples=18,
            batch_size=6,
            artifact_kind="fixture",
            device_name="cpu",
        )

    warm_out = tmp_path / "warm_v3"
    res = train_cnn_gru(
        manifest_csv,
        data_root,
        warm_out,
        architecture="convnext_tiny",
        hidden_dim=16,
        proj_dim=32,
        model_version="warm-v3",
        init_checkpoint=init_ckpt,
        mixstyle=True,
        mixstyle_cross_domain=True,
        aug_profile="v3_field",
        bg_pool_dir=bg_dir,
        cutmix_prob=0.2,
        stage1_epochs=1,
        epochs=2,
        cooldown_epochs=1,
        cooldown_label_smoothing=0.01,
        samples=18,
        batch_size=6,
        target_coverage=0.5,
        artifact_kind="fixture",
        device_name="cpu",
        s_select_version="v3",
        hard_pairs=[("late_blight", "early_blight"), ("bacterial_spot", "septoria_leaf_spot")],
        hard_pair_weight=0.08,
        calib_domain_weights={"nonlab": 0.85, "controlled": 0.15},
        threshold_scope="nonlab_in_domain",
    )
    assert res["status"] == "completed"
    assert res["history"][0]["cooldown"] is False
    assert res["history"][0]["mixstyle_enabled"] is True
    assert res["history"][-1]["cooldown"] is True
    assert res["history"][-1]["mixstyle_enabled"] is False
    validate_cnn_gru_export(warm_out / "model")

    # Registration v3 resolution supports pretrained_source="init_checkpoint", relpaths, and CLI overrides
    reg_v3 = tmp_path / "registration-v3.json"
    reg_v3.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_id": "g2-leaf-v3-test",
                "target_coverage": 0.75,
                "experiments": {
                    "G2_v3_A_cont": {
                        "name": "convnext_tiny_cont",
                        "architecture": "convnext_tiny",
                        "use_gru_head": True,
                        "pretrained_source": "init_checkpoint",
                        "init_checkpoint_relpath": "seed_ckpt.safetensors",
                        "bg_pool_relpath": "bg_pool",
                        "backbone_lrs": {"stage4": 2e-5, "stage3": 8e-6, "stage2": 3e-6},
                        "freeze_bn_eval": False,
                        "mixstyle": True,
                        "mixstyle_cross_domain": True,
                        "input_size": 64,
                        "epochs": 2,
                        "stage1_epochs": 1,
                        "cooldown_epochs": 1,
                        "samples_per_epoch": 18,
                        "batch_size": 6,
                        "head_peak_lr": 1.5e-4,
                        "head_main_lr": 1.0e-4,
                        "label_smoothing": 0.02,
                        "cooldown_label_smoothing": 0.01,
                        "ema_start_epoch": 1,
                        "ema_max_decay": 0.992,
                        "aug_profile": "v3_field",
                        "cutmix_prob": 0.2,
                        "sampler_caps": {
                            "field": 1.60,
                            "greenhouse": 0.55,
                            "other": 1.50,
                            "controlled": 0.85,
                            "negative": 1.05,
                        },
                        "max_class_ratio": 1.10,
                        "max_source_share": 0.50,
                        "hard_pairs": [["bacterial_spot", "septoria_leaf_spot"]],
                        "hard_pair_weight": 0.08,
                        "s_select_version": "v3",
                        "guardrail_thresholds": {
                            "min_healthy_nonlab_recall": 0.82,
                            "min_negative_recall": 0.92,
                            "min_bs_nonlab_f1": 0.55,
                        },
                        "min_bs_support": 25,
                        "calib_domain_weights": {"nonlab": 0.85, "controlled": 0.15},
                        "threshold_scope": "nonlab_in_domain",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    resolved_rel = _resolve_registration_experiment(
        reg_v3, "G2_v3_A_cont", data_root=data_root
    )
    assert resolved_rel["pretrained_weights"] is None
    assert resolved_rel["pretrained_url"] is None
    assert resolved_rel["init_checkpoint"] == data_root / "seed_ckpt.safetensors"
    assert resolved_rel["bg_pool_dir"] == bg_dir
    assert resolved_rel["hard_pairs"] == (("bacterial_spot", "septoria_leaf_spot"),)
    resolved_override = _resolve_registration_experiment(
        reg_v3,
        "G2_v3_A_cont",
        data_root=data_root,
        init_checkpoint=init_ckpt,
        bg_pool_dir=tmp_path,
    )
    assert resolved_override["init_checkpoint"] == init_ckpt
    assert resolved_override["bg_pool_dir"] == tmp_path


def test_water_filling_max_domain_shares_caps_greenhouse_real_share() -> None:
    rows: list[dict[str, str]] = []
    # Exact v3 spider_mites bottleneck: 517 WUR greenhouse + 381 PV controlled + 2 outdoor field
    for i in range(517):
        rows.append(
            {
                "class_id": "spider_mites",
                "domain": "greenhouse",
                "source": "wur_spidermite_v1",
                "group": f"wur:{i}",
            }
        )
    for i in range(381):
        rows.append(
            {
                "class_id": "spider_mites",
                "domain": "controlled",
                "source": "plantvillage",
                "group": f"pv:{i}",
            }
        )
    for i in range(2):
        rows.append(
            {
                "class_id": "spider_mites",
                "domain": "field",
                "source": "inat_wikimedia",
                "group": f"in:{i}",
            }
        )
    for cls_name in CLASSES:
        if cls_name == "spider_mites":
            continue
        dom = "negative" if cls_name == "not_tomato_leaf" else "field"
        for i in range(900):
            rows.append(
                {
                    "class_id": cls_name,
                    "domain": dom,
                    "source": f"src_{cls_name}",
                    "group": f"{cls_name}:{i}",
                }
            )

    caps = {
        "field": 1.60,
        "greenhouse": 0.55,
        "other": 1.50,
        "controlled": 0.85,
        "negative": 1.05,
    }
    samples = 7200
    # Without max_domain_shares, greenhouse exceeds 45% (284.35 / 611.40 = 46.51%)
    uncapped_w, _ = cnn_bigru_weights_strict(
        rows, samples=samples, caps=caps, max_class_ratio=1.10, max_source_share=0.50
    )
    uncapped_sm_gh = sum(
        w
        for r, w in zip(rows, uncapped_w, strict=True)
        if r["class_id"] == "spider_mites" and r["domain"] == "greenhouse"
    )
    uncapped_sm_tot = sum(
        w
        for r, w in zip(rows, uncapped_w, strict=True)
        if r["class_id"] == "spider_mites"
    )
    assert uncapped_sm_gh / uncapped_sm_tot > 0.45

    weights, deltas = cnn_bigru_weights_strict(
        rows,
        samples=samples,
        caps=caps,
        max_class_ratio=1.10,
        max_source_share=0.50,
        max_domain_shares={"greenhouse": 0.43},
    )
    assert sum(weights) == pytest.approx(samples, rel=1e-9, abs=1e-9)
    by_cls: defaultdict[str, float] = defaultdict(float)
    sm_gh = 0.0
    for r, w in zip(rows, weights, strict=True):
        by_cls[r["class_id"]] += w
        if r["class_id"] == "spider_mites" and r["domain"] == "greenhouse":
            sm_gh += w
        dom = "negative" if r["class_id"] == "not_tomato_leaf" else r["domain"]
        assert 0.0 <= w <= caps[dom] + 1e-12
    assert sm_gh / by_cls["spider_mites"] == pytest.approx(0.43, abs=1e-9)
    for i, c in enumerate(CLASSES):
        assert deltas[i] == pytest.approx(
            math.log(len(CLASSES) * (by_cls[c] / samples)), rel=1e-9
        )

    # Single-domain greenhouse class is NOT zeroed out; lockstep share sum == 1.0 preserves total
    lock_rows = [
        {"class_id": "bacterial_spot", "domain": "greenhouse", "source": "s1", "group": f"bs:{i}"}
        for i in range(40)
    ] + [
        {"class_id": "early_blight", "domain": "greenhouse", "source": "s2", "group": f"ebg:{i}"}
        for i in range(60)
    ] + [
        {"class_id": "early_blight", "domain": "controlled", "source": "s3", "group": f"ebc:{i}"}
        for i in range(60)
    ] + [
        {"class_id": "not_tomato_leaf", "domain": "negative", "source": "neg", "group": f"n:{i}"}
        for i in range(40)
    ]
    lock_classes = ("bacterial_spot", "early_blight", "not_tomato_leaf")
    lock_w, _ = cnn_bigru_weights_strict(
        lock_rows,
        samples=100,
        caps=caps,
        max_domain_shares={"greenhouse": 0.40, "controlled": 0.60},
        classes=lock_classes,
    )
    assert sum(lock_w) == pytest.approx(100.0, rel=1e-9, abs=1e-9)
    bs_tot = sum(w for r, w in zip(lock_rows, lock_w, strict=True) if r["class_id"] == "bacterial_spot")
    eb_gh = sum(
        w
        for r, w in zip(lock_rows, lock_w, strict=True)
        if r["class_id"] == "early_blight" and r["domain"] == "greenhouse"
    )
    eb_tot = sum(w for r, w in zip(lock_rows, lock_w, strict=True) if r["class_id"] == "early_blight")
    assert bs_tot > 0.0
    assert eb_gh / eb_tot <= 0.40 + 1e-9

    with pytest.raises(ValueError, match="unsupported domain"):
        cnn_bigru_weights_strict(rows, samples=100, max_domain_shares={"negative": 0.5})
    with pytest.raises(ValueError, match="sum < 1.0"):
        cnn_bigru_weights_strict(
            lock_rows,
            samples=60,
            caps=caps,
            max_domain_shares={"greenhouse": 0.40, "controlled": 0.50},
            classes=lock_classes,
        )


def test_download_pretrained_url_verifies_sha256_on_download_and_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"convnext-tiny-pinned-bytes"
    good_sha = hashlib.sha256(payload).hexdigest()
    bad_sha = "0" * 64
    calls: list[str] = []

    def fake_download(url: str, dst: str, progress: bool = True) -> None:
        calls.append(url)
        Path(dst).write_bytes(payload)

    monkeypatch.setattr(torch.hub, "download_url_to_file", fake_download)
    cache = tmp_path / "cache"
    url = "https://example.com/weights/convnext_tiny_22k_1k_384.pth"

    # Mismatch on fresh download fails closed and leaves neither target nor .pending behind
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _download_pretrained_url(url, cache, expected_sha256=bad_sha)
    assert not (cache / "convnext_tiny_22k_1k_384.pth").exists()
    assert not (cache / "convnext_tiny_22k_1k_384.pth.pending").exists()

    # Matching digest succeeds and populates cache
    out = _download_pretrained_url(url, cache, expected_sha256=good_sha.upper())
    assert out == cache / "convnext_tiny_22k_1k_384.pth"
    assert len(calls) == 2

    # Cache hit verifies digest without re-downloading
    out2 = _download_pretrained_url(url, cache, expected_sha256=good_sha)
    assert out2 == out
    assert len(calls) == 2

    # Corrupted cache hit fails closed
    out.write_bytes(payload + b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _download_pretrained_url(url, cache, expected_sha256=good_sha)

    with pytest.raises(ValueError, match="64-char hex"):
        _download_pretrained_url(url, cache, expected_sha256="not-a-sha")

    # Registration resolves pretrained_sha256 & max_domain_shares cleanly
    reg_payload = _fruit_registration_payload(classes=list(CLASSES))
    reg_payload["experiments"]["F0"].update(
        {
            "pretrained_source": "convnext_tiny_22k_1k_384",
            "pretrained_url": url,
            "pretrained_sha256": good_sha,
            "max_domain_shares": {"greenhouse": 0.43},
        }
    )
    reg_path = tmp_path / "reg_pin.json"
    reg_path.write_text(json.dumps(reg_payload), encoding="utf-8")
    resolved = _resolve_registration_experiment(reg_path, "F0")
    assert resolved["pretrained_sha256"] == good_sha
    assert resolved["max_domain_shares"] == {"greenhouse": 0.43}


def test_composite_background_scales_proportionally_and_guards_border_uniformity(
    tmp_path: Path,
) -> None:
    # Build 1600x1200 macro-patterned background (400x300 alternating dark/bright blocks)
    bg_arr = np.zeros((1200, 1600, 3), dtype=np.uint8)
    for gy in range(4):
        for gx in range(4):
            val = (25, 20, 15) if (gx + gy) % 2 == 0 else (180, 150, 110)
            bg_arr[gy * 300 : (gy + 1) * 300, gx * 400 : (gx + 1) * 400] = val
    bg_path = tmp_path / "macro_soil.jpg"
    Image.fromarray(bg_arr, mode="RGB").save(bg_path, quality=95)

    tf = _CnnGruTrainTransform(
        128,
        IMAGENET_MEAN,
        IMAGENET_STD,
        cooldown=False,
        aug_profile="v3_field",
        rrc_prob=0.0,
        bg_pool_paths=[bg_path],
        bg_composite_prob=1.0,
    )

    # 1) Uniform studio leaf -> proportionally downscales 1600x1200 bg so 128x128 crop spans multiple macro blocks
    uniform_leaf = Image.new("RGB", (128, 128), (235, 235, 235))
    for y in range(36, 92):
        for x in range(36, 92):
            uniform_leaf.putpixel((x, y), (40, 140, 45))
    torch.manual_seed(42)
    comp = tf._composite_background(uniform_leaf)
    comp_arr = np.asarray(comp, dtype=np.float32)
    top_strip = comp_arr[:20, :, 0]
    assert float(top_strip.max() - top_strip.min()) > 80.0

    # 2) Textured/noisy border (border_std > 28) -> skipped untouched
    rng = np.random.default_rng(7)
    noisy_arr = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
    noisy_arr[36:92, 36:92] = (40, 140, 45)
    noisy_img = Image.fromarray(noisy_arr, mode="RGB")
    assert tf._composite_background(noisy_img) is noisy_img

    # 3) Solid-color image (bg_fraction == 1.0 > 0.85) -> skipped untouched
    solid_img = Image.new("RGB", (128, 128), (100, 140, 80))
    assert tf._composite_background(solid_img) is solid_img


def test_calibration_json_emits_weighted_nonlab_per_source_and_neg_reject(
    tmp_path: Path,
) -> None:
    model = build_cnn_gru_model("convnext_tiny", 9, hidden_dim=16, proj_dim=32)
    logits = np.zeros((32, 9), dtype=np.float64)
    targets = np.zeros(32, dtype=np.int64)
    domains = ["controlled"] * 20 + ["field"] * 4 + ["web"] * 4 + ["soil_capture"] * 4
    sources = ["plantvillage"] * 20 + ["bapari"] * 4 + ["plantdoc"] * 4 + ["soilclass"] * 4
    logits[:20, 0] = 6.0
    logits[20:28, 0] = [1.8, 1.6, 1.4, 1.2, 1.0, 0.9, 0.8, 0.7]
    targets[20:28] = [0, 0, 0, 1, 0, 1, 0, 1]
    logits[28:, 8] = 5.0
    targets[28:] = 8

    v3_dir = tmp_path / "v3_diag"
    summary = calibrate_and_export(
        model,
        logits,
        targets,
        v3_dir,
        model_version="v3-diag",
        eval_size=64,
        target_coverage=0.75,
        artifact_kind="fixture",
        val_calib_domains=domains,
        val_calib_sources=sources,
        calib_domain_weights={"nonlab": 0.85, "controlled": 0.15},
        threshold_scope="nonlab_in_domain",
    )
    disk_cal = json.loads((v3_dir / "calibration.json").read_text(encoding="utf-8"))
    assert disk_cal["weighted_nonlab_coverage"] == pytest.approx(
        summary["weighted_nonlab_coverage"]
    )
    assert disk_cal["weighted_nonlab_coverage"] >= 0.75 - 1e-12
    # Equal source weight across bapari and plantdoc matches exact threshold denominator
    expected_w_cov = 0.5 * (
        disk_cal["per_source_coverage"]["bapari"]
        + disk_cal["per_source_coverage"]["plantdoc"]
    )
    assert disk_cal["weighted_nonlab_coverage"] == pytest.approx(expected_w_cov)
    assert set(disk_cal["per_source_coverage"]) == {
        "bapari",
        "plantdoc",
        "plantvillage",
    }
    assert disk_cal["per_source_coverage"]["plantvillage"] == pytest.approx(1.0)
    assert disk_cal["negative_rejection_rate_at_threshold"] == pytest.approx(
        disk_cal["negative_rejection_rate"]
    )
    assert 0.0 <= disk_cal["negative_rejection_rate_at_threshold"] <= 1.0

    # Legacy call without domains/sources still emits keys cleanly
    v2_dir = tmp_path / "v2_diag"
    v2_cal = calibrate_and_export(
        model,
        logits,
        targets,
        v2_dir,
        model_version="v2-diag",
        eval_size=64,
        target_coverage=0.75,
        artifact_kind="fixture",
    )
    assert v2_cal["weighted_nonlab_coverage"] is None
    assert v2_cal["per_source_coverage"] == {}
    assert v2_cal["negative_rejection_rate_at_threshold"] == pytest.approx(
        v2_cal["negative_rejection_rate"]
    )


def test_train_transforms_enforce_hue_ceiling_across_v2_and_v3() -> None:
    from torchvision import transforms as T

    for profile in ("v2", "v3_field"):
        for cooldown in (False, True):
            tf = _CnnGruTrainTransform(
                64,
                IMAGENET_MEAN,
                IMAGENET_STD,
                cooldown=cooldown,
                aug_profile=profile,
            )
            jitters: list[T.ColorJitter] = []
            if profile == "v2":
                for op in tf.pipeline.transforms:
                    if isinstance(op, T.RandomApply):
                        jitters.extend(
                            sub for sub in op.transforms if isinstance(sub, T.ColorJitter)
                        )
            else:
                jitters.extend(
                    sub
                    for sub in tf._color_jitter.transforms
                    if isinstance(sub, T.ColorJitter)
                )
            assert jitters, f"Expected ColorJitter in {profile} (cooldown={cooldown})"
            for jitter in jitters:
                assert jitter.hue is not None
                lo, hi = jitter.hue
                assert max(abs(float(lo)), abs(float(hi))) <= 0.025 + 1e-12


def test_cli_stop_after_epoch_stops_before_export_in_registration_and_direct_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=CLASSES, train_per_class=1, val_per_class=1
    )
    reg_payload = _fruit_registration_payload(classes=list(CLASSES))
    reg_payload["experiments"]["F0"].update(
        {
            "pretrained_source": "init_checkpoint",
            "epochs": 4,
            "stage1_epochs": 1,
            "cooldown_epochs": 1,
            "samples_per_epoch": 4,
            "batch_size": 2,
        }
    )
    reg_path = tmp_path / "reg_pilot.json"
    reg_path.write_text(json.dumps(reg_payload), encoding="utf-8")

    # 1) Registration branch: --stop-after-epoch 2 stops cleanly after stage1 + 1 unfrozen epoch without export
    reg_out = tmp_path / "pilot_reg"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai.cnn_gru_train",
            "--registration",
            str(reg_path),
            "--experiment",
            "F0",
            "--manifest",
            str(manifest_csv),
            "--data",
            str(data_dir),
            "--output",
            str(reg_out),
            "--workers",
            "0",
            "--stop-after-epoch",
            "2",
        ],
    )
    train_main()
    stdout = capsys.readouterr().out
    epoch_lines = [
        json.loads(line.split("CNN_GRU_EPOCH ", 1)[1])
        for line in stdout.splitlines()
        if line.startswith("CNN_GRU_EPOCH ")
    ]
    assert [entry["epoch"] for entry in epoch_lines] == [1, 2]
    assert [entry["stage1"] for entry in epoch_lines] == [True, False]
    assert all(entry["epoch_seconds"] >= 0.0 for entry in epoch_lines)
    assert "CNN_GRU_CALIBRATED" not in stdout
    assert (reg_out / "last.pt").is_file()
    history = json.loads((reg_out / "history.json").read_text(encoding="utf-8"))
    assert len(history) == 2
    assert [h["stage1"] for h in history] == [True, False]
    assert not (reg_out / "model").exists()
    assert not (reg_out / "calibration.json").exists()
    assert not (reg_out / "frozen-model.json").exists()
    assert not (reg_out / "frozen-models.json").exists()

    # 2) Direct CLI branch: --stop-after-epoch 1 stops cleanly before export
    direct_out = tmp_path / "pilot_direct"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai.cnn_gru_train",
            "--manifest",
            str(manifest_csv),
            "--data",
            str(data_dir),
            "--output",
            str(direct_out),
            "--architecture",
            "resnet50",
            "--no-gru-head",
            "--size",
            "64",
            "--epochs",
            "3",
            "--samples",
            "4",
            "--batch-size",
            "2",
            "--workers",
            "0",
            "--stop-after-epoch",
            "1",
        ],
    )
    train_main()
    assert (direct_out / "last.pt").is_file()
    assert len(json.loads((direct_out / "history.json").read_text(encoding="utf-8"))) == 1
    assert not (direct_out / "model").exists()
    assert not (direct_out / "frozen-model.json").exists()

    # 3) Non-positive --stop-after-epoch fails closed
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai.cnn_gru_train",
            "--registration",
            str(reg_path),
            "--experiment",
            "F0",
            "--manifest",
            str(manifest_csv),
            "--data",
            str(data_dir),
            "--output",
            str(tmp_path / "pilot_bad"),
            "--workers",
            "0",
            "--stop-after-epoch",
            "0",
        ],
    )
    with pytest.raises(ValueError, match="stop_after_epoch"):
        train_main()


def test_resolve_registration_model_version_bounded_and_short_preserved(
    tmp_path: Path,
) -> None:
    real_reg = (
        Path(__file__).resolve().parents[2]
        / "docs"
        / "progress"
        / "2026-11-29-g2-leaf-v3"
        / "registration-v3.json"
    )
    resolved_a = _resolve_registration_experiment(real_reg, "G2_v3_A_cont")
    resolved_b = _resolve_registration_experiment(real_reg, "G2_v3_B_recipe")
    assert resolved_a["model_version"] == "g2-leaf-v3-20261129-g2_v3_a_cont"
    assert resolved_b["model_version"] == "g2-leaf-v3-20261129-g2_v3_b_recipe"
    assert _name(resolved_a["model_version"]) and len(resolved_a["model_version"]) <= 64
    assert _name(resolved_b["model_version"]) and len(resolved_b["model_version"]) <= 64

    short_payload = _fruit_registration_payload()
    short_payload["run_id"] = "short"
    short_payload["experiments"]["F0"]["name"] = "tiny"
    short_path = tmp_path / "short_reg.json"
    short_path.write_text(json.dumps(short_payload), encoding="utf-8")
    resolved_short = _resolve_registration_experiment(short_path, "F0")
    assert resolved_short["model_version"] == "short-f0-tiny"


def test_train_cnn_gru_rejects_invalid_model_version_fail_fast(
    tmp_path: Path,
) -> None:
    manifest_csv, data_dir = _write_fruit_manifest(tmp_path)
    with pytest.raises(ValueError, match="invalid CNN-GRU model_version"):
        train_cnn_gru(
            manifest_csv,
            data_dir,
            tmp_path / "out_overlong",
            architecture="resnet50",
            use_gru_head=False,
            model_version="a" * 65,
            size=64,
            epochs=1,
            samples=4,
            batch_size=2,
            workers=0,
            device_name="cpu",
        )


def test_train_cnn_gru_resumes_from_legacy_overlength_model_version(
    tmp_path: Path,
) -> None:
    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=CLASSES, train_per_class=1, val_per_class=1
    )
    out_dir = tmp_path / "resume_out"
    short_ver = "g2-leaf-v3-20261129-g2_v3_a_cont"
    overlong_ver = f"{short_ver}-convnext_tiny_axial_bigru_v3_a_cont"
    assert len(overlong_ver) == 68 and not _name(overlong_ver)

    train_cnn_gru(
        manifest_csv,
        data_dir,
        out_dir,
        architecture="resnet50",
        use_gru_head=False,
        model_version=short_ver,
        size=64,
        epochs=2,
        stage1_epochs=1,
        cooldown_epochs=1,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        stop_after_epoch=1,
    )

    last_path = out_dir / "last.pt"
    ckpt = torch.load(last_path, map_location="cpu", weights_only=True)
    ckpt["run"]["model_version"] = overlong_ver
    torch.save(ckpt, last_path)

    resumed = train_cnn_gru(
        manifest_csv,
        data_dir,
        out_dir,
        architecture="resnet50",
        use_gru_head=False,
        model_version=short_ver,
        size=64,
        epochs=2,
        stage1_epochs=1,
        cooldown_epochs=1,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
    )
    assert resumed["status"] == "completed"
    assert validate_cnn_gru_export(out_dir / "model")["model_version"] == short_ver

    # Mismatched unrelated model_version or altered hyperparameters must still fail closed.
    ckpt_bad = torch.load(last_path, map_location="cpu", weights_only=True)
    ckpt_bad["run"]["model_version"] = f"other-prefix-{'x' * 60}"
    torch.save(ckpt_bad, last_path)
    with pytest.raises(ValueError, match="Checkpoint run configuration differs"):
        train_cnn_gru(
            manifest_csv,
            data_dir,
            out_dir,
            architecture="resnet50",
            use_gru_head=False,
            model_version=short_ver,
            size=64,
            epochs=2,
            stage1_epochs=1,
            cooldown_epochs=1,
            samples=4,
            batch_size=2,
            workers=0,
            device_name="cpu",
        )


def test_bg_composite_prob_registration_and_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _fruit_registration_payload()
    reg_default = tmp_path / "reg_default.json"
    reg_default.write_text(json.dumps(payload), encoding="utf-8")
    assert _resolve_registration_experiment(reg_default, "F0")["bg_composite_prob"] == 0.55

    payload_custom = _fruit_registration_payload()
    payload_custom["experiments"]["F0"]["bg_composite_prob"] = 0.35
    reg_custom = tmp_path / "reg_custom.json"
    reg_custom.write_text(json.dumps(payload_custom), encoding="utf-8")
    assert _resolve_registration_experiment(reg_custom, "F0")["bg_composite_prob"] == 0.35

    for bad_val in (True, -0.1, 1.1):
        payload_bad = _fruit_registration_payload()
        payload_bad["experiments"]["F0"]["bg_composite_prob"] = bad_val
        reg_bad = tmp_path / f"reg_bad_{bad_val}.json"
        reg_bad.write_text(json.dumps(payload_bad), encoding="utf-8")
        with pytest.raises(ValueError, match="bg_composite_prob"):
            _resolve_registration_experiment(reg_bad, "F0")

    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=FRUIT, train_per_class=1, val_per_class=1
    )
    with pytest.raises(ValueError, match="bg_composite_prob"):
        train_cnn_gru(
            manifest_csv,
            data_dir,
            tmp_path / "out_bad",
            architecture="resnet50",
            use_gru_head=False,
            size=64,
            epochs=1,
            samples=4,
            batch_size=2,
            workers=0,
            device_name="cpu",
            classes=FRUIT,
            bg_composite_prob=True,
        )

    seen_probs: list[float] = []

    class _SpyTransform(_CnnGruTrainTransform):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            seen_probs.append(float(kwargs["bg_composite_prob"]))
            super().__init__(*args, **kwargs)

    import ai.cnn_gru_train as train_mod

    monkeypatch.setattr(train_mod, "_CnnGruTrainTransform", _SpyTransform)
    out_custom = tmp_path / "out_custom"
    train_cnn_gru(
        manifest_csv,
        data_dir,
        out_custom,
        architecture="resnet50",
        use_gru_head=False,
        size=64,
        epochs=1,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        bg_composite_prob=0.25,
    )
    assert seen_probs == [0.25]
    ckpt_custom = torch.load(out_custom / "last.pt", map_location="cpu", weights_only=True)
    assert ckpt_custom["run"]["bg_composite_prob"] == 0.25

    out_default = tmp_path / "out_default"
    train_cnn_gru(
        manifest_csv,
        data_dir,
        out_default,
        architecture="resnet50",
        use_gru_head=False,
        size=64,
        epochs=1,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
    )
    ckpt_default = torch.load(out_default / "last.pt", map_location="cpu", weights_only=True)
    assert "bg_composite_prob" not in ckpt_default["run"]


def test_sampler_domain_shares_validation_and_allocation(tmp_path: Path) -> None:
    rows: list[dict[str, str]] = []
    for cls_name in CLASSES[:-1]:
        for dom in ("field", "greenhouse", "other", "controlled"):
            for i in range(10):
                rows.append({"class_id": cls_name, "domain": dom, "source": f"{dom}_{i}"})
    for i in range(20):
        rows.append({"class_id": CLASSES[-1], "domain": "other", "source": f"neg_{i}"})

    custom_shares = {
        "field": 0.45,
        "greenhouse": 0.25,
        "other": 0.15,
        "controlled": 0.15,
    }
    weights_custom, _ = cnn_bigru_weights_strict(
        rows, samples=180, domain_shares=custom_shares
    )
    weights_default, _ = cnn_bigru_weights_strict(rows, samples=180)
    assert abs(sum(weights_custom) - 180.0) <= 1e-9
    assert weights_custom != weights_default

    # Sum != 1.0 must fail closed
    with pytest.raises(ValueError, match="domain_shares"):
        cnn_bigru_weights_strict(
            rows,
            samples=180,
            domain_shares={
                "field": 0.50,
                "greenhouse": 0.25,
                "other": 0.20,
                "controlled": 0.15,
            },
        )
    # Omitting greenhouse when greenhouse IS present must fail
    with pytest.raises(ValueError, match="domain_shares"):
        cnn_bigru_weights_strict(
            rows,
            samples=180,
            domain_shares={"field": 0.50, "other": 0.25, "controlled": 0.25},
        )
    # Bool value must fail
    with pytest.raises(ValueError, match="domain_shares"):
        cnn_bigru_weights_strict(
            rows,
            samples=180,
            domain_shares={
                "field": True,
                "greenhouse": 0.0,
                "other": 0.0,
                "controlled": 0.0,
            },
        )
    # Unknown domain key must fail
    with pytest.raises(ValueError, match="domain_shares"):
        cnn_bigru_weights_strict(
            rows,
            samples=180,
            domain_shares={"field": 0.5, "negative": 0.5},
        )

    # Omitting greenhouse when NOT present succeeds if 3 keys sum to 1.0
    rows_no_gh = [r for r in rows if r["domain"] != "greenhouse"]
    weights_no_gh, _ = cnn_bigru_weights_strict(
        rows_no_gh,
        samples=180,
        domain_shares={"field": 0.60, "other": 0.20, "controlled": 0.20},
    )
    assert abs(sum(weights_no_gh) - 180.0) <= 1e-9

    # Registration wiring & run_config compatibility
    payload = _fruit_registration_payload()
    payload["experiments"]["F0"]["sampler_domain_shares"] = custom_shares
    reg_path = tmp_path / "reg_shares.json"
    reg_path.write_text(json.dumps(payload), encoding="utf-8")
    assert _resolve_registration_experiment(reg_path, "F0")["sampler_domain_shares"] == custom_shares

    payload_bool = _fruit_registration_payload()
    payload_bool["experiments"]["F0"]["sampler_domain_shares"] = {
        "field": True,
        "greenhouse": 0.25,
        "other": 0.15,
        "controlled": 0.15,
    }
    reg_bool = tmp_path / "reg_shares_bool.json"
    reg_bool.write_text(json.dumps(payload_bool), encoding="utf-8")
    with pytest.raises(ValueError, match="sampler_domain_shares"):
        _resolve_registration_experiment(reg_bool, "F0")


def test_select_cooldown_only_validation_pause_resume_and_select(
    tmp_path: Path,
) -> None:
    payload = _fruit_registration_payload()
    reg_default = tmp_path / "reg_cd_default.json"
    reg_default.write_text(json.dumps(payload), encoding="utf-8")
    assert _resolve_registration_experiment(reg_default, "F0")["select_cooldown_only"] is False

    payload_bad = _fruit_registration_payload()
    payload_bad["experiments"]["F0"]["select_cooldown_only"] = "yes"
    reg_bad = tmp_path / "reg_cd_bad.json"
    reg_bad.write_text(json.dumps(payload_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="select_cooldown_only"):
        _resolve_registration_experiment(reg_bad, "F0")

    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=FRUIT, train_per_class=1, val_per_class=1
    )
    for bad_epochs, bad_cd in ((3, 0), (3, 3), (2, 3)):
        with pytest.raises(
            ValueError, match="select_cooldown_only requires 0 < cooldown_epochs < epochs"
        ):
            train_cnn_gru(
                manifest_csv,
                data_dir,
                tmp_path / f"bad_{bad_epochs}_{bad_cd}",
                architecture="resnet50",
                use_gru_head=False,
                size=64,
                epochs=bad_epochs,
                cooldown_epochs=bad_cd,
                samples=4,
                batch_size=2,
                workers=0,
                device_name="cpu",
                classes=FRUIT,
                select_cooldown_only=True,
            )

    out_dir = tmp_path / "cd_resume_out"
    drive_dir = tmp_path / "cd_resume_drive"
    permissive_guardrails = {
        "min_healthy_nonlab_recall": 0.0,
        "min_negative_recall": 0.0,
        "min_bs_nonlab_precision": 0.0,
    }
    paused = train_cnn_gru(
        manifest_csv,
        data_dir,
        out_dir,
        drive_dir=drive_dir,
        architecture="resnet50",
        use_gru_head=False,
        size=64,
        epochs=4,
        stage1_epochs=1,
        cooldown_epochs=2,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        guardrail_thresholds=permissive_guardrails,
        select_cooldown_only=True,
        stop_after_epoch=2,
    )
    assert paused["status"] == "paused"
    assert paused["best_epoch"] == 0
    assert list(out_dir.glob("best-epoch-*.pt")) == []
    assert list(drive_dir.glob("best-epoch-*.pt")) == []
    assert (out_dir / "last.pt").is_file()
    assert (drive_dir / "last.pt").is_file()
    paused_ckpt = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=True)
    assert paused_ckpt["best_key"] is None
    assert paused_ckpt["run"]["select_cooldown_only"] is True

    completed = train_cnn_gru(
        manifest_csv,
        data_dir,
        out_dir,
        drive_dir=drive_dir,
        architecture="resnet50",
        use_gru_head=False,
        size=64,
        epochs=4,
        stage1_epochs=1,
        cooldown_epochs=2,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        guardrail_thresholds=permissive_guardrails,
        select_cooldown_only=True,
    )
    assert completed["status"] == "completed"
    assert completed["best_epoch"] in (3, 4)
    assert completed["guardrail_passed"] is True
    assert (out_dir / "model" / "model.safetensors").is_file()


def test_select_cooldown_only_hold_when_no_cooldown_guardrail_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=FRUIT, train_per_class=1, val_per_class=1
    )
    out_dir = tmp_path / "cd_hold_out"
    res = train_cnn_gru(
        manifest_csv,
        data_dir,
        out_dir,
        architecture="resnet50",
        use_gru_head=False,
        size=64,
        epochs=3,
        stage1_epochs=1,
        cooldown_epochs=1,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        guardrail_thresholds={
            "min_healthy_nonlab_recall": 1.0,
            "min_negative_recall": 0.0,
        },
        min_bs_support=999,
        select_cooldown_only=True,
    )
    stdout = capsys.readouterr().out
    assert "CNN_GRU_HOLD" in stdout
    assert res["status"] == "HOLD"
    assert res["hold_reason"] == "NO_COOLDOWN_GUARDRAIL_CHECKPOINT"
    assert res["best_epoch"] is None
    assert res["selected_variant"] is None
    assert res["best_key"] is None
    assert res["guardrail_passed"] is False
    assert res["calibration"] is None
    assert len(res["history"]) == 3
    hold_file = out_dir / "selection-hold.json"
    assert hold_file.is_file()
    hold_payload = json.loads(hold_file.read_text(encoding="utf-8"))
    assert hold_payload == {
        "status": "HOLD",
        "reason": "NO_COOLDOWN_GUARDRAIL_CHECKPOINT",
        "epochs": 3,
        "cooldown_epochs": 1,
    }
    assert not (out_dir / "model").exists()
    assert not (out_dir / "frozen-model.json").exists()


def test_min_neg_rejection_registration_calibrate_and_train_hold(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = _fruit_registration_payload()
    reg_default = tmp_path / "reg_mnr_default.json"
    reg_default.write_text(json.dumps(payload), encoding="utf-8")
    assert _resolve_registration_experiment(reg_default, "F0")["min_neg_rejection"] is None

    payload_set = _fruit_registration_payload()
    payload_set["experiments"]["F0"]["min_neg_rejection"] = 0.90
    reg_set = tmp_path / "reg_mnr_set.json"
    reg_set.write_text(json.dumps(payload_set), encoding="utf-8")
    assert _resolve_registration_experiment(reg_set, "F0")["min_neg_rejection"] == 0.90

    for bad_val in (True, -0.05, 1.05):
        payload_bad = _fruit_registration_payload()
        payload_bad["experiments"]["F0"]["min_neg_rejection"] = bad_val
        reg_bad = tmp_path / f"reg_mnr_bad_{bad_val}.json"
        reg_bad.write_text(json.dumps(payload_bad), encoding="utf-8")
        with pytest.raises(ValueError, match="min_neg_rejection"):
            _resolve_registration_experiment(reg_bad, "F0")

    model = build_cnn_gru_model("resnet50", len(FRUIT), use_gru_head=False)
    # Feasible: in-domain high confidence, negatives clearly predicted as negative
    logits_ok = np.array(
        [
            [5.0, -1.0, -1.0, -2.0],
            [-1.0, 5.0, -1.0, -2.0],
            [-1.0, -1.0, 5.0, -2.0],
            [5.0, -1.0, -1.0, -2.0],
            [-2.0, -2.0, -2.0, 5.0],
            [-2.0, -2.0, -2.0, 5.0],
        ],
        dtype=np.float64,
    )
    targets = np.array([0, 1, 2, 0, 3, 3], dtype=np.int64)
    out_ok = tmp_path / "cal_ok"
    summary_ok = calibrate_and_export(
        model,
        logits_ok,
        targets,
        out_ok,
        model_version="mnr-ok-v1",
        target_coverage=0.85,
        eval_size=64,
        classes=FRUIT,
        min_neg_rejection=0.90,
    )
    assert summary_ok["calibration_status"] == "OK"
    assert summary_ok["min_neg_rejection"] == 0.90
    assert summary_ok["tau_neg"] <= summary_ok["tau_cov"]
    assert summary_ok["feasible_interval"] == [
        summary_ok["tau_neg"],
        summary_ok["tau_cov"],
    ]
    assert (out_ok / "model" / "model.safetensors").is_file()
    assert (out_ok / "frozen-model.json").is_file()
    assert (out_ok / "frozen-models.json").is_file()

    # Infeasible: negatives have higher positive-class confidence than in-domain rows
    logits_infeasible = np.array(
        [
            [1.0, 0.5, 0.5, -1.0],
            [0.5, 1.0, 0.5, -1.0],
            [0.5, 0.5, 1.0, -1.0],
            [1.0, 0.5, 0.5, -1.0],
            [6.0, -2.0, -2.0, -2.0],
            [6.0, -2.0, -2.0, -2.0],
        ],
        dtype=np.float64,
    )
    out_hold = tmp_path / "cal_hold"
    summary_hold = calibrate_and_export(
        model,
        logits_infeasible,
        targets,
        out_hold,
        model_version="mnr-hold-v1",
        target_coverage=0.85,
        eval_size=64,
        classes=FRUIT,
        min_neg_rejection=0.95,
    )
    assert summary_hold["calibration_status"] == "INFEASIBLE_BOTH"
    assert summary_hold["hold"] is True
    assert summary_hold["min_neg_rejection"] == 0.95
    assert summary_hold["feasible_interval"] is None
    assert (out_hold / "calibration.json").is_file()
    cal_disk = json.loads((out_hold / "calibration.json").read_text(encoding="utf-8"))
    assert cal_disk["calibration_status"] == "INFEASIBLE_BOTH"
    assert cal_disk["hold"] is True
    for key in (
        "temperature",
        "threshold",
        "in_domain_coverage",
        "weighted_nonlab_coverage",
        "negative_rejection_rate",
        "risk_coverage_curve",
    ):
        assert key in cal_disk
    assert not (out_hold / "model").exists()
    assert not (out_hold / "frozen-model.json").exists()
    assert not (out_hold / "frozen-models.json").exists()

    # train_cnn_gru returns HOLD when calibration is INFEASIBLE_BOTH
    import ai.cnn_gru_train as train_mod

    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=FRUIT, train_per_class=1, val_per_class=1
    )
    orig_collect = train_mod.collect_tta_logits
    call_count = 0

    def _spy_collect(m: Any, loader: Any, dev: Any) -> tuple[np.ndarray, np.ndarray]:
        nonlocal call_count
        call_count += 1
        logits_out, targets_out = orig_collect(m, loader, dev)
        # Last call is val_calib; force negatives to look strongly positive
        if call_count >= 2:
            forced = np.zeros_like(logits_out, dtype=np.float64)
            neg_idx = len(FRUIT) - 1
            for i, t in enumerate(targets_out.tolist()):
                if t == neg_idx:
                    forced[i] = [6.0, -2.0, -2.0, -2.0]
                else:
                    forced[i] = [0.6, 0.5, 0.5, -1.0]
                    forced[i, t] = 1.0
            return forced, targets_out
        return logits_out, targets_out

    monkeypatch.setattr(train_mod, "collect_tta_logits", _spy_collect)
    train_hold_out = tmp_path / "train_mnr_hold"
    train_res = train_cnn_gru(
        manifest_csv,
        data_dir,
        train_hold_out,
        architecture="resnet50",
        use_gru_head=False,
        size=64,
        epochs=1,
        stage1_epochs=1,
        cooldown_epochs=1,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        min_neg_rejection=0.95,
    )
    stdout = capsys.readouterr().out
    assert "CNN_GRU_HOLD" in stdout
    assert train_res["status"] == "HOLD"
    assert train_res["hold_reason"] == "INFEASIBLE_BOTH"
    assert train_res["calibration"]["calibration_status"] == "INFEASIBLE_BOTH"
    assert (train_hold_out / "calibration.json").is_file()
    assert not (train_hold_out / "model").exists()
    assert not (train_hold_out / "frozen-model.json").exists()
    hold_ckpt = torch.load(train_hold_out / "last.pt", map_location="cpu", weights_only=True)
    assert hold_ckpt["run"]["min_neg_rejection"] == 0.95


def test_hold_purges_stale_bundle_and_ok_clears_selection_hold(tmp_path: Path) -> None:
    model = build_cnn_gru_model("resnet50", len(FRUIT), use_gru_head=False)
    shared_lock = tmp_path / "shared-frozen-models.json"
    shared_lock.write_text(
        json.dumps(
            {"schema_version": 1, "models": {"other-model-v1": {"model_version": "other-model-v1"}}},
            indent=2,
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "stale_bundle_out"
    targets = np.array([0, 1, 2, 0, 3, 3], dtype=np.int64)
    logits_ok = np.array(
        [
            [5.0, -1.0, -1.0, -2.0],
            [-1.0, 5.0, -1.0, -2.0],
            [-1.0, -1.0, 5.0, -2.0],
            [5.0, -1.0, -1.0, -2.0],
            [-2.0, -2.0, -2.0, 5.0],
            [-2.0, -2.0, -2.0, 5.0],
        ],
        dtype=np.float64,
    )
    logits_infeasible = np.array(
        [
            [1.0, 0.5, 0.5, -1.0],
            [0.5, 1.0, 0.5, -1.0],
            [0.5, 0.5, 1.0, -1.0],
            [1.0, 0.5, 0.5, -1.0],
            [6.0, -2.0, -2.0, -2.0],
            [6.0, -2.0, -2.0, -2.0],
        ],
        dtype=np.float64,
    )

    # First export OK, then overwrite same dir with INFEASIBLE_BOTH -> stale bundle purged, other model preserved.
    (out_dir / "selection-hold.json").parent.mkdir(parents=True, exist_ok=True)
    (out_dir / "selection-hold.json").write_text('{"status": "HOLD"}\n', encoding="utf-8")
    res_ok = calibrate_and_export(
        model,
        logits_ok,
        targets,
        out_dir,
        model_version="stale-v1",
        target_coverage=0.85,
        eval_size=64,
        classes=FRUIT,
        frozen_models_path=shared_lock,
        min_neg_rejection=0.90,
    )
    assert res_ok["calibration_status"] == "OK"
    assert not (out_dir / "selection-hold.json").exists()
    assert (out_dir / "model" / "model.safetensors").is_file()
    assert (out_dir / "frozen-model.json").is_file()
    assert set(json.loads(shared_lock.read_text(encoding="utf-8"))["models"]) == {
        "other-model-v1",
        "stale-v1",
    }

    (out_dir / "selection-hold.json").write_text('{"status": "HOLD"}\n', encoding="utf-8")
    res_hold = calibrate_and_export(
        model,
        logits_infeasible,
        targets,
        out_dir,
        model_version="stale-v1",
        target_coverage=0.85,
        eval_size=64,
        classes=FRUIT,
        frozen_models_path=shared_lock,
        min_neg_rejection=0.95,
    )
    assert res_hold["calibration_status"] == "INFEASIBLE_BOTH"
    assert not (out_dir / "model").exists()
    assert not (out_dir / "frozen-model.json").exists()
    assert not (out_dir / "selection-hold.json").exists()
    assert set(json.loads(shared_lock.read_text(encoding="utf-8"))["models"]) == {
        "other-model-v1"
    }

    # NO_COOLDOWN_GUARDRAIL_CHECKPOINT on dir with prior exported bundle purges model, frozen-model, calibration.json.
    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=FRUIT, train_per_class=1, val_per_class=1
    )
    cd_out = tmp_path / "cd_stale_out"
    calibrate_and_export(
        model,
        logits_ok,
        targets,
        cd_out,
        model_version="cd-stale-v1",
        target_coverage=0.85,
        eval_size=64,
        classes=FRUIT,
        frozen_models_path=shared_lock,
    )
    assert (cd_out / "model" / "model.safetensors").is_file()
    assert (cd_out / "calibration.json").is_file()
    res_cd_hold = train_cnn_gru(
        manifest_csv,
        data_dir,
        cd_out,
        architecture="resnet50",
        use_gru_head=False,
        model_version="cd-stale-v1",
        size=64,
        epochs=3,
        stage1_epochs=1,
        cooldown_epochs=1,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        frozen_models_path=shared_lock,
        guardrail_thresholds={"min_healthy_nonlab_recall": 1.0, "min_negative_recall": 0.0},
        min_bs_support=999,
        select_cooldown_only=True,
    )
    assert res_cd_hold["status"] == "HOLD"
    assert not (cd_out / "model").exists()
    assert not (cd_out / "frozen-model.json").exists()
    assert not (cd_out / "calibration.json").exists()
    assert set(json.loads(shared_lock.read_text(encoding="utf-8"))["models"]) == {
        "other-model-v1"
    }
    hold_disk = json.loads((cd_out / "selection-hold.json").read_text(encoding="utf-8"))
    assert set(hold_disk) == {"status", "reason", "epochs", "cooldown_epochs"}


def test_cli_main_exits_2_on_hold_and_0_on_paused_or_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai.cnn_gru_train as train_mod

    payload = _fruit_registration_payload()
    reg_path = tmp_path / "reg_cli.json"
    reg_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = tmp_path / "m.csv"
    data = tmp_path / "data"
    out = tmp_path / "out"

    for status in ("HOLD", "paused", "completed"):
        monkeypatch.setattr(train_mod, "train_cnn_gru", lambda *a, _s=status, **kw: {"status": _s})
        for argv in (
            ["prog", "--manifest", str(manifest), "--data", str(data), "--output", str(out)],
            [
                "prog",
                "--registration",
                str(reg_path),
                "--experiment",
                "F0",
                "--manifest",
                str(manifest),
                "--data",
                str(data),
                "--output",
                str(out),
            ],
        ):
            monkeypatch.setattr(sys, "argv", argv)
            if status == "HOLD":
                with pytest.raises(SystemExit) as exc_info:
                    train_main()
                assert exc_info.value.code == 2
            else:
                train_main()


def test_unattainable_coverage_records_infeasible_both_when_min_neg_rejection_enabled(
    tmp_path: Path,
) -> None:
    model = build_cnn_gru_model("resnet50", len(FRUIT), use_gru_head=False)
    # 25% of in-domain rows have negative top-1 -> 0.80 coverage is unattainable.
    logits = np.array(
        [
            [5.0, -1.0, -1.0, -2.0],
            [-1.0, 5.0, -1.0, -2.0],
            [-1.0, -1.0, 5.0, -2.0],
            [-2.0, -2.0, -2.0, 5.0],  # in-domain row predicted as negative
            [-2.0, -2.0, -2.0, 5.0],  # true negative
            [-2.0, -2.0, -2.0, 5.0],  # true negative
        ],
        dtype=np.float64,
    )
    targets = np.array([0, 1, 2, 0, 3, 3], dtype=np.int64)
    domains = ["field", "field", "field", "field", "other", "other"]
    sources = ["s1", "s1", "s1", "s1", "neg", "neg"]

    for scope in ("all_in_domain", "nonlab_in_domain"):
        out_dir = tmp_path / f"unattainable_{scope}"
        summary = calibrate_and_export(
            model,
            logits,
            targets,
            out_dir,
            model_version=f"unatt-{scope}",
            target_coverage=0.80,
            eval_size=64,
            classes=FRUIT,
            val_calib_domains=domains,
            val_calib_sources=sources,
            threshold_scope=scope,
            min_neg_rejection=0.95,
        )
        assert summary["calibration_status"] == "INFEASIBLE_BOTH"
        assert summary["hold"] is True
        assert summary["hold_detail"] == "COVERAGE_UNATTAINABLE"
        assert summary["tau_cov"] is None
        assert summary["threshold"] is None
        assert summary["in_domain_coverage"] is None
        assert summary["weighted_nonlab_coverage"] is None
        assert summary["per_source_coverage"] == {}
        assert summary["feasible_interval"] is None
        assert not (out_dir / "model").exists()
        assert (out_dir / "calibration.json").is_file()

    # Without min_neg_rejection -> still raises ValueError("unattainable").
    with pytest.raises(ValueError, match="unattainable"):
        calibrate_and_export(
            model,
            logits,
            targets,
            tmp_path / "unattainable_no_mnr",
            model_version="unatt-no-mnr",
            target_coverage=0.80,
            eval_size=64,
            classes=FRUIT,
        )

    # Empty nonlab slice still raises ValueError even with min_neg_rejection set.
    with pytest.raises(ValueError, match="empty nonlab"):
        calibrate_and_export(
            model,
            logits,
            targets,
            tmp_path / "empty_nonlab",
            model_version="empty-nonlab",
            target_coverage=0.80,
            eval_size=64,
            classes=FRUIT,
            val_calib_domains=["controlled"] * 4 + ["other", "other"],
            threshold_scope="nonlab_in_domain",
            min_neg_rejection=0.95,
        )


def test_calibrate_and_export_exact_fraction_weights_avoids_false_infeasible(
    tmp_path: Path,
) -> None:
    model = build_cnn_gru_model("resnet50", len(FRUIT), use_gru_head=False)
    # 5 nonlab sources: 4 sources x 6 rows at prob 0.90, 1 source x 1 row at prob 0.50.
    # Include 2 misclassified high-prob rows so temperature stays interior (not saturated at 0.05).
    # 1 negative row with positive top-1 prob 0.70 (between 0.50 and 0.90).
    high = np.log([0.90, 0.04, 0.03, 0.03])
    low = np.log([0.50, 0.20, 0.15, 0.15])
    neg_mid = np.log([0.70, 0.10, 0.10, 0.10])
    logits = np.vstack([np.tile(high, (24, 1)), low, neg_mid])
    targets = np.array([0] * 22 + [1, 1, 0, 3], dtype=np.int64)
    domains = ["field"] * 25 + ["other"]
    sources = [f"s{i}" for i in range(4) for _ in range(6)] + ["s4", "neg"]

    out_dir = tmp_path / "exact_frac_ok"
    summary = calibrate_and_export(
        model,
        logits,
        targets,
        out_dir,
        model_version="exact-frac-v1",
        target_coverage=0.80,
        eval_size=64,
        classes=FRUIT,
        val_calib_domains=domains,
        val_calib_sources=sources,
        threshold_scope="nonlab_in_domain",
        min_neg_rejection=1.0,
    )
    assert summary["calibration_status"] == "OK"
    assert summary["weighted_nonlab_coverage"] == pytest.approx(0.80)
    assert summary["tau_neg"] <= summary["tau_cov"]
    assert (out_dir / "model" / "model.safetensors").is_file()


def test_threshold_scope_nonlab_vs_all_in_domain_opposing_coverage(tmp_path: Path) -> None:
    model = build_cnn_gru_model("resnet50", len(FRUIT), use_gru_head=False)
    ctrl_pos = np.log([0.95, 0.02, 0.02, 0.01])
    nonlab_neg_pred = np.log([0.05, 0.05, 0.05, 0.85])
    true_neg = np.log([0.02, 0.02, 0.02, 0.94])
    logits = np.vstack([np.tile(ctrl_pos, (80, 1)), np.tile(nonlab_neg_pred, (20, 1)), np.tile(true_neg, (10, 1))])
    targets = np.array([0] * 100 + [3] * 10, dtype=np.int64)
    domains = ["controlled"] * 80 + ["field"] * 20 + ["other"] * 10
    sources = ["ctrl"] * 80 + ["fld"] * 20 + ["neg"] * 10

    res_all = calibrate_and_export(
        model,
        logits,
        targets,
        tmp_path / "scope_all",
        model_version="scope-all-v1",
        target_coverage=0.80,
        eval_size=64,
        classes=FRUIT,
        val_calib_domains=domains,
        val_calib_sources=sources,
        threshold_scope="all_in_domain",
        min_neg_rejection=0.96,
    )
    assert res_all["calibration_status"] == "OK"
    assert res_all["in_domain_coverage"] == pytest.approx(0.80)
    assert res_all["weighted_nonlab_coverage"] == pytest.approx(0.0)

    res_nonlab = calibrate_and_export(
        model,
        logits,
        targets,
        tmp_path / "scope_nonlab",
        model_version="scope-nonlab-v1",
        target_coverage=0.80,
        eval_size=64,
        classes=FRUIT,
        val_calib_domains=domains,
        val_calib_sources=sources,
        threshold_scope="nonlab_in_domain",
        min_neg_rejection=0.96,
    )
    assert res_nonlab["calibration_status"] == "INFEASIBLE_BOTH"
    assert res_nonlab["tau_cov"] is None
    assert res_nonlab["hold_detail"] == "COVERAGE_UNATTAINABLE"


def test_drive_mirror_recovers_last_epoch_failure_and_syncs_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai.cnn_gru_train as train_mod

    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=FRUIT, train_per_class=1, val_per_class=1
    )
    out_dir = tmp_path / "drive_rec_out"
    drive_dir = tmp_path / "drive_rec_drive"
    # Pre-seed a stale best file on Drive to verify cleanup.
    drive_dir.mkdir(parents=True, exist_ok=True)
    stale_drive_best = drive_dir / "best-epoch-99-raw.pt"
    stale_drive_best.write_bytes(b"stale")

    orig_atomic_copy = train_mod._atomic_copy
    fail_once = {"armed": True}

    def _flaky_copy(src: Path, dst: Path) -> None:
        if fail_once["armed"] and src.name == "last.pt":
            fail_once["armed"] = False
            raise OSError("Simulated Drive I/O failure on final epoch")
        orig_atomic_copy(src, dst)

    monkeypatch.setattr(train_mod, "_atomic_copy", _flaky_copy)
    with pytest.raises(OSError, match="Simulated Drive"):
        train_cnn_gru(
            manifest_csv,
            data_dir,
            out_dir,
            drive_dir=drive_dir,
            architecture="resnet50",
            use_gru_head=False,
            size=64,
            epochs=1,
            stage1_epochs=1,
            cooldown_epochs=1,
            samples=4,
            batch_size=2,
            workers=0,
            device_name="cpu",
            classes=FRUIT,
            min_neg_rejection=0.0,
        )
    assert not (drive_dir / "last.pt").is_file()

    # Resume with 0 epochs remaining -> post-loop mirror syncs Drive, cleans stale best & stale selection-hold.json, overwrites stale HOLD calibration.json.
    (drive_dir / "selection-hold.json").write_text('{"status": "HOLD"}\n', encoding="utf-8")
    (drive_dir / "calibration.json").write_text(
        json.dumps({"calibration_status": "INFEASIBLE_BOTH", "hold": True}) + "\n",
        encoding="utf-8",
    )
    res = train_cnn_gru(
        manifest_csv,
        data_dir,
        out_dir,
        drive_dir=drive_dir,
        architecture="resnet50",
        use_gru_head=False,
        size=64,
        epochs=1,
        stage1_epochs=1,
        cooldown_epochs=1,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        min_neg_rejection=0.0,
    )
    assert res["status"] == "completed"
    assert not stale_drive_best.exists()
    assert not (drive_dir / "selection-hold.json").exists()
    assert (drive_dir / "calibration.json").is_file()
    assert (
        json.loads((drive_dir / "calibration.json").read_text(encoding="utf-8"))[
            "calibration_status"
        ]
        == "OK"
    )
    assert (drive_dir / "last.pt").is_file()
    assert (drive_dir / "history.json").is_file()
    assert hashlib.sha256((drive_dir / "last.pt").read_bytes()).hexdigest() == hashlib.sha256(
        (out_dir / "last.pt").read_bytes()
    ).hexdigest()

    # HOLD syncs to Drive and purges stale bundle on Drive.
    hold_out = tmp_path / "drive_hold_out"
    hold_drive = tmp_path / "drive_hold_drive"
    (hold_drive / "model").mkdir(parents=True, exist_ok=True)
    (hold_drive / "model" / "model.safetensors").write_bytes(b"old")
    (hold_drive / "frozen-model.json").write_text("{}\n", encoding="utf-8")
    (hold_drive / "frozen-models.json").write_text(
        json.dumps({"schema_version": 1, "models": {"hold-drv-v1": {}, "keep-v1": {}}}),
        encoding="utf-8",
    )
    res_hold = train_cnn_gru(
        manifest_csv,
        data_dir,
        hold_out,
        drive_dir=hold_drive,
        architecture="resnet50",
        use_gru_head=False,
        model_version="hold-drv-v1",
        size=64,
        epochs=3,
        stage1_epochs=1,
        cooldown_epochs=1,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        guardrail_thresholds={"min_healthy_nonlab_recall": 1.0, "min_negative_recall": 0.0},
        min_bs_support=999,
        select_cooldown_only=True,
    )
    assert res_hold["status"] == "HOLD"
    assert not (hold_drive / "model").exists()
    assert not (hold_drive / "frozen-model.json").exists()
    assert (hold_drive / "selection-hold.json").is_file()
    assert set(
        json.loads((hold_drive / "frozen-models.json").read_text(encoding="utf-8"))["models"]
    ) == {"keep-v1"}

    # INFEASIBLE_BOTH with drive_dir purges stale Drive bundle & corrupt local lock, unlinks selection-hold, copies calibration.json.
    inf_out = tmp_path / "drive_inf_out"
    inf_drive = tmp_path / "drive_inf_drive"
    (inf_drive / "model").mkdir(parents=True, exist_ok=True)
    (inf_drive / "model" / "model.safetensors").write_bytes(b"old")
    (inf_drive / "selection-hold.json").write_text('{"status": "HOLD"}\n', encoding="utf-8")
    (inf_drive / "frozen-models.json").write_text("{corrupt", encoding="utf-8")
    monkeypatch.setattr(
        train_mod,
        "collect_tta_logits",
        lambda *_a, **_kw: (
            torch.tensor(
                [
                    [1.0, 0.5, 0.5, -1.0],
                    [0.5, 1.0, 0.5, -1.0],
                    [0.5, 0.5, 1.0, -1.0],
                    [6.0, -2.0, -2.0, -2.0],
                ],
                dtype=torch.float32,
            ),
            torch.tensor([0, 1, 2, 3], dtype=torch.long),
        ),
    )
    res_inf = train_cnn_gru(
        manifest_csv,
        data_dir,
        inf_out,
        drive_dir=inf_drive,
        architecture="resnet50",
        use_gru_head=False,
        model_version="inf-drv-v1",
        size=64,
        epochs=1,
        stage1_epochs=1,
        cooldown_epochs=1,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        min_neg_rejection=0.95,
    )
    assert res_inf["status"] == "HOLD"
    assert res_inf["hold_reason"] == "INFEASIBLE_BOTH"
    assert not (inf_drive / "model").exists()
    assert not (inf_drive / "selection-hold.json").exists()
    assert not (inf_drive / "frozen-models.json").exists()
    assert (inf_drive / "calibration.json").is_file()


def test_cooldown_to_cooldown_resume_from_drive_both_directions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai.cnn_gru_train as train_mod

    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=FRUIT, train_per_class=1, val_per_class=1
    )
    permissive = {
        "min_healthy_nonlab_recall": 0.0,
        "min_negative_recall": 0.0,
        "min_bs_nonlab_precision": 0.0,
    }
    common_kwargs: dict[str, Any] = {
        "architecture": "resnet50",
        "use_gru_head": False,
        "size": 64,
        "epochs": 4,
        "stage1_epochs": 1,
        "cooldown_epochs": 2,
        "samples": 4,
        "batch_size": 2,
        "workers": 0,
        "device_name": "cpu",
        "classes": FRUIT,
        "guardrail_thresholds": permissive,
        "select_cooldown_only": True,
    }

    # Pause inside cooldown at epoch 3.
    out_p1 = tmp_path / "cd_p1"
    drv_p1 = tmp_path / "cd_drv_p1"
    paused = train_cnn_gru(
        manifest_csv, data_dir, out_p1, drive_dir=drv_p1, stop_after_epoch=3, **common_kwargs
    )
    assert paused["status"] == "paused"
    assert paused["best_epoch"] == 3
    best3_files = list(drv_p1.glob("best-epoch-3-*.pt"))
    assert len(best3_files) == 1
    best3_sha = hashlib.sha256(best3_files[0].read_bytes()).hexdigest()

    # Direction A: epoch 4 forced worse -> keeps best_epoch=3 with identical SHA.
    out_worse = tmp_path / "cd_worse"
    drv_worse = tmp_path / "cd_drv_worse"
    shutil.copytree(drv_p1, out_worse)
    shutil.copytree(drv_p1, drv_worse)
    orig_sel_key = train_mod.selection_key
    monkeypatch.setattr(
        train_mod, "selection_key", lambda *a, **kw: (True, -1.0, 0.0, 0.0)
    )
    res_worse = train_cnn_gru(
        manifest_csv, data_dir, out_worse, drive_dir=drv_worse, **common_kwargs
    )
    assert res_worse["status"] == "completed"
    assert res_worse["best_epoch"] == 3
    assert (
        hashlib.sha256((out_worse / best3_files[0].name).read_bytes()).hexdigest()
        == best3_sha
    )

    # Direction B: epoch 4 forced better -> updates to best_epoch=4 & cleans epoch-3 best on local & Drive.
    out_better = tmp_path / "cd_better"
    drv_better = tmp_path / "cd_drv_better"
    shutil.copytree(drv_p1, out_better)
    shutil.copytree(drv_p1, drv_better)
    monkeypatch.setattr(
        train_mod, "selection_key", lambda *a, **kw: (True, 2.0, 1.0, 1.0)
    )
    res_better = train_cnn_gru(
        manifest_csv, data_dir, out_better, drive_dir=drv_better, **common_kwargs
    )
    monkeypatch.setattr(train_mod, "selection_key", orig_sel_key)
    assert res_better["status"] == "completed"
    assert res_better["best_epoch"] == 4
    assert list(out_better.glob("best-epoch-3-*.pt")) == []
    assert list(drv_better.glob("best-epoch-3-*.pt")) == []
    assert len(list(out_better.glob("best-epoch-4-*.pt"))) == 1
    assert len(list(drv_better.glob("best-epoch-4-*.pt"))) == 1

    # Continuous 4-epoch baseline vs cooldown->cooldown resumed run with identical seed/data/hook.
    out_cont = tmp_path / "cd_cont"
    drv_cont = tmp_path / "cd_drv_cont"
    res_cont = train_cnn_gru(
        manifest_csv, data_dir, out_cont, drive_dir=drv_cont, **common_kwargs
    )
    out_resumed = tmp_path / "cd_resumed"
    drv_resumed = tmp_path / "cd_drv_resumed"
    shutil.copytree(drv_p1, out_resumed)
    shutil.copytree(drv_p1, drv_resumed)
    res_resumed = train_cnn_gru(
        manifest_csv, data_dir, out_resumed, drive_dir=drv_resumed, **common_kwargs
    )
    assert res_resumed["status"] == "completed"
    assert res_cont["status"] == "completed"
    assert res_resumed["best_epoch"] == res_cont["best_epoch"]
    assert res_resumed["selected_variant"] == res_cont["selected_variant"]
    assert res_resumed["best_key"] == res_cont["best_key"]
    best_name = f"best-epoch-{res_cont['best_epoch']}-{res_cont['selected_variant']}.pt"
    assert (
        hashlib.sha256((out_resumed / best_name).read_bytes()).hexdigest()
        == hashlib.sha256((out_cont / best_name).read_bytes()).hexdigest()
    )


def test_guardrail_thresholds_rejects_empty_dict_and_fails_early(tmp_path: Path) -> None:
    metrics = {
        "s_select": 0.5,
        "recall_nonlab_healthy": 0.9,
        "precision_nonlab_bs": 0.8,
        "f1_nonlab_bs": 0.6,
        "support_nonlab_bs": 25,
        "recall_negative": 0.85,
    }
    with pytest.raises(ValueError, match="guardrail_thresholds"):
        selection_key(metrics, guardrail_thresholds={}, min_bs_support=25)

    # Sufficient support_nonlab_bs=25 but failing f1_nonlab_bs or recall_negative -> False.
    assert (
        selection_key(
            metrics,
            guardrail_thresholds={"min_bs_nonlab_f1": 0.70, "min_negative_recall": 0.80},
            min_bs_support=25,
        )[0]
        is False
    )
    assert (
        selection_key(
            metrics,
            guardrail_thresholds={"min_bs_nonlab_f1": 0.50, "min_negative_recall": 0.90},
            min_bs_support=25,
        )[0]
        is False
    )

    # Negative threshold must be rejected fail-closed (would otherwise always pass).
    with pytest.raises(ValueError, match="Invalid guardrail threshold"):
        selection_key(metrics, guardrail_thresholds={"min_bs_nonlab_f1": -0.1})

    # train_cnn_gru rejects empty or negative guardrail_thresholds before even touching manifest_csv.
    for bad_guard in ({}, {"min_bs_nonlab_f1": -0.1}):
        with pytest.raises(ValueError, match="guardrail"):
            train_cnn_gru(
                tmp_path / "does_not_exist.csv",
                tmp_path,
                tmp_path / "out_bad_guard",
                guardrail_thresholds=bad_guard,
            )

    # _resolve_registration_experiment rejects empty dict and boolean values before float() coercion.
    for bad_reg_guard in ({}, {"min_bs_nonlab_f1": True}):
        payload = _fruit_registration_payload()
        payload["experiments"]["F0"]["guardrail_thresholds"] = bad_reg_guard
        reg_path = tmp_path / "bad_guard_reg.json"
        reg_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="guardrail"):
            _resolve_registration_experiment(reg_path, "F0", data_root=tmp_path)


def test_paused_payload_reports_none_variant_and_actual_history_epoch(tmp_path: Path) -> None:
    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=FRUIT, train_per_class=1, val_per_class=1
    )
    out_dir = tmp_path / "paused_acc_out"
    permissive = {"min_healthy_nonlab_recall": 0.0, "min_negative_recall": 0.0}

    # Pilot paused before cooldown -> selected_variant must be None.
    p1 = train_cnn_gru(
        manifest_csv,
        data_dir,
        out_dir,
        architecture="resnet50",
        use_gru_head=False,
        size=64,
        epochs=4,
        stage1_epochs=1,
        cooldown_epochs=2,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        guardrail_thresholds=permissive,
        select_cooldown_only=True,
        stop_after_epoch=2,
    )
    assert p1["status"] == "paused"
    assert p1["epoch"] == 2
    assert p1["selected_variant"] is None

    # Advance to epoch 3, then call with stop_after_epoch=2 -> epoch reports actual history[-1]["epoch"] == 3.
    p2 = train_cnn_gru(
        manifest_csv,
        data_dir,
        out_dir,
        architecture="resnet50",
        use_gru_head=False,
        size=64,
        epochs=4,
        stage1_epochs=1,
        cooldown_epochs=2,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        guardrail_thresholds=permissive,
        select_cooldown_only=True,
        stop_after_epoch=3,
    )
    assert p2["epoch"] == 3
    p3 = train_cnn_gru(
        manifest_csv,
        data_dir,
        out_dir,
        architecture="resnet50",
        use_gru_head=False,
        size=64,
        epochs=4,
        stage1_epochs=1,
        cooldown_epochs=2,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        guardrail_thresholds=permissive,
        select_cooldown_only=True,
        stop_after_epoch=2,
    )
    assert p3["status"] == "paused"
    assert p3["epoch"] == 3


def test_sampler_domain_shares_symmetric_fraction_tolerance_and_ratios() -> None:
    rows: list[dict[str, str]] = []
    for cls_name in CLASSES[:-1]:
        for dom in ("field", "other", "controlled"):
            for i in range(40):
                rows.append({"class_id": cls_name, "domain": dom, "source": f"{dom}_{i}"})
    for i in range(40):
        rows.append({"class_id": CLASSES[-1], "domain": "other", "source": f"neg_{i}"})

    # Symmetric 1e-6 boundary: both -1e-6 and +1e-6 accepted; -2e-6 rejected.
    w_lo, _ = cnn_bigru_weights_strict(
        rows, samples=90, domain_shares={"field": 0.6, "other": 0.2, "controlled": 0.199999}
    )
    w_hi, _ = cnn_bigru_weights_strict(
        rows, samples=90, domain_shares={"field": 0.6, "other": 0.2, "controlled": 0.200001}
    )
    assert abs(sum(w_lo) - 90.0) <= 1e-9
    assert abs(sum(w_hi) - 90.0) <= 1e-9
    with pytest.raises(ValueError, match="domain_shares"):
        cnn_bigru_weights_strict(
            rows, samples=90, domain_shares={"field": 0.6, "other": 0.2, "controlled": 0.199998}
        )

    # Uncapped per-domain ratios match custom_shares exactly.
    shares = {"field": 0.55, "other": 0.30, "controlled": 0.15}
    w_exact, _ = cnn_bigru_weights_strict(rows, samples=90, domain_shares=shares)
    dom_sums: dict[str, float] = defaultdict(float)
    for row, w in zip(rows, w_exact, strict=True):
        if row["class_id"] != CLASSES[-1]:
            dom_sums[row["domain"]] += w
    pos_total = sum(dom_sums.values())
    for dom, expected in shares.items():
        assert dom_sums[dom] / pos_total == pytest.approx(expected, rel=1e-6)


def test_bg_composite_prob_wiring_on_v3_field_counts_invocations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bg_dir = tmp_path / "bg_pool"
    bg_dir.mkdir()
    bg_img_path = bg_dir / "soil.jpg"
    Image.new("RGB", (64, 64), (110, 85, 60)).save(bg_img_path)

    leaf_img = Image.new("RGB", (64, 64), (240, 240, 240))
    for y in range(16, 48):
        for x in range(16, 48):
            leaf_img.putpixel((x, y), (40, 140, 40))

    calls = 0
    orig_comp = _CnnGruTrainTransform._composite_background

    def _spy_comp(self: _CnnGruTrainTransform, rgb: Image.Image) -> Image.Image:
        nonlocal calls
        calls += 1
        return orig_comp(self, rgb)

    monkeypatch.setattr(_CnnGruTrainTransform, "_composite_background", _spy_comp)

    tf_zero = _CnnGruTrainTransform(
        64, IMAGENET_MEAN, IMAGENET_STD, aug_profile="v3_field", bg_pool_paths=[bg_img_path], bg_composite_prob=0.0
    )
    tf_zero(leaf_img, is_controlled=True)
    assert calls == 0

    tf_one = _CnnGruTrainTransform(
        64, IMAGENET_MEAN, IMAGENET_STD, aug_profile="v3_field", bg_pool_paths=[bg_img_path], bg_composite_prob=1.0
    )
    tf_one(leaf_img, is_controlled=True)
    assert calls == 1
    tf_one(leaf_img, is_controlled=False)
    assert calls == 1

    tf_cd = _CnnGruTrainTransform(
        64, IMAGENET_MEAN, IMAGENET_STD, cooldown=True, aug_profile="v3_field", bg_pool_paths=[bg_img_path], bg_composite_prob=1.0
    )
    tf_cd(leaf_img, is_controlled=True)
    assert calls == 1


def test_purge_exported_bundle_propagates_rmtree_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ai.cnn_gru_train as train_mod

    export_dir = tmp_path / "model"
    export_dir.mkdir(parents=True)
    (export_dir / "model.safetensors").write_bytes(b"stale")

    def _failing_rmtree(
        path: Any, ignore_errors: bool = False, *args: Any, **kwargs: Any
    ) -> None:
        if ignore_errors:
            return
        raise OSError("Simulated locked export dir")

    monkeypatch.setattr("ai.cnn_gru_train.shutil.rmtree", _failing_rmtree)
    with pytest.raises(OSError, match="Simulated locked export dir"):
        train_mod._purge_exported_bundle(tmp_path, model_version="v1")


def test_per_class_sampler_and_transfer_order() -> None:
    """Verify per_class_* overrides and source_cap_transfer_order across all 5 cap sites."""
    rows: list[dict[str, str]] = []
    # bacterial_spot: field has 2 sources (src_big=100, src_small=10) so source-cap transfer triggers;
    # greenhouse=60 (scidb), controlled=120, other=10.
    for i in range(100):
        rows.append({"class_id": "bacterial_spot", "domain": "field", "source": "plantcity", "group": f"bs_pc:{i}"})
    for i in range(10):
        rows.append({"class_id": "bacterial_spot", "domain": "field", "source": "imtiaz", "group": f"bs_im:{i}"})
    for i in range(60):
        rows.append({"class_id": "bacterial_spot", "domain": "greenhouse", "source": "scidb", "group": f"bs_gh:{i}"})
    for i in range(120):
        rows.append({"class_id": "bacterial_spot", "domain": "controlled", "source": "pv", "group": f"bs_ct:{i}"})
    for i in range(10):
        rows.append({"class_id": "bacterial_spot", "domain": "other", "source": "pdoc", "group": f"bs_ot:{i}"})

    # spider_mites: greenhouse=100 (wur), field=60, controlled=100 -> must stay capped at global 0.45 / 0.35.
    for i in range(100):
        rows.append({"class_id": "spider_mites", "domain": "greenhouse", "source": "wur", "group": f"sm_gh:{i}"})
    for i in range(60):
        rows.append({"class_id": "spider_mites", "domain": "field", "source": "sm_f", "group": f"sm_f:{i}"})
    for i in range(100):
        rows.append({"class_id": "spider_mites", "domain": "controlled", "source": "pv", "group": f"sm_ct:{i}"})

    # Single-domain positive class (early_blight: field only) + negative class.
    for i in range(120):
        rows.append({"class_id": "early_blight", "domain": "field", "source": "eb_f", "group": f"eb:{i}"})
    for i in range(120):
        rows.append({"class_id": "not_tomato_leaf", "domain": "negative", "source": "neg", "group": f"neg:{i}"})

    subset_classes = ("bacterial_spot", "spider_mites", "early_blight", "not_tomato_leaf")
    base_caps = {"field": 1.4, "greenhouse": 0.45, "other": 1.5, "controlled": 0.85, "negative": 1.05}
    base_shares = {"field": 0.58, "greenhouse": 0.12, "controlled": 0.22, "other": 0.08}
    samples = 400

    # Default kwargs (all None) match v4 bit-for-bit.
    w_v4, d_v4 = cnn_bigru_weights_strict(
        rows,
        samples=samples,
        caps=base_caps,
        domain_shares=base_shares,
        max_source_share=0.45,
        max_domain_shares={"greenhouse": 0.35},
        classes=subset_classes,
    )
    w_none, d_none = cnn_bigru_weights_strict(
        rows,
        samples=samples,
        caps=base_caps,
        domain_shares=base_shares,
        max_source_share=0.45,
        max_domain_shares={"greenhouse": 0.35},
        per_class_caps=None,
        per_class_max_domain_shares=None,
        per_class_max_source_share=None,
        source_cap_transfer_order=None,
        classes=subset_classes,
    )
    assert w_none == w_v4
    assert d_none == d_v4

    # v4.1 per-class overrides + transfer order: BS overflow goes to greenhouse before controlled,
    # while spider_mites stays at global 0.45 cap / 0.35 share.
    w_v41, _ = cnn_bigru_weights_strict(
        rows,
        samples=samples,
        caps=base_caps,
        domain_shares=base_shares,
        max_source_share=0.45,
        max_domain_shares={"greenhouse": 0.35},
        per_class_caps={"bacterial_spot": {"greenhouse": 1.0}},
        per_class_max_domain_shares={"bacterial_spot": {"greenhouse": 0.36, "controlled": 0.30}},
        per_class_max_source_share={"bacterial_spot": 0.35},
        source_cap_transfer_order=("other", "greenhouse", "field", "controlled"),
        classes=subset_classes,
    )
    assert abs(sum(w_v41) - samples) <= 1e-9

    def _dom_totals(weights_vec: list[float], cls: str) -> dict[str, float]:
        tot: dict[str, float] = defaultdict(float)
        for r, w in zip(rows, weights_vec, strict=True):
            if r["class_id"] == cls:
                tot[r["domain"]] += w
        return tot

    bs_v4 = _dom_totals(w_v4, "bacterial_spot")
    bs_v41 = _dom_totals(w_v41, "bacterial_spot")
    sm_v41 = _dom_totals(w_v41, "spider_mites")
    bs_tot = sum(bs_v41.values())
    sm_tot = sum(sm_v41.values())

    # BS greenhouse gets overflow before controlled, and controlled respects <= 0.30.
    assert bs_v41["greenhouse"] > bs_v4["greenhouse"]
    assert bs_v41["greenhouse"] / bs_tot <= 0.36 + 1e-9
    assert bs_v41["controlled"] / bs_tot <= 0.30 + 1e-9
    assert bs_v41["controlled"] < bs_v4["controlled"]
    # spider_mites keeps global greenhouse share <= 0.35 and per-sample cap <= 0.45.
    assert sm_v41["greenhouse"] / sm_tot <= 0.35 + 1e-9
    for r, w in zip(rows, w_v41, strict=True):
        if r["class_id"] == "spider_mites" and r["domain"] == "greenhouse":
            assert w <= 0.45 + 1e-9

    # Works even when global max_source_share=None (per_class_max_source_share still triggers transfer + water-fill).
    w_no_global, _ = cnn_bigru_weights_strict(
        rows,
        samples=samples,
        caps=base_caps,
        domain_shares=base_shares,
        max_source_share=None,
        max_domain_shares={"greenhouse": 0.35},
        per_class_caps={"bacterial_spot": {"greenhouse": 1.0}},
        per_class_max_domain_shares={"bacterial_spot": {"greenhouse": 0.36, "controlled": 0.30}},
        per_class_max_source_share={"bacterial_spot": 0.35},
        source_cap_transfer_order=("other", "greenhouse", "field", "controlled"),
        classes=subset_classes,
    )
    assert abs(sum(w_no_global) - samples) <= 1e-9
    bs_ng = _dom_totals(w_no_global, "bacterial_spot")
    assert bs_ng["greenhouse"] > bs_v4["greenhouse"]

    # Lockstep growth (site 3): constrained per-class domain shares summing to 1.0 still fill full budget.
    lock_rows = [
        *({"class_id": "bacterial_spot", "domain": "greenhouse", "source": "s1", "group": f"g{i}"} for i in range(40)),
        *({"class_id": "bacterial_spot", "domain": "controlled", "source": "s2", "group": f"c{i}"} for i in range(40)),
        *({"class_id": "early_blight", "domain": "field", "source": "s3", "group": f"e{i}"} for i in range(5)),
        *({"class_id": "not_tomato_leaf", "domain": "negative", "source": "s4", "group": f"n{i}"} for i in range(5)),
    ]
    w_lock, _ = cnn_bigru_weights_strict(
        lock_rows,
        samples=60,
        caps=base_caps,
        per_class_caps={"bacterial_spot": {"greenhouse": 1.0}},
        per_class_max_domain_shares={"bacterial_spot": {"greenhouse": 0.5, "controlled": 0.5}},
        classes=("bacterial_spot", "early_blight", "not_tomato_leaf"),
    )
    assert abs(sum(w_lock) - 60.0) <= 1e-9

    # Impossible merged sum < 1.0 on PRESENT domains raises ValueError.
    with pytest.raises(ValueError, match="max_domain_shares"):
        cnn_bigru_weights_strict(
            lock_rows,
            samples=30,
            caps=base_caps,
            per_class_max_domain_shares={"bacterial_spot": {"greenhouse": 0.36, "controlled": 0.30}},
            classes=("bacterial_spot", "early_blight", "not_tomato_leaf"),
        )

    # Insufficient capacity with per_class_caps raises ValueError.
    with pytest.raises(ValueError, match="capacity"):
        cnn_bigru_weights_strict(
            lock_rows,
            samples=100,
            caps=base_caps,
            per_class_caps={"bacterial_spot": {"greenhouse": 0.05, "controlled": 0.05}},
            classes=("bacterial_spot", "early_blight", "not_tomato_leaf"),
        )

    # Invalid class/domain names, bool/NaN/Inf, and bad transfer order permutations all raise ValueError.
    for bad_kwargs in (
        {"per_class_caps": {"unknown_cls": {"greenhouse": 1.0}}},
        {"per_class_caps": {"bacterial_spot": {"unknown_dom": 1.0}}},
        {"per_class_caps": {"bacterial_spot": {"greenhouse": True}}},
        {"per_class_caps": {"bacterial_spot": {"greenhouse": float("nan")}}},
        {"per_class_caps": {"bacterial_spot": {"greenhouse": float("inf")}}},
        {"per_class_max_domain_shares": {"unknown_cls": {"greenhouse": 0.5}}},
        {"per_class_max_domain_shares": {"not_tomato_leaf": {"greenhouse": 0.5}}},
        {"per_class_max_domain_shares": {"bacterial_spot": {"unknown_dom": 0.5}}},
        {"per_class_max_domain_shares": {"bacterial_spot": {"greenhouse": True}}},
        {"per_class_max_domain_shares": {"bacterial_spot": {"greenhouse": float("nan")}}},
        {"per_class_max_source_share": {"unknown_cls": 0.35}},
        {"per_class_max_source_share": {"bacterial_spot": True}},
        {"per_class_max_source_share": {"bacterial_spot": float("nan")}},
        {"per_class_max_source_share": {"bacterial_spot": 0.0}},
        {"source_cap_transfer_order": ("other", "greenhouse", "field")},
        {"source_cap_transfer_order": ("other", "greenhouse", "greenhouse", "field")},
        {"source_cap_transfer_order": ("other", "greenhouse", "field", "bogus")},
        {"source_cap_transfer_order": "other"},
    ):
        with pytest.raises(ValueError):
            cnn_bigru_weights_strict(
                rows,
                samples=samples,
                caps=base_caps,
                domain_shares=base_shares,
                classes=subset_classes,
                **bad_kwargs,
            )


def test_hard_pairs_batch_mean_zero_dilution() -> None:
    """Verify batch_mean mode has zero dilution when adding pairs and fails closed on invalid inputs."""
    torch.manual_seed(7)
    logits = torch.randn(8, 5, dtype=torch.float64, requires_grad=True)
    target = torch.tensor([0, 0, 1, 1, 2, 2, 3, 4], dtype=torch.long)
    offset = torch.zeros(5, dtype=torch.float64)

    ce_only = prior_matched_ce_loss(logits, target, offset, label_smoothing=0.02)

    # Single pair (0, 1) with weight 0.12 in batch_mean mode.
    loss_1 = prior_matched_ce_loss(
        logits,
        target,
        offset,
        label_smoothing=0.02,
        hard_pairs=((0, 1),),
        hard_pair_reduction="batch_mean",
        hard_pair_weights=(0.12,),
    )
    pen_1 = (loss_1 - ce_only).detach()
    g1 = torch.autograd.grad(loss_1 - ce_only, logits, retain_graph=True)[0]

    # Add second pair (2, 3) with weight 0.14 -> penalty & gradient on samples with target==0 are 100% preserved.
    loss_2 = prior_matched_ce_loss(
        logits,
        target,
        offset,
        label_smoothing=0.02,
        hard_pairs=((0, 1), (2, 3)),
        hard_pair_reduction="batch_mean",
        hard_pair_weights=(0.12, 0.14),
    )
    loss_only_pair2 = prior_matched_ce_loss(
        logits,
        target,
        offset,
        label_smoothing=0.02,
        hard_pairs=((2, 3),),
        hard_pair_reduction="batch_mean",
        hard_pair_weights=(0.14,),
    )
    assert torch.allclose(loss_2 - ce_only, pen_1 + (loss_only_pair2 - ce_only), atol=1e-12)
    g2 = torch.autograd.grad(loss_2 - ce_only, logits, retain_graph=True)[0]
    assert torch.allclose(g2[:2], g1[:2], atol=1e-12)

    # Two pairs sharing the same source class a=0 sum independently.
    loss_shared = prior_matched_ce_loss(
        logits,
        target,
        offset,
        label_smoothing=0.02,
        hard_pairs=((0, 1), (0, 2)),
        hard_pair_reduction="batch_mean",
        hard_pair_weights=(0.12, 0.08),
    )
    loss_02 = prior_matched_ce_loss(
        logits,
        target,
        offset,
        label_smoothing=0.02,
        hard_pairs=((0, 2),),
        hard_pair_reduction="batch_mean",
        hard_pair_weights=(0.08,),
    )
    assert torch.allclose(loss_shared - ce_only, pen_1 + (loss_02 - ce_only), atol=1e-12)

    # Batch with 0 matching targets -> penalty is exactly 0.
    loss_no_match = prior_matched_ce_loss(
        logits,
        target,
        offset,
        label_smoothing=0.02,
        hard_pairs=((4, 0),),
        hard_pair_reduction="batch_mean",
        hard_pair_weights=(0.12,),
    )
    assert float(loss_no_match.item()) > float(ce_only.item())  # target has 4 at index 7
    target_no_4 = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long)
    ce_no_4 = prior_matched_ce_loss(logits, target_no_4, offset, label_smoothing=0.02)
    loss_zero_match = prior_matched_ce_loss(
        logits,
        target_no_4,
        offset,
        label_smoothing=0.02,
        hard_pairs=((4, 0),),
        hard_pair_reduction="batch_mean",
        hard_pair_weights=(0.12,),
    )
    assert torch.allclose(loss_zero_match, ce_no_4, atol=1e-12)

    # Weight 0.0 contributes 0 penalty.
    loss_w0 = prior_matched_ce_loss(
        logits,
        target,
        offset,
        label_smoothing=0.02,
        hard_pairs=((0, 1),),
        hard_pair_reduction="batch_mean",
        hard_pair_weights=(0.0,),
    )
    assert torch.allclose(loss_w0, ce_only, atol=1e-12)

    # Fail-closed validation checks.
    for bad_kw in (
        {"hard_pairs": ((0, 1), (0, 1)), "hard_pair_reduction": "batch_mean", "hard_pair_weights": (0.1, 0.1)},
        {"hard_pairs": ((0, 1), (2, 3)), "hard_pair_reduction": "batch_mean", "hard_pair_weights": (0.1,)},
        {"hard_pairs": None, "hard_pair_reduction": "batch_mean", "hard_pair_weights": (0.1,)},
        {"hard_pairs": ((0, 1),), "hard_pair_reduction": "batch_mean", "hard_pair_weights": (-0.1,)},
        {"hard_pairs": ((0, 1),), "hard_pair_reduction": "batch_mean", "hard_pair_weights": (True,)},
        {"hard_pairs": ((0, 1),), "hard_pair_reduction": "batch_mean", "hard_pair_weights": (float("nan"),)},
        {"hard_pairs": ((0, 1),), "hard_pair_weight": 0.08, "hard_pair_reduction": "batch_mean", "hard_pair_weights": (0.12,)},
        {"hard_pairs": ((0, 1),), "hard_pair_reduction": "concat_mean", "hard_pair_weights": (0.12,)},
        {"hard_pairs": ((0, 1),), "hard_pair_reduction": "invalid_mode"},
    ):
        with pytest.raises(ValueError):
            prior_matched_ce_loss(logits, target, offset, **bad_kw)


def test_bg_composite_prob_by_class_and_desat(tmp_path: Path) -> None:
    """Verify per-class bg_composite_prob, class_desat_prob, counters, cooldown, and RNG parity."""
    data_dir = tmp_path / "data"
    (data_dir / "imgs").mkdir(parents=True)
    bg_dir = tmp_path / "bg_pool"
    bg_dir.mkdir()
    bg_img_path = bg_dir / "soil.jpg"
    Image.new("RGB", (64, 64), (110, 85, 60)).save(bg_img_path)

    # Clean controlled leaf image (uniform border -> matting succeeds).
    clean_leaf = Image.new("RGB", (64, 64), (240, 240, 240))
    for y in range(16, 48):
        for x in range(16, 48):
            clean_leaf.putpixel((x, y), (40, 180, 40))
    clean_path = data_dir / "imgs" / "clean_bs.png"
    clean_leaf.save(clean_path)

    # Textured noisy border image (high border std > 28 -> matting skipped!).
    rng = np.random.default_rng(123)
    noisy_arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    noisy_path = data_dir / "imgs" / "noisy_bs.png"
    Image.fromarray(noisy_arr, mode="RGB").save(noisy_path)

    # Saturated field YLC image for desat test.
    ylc_img = Image.new("RGB", (64, 64), (30, 210, 40))
    ylc_path = data_dir / "imgs" / "ylc_field.png"
    ylc_img.save(ylc_path)

    rows = [
        {"path": "imgs/clean_bs.png", "class_id": "bacterial_spot", "domain": "controlled"},
        {"path": "imgs/noisy_bs.png", "class_id": "bacterial_spot", "domain": "controlled"},
        {"path": "imgs/ylc_field.png", "class_id": "yellow_leaf_curl", "domain": "field"},
    ]

    # 1. Exact RNG parity when new dicts are None.
    tf_default = _CnnGruTrainTransform(
        64, IMAGENET_MEAN, IMAGENET_STD, aug_profile="v3_field", bg_pool_paths=[bg_img_path], bg_composite_prob=0.55
    )
    tf_explicit_none = _CnnGruTrainTransform(
        64,
        IMAGENET_MEAN,
        IMAGENET_STD,
        aug_profile="v3_field",
        bg_pool_paths=[bg_img_path],
        bg_composite_prob=0.55,
        bg_composite_prob_by_class=None,
        class_desat_prob=None,
    )
    torch.manual_seed(99)
    t1 = tf_default(clean_leaf, is_controlled=True)
    torch.manual_seed(99)
    t2 = tf_explicit_none(clean_leaf, is_controlled=True, class_id="bacterial_spot")
    assert torch.equal(t1, t2)

    # 2. Through CnnGruImageDataset: per-class bg prob=1.0 for BS (global 0.0) distinguishes attempts vs swaps,
    # and class_desat_prob=1.0 applies only to YLC outside cooldown.
    tf_active = _CnnGruTrainTransform(
        64,
        IMAGENET_MEAN,
        IMAGENET_STD,
        aug_profile="v3_field",
        bg_pool_paths=[bg_img_path],
        bg_composite_prob=0.0,
        bg_composite_prob_by_class={"bacterial_spot": 1.0},
        class_desat_prob={"yellow_leaf_curl": 1.0},
    )
    ds = CnnGruImageDataset(data_dir, rows, tf_active)
    for i in range(len(ds)):
        _ = ds[i]
    stats = tf_active.get_stats()
    assert stats["bg_eligible_count"] == 2
    assert stats["bg_attempt_count"] == 2
    assert stats["bg_swapped_count"] == 1  # clean_bs swapped, noisy_bs skipped by border-std guard
    assert stats["desat_eligible_count"] == 1
    assert stats["desat_applied_count"] == 1

    tf_active.reset_stats()
    assert all(v == 0 for v in tf_active.get_stats().values())

    # 3. Cooldown disables both bg-composite and desat.
    tf_cd = _CnnGruTrainTransform(
        64,
        IMAGENET_MEAN,
        IMAGENET_STD,
        cooldown=True,
        aug_profile="v3_field",
        bg_pool_paths=[bg_img_path],
        bg_composite_prob=1.0,
        bg_composite_prob_by_class={"bacterial_spot": 1.0},
        class_desat_prob={"yellow_leaf_curl": 1.0},
    )
    ds_cd = CnnGruImageDataset(data_dir, rows, tf_cd)
    for i in range(len(ds_cd)):
        _ = ds_cd[i]
    assert all(v == 0 for v in tf_cd.get_stats().values())

    # 4. 1-arg eval callable compatibility in CnnGruImageDataset is preserved.
    called_eval = 0

    def _eval_one_arg(img: Image.Image) -> torch.Tensor:
        nonlocal called_eval
        called_eval += 1
        return torch.zeros((3, 64, 64), dtype=torch.float32)

    ds_eval = CnnGruImageDataset(data_dir, rows, _eval_one_arg)
    _ = ds_eval[0]
    assert called_eval == 1

    # 5. Multiprocessing DataLoader (num_workers=1) aggregates non-zero aug_flags cleanly.
    from torch.utils.data import DataLoader

    tf_mp = _CnnGruTrainTransform(
        64,
        IMAGENET_MEAN,
        IMAGENET_STD,
        aug_profile="v3_field",
        bg_pool_paths=[bg_img_path],
        bg_composite_prob=0.0,
        bg_composite_prob_by_class={"bacterial_spot": 1.0},
        class_desat_prob={"yellow_leaf_curl": 1.0},
    )
    ds_mp = CnnGruImageDataset(
        data_dir, rows, tf_mp, return_domain_id=True, return_aug_flags=True
    )
    loader_mp = DataLoader(ds_mp, batch_size=3, shuffle=False, num_workers=1)
    mp_totals = [0, 0, 0, 0, 0]
    for _px, _y, _dom, flags in loader_mp:
        for idx_f, val_f in enumerate(flags.sum(dim=0).tolist()):
            mp_totals[idx_f] += int(val_f)
    assert mp_totals == [2, 2, 1, 1, 1]
    assert all(v == 0 for v in tf_mp.get_stats().values())  # main-process copy stays 0 under worker spawn


def test_val_select_eb_metrics_and_guardrail() -> None:
    """Verify all 8 *_nonlab_eb metrics, guardrail map registration, fruit config, and [0, 1] bounds."""
    assert _GUARDRAIL_METRIC_MAP["min_eb_nonlab_precision"] == "precision_nonlab_eb"
    assert _GUARDRAIL_METRIC_MAP["min_eb_nonlab_f1"] == "f1_nonlab_eb"

    rows = [
        # Non-lab positives: 2 EB TP, 1 EB FN (gt=EB, pred=SLS), 1 EB FP (gt=BS, pred=EB), 1 healthy TP
        {"class_id": "early_blight", "domain": "field", "source": "s1"},
        {"class_id": "early_blight", "domain": "field", "source": "s1"},
        {"class_id": "early_blight", "domain": "greenhouse", "source": "s2"},
        {"class_id": "bacterial_spot", "domain": "field", "source": "s1"},
        {"class_id": "healthy", "domain": "field", "source": "s1"},
        # Controlled and negative rows MUST be excluded from *_nonlab_eb counts.
        {"class_id": "early_blight", "domain": "controlled", "source": "pv"},
        {"class_id": "not_tomato_leaf", "domain": "other", "source": "neg"},
    ]
    preds = [
        "early_blight",
        "early_blight",
        "septoria_leaf_spot",
        "early_blight",
        "healthy",
        "early_blight",
        "early_blight",
    ]
    m = _compute_val_select_metrics(rows, preds, classes=CLASSES, s_select_version="v3")
    assert m["support_nonlab_eb"] == 3
    assert m["tp_nonlab_eb"] == 2
    assert m["fp_nonlab_eb"] == 1
    assert m["fn_nonlab_eb"] == 1
    assert m["pred_nonlab_eb"] == 3
    assert m["precision_nonlab_eb"] == pytest.approx(2.0 / 3.0)
    assert m["recall_nonlab_eb"] == pytest.approx(2.0 / 3.0)
    assert m["f1_nonlab_eb"] == pytest.approx(2.0 / 3.0)

    # 0 EB predictions -> precision == 0.0, recall == 0.0, f1 == 0.0.
    preds_no_eb = ["healthy"] * len(rows)
    m0 = _compute_val_select_metrics(rows, preds_no_eb, classes=CLASSES, s_select_version="v3")
    assert m0["pred_nonlab_eb"] == 0
    assert m0["tp_nonlab_eb"] == 0
    assert m0["fp_nonlab_eb"] == 0
    assert m0["fn_nonlab_eb"] == 3
    assert m0["precision_nonlab_eb"] == 0.0
    assert m0["recall_nonlab_eb"] == 0.0
    assert m0["f1_nonlab_eb"] == 0.0

    # Fruit config (early_blight missing from classes) -> precision/recall/f1 == 1.0, counts == 0.
    fruit_rows = [
        {"class_id": "fruit_healthy", "domain": "field", "source": "s1"},
        {"class_id": "not_tomato_fruit", "domain": "other", "source": "neg"},
    ]
    mf = _compute_val_select_metrics(
        fruit_rows, ["fruit_healthy", "not_tomato_fruit"], classes=FRUIT
    )
    assert mf["precision_nonlab_eb"] == 1.0
    assert mf["recall_nonlab_eb"] == 1.0
    assert mf["f1_nonlab_eb"] == 1.0
    assert mf["support_nonlab_eb"] == 0
    assert mf["tp_nonlab_eb"] == 0
    assert mf["fp_nonlab_eb"] == 0
    assert mf["fn_nonlab_eb"] == 0
    assert mf["pred_nonlab_eb"] == 0

    # Guardrail evaluation with min_eb_nonlab_precision & min_eb_nonlab_f1 (including missing metric).
    assert selection_key(m, guardrail_thresholds={"min_eb_nonlab_precision": 0.65, "min_eb_nonlab_f1": 0.65})[0] is True
    assert selection_key(m, guardrail_thresholds={"min_eb_nonlab_precision": 0.70})[0] is False
    assert selection_key({"s_select": 0.5}, guardrail_thresholds={"min_eb_nonlab_precision": 0.50})[0] is False

    # Fail-closed bounds: < 0.0, > 1.0, bool, NaN all raise ValueError.
    for bad_thr in (-0.01, 1.01, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Invalid guardrail threshold"):
            selection_key(m, guardrail_thresholds={"min_eb_nonlab_precision": bad_thr})


def test_v4_1_run_config_compat_and_resume_guard(tmp_path: Path) -> None:
    """Verify default v4 args omit v4.1 run_config keys, non-default v4.1 knobs guard resume, and registration decodes all v4.1 fields."""
    manifest_csv, data_dir = _write_fruit_manifest(
        tmp_path, classes=FRUIT, train_per_class=2, val_per_class=1
    )

    # 1. Default v4 args must NOT add any new v4.1 keys to run_config in last.pt.
    out_v4 = tmp_path / "v4_compat"
    p_v4 = train_cnn_gru(
        manifest_csv,
        data_dir,
        out_v4,
        architecture="resnet50",
        use_gru_head=False,
        size=64,
        epochs=2,
        stage1_epochs=1,
        cooldown_epochs=1,
        samples=4,
        batch_size=2,
        workers=0,
        device_name="cpu",
        classes=FRUIT,
        stop_after_epoch=1,
    )
    assert p_v4["status"] == "paused"
    ckpt_v4 = torch.load(out_v4 / "last.pt", map_location="cpu", weights_only=True)
    v4_1_keys = {
        "per_class_caps",
        "per_class_max_domain_shares",
        "per_class_max_source_share",
        "source_cap_transfer_order",
        "hard_pair_reduction",
        "hard_pair_weights",
        "bg_composite_prob_by_class",
        "class_desat_prob",
    }
    assert v4_1_keys.isdisjoint(set(ckpt_v4["run"].keys()))

    # 2. Non-default v4.1 knobs record in run_config, resume cleanly with identical config,
    # and reject resume with ValueError if any v4.1 knob changes.
    out_v41 = tmp_path / "v41_resume"
    v41_kwargs: dict[str, Any] = {
        "architecture": "resnet50",
        "use_gru_head": False,
        "size": 64,
        "epochs": 2,
        "stage1_epochs": 1,
        "cooldown_epochs": 1,
        "aug_profile": "v3_field",
        "samples": 4,
        "batch_size": 2,
        "workers": 0,
        "device_name": "cpu",
        "classes": FRUIT,
        "per_class_caps": {"fruit_mold": {"field": 1.2}},
        "per_class_max_domain_shares": {"fruit_mold": {"field": 0.9}},
        "per_class_max_source_share": {"fruit_mold": 0.4},
        "source_cap_transfer_order": ("other", "greenhouse", "field", "controlled"),
        "hard_pairs": (("fruit_mold", "fruit_sunburn"),),
        "hard_pair_reduction": "batch_mean",
        "hard_pair_weights": (0.12,),
        "bg_composite_prob_by_class": {"fruit_mold": 0.35},
        "class_desat_prob": {"fruit_sunburn": 0.25},
    }
    p1 = train_cnn_gru(manifest_csv, data_dir, out_v41, stop_after_epoch=1, **v41_kwargs)
    assert p1["status"] == "paused"
    assert "aug_stats" in p1["history"][0]
    ckpt_v41 = torch.load(out_v41 / "last.pt", map_location="cpu", weights_only=True)
    assert v4_1_keys <= set(ckpt_v41["run"].keys())

    # Mutating any v4.1 knob must fail resume with ValueError.
    with pytest.raises(ValueError, match="Checkpoint run configuration differs"):
        train_cnn_gru(
            manifest_csv,
            data_dir,
            out_v41,
            **{**v41_kwargs, "hard_pair_weights": (0.15,)},
        )
    with pytest.raises(ValueError, match="Checkpoint run configuration differs"):
        train_cnn_gru(
            manifest_csv,
            data_dir,
            out_v41,
            **{**v41_kwargs, "class_desat_prob": {"fruit_sunburn": 0.30}},
        )

    # Identical v4.1 config resumes and completes cleanly.
    res_done = train_cnn_gru(manifest_csv, data_dir, out_v41, **v41_kwargs)
    assert res_done["status"] == "completed"

    # 3. _resolve_registration_experiment decodes all v4.1 fields.
    payload = _fruit_registration_payload()
    payload["experiments"]["F0"].update(
        {
            "per_class_caps": {"fruit_mold": {"field": 1.2}},
            "per_class_max_domain_shares": {"fruit_mold": {"field": 0.9}},
            "per_class_max_source_share": {"fruit_mold": 0.4},
            "source_cap_transfer_order": ["other", "greenhouse", "field", "controlled"],
            "hard_pairs": [["fruit_mold", "fruit_sunburn"]],
            "hard_pair_reduction": "batch_mean",
            "hard_pair_weights": [0.12],
            "bg_composite_prob_by_class": {"fruit_mold": 0.35},
            "class_desat_prob": {"fruit_sunburn": 0.25},
        }
    )
    reg_path = tmp_path / "reg_v41.json"
    reg_path.write_text(json.dumps(payload), encoding="utf-8")
    resolved = _resolve_registration_experiment(reg_path, "F0", data_root=tmp_path)
    assert resolved["per_class_caps"] == {"fruit_mold": {"field": 1.2}}
    assert resolved["per_class_max_domain_shares"] == {"fruit_mold": {"field": 0.9}}
    assert resolved["per_class_max_source_share"] == {"fruit_mold": 0.4}
    assert resolved["source_cap_transfer_order"] == ("other", "greenhouse", "field", "controlled")
    assert resolved["hard_pair_reduction"] == "batch_mean"
    assert resolved["hard_pair_weights"] == (0.12,)
    assert resolved["bg_composite_prob_by_class"] == {"fruit_mold": 0.35}
    assert resolved["class_desat_prob"] == {"fruit_sunburn": 0.25}


def test_guardrail_rejects_missing_or_nan_metric_even_when_threshold_zero() -> None:
    """MINOR #3 regression: missing/NaN metric must fail closed even when guardrail threshold == 0.0."""
    base_metrics = {
        "s_select": 0.80,
        "recall_nonlab_healthy": 0.90,
        "precision_nonlab_bs": 0.80,
        "recall_negative": 0.95,
        "support_nonlab_bs": 30,
    }
    # Missing precision_nonlab_eb with threshold 0.0 MUST FAIL
    missing_key = selection_key(
        base_metrics,
        guardrail_thresholds={"min_eb_nonlab_precision": 0.0},
    )
    assert missing_key[0] is False

    # NaN precision_nonlab_eb with threshold 0.0 MUST FAIL
    nan_key = selection_key(
        {**base_metrics, "precision_nonlab_eb": float("nan")},
        guardrail_thresholds={"min_eb_nonlab_precision": 0.0},
    )
    assert nan_key[0] is False

    # Explicit finite 0.0 precision_nonlab_eb with threshold 0.0 MUST PASS
    present_key = selection_key(
        {**base_metrics, "precision_nonlab_eb": 0.0},
        guardrail_thresholds={"min_eb_nonlab_precision": 0.0},
    )
    assert present_key[0] is True


def test_train_records_save_checkpoint_and_drive_mirror_seconds(tmp_path: Path) -> None:
    """Phase 3 Pilot Stop Gate timing: history.json (local + Drive) persists save_checkpoint_seconds & drive_mirror_seconds."""
    data_dir = tmp_path / "data"
    rows: list[dict[str, str]] = []
    tiny_classes = ("bacterial_spot", "healthy", "not_tomato_leaf")
    for split in ("train", "val_select", "val_calib"):
        for ci, cls_name in enumerate(tiny_classes):
            for idx in range(2):
                rel = f"imgs/{split}_{cls_name}_{idx}.jpg"
                p = data_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 32), color=(40 + ci * 70, 80, 60)).save(p)
                rows.append(
                    {
                        "path": rel,
                        "class_id": cls_name,
                        "group": f"{split}:{cls_name}:{idx}",
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "split": split,
                        "source": "synth",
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

    out_dir = tmp_path / "out"
    drive_dir = tmp_path / "drive"
    res = train_cnn_gru(
        manifest,
        data_dir,
        out_dir,
        architecture="resnet50",
        use_gru_head=False,
        hidden_dim=16,
        proj_dim=32,
        pretrained_weights=None,
        size=32,
        epochs=2,
        stage1_epochs=1,
        cooldown_epochs=1,
        samples=6,
        batch_size=3,
        workers=0,
        classes=tiny_classes,
        stop_after_epoch=1,
        drive_dir=drive_dir,
    )
    assert res["status"] == "paused"
    for hist_path in (out_dir / "history.json", drive_dir / "history.json"):
        assert hist_path.is_file()
        hist = json.loads(hist_path.read_text(encoding="utf-8"))
        assert len(hist) == 1
        ep1 = hist[0]
        for key in ("epoch_seconds", "save_checkpoint_seconds", "drive_mirror_seconds"):
            val = ep1[key]
            assert isinstance(val, (int, float)) and not isinstance(val, bool)
            assert math.isfinite(val) and val >= 0.0


def test_train_cnn_gru_one_view_exports_and_loads_cleanly(tmp_path: Path) -> None:
    """OshiTomato_v1 1-view contract: train/calib/export with test_time_horizontal_flip=False."""
    from ai.cnn_gru_inference import CnnGruPredictor, validate_cnn_gru_export

    data_dir = tmp_path / "data"
    rows: list[dict[str, str]] = []
    tiny_classes = ("bacterial_spot", "healthy", "not_tomato_leaf")
    for split in ("train", "val_select", "val_calib"):
        for ci, cls_name in enumerate(tiny_classes):
            for idx in range(2):
                rel = f"imgs/{split}_{cls_name}_{idx}.jpg"
                p = data_dir / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 32), color=(40 + ci * 70, 80, 60)).save(p)
                rows.append(
                    {
                        "path": rel,
                        "class_id": cls_name,
                        "group": f"{split}:{cls_name}:{idx}",
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "split": split,
                        "source": "synth",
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

    out_dir = tmp_path / "out_1v"
    res = train_cnn_gru(
        manifest,
        data_dir,
        out_dir,
        architecture="resnet50",
        use_gru_head=False,
        hidden_dim=16,
        proj_dim=32,
        pretrained_weights=None,
        size=64,
        epochs=2,
        stage1_epochs=1,
        cooldown_epochs=1,
        samples=6,
        batch_size=3,
        workers=0,
        classes=tiny_classes,
        test_time_horizontal_flip=False,
    )
    assert res["calibration"] is not None
    meta = validate_cnn_gru_export(out_dir / "model", class_ids=tiny_classes)
    assert meta["test_time_horizontal_flip"] is False
    pred = CnnGruPredictor(out_dir / "model", class_ids=tiny_classes).predict(
        Image.new("RGB", (64, 64), (100, 120, 80))
    )
    assert len(pred.top_k) == 2







