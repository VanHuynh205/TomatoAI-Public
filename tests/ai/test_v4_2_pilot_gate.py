"""Unit and cached-logit integration tests for G2-Leaf v4.2 Option (c) pilot gate evaluator."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from numpy.typing import NDArray
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "docs/progress/2026-12-03-g2-leaf-v4-2"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import eval_v4_2_pilot_gate as pg

from ai.cnn_gru_model import IMAGENET_MEAN, IMAGENET_STD, cnn_gru_eval_transform
from ai.dinov3_field import CLASSES

V4_1_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/manifests/train-val-calib-v4-1.csv"
V4_2_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v4-2-20261203/manifests/train-val-calib-v4-2.csv"
FRESH_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v4-2-20261203/manifests/eval-fresh-v4-2-supp.csv"
OOS_MANIFEST = REPO_ROOT / ".scratch/g2-leaf-v4-2-20261203/manifests/oos-stress-inat-spots.csv"

CACHE_V4_VAL = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/hold-diag/cache/v4_ep30_ema_val_select_v4_1.npy"
CACHE_V4_1_VAL = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/hold-diag/cache/v4_1_ep30_ema_val_select_v4_1.npy"
CACHE_V4_FRESH = REPO_ROOT / ".scratch/g2-leaf-v4-2-20261203/cache/v4_ep30_ema_eval_fresh_v4_2_supp.npy"
CACHE_V4_1_FRESH = REPO_ROOT / ".scratch/g2-leaf-v4-2-20261203/cache/v4_1_ep30_ema_eval_fresh_v4_2_supp.npy"
CACHE_V4_1_CALIB = REPO_ROOT / ".scratch/g2-leaf-v4-1-20261201/hold-diag/cache/v4_1_ep30_ema_val_calib.npy"

REF_VAL_JSON = (
    REPO_ROOT
    / "docs/progress/2026-12-01-g2-leaf-v4-1/hold-evidence/val-select-head-to-head-v4-vs-v4-1.json"
)
REF_FRESH_JSON = REPO_ROOT / "docs/progress/2026-12-03-g2-leaf-v4-2/v4-2-fresh-baselines.json"


def _make_val_summary(
    *,
    bs_tp: int = 4,
    bs_fp: int = 16,
    bs_fn: int = 25,
    bs_prec: float | None = None,
    bs_f1: float | None = None,
    healthy_nl_recall: float = 0.90,
    neg_recall: float = 0.96,
    lb_recall: float = 0.80,
    lm_recall: float = 0.85,
    eb_fp_all: int = 60,
    eb_fp_nonlab: int = 50,
) -> dict[str, Any]:
    bs_pred = bs_tp + bs_fp
    bs_sup = bs_tp + bs_fn
    prec = (bs_tp / bs_pred if bs_pred else 0.0) if bs_prec is None else bs_prec
    rec = bs_tp / bs_sup if bs_sup else 0.0
    f1 = (2.0 * bs_tp / (bs_sup + bs_pred) if (bs_sup + bs_pred) else 0.0) if bs_f1 is None else bs_f1
    return {
        "metrics": {
            "recall_nonlab_healthy": healthy_nl_recall,
            "recall_negative": neg_recall,
            "precision_nonlab_bs": prec,
            "recall_nonlab_bs": rec,
            "f1_nonlab_bs": f1,
            "fp_nonlab_eb": eb_fp_nonlab,
        },
        "nonlab_bs_confusion": {
            "support": bs_sup,
            "pred_count": bs_pred,
            "tp": bs_tp,
            "fp": bs_fp,
            "fn": bs_fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "pred_dist": {},
            "per_source": {},
        },
        "per_class_all": {
            "late_blight": {"support": 91, "recall": lb_recall},
            "leaf_mold": {"support": 220, "recall": lm_recall},
            "early_blight": {"support": 226, "fp": eb_fp_all},
            "not_tomato_leaf": {"support": 175, "recall": neg_recall},
        },
    }


def _make_fresh_summary(
    *,
    clean_tp: int = 3,
    stamp_tp: int = 0,
    clean_n: int = 6,
    mean_margin: float = -3.0,
    bs_fp: int = 13,
    khet_neg_recall: float = 0.82,
    lm_tp: int = 28,
    lb_tp: int = 4,
) -> dict[str, Any]:
    all_tp = clean_tp + stamp_tp
    return {
        "negative_raw_recall": khet_neg_recall,
        "per_class": {
            "bacterial_spot": {"support": 16, "tp": all_tp, "fp": bs_fp},
            "leaf_mold": {"support": 41, "tp": lm_tp},
            "late_blight": {"support": 8, "tp": lb_tp},
        },
        "bacterial_spot_breakdown": {
            "all_16": {
                "n": 16,
                "tp": all_tp,
                "recall": all_tp / 16.0,
                "mean_bs_margin": round(mean_margin, 6),
                "mean_bs_margin_exact": mean_margin,
            },
            "clean_zero_stamp": {
                "n": clean_n,
                "tp": clean_tp,
                "recall": clean_tp / clean_n if clean_n else 0.0,
            },
            "corner_id_stamp": {"n": 10, "tp": stamp_tp, "recall": stamp_tp / 10.0},
        },
    }


def _baseline_go_pair() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    ctrl_val = _make_val_summary(bs_tp=4, bs_fp=16, bs_fn=25, bs_f1=0.16, bs_prec=0.20)
    treat_val = _make_val_summary(bs_tp=6, bs_fp=14, bs_fn=23, bs_f1=0.20, bs_prec=0.30)
    ctrl_fresh = _make_fresh_summary(clean_tp=3, stamp_tp=0, mean_margin=-3.0, bs_fp=13)
    treat_fresh = _make_fresh_summary(clean_tp=4, stamp_tp=0, mean_margin=-2.8, bs_fp=14)
    return ctrl_val, treat_val, ctrl_fresh, treat_fresh


def _write_logits_with_meta(
    path: Path,
    arr: NDArray[np.float64],
    rows: list[dict[str, str]],
    *,
    experiment: str,
    epoch: int,
    checkpoint_sha256: str,
    manifest_sha256: str,
    overrides: dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    meta: dict[str, Any] = {
        "experiment": experiment,
        "epoch": epoch,
        "checkpoint_sha256": checkpoint_sha256,
        "manifest_sha256": manifest_sha256,
        "split_order_hash": pg.compute_split_order_hash(rows),
        "input_size": 384,
        "tta": "2view_hflip_fp32",
        "shape": [len(rows), len(CLASSES)],
        "npy_sha256": pg.sha256_file(path),
    }
    if overrides:
        meta.update(overrides)
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return path


def test_gate_go_via_f1_and_fresh_tp() -> None:
    ctrl_val, treat_val, ctrl_fresh, treat_fresh = _baseline_go_pair()
    res = pg.evaluate_pilot_gates(ctrl_val, treat_val, ctrl_fresh, treat_fresh)
    assert res["verdict"] == "GO"
    assert res["failed_checks"] == []
    assert res["primary_gate_1"]["passed"] is True
    assert res["primary_gate_1"]["f1_gain_passed"] is True
    assert res["primary_gate_2"]["passed"] is True
    assert res["primary_gate_2"]["gain_or_margin_tiebreaker"]["tp_gain_passed"] is True


def test_gate_go_via_tp_precision_and_margin_tiebreaker() -> None:
    ctrl_val = _make_val_summary(bs_tp=4, bs_fp=16, bs_fn=25, bs_f1=0.16, bs_prec=0.20)
    treat_val = _make_val_summary(bs_tp=6, bs_fp=24, bs_fn=23, bs_f1=0.18, bs_prec=0.20)
    ctrl_fresh = _make_fresh_summary(clean_tp=3, stamp_tp=0, mean_margin=-3.00, bs_fp=13)
    treat_fresh = _make_fresh_summary(clean_tp=3, stamp_tp=0, mean_margin=-2.75, bs_fp=16)

    res = pg.evaluate_pilot_gates(ctrl_val, treat_val, ctrl_fresh, treat_fresh)
    assert res["verdict"] == "GO"
    assert res["primary_gate_1"]["f1_gain_passed"] is False
    assert res["primary_gate_1"]["tp_and_non_decreasing_precision_passed"] is True
    assert res["primary_gate_2"]["gain_or_margin_tiebreaker"]["tp_gain_passed"] is False
    assert res["primary_gate_2"]["gain_or_margin_tiebreaker"]["margin_tiebreaker_passed"] is True
    assert res["primary_gate_2"]["fresh_bs_fp_cap"]["passed"] is True


def test_gate_1_fails_when_tp_gain_has_lower_precision_and_small_f1() -> None:
    ctrl_val, _, ctrl_fresh, treat_fresh = _baseline_go_pair()
    treat_val = _make_val_summary(bs_tp=6, bs_fp=25, bs_fn=23, bs_f1=0.189, bs_prec=0.19)
    res = pg.evaluate_pilot_gates(ctrl_val, treat_val, ctrl_fresh, treat_fresh)
    assert res["verdict"] == "NO_GO"
    assert res["primary_gate_1"]["passed"] is False
    assert res["failed_checks"] == ["primary_gate_1.val_select_nonlab_bs"]


def test_gate_2_clean_zero_stamp_drop_vetoes_even_when_stamped_rises() -> None:
    ctrl_val, treat_val, ctrl_fresh, _ = _baseline_go_pair()
    treat_fresh = _make_fresh_summary(clean_tp=2, stamp_tp=4, mean_margin=-1.0, bs_fp=13)
    res = pg.evaluate_pilot_gates(ctrl_val, treat_val, ctrl_fresh, treat_fresh)
    assert res["verdict"] == "NO_GO"
    assert res["primary_gate_2"]["passed"] is False
    assert res["primary_gate_2"]["clean_zero_stamp_non_regression"]["passed"] is False
    assert res["primary_gate_2"]["clean_zero_stamp_non_regression"]["veto"] is True
    assert res["primary_gate_2"]["pooled_16_non_regression"]["passed"] is True
    assert "primary_gate_2.clean_zero_stamp_non_regression" in res["failed_checks"]


def test_gate_2_clean_zero_stamp_empty_slice_raises() -> None:
    ctrl_val, treat_val, ctrl_fresh, _ = _baseline_go_pair()
    ctrl_fresh_empty = _make_fresh_summary(clean_tp=0, stamp_tp=0, clean_n=0)
    treat_fresh_empty = _make_fresh_summary(clean_tp=0, stamp_tp=1, clean_n=0)
    with pytest.raises(ValueError, match="clean_zero_stamp"):
        pg.evaluate_pilot_gates(ctrl_val, treat_val, ctrl_fresh_empty, treat_fresh_empty)
    with pytest.raises(ValueError, match="clean_zero_stamp"):
        pg.evaluate_pilot_gates(ctrl_val, treat_val, ctrl_fresh, treat_fresh_empty)


def test_gate_2_fresh_bs_fp_cap_exceeded_fails() -> None:
    ctrl_val, treat_val, ctrl_fresh, treat_fresh = _baseline_go_pair()
    treat_fresh["per_class"]["bacterial_spot"]["fp"] = 17
    res = pg.evaluate_pilot_gates(ctrl_val, treat_val, ctrl_fresh, treat_fresh)
    assert res["verdict"] == "NO_GO"
    assert res["primary_gate_2"]["fresh_bs_fp_cap"]["passed"] is False
    assert res["failed_checks"] == ["primary_gate_2.fresh_bs_fp_cap"]


def test_gate_2_margin_plus_024_and_unrounded_0249996_fail() -> None:
    ctrl_val, treat_val, ctrl_fresh, _ = _baseline_go_pair()
    treat_024 = _make_fresh_summary(clean_tp=3, stamp_tp=0, mean_margin=-2.76, bs_fp=13)
    res_024 = pg.evaluate_pilot_gates(ctrl_val, treat_val, ctrl_fresh, treat_024)
    assert res_024["verdict"] == "NO_GO"
    assert res_024["failed_checks"] == ["primary_gate_2.gain_or_margin_tiebreaker"]

    # End-to-end score_fresh_supp -> evaluate_pilot_gates: exact delta 0.2499996 rounds to 0.250000
    # at 6 decimals but MUST FAIL unrounded comparison against 0.25!
    rows = [
        {"path": "a.jpg", "class_id": "bacterial_spot", "source": "uc_ipm", "qa_flag": "clean_zero_stamp"},
        {"path": "b.jpg", "class_id": "not_tomato_leaf", "source": "khetleaf", "qa_flag": ""},
        {"path": "c.jpg", "class_id": "leaf_mold", "source": "ext", "qa_flag": ""},
        {"path": "d.jpg", "class_id": "late_blight", "source": "ext", "qa_flag": ""},
    ]
    ctrl_l = np.full((4, len(CLASSES)), -5.0, dtype=np.float64)
    ctrl_l[0, pg.CLASS_TO_IDX["early_blight"]] = 0.0
    ctrl_l[0, pg.CLASS_TO_IDX["bacterial_spot"]] = -1.0  # exact margin = -1.0
    ctrl_l[1, pg.NEG_IDX] = 5.0
    ctrl_l[2, pg.CLASS_TO_IDX["leaf_mold"]] = 5.0
    ctrl_l[3, pg.CLASS_TO_IDX["late_blight"]] = 5.0

    treat_l = ctrl_l.copy()
    treat_l[0, pg.CLASS_TO_IDX["bacterial_spot"]] = -0.7500004  # exact delta = +0.2499996

    sf_ctrl = pg.score_fresh_supp(rows, ctrl_l)
    sf_treat = pg.score_fresh_supp(rows, treat_l)
    assert sf_ctrl["bacterial_spot_breakdown"]["all_16"]["mean_bs_margin"] == -1.0
    assert sf_treat["bacterial_spot_breakdown"]["all_16"]["mean_bs_margin"] == -0.75
    res_unrounded = pg.evaluate_pilot_gates(ctrl_val, treat_val, sf_ctrl, sf_treat)
    assert res_unrounded["verdict"] == "NO_GO"
    assert res_unrounded["primary_gate_2"]["gain_or_margin_tiebreaker"]["margin_tiebreaker_passed"] is False
    assert res_unrounded["failed_checks"] == ["primary_gate_2.gain_or_margin_tiebreaker"]


@pytest.mark.parametrize(
    ("guardrail_name", "mutate"),
    [
        ("val_select_healthy_nonlab_recall", lambda cv, tv, cf, tf: tv["metrics"].__setitem__("recall_nonlab_healthy", 0.879)),
        (
            "val_select_healthy_nonlab_recall",
            lambda cv, tv, cf, tf: (
                cv["metrics"].__setitem__("recall_nonlab_healthy", 0.83),
                tv["metrics"].__setitem__("recall_nonlab_healthy", 0.819),
            ),
        ),
        ("val_select_negative_raw_recall", lambda cv, tv, cf, tf: tv["metrics"].__setitem__("recall_negative", 0.944)),
        ("fresh_khetleaf_negative_raw_recall", lambda cv, tv, cf, tf: tf.__setitem__("negative_raw_recall", 0.799)),
        ("val_select_late_blight_recall", lambda cv, tv, cf, tf: tv["per_class_all"]["late_blight"].__setitem__("recall", 0.779)),
        ("val_select_leaf_mold_recall", lambda cv, tv, cf, tf: tv["per_class_all"]["leaf_mold"].__setitem__("recall", 0.829)),
        ("fresh_leaf_mold_tp", lambda cv, tv, cf, tf: tf["per_class"]["leaf_mold"].__setitem__("tp", 25)),
        ("fresh_late_blight_tp", lambda cv, tv, cf, tf: tf["per_class"]["late_blight"].__setitem__("tp", 1)),
        ("val_select_eb_fp_cap", lambda cv, tv, cf, tf: tv["per_class_all"]["early_blight"].__setitem__("fp", 64)),
    ],
)
def test_each_guardrail_fails_individually(guardrail_name: str, mutate: Any) -> None:
    ctrl_val, treat_val, ctrl_fresh, treat_fresh = _baseline_go_pair()
    ctrl_val = copy.deepcopy(ctrl_val)
    treat_val = copy.deepcopy(treat_val)
    ctrl_fresh = copy.deepcopy(ctrl_fresh)
    treat_fresh = copy.deepcopy(treat_fresh)
    mutate(ctrl_val, treat_val, ctrl_fresh, treat_fresh)

    res = pg.evaluate_pilot_gates(ctrl_val, treat_val, ctrl_fresh, treat_fresh)
    assert res["verdict"] == "NO_GO"
    assert res["guardrails"][guardrail_name]["passed"] is False
    assert res["failed_checks"] == [f"guardrail.{guardrail_name}"]
    assert "treat_fp_nonlab_eb" in res["guardrails"]["val_select_eb_fp_cap"]


def test_validate_precomputed_logits_meta_rejects_all_tampering(tmp_path: Path) -> None:
    rows = [
        {"path": r"a\b.jpg", "sha256": "1" * 64, "class_id": "bacterial_spot"},
        {"path": "c/d.jpg", "sha256": "2" * 64, "class_id": "healthy"},
    ]
    arr = np.zeros((2, len(CLASSES)), dtype=np.float64)
    m_sha = "m" * 64
    c_sha = "a" * 64

    good = _write_logits_with_meta(
        tmp_path / "good.npy",
        arr,
        rows,
        experiment="G2_v4_2_ctrl_v4base",
        epoch=8,
        checkpoint_sha256=c_sha,
        manifest_sha256=m_sha,
    )
    meta = pg.validate_precomputed_logits_meta(
        good,
        rows,
        expected_experiment="G2_v4_2_ctrl_v4base",
        expected_epoch=8,
        expected_manifest_sha=m_sha,
    )
    assert meta["checkpoint_sha256"] == c_sha

    # Missing sibling .meta.json
    no_meta = tmp_path / "no_meta.npy"
    np.save(no_meta, arr)
    with pytest.raises(ValueError, match="Missing sibling metadata"):
        pg.validate_precomputed_logits_meta(
            no_meta, rows, expected_experiment="G2_v4_2_ctrl_v4base", expected_epoch=8, expected_manifest_sha=m_sha
        )

    bad_cases: list[tuple[str, dict[str, Any], str]] = [
        ("wrong_arm", {"experiment": "G2_v4_2_treat_bs_loss"}, "experiment"),
        ("wrong_epoch", {"epoch": 16}, "epoch"),
        ("bool_epoch", {"epoch": True}, "epoch"),
        ("bad_ckpt_sha", {"checkpoint_sha256": "not-hex"}, "checkpoint_sha256"),
        ("wrong_manifest", {"manifest_sha256": "f" * 64}, "manifest_sha256"),
        ("wrong_order", {"split_order_hash": "e" * 64}, "split_order_hash"),
        ("wrong_tta", {"tta": "1view_fp16"}, "tta"),
        ("wrong_npy_sha", {"npy_sha256": "0" * 64}, "npy_sha256"),
    ]
    for name, overrides, pattern in bad_cases:
        p = _write_logits_with_meta(
            tmp_path / f"{name}.npy",
            arr,
            rows,
            experiment="G2_v4_2_ctrl_v4base",
            epoch=8,
            checkpoint_sha256=c_sha,
            manifest_sha256=m_sha,
            overrides=overrides,
        )
        with pytest.raises(ValueError, match=pattern):
            pg.validate_precomputed_logits_meta(
                p,
                rows,
                expected_experiment="G2_v4_2_ctrl_v4base",
                expected_epoch=8,
                expected_manifest_sha=m_sha,
            )


def test_collect_logits_exif_parity_sha_fail_closed_and_subset_caching(tmp_path: Path) -> None:
    arr = np.zeros((32, 64, 3), dtype=np.uint8)
    arr[:16, :, 0] = 250
    arr[16:, :, 2] = 220
    img = Image.fromarray(arr, mode="RGB")
    exif = Image.Exif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    raw_bytes = buf.getvalue()
    img_sha = hashlib.sha256(raw_bytes).hexdigest()

    tf = cnn_gru_eval_transform(64, IMAGENET_MEAN, IMAGENET_STD)
    with Image.open(io.BytesIO(raw_bytes)) as im_raw:
        t_exif = tf(im_raw)
        t_unoriented = tf(Image.fromarray(np.asarray(im_raw), mode="RGB"))
    assert not torch.allclose(t_exif, t_unoriented)

    class _ProbeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0
            self.register_buffer("bias", torch.zeros(len(CLASSES)))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            top = x[:, :, : x.shape[2] // 2, :].mean(dim=(2, 3))
            bot = x[:, :, x.shape[2] // 2 :, :].mean(dim=(2, 3))
            diff = top - bot
            out = torch.zeros((x.shape[0], len(CLASSES)), dtype=x.dtype, device=x.device)
            out[:, :3] = diff
            out[:, 3:6] = top
            out[:, 6:] = bot
            return out

    zip_path = tmp_path / "imgs.zip"
    rel_path = "ext/sample_exif.jpg"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(f"data/{rel_path}", raw_bytes)

    rows = [{"path": rel_path, "sha256": img_sha, "class_id": "bacterial_spot"}]
    model = _ProbeModel()
    cache_npy = tmp_path / "cache/probe.npy"
    logits = pg.collect_logits_cached(
        model,
        64,
        rows,
        checkpoint_sha256="a" * 64,
        manifest_sha256="b" * 64,
        cache_path=cache_npy,
        data_dir=tmp_path / "empty_disk",
        data_zip=zip_path,
        batch_size=4,
        experiment="G2_v4_2_ctrl_v4base",
        epoch=8,
    )
    assert model.calls == 2
    with torch.inference_mode():
        expected_x = torch.stack([t_exif]).to(dtype=torch.float32)
        expected_logits = (
            ((model(expected_x).float() + model(expected_x.flip(-1)).float()) * 0.5)
            .numpy()
            .astype(np.float64)
        )
        unoriented_x = torch.stack([t_unoriented]).to(dtype=torch.float32)
        unoriented_logits = (
            ((model(unoriented_x).float() + model(unoriented_x.flip(-1)).float()) * 0.5)
            .numpy()
            .astype(np.float64)
        )
    np.testing.assert_allclose(logits, expected_logits, rtol=0.0, atol=1e-12)
    assert not np.allclose(logits, unoriented_logits)

    # Subset key matching accepts Colab-style extra keys in .meta.json
    meta_path = cache_npy.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["npy_sha256"] == pg.sha256_file(cache_npy)
    meta["colab_extra_key"] = "ok"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    calls_before = model.calls
    logits_cached = pg.collect_logits_cached(
        model,
        64,
        rows,
        checkpoint_sha256="a" * 64,
        manifest_sha256="b" * 64,
        cache_path=cache_npy,
        data_dir=tmp_path / "empty_disk",
        data_zip=zip_path,
        batch_size=4,
        experiment="G2_v4_2_ctrl_v4base",
        epoch=8,
    )
    assert model.calls == calls_before
    np.testing.assert_array_equal(logits_cached, logits)

    # SHA-256 mismatch fails closed
    bad_rows = [{"path": rel_path, "sha256": "0" * 64, "class_id": "bacterial_spot"}]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pg.collect_logits_cached(
            model,
            64,
            bad_rows,
            checkpoint_sha256="a" * 64,
            manifest_sha256="b" * 64,
            data_zip=zip_path,
        )

    with Image.open(io.BytesIO(raw_bytes)) as im_check:
        assert ImageOps.exif_transpose(im_check).size == (32, 64)


def test_collect_logits_cache_invalidation_on_tamper_missing_sha_or_arm_epoch_conflict(
    tmp_path: Path,
) -> None:
    arr = np.full((32, 32, 3), 120, dtype=np.uint8)
    img_path = tmp_path / "disk/sample.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(img_path)
    img_sha = pg.sha256_file(img_path)
    rows = [{"path": "sample.png", "sha256": img_sha, "class_id": "bacterial_spot"}]

    class _ConstModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return torch.full((x.shape[0], len(CLASSES)), 1.5, dtype=x.dtype, device=x.device)

    model = _ConstModel()
    cache_npy = tmp_path / "cache/arm_split.npy"
    meta_path = cache_npy.with_suffix(".meta.json")
    kwargs: dict[str, Any] = {
        "checkpoint_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "cache_path": cache_npy,
        "data_dir": img_path.parent,
        "data_zip": None,
        "experiment": "G2_v4_2_ctrl_v4base",
        "epoch": 8,
    }
    clean = pg.collect_logits_cached(model, 64, rows, **kwargs)
    assert model.calls == 2

    # 1) Tampered .npy bytes -> cache miss & recompute restores clean values
    np.save(cache_npy, np.full((1, len(CLASSES)), -99.0, dtype=np.float64))
    recomputed = pg.collect_logits_cached(model, 64, rows, **kwargs)
    assert model.calls == 4
    np.testing.assert_array_equal(recomputed, clean)

    # 2) Dropped npy_sha256 in .meta.json -> cache miss & recompute
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.pop("npy_sha256")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    pg.collect_logits_cached(model, 64, rows, **kwargs)
    assert model.calls == 6

    # 3) Conflicting experiment in .meta.json -> cache miss & recompute
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["experiment"] = "G2_v4_2_treat_bs_loss"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    pg.collect_logits_cached(model, 64, rows, **kwargs)
    assert model.calls == 8

    # 4) Conflicting epoch in .meta.json -> cache miss & recompute
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["epoch"] = 16
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    pg.collect_logits_cached(model, 64, rows, **kwargs)
    assert model.calls == 10

    # 5) Calling without experiment/epoch when cached .meta.json has them -> cache miss & recompute
    pg.collect_logits_cached(
        model,
        64,
        rows,
        checkpoint_sha256="a" * 64,
        manifest_sha256="b" * 64,
        cache_path=cache_npy,
        data_dir=img_path.parent,
        data_zip=None,
    )
    assert model.calls == 12


def test_load_ema_checkpoint_weights_only_and_epoch_check(tmp_path: Path) -> None:
    from ai.cnn_gru_model import build_cnn_gru_model

    model_src = build_cnn_gru_model(
        architecture="convnext_tiny",
        class_count=len(CLASSES),
        proj_dim=64,
        hidden_dim=32,
        use_gru_head=True,
        stochastic_depth_prob=0.1,
        pretrained_weights=None,
    )
    ckpt_payload = {
        "epoch": 8,
        "ema_updates": 900,
        "ema_model": model_src.state_dict(),
        "run": {
            "architecture": "convnext_tiny",
            "size": 128,
            "proj_dim": 64,
            "hidden_dim": 32,
            "use_gru_head": True,
            "stochastic_depth_prob": 0.1,
            "hard_pairs": [[0, 4], [0, 1]],
            "hard_pair_weights": [0.2, 0.2],
            "hard_pair_reduction": "batch_mean",
            "hard_pair_weight": 0.0,
            "manifest_sha256": "c" * 64,
        },
    }
    ckpt_path = tmp_path / "last.pt"
    torch.save(ckpt_payload, ckpt_path)

    loaded, size, meta = pg.load_ema_checkpoint(ckpt_path, expected_epoch=8, device="cpu")
    assert size == 128
    assert meta["epoch"] == 8
    assert meta["ema_updates"] == 900
    assert meta["checkpoint_sha256"] == pg.sha256_file(ckpt_path)
    assert meta["run"]["hard_pair_reduction"] == "batch_mean"
    assert meta["run"]["hard_pair_weights"] == [0.2, 0.2]
    assert meta["run"]["manifest_sha256"] == "c" * 64
    assert not loaded.training

    with pytest.raises(ValueError, match="Expected epoch 16"):
        pg.load_ema_checkpoint(ckpt_path, expected_epoch=16, device="cpu")

    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"epoch": 8, "run": ckpt_payload["run"]}, bad_ckpt)
    with pytest.raises(ValueError, match="ema_model"):
        pg.load_ema_checkpoint(bad_ckpt, expected_epoch=8, device="cpu")


def test_evaluate_dual_calibration_synthetic() -> None:
    val_rows: list[dict[str, str]] = []
    val_logits_list: list[NDArray[np.float64]] = []
    for i in range(20):
        cls = CLASSES[i % (len(CLASSES) - 1)]
        val_rows.append(
            {
                "class_id": cls,
                "domain": "field" if i < 16 else "controlled",
                "source": "src_a" if i % 2 == 0 else "src_b",
            }
        )
        v = np.full(len(CLASSES), -2.0, dtype=np.float64)
        v[pg.CLASS_TO_IDX[cls]] = 4.0
        val_logits_list.append(v)
    for _ in range(10):
        val_rows.append({"class_id": "not_tomato_leaf", "domain": "field", "source": "neg_src"})
        v = np.full(len(CLASSES), -2.0, dtype=np.float64)
        v[pg.NEG_IDX] = 4.0
        val_logits_list.append(v)

    oos_rows = [
        {"class_id": "not_tomato_leaf", "domain": "field", "source": "inat", "pathogen_taxon": "Septoria apiicola"},
        {"class_id": "not_tomato_leaf", "domain": "field", "source": "inat", "pathogen_taxon": "Pseudoperonospora cubensis"},
    ]
    oos_logits = np.array(
        [
            [-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 3.0],
            [-1.0, 3.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
        ],
        dtype=np.float64,
    )
    out = pg.evaluate_dual_calibration(val_rows, np.stack(val_logits_list), oos_rows, oos_logits)
    assert out["revised_1592"]["n"] == 30
    assert out["original_1647"]["n"] == 32
    assert out["revised_1592"]["feasible"] is True
    assert out["oos_stress_55"]["all"]["n"] == 2
    assert out["oos_stress_55"]["all"]["raw_neg_tp"] == 1
    assert set(out["oos_stress_55"]["by_species"]) == {
        "Pseudoperonospora cubensis",
        "Septoria apiicola",
    }


def test_pilot_mode_cli_schema_dual_calib_and_cross_split_sha_checks(tmp_path: Path) -> None:
    required = [V4_2_MANIFEST, FRESH_MANIFEST, OOS_MANIFEST, pg.DEFAULT_REGISTRATION]
    if any(not p.is_file() for p in required):
        pytest.skip("Missing v4.2 manifests or registration-v4-2.json")

    val_rows = pg.load_csv_rows(V4_2_MANIFEST, split="val_select")
    fresh_rows = pg.load_csv_rows(FRESH_MANIFEST)
    calib_rows = pg.load_csv_rows(V4_2_MANIFEST, split="val_calib")
    oos_rows = pg.load_csv_rows(OOS_MANIFEST)

    tvc_sha = pg.sha256_file(V4_2_MANIFEST)
    fresh_sha = pg.sha256_file(FRESH_MANIFEST)
    oos_sha = pg.sha256_file(OOS_MANIFEST)
    ctrl_sha = "1" * 64
    treat_sha = "2" * 64

    def _perfect_logits(rows: list[dict[str, str]], *, drop_bs: int = 0) -> NDArray[np.float64]:
        arr = np.full((len(rows), len(CLASSES)), -3.0, dtype=np.float64)
        dropped = 0
        for i, r in enumerate(rows):
            cls = r["class_id"].strip()
            if cls == "bacterial_spot" and dropped < drop_bs:
                arr[i, pg.CLASS_TO_IDX["early_blight"]] = 3.0
                dropped += 1
            else:
                arr[i, pg.CLASS_TO_IDX[cls]] = 4.0
        return arr

    # Control misses 10 BS on val_select & 3 BS on fresh; Treatment misses 0 -> GO!
    c_val = _write_logits_with_meta(
        tmp_path / "c_val.npy", _perfect_logits(val_rows, drop_bs=10), val_rows,
        experiment="G2_v4_2_ctrl_v4base", epoch=8, checkpoint_sha256=ctrl_sha, manifest_sha256=tvc_sha,
    )
    c_fresh = _write_logits_with_meta(
        tmp_path / "c_fresh.npy", _perfect_logits(fresh_rows, drop_bs=3), fresh_rows,
        experiment="G2_v4_2_ctrl_v4base", epoch=8, checkpoint_sha256=ctrl_sha, manifest_sha256=fresh_sha,
    )
    c_calib = _write_logits_with_meta(
        tmp_path / "c_calib.npy", _perfect_logits(calib_rows), calib_rows,
        experiment="G2_v4_2_ctrl_v4base", epoch=8, checkpoint_sha256=ctrl_sha, manifest_sha256=tvc_sha,
    )
    c_oos = _write_logits_with_meta(
        tmp_path / "c_oos.npy", _perfect_logits(oos_rows), oos_rows,
        experiment="G2_v4_2_ctrl_v4base", epoch=8, checkpoint_sha256=ctrl_sha, manifest_sha256=oos_sha,
    )
    t_val = _write_logits_with_meta(
        tmp_path / "t_val.npy", _perfect_logits(val_rows), val_rows,
        experiment="G2_v4_2_treat_bs_loss", epoch=8, checkpoint_sha256=treat_sha, manifest_sha256=tvc_sha,
    )
    t_fresh = _write_logits_with_meta(
        tmp_path / "t_fresh.npy", _perfect_logits(fresh_rows), fresh_rows,
        experiment="G2_v4_2_treat_bs_loss", epoch=8, checkpoint_sha256=treat_sha, manifest_sha256=fresh_sha,
    )
    t_calib = _write_logits_with_meta(
        tmp_path / "t_calib.npy", _perfect_logits(calib_rows), calib_rows,
        experiment="G2_v4_2_treat_bs_loss", epoch=8, checkpoint_sha256=treat_sha, manifest_sha256=tvc_sha,
    )
    t_oos = _write_logits_with_meta(
        tmp_path / "t_oos.npy", _perfect_logits(oos_rows), oos_rows,
        experiment="G2_v4_2_treat_bs_loss", epoch=8, checkpoint_sha256=treat_sha, manifest_sha256=oos_sha,
    )

    out_json = tmp_path / "pilot_go.json"
    rc = pg.main(
        [
            "--ctrl-val-logits", str(c_val),
            "--ctrl-fresh-logits", str(c_fresh),
            "--ctrl-calib-logits", str(c_calib),
            "--ctrl-oos-logits", str(c_oos),
            "--treat-val-logits", str(t_val),
            "--treat-fresh-logits", str(t_fresh),
            "--treat-calib-logits", str(t_calib),
            "--treat-oos-logits", str(t_oos),
            "--output", str(out_json),
        ]
    )
    assert rc == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["verdict"] == "GO"
    assert report["gates"]["verdict"] == "GO"
    assert report["replay_mode"] is False
    assert report["expected_epoch"] == 8
    assert report["manifest_sha256"] == tvc_sha
    assert report["fresh_manifest_sha256"] == fresh_sha
    assert report["checkpoints"]["control"] == {
        "experiment": "G2_v4_2_ctrl_v4base",
        "epoch": 8,
        "checkpoint_sha256": ctrl_sha,
    }
    assert report["checkpoints"]["treatment"] == {
        "experiment": "G2_v4_2_treat_bs_loss",
        "epoch": 8,
        "checkpoint_sha256": treat_sha,
    }
    assert set(report["dual_calibration"]) == {"control", "treatment"}

    # Pilot mode MUST reject missing dual calibration logits on either arm
    with pytest.raises(ValueError, match="treat: provide"):
        pg.main(
            [
                "--ctrl-val-logits", str(c_val),
                "--ctrl-fresh-logits", str(c_fresh),
                "--ctrl-calib-logits", str(c_calib),
                "--ctrl-oos-logits", str(c_oos),
                "--treat-val-logits", str(t_val),
                "--treat-fresh-logits", str(t_fresh),
            ]
        )

    # Cross-split checkpoint_sha256 mismatch within same arm MUST fail
    t_fresh_mismatch = _write_logits_with_meta(
        tmp_path / "t_fresh_bad.npy", _perfect_logits(fresh_rows), fresh_rows,
        experiment="G2_v4_2_treat_bs_loss", epoch=8, checkpoint_sha256="9" * 64, manifest_sha256=fresh_sha,
    )
    with pytest.raises(ValueError, match="checkpoint_sha256 mismatch across splits"):
        pg.main(
            [
                "--ctrl-val-logits", str(c_val),
                "--ctrl-fresh-logits", str(c_fresh),
                "--ctrl-calib-logits", str(c_calib),
                "--ctrl-oos-logits", str(c_oos),
                "--treat-val-logits", str(t_val),
                "--treat-fresh-logits", str(t_fresh_mismatch),
                "--treat-calib-logits", str(t_calib),
                "--treat-oos-logits", str(t_oos),
            ]
        )

    # Pinned manifest SHA mismatch fails closed
    with pytest.raises(ValueError, match="Pinned manifest SHA mismatch"):
        pg.validate_pilot_manifests_and_slices(
            registration_path=pg.DEFAULT_REGISTRATION,
            manifest_sha="0" * 64,
            fresh_manifest_sha=fresh_sha,
            oos_manifest_sha=oos_sha,
            val_rows=val_rows,
            fresh_rows=fresh_rows,
            calib_rows=calib_rows,
            oos_rows=oos_rows,
        )


def test_real_cached_logits_v4_vs_v4_1_parity_and_no_go(tmp_path: Path) -> None:
    required = [
        V4_2_MANIFEST,
        FRESH_MANIFEST,
        OOS_MANIFEST,
        CACHE_V4_VAL,
        CACHE_V4_1_VAL,
        CACHE_V4_FRESH,
        CACHE_V4_1_FRESH,
        CACHE_V4_1_CALIB,
        REF_VAL_JSON,
        REF_FRESH_JSON,
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        pytest.skip(f"Missing cached artifacts for real-logit integration test: {missing}")

    val_rows = pg.load_csv_rows(V4_2_MANIFEST, split="val_select")
    fresh_rows = pg.load_csv_rows(FRESH_MANIFEST)
    assert len(val_rows) == 1493
    assert len(fresh_rows) == 342

    v4_val = pg.score_val_select(val_rows, np.asarray(np.load(CACHE_V4_VAL), dtype=np.float64))
    v4_1_val = pg.score_val_select(val_rows, np.asarray(np.load(CACHE_V4_1_VAL), dtype=np.float64))
    v4_fresh = pg.score_fresh_supp(fresh_rows, np.asarray(np.load(CACHE_V4_FRESH), dtype=np.float64))
    v4_1_fresh = pg.score_fresh_supp(fresh_rows, np.asarray(np.load(CACHE_V4_1_FRESH), dtype=np.float64))

    ref_val = json.loads(REF_VAL_JSON.read_text(encoding="utf-8"))["splits"]["v4_1_val_select_1493"]
    for label, got, expected in (
        ("v4_ep30_ema", v4_val, ref_val["v4_ep30_ema"]),
        ("v4_1_ep30_ema", v4_1_val, ref_val["v4_1_ep30_ema"]),
    ):
        for k, exp_v in expected["metrics"].items():
            assert abs(float(got["metrics"][k]) - float(exp_v)) < 1e-12, f"{label} val metric {k}"
        for k in ("support", "pred_count", "tp", "fp", "fn"):
            assert got["nonlab_bs_confusion"][k] == expected["nonlab_bs_confusion"][k], f"{label} bs {k}"
        assert got["per_class_all"]["late_blight"]["support"] == 91
        assert got["per_class_all"]["leaf_mold"]["support"] == 220
        assert got["per_class_all"]["not_tomato_leaf"]["support"] == 175

    ref_fresh_full = json.loads(REF_FRESH_JSON.read_text(encoding="utf-8"))
    for label, got, expected in (
        ("v4_ep30_ema", v4_fresh, ref_fresh_full["models"]["v4_ep30_ema"]["eval_fresh_v4_2_supp"]),
        ("v4_1_ep30_ema", v4_1_fresh, ref_fresh_full["models"]["v4_1_ep30_ema"]["eval_fresh_v4_2_supp"]),
    ):
        for k in ("all_accuracy", "macro_f1", "positive_accuracy", "negative_raw_recall"):
            assert abs(float(got[k]) - float(expected[k])) < 1e-12, f"{label} fresh {k}"
        for cls in CLASSES:
            for k in ("support", "tp", "fp", "fn"):
                assert got["per_class"][cls][k] == expected["per_class"][cls][k], f"{label} {cls} {k}"
            for k in ("precision", "recall", "f1"):
                assert abs(float(got["per_class"][cls][k]) - float(expected["per_class"][cls][k])) < 1e-12
        for bucket in ("all_16", "clean_zero_stamp", "corner_id_stamp"):
            assert got["bacterial_spot_breakdown"][bucket]["tp"] == expected["bacterial_spot_breakdown"][bucket]["tp"]
            assert (
                abs(
                    float(got["bacterial_spot_breakdown"][bucket]["mean_bs_margin"])
                    - float(expected["bacterial_spot_breakdown"][bucket]["mean_bs_margin"])
                )
                < 1e-12
            )

    gates = pg.evaluate_pilot_gates(v4_val, v4_1_val, v4_fresh, v4_1_fresh)
    assert gates["verdict"] == "NO_GO"
    assert gates["primary_gate_1"]["passed"] is False
    assert gates["primary_gate_2"]["passed"] is False

    # Dual calibration < 1e-12 parity on cached v4.1 ep30 EMA val_calib logits
    v41_calib_rows = pg.load_csv_rows(V4_1_MANIFEST, split="val_calib")
    oos_rows = pg.load_csv_rows(OOS_MANIFEST)
    oos_shas = {r["sha256"].strip().lower() for r in oos_rows}
    oos_by_sha = {r["sha256"].strip().lower(): r for r in oos_rows}
    calib_all_logits = np.asarray(np.load(CACHE_V4_1_CALIB), dtype=np.float64)
    rev_idxs = [i for i, r in enumerate(v41_calib_rows) if r["sha256"].strip().lower() not in oos_shas]
    oos_idxs = [i for i, r in enumerate(v41_calib_rows) if r["sha256"].strip().lower() in oos_shas]
    dual = pg.evaluate_dual_calibration(
        [v41_calib_rows[i] for i in rev_idxs],
        calib_all_logits[rev_idxs],
        [oos_by_sha[v41_calib_rows[i]["sha256"].strip().lower()] for i in oos_idxs],
        calib_all_logits[oos_idxs],
    )
    ref_dual = ref_fresh_full["dual_calibration_reference"]
    for part in ("original_1647", "revised_1592"):
        for k in ("temperature", "nll_before", "nll_after", "tau_neg", "tau_cov", "gap", "neg_raw_recall"):
            assert abs(float(dual[part][k]) - float(ref_dual[part][k])) < 1e-12, f"dual {part}.{k}"
    assert dual["oos_stress_55"]["all"]["raw_neg_tp"] == ref_dual["oos_stress_55"]["all"]["raw_neg_tp"]
    assert (
        dual["oos_stress_55"]["all"]["rejected_at_original_1647_tau_cov"]
        == ref_dual["oos_stress_55"]["all"]["rejected_at_original_1647_tau_cov"]
    )
    assert (
        dual["oos_stress_55"]["all"]["rejected_at_revised_1592_tau_cov"]
        == ref_dual["oos_stress_55"]["all"]["rejected_at_revised_1592_tau_cov"]
    )

    # Historical replay works ONLY with explicit --allow-historical-replay
    with pytest.raises(ValueError):
        pg.main(
            [
                "--ctrl-val-logits", str(CACHE_V4_VAL),
                "--treat-val-logits", str(CACHE_V4_1_VAL),
                "--ctrl-fresh-logits", str(CACHE_V4_FRESH),
                "--treat-fresh-logits", str(CACHE_V4_1_FRESH),
            ]
        )

    out_json = tmp_path / "pilot_gate_dryrun.json"
    rc = pg.main(
        [
            "--allow-historical-replay",
            "--ctrl-val-logits", str(CACHE_V4_VAL),
            "--treat-val-logits", str(CACHE_V4_1_VAL),
            "--ctrl-fresh-logits", str(CACHE_V4_FRESH),
            "--treat-fresh-logits", str(CACHE_V4_1_FRESH),
            "--output", str(out_json),
        ]
    )
    assert rc == 0
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["verdict"] == "NO_GO"
    assert written["gates"]["verdict"] == "NO_GO"
    assert written["replay_mode"] is True
    assert written["expected_epoch"] == 8
    assert written["manifest_sha256"] == pg.sha256_file(V4_2_MANIFEST)
    assert written["fresh_manifest_sha256"] == pg.sha256_file(FRESH_MANIFEST)
