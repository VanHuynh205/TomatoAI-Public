"""Contract tests for G2-Leaf v4.2 Option (c) single-variable pilot."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from ai.cnn_gru_train import _resolve_registration_experiment, cnn_bigru_weights_strict

ROOT = Path(__file__).resolve().parents[2]
REG_V4_PATH = ROOT / "docs/progress/2026-11-30-g2-leaf-v4/registration-v4.json"
REG_V4_2_PATH = ROOT / "docs/progress/2026-12-03-g2-leaf-v4-2/registration-v4-2.json"
HOLDOUT_LOCK_PATH = ROOT / "docs/progress/2026-12-01-g2-leaf-v4-1/holdout-reference-lock-v4-1.json"

SCRATCH_V4_2 = ROOT / ".scratch/g2-leaf-v4-2-20261203/manifests"
TRAIN_VAL_CALIB_V4_2 = SCRATCH_V4_2 / "train-val-calib-v4-2.csv"
EVAL_FRESH_V4_2 = SCRATCH_V4_2 / "eval-fresh-v4-2-supp.csv"
OOS_STRESS_V4_2 = SCRATCH_V4_2 / "oos-stress-inat-spots.csv"
TRAIN_VAL_CALIB_V4 = ROOT / ".scratch/g2-leaf-v4-20261130/manifests/train-val-calib-v4.csv"

CTRL_ID = "G2_v4_2_ctrl_v4base"
TREAT_ID = "G2_v4_2_treat_bs_loss"
ALLOWED_DIFF_KEYS = frozenset(
    {"hard_pairs", "hard_pair_weight", "hard_pair_reduction", "hard_pair_weights"}
)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_option_c_experiments_resolve_cleanly_and_diff_only_in_hard_pair_keys() -> None:
    reg = json.loads(REG_V4_2_PATH.read_text(encoding="utf-8"))
    assert reg["promotion_eligible"] is False
    assert reg["run_id"] == "g2-leaf-v4-2-20261203"
    assert reg["run_mode"] == "v4-2-option-c-pilot"
    assert (
        reg["inputs_sha256"]["train_val_calib_v4_2_csv"]
        == _sha256_file(TRAIN_VAL_CALIB_V4_2)
    )
    assert (
        reg["inputs_sha256"]["g2_leaf_v4_1_data_zip"]
        == "5aee9a1f7db636837b18a0f34d672a335d2696605ecc3c17e2b5f8afe5181d6b"
    )
    assert reg["base_data_archive"]["bytes"] == 7292633683
    assert (
        reg["base_data_archive"]["sha256"]
        == reg["inputs_sha256"]["g2_leaf_v4_1_data_zip"]
    )
    assert reg["holdout_datasets"] == list(reg["holdout_counts"])
    assert len(reg["holdout_datasets"]) == 7
    assert sum(reg["holdout_counts"].values()) == reg["protected_holdout_total"] == 3793

    ctrl_raw = reg["experiments"][CTRL_ID]
    treat_raw = reg["experiments"][TREAT_ID]
    assert ctrl_raw["pilot_epochs"] == 8
    assert treat_raw["pilot_epochs"] == 8

    # Raw registration diff (excluding experiment identifier fields)
    raw_all_keys = (set(ctrl_raw) | set(treat_raw)) - {"name", "model_version"}
    raw_diff = {k for k in raw_all_keys if ctrl_raw.get(k) != treat_raw.get(k)}
    assert raw_diff == ALLOWED_DIFF_KEYS

    # Resolved trainer config diff via frozen ai/cnn_gru_train._resolve_registration_experiment
    ctrl = _resolve_registration_experiment(REG_V4_2_PATH, CTRL_ID)
    treat = _resolve_registration_experiment(REG_V4_2_PATH, TREAT_ID)
    resolved_all_keys = (set(ctrl) | set(treat)) - {"model_version"}
    resolved_diff = {k for k in resolved_all_keys if ctrl.get(k) != treat.get(k)}
    assert resolved_diff == ALLOWED_DIFF_KEYS

    assert ctrl["hard_pair_weight"] == 0.08
    assert ctrl["hard_pair_reduction"] == "concat_mean"
    assert ctrl["hard_pair_weights"] is None
    assert len(ctrl["hard_pairs"]) == 6

    assert treat["hard_pair_weight"] == 0.0
    assert treat["hard_pair_reduction"] == "batch_mean"
    assert treat["hard_pair_weights"] == (0.12, 0.12, 0.20, 0.12, 0.12, 0.20, 0.12, 0.12, 0.12)
    assert len(treat["hard_pairs"]) == 9
    assert ("bacterial_spot", "spider_mites") in treat["hard_pairs"]
    assert ("bacterial_spot", "late_blight") in treat["hard_pairs"]
    assert len(set(treat["hard_pairs"])) == len(treat["hard_pairs"])


def test_sampler_weights_exact_parity_between_ctrl_treat_and_v4() -> None:
    ctrl = _resolve_registration_experiment(REG_V4_2_PATH, CTRL_ID)
    treat = _resolve_registration_experiment(REG_V4_2_PATH, TREAT_ID)
    v4 = _resolve_registration_experiment(REG_V4_PATH, "G2_v4_B_fresh384")

    rows_v4_2 = [r for r in _read_csv(TRAIN_VAL_CALIB_V4_2) if r["split"] == "train"]
    assert len(rows_v4_2) == 14658

    def _weights(cfg: dict, rows: list[dict[str, str]]) -> tuple[list[float], list[float]]:
        return cnn_bigru_weights_strict(
            rows,
            samples=cfg["samples"],
            caps=cfg["sampler_caps"],
            domain_shares=cfg["sampler_domain_shares"],
            max_class_ratio=cfg["max_class_ratio"],
            max_source_share=cfg["max_source_share"],
            max_domain_shares=cfg["max_domain_shares"],
            per_class_caps=cfg["per_class_caps"],
            per_class_max_domain_shares=cfg["per_class_max_domain_shares"],
            per_class_max_source_share=cfg["per_class_max_source_share"],
            source_cap_transfer_order=cfg["source_cap_transfer_order"],
            classes=cfg["classes"],
        )

    w_ctrl, d_ctrl = _weights(ctrl, rows_v4_2)
    w_treat, d_treat = _weights(treat, rows_v4_2)
    assert max(abs(a - b) for a, b in zip(w_ctrl, w_treat, strict=True)) == 0.0
    assert max(abs(a - b) for a, b in zip(d_ctrl, d_treat, strict=True)) == 0.0

    # Also verify exact parity with v4 G2_v4_B_fresh384 sampler weights
    rows_v4 = [r for r in _read_csv(TRAIN_VAL_CALIB_V4) if r["split"] == "train"]
    assert len(rows_v4) == 14658
    w_v4_same, d_v4_same = _weights(v4, rows_v4_2)
    assert max(abs(a - b) for a, b in zip(w_ctrl, w_v4_same, strict=True)) == 0.0
    assert max(abs(a - b) for a, b in zip(d_ctrl, d_v4_same, strict=True)) == 0.0

    w_v4_orig, d_v4_orig = _weights(v4, rows_v4)
    ctrl_by_sha = {r["sha256"].strip().lower(): w for r, w in zip(rows_v4_2, w_ctrl, strict=True)}
    v4_by_sha = {r["sha256"].strip().lower(): w for r, w in zip(rows_v4, w_v4_orig, strict=True)}
    assert set(ctrl_by_sha) == set(v4_by_sha)
    assert max(abs(ctrl_by_sha[s] - v4_by_sha[s]) for s in ctrl_by_sha) == 0.0
    assert max(abs(a - b) for a, b in zip(d_ctrl, d_v4_orig, strict=True)) == 0.0


def test_zero_cross_split_and_zero_holdout_sha_overlap() -> None:
    tvc_rows = _read_csv(TRAIN_VAL_CALIB_V4_2)
    fresh_rows = _read_csv(EVAL_FRESH_V4_2)
    oos_rows = _read_csv(OOS_STRESS_V4_2)

    train_rows = [r for r in tvc_rows if r["split"] == "train"]
    val_select_rows = [r for r in tvc_rows if r["split"] == "val_select"]
    val_calib_rows = [r for r in tvc_rows if r["split"] == "val_calib"]

    assert len(train_rows) == 14658
    assert len(val_select_rows) == 1493
    assert len(val_calib_rows) == 1592
    assert len(oos_rows) == 55
    assert len(fresh_rows) == 342

    splits: dict[str, set[str]] = {
        "train": {r["sha256"].strip().lower() for r in train_rows},
        "val_select": {r["sha256"].strip().lower() for r in val_select_rows},
        "val_calib": {r["sha256"].strip().lower() for r in val_calib_rows},
        "oos_stress_55": {r["sha256"].strip().lower() for r in oos_rows},
        "eval_fresh_342": {r["sha256"].strip().lower() for r in fresh_rows},
    }
    for name, shas in splits.items():
        assert "" not in shas, f"Empty sha256 in {name}"

    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = splits[a] & splits[b]
            assert not overlap, f"Cross-split SHA overlap between {a} and {b}: {len(overlap)}"

    lock = json.loads(HOLDOUT_LOCK_PATH.read_text(encoding="utf-8"))
    assert lock["total_items"] == 3793
    holdout_shas: set[str] = set()
    for item in lock["items"]:
        for key in ("byte_sha256", "original_sha256"):
            val = (item.get(key) or "").strip().lower()
            if val:
                holdout_shas.add(val)

    for name, shas in splits.items():
        overlap = shas & holdout_shas
        assert not overlap, f"Holdout SHA overlap in {name}: {len(overlap)}"
