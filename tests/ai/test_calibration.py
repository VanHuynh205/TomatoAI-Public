"""Numerical calibration fixtures; no model or experimental dataset is loaded."""

import importlib
import importlib.util
import json
import math
from fractions import Fraction
from types import ModuleType
from typing import Any

import numpy as np
import pytest


def core() -> ModuleType:
    assert importlib.util.find_spec("ai.calibration") is not None, (
        "The separate temperature/coverage calibration core is missing"
    )
    return importlib.import_module("ai.calibration")


def test_temperature_recovers_analytic_binary_optimum() -> None:
    logits = np.tile([2.0, 0.0], (4, 1))
    result = core().fit_temperature(logits, [0, 0, 0, 1])
    assert result.temperature == pytest.approx(2 / math.log(3), rel=1e-9)
    assert result.nll_after == pytest.approx(0.5623351446188083)
    assert result.nll_after < result.nll_before
    assert result.at_bound is False
    assert result.sample_count == 4


@pytest.mark.parametrize("targets,want", [([0, 1], 0.05), ([1, 0], 20.0)])
def test_temperature_reports_constrained_boundary(targets: list[int], want: float) -> None:
    result = core().fit_temperature([[1.0, 0.0], [0.0, 1.0]], targets)
    assert result.temperature == pytest.approx(want)
    assert result.at_bound is True
    assert result.nll_after <= result.nll_before


def test_flat_logits_keep_identity_temperature() -> None:
    result = core().fit_temperature([[9.0, 9.0, 9.0], [-2.0, -2.0, -2.0]], [0, 2])
    assert result.temperature == 1.0
    assert result.nll_before == pytest.approx(math.log(3))
    assert result.nll_after == result.nll_before
    assert result.at_bound is False


def test_small_representable_nll_is_not_rounded_to_zero_before_fitting() -> None:
    result = core().fit_temperature([[40.0, 0.0]], [0])
    assert result.nll_before == pytest.approx(4.248354255291589e-18, rel=1e-12, abs=0)
    assert result.temperature == pytest.approx(0.05)
    assert result.at_bound is True


def test_fit_is_invariant_to_row_order_and_per_row_offsets() -> None:
    rng = np.random.default_rng(2718)
    logits = rng.normal(size=(32, 9))
    targets = rng.integers(9, size=32)
    original = logits.copy()
    result = core().fit_temperature(logits, targets)
    order = rng.permutation(32)
    shifted = logits[order] + rng.normal(size=(32, 1)) * 100
    other = core().fit_temperature(shifted, targets[order])
    assert other.temperature == pytest.approx(result.temperature, rel=1e-8)
    assert other.nll_after == pytest.approx(result.nll_after)
    np.testing.assert_array_equal(logits, original)


@pytest.mark.parametrize("temperature", [0.05, 0.5, 1.0, 3.0, 20.0])
def test_scaling_keeps_top1_and_normalized_finite_probabilities(temperature: float) -> None:
    logits = np.random.default_rng(1729).normal(size=(40, 9))
    probabilities = core().scaled_probabilities(logits, temperature)
    np.testing.assert_array_equal(probabilities.argmax(axis=1), logits.argmax(axis=1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()


def test_scaling_handles_large_offsets_without_exponential_overflow() -> None:
    result = core().scaled_probabilities([[1000.0, 1000.0], [-1000.0, -1001.0]], 1.0)
    np.testing.assert_allclose(result, [[0.5, 0.5], [0.7310585786300049, 0.2689414213699951]])


@pytest.mark.parametrize("logits", [[], [[1.0]], [1.0, 2.0], [[[1.0, 2.0]]], [[math.nan, 0.0]], [[math.inf, 0.0]], [[1e308, -1e308]]])
def test_invalid_or_unrepresentable_logits_are_rejected(logits: Any) -> None:
    with pytest.raises(ValueError):
        core().scaled_probabilities(logits, 1.0)


@pytest.mark.parametrize("temperature", [0, -1, math.nan, math.inf, True])
def test_temperature_must_be_positive_finite_number(temperature: Any) -> None:
    with pytest.raises(ValueError):
        core().scaled_probabilities([[1.0, 0.0]], temperature)


@pytest.mark.parametrize("targets", [[], [0], [0, 2], [0, -1], [0.0, 1.0], [True, False], [[0], [1]]])
def test_fit_rejects_mismatched_or_invalid_targets(targets: Any) -> None:
    with pytest.raises(ValueError):
        core().fit_temperature([[1.0, 0.0], [0.0, 1.0]], targets)


def test_threshold_keeps_all_ties_and_reports_them_via_actual_coverage() -> None:
    logits = np.log([[0.9, 0.1], [0.8, 0.2], [0.8, 0.2], [0.55, 0.45]])
    threshold = core().select_coverage_threshold(logits, 1.0, 0.5, negative_class_index=None)
    assert threshold == pytest.approx(0.8)
    mask = core().acceptance_mask(logits, 1.0, threshold, negative_class_index=None)
    assert mask.tolist() == [True, True, True, False]
    assert mask.mean() == 0.75


def test_permuted_nonwinning_logits_keep_the_same_threshold_tie() -> None:
    logits = [[0, -5, -17, -14, -13, -15, -9, -1, -8],
              [0, -14, -13, -9, -1, -15, -8, -17, -5]]
    threshold = core().select_coverage_threshold(logits, 1.0, 0.5, negative_class_index=8)
    assert threshold == pytest.approx(0.727230574469853)
    mask = core().acceptance_mask(logits, 1.0, threshold, negative_class_index=8)
    assert mask.tolist() == [True, True]


def test_negative_top1_is_ineligible_even_at_high_confidence() -> None:
    logits = np.log([[0.9, 0.05, 0.05], [0.005, 0.005, 0.99], [0.1, 0.8, 0.1], [0.6, 0.2, 0.2]])
    threshold = core().select_coverage_threshold(logits, 1.0, 0.75, negative_class_index=2)
    assert threshold == pytest.approx(0.6)
    assert core().acceptance_mask(logits, 1.0, threshold, negative_class_index=2).tolist() == [True, False, True, True]
    with pytest.raises(ValueError, match="unattainable"):
        core().select_coverage_threshold(logits, 1.0, 1.0, negative_class_index=2)


def test_all_negative_top1_cannot_meet_positive_coverage() -> None:
    with pytest.raises(ValueError, match="unattainable"):
        core().select_coverage_threshold([[0.0, 3.0]], 1.0, 0.1, negative_class_index=1)


def test_acceptance_keeps_raw_top1_when_scaling_creates_a_numeric_tie() -> None:
    mask = core().acceptance_mask([[0.0, 1e-300]], 1e10, 0.5, negative_class_index=1)
    assert mask.tolist() == [False]


def test_decimal_coverage_does_not_round_seven_rows_up_to_eight() -> None:
    logits = np.column_stack([np.arange(100, dtype=float) / 100, np.zeros(100)])
    threshold = core().select_coverage_threshold(logits, 1.0, 0.07, negative_class_index=None)
    mask = core().acceptance_mask(logits, 1.0, threshold, negative_class_index=None)
    assert int(mask.sum()) == 7


def test_frozen_threshold_is_applied_without_retargeting_test_coverage() -> None:
    calibration = np.log([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.6, 0.4]])
    threshold = core().select_coverage_threshold(calibration, 1.0, 0.5, negative_class_index=None)
    final_fixture = np.log([[0.65, 0.35], [0.55, 0.45]])
    assert not core().acceptance_mask(final_fixture, 1.0, threshold, negative_class_index=None).any()


@pytest.mark.parametrize("coverage", [0, -0.1, 1.01, math.nan, math.inf, True])
def test_invalid_coverage_is_rejected(coverage: Any) -> None:
    with pytest.raises(ValueError):
        core().select_coverage_threshold([[1.0, 0.0]], 1.0, coverage, negative_class_index=None)


@pytest.mark.parametrize("threshold", [-0.1, 1.01, math.nan, math.inf, True])
def test_invalid_threshold_is_rejected(threshold: Any) -> None:
    with pytest.raises(ValueError):
        core().acceptance_mask([[1.0, 0.0]], 1.0, threshold, negative_class_index=None)


@pytest.mark.parametrize("negative_index", [-1, 2, 0.5, True])
def test_invalid_negative_class_index_is_rejected(negative_index: Any) -> None:
    with pytest.raises(ValueError):
        core().select_coverage_threshold([[1.0, 0.0]], 1.0, 0.5, negative_class_index=negative_index)
    with pytest.raises(ValueError):
        core().acceptance_mask([[1.0, 0.0]], 1.0, 0.5, negative_class_index=negative_index)


def test_weighted_temperature_matches_replicated_rows_and_shifts_ood() -> None:
    logits = np.array([[4.0, 0.0], [2.0, 0.0], [2.0, 0.0]], dtype=float)
    targets = np.array([0, 0, 1])
    # Weighting row 1 and 2 by 5x equals replicating each 5 times
    w_res = core().fit_temperature(logits, targets, sample_weights=[1.0, 5.0, 5.0])
    rep_logits = np.vstack([logits[0:1], np.repeat(logits[1:], 5, axis=0)])
    rep_targets = np.concatenate([targets[0:1], np.repeat(targets[1:], 5)])
    u_res = core().fit_temperature(rep_logits, rep_targets)
    assert w_res.temperature == pytest.approx(u_res.temperature, rel=1e-7)
    assert w_res.nll_after == pytest.approx(u_res.nll_after, rel=1e-7)
    assert w_res.sample_count == 3


def test_weighted_temperature_and_nonlab_threshold_edge_cases() -> None:
    logits = np.log([[0.98, 0.01, 0.01], [0.97, 0.02, 0.01], [0.80, 0.15, 0.05], [0.65, 0.30, 0.05]])
    targets = [0, 0, 0, 0]
    bad_weights: tuple[Any, ...] = (
        [],
        [1.0],
        [1.0, -0.1, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [math.nan, 1.0, 1.0, 1.0],
        [True, 1.0, 1.0, 1.0],
    )
    for bad_w in bad_weights:
        with pytest.raises(ValueError):
            core().fit_temperature(logits, targets, sample_weights=bad_w)
    # include_mask selects only nonlab rows (indices 2, 3) -> threshold drops from 0.97 to 0.80 at cov=0.5
    th_nonlab = core().select_weighted_coverage_threshold(
        logits, 1.0, 0.5, negative_class_index=2, include_mask=[False, False, True, True]
    )
    assert th_nonlab == pytest.approx(0.80)
    # Weighted quantile branch: sample_weights matches full len(logits) before include_mask slicing & preserves ties
    tie_logits = np.log([[0.99, 0.005, 0.005], [0.80, 0.15, 0.05], [0.80, 0.15, 0.05], [0.60, 0.35, 0.05]])
    th_w = core().select_weighted_coverage_threshold(
        tie_logits,
        1.0,
        0.5,
        negative_class_index=2,
        sample_weights=[10.0, 2.0, 2.0, 2.0],
        include_mask=[False, True, True, True],
    )
    assert th_w == pytest.approx(0.80)
    # Unattainable weighted coverage after negative-class rejection raises ValueError("unattainable")
    neg_logits = np.log([[0.90, 0.05, 0.05], [0.05, 0.05, 0.90]])
    with pytest.raises(ValueError, match="unattainable"):
        core().select_weighted_coverage_threshold(
            neg_logits, 1.0, 0.6, negative_class_index=2, sample_weights=[1.0, 3.0]
        )
    with pytest.raises(ValueError, match="empty|include_mask"):
        core().select_weighted_coverage_threshold(
            logits, 1.0, 0.5, negative_class_index=2, include_mask=[False, False, False, False]
        )


def test_risk_coverage_summary_monotonic_and_reports_neg_reject() -> None:
    logits = np.log([
        [0.95, 0.03, 0.02],  # in-domain correct
        [0.82, 0.15, 0.03],  # in-domain wrong (gt=1)
        [0.72, 0.25, 0.03],  # in-domain correct
        [0.05, 0.05, 0.90],  # negative rejected
        [0.88, 0.07, 0.05],  # negative false-accept at <= 0.88
    ])
    targets = [0, 1, 0, 2, 2]
    curve = core().risk_coverage_summary(
        logits, targets, 1.0, thresholds=(0.70, 0.85, 0.90, 0.99), negative_class_index=2
    )
    assert [row["threshold"] for row in curve] == [0.70, 0.85, 0.90, 0.99]
    covs = [row["coverage"] for row in curve]
    assert covs[0] >= covs[1] >= covs[2] >= covs[3]
    assert curve[0]["negative_rejection_rate"] == pytest.approx(0.5)
    assert curve[2]["negative_rejection_rate"] == pytest.approx(1.0)
    assert curve[2]["selective_accuracy"] == pytest.approx(1.0)
    assert curve[3]["accepted_count"] == 0 and curve[3]["selective_accuracy"] is None and curve[3]["risk"] is None


def test_negative_rejection_threshold_returns_zero_when_already_rejected() -> None:
    logits = np.log([
        [0.05, 0.05, 0.90],
        [0.04, 0.06, 0.90],
        [0.85, 0.10, 0.05],
        [0.75, 0.20, 0.05],
    ])
    tau = core().select_negative_rejection_threshold(
        logits, 1.0, 0.5, negative_class_index=2
    )
    assert tau == 0.0


def test_negative_rejection_threshold_strictly_rejects_boundary_and_survives_json() -> None:
    logits = np.log([
        [0.05, 0.05, 0.90],  # already rejected by negative argmax
        [0.70, 0.20, 0.10],  # cutoff row (need=1)
        [0.85, 0.10, 0.05],  # remains accepted
        [0.92, 0.05, 0.03],  # remains accepted
    ])
    tau = core().select_negative_rejection_threshold(
        logits, 1.0, 0.5, negative_class_index=2
    )
    assert tau is not None
    cutoff = float(core().scaled_probabilities(logits, 1.0)[1].max())
    assert tau == float(np.nextafter(np.float64(cutoff), np.float64(1.0)))
    assert float(json.loads(json.dumps(tau))) == tau
    mask = core().acceptance_mask(logits, 1.0, tau, negative_class_index=2)
    assert mask.tolist() == [False, False, True, True]


def test_negative_rejection_threshold_rejects_tied_boundary_rows() -> None:
    logits = np.log([
        [0.80, 0.15, 0.05],
        [0.80, 0.15, 0.05],
        [0.80, 0.15, 0.05],
        [0.95, 0.03, 0.02],
    ])
    tau = core().select_negative_rejection_threshold(
        logits, 1.0, 0.5, negative_class_index=2
    )
    assert tau is not None
    mask = core().acceptance_mask(logits, 1.0, tau, negative_class_index=2)
    assert mask.tolist() == [False, False, False, True]
    assert float((~mask).mean()) >= 0.5


def test_negative_rejection_threshold_returns_none_at_saturated_one() -> None:
    logits = [[100.0, 0.0, 0.0], [100.0, 0.0, 0.0]]
    tau = core().select_negative_rejection_threshold(
        logits, 1.0, 0.5, negative_class_index=2
    )
    assert tau is None


@pytest.mark.parametrize("min_neg_rejection", [-0.1, 1.01, math.nan, math.inf, True])
def test_negative_rejection_threshold_rejects_invalid_rate(min_neg_rejection: Any) -> None:
    with pytest.raises(ValueError):
        core().select_negative_rejection_threshold(
            [[1.0, 0.0, 0.0]], 1.0, min_neg_rejection, negative_class_index=2
        )


def test_negative_rejection_threshold_zero_rate_validates_and_returns_zero() -> None:
    tau = core().select_negative_rejection_threshold(
        [[100.0, 0.0, 0.0]], 1.0, 0.0, negative_class_index=2
    )
    assert tau == 0.0
    with pytest.raises(ValueError):
        core().select_negative_rejection_threshold(
            [[1.0, 0.0, 0.0]], -1.0, 0.0, negative_class_index=2
        )


def test_weighted_coverage_threshold_preserves_exact_fraction_weights() -> None:
    # 5 sources (4x6 + 1x1): float 0.2/6 rounds down and misses exact 4/5 = 0.80 coverage.
    high = np.log([0.90, 0.05, 0.05])
    low = np.log([0.50, 0.30, 0.20])
    ctrl = np.log([0.99, 0.005, 0.005])
    logits = np.vstack([ctrl, np.tile(high, (24, 1)), low])
    weights = [Fraction(0), *([Fraction(1, 30)] * 24), Fraction(1, 5)]
    mask = [False, *([True] * 25)]
    th = core().select_weighted_coverage_threshold(
        logits,
        1.0,
        0.80,
        negative_class_index=2,
        sample_weights=weights,
        include_mask=mask,
    )
    assert th == pytest.approx(0.90)


def test_weighted_coverage_threshold_rejects_underflowing_negative_fraction_weight() -> None:
    logits = np.log([[0.90, 0.05, 0.05], [0.70, 0.20, 0.10]])
    with pytest.raises(ValueError, match="non-negative"):
        core().select_weighted_coverage_threshold(
            logits,
            1.0,
            0.5,
            negative_class_index=2,
            sample_weights=[Fraction(-1, 10**400), Fraction(1, 1)],
        )

