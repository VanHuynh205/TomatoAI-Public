"""Numerical calibration only; callers must enforce qualified split and model locks."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class TemperatureFit:
    temperature: float
    nll_before: float
    nll_after: float
    at_bound: bool
    sample_count: int


def _number(value: float) -> float:
    if (
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
        or not math.isfinite(value)
    ):
        raise ValueError("Expected a finite real number")
    return float(value)


def _centered_logits(logits: ArrayLike) -> NDArray[np.float64]:
    try:
        values = np.asarray(logits, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 2:
            raise ValueError("Logits must be a nonempty N by K matrix with K >= 2")
        if not np.isfinite(values).all():
            raise ValueError("Logits must be finite")
        with np.errstate(over="raise", invalid="raise"):
            return values - values.max(axis=1, keepdims=True)
    except (TypeError, OverflowError, FloatingPointError) as error:
        raise ValueError("Logits cannot be represented safely as float64") from error


def _distribution(
    centered: NDArray[np.float64], inverse_temperature: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            weights = np.exp(centered * inverse_temperature)
            # One maximum weight is exactly 1; log1p preserves tiny nonzero losses.
            remainder = np.sort(weights, axis=1)[:, :-1].sum(axis=1)
            totals = 1.0 + remainder
            return weights / totals[:, None], np.log1p(remainder)
    except FloatingPointError as error:
        raise ValueError("Scaled logits cannot be represented safely as float64") from error


def scaled_probabilities(logits: ArrayLike, temperature: float) -> NDArray[np.float64]:
    """Return float64 softmax values without changing the input matrix."""
    temperature = _number(temperature)
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    return _distribution(_centered_logits(logits), 1 / temperature)[0]


def _targets(targets: ArrayLike, n: int, class_count: int) -> NDArray[np.int64]:
    labels = np.asarray(targets)
    if (
        labels.ndim != 1 or len(labels) != n or labels.dtype.kind not in "iu"
        or (labels < 0).any() or (labels >= class_count).any()
    ):
        raise ValueError("Targets must be matching integer class indices")
    return labels.astype(np.int64)


def _validated_weights(
    sample_weights: ArrayLike | Sequence[Real], n: int
) -> NDArray[np.float64]:
    raw = np.asarray(sample_weights, dtype=object)
    if raw.ndim != 1 or len(raw) != n:
        raise ValueError("Sample weights must be a 1-D sequence matching sample count")
    # Check bool and negative exact Real before float64 cast so tiny negative Fractions cannot underflow to -0.0.
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or v < 0 for v in raw):
        raise ValueError("Sample weights must be finite non-negative real numbers")
    try:
        weights = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Sample weights must be finite non-negative real numbers")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            total = float(weights.sum())
            if not math.isfinite(total) or total <= 0:
                raise ValueError("Sample weights must have a positive finite sum")
    except (TypeError, OverflowError, FloatingPointError) as error:
        raise ValueError("Sample weights cannot be represented safely as float64") from error
    return weights


def _normalized_weights(sample_weights: ArrayLike, n: int) -> NDArray[np.float64]:
    weights = _validated_weights(sample_weights, n)
    return weights / float(weights.sum())


def fit_temperature(
    logits: ArrayLike,
    targets: ArrayLike,
    *,
    sample_weights: ArrayLike | None = None,
) -> TemperatureFit:
    """Minimize mean NLL over inverse temperature [0.05, 20] by convex bisection."""
    values = _centered_logits(logits)
    labels = _targets(targets, len(values), values.shape[1])
    weights = (
        None if sample_weights is None else _normalized_weights(sample_weights, len(values))
    )
    correct = values[np.arange(len(values)), labels]

    def objective(inverse: float) -> tuple[float, float]:
        probabilities, normalizer = _distribution(values, inverse)
        try:
            with np.errstate(over="raise", invalid="raise"):
                per_row_loss = normalizer - inverse * correct
                per_row_deriv = (probabilities * values).sum(axis=1) - correct
                if weights is None:
                    loss = float(np.mean(per_row_loss))
                    derivative = float(np.mean(per_row_deriv))
                else:
                    loss = float(np.sum(weights * per_row_loss))
                    derivative = float(np.sum(weights * per_row_deriv))
        except FloatingPointError as error:
            raise ValueError("Calibration objective cannot be represented safely") from error
        return loss, derivative

    before, _ = objective(1.0)
    lower, upper = 0.05, 20.0
    if objective(lower)[1] >= 0:
        inverse = lower
    elif objective(upper)[1] <= 0:
        inverse = upper
    else:
        for _ in range(64):
            midpoint = (lower + upper) / 2
            if objective(midpoint)[1] > 0:
                upper = midpoint
            else:
                lower = midpoint
        inverse = (lower + upper) / 2
    after, _ = objective(inverse)
    # Keep the uncalibrated model when the objective is flat at floating-point precision.
    if before <= after:
        inverse, after = 1.0, before
    return TemperatureFit(1 / inverse, before, after, inverse in (0.05, 20.0), len(values))


def _scores_and_eligibility(
    logits: ArrayLike, temperature: float, negative_class_index: int | None,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    values = _centered_logits(logits)
    if negative_class_index is not None and (
        isinstance(negative_class_index, (bool, np.bool_))
        or not isinstance(negative_class_index, Integral)
        or not 0 <= negative_class_index < values.shape[1]
    ):
        raise ValueError("Invalid negative class index")
    probabilities = scaled_probabilities(values, temperature)
    # Preserve raw top-1 even when temperature scaling rounds distinct scores into a tie.
    eligible = np.ones(len(values), dtype=np.bool_)
    if negative_class_index is not None:
        eligible = values.argmax(axis=1) != negative_class_index
    return probabilities.max(axis=1), eligible


def select_coverage_threshold(
    logits: ArrayLike, temperature: float, target_coverage: float,
    *, negative_class_index: int | None,
) -> float:
    """Calibrate on true in-domain rows; keep all confidence ties at the boundary."""
    coverage = _number(target_coverage)
    if not 0 < coverage <= 1:
        raise ValueError("Target coverage must be in (0, 1]")
    scores, eligible = _scores_and_eligibility(logits, temperature, negative_class_index)
    # Decimal coverage in a registration must not gain a row from binary rounding.
    required = math.ceil(Fraction(str(coverage)) * len(scores))
    allowed = scores[eligible]
    if len(allowed) < required:
        raise ValueError("Requested coverage is unattainable after negative-class rejection")
    return float(np.sort(allowed)[-required])


def acceptance_mask(
    logits: ArrayLike, temperature: float, threshold: float,
    *, negative_class_index: int | None,
) -> NDArray[np.bool_]:
    """Apply an already frozen threshold without fitting to evaluation rows."""
    threshold = _number(threshold)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    scores, eligible = _scores_and_eligibility(logits, temperature, negative_class_index)
    return eligible & (scores >= threshold)


def select_negative_rejection_threshold(
    neg_logits: ArrayLike,
    temperature: float,
    min_neg_rejection: float,
    *,
    negative_class_index: int | None,
) -> float | None:
    """Return lowest threshold in [0, 1] rejecting at least min_neg_rejection of rows."""
    rate = _number(min_neg_rejection)
    if not 0.0 <= rate <= 1.0:
        raise ValueError("Minimum negative rejection rate must be in [0, 1]")
    scores, eligible = _scores_and_eligibility(neg_logits, temperature, negative_class_index)
    if rate == 0.0:
        return 0.0
    required = math.ceil(Fraction(str(rate)) * len(scores))
    already_rejected = int((~eligible).sum())
    if already_rejected >= required:
        return 0.0
    cutoff = np.float64(np.sort(scores[eligible])[required - already_rejected - 1])
    if cutoff >= 1.0:
        return None
    tau_neg = float(np.nextafter(cutoff, np.float64(1.0)))
    if not 0.0 <= tau_neg <= 1.0:
        return None
    rejected = int(
        (
            ~acceptance_mask(
                neg_logits, temperature, tau_neg, negative_class_index=negative_class_index
            )
        ).sum()
    )
    return tau_neg if rejected >= required else None


def select_weighted_coverage_threshold(
    logits: ArrayLike,
    temperature: float,
    target_coverage: float,
    *,
    negative_class_index: int | None,
    sample_weights: ArrayLike | Sequence[Real] | None = None,
    include_mask: ArrayLike | None = None,
) -> float:
    """Select coverage threshold over an optional subset and sample weights."""
    coverage = _number(target_coverage)
    if not 0 < coverage <= 1:
        raise ValueError("Target coverage must be in (0, 1]")
    values = _centered_logits(logits)
    raw_weights: NDArray[np.object_] | None = (
        None if sample_weights is None else np.asarray(sample_weights, dtype=object)
    )
    weights = (
        None if sample_weights is None else _validated_weights(sample_weights, len(values))
    )
    if include_mask is not None:
        raw_mask = np.asarray(include_mask, dtype=object)
        if raw_mask.ndim != 1 or len(raw_mask) != len(values):
            raise ValueError("include_mask must be a 1-D boolean array matching logits")
        if not all(isinstance(v, (bool, np.bool_)) for v in raw_mask):
            raise ValueError("include_mask must contain only booleans")
        mask = np.asarray(raw_mask, dtype=np.bool_)
        if not mask.any():
            raise ValueError("include_mask selected an empty slice")
        values = values[mask]
        if weights is not None:
            weights = _validated_weights(weights[mask], len(values))
            assert raw_weights is not None
            raw_weights = raw_weights[mask]
    if weights is None:
        return select_coverage_threshold(
            values, temperature, coverage, negative_class_index=negative_class_index
        )
    assert raw_weights is not None
    scores, eligible = _scores_and_eligibility(values, temperature, negative_class_index)
    frac_weights = [
        w if isinstance(w, Fraction) else Fraction(str(float(w))) for w in raw_weights
    ]
    target = Fraction(str(coverage)) * sum(frac_weights, Fraction(0))
    eligible_scores = scores[eligible]
    eligible_weights = [w for w, keep in zip(frac_weights, eligible, strict=True) if keep]
    order = np.argsort(-eligible_scores, kind="mergesort")
    cumulative = Fraction(0)
    for idx in order:
        cumulative += eligible_weights[int(idx)]
        if cumulative >= target:
            return float(eligible_scores[int(idx)])
    raise ValueError("Requested coverage is unattainable after negative-class rejection")


def risk_coverage_summary(
    logits: ArrayLike,
    targets: ArrayLike,
    temperature: float,
    thresholds: Sequence[float] = (0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93),
    *,
    negative_class_index: int | None,
) -> list[dict[str, float | int | None]]:
    """Summarize in-domain selective accuracy/risk and negative rejection per threshold."""
    values = _centered_logits(logits)
    labels = _targets(targets, len(values), values.shape[1])
    _scores_and_eligibility(values, temperature, negative_class_index)
    predicted = values.argmax(axis=1)
    if negative_class_index is None:
        in_domain = np.ones(len(values), dtype=np.bool_)
        neg_mask: NDArray[np.bool_] | None = None
    else:
        neg_mask = labels == negative_class_index
        in_domain = ~neg_mask
    in_domain_count = int(in_domain.sum())
    neg_count = 0 if neg_mask is None else int(neg_mask.sum())

    rows: list[dict[str, float | int | None]] = []
    for raw_tau in thresholds:
        tau = _number(raw_tau)
        accepted = acceptance_mask(
            values, temperature, tau, negative_class_index=negative_class_index
        )
        accepted_in_domain = accepted & in_domain
        accepted_count = int(accepted_in_domain.sum())
        coverage = float(accepted_count / in_domain_count) if in_domain_count > 0 else None
        if accepted_count > 0:
            correct = int((predicted[accepted_in_domain] == labels[accepted_in_domain]).sum())
            selective_accuracy: float | None = float(correct / accepted_count)
            risk: float | None = float((accepted_count - correct) / accepted_count)
        else:
            selective_accuracy = None
            risk = None
        neg_reject: float | None = (
            None
            if neg_mask is None or neg_count == 0
            else float((~accepted[neg_mask]).sum() / neg_count)
        )
        rows.append({
            "threshold": tau,
            "accepted_count": accepted_count,
            "coverage": coverage,
            "selective_accuracy": selective_accuracy,
            "risk": risk,
            "negative_rejection_rate": neg_reject,
        })
    return rows
