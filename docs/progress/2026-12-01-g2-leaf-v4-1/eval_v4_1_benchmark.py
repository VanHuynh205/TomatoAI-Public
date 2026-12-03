"""Pre-pilot fail-closed benchmark grader and Phase 4 5+2 evaluator for G2-Leaf v4.1."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

BANNED_SLICE_IDS: frozenset[str] = frozenset({"field_spider_mites_L_19"})
COLAB_HOLDOUT_KEYS: tuple[str, ...] = (
    "legacy",
    "external",
    "plantdisease",
    "new_unseen_holdout",
    "ylcv_clean_holdout",
)
LOCAL_ONLY_HOLDOUT_KEYS: tuple[str, ...] = ("test_rar", "slif")
CNN_GRU_BUNDLE_FILES: tuple[str, ...] = (
    "leaf-classifier.json",
    "model.safetensors",
    "cnn-gru-release.json",
)
_HEX_LOWER: frozenset[str] = frozenset("0123456789abcdef")


def _validate_bundle_sha_map(raw: Any, label: str) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise TypeError(f"{label} must be a mapping")
    if set(raw.keys()) != set(CNN_GRU_BUNDLE_FILES):
        raise ValueError(
            f"{label} keys mismatch: expected {sorted(CNN_GRU_BUNDLE_FILES)}, got {sorted(map(str, raw.keys()))}"
        )
    out: dict[str, str] = {}
    for key in CNN_GRU_BUNDLE_FILES:
        val = raw[key]
        if not isinstance(val, str) or len(val) != 64 or any(c not in _HEX_LOWER for c in val):
            raise ValueError(f"{label}[{key!r}] must be a 64-char lowercase hex sha256, got {val!r}")
        out[key] = val
    return out


def merge_colab_and_local_benchmarks(
    colab_payload: Mapping[str, Any],
    local_payload: Mapping[str, Any],
    *,
    expected_experiment_id: str | None = None,
) -> dict[str, Any]:
    """Fail-closed merge of Colab Cell 4 5-holdout results with same-run local-only test_rar + slif results."""
    colab_exp = colab_payload.get("experiment_id")
    local_exp = local_payload.get("experiment_id")
    if not isinstance(colab_exp, str) or not colab_exp.strip():
        raise ValueError(f"colab_payload.experiment_id must be a non-empty string, got {colab_exp!r}")
    if not isinstance(local_exp, str) or not local_exp.strip():
        raise ValueError(f"local_payload.experiment_id must be a non-empty string, got {local_exp!r}")
    if colab_exp != local_exp:
        raise ValueError(f"experiment_id mismatch between colab ({colab_exp!r}) and local ({local_exp!r})")
    if expected_experiment_id is not None and colab_exp != expected_experiment_id:
        raise ValueError(
            f"experiment_id {colab_exp!r} does not match expected {expected_experiment_id!r}"
        )

    colab_shas = _validate_bundle_sha_map(colab_payload.get("bundle_sha256"), "colab.bundle_sha256")
    local_shas = _validate_bundle_sha_map(local_payload.get("bundle_sha256"), "local.bundle_sha256")
    if colab_shas != local_shas:
        raise ValueError("bundle_sha256 mismatch between colab and local benchmark payloads")

    colab_holdouts = colab_payload.get("holdouts")
    local_holdouts = local_payload.get("holdouts")
    if not isinstance(colab_holdouts, Mapping):
        raise TypeError("colab_payload.holdouts must be a mapping")
    if not isinstance(local_holdouts, Mapping):
        raise TypeError("local_payload.holdouts must be a mapping")

    leaked = [k for k in LOCAL_ONLY_HOLDOUT_KEYS if k in colab_holdouts]
    if leaked:
        raise ValueError(f"Local-only holdouts must not appear in colab_payload: {leaked}")
    missing_colab = [k for k in COLAB_HOLDOUT_KEYS if k not in colab_holdouts]
    if missing_colab:
        raise ValueError(f"colab_payload.holdouts missing required datasets: {missing_colab}")
    missing_local = [k for k in LOCAL_ONLY_HOLDOUT_KEYS if k not in local_holdouts]
    if missing_local:
        raise ValueError(f"local_payload.holdouts missing required datasets: {missing_local}")
    overlap = sorted(set(colab_holdouts.keys()) & set(local_holdouts.keys()))
    if overlap:
        raise ValueError(f"Overlapping holdout keys between colab and local payloads: {overlap}")

    merged_holdouts: dict[str, Any] = {}
    for k in COLAB_HOLDOUT_KEYS:
        blk = colab_holdouts[k]
        if not isinstance(blk, Mapping):
            raise TypeError(f"colab_payload.holdouts[{k!r}] must be a mapping")
        merged_holdouts[k] = dict(blk)
    for k in LOCAL_ONLY_HOLDOUT_KEYS:
        blk = local_holdouts[k]
        if not isinstance(blk, Mapping):
            raise TypeError(f"local_payload.holdouts[{k!r}] must be a mapping")
        merged_holdouts[k] = dict(blk)

    return {
        "experiment_id": colab_exp,
        "bundle_sha256": dict(colab_shas),
        "fp32_cpu_gpu_2view_tta_max_abs_diff": colab_payload.get(
            "fp32_cpu_gpu_2view_tta_max_abs_diff"
        ),
        "merged_sources": {
            "colab_holdouts": list(COLAB_HOLDOUT_KEYS),
            "local_only_holdouts": list(LOCAL_ONLY_HOLDOUT_KEYS),
        },
        "holdouts": merged_holdouts,
    }


def _as_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, got {value!r}")
    return value


def _as_finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return float(value)


def _round_exact_int(rate: float, n: int) -> int:
    val = round(rate * n)
    if abs(val - rate * n) > 1e-4:
        raise ValueError(f"Non-integer count derived from rate={rate} * n={n}")
    return int(val)


def extract_slice_observation(
    benchmark: Mapping[str, Any],
    slice_id: str,
) -> dict[str, Any]:
    """Extract standardized observation {n, correct?, fp?, to_ylc?, macro_f1?} for a canonical slice_id.

    Explicitly rejects misnamed legacy keys (e.g. `field_spider_mites_L_19`).
    Supports either explicit `benchmark['slices'][slice_id]` or v4/v4.1 `benchmark['holdouts']`.
    """
    if slice_id in BANNED_SLICE_IDS or "field_spider_mites_L_19" in slice_id:
        raise ValueError(f"Banned misnamed slice_id: {slice_id!r}")

    # Direct standardized slice override (preferred when present)
    slices_map = benchmark.get("slices")
    if isinstance(slices_map, Mapping) and slice_id in slices_map:
        raw = slices_map[slice_id]
        if not isinstance(raw, Mapping):
            raise ValueError(f"slices[{slice_id!r}] must be a mapping")
        return dict(raw)

    holdouts = benchmark.get("holdouts")
    if not isinstance(holdouts, Mapping):
        raise KeyError(f"Missing slice {slice_id!r} and missing 'holdouts' mapping")

    # 1. test_rar slices
    if slice_id.startswith("test_rar."):
        rar = holdouts["test_rar"]
        if slice_id == "test_rar.tag_L":
            blk = rar["tag_L_173"]
            corr = blk["raw_correct"] if "raw_correct" in blk else blk["correct_raw"]
            mf1 = blk["raw_macro_f1"] if "raw_macro_f1" in blk else blk["all_macro_f1"]
            return {
                "n": _as_int(blk["n"], f"{slice_id}.n"),
                "correct": _as_int(corr, f"{slice_id}.correct"),
                "macro_f1": _as_finite_float(mf1, f"{slice_id}.macro_f1"),
            }
        if slice_id == "test_rar.tag_L_clean_unexposed":
            blk = rar["tag_L_clean_unexposed"]
            corr = blk["raw_correct"] if "raw_correct" in blk else blk["correct_raw"]
            mf1 = blk["raw_macro_f1"] if "raw_macro_f1" in blk else blk["all_macro_f1"]
            return {
                "n": _as_int(blk["n"], f"{slice_id}.n"),
                "correct": _as_int(corr, f"{slice_id}.correct"),
                "macro_f1": _as_finite_float(mf1, f"{slice_id}.macro_f1"),
            }
        if slice_id.startswith("test_rar.tag_L_clean_unexposed.per_class."):
            cls = slice_id.split(".")[-1]
            pc = rar["tag_L_clean_unexposed"]["per_class"][cls]
            return {
                "n": _as_int(pc["support"], f"{slice_id}.support"),
                "correct": _as_int(pc["tp"], f"{slice_id}.tp"),
                "fp": _as_int(pc["fp"], f"{slice_id}.fp"),
            }
        if slice_id.startswith("test_rar.tag_L_per_class."):
            cls = slice_id.split(".")[-1]
            pc = rar["tag_L_per_class"][cls]
            if "support" in pc:
                return {
                    "n": _as_int(pc["support"], f"{slice_id}.support"),
                    "correct": _as_int(pc["tp"], f"{slice_id}.tp"),
                    "fp": _as_int(pc.get("fp", 0), f"{slice_id}.fp"),
                }
            return {
                "n": _as_int(pc["n"], f"{slice_id}.n"),
                "correct": _as_int(pc["raw_correct"], f"{slice_id}.raw_correct"),
            }
        if slice_id == "test_rar.tag_L_eb_fp":
            eb_fp = rar["tag_L_eb_fp"]
            fp_val = _as_int(eb_fp["total"], f"{slice_id}.total") if isinstance(eb_fp, Mapping) else _as_int(eb_fp, slice_id)
            return {"n": None, "fp": fp_val}
        if slice_id == "test_rar.out_of_scope_56.rejected":
            oos = rar["out_of_scope_56"]
            rej = oos["rejected_uncertain"] if "rejected_uncertain" in oos else oos["negative_rejected"]
            return {
                "n": _as_int(oos["n"], f"{slice_id}.n"),
                "correct": _as_int(rej, f"{slice_id}.rejected"),
            }
        if slice_id == "test_rar.out_of_scope_56.raw_neg":
            oos = rar["out_of_scope_56"]
            if "raw_not_tomato_leaf" in oos:
                raw_tp = oos["raw_not_tomato_leaf"]
            elif "raw_negative_tp" in oos:
                raw_tp = oos["raw_negative_tp"]
            else:
                raw_tp = oos["per_class"]["not_tomato_leaf"]["tp"]
            return {
                "n": _as_int(oos["n"], f"{slice_id}.n"),
                "correct": _as_int(raw_tp, f"{slice_id}.raw_neg"),
            }

    # 2. legacy slices
    if slice_id.startswith("legacy."):
        leg = holdouts["legacy"]
        if slice_id == "legacy.all":
            return {
                "n": _as_int(leg["n"], f"{slice_id}.n"),
                "correct": _as_int(leg["correct_raw"], f"{slice_id}.correct_raw"),
                "macro_f1": _as_finite_float(leg["all_macro_f1"], f"{slice_id}.all_macro_f1"),
            }
        if slice_id == "legacy.field":
            fn = _as_int(leg["field_n"], f"{slice_id}.field_n")
            fc = leg.get("field_correct")
            if fc is None:
                fc = _round_exact_int(_as_finite_float(leg["field_accuracy"], f"{slice_id}.field_accuracy"), fn)
            return {"n": fn, "correct": _as_int(fc, f"{slice_id}.field_correct")}
        if slice_id == "legacy.neg":
            return {
                "n": _as_int(leg["negative_n"], f"{slice_id}.negative_n"),
                "correct": _as_int(leg["negative_rejected"], f"{slice_id}.negative_rejected"),
            }
        if slice_id.startswith("legacy.pv_per_class."):
            cls = slice_id.split(".")[-1]
            pc = leg["sources"]["plantvillage"]["per_class"][cls]
            return {
                "n": _as_int(pc["support"], f"{slice_id}.support"),
                "correct": _as_int(pc["tp"], f"{slice_id}.tp"),
                "fp": _as_int(pc["fp"], f"{slice_id}.fp"),
            }
        if slice_id.startswith("legacy.per_class."):
            cls = slice_id.split(".")[-1]
            pc = leg["per_class"][cls]
            return {
                "n": _as_int(pc["support"], f"{slice_id}.support"),
                "correct": _as_int(pc["tp"], f"{slice_id}.tp"),
                "fp": _as_int(pc["fp"], f"{slice_id}.fp"),
            }

    # 3. external slices
    if slice_id.startswith("external."):
        ext = holdouts["external"]
        if slice_id == "external.all":
            return {
                "n": _as_int(ext["n"], f"{slice_id}.n"),
                "correct": _as_int(ext["correct_raw"], f"{slice_id}.correct_raw"),
                "macro_f1": _as_finite_float(ext["all_macro_f1"], f"{slice_id}.all_macro_f1"),
            }
        if slice_id == "external.field":
            fn = _as_int(ext["field_n"], f"{slice_id}.field_n")
            fc = ext.get("field_correct")
            if fc is None:
                fc = _round_exact_int(_as_finite_float(ext["field_accuracy"], f"{slice_id}.field_accuracy"), fn)
            return {"n": fn, "correct": _as_int(fc, f"{slice_id}.field_correct")}
        if slice_id == "external.tom2024_healthy":
            tn = _as_int(ext["tom2024_hlt_n"], f"{slice_id}.tom2024_hlt_n")
            tc = ext.get("tom2024_hlt_tp")
            if tc is None:
                tc = _round_exact_int(_as_finite_float(ext["tom2024_hlt_recall"], f"{slice_id}.tom2024_hlt_recall"), tn)
            return {
                "n": tn,
                "correct": _as_int(tc, f"{slice_id}.tom2024_hlt_tp"),
                "to_ylc": _as_int(ext["tom2024_hlt_to_ylc"], f"{slice_id}.tom2024_hlt_to_ylc"),
            }
        if slice_id == "external.taiwan_bs":
            tn = _as_int(ext["taiwan_bs_n"], f"{slice_id}.taiwan_bs_n")
            tc = ext.get("taiwan_bs_tp")
            if tc is None:
                tc = _round_exact_int(_as_finite_float(ext["taiwan_bs_recall"], f"{slice_id}.taiwan_bs_recall"), tn)
            return {"n": tn, "correct": _as_int(tc, f"{slice_id}.taiwan_bs_tp")}
        if slice_id.startswith("external.per_class."):
            cls = slice_id.split(".")[-1]
            pc = ext["per_class"][cls]
            return {
                "n": _as_int(pc["support"], f"{slice_id}.support"),
                "correct": _as_int(pc["tp"], f"{slice_id}.tp"),
                "fp": _as_int(pc["fp"], f"{slice_id}.fp"),
            }

    # 4. plantdisease slices
    if slice_id.startswith("plantdisease."):
        pd_ds = holdouts["plantdisease"]
        if slice_id == "plantdisease.all":
            return {
                "n": _as_int(pd_ds["n"], f"{slice_id}.n"),
                "correct": _as_int(pd_ds["correct_raw"], f"{slice_id}.correct_raw"),
                "macro_f1": _as_finite_float(pd_ds["all_macro_f1"], f"{slice_id}.all_macro_f1"),
            }
        if slice_id.startswith("plantdisease.per_class."):
            cls = slice_id.split(".")[-1]
            pc = pd_ds["per_class"][cls]
            return {
                "n": _as_int(pc["support"], f"{slice_id}.support"),
                "correct": _as_int(pc["tp"], f"{slice_id}.tp"),
                "fp": _as_int(pc["fp"], f"{slice_id}.fp"),
            }

    # 5. uae_unseen (new_unseen_holdout) slices
    if slice_id.startswith("uae_unseen."):
        uae = holdouts["new_unseen_holdout"]
        if slice_id == "uae_unseen.all":
            return {
                "n": _as_int(uae["n"], f"{slice_id}.n"),
                "correct": _as_int(uae["correct_raw"], f"{slice_id}.correct_raw"),
                "macro_f1": _as_finite_float(uae["all_macro_f1"], f"{slice_id}.all_macro_f1"),
            }
        if slice_id == "uae_unseen.bs_to_sm":
            return {
                "n": _as_int(uae["uae_bs_n"], f"{slice_id}.uae_bs_n"),
                "fp": _as_int(uae["uae_bs_to_sm"], f"{slice_id}.uae_bs_to_sm"),
            }
        if slice_id.startswith("uae_unseen.per_class."):
            cls = slice_id.split(".")[-1]
            pc = uae["per_class"][cls]
            return {
                "n": _as_int(pc["support"], f"{slice_id}.support"),
                "correct": _as_int(pc["tp"], f"{slice_id}.tp"),
                "fp": _as_int(pc["fp"], f"{slice_id}.fp"),
            }

    # 6. slif & ylcv_clean_holdout
    if slice_id == "slif.bacterial_spot":
        slif = holdouts["slif"]
        pc = slif["per_class"]["bacterial_spot"]
        return {
            "n": _as_int(pc["support"], f"{slice_id}.support"),
            "correct": _as_int(pc["tp"], f"{slice_id}.tp"),
        }
    if slice_id == "ylcv_clean_holdout.all":
        ylcv = holdouts["ylcv_clean_holdout"]
        return {
            "n": _as_int(ylcv["n"], f"{slice_id}.n"),
            "correct": _as_int(ylcv["correct_raw"], f"{slice_id}.correct_raw"),
        }

    raise KeyError(f"Unsupported or missing slice_id: {slice_id!r}")


def _grade_rule(
    rule: Mapping[str, Any],
    benchmark: Mapping[str, Any],
) -> dict[str, Any]:
    slice_id = str(rule["slice_id"])
    obs = extract_slice_observation(benchmark, slice_id)
    expected_n = rule.get("n")
    actual_n = obs.get("n")
    reasons: list[str] = []

    if expected_n is not None:
        exp_n_int = _as_int(expected_n, f"{slice_id}.expected_n")
        if actual_n is None or _as_int(actual_n, f"{slice_id}.actual_n") != exp_n_int:
            reasons.append(f"denominator_mismatch:expected={exp_n_int},actual={actual_n}")

    if "min_correct" in rule and rule["min_correct"] is not None:
        min_c = _as_int(rule["min_correct"], f"{slice_id}.min_correct")
        got_c = _as_int(obs.get("correct"), f"{slice_id}.correct")
        if got_c < min_c:
            reasons.append(f"below_min_correct:{got_c}<{min_c}")

    if "max_to_ylc" in rule and rule["max_to_ylc"] is not None:
        max_y = _as_int(rule["max_to_ylc"], f"{slice_id}.max_to_ylc")
        got_y = _as_int(obs.get("to_ylc"), f"{slice_id}.to_ylc")
        if got_y > max_y:
            reasons.append(f"above_max_to_ylc:{got_y}>{max_y}")

    if "max_fp" in rule and rule["max_fp"] is not None:
        max_fp = _as_int(rule["max_fp"], f"{slice_id}.max_fp")
        got_fp = _as_int(obs.get("fp"), f"{slice_id}.fp")
        if got_fp > max_fp:
            reasons.append(f"above_max_fp:{got_fp}>{max_fp}")

    if "min_macro_f1" in rule and rule["min_macro_f1"] is not None:
        min_f1 = _as_finite_float(rule["min_macro_f1"], f"{slice_id}.min_macro_f1")
        got_f1 = _as_finite_float(obs.get("macro_f1"), f"{slice_id}.macro_f1")
        if got_f1 < min_f1:
            reasons.append(f"below_min_macro_f1:{got_f1:.6f}<{min_f1:.6f}")

    return {
        "slice_id": slice_id,
        "expected_n": expected_n,
        "actual_n": actual_n,
        "observed": obs,
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }


def grade_hard_regression_floors(
    benchmark: Mapping[str, Any],
    floors: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fail-closed grading across all 13 integer Hard Regression Floors."""
    if len(floors) != 13:
        raise ValueError(f"Expected exactly 13 hard_regression_floors, got {len(floors)}")
    results = [_grade_rule(rule, benchmark) for rule in floors]
    violations = [r for r in results if not r["passed"]]
    return {
        "total": len(results),
        "passed_count": len(results) - len(violations),
        "violation_count": len(violations),
        "all_passed": len(violations) == 0,
        "results": results,
        "violations": violations,
    }


def grade_promotion_gates(
    benchmark: Mapping[str, Any],
    gates: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fail-closed grading across all integer Promotion Gates & reverse max_fp ceilings."""
    if not gates:
        raise ValueError("promotion_gates must be non-empty")
    results = [_grade_rule(rule, benchmark) for rule in gates]
    failed = [r for r in results if not r["passed"]]
    return {
        "total": len(results),
        "passed_count": len(results) - len(failed),
        "failed_count": len(failed),
        "all_passed": len(failed) == 0,
        "results": results,
        "failed": failed,
    }


def evaluate_v4_1_benchmark_report(
    benchmark: Mapping[str, Any],
    registration: Mapping[str, Any],
    *,
    guardrail_passed: bool,
    calibration_status: str,
) -> dict[str, Any]:
    """Combine 5 release eligibility criteria (never mutates ai/artifacts/)."""
    promo_eligible = registration.get("promotion_eligible")
    if type(promo_eligible) is not bool:
        raise ValueError(f"registration.promotion_eligible must be bool, got {promo_eligible!r}")
    floors_grade = grade_hard_regression_floors(
        benchmark, registration["hard_regression_floors"]
    )
    gates_grade = grade_promotion_gates(
        benchmark, registration["promotion_gates"]
    )
    cal_ok = calibration_status == "OK"
    gr_ok = type(guardrail_passed) is bool and guardrail_passed is True
    eligible_for_production = (
        promo_eligible
        and floors_grade["all_passed"]
        and gates_grade["all_passed"]
        and gr_ok
        and cal_ok
    )
    return {
        "promotion_eligible": promo_eligible,
        "hard_regression_floors": floors_grade,
        "promotion_gates": gates_grade,
        "guardrail_passed": gr_ok,
        "calibration_status": calibration_status,
        "eligible_for_production": eligible_for_production,
        "verdict": (
            "ELIGIBLE_PENDING_USER_APPROVAL"
            if eligible_for_production
            else ("EXPLORATORY_PASS_NOT_PROMOTION_ELIGIBLE" if (floors_grade["all_passed"] and gates_grade["all_passed"] and gr_ok and cal_ok and not promo_eligible) else "HOLD")
        ),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-json", type=Path, required=True)
    parser.add_argument("--local-benchmark-json", type=Path, default=None)
    parser.add_argument("--experiment-id", type=str, default=None)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--guardrail-passed", action="store_true")
    parser.add_argument("--calibration-status", default="OK")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    bench = json.loads(args.benchmark_json.read_text(encoding="utf-8"))
    reg = json.loads(args.registration.read_text(encoding="utf-8"))
    exps = reg.get("experiments")
    if args.experiment_id is not None:
        if not isinstance(exps, Mapping) or args.experiment_id not in exps:
            raise ValueError(
                f"--experiment-id {args.experiment_id!r} is not registered in registration.experiments"
            )
        if (
            args.local_benchmark_json is None
            and isinstance(bench, Mapping)
            and "experiment_id" in bench
            and bench["experiment_id"] != args.experiment_id
        ):
            raise ValueError(
                f"benchmark experiment_id {bench['experiment_id']!r} does not match --experiment-id {args.experiment_id!r}"
            )
    if args.local_benchmark_json is not None:
        if not isinstance(exps, Mapping) or not exps:
            raise ValueError("registration.experiments must be a non-empty mapping")
        local_bench = json.loads(args.local_benchmark_json.read_text(encoding="utf-8"))
        expected_exp = (
            args.experiment_id
            if args.experiment_id is not None
            else (str(next(iter(exps))) if len(exps) == 1 else None)
        )
        bench = merge_colab_and_local_benchmarks(
            bench,
            local_bench,
            expected_experiment_id=expected_exp,
        )
        if bench["experiment_id"] not in exps:
            raise ValueError(
                f"Merged experiment_id {bench['experiment_id']!r} is not registered in registration.experiments"
            )
    report = evaluate_v4_1_benchmark_report(
        bench,
        reg,
        guardrail_passed=bool(args.guardrail_passed),
        calibration_status=str(args.calibration_status),
    )
    payload = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    print(
        json.dumps(
            {
                "verdict": report["verdict"],
                "promotion_eligible": report["promotion_eligible"],
                "floors_passed": f"{report['hard_regression_floors']['passed_count']}/{report['hard_regression_floors']['total']}",
                "gates_passed": f"{report['promotion_gates']['passed_count']}/{report['promotion_gates']['total']}",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
