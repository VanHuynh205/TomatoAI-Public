"""Leak-free 3-way splitting, water-filling sampler, C0 schedule, EMA, and export trainer."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from safetensors.torch import save_file
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T  # type: ignore[import-untyped]

from ai.bundle_io import _name
from ai.calibration import (
    acceptance_mask,
    fit_temperature,
    risk_coverage_summary,
    select_coverage_threshold,
    select_negative_rejection_threshold,
    select_weighted_coverage_threshold,
)
from ai.cnn_gru_inference import (
    CNN_GRU_FILES,
    CNN_GRU_MANIFEST,
    EXPORT_LIMITS,
    MAX_WEIGHT_BYTES,
    validate_cnn_gru_export,
)
from ai.cnn_gru_model import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SUPPORTED_BACKBONES,
    SpatialBiGruClassifier,
    build_cnn_gru_model,
    cnn_gru_eval_transform,
)
from ai.contracts import CLASS_ID_PATTERN, CLASSES, MAX_PIXELS

DEFAULT_CAPS: dict[str, float] = {
    "field": 1.40,
    "greenhouse": 0.55,
    "other": 1.50,
    "controlled": 0.85,
    "negative": 1.05,
}
_DOMAIN_SHARES: dict[str, float] = {
    "field": 0.75,
    "greenhouse": 0.25,
    "controlled": 0.15,
    "other": 0.10,
}
_POS_DOMAINS: tuple[str, ...] = ("field", "greenhouse", "other", "controlled")
_DEFAULT_TRANSFER_ORDER: tuple[str, ...] = ("other", "controlled", "greenhouse", "field")


def _is_negative(class_id: str) -> bool:
    return class_id.startswith("not_tomato_")


def _validate_classes(classes: Sequence[str]) -> tuple[str, ...]:
    if isinstance(classes, (str, bytes, bytearray, memoryview)) or not isinstance(
        classes, Sequence
    ):
        raise ValueError("classes must be a sequence of class IDs")  # noqa: TRY004
    items = tuple(classes)
    if (
        not 3 <= len(items) <= 64
        or any(
            not isinstance(c, str) or re.fullmatch(CLASS_ID_PATTERN, c) is None
            for c in items
        )
        or len(set(items)) != len(items)
        or not _is_negative(items[-1])
        or any(_is_negative(c) for c in items[:-1])
    ):
        raise ValueError(
            "classes must contain 3-64 unique valid class IDs with only the last starting with 'not_tomato_'"
        )
    return items


def _det_hash(seed: str, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _domain_bucket(row: dict[str, str]) -> str:
    if _is_negative(row["class_id"]):
        return "negative"
    domain = row.get("domain", "")
    return domain if domain in ("field", "greenhouse", "controlled") else "other"


def build_three_way_split(
    rows: list[dict[str, str]],
    seed: str = "tomato-cnn-bigru-v1",
    ratios: tuple[float, float, float] = (0.74, 0.13, 0.13),
) -> dict[str, str]:
    """Deterministically partition groups into train / val_select / val_calib with zero leakage."""
    if not rows:
        raise ValueError("rows must not be empty")
    if (
        len(ratios) != 3
        or any(r <= 0 or not math.isfinite(r) for r in ratios)
        or not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-6)
    ):
        raise ValueError("ratios must be three positive numbers summing to 1")

    groups = sorted({row["group"] for row in rows})
    if any(not g for g in groups):
        raise ValueError("every row must define a nonempty group")
    group_idx = {g: i for i, g in enumerate(groups)}
    parent = list(range(len(groups)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    seen_keys: dict[tuple[str, str], int] = {}
    for row in rows:
        idx = group_idx[row["group"]]
        for field in ("sha256", "original_sha256", "normalized_sha256", "path"):
            val = row.get(field, "")
            if val:
                prev = seen_keys.setdefault((field, val), idx)
                union(idx, prev)
        # Keep bapari_2025_v1 split between val_select/val_calib while preventing any non-bapari split_block leakage.
        if row.get("source") != "bapari_2025_v1":
            sb = row.get("split_block", "")
            if sb:
                prev = seen_keys.setdefault(("split_block", sb), idx)
                union(idx, prev)

    comp_groups: defaultdict[int, list[str]] = defaultdict(list)
    for g, i in group_idx.items():
        comp_groups[find(i)].append(g)
    comp_rep = {root: min(gs) for root, gs in comp_groups.items()}
    comp_rows: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        rep = comp_rep[find(group_idx[row["group"]])]
        comp_rows[rep].append(row)

    rep_assignment: dict[str, str] = {}
    bap_reps: list[str] = []
    for rep, rep_list in sorted(comp_rows.items()):
        sources = {r.get("source", "") for r in rep_list}
        if "hossain_v1" in sources and "bapari_2025_v1" in sources:
            raise ValueError("Component mixes hossain_v1 and bapari_2025_v1")
        if "hossain_v1" in sources:
            rep_assignment[rep] = "train"
        elif "bapari_2025_v1" in sources:
            bap_reps.append(rep)

    bap_reps.sort(key=lambda rep: (-len(comp_rows[rep]), _det_hash(seed, rep)))
    bap_counts: dict[str, Counter[str]] = {
        "val_select": Counter(),
        "val_calib": Counter(),
    }
    bap_tot = Counter(r["class_id"] for rep in bap_reps for r in comp_rows[rep])
    bap_weights = (
        ("bacterial_spot", 4.0),
        ("septoria_leaf_spot", 3.0),
        ("healthy", 1.0),
    )
    for rep in bap_reps:
        gc = Counter(r["class_id"] for r in comp_rows[rep])

        def pair_imbalance(
            split_name: str, gc: Counter[str] = gc, rep: str = rep
        ) -> tuple[float, int, str]:
            other = "val_calib" if split_name == "val_select" else "val_select"
            c_sp = bap_counts[split_name] + gc
            c_ot = bap_counts[other]
            loss = sum(
                w * (((c_sp[c] - c_ot[c]) / max(bap_tot[c], 1)) ** 2)
                for c, w in bap_weights
            )
            return (
                round(loss, 12),
                sum(bap_counts[split_name].values()),
                _det_hash(seed, f"{split_name}:{rep}"),
            )

        chosen = min(("val_select", "val_calib"), key=pair_imbalance)
        rep_assignment[rep] = chosen
        bap_counts[chosen].update(gc)

    strata: defaultdict[tuple[str, str, str], list[str]] = defaultdict(list)
    for rep, rep_list in comp_rows.items():
        if rep not in rep_assignment:
            key = min(
                (r.get("source", ""), r.get("domain", ""), r["class_id"])
                for r in rep_list
            )
            strata[key].append(rep)

    r_train, r_sel, r_cal = ratios
    for _, reps in sorted(strata.items()):
        if len(reps) < 6:
            for rep in reps:
                rep_assignment[rep] = "train"
            continue
        min_vg = 2 if len(reps) >= 10 else 1
        tot = sum(len(comp_rows[rep]) for rep in reps)
        targets = {
            "train": r_train * tot,
            "val_select": r_sel * tot,
            "val_calib": r_cal * tot,
        }
        cur_i: Counter[str] = Counter()
        cur_g: Counter[str] = Counter()
        for idx, rep in enumerate(sorted(reps, key=lambda x: _det_hash(seed, x))):
            rem = len(reps) - idx
            defs: dict[str, int] = (
                {} if cur_g["train"] >= 2 else {"train": 2 - cur_g["train"]}
            )
            for sp in ("val_select", "val_calib"):
                if cur_g[sp] < min_vg:
                    defs[sp] = min_vg - cur_g[sp]
            cands = (
                list(defs)
                if sum(defs.values()) >= rem
                else ["train", "val_select", "val_calib"]
            )
            best = max(
                cands,
                key=lambda sp: (
                    (targets[sp] - cur_i[sp]) / max(targets[sp], 1e-9),
                    -cur_g[sp],
                    _det_hash(seed, f"{sp}:{rep}"),
                ),
            )
            rep_assignment[rep] = best
            cur_i[best] += len(comp_rows[rep])
            cur_g[best] += 1

    return {
        group: rep_assignment[comp_rep[find(idx)]] for group, idx in group_idx.items()
    }


def _water_fill(
    raw_weights: Sequence[float], caps: Sequence[float], target: float
) -> list[float]:
    weights = [0.0] * len(raw_weights)
    remaining = target
    active = list(range(len(raw_weights)))
    while active and remaining > 1e-12:
        total_raw = sum(raw_weights[i] for i in active)
        if total_raw <= 0:
            break
        scale = remaining / total_raw
        capped = [
            i for i in active if weights[i] + raw_weights[i] * scale >= caps[i] - 1e-12
        ]
        if not capped:
            for i in active:
                weights[i] += raw_weights[i] * scale
            remaining = 0.0
            break
        capped_set = set(capped)
        for i in capped:
            remaining -= caps[i] - weights[i]
            weights[i] = caps[i]
        active = [i for i in active if i not in capped_set]
    return weights


def _validate_transfer_order(
    order: Sequence[str] | None,
) -> tuple[str, ...] | None:
    if order is None:
        return None
    if isinstance(order, (str, bytes, bytearray, memoryview)) or not isinstance(
        order, Sequence
    ):
        raise ValueError(  # noqa: TRY004
            "source_cap_transfer_order must be a sequence of domain names"
        )
    items = tuple(order)
    if (
        len(items) != len(_POS_DOMAINS)
        or any(not isinstance(d, str) for d in items)
        or set(items) != set(_POS_DOMAINS)
    ):
        raise ValueError(
            "source_cap_transfer_order must be a permutation of positive domains"
        )
    return items


def _validate_per_class_nested(
    raw: dict[str, dict[str, float]] | None,
    name: str,
    active_set: set[str],
    *,
    positive_only: bool,
    max_val: float | None = None,
) -> dict[str, dict[str, float]] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(  # noqa: TRY004
            f"{name} must be a dict mapping class_id to domain values"
        )
    out: dict[str, dict[str, float]] = {}
    for cls_key, dom_map in raw.items():
        if cls_key not in active_set or (positive_only and _is_negative(cls_key)):
            raise ValueError(f"{name} contains unsupported class {cls_key!r}")
        if not isinstance(dom_map, dict):
            raise ValueError(f"{name}[{cls_key!r}] must be a dict")  # noqa: TRY004
        allowed_doms = {"negative"} if _is_negative(cls_key) else set(_POS_DOMAINS)
        inner: dict[str, float] = {}
        for dom_key, val in dom_map.items():
            if dom_key not in allowed_doms:
                raise ValueError(
                    f"{name}[{cls_key!r}] contains unsupported domain {dom_key!r}"
                )
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0.0
                or (max_val is not None and val > max_val)
            ):
                raise ValueError(f"{name}[{cls_key!r}][{dom_key!r}] is invalid: {val!r}")
            inner[dom_key] = float(val)
        out[cls_key] = inner
    return out


def _validate_per_class_share(
    raw: dict[str, float] | None,
    name: str,
    active_set: set[str] | None,
    *,
    allow_zero: bool = False,
) -> dict[str, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(  # noqa: TRY004
            f"{name} must be a dict mapping class_id to float"
        )
    out: dict[str, float] = {}
    for cls_key, val in raw.items():
        if not isinstance(cls_key, str) or not cls_key or (
            active_set is not None and cls_key not in active_set
        ):
            raise ValueError(f"{name} contains unsupported class {cls_key!r}")
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
            or (val < 0.0 if allow_zero else val <= 0.0)
            or val > 1.0
        ):
            raise ValueError(f"{name}[{cls_key!r}] is invalid: {val!r}")
        out[cls_key] = float(val)
    return out


def _validate_hard_pair_config(
    hard_pairs: Sequence[tuple[int, int]] | None,
    hard_pair_weight: float,
    hard_pair_reduction: str,
    hard_pair_weights: Sequence[float] | None,
) -> tuple[float, ...] | None:
    if hard_pair_reduction not in ("concat_mean", "batch_mean"):
        raise ValueError(f"Unsupported hard_pair_reduction: {hard_pair_reduction!r}")
    if hard_pairs is not None and len(set(hard_pairs)) != len(hard_pairs):
        raise ValueError("hard_pairs must not contain duplicate pairs")
    if hard_pair_weights is None:
        return None
    if isinstance(
        hard_pair_weights, (str, bytes, bytearray, memoryview)
    ) or not isinstance(hard_pair_weights, Sequence):
        raise ValueError(  # noqa: TRY004
            "hard_pair_weights must be a sequence of non-negative floats"
        )
    if hard_pair_weight > 0.0:
        raise ValueError("Cannot combine hard_pair_weights with hard_pair_weight > 0.0")
    if hard_pair_reduction != "batch_mean":
        raise ValueError("hard_pair_weights requires hard_pair_reduction='batch_mean'")
    if hard_pairs is None or len(hard_pair_weights) != len(hard_pairs):
        raise ValueError("hard_pair_weights length must match hard_pairs")
    out: list[float] = []
    for w in hard_pair_weights:
        if (
            isinstance(w, bool)
            or not isinstance(w, (int, float))
            or not math.isfinite(w)
            or w < 0.0
        ):
            raise ValueError(f"Invalid hard_pair_weights entry: {w!r}")
        out.append(float(w))
    return tuple(out)


def cnn_bigru_weights_strict(
    rows: list[dict[str, str]],
    samples: int = 4800,
    *,
    caps: dict[str, float] | None = None,
    domain_shares: dict[str, float] | None = None,
    max_class_ratio: float | None = None,
    max_source_share: float | None = None,
    max_domain_shares: dict[str, float] | None = None,
    per_class_caps: dict[str, dict[str, float]] | None = None,
    per_class_max_domain_shares: dict[str, dict[str, float]] | None = None,
    per_class_max_source_share: dict[str, float] | None = None,
    source_cap_transfer_order: Sequence[str] | None = None,
    classes: Sequence[str] = CLASSES,
) -> tuple[list[float], list[float]]:
    """Compute water-filling expected draw counts and exact log-prior offsets."""
    active_classes = _validate_classes(classes)
    active_set = set(active_classes)
    if not rows:
        raise ValueError("rows must not be empty")
    if type(samples) is not int or samples < 1:
        raise ValueError("samples must be a positive integer")
    if max_class_ratio is not None and (
        isinstance(max_class_ratio, bool)
        or not isinstance(max_class_ratio, (int, float))
        or not math.isfinite(max_class_ratio)
        or max_class_ratio < 1.0
    ):
        raise ValueError("max_class_ratio must be a finite number >= 1.0")
    if max_source_share is not None and (
        isinstance(max_source_share, bool)
        or not isinstance(max_source_share, (int, float))
        or not math.isfinite(max_source_share)
        or not 0.0 < max_source_share <= 1.0
    ):
        raise ValueError("max_source_share must be a finite number in (0, 1]")
    active_max_domain_shares: dict[str, float] = {}
    if max_domain_shares is not None:
        unknown_doms = set(max_domain_shares) - set(_POS_DOMAINS)
        if unknown_doms:
            raise ValueError(
                f"max_domain_shares contains unsupported domain buckets: {sorted(unknown_doms)}"
            )
        for dom_key, share_val in max_domain_shares.items():
            if (
                isinstance(share_val, bool)
                or not isinstance(share_val, (int, float))
                or not math.isfinite(share_val)
                or not 0.0 < share_val <= 1.0
            ):
                raise ValueError(
                    f"max_domain_shares[{dom_key!r}] must be a finite number in (0, 1]"
                )
            active_max_domain_shares[dom_key] = float(share_val)
    active_per_class_caps = (
        _validate_per_class_nested(
            per_class_caps, "per_class_caps", active_set, positive_only=False
        )
        or {}
    )
    active_per_class_max_domain_shares = (
        _validate_per_class_nested(
            per_class_max_domain_shares,
            "per_class_max_domain_shares",
            active_set,
            positive_only=True,
            max_val=1.0,
        )
        or {}
    )
    active_per_class_max_source_share = (
        _validate_per_class_share(
            per_class_max_source_share, "per_class_max_source_share", active_set
        )
        or {}
    )
    transfer_order = (
        _validate_transfer_order(source_cap_transfer_order) or _DEFAULT_TRANSFER_ORDER
    )

    by_cd: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        if row.get("class_id") not in active_set:
            raise ValueError(f"Unknown class_id: {row.get('class_id')}")
        by_cd[(row["class_id"], _domain_bucket(row))].append(idx)

    has_greenhouse = any(dom == "greenhouse" for _, dom in by_cd)
    active_caps = dict(DEFAULT_CAPS if caps is None else caps)
    if not has_greenhouse and set(active_caps) == set(DEFAULT_CAPS) - {"greenhouse"}:
        active_caps["greenhouse"] = DEFAULT_CAPS["greenhouse"]
    if set(active_caps) != set(DEFAULT_CAPS) or any(
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or v <= 0
        for v in active_caps.values()
    ):
        raise ValueError(
            "caps must define positive finite values for all domain buckets"
        )

    if domain_shares is None:
        active_shares = dict(_DOMAIN_SHARES)
    else:
        raw_keys = set(domain_shares)
        present_pos_doms = {
            dom for cls_name, dom in by_cd if not _is_negative(cls_name)
        }
        valid_keys = (
            raw_keys <= set(_POS_DOMAINS)
            and present_pos_doms <= raw_keys
            and (
                raw_keys == set(_POS_DOMAINS)
                or (not has_greenhouse and raw_keys == set(_POS_DOMAINS) - {"greenhouse"})
            )
        )
        if not valid_keys or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or v <= 0
            for v in domain_shares.values()
        ):
            raise ValueError(
                "domain_shares must define positive finite values for positive domain buckets"
            )
        if (
            abs(
                sum((Fraction(str(float(v))) for v in domain_shares.values()), Fraction(0))
                - Fraction(1)
            )
            > Fraction(1, 1_000_000)
        ):
            raise ValueError("domain_shares values must sum to 1.0 within 1e-6")
        active_shares = {str(k): float(v) for k, v in domain_shares.items()}

    def _eff_cap(cls_name: str, dom: str) -> float:
        return active_per_class_caps.get(cls_name, {}).get(dom, float(active_caps[dom]))

    cd_cap = {
        (cls_name, dom): len(idxs) * _eff_cap(cls_name, dom)
        for (cls_name, dom), idxs in by_cd.items()
    }
    present_classes = [
        cls_name
        for cls_name in active_classes
        if any((cls_name, d) in by_cd for d in active_caps)
    ]
    cls_doms: dict[str, list[str]] = {
        cls_name: (
            ["negative"]
            if _is_negative(cls_name)
            else [d for d in _POS_DOMAINS if (cls_name, d) in by_cd]
        )
        for cls_name in present_classes
    }
    cls_max_dom_shares: dict[str, dict[str, float]] = {
        cls_name: (
            {}
            if _is_negative(cls_name)
            else {
                **active_max_domain_shares,
                **active_per_class_max_domain_shares.get(cls_name, {}),
            }
        )
        for cls_name in present_classes
    }

    def _max_feasible_class_total(cls_name: str) -> float:
        doms = cls_doms[cls_name]
        raw_total = sum(cd_cap[(cls_name, d)] for d in doms)
        eff_shares = cls_max_dom_shares[cls_name]
        if _is_negative(cls_name) or len(doms) < 2 or not eff_shares:
            return raw_total
        if sum(eff_shares.get(d, 1.0) for d in doms) < 1.0 - 1e-12:
            raise ValueError(f"max_domain_shares sum < 1.0 for class {cls_name}")
        t_max = raw_total
        for _ in range(len(doms) + 1):
            sat_sum = 0.0
            share_sum = 0.0
            for d in doms:
                s_d = eff_shares.get(d, 1.0)
                if s_d * t_max < cd_cap[(cls_name, d)] - 1e-12:
                    share_sum += s_d
                else:
                    sat_sum += cd_cap[(cls_name, d)]
            if share_sum >= 1.0 - 1e-12:
                break
            t_new = sat_sum / (1.0 - share_sum)
            if t_new >= t_max - 1e-12:
                break
            t_max = t_new
        return t_max

    cls_max_total = {
        cls_name: _max_feasible_class_total(cls_name) for cls_name in present_classes
    }
    if sum(cls_max_total.values()) < samples - 1e-9:
        raise ValueError("Requested sample budget exceeds total domain capacity")

    cd_budget: defaultdict[tuple[str, str], float] = defaultdict(float)
    base = samples / len(present_classes)
    for cls_name in present_classes:
        if _is_negative(cls_name):
            cd_budget[(cls_name, "negative")] = min(
                base, cd_cap[(cls_name, "negative")]
            )
        else:
            doms = cls_doms[cls_name]
            cls_target = min(base, cls_max_total[cls_name])
            eff_shares = cls_max_dom_shares[cls_name]
            if len(doms) >= 2 and eff_shares:
                d_caps = [
                    min(
                        cd_cap[(cls_name, d)],
                        eff_shares.get(d, 1.0) * cls_target,
                    )
                    for d in doms
                ]
            else:
                d_caps = [cd_cap[(cls_name, d)] for d in doms]
            alloc = _water_fill(
                [float(active_shares[d]) for d in doms], d_caps, cls_target
            )
            for d, val in zip(doms, alloc, strict=True):
                cd_budget[(cls_name, d)] = val

    class_cap = (
        float(max_class_ratio) * base if max_class_ratio is not None else math.inf
    )

    def _domain_headroom(cls_name: str, cand_d: str, cls_total: float) -> float:
        key = (cls_name, cand_d)
        raw_hr = cd_cap[key] - cd_budget[key]
        eff_shares = cls_max_dom_shares[cls_name]
        if (
            not _is_negative(cls_name)
            and len(cls_doms[cls_name]) >= 2
            and cand_d in eff_shares
        ):
            s_d = eff_shares[cand_d]
            if s_d < 1.0:
                share_hr = max(
                    0.0, (s_d * cls_total - cd_budget[key]) / (1.0 - s_d)
                )
                return min(raw_hr, share_hr)
        return raw_hr

    def _distribute_excess(
        round_groups: Sequence[tuple[str, ...]], *, cap_limit: float
    ) -> None:
        for target_doms in round_groups:
            while True:
                excess = samples - sum(cd_budget.values())
                if excess <= 1e-12:
                    return
                cls_totals: dict[str, float] = {}
                cls_rem: dict[str, float] = {}
                for cls_name in present_classes:
                    cls_total = sum(
                        cd_budget[(cls_name, d)] for d in cls_doms[cls_name]
                    )
                    cls_totals[cls_name] = cls_total
                    eff_limit = min(cap_limit, cls_max_total[cls_name])
                    cls_rem[cls_name] = max(0.0, eff_limit - cls_total)
                eligible_by_cls: defaultdict[str, list[tuple[str, str]]] = defaultdict(
                    list
                )
                dom_hr: dict[tuple[str, str], float] = {}
                for cls_name in present_classes:
                    if cls_rem[cls_name] <= 1e-12:
                        continue
                    candidates = (
                        ("negative",) if _is_negative(cls_name) else _POS_DOMAINS
                    )
                    for cand_d in candidates:
                        key = (cls_name, cand_d)
                        if cand_d in target_doms and key in by_cd:
                            hr = _domain_headroom(cls_name, cand_d, cls_totals[cls_name])
                            if hr > 1e-12:
                                eligible_by_cls[cls_name].append(key)
                                dom_hr[key] = hr
                eligible = [
                    k for cls_name in present_classes for k in eligible_by_cls[cls_name]
                ]
                if not eligible:
                    break
                headrooms = [
                    min(
                        dom_hr[k],
                        cls_rem[k[0]] / len(eligible_by_cls[k[0]]),
                    )
                    for k in eligible
                ]
                target = min(excess, sum(headrooms))
                if target <= 1e-12:
                    break
                add = _water_fill([1.0] * len(eligible), headrooms, target)
                for k, v in zip(eligible, add, strict=True):
                    cd_budget[k] += v

    _distribute_excess(
        (("field", "negative"), ("other", "greenhouse", "controlled")),
        cap_limit=class_cap,
    )
    if max_class_ratio is not None and samples - sum(cd_budget.values()) > 1e-9:
        _distribute_excess(
            (("field", "negative"), ("other",), ("greenhouse", "controlled")),
            cap_limit=math.inf,
        )
    # Handle lockstep growth when constrained domain shares sum to 1.0 on a class.
    leftover = samples - sum(cd_budget.values())
    if leftover > 1e-9 and any(cls_max_dom_shares.values()):
        grow_cls = [
            c
            for c in present_classes
            if cls_max_total[c] - sum(cd_budget[(c, d)] for d in cls_doms[c]) > 1e-12
        ]
        if grow_cls:
            grow_caps = [
                cls_max_total[c] - sum(cd_budget[(c, d)] for d in cls_doms[c])
                for c in grow_cls
            ]
            grow_add = _water_fill([1.0] * len(grow_cls), grow_caps, leftover)
            for cls_name, add_val in zip(grow_cls, grow_add, strict=True):
                if add_val <= 1e-12:
                    continue
                doms = cls_doms[cls_name]
                new_total = sum(cd_budget[(cls_name, d)] for d in doms) + add_val
                if _is_negative(cls_name):
                    cd_budget[(cls_name, "negative")] = new_total
                else:
                    eff_shares = cls_max_dom_shares[cls_name]
                    d_caps = [
                        min(
                            cd_cap[(cls_name, d)],
                            eff_shares.get(d, 1.0) * new_total
                            if len(doms) >= 2
                            else cd_cap[(cls_name, d)],
                        )
                        for d in doms
                    ]
                    alloc = _water_fill(
                        [float(active_shares[d]) for d in doms], d_caps, new_total
                    )
                    for d, val in zip(doms, alloc, strict=True):
                        cd_budget[(cls_name, d)] = val

    # Transfer any source-cap shortfall to sibling domain buckets of the same class before soft-relaxing.
    if max_source_share is not None or active_per_class_max_source_share:
        for cls_name in present_classes:
            if _is_negative(cls_name):
                continue
            cls_share_cap = active_per_class_max_source_share.get(
                cls_name, max_source_share
            )
            if cls_share_cap is None:
                continue
            share_cap = float(cls_share_cap)
            doms_present = cls_doms[cls_name]
            eff_shares = cls_max_dom_shares[cls_name]
            cls_total = sum(cd_budget[(cls_name, d)] for d in doms_present)
            for dom in _POS_DOMAINS:
                key = (cls_name, dom)
                if key not in by_cd or cd_budget[key] <= 1e-12:
                    continue
                src_counts = Counter(rows[i].get("source") or "" for i in by_cd[key])
                if len(src_counts) < 2:
                    continue
                dom_cap = _eff_cap(cls_name, dom)
                capped_total = sum(
                    min(cnt * dom_cap, share_cap * cd_budget[key])
                    for cnt in src_counts.values()
                )
                deficit = cd_budget[key] - capped_total
                if deficit <= 1e-12:
                    continue
                for alt_dom in transfer_order:
                    if alt_dom == dom or (cls_name, alt_dom) not in by_cd:
                        continue
                    alt_key = (cls_name, alt_dom)
                    alt_limit = cd_cap[alt_key]
                    if len(doms_present) >= 2 and alt_dom in eff_shares:
                        alt_limit = min(alt_limit, eff_shares[alt_dom] * cls_total)
                    move = min(deficit, max(0.0, alt_limit - cd_budget[alt_key]))
                    if move > 1e-12:
                        cd_budget[key] -= move
                        cd_budget[alt_key] += move
                        deficit -= move
                    if deficit <= 1e-12:
                        break

    weights = [0.0] * len(rows)
    for (cls_name, dom), idxs in by_cd.items():
        dom_cap = _eff_cap(cls_name, dom)
        budget = cd_budget[(cls_name, dom)]
        group_counts = Counter(
            (rows[i].get("source") or "", rows[i].get("group") or str(i)) for i in idxs
        )
        by_src: defaultdict[str, list[int]] = defaultdict(list)
        for i in idxs:
            by_src[rows[i].get("source") or ""].append(i)

        cls_share_cap = active_per_class_max_source_share.get(
            cls_name, max_source_share
        )
        if cls_share_cap is not None and len(by_src) >= 2:
            src_names = list(by_src)
            src_raw_caps = [len(by_src[s]) * dom_cap for s in src_names]
            src_capped = [
                min(raw_c, float(cls_share_cap) * budget) for raw_c in src_raw_caps
            ]
            src_budgets = _water_fill(
                [1.0] * len(src_names), src_capped, min(budget, sum(src_capped))
            )
            rem = budget - sum(src_budgets)
            if rem > 1e-12:
                extra_caps = [
                    max(0.0, raw_c - cur)
                    for raw_c, cur in zip(src_raw_caps, src_budgets, strict=True)
                ]
                extra = _water_fill([1.0] * len(src_names), extra_caps, rem)
                src_budgets = [
                    cur + add for cur, add in zip(src_budgets, extra, strict=True)
                ]
            for s, s_budget in zip(src_names, src_budgets, strict=True):
                s_idxs = by_src[s]
                raw = [
                    1.0 / math.sqrt(group_counts[(s, rows[i].get("group") or str(i))])
                    for i in s_idxs
                ]
                allocated = _water_fill(raw, [dom_cap] * len(s_idxs), s_budget)
                for idx, val in zip(s_idxs, allocated, strict=True):
                    weights[idx] = val
        else:
            source_totals: defaultdict[str, float] = defaultdict(float)
            for (source, _), count in group_counts.items():
                source_totals[source] += math.sqrt(count)
            raw = [
                1.0
                / (
                    source_totals[rows[i].get("source") or ""]
                    * math.sqrt(
                        group_counts[
                            (rows[i].get("source") or "", rows[i].get("group") or str(i))
                        ]
                    )
                )
                for i in idxs
            ]
            allocated = _water_fill(raw, [dom_cap] * len(idxs), budget)
            for idx, val in zip(idxs, allocated, strict=True):
                weights[idx] = val

    class_sums: defaultdict[str, float] = defaultdict(float)
    for row, w in zip(rows, weights, strict=True):
        class_sums[row["class_id"]] += w
    deltas = [
        math.log(max(len(active_classes) * (class_sums[cls_name] / samples), 1e-12))
        for cls_name in active_classes
    ]
    return weights, deltas


def prior_matched_ce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    log_prior_offset: torch.Tensor,
    label_smoothing: float = 0.02,
    *,
    hard_pairs: Sequence[tuple[int, int]] | None = None,
    hard_pair_weight: float = 0.0,
    hard_pair_reduction: str = "concat_mean",
    hard_pair_weights: Sequence[float] | None = None,
) -> torch.Tensor:
    """Prior-matched cross-entropy with prior-weighted smoothing for zero inference bias."""
    if not 0.0 <= label_smoothing < 1.0:
        raise ValueError("label_smoothing must be in [0, 1)")
    if (
        isinstance(hard_pair_weight, bool)
        or not isinstance(hard_pair_weight, (int, float))
        or not math.isfinite(hard_pair_weight)
        or hard_pair_weight < 0.0
    ):
        raise ValueError("hard_pair_weight must be a finite non-negative number")
    resolved_pair_weights = _validate_hard_pair_config(
        hard_pairs, float(hard_pair_weight), hard_pair_reduction, hard_pair_weights
    )
    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    offset = log_prior_offset.to(device=logits.device, dtype=compute_dtype)
    shifted = logits.to(dtype=compute_dtype) + offset
    log_probs = F.log_softmax(shifted, dim=-1)
    nll = -log_probs.gather(dim=-1, index=target.unsqueeze(-1)).squeeze(-1)
    if label_smoothing == 0.0:
        loss = nll.mean()
    else:
        pi = F.softmax(offset, dim=-1)
        smooth = -(log_probs * pi).sum(dim=-1)
        loss = ((1.0 - label_smoothing) * nll + label_smoothing * smooth).mean()

    if hard_pairs is not None:
        num_classes = int(logits.shape[-1])
        for a, b in hard_pairs:
            if (
                type(a) is not int
                or type(b) is not int
                or not 0 <= a < num_classes
                or not 0 <= b < num_classes
                or a == b
            ):
                raise ValueError(
                    f"Invalid hard pair ({a!r}, {b!r}) for {num_classes} classes"
                )
        if hard_pair_reduction == "batch_mean":
            pair_ws = (
                resolved_pair_weights
                if resolved_pair_weights is not None
                else tuple(float(hard_pair_weight) for _ in hard_pairs)
            )
            batch_size = int(logits.shape[0])
            if hard_pairs and batch_size > 0 and any(w > 0.0 for w in pair_ws):
                probs = F.softmax(shifted, dim=-1)
                hp_total = torch.zeros((), device=logits.device, dtype=compute_dtype)
                for (a, b), w in zip(hard_pairs, pair_ws, strict=True):
                    if w <= 0.0:
                        continue
                    mask_a = target == a
                    if bool(mask_a.any()):
                        hp_total = (
                            hp_total
                            + w * (-torch.log((1.0 - probs[mask_a, b]).clamp_min(1e-7))).sum()
                        )
                loss = loss + hp_total / batch_size
        elif hard_pair_weight > 0.0 and hard_pairs:
            probs = F.softmax(shifted, dim=-1)
            penalties: list[torch.Tensor] = []
            for a, b in hard_pairs:
                mask_a = target == a
                if bool(mask_a.any()):
                    penalties.append(
                        -torch.log((1.0 - probs[mask_a, b]).clamp_min(1e-7))
                    )
            if penalties:
                loss = loss + float(hard_pair_weight) * torch.cat(penalties).mean()
    return loss


def continuous_c0_lr(
    global_step: int,
    total_steps: int,
    head_peak_lr: float,
    head_main_lr: float,
    backbone_lrs: dict[str, float],
    *,
    stage1_steps: int = 450,
    warmup_steps: int = 150,
) -> dict[str, float]:
    """C0 continuous learning rate schedule without step jumps at stage boundaries."""
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("total_steps must be a positive integer")
    if type(global_step) is not int or not 0 <= global_step <= total_steps:
        raise ValueError("global_step must be in [0, total_steps]")
    if type(stage1_steps) is not int or stage1_steps < 1:
        raise ValueError("stage1_steps must be a positive integer")
    if type(warmup_steps) is not int or warmup_steps < 1:
        raise ValueError("warmup_steps must be a positive integer")
    if (
        isinstance(head_peak_lr, bool)
        or not isinstance(head_peak_lr, (int, float))
        or not math.isfinite(head_peak_lr)
        or head_peak_lr <= 0
        or isinstance(head_main_lr, bool)
        or not isinstance(head_main_lr, (int, float))
        or not math.isfinite(head_main_lr)
        or head_main_lr <= 0
    ):
        raise ValueError("head learning rates must be positive and finite")
    for stage, lr_val in backbone_lrs.items():
        if (
            isinstance(lr_val, bool)
            or not isinstance(lr_val, (int, float))
            or not math.isfinite(lr_val)
            or lr_val < 0
        ):
            raise ValueError(f"invalid backbone learning rate for {stage}")

    if total_steps >= stage1_steps + warmup_steps:
        s1 = stage1_steps
        w = warmup_steps
        s2 = s1 + w
    else:
        s1 = max(1, min(stage1_steps, round(total_steps * 3 / 22)))
        w = max(1, min(warmup_steps, max(1, round(total_steps / 22))))
        s2 = min(total_steps, s1 + w)

    # Ensure Stage 1 finishes head warmup and decays to head_main_lr before Stage 2 begins.
    head_w = w if s1 > w else (max(1, s1 // 3) if s1 >= 2 else 1)
    stage2_head_start = head_main_lr if s1 > head_w else head_peak_lr

    if global_step <= head_w:
        ratio = global_step / max(head_w, 1)
        head_lr = 0.1 * head_peak_lr + 0.9 * head_peak_lr * ratio
    elif global_step <= s1:
        t = (global_step - head_w) / max(s1 - head_w, 1)
        head_lr = head_main_lr + 0.5 * (head_peak_lr - head_main_lr) * (
            1.0 + math.cos(math.pi * t)
        )
    else:
        t = (global_step - s1) / max(total_steps - s1, 1)
        head_lr = stage2_head_start * (
            0.05 + 0.5 * 0.95 * (1.0 + math.cos(math.pi * t))
        )

    result: dict[str, float] = {"head": float(head_lr)}
    for stage, target_lr in backbone_lrs.items():
        if global_step <= s1:
            lr = 0.0
        elif global_step <= s2:
            lr = target_lr * ((global_step - s1) / max(s2 - s1, 1))
        else:
            t = (global_step - s2) / max(total_steps - s2, 1)
            lr = target_lr * (0.05 + 0.5 * 0.95 * (1.0 + math.cos(math.pi * t)))
        result[stage] = float(lr)
    return result


def ema_decay(ema_updates: int, max_decay: float = 0.993) -> float:
    """Warmup EMA decay rate min(max_decay, (1 + t) / (10 + t))."""
    if type(ema_updates) is not int or ema_updates < 0:
        raise ValueError("ema_updates must be a non-negative integer")
    return min(float(max_decay), (1.0 + ema_updates) / (10.0 + ema_updates))


def _finite_metric(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return 0.0
    return float(value)


def _finite_metric_or_none(metrics: dict[str, Any], key: str) -> float | None:
    if key not in metrics:
        return None
    value = metrics[key]
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        return None
    return float(value)


_GUARDRAIL_METRIC_MAP: dict[str, str] = {
    "min_healthy_nonlab_recall": "recall_nonlab_healthy",
    "min_negative_recall": "recall_negative",
    "min_bs_nonlab_f1": "f1_nonlab_bs",
    "min_bs_nonlab_precision": "precision_nonlab_bs",
    "min_bs_nonlab_recall": "recall_nonlab_bs",
    "min_eb_nonlab_precision": "precision_nonlab_eb",
    "min_eb_nonlab_f1": "f1_nonlab_eb",
}


def _validate_guardrail_thresholds(
    guardrail_thresholds: dict[str, float] | None,
) -> None:
    if guardrail_thresholds is None:
        return
    if not isinstance(guardrail_thresholds, dict) or not guardrail_thresholds:
        raise ValueError("guardrail_thresholds must not be empty")
    unknown = set(guardrail_thresholds) - set(_GUARDRAIL_METRIC_MAP)
    if unknown:
        raise ValueError(f"Unknown guardrail_thresholds keys: {sorted(unknown)}")
    for key, threshold in guardrail_thresholds.items():
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError(
                f"Invalid guardrail threshold for {key}: {threshold!r}"
            )


def selection_key(
    metrics: dict[str, Any],
    *,
    guardrail_thresholds: dict[str, float] | None = None,
    min_bs_support: int = 0,
) -> tuple[bool, float, float, float]:
    """Hierarchical 4-level checkpoint ranker; always returns a deterministic tuple."""
    if type(min_bs_support) is not int or min_bs_support < 0:
        raise ValueError("min_bs_support must be a non-negative integer")
    s_select = _finite_metric(metrics.get("s_select"))
    r_healthy = _finite_metric(metrics.get("recall_nonlab_healthy"))
    p_bs = _finite_metric(metrics.get("precision_nonlab_bs"))
    r_negative = _finite_metric(metrics.get("recall_negative"))
    support_ok = (
        min_bs_support == 0
        or _finite_metric(metrics.get("support_nonlab_bs")) >= min_bs_support
    )
    if guardrail_thresholds is None:
        guardrail_passed = bool(
            support_ok and r_healthy >= 0.85 and p_bs >= 0.70 and r_negative >= 0.90
        )
    else:
        _validate_guardrail_thresholds(guardrail_thresholds)
        guardrail_passed = bool(
            support_ok
            and all(
                (mv := _finite_metric_or_none(metrics, _GUARDRAIL_METRIC_MAP[k]))
                is not None
                and mv >= float(v)
                for k, v in guardrail_thresholds.items()
            )
        )
    return (
        guardrail_passed,
        round(s_select, 8),
        round(r_healthy, 8),
        round(p_bs, 8),
    )


def _compute_val_select_metrics(
    rows: list[dict[str, str]],
    predictions: list[str],
    *,
    classes: Sequence[str] = CLASSES,
    min_class_support: int = 10,
    s_select_version: str = "v2",
) -> dict[str, Any]:
    active_classes = _validate_classes(classes)
    if s_select_version not in ("v2", "v3"):
        raise ValueError(f"Unsupported s_select_version: {s_select_version!r}")
    if type(min_class_support) is not int or min_class_support < 1:
        raise ValueError("min_class_support must be a positive integer")
    neg_class = active_classes[-1]
    nonlab = [
        (r, p)
        for r, p in zip(rows, predictions, strict=True)
        if r.get("domain") != "controlled" and not _is_negative(r["class_id"])
    ]
    healthy_classes = {c for c in active_classes[:-1] if c.endswith("healthy")}
    healthy_pairs = [
        (r["class_id"], p) for r, p in nonlab if r["class_id"] in healthy_classes
    ]
    recall_healthy = (
        sum(1 for gt, p in healthy_pairs if p == gt) / len(healthy_pairs)
        if healthy_pairs
        else 0.0
    )

    if "bacterial_spot" in active_classes:
        support_bs = sum(1 for r, _ in nonlab if r["class_id"] == "bacterial_spot")
        bs_pred = [r for r, p in nonlab if p == "bacterial_spot"]
        bs_tp = sum(1 for r in bs_pred if r["class_id"] == "bacterial_spot")
        precision_bs = (bs_tp / len(bs_pred)) if bs_pred else 0.0
        recall_bs = (bs_tp / support_bs) if support_bs else 0.0
        f1_bs = (
            (2.0 * bs_tp / (support_bs + len(bs_pred)))
            if (support_bs + len(bs_pred)) > 0
            else 0.0
        )
    else:
        # shortcut: guardrail BS chỉ có nghĩa với lá
        support_bs = 0
        precision_bs = 1.0
        recall_bs = 1.0
        f1_bs = 1.0

    if "early_blight" in active_classes:
        support_eb = sum(1 for r, _ in nonlab if r["class_id"] == "early_blight")
        eb_pred = [r for r, p in nonlab if p == "early_blight"]
        eb_pred_count = len(eb_pred)
        eb_tp = sum(1 for r in eb_pred if r["class_id"] == "early_blight")
        eb_fp = eb_pred_count - eb_tp
        eb_fn = support_eb - eb_tp
        precision_eb = (eb_tp / eb_pred_count) if eb_pred_count else 0.0
        recall_eb = (eb_tp / support_eb) if support_eb else 0.0
        f1_eb = (
            (2.0 * eb_tp / (support_eb + eb_pred_count))
            if (support_eb + eb_pred_count) > 0
            else 0.0
        )
    else:
        # shortcut: guardrail EB chỉ có nghĩa với lá
        support_eb = 0
        eb_tp = 0
        eb_fp = 0
        eb_fn = 0
        eb_pred_count = 0
        precision_eb = 1.0
        recall_eb = 1.0
        f1_eb = 1.0

    neg_pairs = [
        (r, p)
        for r, p in zip(rows, predictions, strict=True)
        if r["class_id"] == neg_class
    ]
    recall_neg = (
        sum(1 for _, p in neg_pairs if p == neg_class) / len(neg_pairs)
        if neg_pairs
        else 0.0
    )

    # Source-balanced macro-F1 on non-lab tomato rows + per-class non-lab macro-F1.
    sources = sorted({r.get("source") or "" for r, _ in nonlab})
    source_f1s: list[float] = []
    for source in sources:
        sub = [
            (r["class_id"], p) for r, p in nonlab if (r.get("source") or "") == source
        ]
        present = sorted({gt for gt, _ in sub})
        f1s: list[float] = []
        for cls_name in present:
            tp = sum(1 for gt, pr in sub if gt == cls_name and pr == cls_name)
            sup = sum(1 for gt, _ in sub if gt == cls_name)
            pred_cnt = sum(1 for _, pr in sub if pr == cls_name)
            f1s.append((2.0 * tp / (sup + pred_cnt)) if (sup + pred_cnt) > 0 else 0.0)
        if f1s:
            source_f1s.append(sum(f1s) / len(f1s))
    source_macro_f1 = sum(source_f1s) / len(source_f1s) if source_f1s else 0.0

    nonlab_class_f1s: list[float] = []
    for cls_name in active_classes[:-1]:
        sup = sum(1 for r, _ in nonlab if r["class_id"] == cls_name)
        if sup < min_class_support:
            continue
        tp = sum(1 for r, p in nonlab if r["class_id"] == cls_name and p == cls_name)
        pred_cnt = sum(1 for _, p in nonlab if p == cls_name)
        nonlab_class_f1s.append(
            (2.0 * tp / (sup + pred_cnt)) if (sup + pred_cnt) > 0 else 0.0
        )
    nonlab_class_macro_f1 = (
        sum(nonlab_class_f1s) / len(nonlab_class_f1s) if nonlab_class_f1s else 0.0
    )

    all_f1s: list[float] = []
    for cls_name in active_classes[:-1]:
        sup = sum(1 for r in rows if r["class_id"] == cls_name)
        if sup == 0:
            continue
        tp = sum(
            1
            for r, p in zip(rows, predictions, strict=True)
            if r["class_id"] == cls_name and p == cls_name
        )
        pred_cnt = sum(1 for p in predictions if p == cls_name)
        all_f1s.append((2.0 * tp / (sup + pred_cnt)) if (sup + pred_cnt) > 0 else 0.0)
    tomato_macro_f1 = sum(all_f1s) / len(all_f1s) if all_f1s else 0.0

    if s_select_version == "v3":
        s_select = (
            0.45 * nonlab_class_macro_f1
            + 0.30 * source_macro_f1
            + 0.15 * tomato_macro_f1
            + 0.10 * recall_neg
        )
    else:
        s_select = 0.70 * source_macro_f1 + 0.20 * tomato_macro_f1 + 0.10 * recall_neg
    return {
        "s_select": float(s_select),
        "source_macro_f1_nonlab": float(source_macro_f1),
        "nonlab_class_macro_f1": float(nonlab_class_macro_f1),
        "tomato_macro_f1": float(tomato_macro_f1),
        "recall_nonlab_healthy": float(recall_healthy),
        "precision_nonlab_bs": float(precision_bs),
        "recall_nonlab_bs": float(recall_bs),
        "f1_nonlab_bs": float(f1_bs),
        "support_nonlab_bs": int(support_bs),
        "precision_nonlab_eb": float(precision_eb),
        "recall_nonlab_eb": float(recall_eb),
        "f1_nonlab_eb": float(f1_eb),
        "support_nonlab_eb": int(support_eb),
        "tp_nonlab_eb": int(eb_tp),
        "fp_nonlab_eb": int(eb_fp),
        "fn_nonlab_eb": int(eb_fn),
        "pred_nonlab_eb": int(eb_pred_count),
        "recall_negative": float(recall_neg),
    }


@torch.inference_mode()
def collect_tta_logits(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    horizontal_flip: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Collect 1-view or 2-view horizontal-flip TTA logits strictly in FP32 (TF32 disabled)."""
    model.eval()
    prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    all_logits: list[NDArray[np.float64]] = []
    all_targets: list[NDArray[np.int64]] = []
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            for pixels, targets in loader:
                x = pixels.to(device=device, dtype=torch.float32, non_blocking=True)
                logits_orig = model(x).float()
                if horizontal_flip:
                    logits_flip = model(x.flip(-1)).float()
                    logits = (logits_orig + logits_flip) * 0.5
                else:
                    logits = logits_orig
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Non-finite logits encountered during evaluation")
                all_logits.append(logits.cpu().numpy().astype(np.float64))
                all_targets.append(targets.cpu().numpy().astype(np.int64))
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    if not all_logits:
        raise ValueError("Evaluation loader must not be empty")
    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(pending, path)


def _purge_exported_bundle(
    output_dir: Path,
    *,
    model_version: str,
    frozen_models_path: Path | None = None,
) -> None:
    export_dir = output_dir / "model"
    if export_dir.is_dir():
        shutil.rmtree(export_dir)
    (output_dir / "frozen-model.json").unlink(missing_ok=True)
    models_lock_path = (
        frozen_models_path
        if frozen_models_path is not None
        else output_dir / "frozen-models.json"
    )
    if models_lock_path.is_file():
        try:
            loaded = json.loads(models_lock_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            if frozen_models_path is None:
                models_lock_path.unlink(missing_ok=True)
                return
            raise
        if (
            isinstance(loaded, dict)
            and isinstance(loaded.get("models"), dict)
            and model_version in loaded["models"]
        ):
            loaded["models"].pop(model_version, None)
            if frozen_models_path is None and not loaded["models"]:
                models_lock_path.unlink(missing_ok=True)
            else:
                _write_json_atomic(models_lock_path, loaded)


def calibrate_and_export(
    model: SpatialBiGruClassifier,
    val_calib_logits: torch.Tensor | NDArray[Any] | Sequence[Sequence[float]],
    val_calib_targets: torch.Tensor | NDArray[Any] | Sequence[int],
    output_dir: Path,
    *,
    model_version: str,
    target_coverage: float = 0.85,
    eval_size: int = 288,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    selected_epoch: int = 1,
    selected_variant: str = "ema",
    guardrail_passed: bool | None = None,
    artifact_kind: str = "trained",
    frozen_models_path: Path | None = None,
    extra_metadata: dict[str, Any] | None = None,
    classes: Sequence[str] = CLASSES,
    val_calib_domains: Sequence[str] | None = None,
    val_calib_sources: Sequence[str] | None = None,
    calib_domain_weights: dict[str, float] | None = None,
    threshold_scope: str = "all_in_domain",
    min_neg_rejection: float | None = None,
    test_time_horizontal_flip: bool = True,
    risk_coverage_thresholds: Sequence[float] = (
        0.65,
        0.70,
        0.75,
        0.80,
        0.85,
        0.90,
        0.93,
    ),
) -> dict[str, Any]:
    """Fit T & tau solely on in-domain rows (target != neg_idx), verify negatives, and export 3 files."""
    active_classes = _validate_classes(classes)
    neg_idx = len(active_classes) - 1
    if guardrail_passed is not None and type(guardrail_passed) is not bool:
        raise ValueError("guardrail_passed must be a boolean")
    if extra_metadata and "guardrail_passed" in extra_metadata:
        raise ValueError("Pass guardrail_passed explicitly, outside extra_metadata")
    if threshold_scope not in ("all_in_domain", "nonlab_in_domain"):
        raise ValueError(f"Unsupported threshold_scope: {threshold_scope!r}")
    if min_neg_rejection is not None:
        _validate_prob(min_neg_rejection, "min_neg_rejection")
    logits_np = np.asarray(
        val_calib_logits.detach().cpu().numpy()
        if isinstance(val_calib_logits, torch.Tensor)
        else val_calib_logits,
        dtype=np.float64,
    )
    targets_np = np.asarray(
        val_calib_targets.detach().cpu().numpy()
        if isinstance(val_calib_targets, torch.Tensor)
        else val_calib_targets
    )
    if (
        logits_np.ndim != 2
        or logits_np.shape[1] != len(active_classes)
        or targets_np.ndim != 1
        or len(targets_np) != len(logits_np)
    ):
        raise ValueError("Calibration logits/targets shape mismatch")
    if targets_np.dtype.kind not in "iu":
        raise ValueError("Calibration targets must be integer class indices")
    if val_calib_domains is not None and len(val_calib_domains) != len(logits_np):
        raise ValueError("val_calib_domains length must match calibration logits")
    if val_calib_sources is not None and len(val_calib_sources) != len(logits_np):
        raise ValueError("val_calib_sources length must match calibration logits")
    if threshold_scope == "nonlab_in_domain" and val_calib_domains is None:
        raise ValueError("threshold_scope='nonlab_in_domain' requires val_calib_domains")
    if calib_domain_weights is not None:
        if val_calib_domains is None:
            raise ValueError("calib_domain_weights requires val_calib_domains")
        if (
            set(calib_domain_weights) != {"nonlab", "controlled"}
            or any(
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0.0
                for v in calib_domain_weights.values()
            )
            or float(calib_domain_weights["nonlab"])
            + float(calib_domain_weights["controlled"])
            <= 0.0
        ):
            raise ValueError(
                "calib_domain_weights must specify finite non-negative 'nonlab' and 'controlled' weights with positive sum"
            )

    in_domain_mask = targets_np != neg_idx
    neg_mask = targets_np == neg_idx
    if not in_domain_mask.any():
        raise ValueError("Calibration requires at least one in-domain tomato sample")
    if not neg_mask.any():
        raise ValueError("Calibration requires at least one negative sample")

    in_logits = logits_np[in_domain_mask]
    in_targets = targets_np[in_domain_mask]
    in_indices = np.flatnonzero(in_domain_mask)

    in_domains: list[str] | None = (
        [str(val_calib_domains[int(i)]) for i in in_indices]
        if val_calib_domains is not None
        else None
    )
    in_sources: list[str] | None = (
        [str(val_calib_sources[int(i)]) for i in in_indices]
        if val_calib_sources is not None
        else None
    )

    nonlab_unit_w = np.zeros(len(in_logits), dtype=np.float64)
    nonlab_exact_w: list[Fraction] = [Fraction(0)] * len(in_logits)
    ctrl_unit_w = np.zeros(len(in_logits), dtype=np.float64)
    nonlab_mask: NDArray[np.bool_] | None = None
    if in_domains is not None:
        nonlab_mask = np.asarray([d != "controlled" for d in in_domains], dtype=np.bool_)
        nonlab_pos = [idx for idx, keep in enumerate(nonlab_mask) if keep]
        ctrl_pos = [idx for idx, keep in enumerate(nonlab_mask) if not keep]
        if nonlab_pos:
            if in_sources is not None:
                by_src: defaultdict[str, list[int]] = defaultdict(list)
                for pos in nonlab_pos:
                    by_src[in_sources[pos] or ""].append(pos)
                num_src = len(by_src)
                for positions in by_src.values():
                    exact_share = Fraction(1, num_src * len(positions))
                    float_share = float(exact_share)
                    for pos in positions:
                        nonlab_exact_w[pos] = exact_share
                        nonlab_unit_w[pos] = float_share
            else:
                exact_share = Fraction(1, len(nonlab_pos))
                float_share = float(exact_share)
                for pos in nonlab_pos:
                    nonlab_exact_w[pos] = exact_share
                    nonlab_unit_w[pos] = float_share
        if ctrl_pos:
            share = 1.0 / len(ctrl_pos)
            for pos in ctrl_pos:
                ctrl_unit_w[pos] = share

    if calib_domain_weights is not None:
        assert nonlab_mask is not None
        w_nonlab = float(calib_domain_weights["nonlab"]) if bool(nonlab_mask.any()) else 0.0
        w_ctrl = float(calib_domain_weights["controlled"]) if bool((~nonlab_mask).any()) else 0.0
        total_w = w_nonlab + w_ctrl
        if total_w <= 0.0:
            raise ValueError("calib_domain_weights selected zero total weight on val_calib")
        in_weights = (w_nonlab / total_w) * nonlab_unit_w + (w_ctrl / total_w) * ctrl_unit_w
        temp_fit = fit_temperature(in_logits, in_targets, sample_weights=in_weights)
    else:
        temp_fit = fit_temperature(in_logits, in_targets)

    try:
        if threshold_scope == "nonlab_in_domain":
            assert nonlab_mask is not None
            if not bool(nonlab_mask.any()):
                raise ValueError(
                    "threshold_scope='nonlab_in_domain' selected an empty nonlab slice"
                )
            threshold = select_weighted_coverage_threshold(
                in_logits,
                temp_fit.temperature,
                target_coverage,
                negative_class_index=neg_idx,
                sample_weights=nonlab_exact_w if in_sources is not None else None,
                include_mask=nonlab_mask,
            )
        else:
            threshold = select_coverage_threshold(
                in_logits,
                temp_fit.temperature,
                target_coverage,
                negative_class_index=neg_idx,
            )
    except ValueError as exc:
        if min_neg_rejection is None or "unattainable" not in str(exc).lower():
            raise
        tau_neg = select_negative_rejection_threshold(
            logits_np[neg_mask],
            temp_fit.temperature,
            min_neg_rejection,
            negative_class_index=neg_idx,
        )
        rc_curve = risk_coverage_summary(
            logits_np,
            targets_np,
            temp_fit.temperature,
            thresholds=risk_coverage_thresholds,
            negative_class_index=neg_idx,
        )
        unattainable_summary: dict[str, Any] = {
            "schema_version": 1,
            "model_version": model_version,
            "temperature_fit_scope": f"in_domain_{len(active_classes)}logits",
            "temperature": float(temp_fit.temperature),
            "nll_before": float(temp_fit.nll_before),
            "nll_after": float(temp_fit.nll_after),
            "at_bound": bool(temp_fit.at_bound),
            "threshold": None,
            "target_coverage": float(target_coverage),
            **(
                {"guardrail_passed": guardrail_passed}
                if guardrail_passed is not None
                else {}
            ),
            "in_domain_count": int(in_domain_mask.sum()),
            "negative_count": int(neg_mask.sum()),
            "in_domain_coverage": None,
            "weighted_nonlab_coverage": None,
            "per_source_coverage": {},
            "negative_false_accept_rate": None,
            "negative_rejection_rate": None,
            "negative_rejection_rate_at_threshold": None,
            "threshold_scope": threshold_scope,
            **(
                {"calib_domain_weights": dict(calib_domain_weights)}
                if calib_domain_weights is not None
                else {}
            ),
            "risk_coverage_curve": rc_curve,
            "calibration_status": "INFEASIBLE_BOTH",
            "hold": True,
            "hold_detail": "COVERAGE_UNATTAINABLE",
            "min_neg_rejection": float(min_neg_rejection),
            "tau_cov": None,
            "tau_neg": float(tau_neg) if tau_neg is not None else None,
            "feasible_interval": None,
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        _purge_exported_bundle(
            output_dir,
            model_version=model_version,
            frozen_models_path=frozen_models_path,
        )
        (output_dir / "selection-hold.json").unlink(missing_ok=True)
        _write_json_atomic(output_dir / "calibration.json", unattainable_summary)
        return unattainable_summary

    in_accept = acceptance_mask(
        in_logits,
        temp_fit.temperature,
        threshold,
        negative_class_index=neg_idx,
    )
    in_coverage_frac = Fraction(int(in_accept.sum()), len(in_accept))
    in_coverage = float(in_coverage_frac)

    weighted_nonlab_coverage_frac: Fraction | None = None
    weighted_nonlab_coverage: float | None = None
    if nonlab_mask is not None and bool(nonlab_mask.any()):
        weighted_nonlab_coverage_frac = sum(
            (
                w
                for w, keep, acc in zip(
                    nonlab_exact_w, nonlab_mask, in_accept, strict=True
                )
                if keep and acc
            ),
            Fraction(0),
        )
        weighted_nonlab_coverage = float(weighted_nonlab_coverage_frac)

    per_source_coverage: dict[str, float] = {}
    if in_sources is not None:
        in_by_src: defaultdict[str, list[int]] = defaultdict(list)
        for pos, src in enumerate(in_sources):
            in_by_src[src].append(pos)
        per_source_coverage = {
            src: float(np.mean(in_accept[positions]))
            for src, positions in sorted(in_by_src.items())
        }

    neg_accept = acceptance_mask(
        logits_np[neg_mask],
        temp_fit.temperature,
        threshold,
        negative_class_index=neg_idx,
    )
    neg_rejection_frac = Fraction(int((~neg_accept).sum()), len(neg_accept))
    neg_false_accept = float(neg_accept.mean())
    neg_rejection = 1.0 - neg_false_accept
    rc_curve = risk_coverage_summary(
        logits_np,
        targets_np,
        temp_fit.temperature,
        thresholds=risk_coverage_thresholds,
        negative_class_index=neg_idx,
    )

    calibration_summary: dict[str, Any] = {
        "schema_version": 1,
        "model_version": model_version,
        "temperature_fit_scope": f"in_domain_{len(active_classes)}logits",
        "temperature": float(temp_fit.temperature),
        "nll_before": float(temp_fit.nll_before),
        "nll_after": float(temp_fit.nll_after),
        "at_bound": bool(temp_fit.at_bound),
        "threshold": float(threshold),
        "target_coverage": float(target_coverage),
        **(
            {"guardrail_passed": guardrail_passed}
            if guardrail_passed is not None
            else {}
        ),
        "in_domain_count": int(in_domain_mask.sum()),
        "negative_count": int(neg_mask.sum()),
        "in_domain_coverage": in_coverage,
        "weighted_nonlab_coverage": weighted_nonlab_coverage,
        "per_source_coverage": per_source_coverage,
        "negative_false_accept_rate": neg_false_accept,
        "negative_rejection_rate": neg_rejection,
        "negative_rejection_rate_at_threshold": neg_rejection,
        "threshold_scope": threshold_scope,
        **(
            {"calib_domain_weights": dict(calib_domain_weights)}
            if calib_domain_weights is not None
            else {}
        ),
        "risk_coverage_curve": rc_curve,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    if min_neg_rejection is not None:
        tau_cov = float(threshold)
        tau_neg = select_negative_rejection_threshold(
            logits_np[neg_mask],
            temp_fit.temperature,
            min_neg_rejection,
            negative_class_index=neg_idx,
        )
        active_cov_frac = (
            weighted_nonlab_coverage_frac
            if threshold_scope == "nonlab_in_domain"
            else in_coverage_frac
        )
        feasible = (
            tau_neg is not None
            and tau_neg <= tau_cov
            and neg_rejection_frac >= Fraction(str(float(min_neg_rejection)))
            and active_cov_frac is not None
            and active_cov_frac >= Fraction(str(float(target_coverage)))
        )
        if not feasible:
            calibration_summary.update(
                {
                    "calibration_status": "INFEASIBLE_BOTH",
                    "hold": True,
                    "min_neg_rejection": float(min_neg_rejection),
                    "tau_cov": tau_cov,
                    "tau_neg": float(tau_neg) if tau_neg is not None else None,
                    "feasible_interval": None,
                }
            )
            _purge_exported_bundle(
                output_dir,
                model_version=model_version,
                frozen_models_path=frozen_models_path,
            )
            (output_dir / "selection-hold.json").unlink(missing_ok=True)
            _write_json_atomic(output_dir / "calibration.json", calibration_summary)
            return calibration_summary
        assert tau_neg is not None
        calibration_summary.update(
            {
                "calibration_status": "OK",
                "min_neg_rejection": float(min_neg_rejection),
                "tau_cov": tau_cov,
                "tau_neg": float(tau_neg),
                "feasible_interval": [float(tau_neg), tau_cov],
            }
        )

    export_dir = output_dir / "model"
    stage_dir = Path(tempfile.mkdtemp(prefix=".model-export-", dir=output_dir))
    try:
        cpu_state = {
            k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
        }
        weights_path = stage_dir / "model.safetensors"
        save_file(cpu_state, weights_path)
        if weights_path.stat().st_size > MAX_WEIGHT_BYTES:
            raise ValueError("Exported model.safetensors exceeds 256_000_000 bytes")

        head_proj_dim = getattr(model.head, "proj_dim", 512)
        head_hidden_dim = getattr(model.head, "hidden_dim", 256)
        meta: dict[str, Any] = {
            **(extra_metadata or {}),
            "schema_version": 1,
            "architecture": model.architecture,
            "use_gru_head": model.use_gru_head,
            "hidden_dim": int(head_hidden_dim),
            "proj_dim": int(head_proj_dim),
            "model_version": model_version,
            "class_ids": list(active_classes),
            "size": int(eval_size),
            "mean": [float(v) for v in mean],
            "std": [float(v) for v in std],
            "test_time_horizontal_flip": bool(test_time_horizontal_flip),
            "selected_epoch": int(selected_epoch),
            "selected_variant": selected_variant,
            "temperature": float(temp_fit.temperature),
            "threshold": float(threshold),
            "target_coverage": float(target_coverage),
            "artifact_kind": artifact_kind,
            **(
                {"guardrail_passed": guardrail_passed}
                if guardrail_passed is not None
                else {}
            ),
        }
        (stage_dir / "leaf-classifier.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        hashes = {name: _file_sha256(stage_dir / name) for name in EXPORT_LIMITS}
        release_manifest = {
            "schema_version": 1,
            "model_version": model_version,
            "architecture": model.architecture,
            "evaluation_size": int(eval_size),
            "temperature": float(temp_fit.temperature),
            "threshold": float(threshold),
            "artifact_kind": artifact_kind,
            "sha256": hashes,
        }
        (stage_dir / CNN_GRU_MANIFEST).write_text(
            json.dumps(release_manifest, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        validated = validate_cnn_gru_export(
            stage_dir,
            require_trained=(artifact_kind == "trained"),
            class_ids=None,
        )
        if validated["class_ids"] != active_classes:
            raise ValueError("Exported class_ids do not match active classes")
        if export_dir.exists():
            shutil.rmtree(export_dir)
        stage_dir.rename(export_dir)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    _write_json_atomic(output_dir / "calibration.json", calibration_summary)

    bundle_hashes = {name: _file_sha256(export_dir / name) for name in CNN_GRU_FILES}
    frozen_entry = {
        "schema_version": 1,
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "model_version": model_version,
        "architecture": model.architecture,
        "selected_epoch": int(selected_epoch),
        "selected_variant": selected_variant,
        "temperature": float(temp_fit.temperature),
        "threshold": float(threshold),
        "bundle_dir": str(export_dir),
        "files_sha256": bundle_hashes,
    }
    _write_json_atomic(output_dir / "frozen-model.json", frozen_entry)

    models_lock_path = (
        frozen_models_path
        if frozen_models_path is not None
        else output_dir / "frozen-models.json"
    )
    existing: dict[str, Any] = {"schema_version": 1, "models": {}}
    if models_lock_path.is_file():
        loaded = json.loads(models_lock_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("models"), dict):
            existing = loaded
    existing["models"][model_version] = frozen_entry
    _write_json_atomic(models_lock_path, existing)
    (output_dir / "selection-hold.json").unlink(missing_ok=True)

    return calibration_summary


DOMAIN_TO_ID: dict[str, int] = {
    "field": 0,
    "greenhouse": 1,
    "other": 2,
    "controlled": 3,
    "negative": 4,
}


def _validate_prob(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be a finite probability in [0, 1]")
    return float(value)


def _validate_range(
    bounds: tuple[float, float], name: str, *, min_low: float = 0.0, max_high: float | None = None
) -> tuple[float, float]:
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a 2-tuple")
    low, high = bounds
    if (
        isinstance(low, bool)
        or isinstance(high, bool)
        or not isinstance(low, (int, float))
        or not isinstance(high, (int, float))
        or not math.isfinite(low)
        or not math.isfinite(high)
        or low < min_low
        or low > high
        or (max_high is not None and high > max_high)
    ):
        raise ValueError(f"{name} has invalid bounds: {bounds!r}")
    return float(low), float(high)


class _CnnGruTrainTransform:
    def __init__(
        self,
        size: int,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        *,
        cooldown: bool = False,
        aug_profile: str = "v2",
        rrc_prob: float = 0.55,
        rrc_scale: tuple[float, float] = (0.55, 1.0),
        rrc_ratio: tuple[float, float] = (0.85, 1.18),
        bg_pool_paths: Sequence[Path] | None = None,
        bg_composite_prob: float = 0.55,
        bg_composite_prob_by_class: dict[str, float] | None = None,
        class_desat_prob: dict[str, float] | None = None,
        gamma_range: tuple[float, float] = (0.65, 1.55),
        shadow_prob: float = 0.30,
        blur_prob: float = 0.20,
        jpeg_prob: float = 0.30,
        vflip_prob: float = 0.30,
    ) -> None:
        if aug_profile not in ("v2", "v3_field"):
            raise ValueError(f"Unsupported aug_profile: {aug_profile!r}")
        self.size = size
        self.cooldown = bool(cooldown)
        self.aug_profile = aug_profile
        self.fill = tuple(round(v * 255) for v in mean)
        self.mean = mean
        self.std = std
        self.bg_composite_prob_by_class: dict[str, float] = (
            _validate_per_class_share(
                bg_composite_prob_by_class,
                "bg_composite_prob_by_class",
                None,
                allow_zero=True,
            )
            or {}
        )
        self.class_desat_prob: dict[str, float] = (
            _validate_per_class_share(
                class_desat_prob, "class_desat_prob", None, allow_zero=True
            )
            or {}
        )
        self.reset_stats()

        if aug_profile == "v2":
            jitter = (
                T.ColorJitter(0.14, 0.14, 0.12, 0.015)
                if cooldown
                else T.ColorJitter(0.28, 0.28, 0.24, 0.025)
            )
            ops: list[Any] = [
                T.RandomHorizontalFlip(0.5),
                T.RandomAffine(
                    20,
                    translate=(0.08, 0.08),
                    scale=(0.88, 1.12),
                    shear=6,
                    interpolation=T.InterpolationMode.BILINEAR,
                    fill=self.fill,
                ),
                T.RandomApply([jitter], p=0.80),
                T.PILToTensor(),
                T.ConvertImageDtype(torch.float32),
                T.Normalize(mean, std),
            ]
            if not cooldown:
                ops.append(
                    T.RandomErasing(
                        p=0.15, scale=(0.015, 0.07), ratio=(0.5, 2.0), value=0
                    )
                )
            self.pipeline: Any = T.Compose(ops)
            return

        # v3_field: enforce lesion-preserving crop floor (>= 0.55) and strict hue <= 0.025.
        self.rrc_prob = _validate_prob(rrc_prob, "rrc_prob")
        self.rrc_scale = _validate_range(
            rrc_scale, "rrc_scale", min_low=0.55, max_high=1.0
        )
        self.rrc_ratio = _validate_range(rrc_ratio, "rrc_ratio", min_low=1e-3)
        self.bg_pool_paths: tuple[Path, ...] = (
            tuple(Path(p) for p in bg_pool_paths) if bg_pool_paths else ()
        )
        self.bg_composite_prob = _validate_prob(bg_composite_prob, "bg_composite_prob")
        self.gamma_range = _validate_range(gamma_range, "gamma_range", min_low=1e-3)
        self.shadow_prob = _validate_prob(shadow_prob, "shadow_prob")
        self.blur_prob = _validate_prob(blur_prob, "blur_prob")
        self.jpeg_prob = _validate_prob(jpeg_prob, "jpeg_prob")
        self.vflip_prob = _validate_prob(vflip_prob, "vflip_prob")

        self._rrc = T.RandomResizedCrop(
            size,
            scale=self.rrc_scale,
            ratio=self.rrc_ratio,
            interpolation=T.InterpolationMode.BICUBIC,
        )
        self._rrc_controlled = T.RandomResizedCrop(
            size,
            scale=(max(0.65, self.rrc_scale[0]), self.rrc_scale[1]),
            ratio=self.rrc_ratio,
            interpolation=T.InterpolationMode.BICUBIC,
        )
        self._affine = T.RandomAffine(
            20,
            translate=(0.06, 0.06),
            scale=(0.90, 1.12),
            shear=5,
            interpolation=T.InterpolationMode.BILINEAR,
            fill=self.fill,
        )
        self._hflip = T.RandomHorizontalFlip(0.5)
        self._vflip = T.RandomVerticalFlip(self.vflip_prob)
        v3_jitter = (
            T.ColorJitter(0.15, 0.15, 0.125, 0.0125)
            if cooldown
            else T.ColorJitter(0.30, 0.30, 0.25, 0.025)
        )
        self._color_jitter = T.RandomApply([v3_jitter], p=0.75)
        self._blur = T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))
        self._to_float = T.Compose([T.PILToTensor(), T.ConvertImageDtype(torch.float32)])
        self._normalize = T.Normalize(mean, std)
        self._erasing = T.RandomErasing(
            p=0.10, scale=(0.01, 0.05), ratio=(0.5, 2.0), value=0
        )

    def reset_stats(self) -> None:
        self.bg_eligible_count: int = 0
        self.bg_attempt_count: int = 0
        self.bg_swapped_count: int = 0
        self.desat_eligible_count: int = 0
        self.desat_applied_count: int = 0
        self.last_flags: tuple[int, int, int, int, int] = (0, 0, 0, 0, 0)

    def get_stats(self) -> dict[str, int]:
        return {
            "bg_eligible_count": self.bg_eligible_count,
            "bg_attempt_count": self.bg_attempt_count,
            "bg_swapped_count": self.bg_swapped_count,
            "desat_eligible_count": self.desat_eligible_count,
            "desat_applied_count": self.desat_applied_count,
        }

    def _composite_background(self, rgb: Image.Image) -> Image.Image:
        arr = np.asarray(rgb, dtype=np.float32)
        border = np.concatenate(
            [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
        )
        # Skip textured/vignetted frames so border-median matting never punches holes or halos.
        if float(np.std(border, axis=0).mean()) > 28.0:
            return rgb
        bg_color = np.median(border, axis=0)
        dist = np.linalg.norm(arr - bg_color[None, None, :], axis=-1)
        fg_bool = dist > 28.0
        bg_fraction = float(1.0 - fg_bool.mean())
        if not 0.15 <= bg_fraction <= 0.85:
            return rgb
        fg_mask = fg_bool.astype(np.uint8) * 255
        with Image.fromarray(fg_mask, mode="L") as mask_img:
            feathered = mask_img.filter(ImageFilter.GaussianBlur(radius=1.5))
            alpha = np.asarray(feathered, dtype=np.float32) / 255.0

        bg_idx = int(torch.randint(len(self.bg_pool_paths), (1,)).item())
        with (
            Image.open(self.bg_pool_paths[bg_idx]) as raw_bg,
            ImageOps.exif_transpose(raw_bg) as oriented_bg,
        ):
            bg_rgb = oriented_bg.convert("RGB")
            try:
                w, h = rgb.size
                bg_short = min(bg_rgb.width, bg_rgb.height)
                ref_side = max(w, h)
                if (
                    bg_rgb.width < w
                    or bg_rgb.height < h
                    or bg_short > round(1.5 * ref_side)
                ):
                    scale_factor = 1.0 + 0.5 * float(torch.rand(()).item())
                    target_short = ref_side * scale_factor
                    scale = target_short / max(bg_short, 1)
                    new_w = max(w, round(bg_rgb.width * scale))
                    new_h = max(h, round(bg_rgb.height * scale))
                    bg_fitted = bg_rgb.resize(
                        (new_w, new_h),
                        resample=Image.Resampling.BICUBIC,
                    )
                else:
                    bg_fitted = bg_rgb
                try:
                    max_x = max(bg_fitted.width - w, 0)
                    max_y = max(bg_fitted.height - h, 0)
                    x0 = int(torch.randint(max_x + 1, (1,)).item()) if max_x else 0
                    y0 = int(torch.randint(max_y + 1, (1,)).item()) if max_y else 0
                    bg_crop = bg_fitted.crop((x0, y0, x0 + w, y0 + h))
                    bg_arr = np.asarray(bg_crop, dtype=np.float32)
                    bg_crop.close()
                finally:
                    if bg_fitted is not bg_rgb:
                        bg_fitted.close()
            finally:
                if bg_rgb is not oriented_bg:
                    bg_rgb.close()
        blended = (
            alpha[..., None] * arr + (1.0 - alpha[..., None]) * bg_arr
        ).clip(0.0, 255.0).astype(np.uint8)
        return Image.fromarray(blended, mode="RGB")

    def _apply_jpeg(self, img: Image.Image) -> Image.Image:
        quality = int(torch.randint(45, 91, (1,)).item())
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return decoded.convert("RGB")

    def _apply_shadow(self, tensor: torch.Tensor) -> torch.Tensor:
        _, h, w = tensor.shape
        yy = torch.linspace(-1.0, 1.0, h, dtype=tensor.dtype).unsqueeze(1)
        xx = torch.linspace(-1.0, 1.0, w, dtype=tensor.dtype).unsqueeze(0)
        strength = 0.55 + 0.35 * float(torch.rand(()).item())
        if float(torch.rand(()).item()) < 0.5:
            angle = float(torch.rand(()).item()) * 2.0 * math.pi
            grad = (xx * math.cos(angle) + yy * math.sin(angle) + 1.0) * 0.5
        else:
            cx = (float(torch.rand(()).item()) - 0.5) * 0.6
            cy = (float(torch.rand(()).item()) - 0.5) * 0.6
            grad = 1.0 - ((xx - cx) ** 2 + (yy - cy) ** 2).clamp(0.0, 1.0)
        mask = (strength + (1.0 - strength) * grad.clamp(0.0, 1.0)).unsqueeze(0)
        return (tensor * mask).clamp(0.0, 1.0)

    def __call__(
        self,
        image: Image.Image,
        *,
        is_controlled: bool = False,
        class_id: str | None = None,
    ) -> torch.Tensor:
        if not isinstance(image, Image.Image) or image.width <= 0 or image.height <= 0:
            raise ValueError("image must be a nonempty PIL image")
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("pixel_limit: input exceeds budget")
        self.last_flags = (0, 0, 0, 0, 0)
        bg_elig = bg_att = bg_swap = desat_elig = desat_app = 0
        with ImageOps.exif_transpose(image) as oriented:
            rgb = oriented.convert("RGB")
            try:
                if self.aug_profile == "v2":
                    with ImageOps.pad(
                        rgb,
                        (self.size, self.size),
                        method=Image.Resampling.BICUBIC,
                        color=self.fill,
                    ) as padded:
                        tensor: torch.Tensor = self.pipeline(padded)
                    return tensor.cpu()

                working = rgb
                if is_controlled and not self.cooldown and self.bg_pool_paths:
                    bg_elig = 1
                    self.bg_eligible_count += 1
                    eff_bg_prob = (
                        self.bg_composite_prob_by_class[class_id]
                        if class_id is not None
                        and class_id in self.bg_composite_prob_by_class
                        else self.bg_composite_prob
                    )
                    if float(torch.rand(()).item()) < eff_bg_prob:
                        bg_att = 1
                        self.bg_attempt_count += 1
                        working = self._composite_background(rgb)
                        if working is not rgb:
                            bg_swap = 1
                            self.bg_swapped_count += 1

                eff_rrc_prob = (
                    min(self.rrc_prob, 0.15) if self.cooldown else self.rrc_prob
                )
                if eff_rrc_prob > 0.0 and float(torch.rand(()).item()) < eff_rrc_prob:
                    geom: Image.Image = (
                        self._rrc_controlled(working)
                        if is_controlled
                        else self._rrc(working)
                    )
                else:
                    with ImageOps.pad(
                        working,
                        (self.size, self.size),
                        method=Image.Resampling.BICUBIC,
                        color=self.fill,
                    ) as padded:
                        geom = self._affine(padded)
                if working is not rgb:
                    working.close()

                geom = self._hflip(geom)
                if not self.cooldown and self.vflip_prob > 0.0:
                    geom = self._vflip(geom)
                geom = self._color_jitter(geom)
                if not self.cooldown:
                    desat_p = (
                        self.class_desat_prob.get(class_id, 0.0)
                        if class_id is not None
                        else 0.0
                    )
                    if desat_p > 0.0:
                        desat_elig = 1
                        self.desat_eligible_count += 1
                        if float(torch.rand(()).item()) < desat_p:
                            factor = 0.70 + 0.25 * float(torch.rand(()).item())
                            geom = ImageEnhance.Color(geom).enhance(factor)
                            desat_app = 1
                            self.desat_applied_count += 1
                    if self.blur_prob > 0.0 and float(torch.rand(()).item()) < self.blur_prob:
                        geom = self._blur(geom)
                    if self.jpeg_prob > 0.0 and float(torch.rand(()).item()) < self.jpeg_prob:
                        geom = self._apply_jpeg(geom)
                self.last_flags = (bg_elig, bg_att, bg_swap, desat_elig, desat_app)

                tensor_v3: torch.Tensor = self._to_float(geom)
                if not self.cooldown:
                    g_lo, g_hi = self.gamma_range
                    if (g_lo != 1.0 or g_hi != 1.0) and float(torch.rand(()).item()) < 0.50:
                        gamma = g_lo + (g_hi - g_lo) * float(torch.rand(()).item())
                        tensor_v3 = tensor_v3.clamp(0.0, 1.0).pow(gamma)
                    if self.shadow_prob > 0.0 and float(torch.rand(()).item()) < self.shadow_prob:
                        tensor_v3 = self._apply_shadow(tensor_v3)
                tensor_v3 = self._normalize(tensor_v3)
                if not self.cooldown:
                    tensor_v3 = self._erasing(tensor_v3)
            finally:
                if rgb is not oriented:
                    rgb.close()
        return tensor_v3.cpu()


class CnnGruImageDataset(Dataset[Any]):
    """Map-style dataset applying deterministic or seeded transforms on verified images."""

    def __init__(
        self,
        data_root: Path,
        rows: list[dict[str, str]],
        transform: Callable[[Image.Image], torch.Tensor],
        *,
        classes: Sequence[str] = CLASSES,
        return_domain_id: bool = False,
        return_aug_flags: bool = False,
    ) -> None:
        active_classes = _validate_classes(classes)
        self.data_root = data_root
        self.rows = rows
        self.transform = transform
        self.class_to_idx = {c: i for i, c in enumerate(active_classes)}
        self.return_domain_id = bool(return_domain_id)
        self.return_aug_flags = bool(return_aug_flags)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(
        self, index: int
    ) -> (
        tuple[torch.Tensor, int]
        | tuple[torch.Tensor, int, int]
        | tuple[torch.Tensor, int, torch.Tensor]
        | tuple[torch.Tensor, int, int, torch.Tensor]
    ):
        row = self.rows[index]
        with Image.open(self.data_root / row["path"]) as image:
            if isinstance(self.transform, _CnnGruTrainTransform):
                pixels = self.transform(
                    image,
                    is_controlled=(row.get("domain") == "controlled"),
                    class_id=row["class_id"],
                )
            else:
                pixels = self.transform(image)
        label = self.class_to_idx[row["class_id"]]
        if self.return_aug_flags:
            flags = torch.tensor(
                self.transform.last_flags
                if isinstance(self.transform, _CnnGruTrainTransform)
                else (0, 0, 0, 0, 0),
                dtype=torch.long,
            )
            if self.return_domain_id:
                return pixels, label, DOMAIN_TO_ID[_domain_bucket(row)], flags
            return pixels, label, flags
        if self.return_domain_id:
            return pixels, label, DOMAIN_TO_ID[_domain_bucket(row)]
        return pixels, label


def _apply_mild_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    p: float,
    beta_alpha: float = 0.4,
    min_lam: float = 0.65,
    max_lam: float = 0.90,
    negative_class_index: int = 8,
    intra_class_only: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply label-preserving mild CutMix on positive classes only."""
    _validate_prob(p, "cutmix_prob")
    _validate_range((min_lam, max_lam), "cutmix_lam", min_low=1e-3, max_high=1.0)
    if (
        isinstance(beta_alpha, bool)
        or not isinstance(beta_alpha, (int, float))
        or not math.isfinite(beta_alpha)
        or beta_alpha <= 0.0
    ):
        raise ValueError("beta_alpha must be positive and finite")
    batch = x.size(0)
    if p <= 0.0 or batch < 2 or float(torch.rand((), device="cpu").item()) >= p:
        return x, y
    labels = y.detach().cpu().tolist()
    partners: list[int] = list(range(batch))
    changed = False
    for idx, cls_val in enumerate(labels):
        if cls_val == negative_class_index:
            continue
        cands = [
            j
            for j, other_cls in enumerate(labels)
            if j != idx
            and other_cls != negative_class_index
            and (not intra_class_only or other_cls == cls_val)
        ]
        if cands:
            pick = int(torch.randint(len(cands), (1,), device="cpu").item())
            partners[idx] = cands[pick]
            changed = True
    if not changed:
        return x, y

    lam = float(torch.distributions.Beta(beta_alpha, beta_alpha).sample().item())
    lam = max(min_lam, min(max_lam, lam))
    _, _, h, w = x.shape
    cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
    cut_h = max(1, round(h * cut_ratio))
    cut_w = max(1, round(w * cut_ratio))
    cy = int(torch.randint(h, (1,), device="cpu").item())
    cx = int(torch.randint(w, (1,), device="cpu").item())
    y1 = max(0, cy - cut_h // 2)
    y2 = min(h, y1 + cut_h)
    x1 = max(0, cx - cut_w // 2)
    x2 = min(w, x1 + cut_w)

    mixed = x.clone()
    for idx, partner in enumerate(partners):
        if partner != idx:
            mixed[idx, :, y1:y2, x1:x2] = x[partner, :, y1:y2, x1:x2]
    return mixed, y


def _freeze_all_batchnorms(model: nn.Module) -> bool:
    all_eval = True
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            if module.training:
                all_eval = False
    return all_eval


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_val, cur_val in zip(
            ema_model.state_dict().values(),
            model.state_dict().values(),
            strict=True,
        ):
            if ema_val.is_floating_point():
                ema_val.mul_(decay).add_(
                    cur_val.detach().to(ema_val.device), alpha=1.0 - decay
                )
            else:
                ema_val.copy_(cur_val.detach().to(ema_val.device))


def save_atomic(state: dict[str, Any], path: Path) -> None:
    pending = path.with_suffix(".pending")
    torch.save(state, pending)
    os.replace(pending, path)


def _save_two_phase_checkpoint(
    out_dir: Path,
    *,
    state: dict[str, Any],
    best_state_dict: dict[str, torch.Tensor] | None,
    best_epoch: int,
    selected_variant: str,
    previous_best: Path | None,
) -> Path | None:
    artifacts = dict(state.get("artifacts", {}))
    best_path: Path | None = None
    if best_state_dict is not None and best_epoch > 0:
        best_path = out_dir / f"best-epoch-{best_epoch}-{selected_variant}.pt"
        if best_path != previous_best:
            save_atomic(
                {
                    "model": best_state_dict,
                    "epoch": best_epoch,
                    "variant": selected_variant,
                    "selection_key": state["best_key"],
                },
                best_path,
            )
            if previous_best is not None:
                artifacts.pop(previous_best.name, None)
        artifacts[best_path.name] = _file_sha256(best_path)
    save_atomic({**state, "artifacts": artifacts}, out_dir / "last.pt")
    state["artifacts"] = artifacts
    if previous_best is not None and previous_best != best_path:
        previous_best.unlink(missing_ok=True)
    return best_path


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    pending = dst.with_name(dst.name + ".pending")
    shutil.copy2(src, pending)
    os.replace(pending, dst)


def _mirror_checkpoint_to_drive(
    drive_dir: Path,
    output_dir: Path,
    best_file: Path | None,
    previous_best: Path | None,
) -> None:
    del previous_best
    drive_dir.mkdir(parents=True, exist_ok=True)
    if best_file is not None:
        drive_best = drive_dir / best_file.name
        if not drive_best.is_file() or _file_sha256(drive_best) != _file_sha256(best_file):
            _atomic_copy(best_file, drive_best)
    _atomic_copy(output_dir / "last.pt", drive_dir / "last.pt")
    history_path = output_dir / "history.json"
    if history_path.is_file():
        _atomic_copy(history_path, drive_dir / "history.json")
    keep_name = best_file.name if best_file is not None else ""
    for stale_best in drive_dir.glob("best-epoch-*.pt"):
        if stale_best.name != keep_name:
            stale_best.unlink(missing_ok=True)


def _normalize_sha256(digest: str, label: str = "expected_sha256") -> str:
    if (
        not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest.strip().lower()) is None
    ):
        raise ValueError(
            f"{label} must be a 64-char hex SHA-256 digest, got {digest!r}"
        )
    return digest.strip().lower()


def _download_pretrained_url(
    url: str, cache_dir: Path, *, expected_sha256: str | None = None
) -> Path:
    parsed = urlparse(url)
    filename = Path(parsed.path).name
    if parsed.scheme != "https" or not filename:
        raise ValueError(f"Unsupported pretrained_url: {url!r}")
    normalized_sha = (
        _normalize_sha256(expected_sha256, "expected_sha256")
        if expected_sha256 is not None
        else None
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / filename
    if target.is_file():
        if normalized_sha is not None:
            actual = _file_sha256(target)
            if actual != normalized_sha:
                raise ValueError(
                    f"Pretrained checkpoint SHA-256 mismatch for cached {target.name}: "
                    f"expected {normalized_sha}, got {actual}"
                )
        return target
    pending = target.with_name(target.name + ".pending")
    try:
        torch.hub.download_url_to_file(url, str(pending), progress=True)
        if normalized_sha is not None:
            actual = _file_sha256(pending)
            if actual != normalized_sha:
                raise ValueError(
                    f"Pretrained checkpoint SHA-256 mismatch for {filename}: "
                    f"expected {normalized_sha}, got {actual}"
                )
        os.replace(pending, target)
    except Exception:
        pending.unlink(missing_ok=True)
        raise
    return target


def _resolve_hard_pairs(
    hard_pairs: Sequence[tuple[str, str]] | Sequence[tuple[int, int]] | None,
    active_classes: tuple[str, ...],
) -> tuple[tuple[int, int], ...]:
    if hard_pairs is None:
        return ()
    class_to_idx = {c: i for i, c in enumerate(active_classes)}
    resolved: list[tuple[int, int]] = []
    for pair in hard_pairs:
        if len(pair) != 2:
            raise ValueError(f"Each hard pair must contain 2 items, got {pair!r}")
        a, b = pair[0], pair[1]
        if isinstance(a, str) and isinstance(b, str):
            if a not in class_to_idx or b not in class_to_idx or a == b:
                raise ValueError(f"Invalid class names in hard_pairs: {pair!r}")
            resolved.append((class_to_idx[a], class_to_idx[b]))
        elif type(a) is int and type(b) is int:
            if (
                not 0 <= a < len(active_classes)
                or not 0 <= b < len(active_classes)
                or a == b
            ):
                raise ValueError(f"Invalid class indices in hard_pairs: {pair!r}")
            resolved.append((a, b))
        else:
            raise ValueError(f"Invalid hard pair types: {pair!r}")
    return tuple(resolved)


def _resolve_data_relpath(data_root: Path, relpath: str, label: str) -> Path:
    root_resolved = data_root.resolve()
    candidate = (data_root / relpath).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"{label} escapes data_root: {relpath!r}")
    return data_root / relpath


def _resolve_registration_experiment(
    registration_path: Path,
    experiment_id: str,
    *,
    data_root: Path | None = None,
    init_checkpoint: Path | None = None,
    bg_pool_dir: Path | None = None,
) -> dict[str, Any]:
    reg = json.loads(registration_path.read_text(encoding="utf-8"))
    experiments = reg.get("experiments")
    if not isinstance(experiments, dict) or experiment_id not in experiments:
        raise ValueError(f"Unknown experiment {experiment_id!r} in {registration_path}")
    raw_classes = reg.get("classes")
    resolved_classes = (
        CLASSES if raw_classes is None else _validate_classes(raw_classes)
    )
    exp = experiments[experiment_id]
    pretrained_url = exp.get("pretrained_url")
    pretrained_weights: str | None = None
    source = str(exp.get("pretrained_source") or "")
    init_rel = exp.get("init_checkpoint_relpath")
    if pretrained_url is None and source.startswith("torchvision:"):
        pretrained_weights = source.split(":", 1)[1].split(".")[-1]
    elif pretrained_url is None and (
        source == "init_checkpoint" or init_rel is not None
    ):
        pretrained_weights = None
    elif pretrained_url is None:
        raise ValueError(f"Unsupported pretrained_source {source!r}")

    resolved_init_ckpt = init_checkpoint
    if resolved_init_ckpt is None and init_rel is not None and data_root is not None:
        resolved_init_ckpt = _resolve_data_relpath(
            data_root, str(init_rel), "init_checkpoint_relpath"
        )

    bg_rel = exp.get("bg_pool_relpath")
    resolved_bg_pool = bg_pool_dir
    if resolved_bg_pool is None and bg_rel is not None and data_root is not None:
        resolved_bg_pool = _resolve_data_relpath(
            data_root, str(bg_rel), "bg_pool_relpath"
        )

    raw_hard_pairs = exp.get("hard_pairs")
    resolved_hard_pairs: tuple[tuple[Any, Any], ...] | None = None
    if raw_hard_pairs is not None:
        if not isinstance(raw_hard_pairs, list):
            raise ValueError("hard_pairs in registration must be a list of 2-item pairs")
        pairs_list: list[tuple[Any, Any]] = []
        for entry in raw_hard_pairs:
            if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                raise ValueError(f"Invalid hard_pairs entry in registration: {entry!r}")
            pairs_list.append((entry[0], entry[1]))
        resolved_hard_pairs = tuple(pairs_list)

    if exp.get("model_version") is not None:
        resolved_model_version = str(exp["model_version"])
    else:
        raw_ver = f"{reg['run_id']}-{experiment_id.lower()}-{exp['name']}"
        resolved_model_version = (
            raw_ver if _name(raw_ver) else f"{reg['run_id']}-{experiment_id.lower()}"
        )
    if not _name(resolved_model_version):
        raise ValueError(f"invalid CNN-GRU model_version: {resolved_model_version!r}")

    raw_bg_prob = exp.get("bg_composite_prob")
    resolved_bg_prob = (
        0.55
        if raw_bg_prob is None
        else _validate_prob(raw_bg_prob, "bg_composite_prob")
    )
    raw_sampler_shares = exp.get("sampler_domain_shares")
    resolved_sampler_shares: dict[str, float] | None = None
    if raw_sampler_shares is not None:
        if not isinstance(raw_sampler_shares, dict) or any(
            isinstance(v, bool) or not isinstance(v, (int, float))
            for v in raw_sampler_shares.values()
        ):
            raise ValueError(
                "sampler_domain_shares must map domain names to finite positive numbers"
            )
        resolved_sampler_shares = {
            str(k): float(v) for k, v in raw_sampler_shares.items()
        }
    raw_select_cooldown = exp.get("select_cooldown_only", False)
    if type(raw_select_cooldown) is not bool:
        raise ValueError("select_cooldown_only must be a boolean")
    raw_min_neg_rej = exp.get("min_neg_rejection")
    resolved_min_neg_rej = (
        _validate_prob(raw_min_neg_rej, "min_neg_rejection")
        if raw_min_neg_rej is not None
        else None
    )

    raw_guardrails = exp.get("guardrail_thresholds")
    _validate_guardrail_thresholds(raw_guardrails)
    active_class_set = set(resolved_classes)
    resolved_per_class_caps = _validate_per_class_nested(
        exp.get("per_class_caps"),
        "per_class_caps",
        active_class_set,
        positive_only=False,
    )
    resolved_per_class_max_domain_shares = _validate_per_class_nested(
        exp.get("per_class_max_domain_shares"),
        "per_class_max_domain_shares",
        active_class_set,
        positive_only=True,
        max_val=1.0,
    )
    resolved_per_class_max_source_share = _validate_per_class_share(
        exp.get("per_class_max_source_share"),
        "per_class_max_source_share",
        active_class_set,
    )
    resolved_transfer_order = _validate_transfer_order(
        exp.get("source_cap_transfer_order")
    )
    resolved_hard_pair_reduction = str(exp.get("hard_pair_reduction", "concat_mean"))
    resolved_hp_idx = _resolve_hard_pairs(resolved_hard_pairs, resolved_classes)
    resolved_hard_pair_weights = _validate_hard_pair_config(
        resolved_hp_idx if resolved_hard_pairs is not None else None,
        float(exp.get("hard_pair_weight", 0.0)),
        resolved_hard_pair_reduction,
        exp.get("hard_pair_weights"),
    )
    resolved_bg_prob_by_class = _validate_per_class_share(
        exp.get("bg_composite_prob_by_class"),
        "bg_composite_prob_by_class",
        active_class_set,
        allow_zero=True,
    )
    resolved_class_desat_prob = _validate_per_class_share(
        exp.get("class_desat_prob"),
        "class_desat_prob",
        active_class_set,
        allow_zero=True,
    )
    return {
        "architecture": str(exp["architecture"]),
        "use_gru_head": bool(exp["use_gru_head"]),
        "hidden_dim": int(exp.get("hidden_dim", 256)),
        "proj_dim": int(exp.get("proj_dim", 512)),
        "model_version": resolved_model_version,
        "pretrained_weights": pretrained_weights,
        "pretrained_url": str(pretrained_url) if pretrained_url is not None else None,
        "pretrained_sha256": (
            _normalize_sha256(exp["pretrained_sha256"], "pretrained_sha256")
            if exp.get("pretrained_sha256") is not None
            else None
        ),
        "init_checkpoint": resolved_init_ckpt,
        "stochastic_depth_prob": (
            float(exp["stochastic_depth"])
            if exp.get("stochastic_depth") is not None
            else None
        ),
        "freeze_bn_eval": bool(exp.get("freeze_bn_eval", True)),
        "mixstyle": bool(exp.get("mixstyle", False)),
        "mixstyle_p": float(exp.get("mixstyle_p", 0.35)),
        "mixstyle_alpha": float(exp.get("mixstyle_alpha", 0.1)),
        "mixstyle_cross_domain": bool(exp.get("mixstyle_cross_domain", False)),
        "size": int(exp["input_size"]),
        "epochs": int(exp["epochs"]),
        "stage1_epochs": (
            int(exp["stage1_epochs"]) if exp.get("stage1_epochs") is not None else None
        ),
        "cooldown_epochs": int(exp["cooldown_epochs"]),
        "cooldown_label_smoothing": (
            float(exp["cooldown_label_smoothing"])
            if exp.get("cooldown_label_smoothing") is not None
            else None
        ),
        "aug_profile": str(exp.get("aug_profile", "v2")),
        "bg_pool_dir": resolved_bg_pool,
        "bg_composite_prob": resolved_bg_prob,
        "bg_composite_prob_by_class": resolved_bg_prob_by_class,
        "class_desat_prob": resolved_class_desat_prob,
        "cutmix_prob": float(exp.get("cutmix_prob", 0.0)),
        "samples": int(exp["samples_per_epoch"]),
        "batch_size": int(exp["batch_size"]),
        "head_peak_lr": float(exp["head_peak_lr"]),
        "head_main_lr": float(exp["head_main_lr"]),
        "backbone_lrs": {k: float(v) for k, v in exp["backbone_lrs"].items()},
        "weight_decay": float(exp.get("weight_decay", 0.05)),
        "label_smoothing": float(exp["label_smoothing"]),
        "ema_start_epoch": int(exp["ema_start_epoch"]),
        "ema_max_decay": float(exp["ema_max_decay"]),
        "target_coverage": float(exp.get("target_coverage", reg["target_coverage"])),
        **(
            {"test_time_horizontal_flip": bool(exp["test_time_horizontal_flip"])}
            if "test_time_horizontal_flip" in exp
            else {}
        ),
        "sampler_caps": (
            {str(k): float(v) for k, v in exp["sampler_caps"].items()}
            if exp.get("sampler_caps") is not None
            else None
        ),
        "max_class_ratio": (
            float(exp["max_class_ratio"])
            if exp.get("max_class_ratio") is not None
            else None
        ),
        "max_source_share": (
            float(exp["max_source_share"])
            if exp.get("max_source_share") is not None
            else None
        ),
        "max_domain_shares": (
            {str(k): float(v) for k, v in exp["max_domain_shares"].items()}
            if exp.get("max_domain_shares") is not None
            else None
        ),
        "per_class_caps": resolved_per_class_caps,
        "per_class_max_domain_shares": resolved_per_class_max_domain_shares,
        "per_class_max_source_share": resolved_per_class_max_source_share,
        "source_cap_transfer_order": resolved_transfer_order,
        "sampler_domain_shares": resolved_sampler_shares,
        "select_cooldown_only": raw_select_cooldown,
        "hard_pairs": resolved_hard_pairs,
        "hard_pair_weight": float(exp.get("hard_pair_weight", 0.0)),
        "hard_pair_reduction": resolved_hard_pair_reduction,
        "hard_pair_weights": resolved_hard_pair_weights,
        "s_select_version": str(exp.get("s_select_version", "v2")),
        "guardrail_thresholds": (
            {str(k): float(v) for k, v in exp["guardrail_thresholds"].items()}
            if exp.get("guardrail_thresholds") is not None
            else None
        ),
        "min_bs_support": int(exp.get("min_bs_support", 0)),
        "calib_domain_weights": (
            {str(k): float(v) for k, v in exp["calib_domain_weights"].items()}
            if exp.get("calib_domain_weights") is not None
            else None
        ),
        "threshold_scope": str(exp.get("threshold_scope", "all_in_domain")),
        "min_neg_rejection": resolved_min_neg_rej,
        "classes": resolved_classes,
    }


def _load_manifest_rows(
    manifest_csv: Path,
    data_root: Path,
    *,
    verify_hashes: bool = False,
    classes: Sequence[str] = CLASSES,
) -> list[dict[str, str]]:
    active_classes = _validate_classes(classes)
    active_set = set(active_classes)
    with manifest_csv.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty manifest: {manifest_csv}")
    for row in rows:
        if row.get("class_id") not in active_set or row.get("split") not in {
            "train",
            "val_select",
            "val_calib",
        }:
            raise ValueError(f"Invalid row in manifest: {row}")
        img_path = (data_root / row["path"]).resolve()
        if not img_path.is_relative_to(data_root.resolve()) or not img_path.is_file():
            raise ValueError(f"Missing image in manifest: {row['path']}")
        if verify_hashes and _file_sha256(img_path) != row.get("sha256"):
            raise ValueError(f"SHA-256 mismatch for {row['path']}")
    return rows


def _cuda_transfer_and_amp(
    device: torch.device, architecture: str
) -> tuple[bool, bool]:
    """Use FP32 for EfficientNetV2 on CUDA because MBConv+SE+SiLU overflows float16."""
    is_cuda = device.type == "cuda"
    use_amp = is_cuda and not architecture.startswith("efficientnet")
    return is_cuda, use_amp


def train_cnn_gru(
    manifest_csv: Path,
    data_root: Path,
    output_dir: Path,
    *,
    architecture: str = "resnet50",
    use_gru_head: bool = True,
    hidden_dim: int = 256,
    proj_dim: int = 512,
    model_version: str = "cnn-gru-v1",
    pretrained_weights: str | None = None,
    pretrained_url: str | None = None,
    pretrained_sha256: str | None = None,
    convnext_checkpoint: Path | None = None,
    init_checkpoint: Path | None = None,
    init_checkpoint_sha256: str | None = None,
    stochastic_depth_prob: float | None = None,
    freeze_bn_eval: bool = True,
    mixstyle: bool = False,
    mixstyle_p: float = 0.35,
    mixstyle_alpha: float = 0.1,
    mixstyle_cross_domain: bool = False,
    size: int = 288,
    epochs: int = 22,
    stage1_epochs: int | None = None,
    cooldown_epochs: int = 3,
    cooldown_label_smoothing: float | None = None,
    aug_profile: str = "v2",
    bg_pool_dir: Path | None = None,
    bg_composite_prob: float = 0.55,
    bg_composite_prob_by_class: dict[str, float] | None = None,
    class_desat_prob: dict[str, float] | None = None,
    cutmix_prob: float = 0.0,
    samples: int = 4800,
    batch_size: int = 32,
    grad_accum: int = 1,
    workers: int = 0,
    seed: int = 42,
    head_peak_lr: float = 8e-4,
    head_main_lr: float = 3e-4,
    backbone_lrs: dict[str, float] | None = None,
    weight_decay: float = 0.05,
    label_smoothing: float = 0.02,
    ema_start_epoch: int = 4,
    ema_max_decay: float = 0.993,
    target_coverage: float = 0.85,
    sampler_caps: dict[str, float] | None = None,
    max_class_ratio: float | None = None,
    max_source_share: float | None = None,
    max_domain_shares: dict[str, float] | None = None,
    per_class_caps: dict[str, dict[str, float]] | None = None,
    per_class_max_domain_shares: dict[str, dict[str, float]] | None = None,
    per_class_max_source_share: dict[str, float] | None = None,
    source_cap_transfer_order: Sequence[str] | None = None,
    sampler_domain_shares: dict[str, float] | None = None,
    select_cooldown_only: bool = False,
    hard_pairs: Sequence[tuple[str, str]] | Sequence[tuple[int, int]] | None = None,
    hard_pair_weight: float = 0.0,
    hard_pair_reduction: str = "concat_mean",
    hard_pair_weights: Sequence[float] | None = None,
    s_select_version: str = "v2",
    guardrail_thresholds: dict[str, float] | None = None,
    min_bs_support: int = 0,
    calib_domain_weights: dict[str, float] | None = None,
    threshold_scope: str = "all_in_domain",
    min_neg_rejection: float | None = None,
    test_time_horizontal_flip: bool = True,
    artifact_kind: str = "trained",
    device_name: str | None = None,
    verify_hashes: bool = False,
    stop_after_epoch: int | None = None,
    frozen_models_path: Path | None = None,
    drive_dir: Path | None = None,
    classes: Sequence[str] = CLASSES,
) -> dict[str, Any]:
    """Train, validate, resume atomically, calibrate, and export 3-file CNN-GRU bundle."""
    active_classes = _validate_classes(classes)
    if not _name(model_version):
        raise ValueError(f"invalid CNN-GRU model_version: {model_version!r}")
    if architecture not in SUPPORTED_BACKBONES:
        raise ValueError("unsupported architecture")
    if min(epochs, samples, batch_size, grad_accum) < 1:
        raise ValueError("epochs, samples, batch_size and grad_accum must be positive")
    normalized_pretrained_sha = (
        _normalize_sha256(pretrained_sha256, "pretrained_sha256")
        if pretrained_sha256 is not None
        else None
    )
    normalized_init_sha = (
        _normalize_sha256(init_checkpoint_sha256, "init_checkpoint_sha256")
        if init_checkpoint_sha256 is not None
        else None
    )
    if (init_checkpoint is not None or normalized_init_sha is not None) and (
        pretrained_url is not None
        or pretrained_sha256 is not None
        or pretrained_weights is not None
        or convnext_checkpoint is not None
    ):
        raise ValueError(
            "init_checkpoint cannot be combined with pretrained_weights, pretrained_url, pretrained_sha256, or convnext_checkpoint"
        )
    if init_checkpoint is not None:
        if not init_checkpoint.is_file():
            raise ValueError(f"init_checkpoint does not exist: {init_checkpoint}")
        actual_init_sha = _file_sha256(init_checkpoint)
        if normalized_init_sha is not None and actual_init_sha != normalized_init_sha:
            raise ValueError(
                f"init_checkpoint SHA-256 mismatch: expected {normalized_init_sha}, got {actual_init_sha}"
            )
        resolved_init_sha: str | None = actual_init_sha
    elif normalized_init_sha is not None:
        if not (output_dir / "last.pt").is_file():
            raise ValueError(
                "init_checkpoint_sha256 without init_checkpoint is only valid when resuming from last.pt"
            )
        resolved_init_sha = normalized_init_sha
    else:
        resolved_init_sha = None
    if stage1_epochs is not None and (
        type(stage1_epochs) is not int or stage1_epochs < 1
    ):
        raise ValueError("stage1_epochs must be a positive integer")
    if stop_after_epoch is not None and (
        type(stop_after_epoch) is not int or stop_after_epoch < 1
    ):
        raise ValueError("stop_after_epoch must be a positive integer")
    if cooldown_label_smoothing is not None and (
        isinstance(cooldown_label_smoothing, bool)
        or not isinstance(cooldown_label_smoothing, (int, float))
        or not math.isfinite(cooldown_label_smoothing)
        or not 0.0 <= cooldown_label_smoothing < 1.0
    ):
        raise ValueError("cooldown_label_smoothing must be in [0, 1)")
    if aug_profile not in ("v2", "v3_field"):
        raise ValueError(f"Unsupported aug_profile: {aug_profile!r}")
    _validate_prob(bg_composite_prob, "bg_composite_prob")
    _validate_prob(cutmix_prob, "cutmix_prob")
    if type(select_cooldown_only) is not bool:
        raise ValueError("select_cooldown_only must be a boolean")
    if select_cooldown_only and (cooldown_epochs < 1 or epochs <= cooldown_epochs):
        raise ValueError("select_cooldown_only requires 0 < cooldown_epochs < epochs")
    if min_neg_rejection is not None:
        _validate_prob(min_neg_rejection, "min_neg_rejection")
    _validate_guardrail_thresholds(guardrail_thresholds)
    if sampler_domain_shares is not None and (
        not isinstance(sampler_domain_shares, dict)
        or any(
            isinstance(v, bool) or not isinstance(v, (int, float))
            for v in sampler_domain_shares.values()
        )
    ):
        raise ValueError(
            "sampler_domain_shares must map domain names to finite positive numbers"
        )
    resolved_hard_pairs = _resolve_hard_pairs(hard_pairs, active_classes)
    active_class_set = set(active_classes)
    norm_per_class_caps = _validate_per_class_nested(
        per_class_caps, "per_class_caps", active_class_set, positive_only=False
    )
    norm_per_class_max_domain_shares = _validate_per_class_nested(
        per_class_max_domain_shares,
        "per_class_max_domain_shares",
        active_class_set,
        positive_only=True,
        max_val=1.0,
    )
    norm_per_class_max_source_share = _validate_per_class_share(
        per_class_max_source_share, "per_class_max_source_share", active_class_set
    )
    norm_transfer_order = _validate_transfer_order(source_cap_transfer_order)
    norm_hard_pair_weights = _validate_hard_pair_config(
        resolved_hard_pairs if hard_pairs is not None else None,
        float(hard_pair_weight),
        hard_pair_reduction,
        hard_pair_weights,
    )
    norm_bg_prob_by_class = _validate_per_class_share(
        bg_composite_prob_by_class,
        "bg_composite_prob_by_class",
        active_class_set,
        allow_zero=True,
    )
    norm_class_desat_prob = _validate_per_class_share(
        class_desat_prob, "class_desat_prob", active_class_set, allow_zero=True
    )
    bg_pool_paths: list[Path] | None = None
    if bg_pool_dir is not None:
        if not bg_pool_dir.is_dir():
            raise ValueError(f"bg_pool_dir does not exist: {bg_pool_dir}")
        bg_pool_paths = sorted(
            p
            for p in bg_pool_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        if not bg_pool_paths:
            raise ValueError(f"bg_pool_dir contains no supported images: {bg_pool_dir}")

    device = torch.device(
        device_name
        if device_name is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    is_cuda, use_amp = _cuda_transfer_and_amp(device, architecture)
    rows = _load_manifest_rows(
        manifest_csv, data_root, verify_hashes=verify_hashes, classes=active_classes
    )
    train_rows = [r for r in rows if r["split"] == "train"]
    val_select_rows = [r for r in rows if r["split"] == "val_select"]
    val_calib_rows = [r for r in rows if r["split"] == "val_calib"]
    if not train_rows or not val_select_rows or not val_calib_rows:
        raise ValueError(
            "Manifest must contain train, val_select, and val_calib splits"
        )

    active_backbone_lrs = {
        k: float(v)
        for k, v in (
            backbone_lrs
            if backbone_lrs is not None
            else (
                {"stage4": 5e-5, "stage3": 2e-5, "stage2": 8e-6}
                if architecture.startswith("convnext")
                else {"stage4": 8e-5, "stage3": 2.5e-5, "stage2": 1e-5}
            )
        ).items()
    }
    if set(active_backbone_lrs) != {"stage4", "stage3", "stage2"} or any(
        not math.isfinite(v) or v < 0 for v in active_backbone_lrs.values()
    ):
        raise ValueError(
            "backbone_lrs must provide finite non-negative rates for stage2, stage3, stage4"
        )
    steps_per_epoch = math.ceil(samples / (batch_size * grad_accum))
    total_steps = epochs * steps_per_epoch
    active_stage1_epochs = (
        stage1_epochs
        if stage1_epochs is not None
        else (min(3, max(1, epochs // 6)) if epochs < 12 else 3)
    )
    stage1_steps = active_stage1_epochs * steps_per_epoch
    warmup_steps = steps_per_epoch

    run_config: dict[str, Any] = {
        "schema_version": 1,
        "manifest_sha256": _file_sha256(manifest_csv),
        "classes": list(active_classes),
        "architecture": architecture,
        "use_gru_head": use_gru_head,
        "hidden_dim": hidden_dim,
        "proj_dim": proj_dim,
        "model_version": model_version,
        "init_checkpoint_sha256": resolved_init_sha,
        "pretrained_sha256": normalized_pretrained_sha,
        "stochastic_depth_prob": (
            float(stochastic_depth_prob) if stochastic_depth_prob is not None else None
        ),
        "freeze_bn_eval": freeze_bn_eval,
        "mixstyle": mixstyle,
        "mixstyle_p": float(mixstyle_p),
        "mixstyle_alpha": float(mixstyle_alpha),
        "mixstyle_cross_domain": bool(mixstyle_cross_domain),
        "size": size,
        "epochs": epochs,
        "stage1_epochs": active_stage1_epochs,
        "cooldown_epochs": cooldown_epochs,
        "cooldown_label_smoothing": (
            float(cooldown_label_smoothing)
            if cooldown_label_smoothing is not None
            else None
        ),
        "aug_profile": aug_profile,
        "bg_pool_dir": str(bg_pool_dir.resolve()) if bg_pool_dir is not None else None,
        "cutmix_prob": float(cutmix_prob),
        "samples": samples,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "seed": seed,
        "head_peak_lr": float(head_peak_lr),
        "head_main_lr": float(head_main_lr),
        "backbone_lrs": active_backbone_lrs,
        "weight_decay": float(weight_decay),
        "label_smoothing": float(label_smoothing),
        "ema_start_epoch": ema_start_epoch,
        "ema_max_decay": float(ema_max_decay),
        "target_coverage": float(target_coverage),
        "sampler_caps": (
            {str(k): float(v) for k, v in sampler_caps.items()}
            if sampler_caps is not None
            else None
        ),
        "max_class_ratio": (
            float(max_class_ratio) if max_class_ratio is not None else None
        ),
        "max_source_share": (
            float(max_source_share) if max_source_share is not None else None
        ),
        "max_domain_shares": (
            {str(k): float(v) for k, v in max_domain_shares.items()}
            if max_domain_shares is not None
            else None
        ),
        "hard_pairs": [[a, b] for a, b in resolved_hard_pairs],
        "hard_pair_weight": float(hard_pair_weight),
        "s_select_version": s_select_version,
        "guardrail_thresholds": (
            {str(k): float(v) for k, v in guardrail_thresholds.items()}
            if guardrail_thresholds is not None
            else None
        ),
        "min_bs_support": int(min_bs_support),
        "calib_domain_weights": (
            {str(k): float(v) for k, v in calib_domain_weights.items()}
            if calib_domain_weights is not None
            else None
        ),
        "threshold_scope": threshold_scope,
        "artifact_kind": artifact_kind,
    }
    if bg_composite_prob != 0.55:
        run_config["bg_composite_prob"] = float(bg_composite_prob)
    if sampler_domain_shares is not None:
        run_config["sampler_domain_shares"] = {
            str(k): float(v) for k, v in sampler_domain_shares.items()
        }
    if select_cooldown_only:
        run_config["select_cooldown_only"] = True
    if min_neg_rejection is not None:
        run_config["min_neg_rejection"] = float(min_neg_rejection)
    if norm_per_class_caps:
        run_config["per_class_caps"] = norm_per_class_caps
    if norm_per_class_max_domain_shares:
        run_config["per_class_max_domain_shares"] = norm_per_class_max_domain_shares
    if norm_per_class_max_source_share:
        run_config["per_class_max_source_share"] = norm_per_class_max_source_share
    if (
        norm_transfer_order is not None
        and norm_transfer_order != _DEFAULT_TRANSFER_ORDER
    ):
        run_config["source_cap_transfer_order"] = list(norm_transfer_order)
    if hard_pair_reduction != "concat_mean":
        run_config["hard_pair_reduction"] = hard_pair_reduction
    if norm_hard_pair_weights is not None:
        run_config["hard_pair_weights"] = list(norm_hard_pair_weights)
    if norm_bg_prob_by_class:
        run_config["bg_composite_prob_by_class"] = norm_bg_prob_by_class
    if norm_class_desat_prob:
        run_config["class_desat_prob"] = norm_class_desat_prob
    if not test_time_horizontal_flip:
        run_config["test_time_horizontal_flip"] = False

    last_path = output_dir / "last.pt"
    resume_state: dict[str, Any] | None = None
    best_epoch = 0
    selected_variant = "raw"
    best_file: Path | None = None
    artifacts: dict[str, str] = {}
    best_state_dict: dict[str, torch.Tensor] | None = None
    if last_path.is_file():
        resume_state = torch.load(last_path, map_location="cpu", weights_only=True)
        resume_run = resume_state.get("run")
        old_ver = (
            resume_run.get("model_version") if isinstance(resume_run, dict) else None
        )
        legacy_overlength_version = (
            isinstance(resume_run, dict)
            and isinstance(old_ver, str)
            and not _name(old_ver)
            and old_ver.startswith(f"{model_version}-")
            and {**resume_run, "model_version": model_version} == run_config
        )
        if resume_run != run_config and not legacy_overlength_version:
            raise ValueError("Checkpoint run configuration differs from current run")
        best_epoch = int(resume_state["best_epoch"])
        selected_variant = str(resume_state["selected_variant"])
        artifacts = dict(resume_state.get("artifacts", {}))
        if best_epoch > 0 or not select_cooldown_only:
            best_file = output_dir / f"best-epoch-{best_epoch}-{selected_variant}.pt"
            if not best_file.is_file() or artifacts.get(best_file.name) != _file_sha256(
                best_file
            ):
                raise ValueError(
                    "Best checkpoint referenced by last.pt is missing or altered"
                )
            best_ckpt = torch.load(best_file, map_location="cpu", weights_only=True)
            if int(best_ckpt.get("epoch", -1)) != best_epoch:
                raise ValueError("Best checkpoint epoch disagrees with last.pt")
            best_state_dict = best_ckpt["model"]

    resolved_convnext_ckpt = convnext_checkpoint
    if resume_state is None:
        if resolved_convnext_ckpt is None and pretrained_url is not None:
            resolved_convnext_ckpt = _download_pretrained_url(
                pretrained_url,
                output_dir.resolve().parent / "_pretrained",
                expected_sha256=normalized_pretrained_sha,
            )
        elif resolved_convnext_ckpt is not None and normalized_pretrained_sha is not None:
            actual_ckpt_sha = _file_sha256(resolved_convnext_ckpt)
            if actual_ckpt_sha != normalized_pretrained_sha:
                raise ValueError(
                    f"Pretrained checkpoint SHA-256 mismatch for {resolved_convnext_ckpt.name}: "
                    f"expected {normalized_pretrained_sha}, got {actual_ckpt_sha}"
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)

    model = build_cnn_gru_model(
        architecture,
        len(active_classes),
        use_gru_head=use_gru_head,
        hidden_dim=hidden_dim,
        proj_dim=proj_dim,
        pretrained_weights=None if resume_state is not None else pretrained_weights,
        convnext_checkpoint=None
        if resume_state is not None
        else resolved_convnext_ckpt,
        init_checkpoint=None if resume_state is not None else init_checkpoint,
        stochastic_depth_prob=stochastic_depth_prob,
        freeze_bn_eval=freeze_bn_eval,
        mixstyle=mixstyle,
        mixstyle_p=mixstyle_p,
        mixstyle_alpha=mixstyle_alpha,
        mixstyle_cross_domain=mixstyle_cross_domain,
        mixstyle_exclude_domain_ids=(DOMAIN_TO_ID["negative"],) if mixstyle else (),
    ).to(device)
    ema_model = copy.deepcopy(model).cpu().eval().requires_grad_(False)

    stage_modules = model.backbone_stage_modules()
    stage_param_ids = {
        id(p)
        for mods in stage_modules.values()
        for mod in mods
        for p in mod.parameters()
    }
    head_params = [
        *model.head.parameters(),
        *model.classifier.parameters(),
    ]
    if architecture.startswith("convnext"):
        gap_norm = model.head.gap_norm
        assert isinstance(gap_norm, nn.Module)
        gap_norm_ids = {id(p) for p in gap_norm.parameters()}
        head_params = [p for p in head_params if id(p) not in gap_norm_ids]
        stage_modules["stage4"].append(gap_norm)
        stage_param_ids |= gap_norm_ids

    param_groups: list[dict[str, Any]] = [
        {"name": "head", "params": head_params, "lr": head_peak_lr * 0.1}
    ]
    for stage_name in ("stage4", "stage3", "stage2"):
        params = [p for mod in stage_modules[stage_name] for p in mod.parameters()]
        param_groups.append({"name": stage_name, "params": params, "lr": 0.0})

    trainable_ids = {id(p) for g in param_groups for p in g["params"]}
    for p in model.parameters():
        if id(p) not in trainable_ids:
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    scaler: torch.amp.GradScaler | None = (
        torch.amp.GradScaler("cuda") if use_amp else None
    )

    weights, delta_list = cnn_bigru_weights_strict(
        train_rows,
        samples=samples,
        caps=sampler_caps,
        domain_shares=sampler_domain_shares,
        max_class_ratio=max_class_ratio,
        max_source_share=max_source_share,
        max_domain_shares=max_domain_shares,
        per_class_caps=norm_per_class_caps,
        per_class_max_domain_shares=norm_per_class_max_domain_shares,
        per_class_max_source_share=norm_per_class_max_source_share,
        source_cap_transfer_order=norm_transfer_order,
        classes=active_classes,
    )
    log_prior_offset = torch.tensor(delta_list, dtype=torch.float32, device=device)

    eval_tf = cnn_gru_eval_transform(size, IMAGENET_MEAN, IMAGENET_STD)
    val_select_loader = DataLoader(
        CnnGruImageDataset(data_root, val_select_rows, eval_tf, classes=active_classes),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=is_cuda,
    )
    val_calib_loader = DataLoader(
        CnnGruImageDataset(data_root, val_calib_rows, eval_tf, classes=active_classes),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=is_cuda,
    )

    start_epoch = 1
    global_step = 0
    ema_updates = 0
    best_key: tuple[bool, float, float, float] | None = None
    history: list[dict[str, Any]] = []

    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        ema_model.load_state_dict(resume_state["ema_model"])
        ema_updates = int(resume_state["ema_updates"])
        optimizer.load_state_dict(resume_state["optimizer"])
        if scaler is not None and resume_state.get("scaler") is not None:
            scaler.load_state_dict(resume_state["scaler"])
        start_epoch = int(resume_state["epoch"]) + 1
        global_step = int(resume_state["global_step"])
        best_key_raw = resume_state["best_key"]
        best_key = (
            (
                bool(best_key_raw[0]),
                float(best_key_raw[1]),
                float(best_key_raw[2]),
                float(best_key_raw[3]),
            )
            if best_key_raw is not None
            else None
        )
        history = list(resume_state["history"])
        hist_json_path = output_dir / "history.json"
        if hist_json_path.is_file():
            try:
                disk_hist = json.loads(hist_json_path.read_text(encoding="utf-8"))
                if isinstance(disk_hist, list):
                    disk_by_ep = {
                        int(row["epoch"]): row
                        for row in disk_hist
                        if isinstance(row, dict) and isinstance(row.get("epoch"), int)
                    }
                    for h_row in history:
                        if not isinstance(h_row, dict) or not isinstance(
                            h_row.get("epoch"), int
                        ):
                            continue
                        persisted = disk_by_ep.get(int(h_row["epoch"]))
                        if persisted is None:
                            continue
                        for t_key in ("save_checkpoint_seconds", "drive_mirror_seconds"):
                            if t_key not in h_row and t_key in persisted:
                                t_val = persisted[t_key]
                                if (
                                    not isinstance(t_val, bool)
                                    and isinstance(t_val, (int, float))
                                    and math.isfinite(float(t_val))
                                ):
                                    h_row[t_key] = float(t_val)
            except (OSError, ValueError, TypeError):
                pass
        del resume_state

    bn_all_eval = True
    target_end_epoch = (
        min(epochs, stop_after_epoch) if stop_after_epoch is not None else epochs
    )
    for epoch in range(start_epoch, target_end_epoch + 1):
        epoch_t0 = time.perf_counter()
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(seed + epoch)
        in_stage1 = epoch <= active_stage1_epochs
        for p in model.parameters():
            if id(p) in stage_param_ids:
                p.requires_grad_(not in_stage1)

        if epoch == ema_start_epoch and ema_updates == 0:
            ema_model.load_state_dict(
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            )

        cooldown = epoch > epochs - cooldown_epochs and epochs > cooldown_epochs
        if model.mixstyle is not None:
            model.mixstyle.enabled = not cooldown
        mixstyle_enabled = (
            bool(model.mixstyle.enabled) if model.mixstyle is not None else False
        )
        active_ls = (
            float(cooldown_label_smoothing)
            if (cooldown and cooldown_label_smoothing is not None)
            else label_smoothing
        )
        train_tf = _CnnGruTrainTransform(
            size,
            IMAGENET_MEAN,
            IMAGENET_STD,
            cooldown=cooldown,
            aug_profile=aug_profile,
            bg_pool_paths=bg_pool_paths,
            bg_composite_prob=bg_composite_prob,
            bg_composite_prob_by_class=norm_bg_prob_by_class,
            class_desat_prob=norm_class_desat_prob,
        )
        pass_domain_ids = mixstyle
        train_ds = CnnGruImageDataset(
            data_root,
            train_rows,
            train_tf,
            classes=active_classes,
            return_domain_id=pass_domain_ids,
            return_aug_flags=True,
        )
        sampler = WeightedRandomSampler(
            weights,
            samples,
            replacement=True,
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=workers,
            pin_memory=is_cuda,
        )

        model.train()
        bn_all_eval = bn_all_eval and (
            _freeze_all_batchnorms(model) if freeze_bn_eval else True
        )
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        consumed = 0
        micro_batches = 0
        total_batches = len(train_loader)
        aug_totals = [0, 0, 0, 0, 0]

        for batch_idx, batch in enumerate(train_loader, start=1):
            if pass_domain_ids:
                pixels, targets, domain_ids, aug_flags = batch
                d_ids: torch.Tensor | None = domain_ids.to(
                    device=device, dtype=torch.long, non_blocking=True
                )
            else:
                pixels, targets, aug_flags = batch
                d_ids = None
            batch_aug = aug_flags.sum(dim=0).tolist()
            for idx_a in range(5):
                aug_totals[idx_a] += int(batch_aug[idx_a])
            x = pixels.to(device=device, non_blocking=True)
            y = targets.to(device=device, dtype=torch.long, non_blocking=True)
            if not cooldown and cutmix_prob > 0.0:
                x, y = _apply_mild_cutmix(
                    x,
                    y,
                    p=cutmix_prob,
                    negative_class_index=len(active_classes) - 1,
                    intra_class_only=True,
                )
            with torch.autocast(
                device_type=device.type, dtype=torch.float16, enabled=use_amp
            ):
                logits_out = model(x, domain_ids=d_ids) if d_ids is not None else model(x)
                loss = prior_matched_ce_loss(
                    logits_out,
                    y,
                    log_prior_offset,
                    label_smoothing=active_ls,
                    hard_pairs=resolved_hard_pairs,
                    hard_pair_weight=hard_pair_weight,
                    hard_pair_reduction=hard_pair_reduction,
                    hard_pair_weights=norm_hard_pair_weights,
                )
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}")

            # Scale microbatch loss by remaining steps in current accumulation window.
            remaining_batches = total_batches - (batch_idx - 1)
            accum_denom = (
                grad_accum
                if batch_idx <= (total_batches // grad_accum) * grad_accum
                else max(
                    1,
                    remaining_batches
                    if micro_batches == 0
                    else micro_batches + remaining_batches,
                )
            )
            scaled_loss = loss / accum_denom
            if scaler is not None:
                torch.autograd.backward(scaler.scale(scaled_loss))
            else:
                torch.autograd.backward(scaled_loss)

            total_loss += loss_val * len(x)
            consumed += len(x)
            micro_batches += 1

            if micro_batches == grad_accum or batch_idx == total_batches:
                step_lrs = continuous_c0_lr(
                    min(global_step + 1, total_steps),
                    total_steps,
                    head_peak_lr,
                    head_main_lr,
                    active_backbone_lrs,
                    stage1_steps=stage1_steps,
                    warmup_steps=warmup_steps,
                )
                for group in optimizer.param_groups:
                    group["lr"] = step_lrs[group["name"]]

                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    prev_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    updated = scaler.get_scale() >= prev_scale
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    updated = True
                optimizer.zero_grad(set_to_none=True)
                micro_batches = 0

                if updated:
                    global_step += 1
                    if epoch >= ema_start_epoch:
                        decay = ema_decay(ema_updates, max_decay=ema_max_decay)
                        _update_ema(ema_model, model, decay)
                        ema_updates += 1

        # Evaluate raw and (when active) ema on val_select in FP32.
        raw_logits, _ = (
            collect_tta_logits(model, val_select_loader, device)
            if test_time_horizontal_flip
            else collect_tta_logits(
                model, val_select_loader, device, horizontal_flip=False
            )
        )
        raw_preds = [active_classes[idx] for idx in raw_logits.argmax(axis=1).tolist()]
        raw_metrics = _compute_val_select_metrics(
            val_select_rows,
            raw_preds,
            classes=active_classes,
            s_select_version=s_select_version,
        )
        raw_key = selection_key(
            raw_metrics,
            guardrail_thresholds=guardrail_thresholds,
            min_bs_support=min_bs_support,
        )

        variants: dict[
            str, tuple[tuple[bool, float, float, float], dict[str, Any], nn.Module]
        ] = {"raw": (raw_key, raw_metrics, model)}
        if ema_updates > 0:
            ema_eval_model = ema_model.to(device)
            try:
                ema_logits, _ = (
                    collect_tta_logits(ema_eval_model, val_select_loader, device)
                    if test_time_horizontal_flip
                    else collect_tta_logits(
                        ema_eval_model, val_select_loader, device, horizontal_flip=False
                    )
                )
            finally:
                ema_model.cpu()
            ema_preds = [
                active_classes[idx] for idx in ema_logits.argmax(axis=1).tolist()
            ]
            ema_metrics = _compute_val_select_metrics(
                val_select_rows,
                ema_preds,
                classes=active_classes,
                s_select_version=s_select_version,
            )
            ema_key = selection_key(
                ema_metrics,
                guardrail_thresholds=guardrail_thresholds,
                min_bs_support=min_bs_support,
            )
            variants["ema"] = (ema_key, ema_metrics, ema_model)

        ep_best_variant = max(variants, key=lambda name: variants[name][0])
        ep_best_key, _ep_best_metrics, ep_best_model = variants[ep_best_variant]

        allow_best_update = (
            (cooldown and bool(ep_best_key[0])) if select_cooldown_only else True
        )
        if allow_best_update and (best_key is None or ep_best_key > best_key):
            best_key = ep_best_key
            best_epoch = epoch
            selected_variant = ep_best_variant
            best_state_dict = {
                k: v.detach().cpu().clone()
                for k, v in ep_best_model.state_dict().items()
            }

        epoch_seconds = round(time.perf_counter() - epoch_t0, 3)
        cuda_vram: dict[str, float] = (
            {
                "peak_cuda_allocated_mib": round(
                    torch.cuda.max_memory_allocated(device) / (1024**2), 2
                ),
                "peak_cuda_reserved_mib": round(
                    torch.cuda.max_memory_reserved(device) / (1024**2), 2
                ),
            }
            if is_cuda
            else {}
        )
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / max(consumed, 1),
                "global_step": global_step,
                "ema_updates": ema_updates,
                "stage1": bool(in_stage1),
                "cooldown": bool(cooldown),
                "mixstyle_enabled": mixstyle_enabled,
                "aug_stats": {
                    "bg_eligible_count": aug_totals[0],
                    "bg_attempt_count": aug_totals[1],
                    "bg_swapped_count": aug_totals[2],
                    "desat_eligible_count": aug_totals[3],
                    "desat_applied_count": aug_totals[4],
                },
                "epoch_seconds": epoch_seconds,
                **cuda_vram,
                "epoch_selected_variant": ep_best_variant,
                "raw": raw_metrics,
                **({"ema": variants["ema"][1]} if "ema" in variants else {}),
            }
        )

        save_t0 = time.perf_counter()
        checkpoint_state: dict[str, Any] = {
            "run": run_config,
            "epoch": epoch,
            "global_step": global_step,
            "best_epoch": best_epoch,
            "selected_variant": selected_variant,
            "best_key": list(best_key) if best_key is not None else None,
            "history": history,
            "model": {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            },
            "ema_model": {
                k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()
            },
            "ema_updates": ema_updates,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "artifacts": artifacts,
        }
        prev_best_file = best_file
        best_file = _save_two_phase_checkpoint(
            output_dir,
            state=checkpoint_state,
            best_state_dict=best_state_dict,
            best_epoch=best_epoch,
            selected_variant=selected_variant,
            previous_best=prev_best_file,
        )
        artifacts = checkpoint_state["artifacts"]
        history[-1]["save_checkpoint_seconds"] = round(time.perf_counter() - save_t0, 4)
        if drive_dir is not None:
            mirror_t0 = time.perf_counter()
            _mirror_checkpoint_to_drive(
                drive_dir, output_dir, best_file, prev_best_file
            )
            history[-1]["drive_mirror_seconds"] = round(
                time.perf_counter() - mirror_t0, 4
            )
        else:
            history[-1]["drive_mirror_seconds"] = 0.0
        _write_json_atomic(output_dir / "history.json", history)
        if drive_dir is not None:
            _atomic_copy(output_dir / "history.json", drive_dir / "history.json")

        ep_metrics = variants[ep_best_variant][1]
        print(
            "CNN_GRU_EPOCH",
            json.dumps(
                {
                    "model_version": model_version,
                    "epoch": epoch,
                    "epochs": epochs,
                    "train_loss": round(total_loss / max(consumed, 1), 6),
                    "global_step": global_step,
                    "ema_updates": ema_updates,
                    "stage1": bool(in_stage1),
                    "epoch_seconds": epoch_seconds,
                    **cuda_vram,
                    "ep_variant": ep_best_variant,
                    "ep_s_select": round(float(ep_metrics["s_select"]), 6),
                    "ep_guardrail": bool(ep_best_key[0]),
                    "best_epoch": best_epoch,
                    "selected_variant": (
                        selected_variant if best_key is not None else None
                    ),
                    "best_guardrail": (
                        bool(best_key[0]) if best_key is not None else False
                    ),
                    "best_s_select": (
                        round(float(best_key[1]), 6) if best_key is not None else None
                    ),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    _write_json_atomic(output_dir / "history.json", history)
    if drive_dir is not None and (output_dir / "last.pt").is_file():
        _mirror_checkpoint_to_drive(drive_dir, output_dir, best_file, None)
    if stop_after_epoch is not None and target_end_epoch < epochs:
        return {
            "status": "paused",
            "epoch": int(history[-1]["epoch"]) if history else 0,
            "best_epoch": best_epoch,
            "selected_variant": selected_variant if best_key is not None else None,
            "bn_all_eval": bn_all_eval,
            "history": history,
        }

    if select_cooldown_only and best_key is None:
        hold_payload = {
            "status": "HOLD",
            "reason": "NO_COOLDOWN_GUARDRAIL_CHECKPOINT",
            "epochs": epochs,
            "cooldown_epochs": cooldown_epochs,
        }
        _purge_exported_bundle(
            output_dir,
            model_version=model_version,
            frozen_models_path=frozen_models_path,
        )
        (output_dir / "calibration.json").unlink(missing_ok=True)
        _write_json_atomic(output_dir / "selection-hold.json", hold_payload)
        if drive_dir is not None:
            _purge_exported_bundle(drive_dir, model_version=model_version)
            (drive_dir / "calibration.json").unlink(missing_ok=True)
            _atomic_copy(
                output_dir / "selection-hold.json",
                drive_dir / "selection-hold.json",
            )
        print("CNN_GRU_HOLD", json.dumps(hold_payload, sort_keys=True), flush=True)
        return {
            "status": "HOLD",
            "hold_reason": "NO_COOLDOWN_GUARDRAIL_CHECKPOINT",
            "best_epoch": None,
            "selected_variant": None,
            "best_key": None,
            "guardrail_passed": False,
            "bn_all_eval": bn_all_eval,
            "calibration": None,
            "history": history,
        }

    # Load selected best checkpoint, calibrate on val_calib, and export exact 3 files.
    assert best_file is not None
    selected_ckpt = torch.load(best_file, map_location="cpu", weights_only=True)
    if int(selected_ckpt.get("epoch", -1)) != best_epoch:
        raise ValueError("Selected checkpoint epoch disagrees with history")
    model.load_state_dict(selected_ckpt["model"])
    calib_logits, calib_targets = (
        collect_tta_logits(model, val_calib_loader, device)
        if test_time_horizontal_flip
        else collect_tta_logits(model, val_calib_loader, device, horizontal_flip=False)
    )
    guardrail_passed = bool(best_key[0]) if best_key is not None else False
    val_select_best = (
        history[best_epoch - 1].get(selected_variant)
        if 1 <= best_epoch <= len(history)
        else None
    )
    calibration = calibrate_and_export(
        model,
        calib_logits,
        calib_targets,
        output_dir,
        model_version=model_version,
        target_coverage=target_coverage,
        eval_size=size,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        selected_epoch=best_epoch,
        selected_variant=selected_variant,
        guardrail_passed=guardrail_passed,
        artifact_kind=artifact_kind,
        frozen_models_path=frozen_models_path,
        extra_metadata=(
            {"val_select_best": val_select_best}
            if val_select_best is not None
            else None
        ),
        classes=active_classes,
        val_calib_domains=[r.get("domain", "") for r in val_calib_rows],
        val_calib_sources=[r.get("source", "") for r in val_calib_rows],
        calib_domain_weights=calib_domain_weights,
        threshold_scope=threshold_scope,
        min_neg_rejection=min_neg_rejection,
        test_time_horizontal_flip=test_time_horizontal_flip,
    )
    if calibration.get("calibration_status") == "INFEASIBLE_BOTH":
        if drive_dir is not None:
            _purge_exported_bundle(drive_dir, model_version=model_version)
            (drive_dir / "selection-hold.json").unlink(missing_ok=True)
            _atomic_copy(
                output_dir / "calibration.json",
                drive_dir / "calibration.json",
            )
        print(
            "CNN_GRU_HOLD",
            json.dumps(
                {
                    "model_version": model_version,
                    "reason": "INFEASIBLE_BOTH",
                    "tau_cov": calibration.get("tau_cov"),
                    "tau_neg": calibration.get("tau_neg"),
                    "min_neg_rejection": calibration.get("min_neg_rejection"),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return {
            "status": "HOLD",
            "hold_reason": "INFEASIBLE_BOTH",
            "best_epoch": best_epoch,
            "selected_variant": selected_variant,
            "best_key": best_key,
            "guardrail_passed": guardrail_passed,
            "bn_all_eval": bn_all_eval,
            "calibration": calibration,
            "history": history,
        }
    if drive_dir is not None:
        (drive_dir / "selection-hold.json").unlink(missing_ok=True)
        cal_json = output_dir / "calibration.json"
        if cal_json.is_file():
            _atomic_copy(cal_json, drive_dir / "calibration.json")
    print(
        "CNN_GRU_CALIBRATED",
        json.dumps(
            {
                "model_version": model_version,
                "best_epoch": best_epoch,
                "selected_variant": selected_variant,
                "guardrail_passed": guardrail_passed,
                "temperature": round(float(calibration["temperature"]), 6),
                "threshold": round(float(calibration["threshold"]), 6),
                "negative_rejection_rate": round(
                    float(calibration["negative_rejection_rate"]), 6
                ),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return {
        "status": "completed",
        "best_epoch": best_epoch,
        "selected_variant": selected_variant,
        "best_key": best_key,
        "guardrail_passed": guardrail_passed,
        "bn_all_eval": bn_all_eval,
        "calibration": calibration,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", type=Path, default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--architecture", choices=SUPPORTED_BACKBONES, default="resnet50"
    )
    parser.add_argument("--no-gru-head", action="store_true")
    parser.add_argument("--model-version", default="cnn-gru-v1")
    parser.add_argument("--pretrained-weights", default=None)
    parser.add_argument("--pretrained-url", default=None)
    parser.add_argument("--pretrained-sha256", default=None)
    parser.add_argument("--convnext-checkpoint", type=Path, default=None)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--bg-pool-dir", type=Path, default=None)
    parser.add_argument("--stochastic-depth", type=float, default=None)
    parser.add_argument("--no-freeze-bn-eval", action="store_true")
    parser.add_argument("--mixstyle", action="store_true")
    parser.add_argument("--size", type=int, default=288)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--cooldown-epochs", type=int, default=3)
    parser.add_argument("--samples", type=int, default=4800)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ema-max-decay", type=float, default=0.992)
    parser.add_argument("--target-coverage", type=float, default=0.85)
    parser.add_argument("--verify-hashes", action="store_true")
    parser.add_argument("--stop-after-epoch", type=int, default=None)
    args = parser.parse_args()

    if (args.registration is None) != (args.experiment is None):
        parser.error("--registration and --experiment must be passed together")
    if args.resume and not (args.output / "last.pt").is_file():
        raise ValueError(f"--resume requested but {args.output / 'last.pt'} is missing")

    if args.registration is not None:
        reg_kwargs = _resolve_registration_experiment(
            args.registration,
            args.experiment,
            data_root=args.data,
            init_checkpoint=args.init_checkpoint,
            bg_pool_dir=args.bg_pool_dir,
        )
        result = train_cnn_gru(
            args.manifest,
            args.data,
            args.output,
            grad_accum=args.grad_accum,
            workers=args.workers,
            seed=args.seed,
            verify_hashes=args.verify_hashes,
            stop_after_epoch=args.stop_after_epoch,
            drive_dir=args.drive_dir,
            **reg_kwargs,
        )
    else:
        result = train_cnn_gru(
            args.manifest,
            args.data,
            args.output,
            architecture=args.architecture,
            use_gru_head=not args.no_gru_head,
            model_version=args.model_version,
            pretrained_weights=args.pretrained_weights,
            pretrained_url=args.pretrained_url,
            pretrained_sha256=args.pretrained_sha256,
            convnext_checkpoint=args.convnext_checkpoint,
            init_checkpoint=args.init_checkpoint,
            bg_pool_dir=args.bg_pool_dir,
            stochastic_depth_prob=args.stochastic_depth,
            freeze_bn_eval=not args.no_freeze_bn_eval,
            mixstyle=args.mixstyle,
            size=args.size,
            epochs=args.epochs,
            cooldown_epochs=args.cooldown_epochs,
            samples=args.samples,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            workers=args.workers,
            seed=args.seed,
            ema_max_decay=args.ema_max_decay,
            target_coverage=args.target_coverage,
            verify_hashes=args.verify_hashes,
            stop_after_epoch=args.stop_after_epoch,
            drive_dir=args.drive_dir,
        )
    if result.get("status") == "HOLD":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
