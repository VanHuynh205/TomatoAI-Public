"""Shared prediction values; safe to import without a tensor runtime."""

from dataclasses import dataclass
from typing import Literal

MAX_PIXELS = 20_000_000
CLASSES = (
    "bacterial_spot",
    "early_blight",
    "late_blight",
    "leaf_mold",
    "septoria_leaf_spot",
    "spider_mites",
    "yellow_leaf_curl",
    "healthy",
    "not_tomato_leaf",
)
CLASS_ID_PATTERN = r"^[a-z][a-z0-9_]{0,63}$"


@dataclass
class ScoredClass:
    class_id: str
    score: float


@dataclass
class Prediction:
    top_k: list[ScoredClass]
    status: Literal["ok", "uncertain"]
    class_id: str | None
    model_version: str
    warnings: tuple[str, ...] = ()
