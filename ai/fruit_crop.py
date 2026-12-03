"""Whole-fruit boxes for studio photos on a white or paper background (G2-Fruit v3).

Only valid for white/A4-paper backgrounds: a dark background is treated as fruit.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageFilter


def white_background_fruit_box(
    image: Image.Image,
    *,
    work_size: int = 480,
    sat_min: int = 60,
    val_max: int = 90,
    min_area_frac: float = 0.01,
) -> tuple[int, int, int, int] | None:
    """Return the fruit box ``(left, top, right, bottom)`` in original pixels.

    ``right``/``bottom`` are exclusive. The mask keeps coloured pixels (fruit)
    and dark pixels (lesion, calyx); grey shadows stay out. Returns ``None`` when
    the cleaned mask covers less than ``min_area_frac`` of the working image.
    """
    hsv = image.convert("HSV").resize((work_size, work_size))
    a = np.asarray(hsv, dtype=np.int16)
    coloured = a[..., 1] > sat_min
    # A small achromatic mark on an otherwise white sheet is not a fruit.
    # Keep dark lesions in the box once there is evidence of coloured skin.
    if (
        not coloured.any()
        and np.count_nonzero(a[..., 2] < val_max) < 0.05 * a.shape[0] * a.shape[1]
    ):
        return None
    mask = coloured | (a[..., 2] < val_max)
    cleaned = (
        Image.fromarray(mask.astype(np.uint8) * 255)
        .filter(ImageFilter.MinFilter(5))
        .filter(ImageFilter.MaxFilter(9))
    )
    mask = np.asarray(cleaned) > 0
    if mask.sum() < min_area_frac * work_size * work_size:
        return None
    rows = np.flatnonzero(mask.sum(axis=1) >= 3)
    cols = np.flatnonzero(mask.sum(axis=0) >= 3)
    if rows.size == 0 or cols.size == 0:
        return None
    width, height = image.size
    sx, sy = width / work_size, height / work_size
    left = max(0, math.floor(int(cols[0]) * sx))
    top = max(0, math.floor(int(rows[0]) * sy))
    right = min(width, math.ceil((int(cols[-1]) + 1) * sx))
    bottom = min(height, math.ceil((int(rows[-1]) + 1) * sy))
    return left, top, right, bottom


def union_box(
    a: Sequence[float], b: Sequence[float]
) -> tuple[float, float, float, float]:
    """Smallest box containing both ``(left, top, right, bottom)`` boxes."""
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
