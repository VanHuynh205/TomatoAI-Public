"""Bounded reads and metadata checks for local model bundles."""

import json
import math
import os
import re
import stat
from pathlib import Path
from typing import Any


def _local(path: Path) -> Path:
    value = str(path)
    if (
        not value.strip()
        or "://" in value
        or re.match(r"^[A-Za-z][A-Za-z0-9+.-]+:", value) is not None
        or "\x00" in value
        or value.replace("\\", "/").startswith("//")
    ):
        raise ValueError("bundle path must be local")
    result = Path(os.path.abspath(path))
    if result.resolve() != result:
        raise ValueError("bundle path must not traverse symlinks or junctions")
    return result


def _read(path: Path, limit: int) -> bytes:
    path = _local(path)
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError(f"{path.name} size limit")
        content = stream.read(limit + 1)
    if not 0 < len(content) <= limit:
        raise ValueError(f"{path.name} size limit")
    return content


def _json(content: bytes) -> dict[str, Any]:
    try:
        value = json.loads(content)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ValueError("invalid metadata JSON") from error
    if not isinstance(value, dict):
        raise ValueError("metadata must be an object")  # noqa: TRY004
    return value


def _name(value: Any) -> bool:
    return (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", value) is not None
    )


def _threshold(value: Any) -> bool:
    return value is None or (
        type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)
    )
