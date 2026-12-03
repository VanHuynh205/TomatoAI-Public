r"""Sweep regroup thresholds offline from the embedding cache (plan Task 7, ruling).

Usage: .venv-dev\Scripts\python.exe -I sweep_regroup.py <embeddings.pt> [thr ...]

Class per (source, original_sha256) comes from the v2 bundle manifests; v3 keys match
them (Task 4/6 dry-run: 0 stale keys). Prints per (source, class): images, groups and
largest cluster at each threshold.
"""

from __future__ import annotations

import csv
import io
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from ai.fruit_regroup import cluster_by_embedding

BUNDLE = ROOT / ".scratch/g2-fruit-v2/colab-bundle"


def main() -> int:
    cache: dict[str, torch.Tensor] = torch.load(sys.argv[1], weights_only=True)
    thresholds = [float(t) for t in sys.argv[2:]] or [
        0.93,
        0.95,
        0.96,
        0.97,
        0.98,
        0.99,
    ]
    cls: dict[str, str] = {}
    for name, member in (
        ("g2-fruit-data.zip", "manifest.csv"),
        ("g2-fruit-test.zip", "test.csv"),
    ):
        with zipfile.ZipFile(BUNDLE / name) as zf:
            for r in csv.DictReader(
                io.TextIOWrapper(zf.open(member), encoding="utf-8")
            ):
                cls.setdefault(f"{r['source']}:{r['original_sha256']}", r["class_id"])
    buckets: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key in sorted(cache):
        buckets[(key.split(":", 1)[0], cls.get(key, "?"))].append(key)
    print("| bucket | images | " + " | ".join(f"{t}" for t in thresholds) + " |")
    for (source, class_id), keys in sorted(buckets.items()):
        emb = torch.stack([cache[k] for k in keys])
        cells = []
        for t in thresholds:
            sizes = Counter(cluster_by_embedding(keys, emb, t).values())
            cells.append(f"{len(sizes)}g/max{max(sizes.values())}")
        print(f"| {source}:{class_id} | {len(keys)} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
