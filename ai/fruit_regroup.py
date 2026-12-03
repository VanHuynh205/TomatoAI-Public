"""Group photos of the same physical fruit by CNN-GRU embedding (G2-Fruit v3, Task 7).

Usage:
    python -m ai.fruit_regroup --model-dir P --sources P --classes P --base-dir . \
        --source ID [--source ID] --exclusions P [--exclusions P] --threshold 0.92 \
        --out infra/data/fruit-v3/group-overrides.csv --review-dir DIR

Clusters inside each ``(source, class_id)`` with one embedding per
``original_sha256`` (first box). Writes a group override only for clusters with at
least two images; build only merges groups, never splits them.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from zipfile import ZipFile

import torch
from PIL import Image

from ai.cnn_gru_inference import CnnGruPredictor
from ai.fruit_review_sheets import write_review_pack
from ai.prepare_fruit import (
    _BuildRecord,
    _render_png_bytes,
    apply_exclusions,
    collect_fruit_records,
    load_classes_config,
    load_exclusions,
    load_sources_config,
)


def cluster_by_embedding(
    keys: Sequence[str], embeddings: torch.Tensor, threshold: float
) -> dict[str, str]:
    """Union-find over pairs with cosine >= threshold; map key -> min key of its cluster."""
    parent = list(range(len(keys)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if len(keys) > 1:
        sims = embeddings @ embeddings.T
        rows, cols = torch.nonzero(
            torch.triu(sims >= threshold, diagonal=1), as_tuple=True
        )
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
            a, b = find(i), find(j)
            if a != b:
                parent[max(a, b)] = min(a, b)
    members: dict[int, list[str]] = defaultdict(list)
    for i, key in enumerate(keys):
        members[find(i)].append(key)
    return {key: min(group) for group in members.values() for key in group}


def _embed_records(
    predictor: CnnGruPredictor,
    records: Sequence[_BuildRecord],
    cache: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Embed each record, reusing ``cache`` (key ``source:original_sha256``) when present."""
    vectors = []
    zip_cache: dict[Path, ZipFile] = {}
    try:
        for rec in records:
            key = f"{rec.source}:{rec.original_sha256}"
            if key not in cache:
                png = _render_png_bytes(rec.loader, zip_cache)
                with Image.open(io.BytesIO(png)) as img:
                    cache[key] = predictor.embed(img.convert("RGB"))
            vectors.append(cache[key])
    finally:
        for zf in zip_cache.values():
            zf.close()
    return torch.stack(vectors)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument("--classes", required=True, type=Path)
    parser.add_argument("--base-dir", default=Path("."), type=Path)
    parser.add_argument("--source", required=True, action="append", dest="source_ids")
    parser.add_argument("--exclusions", action="append", default=[], type=Path)
    parser.add_argument("--threshold", default=0.92, type=float)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--review-dir", required=True, type=Path)
    parser.add_argument("--tfdd-raw-dir", default=None, type=Path)
    parser.add_argument("--seed", default="g2-fruit-v3")
    parser.add_argument("--embedding-cache", default=None, type=Path)
    parser.add_argument(
        "--source-threshold",
        action="append",
        default=[],
        metavar="SOURCE=T",
        help="per-source threshold overriding --threshold",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    thresholds: dict[str, float] = {}
    for item in args.source_threshold:
        sid, sep, value = item.partition("=")
        if not sep or sid not in args.source_ids:
            parser.error(f"--source-threshold needs a selected SOURCE=T, got {item!r}")
        thresholds[sid] = float(value)

    classes, deferred = load_classes_config(args.classes)
    sources = load_sources_config(args.sources)
    selected = set(args.source_ids)
    records, skipped = collect_fruit_records(
        {sid: sources[sid] for sid in sorted(selected)},
        base_dir=args.base_dir,
        active_classes=set(classes),
        deferred_classes=set(deferred),
        tfdd_raw_dir=args.tfdd_raw_dir,
    )
    exclusions = {
        k: v for k, v in load_exclusions(args.exclusions).items() if k[0] in selected
    }
    records, excluded = apply_exclusions(records, exclusions)

    first: dict[tuple[str, str, str], _BuildRecord] = {}
    for rec in records:
        first.setdefault((rec.source, rec.class_id, rec.original_sha256), rec)
    buckets: dict[tuple[str, str], list[_BuildRecord]] = defaultdict(list)
    for (source, class_id, _sha), rec in sorted(first.items()):
        buckets[(source, class_id)].append(rec)

    predictor = CnnGruPredictor(args.model_dir, class_ids=None)
    cache: dict[str, torch.Tensor] = {}
    if args.embedding_cache is not None and args.embedding_cache.is_file():
        cache = torch.load(args.embedding_cache, weights_only=True)
    overrides: dict[tuple[str, str], str] = {}
    clusters: list[list[_BuildRecord]] = []
    near_pairs: list[tuple[float, _BuildRecord, _BuildRecord]] = []
    stats: dict[str, dict[str, int]] = {}
    for (source, class_id), recs in sorted(buckets.items()):
        emb = _embed_records(predictor, recs, cache)
        shas = [r.original_sha256 for r in recs]
        threshold = thresholds.get(source, args.threshold)
        rep_of = cluster_by_embedding(shas, emb, threshold)
        members: dict[str, list[_BuildRecord]] = defaultdict(list)
        for rec in recs:
            members[rep_of[rec.original_sha256]].append(rec)
        for rep, group in members.items():
            if len(group) >= 2:
                clusters.append(group)
                for rec in group:
                    overrides[(source, rec.original_sha256)] = (
                        f"{source}:fruit:{rep[:16]}"
                    )
        sims = emb @ emb.T
        low = threshold - 0.07
        idx = torch.nonzero(
            torch.triu((sims >= low) & (sims < threshold), diagonal=1),
            as_tuple=True,
        )
        for i, j in zip(idx[0].tolist(), idx[1].tolist(), strict=True):
            near_pairs.append((float(sims[i, j]), recs[i], recs[j]))
        stats[f"{source}:{class_id}"] = {
            "images": len(recs),
            "groups_after": len(members),
        }

    if args.embedding_cache is not None:
        args.embedding_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, args.embedding_cache)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["source", "original_sha256", "group"])
        for (source, sha), group_id in sorted(overrides.items()):
            writer.writerow([source, sha, group_id])

    rng = random.Random(args.seed)
    sample_clusters = rng.sample(clusters, min(20, len(clusters)))
    write_review_pack(
        [r for group in sample_clusters for r in group],
        args.review_dir / "clusters",
        per_sheet=24,
        cols=6,
    )
    sample_pairs = rng.sample(near_pairs, min(20, len(near_pairs)))
    write_review_pack(
        [r for _cos, a, b in sample_pairs for r in (a, b)],
        args.review_dir / "near-pairs",
        per_sheet=24,
        cols=2,
    )
    with (args.review_dir / "near-pairs" / "pairs.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(["pair", "cosine", "source", "sha_a", "sha_b"])
        for n, (cos, a, b) in enumerate(sample_pairs):
            writer.writerow(
                [n, f"{cos:.4f}", a.source, a.original_sha256, b.original_sha256]
            )
    with (args.review_dir / "clusters" / "clusters.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        writer = csv.writer(fh)
        writer.writerow(["cluster", "source", "original_sha256"])
        for n, group in enumerate(sample_clusters):
            for rec in group:
                writer.writerow([n, rec.source, rec.original_sha256])

    print(
        json.dumps(
            {
                "event": "fruit_regroup",
                "threshold": args.threshold,
                "source_thresholds": thresholds,
                "overrides": len(overrides),
                "clusters": len(clusters),
                "near_pairs": len(near_pairs),
                "skipped": dict(skipped),
                "excluded": excluded,
                "by_source_class": stats,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
