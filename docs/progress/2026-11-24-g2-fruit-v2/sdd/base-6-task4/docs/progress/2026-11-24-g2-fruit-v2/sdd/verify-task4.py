#!/usr/bin/env python3
"""Audit Task 4's four approved ZIPs in place; write only a JSON report to stdout.

--root selects a local project-layout root (also useful for isolated fixtures).
SHA checks prove consistency with the local receipts, not receipt authenticity.
Original/normalized hashes are manifest provenance, not re-hashes of raw pixels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import stat
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import BadZipFile, ZipFile

SPLITS = ("train", "val_select", "val_calib", "test")
CLASSES = (
    "fruit_blossom_end_rot",
    "fruit_early_blight",
    "fruit_healthy",
    "fruit_late_blight",
    "fruit_mold",
    "fruit_sunburn",
    "fruit_target_spot",
    "not_tomato_fruit",
)
NEGATIVE = CLASSES[-1]
HASHES = ("sha256", "original_sha256")
FIELDS = ("group", *HASHES, "path")
NORMALIZED = "normalized_sha256"
CSV_LIMIT = 16 * 1024**2
IMAGE_LIMIT = 50_000_000
HEX = re.compile(r"[0-9a-f]{64}")
SOURCE = re.compile(r"[a-z0-9_][a-z0-9_-]{0,127}")
LEAF_POOL = Path("infra/derived/dinov3-colab-v1")
ARTIFACTS = {"g2-fruit-data.zip": "manifest.csv", "g2-fruit-test.zip": "test.csv"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def local_file(root, relative):
    path = root
    for part in relative.parts:
        path = path / part
        info = path.lstat()
        require(
            not stat.S_ISLNK(info.st_mode)
            and not getattr(info, "st_file_attributes", 0) & 0x400,
            f"reparse point in approved input {relative.as_posix()}",
        )
    require(
        stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
        f"not a regular, single-link file: {relative.as_posix()}",
    )
    return path


def bounded(stream, limit):
    data = stream.read(limit + 1)
    require(len(data) <= limit, f"input exceeds {limit} bytes")
    return data


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate key in JSON input")
    return result


def json_file(path):
    with path.open("rb") as stream:
        data = json.loads(bounded(stream, 1024**2), object_pairs_hook=unique_object)
    require(isinstance(data, dict), "expected a JSON object")
    return data


def sha(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024**2), b""):
        digest.update(chunk)
    return digest.hexdigest()


def member_path(path):
    return all(part not in {"", ".", ".."} for part in path.split("/")) and not any(
        c in path for c in ("\\", ":", "\x00")
    )


def members(zip_):
    infos = zip_.infolist()
    require(len(infos) <= 100_000, "too many ZIP members")
    result = {item.filename: item for item in infos}
    require(len(result) == len(infos), "duplicate ZIP member names")
    return result


def csv_member(zip_, info):
    require(info.file_size <= CSV_LIMIT, "CSV ZIP member exceeds size limit")
    with zip_.open(info) as stream:
        content = bounded(stream, CSV_LIMIT)
    reader = csv.DictReader(
        io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True
    )
    fields = reader.fieldnames or []
    require(
        set((*FIELDS, "class_id", "source", "split")) <= set(fields)
        and len(set(fields)) == len(fields) <= 64,
        "invalid manifest columns",
    )
    rows = []
    for n, row in enumerate(reader, 2):
        require(
            n <= 100_001 and None not in row and None not in row.values(),
            f"invalid or excessive CSV rows at row {n}",
        )
        require(
            row["group"].strip()
            and SOURCE.fullmatch(row["source"])
            and member_path(row["path"]),
            f"invalid group, source or member path at row {n}",
        )
        for key in HASHES + ((NORMALIZED,) if NORMALIZED in fields else ()):
            require(HEX.fullmatch(row[key]), f"invalid {key} at row {n}")
        rows.append(row)
    require(rows, "empty manifest")
    return rows, NORMALIZED in fields, hashlib.sha256(content).hexdigest()


def image_sha(zip_, info, expected):
    require(
        0 < info.file_size <= IMAGE_LIMIT, "image member exceeds size limit or is empty"
    )
    require(not stat.S_ISLNK(info.external_attr >> 16), "symlink image member")
    with zip_.open(info) as stream:
        require(sha(stream) == expected, "image member SHA-256 mismatch")


def read_bundle(root, bundle_dir, version):
    receipt = json_file(local_file(root, bundle_dir / "bundle-hashes.json"))
    require(
        receipt.get("schema_version") == 1
        and receipt.get("seed") == f"g2-fruit-{version}"
        and receipt.get("classes") == list(CLASSES),
        f"{version}: unexpected receipt schema, seed or classes",
    )
    expected = receipt.get("files_sha256")
    require(
        isinstance(expected, dict) and set(expected) == set(ARTIFACTS),
        f"{version}: ZIP receipts missing or unexpected",
    )
    tables, artifacts, normalized = {}, {}, {}
    for name, manifest in ARTIFACTS.items():
        allowed = SPLITS[:3] if manifest == "manifest.csv" else ("test",)
        with local_file(root, bundle_dir / name).open("rb") as stream:
            actual = sha(stream)
            require(
                actual == expected[name],
                f"{version}/{name}: ZIP SHA-256 receipt mismatch",
            )
            artifacts[name] = actual
            stream.seek(0)
            with ZipFile(stream) as zip_:
                entries = members(zip_)
                require(manifest in entries, f"{version}/{name}: missing {manifest}")
                rows, normalized[manifest], _ = csv_member(zip_, entries.pop(manifest))
                for n, row in enumerate(rows, 2):
                    path = row["path"]
                    require(
                        row["split"] in allowed and row["class_id"] in CLASSES,
                        f"{version}/{manifest} row {n}: invalid split or class",
                    )
                    require(
                        path.startswith("images/")
                        and path.endswith(".png")
                        and path in entries,
                        f"{version}/{manifest} row {n}: missing, duplicate or invalid image member",
                    )
                    try:
                        image_sha(zip_, entries.pop(path), row["sha256"])
                    except ValueError as exc:
                        raise ValueError(
                            f"{version}/{manifest} row {n}: {exc}"
                        ) from exc
                require(not entries, f"{version}/{name}: unlisted ZIP members")
                tables[manifest] = rows
    return tables["manifest.csv"], tables["test.csv"], artifacts, normalized


def union(rows):
    return {row[field] for row in rows for field in HASHES}


def collisions(rows, fields):
    values = {split: {key: set() for key in fields} for split in SPLITS}
    for row in rows:
        for key in fields:
            values[row["split"]][key].add(row[key])
    return {
        key: sum(
            len(values[a][key] & values[b][key]) for a, b in combinations(SPLITS, 2)
        )
        for key in fields
    }


def breakdown(rows, keys):
    counts = Counter(tuple(r[key] for key in keys) for r in rows)
    groups = defaultdict(set)
    for row in rows:
        groups[tuple(row[key] for key in keys)].add(row["group"])
    return [
        dict(zip(keys, k), rows=counts[k], groups=len(groups[k]))
        for k in sorted(counts)
    ]


def val_strata(rows, fields):
    parent, first = {}, {}

    def find(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    for row in rows:
        group = row["group"]
        parent.setdefault(group, group)
        for key in fields:
            parent[find(group)] = find(first.setdefault((key, row[key]), group))
    strata = defaultdict(lambda: defaultdict(set))
    for row in rows:
        strata[row["class_id"], row["source"]][row["split"]].add(find(row["group"]))
    return [
        dict(
            class_id=cls,
            source=src,
            components=sum(map(len, splits.values())),
            val_select=len(splits["val_select"]),
            val_calib=len(splits["val_calib"]),
        )
        for (cls, src), splits in sorted(strata.items())
    ]


def verify_new_negatives(root, rows):
    if not rows:
        return
    manifest_path = local_file(root, LEAF_POOL / "train-val.csv")
    zip_path = local_file(root, LEAF_POOL / "dinov3-colab-input.zip")
    with ZipFile(zip_path) as zip_:
        entries = members(zip_)
        manifest = "data/train-val.csv"
        require(manifest in entries, "leaf pool ZIP lacks data/train-val.csv")
        leaf, _, manifest_sha = csv_member(zip_, entries[manifest])
        with manifest_path.open("rb") as stream:
            require(
                hashlib.sha256(bounded(stream, CSV_LIMIT)).hexdigest() == manifest_sha,
                "workspace leaf manifest differs from ZIP manifest",
            )
        evidence = defaultdict(list)
        for row in leaf:
            if row["source"] not in {"bapari_2025_v1", "hossain_v1"} and row[
                "split"
            ] in {"train", "val"}:
                source = (
                    "g2_nonleaf_neg"
                    if row["class_id"] == "not_tomato_leaf"
                    else "g2_leaf_neg"
                )
                evidence[source, "neg:" + row["group"], row["original_sha256"]].append(
                    row
                )
        checked = set()
        for row in rows:
            key = row["source"], row["group"], row["original_sha256"]
            candidates = evidence.get(key, ())
            require(
                candidates,
                f"unproven negative fallback from {row['source']}: no exact leaf pool evidence",
            )
            for old in candidates:
                path = "data/" + old["path"]
                if (path, old["sha256"]) not in checked:
                    require(
                        path in entries,
                        "leaf pool manifest row lacks its ZIP image member",
                    )
                    image_sha(zip_, entries[path], old["sha256"])
                    checked.add((path, old["sha256"]))


def overlap(rows, reference):
    return {
        "crop_sha256": len({r["sha256"] for r in rows} & reference),
        "original_sha256": len({r["original_sha256"] for r in rows} & reference),
        "sha256_union": len(union(rows) & reference),
        "rows": sum(any(r[k] in reference for k in HASHES) for r in rows),
    }


def verify(root):
    v1 = Path(".scratch/g2-fruit/colab-bundle")
    v2 = Path(".scratch/g2-fruit-v2/colab-bundle")
    for directory in (v2, v1):  # Fail before scanning v1 when v2 has not been built.
        for name in ("bundle-hashes.json", *ARTIFACTS):
            local_file(root, directory / name)
    config = json_file(local_file(root, Path("infra/data/fruit-v2/sources.json")))
    require(
        all(
            SOURCE.fullmatch(src)
            and isinstance(cfg, dict)
            and cfg.get("role", "train") in ("train", "test")
            for src, cfg in config.items()
        ),
        "invalid sources.json source/role",
    )
    test_sources = {src for src, cfg in config.items() if cfg.get("role") == "test"}
    require(test_sources, "sources.json has no role=test source")
    data1, test1, hashes1, _ = read_bundle(root, v1, "v1")
    data2, test2, hashes2, normalized = read_bundle(root, v2, "v2")
    require(
        len(set(normalized.values())) == 1,
        "v2 normalized_sha256 present in only one manifest",
    )
    fields = FIELDS + ((NORMALIZED,) if all(normalized.values()) else ())
    cross_split = collisions(data2 + test2, fields)
    require(
        not any(cross_split.values()), f"v2 cross-split collision counts: {cross_split}"
    )

    v1_test_shas, v1_train_val_shas = union(test1), union(data1)
    same_test = overlap(test2, v1_test_shas)
    all_old = overlap(test2, v1_test_shas | v1_train_val_shas)
    require(not same_test["sha256_union"], f"v2 test vs v1 test overlap: {same_test}")
    require(
        all_old == overlap(test2, v1_train_val_shas),
        "v2 test overlap is not confined to v1 train/val",
    )

    # Do not compare generated ZIP member names between builds.
    prior_keys = {
        (r["class_id"], r["source"], r["group"], r["sha256"], r["original_sha256"])
        for r in data1
    }
    prior_test_groups = {r["group"] for r in test1}
    new_negatives = []
    proven = []
    for r in test2:
        exact = (
            r["class_id"],
            r["source"],
            r["group"],
            r["sha256"],
            r["original_sha256"],
        ) in prior_keys
        if r["class_id"] == NEGATIVE:
            require(
                r["group"] not in prior_test_groups,
                "negative fallback uses a v1 test group",
            )
            if exact:
                kind = "known_v1_train_val_negative"
            else:
                require(
                    not any(r[k] in v1_train_val_shas for k in HASHES),
                    "negative fallback overlaps v1 without exact provenance",
                )
                kind = "unused_v1_pool_negative_workspace_verified"
                new_negatives.append(r)
        elif r["source"] in test_sources:
            kind = "test_role_source"
        else:
            require(
                exact and r["group"] not in prior_test_groups,
                f"unproven fruit fallback from {r['source']}: no exact v1 train/val evidence",
            )
            kind = "v1_train_val_fruit_fallback"
        proven.append(dict(r, provenance=kind))
    verify_new_negatives(root, new_negatives)

    groups = {
        c: len({r["group"] for r in test2 if r["class_id"] == c}) for c in CLASSES
    }
    require(
        all(n >= 5 for n in groups.values()),
        f"v2 test requires >=5 groups per class: {groups}",
    )
    strata = val_strata(data2, fields)
    eligible = [s for s in strata if s["components"] >= 3]
    missing = [s for s in eligible if not (s["val_select"] and s["val_calib"])]
    require(not missing, f"eligible strata missing validation coverage: {missing}")
    moved_to = [r for r in data2 if any(r[k] in v1_test_shas for k in HASHES)]
    moved_shas = union(moved_to)
    moved_from = [r for r in test1 if any(r[k] in moved_shas for k in HASHES)]
    return {
        "status": "PASS",
        "artifact_sha256": {"v1": hashes1, "v2": hashes2},
        "image_members_verified": {
            "v1": len(data1) + len(test1),
            "v2": len(data2) + len(test2),
        },
        "v2_cross_split_collisions": cross_split,
        "normalized_sha256": "checked"
        if all(normalized.values())
        else "absent from both v2 manifests",
        "v2_test_vs_v1_test": same_test,
        "v2_test_vs_all_v1": all_old,
        "v2_test_vs_v1_train_val_by_split": {
            sp: overlap(test2, union(r for r in data1 if r["split"] == sp))
            for sp in SPLITS[:3]
        },
        "configured_test_role_sources": sorted(test_sources),
        "v2_test_provenance": breakdown(proven, ("provenance", "class_id", "source")),
        "former_v1_test_rows_present_in_v2_train_val": {
            "v1_rows": len(moved_from),
            "v2_rows": len(moved_to),
            "v1_by_class_source": breakdown(moved_from, ("class_id", "source")),
            "v2_by_split_class_source": breakdown(
                moved_to, ("split", "class_id", "source")
            ),
        },
        "test_groups_by_class": groups,
        "val_strata": {
            "measured": len(strata),
            "eligible": len(eligible),
            "details": strata,
        },
        "v2_by_split_class_source": breakdown(
            data2 + test2, ("split", "class_id", "source")
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[4]
    )
    args = parser.parse_args()
    try:
        csv.field_size_limit(65_536)
        root = args.root.resolve(strict=True)
        report = verify(root)
    except (OSError, ValueError, RuntimeError, BadZipFile, csv.Error) as exc:
        print(f"FAIL CLOSED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
