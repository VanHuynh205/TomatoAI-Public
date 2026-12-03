#!/usr/bin/env python3
"""Audit Task 4's four approved ZIPs in place; write only a JSON report to stdout.

--root selects a local project-layout root. The CLI requires 626 v1 test identities.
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
IDENTITY_FIELDS = ("class_id", "source", *HASHES)
FIELDS = ("group", *HASHES, "path")
NORMALIZED = "normalized_sha256"
LOCKED_V1_TEST_COUNT = 626
DOMAINS = frozenset({"field", "controlled", "other"})
CSV_LIMIT = 16 * 1024**2
IMAGE_LIMIT = 50_000_000
HEX = re.compile(r"[0-9a-f]{64}")
SOURCE = re.compile(r"[a-z0-9_][a-z0-9_-]{0,127}")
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


def regular_member(info):
    require(
        stat.S_ISREG(info.external_attr >> 16)
        and not info.external_attr
        & 0x418  # DOS/Windows volume, directory or reparse flag
        and not info.is_dir(),
        f"non-regular ZIP member: {info.filename}",
    )


def members(zip_):
    infos = zip_.infolist()
    require(len(infos) <= 100_000, "too many ZIP members")
    result = {item.filename: item for item in infos}
    require(len(result) == len(infos), "duplicate ZIP member names")
    for item in infos:
        require(member_path(item.filename), "invalid ZIP member path")
        regular_member(item)
    return result


def csv_member(zip_, info):
    require(info.file_size <= CSV_LIMIT, "CSV ZIP member exceeds size limit")
    with zip_.open(info) as stream:
        content = bounded(stream, CSV_LIMIT)
    reader = csv.DictReader(
        io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True
    )
    fields = reader.fieldnames or []
    required = {
        "path",
        "class_id",
        "split",
        "source",
        "domain",
        "group",
        *HASHES,
        "license",
    }
    require(
        len(fields) == len(set(fields))
        and set(fields) in (required, required | {NORMALIZED}),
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
            and row["domain"] in DOMAINS
            and row["license"].strip()
            and member_path(row["path"]),
            f"invalid group, source, domain, license or member path at row {n}",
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


def identity(row):
    return tuple(row[field] for field in IDENTITY_FIELDS)


def union(rows):
    return {row[field] for row in rows for field in HASHES}


def component_labels(keys_by_row):
    parent, first = [], {}

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, keys in enumerate(keys_by_row):
        parent.append(index)
        for key in keys:
            parent[find(index)] = find(first.setdefault(key, index))
    return [find(index) for index in range(len(parent))]


def provenance_keys(row):
    # Crop and original SHA values share one namespace; either can identify an image.
    return (("group", row["group"]), *(("sha", row[field]) for field in HASHES))


def collisions(rows, fields):
    values = {split: {key: set() for key in fields} for split in SPLITS}
    for row in rows:
        for key in fields:
            values[row["split"]][key].add(row[key])
    for split in SPLITS:
        values[split]["sha256_union"] = (
            values[split][HASHES[0]] | values[split][HASHES[1]]
        )
    return {
        key: sum(
            len(values[a][key] & values[b][key]) for a, b in combinations(SPLITS, 2)
        )
        for key in (*fields, "sha256_union")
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


def val_strata(rows, components):
    strata = defaultdict(lambda: defaultdict(set))
    for row, component in zip(rows, components):
        strata[row["class_id"], row["source"]][row["split"]].add(component)
    return [
        {
            "class_id": cls,
            "source": src,
            "components": sum(map(len, splits.values())),
            "val_select": len(splits["val_select"]),
            "val_calib": len(splits["val_calib"]),
        }
        for (cls, src), splits in sorted(strata.items())
    ]


def overlap(rows, reference):
    return {
        "crop_sha256": len({r["sha256"] for r in rows} & reference),
        "original_sha256": len({r["original_sha256"] for r in rows} & reference),
        "sha256_union": len(union(rows) & reference),
        "rows": sum(any(r[k] in reference for k in HASHES) for r in rows),
    }


def audit_prior_groups(data1, test1, all_v2, v2_components):
    """Recover legacy group linkage even when v2 renames a group."""
    all_v1 = data1 + test1
    # ZIP paths are autogenerated per build. Use each v2 component as an edge,
    # then link versions by their group token and immutable SHA provenance.
    roots = component_labels(
        [provenance_keys(row) for row in all_v1]
        + [
            (*provenance_keys(row), ("v2_component", component))
            for row, component in zip(all_v2, v2_components)
        ]
    )
    prior_roots, current_roots = roots[: len(all_v1)], roots[len(all_v1) :]
    test_roots = set(prior_roots[len(data1) :])
    v2_splits = defaultdict(set)
    for row, root in zip(all_v2, current_roots):
        v2_splits[root].add(row["split"])
    returned = sum("test" in v2_splits[root] for root in test_roots)
    require(not returned, f"{returned} v1 test group components return in v2 test")
    split_groups = sum(len(v2_splits[root]) > 1 for root in set(prior_roots))
    require(not split_groups, f"{split_groups} v1 groups span v2 splits")
    return current_roots


def verify(root, *, expected_v1_test_count=LOCKED_V1_TEST_COUNT):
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
    v1_test_identities = Counter(identity(row) for row in test1)
    require(
        len(test1) == len(v1_test_identities) == expected_v1_test_count,
        f"v1 test must contain {expected_v1_test_count} unique identities",
    )
    v1_test_shas = union(test1)
    same_test = overlap(test2, v1_test_shas)
    require(not same_test["sha256_union"], f"v2 test vs v1 test overlap: {same_test}")
    all_v1_shas = v1_test_shas | union(data1)

    fields = FIELDS + ((NORMALIZED,) if all(normalized.values()) else ())
    all_v2 = data2 + test2
    cross_split = collisions(all_v2, fields)
    require(
        not any(cross_split.values()), f"v2 cross-split collision counts: {cross_split}"
    )
    own_fields = tuple(field for field in fields if field not in (*HASHES, "group"))
    v2_components = component_labels(
        (*provenance_keys(row), *((field, row[field]) for field in own_fields))
        for row in all_v2
    )
    prior_keys = {identity(row) for row in data1}
    prior_components = audit_prior_groups(data1, test1, all_v2, v2_components)
    proven = []
    for r in test2:
        if r["source"] in test_sources:
            require(
                not any(r[field] in all_v1_shas for field in HASHES),
                f"role=test source {r['source']} has crop/original SHA overlap with v1",
            )
            kind = "test_role_source"
        else:
            kind = (
                "known_v1_train_val_negative"
                if r["class_id"] == NEGATIVE
                else "v1_train_val_fruit_fallback"
            )
        if r["source"] not in test_sources or r["class_id"] == NEGATIVE:
            label = "negative" if r["class_id"] == NEGATIVE else "fruit"
            require(
                identity(r) in prior_keys,
                f"unproven {label} fallback from {r['source']}: no exact v1 train/val identity",
            )
        proven.append(dict(r, provenance=kind))

    moved_to = [r for r in data2 if identity(r) in v1_test_identities]
    moved_counts = Counter(identity(row) for row in moved_to)
    require(
        moved_counts == v1_test_identities,
        f"v1 test carry-forward: {len(v1_test_identities - moved_counts)} missing, "
        f"{sum((moved_counts - v1_test_identities).values())} extra occurrences",
    )
    test_components = prior_components[len(data2) :]
    role_by_component = defaultdict(set)
    for row, component in zip(test2, test_components):
        role_by_component[component].add(row["source"] in test_sources)
    require(
        all(len(roles) == 1 for roles in role_by_component.values()),
        "v2 test contains a component mixing test-role and fallback rows",
    )
    groups = {
        c: len(
            {
                component
                for row, component in zip(test2, test_components)
                if row["class_id"] == c
            }
        )
        for c in CLASSES
    }
    require(
        all(n >= 5 for n in groups.values()),
        f"v2 test requires >=5 independent components per class: {groups}",
    )
    strata = val_strata(data2, v2_components[: len(data2)])
    eligible = [s for s in strata if s["components"] >= 3]
    missing = [s for s in eligible if not (s["val_select"] and s["val_calib"])]
    require(not missing, f"eligible strata missing validation coverage: {missing}")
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
        "v2_test_vs_all_v1": overlap(test2, all_v1_shas),
        "v2_test_vs_v1_train_val_by_split": {
            sp: overlap(test2, union(r for r in data1 if r["split"] == sp))
            for sp in SPLITS[:3]
        },
        "configured_test_role_sources": sorted(test_sources),
        "v2_test_provenance": breakdown(proven, ("provenance", "class_id", "source")),
        "former_v1_test_rows_present_in_v2_train_val": {
            "identity_fields": list(IDENTITY_FIELDS),
            "expected_v1_test_rows": expected_v1_test_count,
            "v1_rows": len(test1),
            "v2_rows": len(moved_to),
            "v1_by_class_source": breakdown(test1, ("class_id", "source")),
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
