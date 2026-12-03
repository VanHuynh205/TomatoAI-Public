"""Regression checks for the G2-Fruit v3 verifier."""

import csv
import hashlib
import io
import json
import runpy
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
from PIL import Image

VERIFY = (
    Path(__file__).resolve().parents[2]
    / "docs/progress/2026-11-25-g2-fruit-v3/verify_v3.py"
)
MODULE = runpy.run_path(str(VERIFY))
SUPPORT_TABLE = cast(Callable[[Path], dict[str, int]], MODULE["support_table"])
VERIFY_BUNDLE = cast(Callable[..., None], MODULE["verify"])
FIELDS = [
    "path",
    "class_id",
    "split",
    "source",
    "domain",
    "group",
    "sha256",
    "original_sha256",
    "license",
]
NEG = "not_tomato_fruit"
MOLD = "fruit_mold"


@pytest.mark.parametrize(
    "tv,test,decision", [(19, 10, "active"), (20, 9, "active"), (20, 9, "actve")]
)
def test_rejects_unsupported_class_decision(
    tmp_path: Path, tv: int, test: int, decision: str
) -> None:
    path = tmp_path / "class-support.md"
    path.write_text(f"| `fruit_mold` | {tv} | {test} | {decision} | |\n")
    with pytest.raises(ValueError, match="fruit_mold"):
        SUPPORT_TABLE(path)


def test_accepts_boundary_and_report_only(tmp_path: Path) -> None:
    path = tmp_path / "class-support.md"
    path.write_text(
        "| `fruit_mold` | 20 | 9 | report-only | |\n"
        "| `fruit_healthy` | 20 | 10 | active | |\n"
    )
    assert SUPPORT_TABLE(path) == {"fruit_mold": 9, "fruit_healthy": 10}


def test_deferred_requires_provisional_flag(tmp_path: Path) -> None:
    path = tmp_path / "class-support.md"
    path.write_text("| `fruit_early_blight` | 19 | 4 | deferred | |\n")
    with pytest.raises(ValueError, match="provisional"):
        SUPPORT_TABLE(path)


@pytest.fixture
def bundle_rows() -> dict[str, list[dict[str, str]]]:
    return {
        "manifest.csv": [
            {
                "class_id": NEG,
                "split": "train" if n < 10 else "val_select",
                "source": "leaf_neg",
                "group": f"neg-tv-{n}",
            }
            for n in range(20)
        ],
        "test.csv": [
            {
                "class_id": NEG,
                "split": "test",
                "source": "leaf_neg" if n < 5 else "nonleaf_neg",
                "group": f"neg-test-{n}",
            }
            for n in range(10)
        ],
    }


def write_bundle(
    path: Path,
    rows: dict[str, list[dict[str, str]]],
    *,
    classes: tuple[str, ...] = (NEG,),
    excluded: dict[str, dict[str, int]] | None = None,
    alias_train_hash: bool = False,
    corrupt_test_hash: bool = False,
    sides: dict[str, int] | None = None,
) -> None:
    path.mkdir(exist_ok=True)
    hashes = {}
    index = 0
    for filename, member in (
        ("g2-fruit-data.zip", "manifest.csv"),
        ("g2-fruit-test.zip", "test.csv"),
    ):
        text = io.StringIO()
        writer = csv.DictWriter(text, FIELDS)
        writer.writeheader()
        with zipfile.ZipFile(path / filename, "w") as archive:
            for row in rows[member]:
                index += 1
                png = io.BytesIO()
                with Image.new("RGB", (5, 5), (index, 0, 0)) as image:
                    image.save(png, format="PNG")
                payload = png.getvalue()
                sha = hashlib.sha256(payload).hexdigest()
                if member == "manifest.csv" and index == 1:
                    first_crop_sha = sha
                original = hashlib.sha256(f"original {index}".encode()).hexdigest()
                if alias_train_hash and member == "test.csv":
                    original = first_crop_sha
                if corrupt_test_hash and member == "test.csv":
                    sha = "f" * 64
                name = f"images/{index}.png"
                archive.writestr(name, payload)
                writer.writerow(
                    {
                        "path": name,
                        "domain": "other",
                        "license": "fixture",
                        "sha256": sha,
                        "original_sha256": original,
                        **row,
                    }
                )
            archive.writestr(member, text.getvalue())
        with (path / filename).open("rb") as stream:
            hashes[filename] = hashlib.file_digest(stream, "sha256").hexdigest()
    (path / "bundle-hashes.json").write_text(
        json.dumps(
            {
                "classes": classes,
                "files_sha256": hashes,
                "leakage_pairs": 0,
                "counts": {"excluded": excluded or {}, "skipped": {}},
            }
        )
    )


def write_support(tmp_path: Path, *, trainval: int = 20, test: int = 10) -> Path:
    support = tmp_path / "class-support.md"
    support.write_text(
        f"| `{NEG}` | {trainval} | {test} | active | |\n| `{MOLD}` | 1 | 0 | deferred | provisional |\n"
    )
    return support


def test_final_support_counts_all_negative_test_sources_and_reports_deferred(
    tmp_path: Path,
    bundle_rows: dict[str, list[dict[str, str]]],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    support = write_support(tmp_path)
    write_bundle(tmp_path, bundle_rows)

    def reject_whole_file_read(_path: Path) -> bytes:
        pytest.fail("read_bytes loads the full ZIP into memory")

    monkeypatch.setattr(Path, "read_bytes", reject_whole_file_read)
    VERIFY_BUNDLE(tmp_path, support, [])
    assert "'not_tomato_fruit': (20, 10)" in capsys.readouterr().out


@pytest.mark.parametrize("tv,test", [(21, 10), (20, 11)])
def test_rejects_forged_trainval_or_test_count(
    tmp_path: Path, bundle_rows: dict[str, list[dict[str, str]]], tv: int, test: int
) -> None:
    write_bundle(tmp_path, bundle_rows)
    with pytest.raises(ValueError, match="observed trainval/test groups"):
        VERIFY_BUNDLE(tmp_path, write_support(tmp_path, trainval=tv, test=test), [])


def test_rejects_leakage_across_hash_fields_even_with_zero_receipt_pairs(
    tmp_path: Path, bundle_rows: dict[str, list[dict[str, str]]]
) -> None:
    write_bundle(tmp_path, bundle_rows, alias_train_hash=True)
    with pytest.raises(ValueError, match="crosses splits: train, test"):
        VERIFY_BUNDLE(tmp_path, write_support(tmp_path), [])


def test_rejects_group_leakage_between_train_and_validation(
    tmp_path: Path, bundle_rows: dict[str, list[dict[str, str]]]
) -> None:
    bundle_rows["manifest.csv"][10]["group"] = "neg-tv-0"
    write_bundle(tmp_path, bundle_rows)
    with pytest.raises(ValueError, match="group .* crosses splits: train, val_select"):
        VERIFY_BUNDLE(tmp_path, write_support(tmp_path), [])


@pytest.mark.parametrize(
    "member,split", [("manifest.csv", "test"), ("test.csv", "val_calib")]
)
def test_rejects_rows_in_wrong_archive(
    tmp_path: Path,
    bundle_rows: dict[str, list[dict[str, str]]],
    member: str,
    split: str,
) -> None:
    bundle_rows[member][0]["split"] = split
    write_bundle(tmp_path, bundle_rows)
    with pytest.raises(ValueError, match="wrong ZIP split"):
        VERIFY_BUNDLE(tmp_path, write_support(tmp_path), [])


def test_rejects_incorrect_image_sha_even_with_matching_archive_sha(
    tmp_path: Path, bundle_rows: dict[str, list[dict[str, str]]]
) -> None:
    write_bundle(tmp_path, bundle_rows, corrupt_test_hash=True)
    with pytest.raises(ValueError, match="image sha256 mismatch"):
        VERIFY_BUNDLE(tmp_path, write_support(tmp_path), [])


def test_rejects_deferred_receipt_class(
    tmp_path: Path, bundle_rows: dict[str, list[dict[str, str]]]
) -> None:
    write_bundle(tmp_path, bundle_rows, classes=(NEG, MOLD))
    with pytest.raises(ValueError, match="deferred classes"):
        VERIFY_BUNDLE(tmp_path, write_support(tmp_path), [])


def test_checks_deferred_support_against_optional_archived_bundle(
    tmp_path: Path,
    bundle_rows: dict[str, list[dict[str, str]]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    support = write_support(tmp_path)
    write_bundle(tmp_path, bundle_rows)
    archive = tmp_path / "archived"
    bundle_rows["manifest.csv"].append(
        {"class_id": MOLD, "split": "train", "source": "other", "group": "mold"}
    )
    write_bundle(archive, bundle_rows, classes=(NEG, MOLD))
    VERIFY_BUNDLE(tmp_path, support, [], archive)
    assert "checked against archived bundle" in capsys.readouterr().out
    support.write_text(
        support.read_text().replace("| 1 | 0 | deferred", "| 2 | 0 | deferred")
    )
    with pytest.raises(ValueError, match="archived provisional trainval/test groups"):
        VERIFY_BUNDLE(tmp_path, support, [], archive)


@pytest.mark.parametrize("removed", [2, 5])
def test_exclusion_receipt_uses_combined_whole_image_and_box_minimum(
    tmp_path: Path, bundle_rows: dict[str, list[dict[str, str]]], removed: int
) -> None:
    exclusion = tmp_path / "exclusions.csv"
    exclusion.write_text(
        "source,original_sha256,box_index,decision,reason\n"
        f"tom2024,{'a' * 64},,exclude,bad_label\n"
        f"tom2024,{'b' * 64},0,exclude,bad_label\n"
        f"tom2024,{'b' * 64},1,uncertain,bad_label\n"
    )
    write_bundle(tmp_path, bundle_rows, excluded={"tom2024": {"bad_label": removed}})
    support = write_support(tmp_path)
    if removed == 2:
        with pytest.raises(ValueError, match=r"below 3 minimum \(2 indexed-box keys\)"):
            VERIFY_BUNDLE(tmp_path, support, [exclusion])
    else:
        VERIFY_BUNDLE(tmp_path, support, [exclusion])
