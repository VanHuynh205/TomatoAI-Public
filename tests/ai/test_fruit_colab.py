"""G2-fruit Colab packaging: registration scaling, notebook cells, frozen-lock guard, parity."""

import csv
import hashlib
import json
import runpy
import subprocess
from importlib import import_module
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import pytest
import torch
from PIL import Image

from tests.ai.test_cnn_gru_inference import _write_cnn_gru_bundle

FRUIT = ("fruit_healthy", "fruit_mold", "fruit_cracking", "not_tomato_fruit")
COLUMNS = (
    "path",
    "class_id",
    "split",
    "source",
    "domain",
    "group",
    "sha256",
    "original_sha256",
    "license",
)


def _module() -> ModuleType:
    return import_module("docs.progress.2026-11-20-g2-fruit.fruit_colab")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_manifest(path: Path, n_train: int) -> None:
    rows = []
    for split, count in (("train", n_train), ("val_select", 20), ("val_calib", 20)):
        for i in range(count):
            sha = _sha(f"{split}-{i}".encode())
            rows.append(
                {
                    "path": f"images/{split}-{i}.png",
                    "class_id": FRUIT[i % len(FRUIT)],
                    "split": split,
                    "source": "tfdd_v3",
                    "domain": "field",
                    "group": f"tfdd_v3:{sha}",
                    "sha256": sha,
                    "original_sha256": sha,
                    "license": "CC BY 4.0",
                }
            )
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_registration_scales_samples_to_small_dataset(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, n_train=500)
    classes_json = tmp_path / "classes.json"
    classes_json.write_text(
        json.dumps({"schema_version": 1, "class_ids": list(FRUIT), "deferred": {}}),
        encoding="utf-8",
    )
    data_zip = tmp_path / "g2-fruit-data.zip"
    data_zip.write_bytes(b"data")
    test_zip = tmp_path / "g2-fruit-test.zip"
    test_zip.write_bytes(b"test")

    reg = _module().build_registration(manifest, classes_json, data_zip, test_zip)

    assert reg["run_id"] == "g2-fruit-v2"
    assert reg["seed"] == "g2-fruit-v2"
    assert reg["target_coverage"] == 0.85
    assert reg["classes"] == list(FRUIT)
    assert reg["inputs_sha256"] == {
        "manifest_csv": _sha(manifest.read_bytes()),
        "g2_fruit_data_zip": _sha(b"data"),
        "g2_fruit_test_zip": _sha(b"test"),
    }
    f0, f2 = reg["experiments"]["F0"], reg["experiments"]["F2"]
    assert (f0["architecture"], f0["use_gru_head"]) == ("convnext_tiny", False)
    assert (f2["architecture"], f2["use_gru_head"]) == ("convnext_tiny", True)
    for exp in (f0, f2):
        assert exp["samples_per_epoch"] == 640
        assert exp["steps_per_epoch"] == 20
        assert exp["total_steps"] == 20 * exp["epochs"]


def test_registration_rejects_budget_above_sampler_capacity(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    _write_manifest(manifest, n_train=500)
    text = manifest.read_text(encoding="utf-8").replace(",field,", ",controlled,")
    manifest.write_text(text, encoding="utf-8")
    classes_json = tmp_path / "classes.json"
    classes_json.write_text(
        json.dumps({"schema_version": 1, "class_ids": list(FRUIT), "deferred": {}}),
        encoding="utf-8",
    )
    (tmp_path / "d.zip").write_bytes(b"d")
    (tmp_path / "t.zip").write_bytes(b"t")

    with pytest.raises(ValueError, match="capacity"):
        _module().build_registration(
            manifest, classes_json, tmp_path / "d.zip", tmp_path / "t.zip"
        )


def test_notebook_cells_compile(tmp_path: Path) -> None:
    path = tmp_path / "g2-fruit-colab.ipynb"
    _module().write_notebook(path)

    notebook = json.loads(path.read_text(encoding="utf-8"))
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(cells) == 4
    for index, cell in enumerate(cells):
        compile("".join(cell["source"]), f"cell-{index}", "exec")


@pytest.mark.parametrize("phase", ["train_cell", "eval_cell"])
@pytest.mark.parametrize(
    "stale", ["experiment_id", "registration_sha256", "manifest_sha256"]
)
def test_eval_cell_refuses_stale_lock(
    tmp_path: Path, phase: str, stale: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fruit = _module()
    code = tmp_path / "code"
    code.mkdir()
    manifest = b"synthetic manifest"
    registration = json.dumps(
        {
            "inputs_sha256": {"manifest_csv": _sha(manifest)},
            "experiments": {"F0": {"name": "gap"}},
        }
    ).encode()
    (code / "registration.json").write_bytes(registration)
    (code / "bundle-hashes.json").write_text('{"files_sha256": {}}')
    with ZipFile(tmp_path / "g2-fruit-code.zip", "w") as bundle:
        for path in code.iterdir():
            bundle.write(path, path.name)
    data = tmp_path / "data"
    data.mkdir()
    (data / ".extracted_ok").touch()
    (data / "manifest.csv").write_bytes(manifest)

    run = tmp_path / "runs/F0"
    model = run / "model"
    model.mkdir(parents=True)
    hashes = {}
    for name in ("leaf-classifier.json", "model.safetensors", "cnn-gru-release.json"):
        (model / name).write_bytes(b"fixture")
        hashes[name] = _sha(b"fixture")
    lock = {
        "status": "frozen_before_holdout_prediction",
        "experiment_id": "F0",
        "registration_sha256": _sha(registration),
        "manifest_sha256": _sha(manifest),
        "sha256": hashes,
        stale: "stale",
    }
    raw_lock = json.dumps(lock).encode()
    (run / "frozen-model.json").write_bytes(raw_lock)
    (tmp_path / "frozen-model.json").write_text(
        json.dumps(
            {
                "status": lock["status"],
                "run_id": fruit.RUN_ID,
                "experiments": {"F0": {"frozen_model_sha256": _sha(raw_lock)}},
            }
        )
    )
    script = getattr(fruit, phase)(("F0",), workdir=str(tmp_path))
    script = script.replace('Path("/content")', f"Path({str(tmp_path)!r})")
    script = script.replace(
        'Path("/content/drive/MyDrive")', f"Path({str(tmp_path / 'drive')!r})"
    )
    # The Colab image's Pillow version probe is outside this regression.
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)
    cell_path = tmp_path / "cell.py"
    cell_path.write_text(script, encoding="utf-8")
    with pytest.raises(ValueError, match="frozen experiment inputs"):
        runpy.run_path(str(cell_path))
    assert (run / "frozen-model.json").read_bytes() == raw_lock
    assert not (tmp_path / "test").exists()


def test_check_parity_reports_max_abs_diff(tmp_path: Path) -> None:
    fruit = _module()
    model_dir = _write_cnn_gru_bundle(tmp_path / "model", class_ids=FRUIT)
    from ai.cnn_gru_inference import CnnGruPredictor

    predictor = CnnGruPredictor(model_dir, class_ids=None)
    png_dir = tmp_path / "parity-png"
    png_dir.mkdir()
    samples = []
    for index, color in enumerate(((200, 30, 30), (30, 200, 30))):
        png = png_dir / f"parity-{index:02d}.png"
        Image.new("RGB", (64, 48), color).save(png, format="PNG", compress_level=0)
        with Image.open(png) as image:
            pixels = predictor._transform(image).unsqueeze(0)
        with torch.inference_mode():
            logits = (
                predictor._model(pixels).float()
                + predictor._model(pixels.flip(-1)).float()
            ) / 2.0
        values = logits.squeeze(0).tolist()
        if index == 1:
            values[2] += 0.25
        samples.append(
            {
                "png_name": png.name,
                "png_sha256": _sha(png.read_bytes()),
                "cpu_logits_fp32": values,
            }
        )
    parity_json = tmp_path / "parity-png-fp32.json"
    parity_json.write_text(json.dumps({"samples": samples}), encoding="utf-8")

    assert fruit.check_parity(model_dir, parity_json) == pytest.approx(0.25, abs=1e-5)

    samples[0]["png_sha256"] = "0" * 64
    parity_json.write_text(json.dumps({"samples": samples}), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        fruit.check_parity(model_dir, parity_json)


def test_eval_group_recall_weights_each_group_once() -> None:
    def row(group: str, ok: bool, status: str = "ok") -> dict[str, str]:
        return {
            "class_id": "fruit_mold",
            "prediction": "fruit_mold" if ok else "uncertain",
            "raw_top1": "fruit_mold",
            "status": status if ok else "uncertain",
            "source": "tfdd_v3",
            "group": group,
        }

    records = [row("g1", True) for _ in range(10)] + [row("g2", False)]
    records.append(
        {**row("g3", True), "class_id": "fruit_healthy", "prediction": "fruit_healthy"}
    )
    metrics = _module().fruit_metrics(records, list(FRUIT))
    mold = metrics["per_class"]["fruit_mold"]
    assert mold["recall"] == pytest.approx(10 / 11)
    assert mold["group_recall"] == pytest.approx(0.5)
    assert mold["test_groups"] == 2
    assert metrics["per_class"]["fruit_cracking"]["group_recall"] is None
    assert metrics["macro_group_recall_fruit"] == pytest.approx((0.5 + 1.0) / 2)
