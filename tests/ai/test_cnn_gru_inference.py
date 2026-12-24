"""Tests for CNN-GRU inference, export validation, and temperature/threshold contracts."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from ai.cnn_gru_inference import (
    CNN_GRU_FILES,
    CNN_GRU_MANIFEST,
    EXPLORATORY_HOLD_WARNING,
    MAX_WEIGHT_BYTES,
    CnnGruPredictor,
    prediction_from_logits,
    validate_cnn_gru_export,
)
from ai.contracts import CLASSES
from tests.ai.cnn_gru_bundle import write_cnn_gru_bundle as _write_cnn_gru_bundle

FRUIT: tuple[str, ...] = (
    "fruit_healthy",
    "fruit_mold",
    "fruit_cracking",
    "not_tomato_fruit",
)


def test_validate_export_rejects_bad_hash_oversize_symlink_and_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert MAX_WEIGHT_BYTES == 256_000_000
    assert CNN_GRU_FILES == (
        "leaf-classifier.json",
        "model.safetensors",
        "cnn-gru-release.json",
    )

    fixture_dir = _write_cnn_gru_bundle(tmp_path / "fixture", artifact_kind="fixture")
    validated = validate_cnn_gru_export(fixture_dir, require_trained=False)
    assert validated["artifact_kind"] == "fixture"
    assert validated["exploratory_hold"] is False
    with pytest.raises(ValueError, match="fixture"):
        validate_cnn_gru_export(fixture_dir, require_trained=True)

    trained_dir = _write_cnn_gru_bundle(tmp_path / "trained", artifact_kind="trained")
    assert validate_cnn_gru_export(trained_dir, require_trained=True)[
        "model_version"
    ] == ("cnn-gru-test-v1")

    # Extra file must be rejected.
    extra = trained_dir / "LICENSE.md"
    extra.write_text("extra", encoding="utf-8")
    with pytest.raises(ValueError, match="only"):
        validate_cnn_gru_export(trained_dir, require_trained=True)
    extra.unlink()

    # Tampered weights hash must fail before deserialization.
    (trained_dir / "model.safetensors").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="digest"):
        validate_cnn_gru_export(trained_dir, require_trained=True)

    # Oversize file rejected before reading.
    oversized_dir = _write_cnn_gru_bundle(
        tmp_path / "oversized", artifact_kind="trained"
    )
    with (oversized_dir / "model.safetensors").open("wb") as stream:
        stream.truncate(MAX_WEIGHT_BYTES + 1)
    with pytest.raises(ValueError, match="size"):
        validate_cnn_gru_export(oversized_dir, require_trained=True)

    # Boolean schema_version/temperature/threshold and float32-overflow std must fail.
    for field, bad_val in (
        ("schema_version", True),
        ("temperature", True),
        ("threshold", True),
        ("std", [1e-40, 0.2, 0.2]),
    ):
        bad_dir = _write_cnn_gru_bundle(
            tmp_path / f"bad_{field}",
            artifact_kind="trained",
            temperature=1.0,
            threshold=1.0,
        )
        meta_path = bad_dir / "leaf-classifier.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta[field] = bad_val
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        man_path = bad_dir / CNN_GRU_MANIFEST
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man["sha256"]["leaf-classifier.json"] = hashlib.sha256(
            meta_path.read_bytes()
        ).hexdigest()
        man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
        with pytest.raises(ValueError):
            validate_cnn_gru_export(bad_dir, require_trained=True)

    # Symlink / junction rejected.
    link = tmp_path / "linked"
    try:
        link.symlink_to(trained_dir, target_is_directory=True)
    except OSError:
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda self, strict=False: (
                tmp_path / "other" if self.name == "trained" else Path(str(self))
            ),
        )
        with pytest.raises(ValueError, match="symlink|junction"):
            validate_cnn_gru_export(trained_dir, require_trained=True)
    else:
        with pytest.raises(ValueError, match="symlink|junction"):
            validate_cnn_gru_export(link, require_trained=True)


def test_predictor_exposes_eight_care_classes_and_loads_safetensors_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("CnnGruPredictor attempted network download")

    monkeypatch.setattr(torch.hub, "download_url_to_file", forbidden)
    bundle = _write_cnn_gru_bundle(tmp_path / "bundle", artifact_kind="trained")
    predictor = CnnGruPredictor(bundle, require_trained=True)
    assert predictor.class_ids == CLASSES[:-1]
    assert predictor.model_version == "cnn-gru-test-v1"
    for field in ("class_ids", "model_version"):
        with pytest.raises(AttributeError):
            setattr(predictor, field, "tampered")
    result = predictor.predict(Image.new("RGB", (64, 48), (30, 140, 40)))
    assert result.model_version == "cnn-gru-test-v1"
    assert result.warnings == ()
    assert len(result.top_k) == 3
    assert all(item.class_id in CLASSES[:-1] for item in result.top_k)
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys\n"
                "class Block:\n"
                "    def find_spec(self, fullname, *args):\n"
                "        if fullname.split('.')[0] in {'transformers', 'timm', 'ultralytics'}:\n"
                "            raise RuntimeError('forbidden import: ' + fullname)\n"
                "        if fullname.startswith(('ai.dinov2', 'ai.dinov3', 'ai.yolo')) or fullname in {\n"
                "            'ai.artifacts', 'ai.inference', 'ai.models', 'ai.data',\n"
                "        }:\n"
                "            raise RuntimeError('legacy import: ' + fullname)\n"
                "sys.meta_path.insert(0, Block())\n"
                "import ai.contracts, ai.bundle_io\n"
                "assert 'torch' not in sys.modules\n"
                "from pathlib import Path\n"
                "from PIL import Image\n"
                "from ai.cnn_gru_inference import CnnGruPredictor\n"
                f"p = CnnGruPredictor(Path({str(bundle)!r}), require_trained=True)\n"
                "assert p.predict(Image.new('RGB', (32, 32), (20, 120, 30))).model_version == 'cnn-gru-test-v1'\n"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert probe.returncode == 0, probe.stderr


def test_exploratory_hold_warns_on_both_prediction_statuses(tmp_path: Path) -> None:
    bundle = _write_cnn_gru_bundle(tmp_path, exploratory_hold=True)
    assert validate_cnn_gru_export(bundle)["exploratory_hold"] is True
    predictor = CnnGruPredictor(bundle)
    for index, status in ((0, "ok"), (-1, "uncertain")):
        logits = torch.zeros(1, len(CLASSES))
        logits[0, index] = 10.0
        predictor._model = Mock(return_value=logits)
        result = predictor.predict(Image.new("RGB", (32, 32)))
        assert result.status == status
        assert result.warnings == (EXPLORATORY_HOLD_WARNING,)


def test_high_temperature_tie_preserves_raw_logit_order() -> None:
    logits = torch.tensor(
        [[0.0, 1e-15, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0, -5.0]],
        dtype=torch.float64,
    )
    pred = prediction_from_logits(
        logits, "cnn-gru-test-v1", temperature=20.0, threshold=0.1
    )
    assert pred.top_k[0].class_id == "early_blight"
    assert pred.class_id == "early_blight"
    assert pred.status == "ok"

    # Backward-compatible 2-argument invocation still works.
    compat = prediction_from_logits(
        torch.tensor([[0.0] * 7 + [4.0, 0.0]]), "dinov3-compat"
    )
    assert compat.status == "ok"
    assert compat.class_id == "healthy"

    with pytest.raises(ValueError, match="temperature"):
        prediction_from_logits(logits, "v1", temperature=0.0)
    with pytest.raises(ValueError, match="threshold"):
        prediction_from_logits(logits, "v1", threshold=1.5)
    with pytest.raises(ValueError, match="logits"):
        prediction_from_logits(torch.ones((1, 9), dtype=torch.long), "v1")
    with pytest.raises(ValueError, match="logits"):
        prediction_from_logits(torch.ones((1, 9), dtype=torch.bool), "v1")


def test_predictor_rejects_not_tomato_leaf_even_at_high_score(tmp_path: Path) -> None:
    bundle = _write_cnn_gru_bundle(tmp_path / "bundle", temperature=1.0, threshold=0.05)
    predictor = CnnGruPredictor(bundle)
    high_non_leaf = torch.tensor([[-5.0] * 7 + [1.0, 8.0]])
    predictor._model = Mock(return_value=high_non_leaf)
    result = predictor.predict(Image.new("RGB", (32, 32), (120, 120, 120)))
    assert result.status == "uncertain"
    assert result.class_id is None
    assert all(item.class_id != "not_tomato_leaf" for item in result.top_k)


def test_predictor_tta_and_threshold_boundary(tmp_path: Path) -> None:
    bundle = _write_cnn_gru_bundle(tmp_path / "bundle", temperature=2.0, threshold=0.6)
    predictor = CnnGruPredictor(bundle)
    orig = torch.zeros(1, 9)
    orig[0, 8] = 6.0
    flip = torch.zeros(1, 9)
    flip[0, 7] = 12.0
    mock_model = Mock(side_effect=[orig, flip])
    predictor._model = mock_model

    image = Image.new("RGB", (20, 20), (0, 0, 0))
    image.paste((255, 255, 255), (0, 0, 8, 20))
    res = predictor.predict(image)

    first, second = [call.args[0] for call in mock_model.call_args_list]
    assert first.shape == (1, 3, 288, 288)
    assert torch.equal(second, first.flip(-1))
    expected_probs = (((orig + flip) / 2.0) / 2.0).double().softmax(dim=1)
    top_score = expected_probs[0, 7].item()
    assert res.top_k[0].class_id == "healthy"
    assert res.top_k[0].score == pytest.approx(top_score)
    # top_score here is exp(3) / (exp(3) + exp(1.5) + 7) ~= 0.635 >= 0.6 -> ok
    assert res.status == "ok"
    assert res.class_id == "healthy"

    # Raising threshold above top_score rejects cleanly.
    bundle_strict = _write_cnn_gru_bundle(
        tmp_path / "bundle_strict", temperature=2.0, threshold=0.75
    )
    predictor_strict = CnnGruPredictor(bundle_strict)
    predictor_strict._model = Mock(side_effect=[orig, flip])
    res_uncertain = predictor_strict.predict(image)
    assert res_uncertain.status == "uncertain"
    assert res_uncertain.class_id is None


def test_tie_with_negative_class_is_uncertain() -> None:
    # All logits equal -> negative class ties for highest score/logit -> uncertain.
    all_zero = torch.zeros(1, len(CLASSES))
    pred_zero = prediction_from_logits(
        all_zero, "v1", temperature=1.0, threshold=0.0, top_k=None
    )
    assert pred_zero.status == "uncertain"
    assert pred_zero.class_id is None
    assert len(pred_zero.top_k) == len(CLASSES) - 1

    # Positive leaf and not_tomato_leaf tied at 3.0 -> uncertain even at threshold=0.0.
    tied = torch.zeros(1, len(CLASSES))
    tied[0, 0] = 3.0
    tied[0, -1] = 3.0
    pred_tied = prediction_from_logits(
        tied, "v1", temperature=1.0, threshold=0.0, top_k=None
    )
    assert pred_tied.status == "uncertain"
    assert pred_tied.class_id is None
    assert len(pred_tied.top_k) == len(CLASSES) - 1


def test_predictor_explain_uncertain_and_full_top_k(tmp_path: Path) -> None:
    threshold = 0.7506388588916617
    bundle = _write_cnn_gru_bundle(
        tmp_path / "bundle", temperature=1.0, threshold=threshold
    )
    for bad_top_k in (0, -1, True):
        with pytest.raises(ValueError, match="top_k"):
            CnnGruPredictor(bundle, top_k=bad_top_k)
        with pytest.raises(ValueError, match="top_k"):
            prediction_from_logits(torch.zeros(1, len(CLASSES)), "v1", top_k=bad_top_k)
    with pytest.raises(ValueError, match="explain_uncertain"):
        CnnGruPredictor(bundle, explain_uncertain=1)  # type: ignore[arg-type]

    predictor = CnnGruPredictor(bundle, top_k=None, explain_uncertain=True)
    image = Image.new("RGB", (32, 32), (30, 120, 40))

    # Below real threshold (0.7501 < 0.7506388588916617) stays uncertain with no percentage rounding.
    target_logit = float(torch.log(torch.tensor(0.7501 / (1.0 - 0.7501) * 8.0)))
    near_leaf = torch.zeros(1, len(CLASSES))
    near_leaf[0, 0] = target_logit
    predictor._model = Mock(return_value=near_leaf)
    low_res = predictor.predict(image)
    assert len(low_res.top_k) == len(CLASSES) - 1
    assert 0.75 < low_res.top_k[0].score < threshold
    assert low_res.status == "uncertain"
    assert low_res.class_id is None
    assert any(
        "chưa đạt ngưỡng chuẩn của mô hình" in warning for warning in low_res.warnings
    )
    assert not any("%" in warning for warning in low_res.warnings)

    # Above threshold returns ok with all 8 scores and no uncertain warning.
    high_leaf = torch.tensor([[8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    predictor._model = Mock(return_value=high_leaf)
    high_res = predictor.predict(image)
    assert len(high_res.top_k) == len(CLASSES) - 1
    assert high_res.top_k[0].score >= threshold
    assert high_res.status == "ok"
    assert high_res.class_id == "bacterial_spot"
    assert high_res.warnings == ()

    # Non-leaf winning or tying stays uncertain and explains non-leaf/tie.
    for logits in (
        torch.tensor([[0.0] * 8 + [2.0]]),
        torch.tensor([[3.0] + [0.0] * 7 + [3.0]]),
    ):
        predictor._model = Mock(return_value=logits)
        neg_res = predictor.predict(image)
        assert len(neg_res.top_k) == len(CLASSES) - 1
        assert neg_res.status == "uncertain"
        assert neg_res.class_id is None
        assert any("không phải lá cà chua" in w for w in neg_res.warnings)


def test_leaf_default_still_rejects_fruit_bundle(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="metadata"):
        validate_cnn_gru_export(_write_cnn_gru_bundle(tmp_path, class_ids=FRUIT))


def test_fruit_bundle_loads_with_open_class_ids(tmp_path: Path) -> None:
    bundle = _write_cnn_gru_bundle(tmp_path, class_ids=FRUIT)
    assert validate_cnn_gru_export(bundle, class_ids=None)["class_ids"] == FRUIT
    p = CnnGruPredictor(bundle, class_ids=None)
    assert p.class_ids == FRUIT[:-1]
    pred = p.predict(Image.new("RGB", (64, 64)))
    assert len(pred.top_k) == 3
    assert all(i.class_id in FRUIT[:-1] for i in pred.top_k)


@pytest.mark.parametrize(
    "bad",
    [
        ("a", "b", "c"),
        ("fruit_x", "fruit_x", "not_tomato_fruit"),
        ("Fruit_X", "y", "not_tomato_fruit"),
        ("a", "not_tomato_fruit"),
        tuple(f"c_{i}" for i in range(64)) + ("not_tomato_fruit",),
    ],
)
def test_open_class_ids_reject_invalid_lists(
    tmp_path: Path, bad: tuple[str, ...]
) -> None:
    bundle = _write_cnn_gru_bundle(tmp_path, class_ids=bad)
    with pytest.raises(ValueError):
        validate_cnn_gru_export(bundle, class_ids=None)


def test_prediction_from_logits_uses_given_negative_class() -> None:
    pred = prediction_from_logits(
        torch.tensor([[0.0, 0.0, 0.0, 9.0]]), "v", classes=FRUIT
    )
    assert pred.status == "uncertain"
    assert pred.class_id is None
    assert all(i.class_id != "not_tomato_fruit" for i in pred.top_k)

    pos = prediction_from_logits(
        torch.tensor([[9.0, 0.0, 0.0, 0.0]]), "v", classes=FRUIT
    )
    assert pos.status == "ok"
    assert pos.class_id == "fruit_healthy"


def test_cnn_gru_embed_is_unit_norm_and_flip_invariant(tmp_path: Path) -> None:
    bundle = _write_cnn_gru_bundle(tmp_path, class_ids=FRUIT)
    p = CnnGruPredictor(bundle, class_ids=None)
    img = Image.new("RGB", (64, 48), (200, 40, 30))
    img.paste((20, 160, 40), (0, 0, 20, 48))
    emb = p.embed(img)
    assert emb.ndim == 1 and emb.dtype == torch.float32
    assert abs(float(emb.norm()) - 1.0) < 1e-5
    flipped = p.embed(img.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    assert float(torch.dot(emb, flipped)) > 0.999


def test_one_view_bundle_skips_horizontal_flip_and_rejects_non_bool(
    tmp_path: Path,
) -> None:
    bundle_1v = _write_cnn_gru_bundle(
        tmp_path / "one_view",
        class_ids=FRUIT,
        test_time_horizontal_flip=False,
    )
    meta = validate_cnn_gru_export(bundle_1v, class_ids=None)
    assert meta["test_time_horizontal_flip"] is False

    p = CnnGruPredictor(bundle_1v, class_ids=None)
    img = Image.new("RGB", (64, 48), (180, 50, 40))
    call_count = 0
    orig_model = p._model

    def _counting_forward(x: torch.Tensor) -> torch.Tensor:
        nonlocal call_count
        call_count += 1
        logits: torch.Tensor = orig_model(x)
        return logits

    p._model = Mock(side_effect=_counting_forward)
    p._model.encode_image = Mock(
        side_effect=lambda x: orig_model.encode_image(x)
    )
    _ = p.predict(img)
    assert call_count == 1
    _ = p.embed(img)
    assert p._model.encode_image.call_count == 1

    # Non-bool test_time_horizontal_flip must still fail closed.
    for bad_val in (0, 1, "false", None):
        bad_dir = _write_cnn_gru_bundle(
            tmp_path / f"bad_hflip_{bad_val}",
            class_ids=FRUIT,
            test_time_horizontal_flip=False,
        )
        meta_path = bad_dir / "leaf-classifier.json"
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        raw["test_time_horizontal_flip"] = bad_val
        meta_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        man_path = bad_dir / CNN_GRU_MANIFEST
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man["sha256"]["leaf-classifier.json"] = hashlib.sha256(
            meta_path.read_bytes()
        ).hexdigest()
        man_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="metadata"):
            validate_cnn_gru_export(bad_dir, class_ids=None)


def test_convnext_tiny_predictor_skips_torchvision_and_dynamo(tmp_path: Path) -> None:
    bundle = _write_cnn_gru_bundle(
        tmp_path / "cx_tiny",
        architecture="convnext_tiny",
        use_gru_head=False,
        class_ids=FRUIT,
    )
    script = """
import sys
from pathlib import Path
from PIL import Image
import desktop.launcher  # noqa: F401
from ai.cnn_gru_inference import CnnGruPredictor

pred = CnnGruPredictor(Path(sys.argv[1]), class_ids=None)
pred.predict(Image.new("RGB", (64, 64), (20, 120, 40)))
for mod in ("torchvision", "torch._dynamo", "torch.onnx"):
    assert mod not in sys.modules, f"unexpected import: {mod}"
print("ok")
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(bundle)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert result.stdout.strip() == "ok"

