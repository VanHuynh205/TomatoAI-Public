"""Offline CPU prediction from a local DINOv3 ViT-S/16 leaf export."""

import math
import stat
from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image, ImageOps

from ai.artifacts import _json, _local, _name, _read
from ai.calibration import scaled_probabilities
from ai.contracts import Prediction, ScoredClass
from ai.dinov3_field import CLASSES, LeafClassifier, leaf_transform

_SMALL_VIT_CONFIG = {
    "model_type": "dinov3_vit",
    "hidden_size": 384,
    "intermediate_size": 1536,
    "num_attention_heads": 6,
    "num_channels": 3,
    "num_hidden_layers": 12,
    "num_register_tokens": 4,
    "patch_size": 16,
}


def _load_model(directory: Path) -> LeafClassifier:
    from safetensors.torch import load_file
    from transformers import AutoModel

    backbone, loading = AutoModel.from_pretrained(
        directory,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(loading.values()):
        raise ValueError("DINOv3 backbone weights did not load exactly")
    model = LeafClassifier(backbone)
    model.head.load_state_dict(
        load_file(directory / "classifier.safetensors", device="cpu")
    )
    model.cpu().eval()
    return model


class DinoV3Predictor:
    def __init__(self, model_dir: Path) -> None:
        directory = _local(model_dir)
        metadata = _json(_read(directory / "leaf-classifier.json", 1_000_000))
        size = metadata.get("size")
        version = metadata.get("model_version", "dinov3-field-v1")
        if metadata.get("class_ids") != list(CLASSES):
            raise ValueError("DINOv3 class order does not match the leaf export")
        if type(size) is not int or not 224 <= size <= 336 or size % 16:
            raise ValueError(
                "DINOv3 input size must be a multiple of 16 from 224 to 336"
            )
        if not _name(version):
            raise ValueError("invalid DINOv3 model_version")

        config = _json(_read(directory / "config.json", 1_000_000))
        if any(config.get(key) != value for key, value in _SMALL_VIT_CONFIG.items()):
            raise ValueError("expected a DINOv3 ViT-S/16 backbone")
        processor = _json(_read(directory / "preprocessor_config.json", 1_000_000))
        mean, std = processor.get("image_mean"), processor.get("image_std")
        if (
            not isinstance(mean, list)
            or not isinstance(std, list)
            or any(
                len(values) != 3
                or any(
                    type(value) not in (float, int) or not 0 <= value <= 1
                    for value in values
                )
                for values in (mean, std)
            )
            or min(std) <= 0
        ):
            raise ValueError("invalid DINOv3 normalization")
        for name in ("model.safetensors", "classifier.safetensors"):
            info = _local(directory / name).stat()
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 256_000_000:
                raise ValueError(f"{name} size limit")

        self._model_version: str = version
        self._model = _load_model(directory)
        self._transform = leaf_transform(size, mean, std, training=False)

    @property
    def class_ids(self) -> tuple[str, ...]:
        return CLASSES[:-1]

    @property
    def model_version(self) -> str:
        return self._model_version

    def predict(self, image: Image.Image) -> Prediction:
        if not isinstance(image, Image.Image) or image.width <= 0 or image.height <= 0:
            raise ValueError("image must be a nonempty PIL image")
        with torch.inference_mode():
            tensor = self._transform(ImageOps.exif_transpose(image).convert("RGB"))
            return prediction_from_logits(
                self._model(tensor.unsqueeze(0)), self._model_version
            )


def prediction_from_logits(
    logits: torch.Tensor,
    model_version: str,
    *,
    temperature: float = 1.0,
    threshold: float = 0.5,
    classes: Sequence[str] = CLASSES,
) -> Prediction:
    if isinstance(classes, (str, bytes, bytearray, memoryview)) or not isinstance(
        classes, Sequence
    ):
        raise TypeError("classes must be a sequence of class IDs")
    class_ids = tuple(classes)
    if (
        len(class_ids) < 2
        or any(
            not isinstance(item, str) or not item or item != item.strip()
            for item in class_ids
        )
        or len(set(class_ids)) != len(class_ids)
    ):
        raise ValueError("classes must contain at least two unique nonempty strings")
    if (
        not isinstance(logits, torch.Tensor)
        or logits.layout != torch.strided
        or logits.is_meta
        or logits.shape != (1, len(class_ids))
        or not logits.is_floating_point()
        or not bool(torch.isfinite(logits).all())
    ):
        raise ValueError("invalid classifier logits")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("temperature must be positive and finite")
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("threshold must be finite and in [0, 1]")
    raw_logits = logits.detach().cpu().double()[0].tolist()
    scores = scaled_probabilities(
        logits.detach().cpu().double().numpy(), float(temperature)
    )[0].tolist()
    order = sorted(
        range(len(class_ids)),
        key=lambda index: (-scores[index], -raw_logits[index], index),
    )
    negative_index = len(class_ids) - 1
    top = [
        ScoredClass(class_ids[index], scores[index])
        for index in order
        if index != negative_index
    ][:3]
    accepted = order[0] != negative_index and top[0].score >= float(threshold)
    return Prediction(
        top_k=top,
        status="ok" if accepted else "uncertain",
        class_id=top[0].class_id if accepted else None,
        model_version=model_version,
    )
