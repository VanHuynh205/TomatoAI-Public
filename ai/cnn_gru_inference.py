"""Offline CPU inference and export validation for CNN-GRU tomato leaf models."""

from __future__ import annotations

import hashlib
import math
import os
import re
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from safetensors.torch import load_file

from ai.bundle_io import _json, _local, _name, _read, _threshold
from ai.calibration import scaled_probabilities
from ai.cnn_gru_model import (
    SUPPORTED_BACKBONES,
    build_cnn_gru_model,
    cnn_gru_eval_transform,
)
from ai.contracts import CLASS_ID_PATTERN, CLASSES, Prediction, ScoredClass

CNN_GRU_MANIFEST = "cnn-gru-release.json"
MAX_WEIGHT_BYTES = 256_000_000
EXPORT_LIMITS: dict[str, int] = {
    "leaf-classifier.json": 1_000_000,
    "model.safetensors": MAX_WEIGHT_BYTES,
}
CNN_GRU_FILES: tuple[str, ...] = (*EXPORT_LIMITS, CNN_GRU_MANIFEST)
EXPLORATORY_HOLD_WARNING = (
    "Mô hình G2 đang ở trạng thái thử nghiệm (exploratory hold); "
    "nhận diện thực địa một số lớp như đốm vi khuẩn còn hạn chế, chỉ dùng tham khảo."
)
NON_LEAF_OR_TIE_WARNING = (
    "Ảnh nghiêng về nhóm không phải lá cà chua hoặc điểm phân loại đang hòa; "
    "chưa đủ cơ sở mở thẻ chăm sóc."
)
BELOW_THRESHOLD_WARNING = (
    "Nhãn lá cao nhất chưa đạt ngưỡng chuẩn của mô hình; "
    "hãy đối chiếu kỹ dấu hiệu trên lá trước khi mở thẻ chăm sóc tham khảo."
)


def _validate_norm_vector(values: Any, *, positive_only: bool) -> list[float]:
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError("CNN-GRU normalization vector must have length 3")
    result: list[float] = []
    for item in values:
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(item)
            or not (0.0 < item <= 1.0 if positive_only else 0.0 <= item <= 1.0)
        ):
            raise ValueError("invalid CNN-GRU normalization value")
        result.append(float(item))
    return result


def validate_cnn_gru_export(
    model_dir: Path,
    *,
    require_trained: bool = False,
    class_ids: Sequence[str] | None = CLASSES,
) -> dict[str, Any]:
    """Verify exact 3-file CNN-GRU bundle digests, bounds and metadata."""
    if type(require_trained) is not bool:
        raise ValueError("require_trained must be bool")
    expected_class_ids: list[str] | None = None
    if class_ids is not None:
        if isinstance(class_ids, (str, bytes, bytearray, memoryview)) or not isinstance(
            class_ids, Sequence
        ):
            raise TypeError("class_ids must be a sequence of class IDs or None")
        expected_class_ids = list(class_ids)
        if (
            len(expected_class_ids) < 2
            or any(
                not isinstance(item, str) or not item or item != item.strip()
                for item in expected_class_ids
            )
            or len(set(expected_class_ids)) != len(expected_class_ids)
        ):
            raise ValueError(
                "incompatible CNN-GRU leaf export metadata: class_ids must contain at least two unique nonempty strings"
            )
    directory = _local(model_dir)
    if not directory.is_dir():
        raise ValueError("CNN-GRU model directory missing")

    entries = list(directory.iterdir())
    if {entry.name for entry in entries} != set(CNN_GRU_FILES):
        raise ValueError(
            "CNN-GRU export must contain only the three registered bundle files"
        )
    for entry in entries:
        info = entry.lstat()
        if (
            entry.is_symlink()
            or entry.is_junction()
            or bool(getattr(info, "st_file_attributes", 0) & 0x400)
            or not stat.S_ISREG(info.st_mode)
        ):
            raise ValueError(
                f"CNN-GRU bundle entry is not a regular local file: {entry.name}"
            )

    manifest = _json(_read(directory / CNN_GRU_MANIFEST, 1_000_000))
    if (
        type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
    ):
        raise ValueError("unsupported CNN-GRU manifest schema")
    version = manifest.get("model_version")
    architecture = manifest.get("architecture")
    eval_size = manifest.get("evaluation_size")
    temperature = manifest.get("temperature")
    threshold = manifest.get("threshold")
    artifact_kind = manifest.get("artifact_kind")
    hashes = manifest.get("sha256")
    if not isinstance(version, str) or not _name(version):
        raise ValueError("invalid CNN-GRU model_version")
    if architecture not in SUPPORTED_BACKBONES:
        raise ValueError("unsupported CNN-GRU architecture")
    if type(eval_size) is not int or not 64 <= eval_size <= 1024 or eval_size % 32:
        raise ValueError(
            "CNN-GRU evaluation_size must be a multiple of 32 in [64, 1024]"
        )
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("invalid CNN-GRU temperature")
    if threshold is None or not _threshold(threshold):
        raise ValueError("invalid CNN-GRU threshold")
    if artifact_kind not in ("trained", "fixture"):
        raise ValueError("invalid CNN-GRU artifact_kind")
    if require_trained and artifact_kind != "trained":
        raise ValueError("fixture CNN-GRU bundle forbidden in release")
    if not isinstance(hashes, dict) or hashes.keys() != EXPORT_LIMITS.keys():
        raise ValueError("invalid CNN-GRU release manifest sha256 inventory")

    for name, limit in EXPORT_LIMITS.items():
        expected_digest = hashes[name]
        if (
            not isinstance(expected_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_digest) is None
        ):
            raise ValueError(f"invalid CNN-GRU digest entry: {name}")
        with _local(directory / name).open("rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
                raise ValueError(f"{name} size limit")
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected_digest:
                raise ValueError(f"CNN-GRU digest mismatch: {name}")

    metadata = _json(_read(directory / "leaf-classifier.json", 1_000_000))
    use_gru_head = metadata.get("use_gru_head")
    hidden_dim = metadata.get("hidden_dim", 256)
    proj_dim = metadata.get("proj_dim", 512)
    if (
        type(metadata.get("schema_version")) is not int
        or metadata.get("schema_version") != 1
        or metadata.get("architecture") != architecture
        or metadata.get("model_version") != version
        or metadata.get("size") != eval_size
        or metadata.get("artifact_kind") != artifact_kind
        or type(metadata.get("test_time_horizontal_flip")) is not bool
        or type(use_gru_head) is not bool
        or type(hidden_dim) is not int
        or hidden_dim <= 0
        or type(proj_dim) is not int
        or proj_dim <= 0
        or isinstance(metadata.get("temperature"), bool)
        or metadata.get("temperature") != temperature
        or isinstance(metadata.get("threshold"), bool)
        or metadata.get("threshold") != threshold
    ):
        raise ValueError("incompatible CNN-GRU leaf export metadata")

    raw_class_ids = metadata.get("class_ids")
    resolved_class_ids: tuple[str, ...]
    if expected_class_ids is not None:
        if raw_class_ids != expected_class_ids:
            raise ValueError("incompatible CNN-GRU leaf export metadata")
        resolved_class_ids = tuple(expected_class_ids)
    else:
        if (
            not isinstance(raw_class_ids, list)
            or not 3 <= len(raw_class_ids) <= 64
            or any(
                not isinstance(item, str)
                or re.fullmatch(CLASS_ID_PATTERN, item) is None
                for item in raw_class_ids
            )
            or len(set(raw_class_ids)) != len(raw_class_ids)
            or not raw_class_ids[-1].startswith("not_tomato_")
        ):
            raise ValueError("incompatible CNN-GRU export class_ids metadata")
        resolved_class_ids = tuple(raw_class_ids)

    mean = _validate_norm_vector(metadata.get("mean"), positive_only=False)
    std = _validate_norm_vector(metadata.get("std"), positive_only=True)
    # Verify normalization stays finite in float32 before predictor construction.
    cnn_gru_eval_transform(eval_size, mean, std)
    return {
        "model_version": version,
        "architecture": architecture,
        "use_gru_head": use_gru_head,
        "hidden_dim": hidden_dim,
        "proj_dim": proj_dim,
        "class_ids": resolved_class_ids,
        "size": eval_size,
        "mean": mean,
        "std": std,
        "test_time_horizontal_flip": metadata["test_time_horizontal_flip"],
        "temperature": float(temperature),
        "threshold": float(threshold),
        "artifact_kind": artifact_kind,
        "guardrail_passed": metadata.get("guardrail_passed") is True,
        "exploratory_hold": metadata.get("exploratory_hold") is True,
    }


def _score_logits(
    logits: torch.Tensor,
    *,
    temperature: float,
    classes: Sequence[str],
) -> tuple[list[ScoredClass], bool]:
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
    raw_logits = logits.detach().cpu().double()[0].tolist()
    scores = scaled_probabilities(
        logits.detach().cpu().double().numpy(), float(temperature)
    )[0].tolist()
    order = sorted(
        range(len(class_ids)),
        key=lambda index: (-scores[index], -raw_logits[index], index),
    )
    negative_index = len(class_ids) - 1
    best_score = scores[order[0]]
    best_logit = raw_logits[order[0]]
    negative_won_or_tied = order[0] == negative_index or (
        scores[negative_index] == best_score
        and raw_logits[negative_index] == best_logit
    )
    ranked = [
        ScoredClass(class_ids[index], scores[index])
        for index in order
        if index != negative_index
    ]
    return ranked, negative_won_or_tied


def prediction_from_logits(
    logits: torch.Tensor,
    model_version: str,
    *,
    temperature: float = 1.0,
    threshold: float = 0.5,
    classes: Sequence[str] = CLASSES,
    top_k: int | None = 3,
) -> Prediction:
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(threshold)
        or not 0 <= threshold <= 1
    ):
        raise ValueError("threshold must be finite and in [0, 1]")
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    ranked, negative_won_or_tied = _score_logits(
        logits, temperature=temperature, classes=classes
    )
    top = ranked if top_k is None else ranked[:top_k]
    accepted = not negative_won_or_tied and top[0].score >= float(threshold)
    return Prediction(
        top_k=top,
        status="ok" if accepted else "uncertain",
        class_id=top[0].class_id if accepted else None,
        model_version=model_version,
    )


class CnnGruPredictor:
    """Offline CPU predictor for verified CNN-GRU exports."""

    def __init__(
        self,
        model_dir: Path,
        *,
        require_trained: bool = False,
        class_ids: Sequence[str] | None = CLASSES,
        explain_uncertain: bool = False,
        top_k: int | None = 3,
    ) -> None:
        if type(explain_uncertain) is not bool:
            raise ValueError("explain_uncertain must be bool")
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be a positive integer or None")
        meta = validate_cnn_gru_export(
            model_dir, require_trained=require_trained, class_ids=class_ids
        )
        directory = _local(model_dir)
        self._all_class_ids: tuple[str, ...] = meta["class_ids"]
        use_meta = meta["architecture"] == "convnext_tiny"
        if use_meta:
            # Build only the pure-PyTorch ConvNeXt-Tiny path on meta so lazy imports never touch meta device.
            with torch.device("meta"):
                model = build_cnn_gru_model(
                    meta["architecture"],
                    len(self._all_class_ids),
                    use_gru_head=meta["use_gru_head"],
                    hidden_dim=meta["hidden_dim"],
                    proj_dim=meta["proj_dim"],
                    inference_only=True,
                )
        else:
            model = build_cnn_gru_model(
                meta["architecture"],
                len(self._all_class_ids),
                use_gru_head=meta["use_gru_head"],
                hidden_dim=meta["hidden_dim"],
                proj_dim=meta["proj_dim"],
                inference_only=True,
            )
        state = load_file(directory / "model.safetensors", device="cpu")
        expected = model.state_dict()
        if state.keys() != expected.keys():
            raise ValueError("CNN-GRU state_dict keys mismatch")
        for key, ref in expected.items():
            saved = state[key]
            if (
                not isinstance(saved, torch.Tensor)
                or saved.layout != torch.strided
                or saved.shape != ref.shape
                or saved.dtype != ref.dtype
                or not bool(torch.isfinite(saved).all())
            ):
                raise ValueError(f"CNN-GRU state_dict tensor invalid: {key}")
        if use_meta:
            for buf_name, _ in model.named_buffers():
                if buf_name not in expected:
                    raise ValueError(f"Unexpected non-persistent buffer: {buf_name}")
            model.to_empty(device="cpu")
        model.load_state_dict(state, strict=True)
        if use_meta:
            for name, tensor in (
                *model.named_parameters(),
                *model.named_buffers(),
            ):
                if tensor.is_meta:
                    raise ValueError(f"Tensor remained on meta device: {name}")
        model.cpu().eval().requires_grad_(False)

        self._model = model
        self._model_version: str = meta["model_version"]
        self._exploratory_hold: bool = meta["exploratory_hold"]
        self._test_time_hflip: bool = meta["test_time_horizontal_flip"]
        self._temperature: float = meta["temperature"]
        self._threshold: float = meta["threshold"]
        self._explain_uncertain: bool = explain_uncertain
        self._top_k: int | None = top_k
        self._transform = cnn_gru_eval_transform(
            meta["size"], meta["mean"], meta["std"]
        )

    @property
    def class_ids(self) -> tuple[str, ...]:
        return self._all_class_ids[:-1]

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def threshold(self) -> float:
        return self._threshold

    @torch.inference_mode()
    def embed(self, image: Image.Image) -> torch.Tensor:
        """L2-normalised 1-D float32 embedding: mean of the image and its mirror."""
        if not isinstance(image, Image.Image) or image.width <= 0 or image.height <= 0:
            raise ValueError("image must be a nonempty PIL image")
        pixels = self._transform(image).unsqueeze(0)
        if self._test_time_hflip:
            emb = (
                self._model.encode_image(pixels).float()
                + self._model.encode_image(pixels.flip(-1)).float()
            ) / 2.0
        else:
            emb = self._model.encode_image(pixels).float()
        return torch.nn.functional.normalize(emb[0], dim=0)

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Prediction:
        if not isinstance(image, Image.Image) or image.width <= 0 or image.height <= 0:
            raise ValueError("image must be a nonempty PIL image")
        pixels = self._transform(image).unsqueeze(0)
        if self._test_time_hflip:
            logits = (
                self._model(pixels).float() + self._model(pixels.flip(-1)).float()
            ) / 2.0
        else:
            logits = self._model(pixels).float()
        ranked, negative_won_or_tied = _score_logits(
            logits, temperature=self._temperature, classes=self._all_class_ids
        )
        top = ranked if self._top_k is None else ranked[: self._top_k]
        accepted = not negative_won_or_tied and top[0].score >= self._threshold
        prediction = Prediction(
            top_k=top,
            status="ok" if accepted else "uncertain",
            class_id=top[0].class_id if accepted else None,
            model_version=self._model_version,
        )
        if self._explain_uncertain and prediction.status == "uncertain":
            if negative_won_or_tied:
                prediction.warnings += (NON_LEAF_OR_TIE_WARNING,)
            else:
                prediction.warnings += (BELOW_THRESHOLD_WARNING,)
        if self._exploratory_hold:
            prediction.warnings += (EXPLORATORY_HOLD_WARNING,)
        return prediction
