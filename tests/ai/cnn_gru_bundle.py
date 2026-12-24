"""Synthetic CNN-GRU bundles shared by inference, HTTP and desktop tests."""

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import torch
from safetensors.torch import save_file

from ai.cnn_gru_inference import CNN_GRU_MANIFEST, EXPORT_LIMITS
from ai.cnn_gru_model import IMAGENET_MEAN, IMAGENET_STD, build_cnn_gru_model
from ai.contracts import CLASSES


def write_cnn_gru_bundle(
    target_dir: Path,
    *,
    architecture: str = "resnet50",
    use_gru_head: bool = True,
    artifact_kind: str = "trained",
    temperature: float = 1.25,
    threshold: float = 0.45,
    model_version: str = "cnn-gru-test-v1",
    class_ids: Sequence[str] = CLASSES,
    exploratory_hold: bool | None = None,
    guardrail_passed: bool | None = None,
    test_time_horizontal_flip: bool = True,
    state: dict[str, torch.Tensor] | None = None,
) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    if state is None:
        model = build_cnn_gru_model(
            architecture,
            len(class_ids),
            use_gru_head=use_gru_head,
            hidden_dim=16,
            proj_dim=32,
        )
        state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        if artifact_kind == "fixture":
            # Keep the predicted care card deterministic across CPU builds.
            state["classifier.1.weight"].zero_()
            state["classifier.1.bias"].zero_()[0] = 10.0
    save_file(state, target_dir / "model.safetensors")
    meta = {
        "schema_version": 1,
        "architecture": architecture,
        "use_gru_head": use_gru_head,
        "hidden_dim": 16,
        "proj_dim": 32,
        "model_version": model_version,
        "class_ids": list(class_ids),
        "size": 288,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "test_time_horizontal_flip": test_time_horizontal_flip,
        "temperature": temperature,
        "threshold": threshold,
        "artifact_kind": artifact_kind,
    }
    if guardrail_passed is not None:
        meta["guardrail_passed"] = guardrail_passed
    if exploratory_hold is not None:
        meta["exploratory_hold"] = exploratory_hold
    meta_path = target_dir / "leaf-classifier.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    hashes = {}
    for name in EXPORT_LIMITS:
        with (target_dir / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "schema_version": 1,
        "model_version": model_version,
        "architecture": architecture,
        "evaluation_size": 288,
        "temperature": temperature,
        "threshold": threshold,
        "artifact_kind": artifact_kind,
        "sha256": hashes,
    }
    (target_dir / CNN_GRU_MANIFEST).write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return target_dir
