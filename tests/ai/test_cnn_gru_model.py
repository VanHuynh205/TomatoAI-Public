"""Tests for CNN + 2D Axial-BiGRU + Gated Spatial Attention model architecture."""

import pickle
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision import models  # type: ignore[import-untyped]

from ai.cnn_gru_model import (
    SUPPORTED_BACKBONES,
    CascadedAxialBiGRUGatedAttnHead,
    SpatialBiGruClassifier,
    build_cnn_gru_model,
    cnn_gru_eval_transform,
    convert_convnext_to_torchvision,
)


def test_factory_never_downloads_when_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("model factory attempted network download")

    monkeypatch.setattr(torch.hub, "download_url_to_file", forbidden)
    assert SUPPORTED_BACKBONES == (
        "resnet50",
        "convnext_tiny",
        "convnext_small",
        "efficientnet_v2_s",
    )
    for arch in SUPPORTED_BACKBONES:
        model = build_cnn_gru_model(arch, 9)
        assert isinstance(model, SpatialBiGruClassifier)
    ablation = build_cnn_gru_model("resnet50", 9, use_gru_head=False)
    assert isinstance(ablation, SpatialBiGruClassifier)
    with pytest.raises(ValueError, match="architecture"):
        build_cnn_gru_model("yolo26s_cls", 9)
    with pytest.raises(ValueError, match="class_count"):
        build_cnn_gru_model("resnet50", 0)


@pytest.mark.parametrize(
    ("arch", "c4", "use_gru"),
    [
        ("resnet50", 2048, True),
        ("resnet50", 2048, False),
        ("convnext_tiny", 768, True),
        ("convnext_small", 768, True),
        ("efficientnet_v2_s", 1280, True),
    ],
)
def test_model_shapes_encode_image_and_weight_budget(
    arch: str, c4: int, use_gru: bool
) -> None:
    torch.set_num_threads(2)
    model = build_cnn_gru_model(arch, 9, use_gru_head=use_gru)
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            assert not module.training

    model.eval()
    pixels = torch.randn(2, 3, 288, 288)
    with torch.inference_mode():
        emb = model.encode_image(pixels)
        logits = model(pixels)
    expected_dim = c4 + 512 if use_gru else c4
    assert emb.shape == (2, expected_dim)
    assert logits.shape == (2, 9)
    assert torch.isfinite(emb).all()
    assert torch.isfinite(logits).all()
    total_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in model.state_dict().values()
    )
    assert total_bytes <= 256_000_000


def test_eval_transform_rejects_oversized_and_is_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transform = cnn_gru_eval_transform(
        288, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    )

    oversized = Image.Image()
    oversized._size = (5000, 4001)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("oversized input reached decode or copy")

    monkeypatch.setattr(oversized, "load", forbidden)
    monkeypatch.setattr(oversized, "copy", forbidden)
    with pytest.raises(ValueError, match="pixel_limit"):
        transform(oversized)

    image = Image.new("RGB", (321, 197), (30, 120, 45))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 80, 196), fill=(210, 40, 20))
    draw.rectangle((260, 0, 320, 60), fill=(20, 50, 230))
    image.getexif()[274] = 6

    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        first = transform(image)
        second = transform(image)
        unpickled = pickle.loads(pickle.dumps(transform))(image)
    finally:
        torch.set_default_dtype(previous_dtype)

    assert first.shape == (3, 288, 288)
    assert first.dtype == torch.float32
    assert first.device.type == "cpu"
    assert torch.equal(first, second)
    assert torch.equal(first, unpickled)

    # Verify exact ImageOps.pad bicubic geometry and padding color on transposed image
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    padded = ImageOps.pad(
        rgb, (288, 288), method=Image.Resampling.BICUBIC, color=(124, 116, 104)
    )
    assert padded.size == (288, 288)
    # Corner (0, 0) lies in the letterbox padding because 197 < 321 (transposed: 197x321).
    corner = first[:, 0, 0]
    expected_corner = torch.tensor(
        [
            (124 / 255 - 0.485) / 0.229,
            (116 / 255 - 0.456) / 0.224,
            (104 / 255 - 0.406) / 0.225,
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(corner, expected_corner, atol=1e-6, rtol=0)

    for bad_mean, bad_std in (
        ((True, 0.5, 0.5), (0.2, 0.2, 0.2)),
        ("010", (0.2, 0.2, 0.2)),
        ((0.5, 0.5, 0.5), (1e-40, 0.2, 0.2)),
    ):
        with pytest.raises(ValueError, match="normalization|mean|std"):
            cnn_gru_eval_transform(288, bad_mean, bad_std)  # type: ignore[arg-type]


def test_head_forces_fp32_under_fp16_autocast() -> None:
    head = CascadedAxialBiGRUGatedAttnHead(64, proj_dim=32, hidden_dim=16)
    assert float(head.gamma.item()) == pytest.approx(0.1)

    features = torch.randn(2, 64, 9, 9, dtype=torch.float32)
    # Constant channels (var == 0) + extreme amplitude near float16 overflow threshold.
    features[:, :16, :, :] = 0.0
    features[:, 16:32, :, :] = 1e4
    features_bf16 = features.to(torch.bfloat16).detach().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = head(features_bf16)
    assert out.dtype == torch.float32
    assert out.shape == (2, 96)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert features_bf16.grad is not None and torch.isfinite(features_bf16.grad).all()
    for param in head.parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all()

    # Also test float16 input tensors directly (as produced by CUDA fp16 backbone).
    head.zero_grad(set_to_none=True)
    features_fp16 = features.to(torch.float16).detach().requires_grad_(True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_fp16 = head(features_fp16)
    assert out_fp16.dtype == torch.float32
    assert torch.isfinite(out_fp16).all()
    out_fp16.sum().backward()
    assert features_fp16.grad is not None and torch.isfinite(features_fp16.grad).all()


def _torchvision_to_meta(tv_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    meta: dict[str, torch.Tensor] = {}
    for key, val in tv_state.items():
        if key.startswith("features.0."):
            meta[key.replace("features.0.", "downsample_layers.0.", 1)] = val.clone()
        elif key.startswith(("features.2.", "features.4.", "features.6.")):
            idx = int(key.split(".")[1]) // 2
            rest = key.split(".", 2)[2]
            meta[f"downsample_layers.{idx}.{rest}"] = val.clone()
        elif key.startswith(
            ("features.1.", "features.3.", "features.5.", "features.7.")
        ):
            parts = key.split(".")
            stage_idx = (int(parts[1]) - 1) // 2
            block_idx = parts[2]
            if parts[3] == "layer_scale":
                meta[f"stages.{stage_idx}.{block_idx}.gamma"] = val.reshape(-1).clone()
            else:
                sub = {"0": "dwconv", "2": "norm", "3": "pwconv1", "5": "pwconv2"}[
                    parts[4]
                ]
                meta[f"stages.{stage_idx}.{block_idx}.{sub}.{parts[5]}"] = val.clone()
        elif key.startswith("classifier.0."):
            meta[key.replace("classifier.0.", "norm.", 1)] = val.clone()
        elif key.startswith("classifier.2."):
            meta[key.replace("classifier.2.", "head.", 1)] = val.clone()
    return meta


def _torchvision_to_timm(tv_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    timm_sd: dict[str, torch.Tensor] = {}
    for key, val in tv_state.items():
        if key.startswith("features.0."):
            timm_sd[key.replace("features.0.", "stem.", 1)] = val.clone()
        elif key.startswith(("features.2.", "features.4.", "features.6.")):
            idx = int(key.split(".")[1]) // 2
            rest = key.split(".", 2)[2]
            timm_sd[f"stages.{idx}.downsample.{rest}"] = val.clone()
        elif key.startswith(
            ("features.1.", "features.3.", "features.5.", "features.7.")
        ):
            parts = key.split(".")
            stage_idx = (int(parts[1]) - 1) // 2
            block_idx = parts[2]
            if parts[3] == "layer_scale":
                timm_sd[f"stages.{stage_idx}.blocks.{block_idx}.gamma"] = val.reshape(
                    -1
                ).clone()
            else:
                sub = {
                    "0": "conv_dw",
                    "2": "norm",
                    "3": "mlp.fc1",
                    "5": "mlp.fc2",
                }[parts[4]]
                timm_sd[f"stages.{stage_idx}.blocks.{block_idx}.{sub}.{parts[5]}"] = (
                    val.clone()
                )
        elif key.startswith("classifier.0."):
            timm_sd[key.replace("classifier.0.", "head.norm.", 1)] = val.clone()
        elif key.startswith("classifier.2."):
            timm_sd[key.replace("classifier.2.", "head.fc.", 1)] = val.clone()
    return timm_sd


def test_convert_convnext_to_torchvision_maps_all_keys_and_copies_gap_norm(
    tmp_path: Path,
) -> None:
    torch.manual_seed(7)
    tv_ref = models.convnext_tiny(weights=None).eval()
    ref_state = tv_ref.state_dict()
    assert len(ref_state) == 182

    meta_converted = convert_convnext_to_torchvision(_torchvision_to_meta(ref_state))
    timm_converted = convert_convnext_to_torchvision(_torchvision_to_timm(ref_state))
    assert set(meta_converted) == set(ref_state)
    assert set(timm_converted) == set(ref_state)
    assert len(meta_converted) == len(timm_converted) == 182

    tv_from_meta = models.convnext_tiny(weights=None).eval()
    tv_from_meta.load_state_dict(meta_converted, strict=True)
    tv_from_timm = models.convnext_tiny(weights=None).eval()
    tv_from_timm.load_state_dict(timm_converted, strict=True)

    probe = torch.randn(1, 3, 288, 288)
    with torch.inference_mode():
        y_ref = tv_ref(probe)
        assert (y_ref - tv_from_meta(probe)).abs().max().item() < 1e-6
        assert (y_ref - tv_from_timm(probe)).abs().max().item() < 1e-6

    ckpt_path = tmp_path / "convnext_tiny_meta.pth"
    torch.save({"model": _torchvision_to_meta(ref_state)}, ckpt_path)
    built = build_cnn_gru_model("convnext_tiny", 9, convnext_checkpoint=ckpt_path)
    assert isinstance(built.head, CascadedAxialBiGRUGatedAttnHead)
    assert built.head.gap_norm.eps == 1e-6
    torch.testing.assert_close(
        built.head.gap_norm.weight, ref_state["classifier.0.weight"], atol=0, rtol=0
    )
    torch.testing.assert_close(
        built.head.gap_norm.bias, ref_state["classifier.0.bias"], atol=0, rtol=0
    )

    with pytest.raises(ValueError, match="Unsupported ConvNeXt"):
        convert_convnext_to_torchvision({"unknown.weight": torch.zeros(1)})


def test_convnext_mixstyle_train_only_parameter_free_and_rejected_elsewhere() -> None:
    with pytest.raises(ValueError, match="ConvNeXt"):
        build_cnn_gru_model("resnet50", 9, mixstyle=True)

    torch.manual_seed(11)
    plain = build_cnn_gru_model(
        "convnext_tiny", 9, hidden_dim=16, proj_dim=32, mixstyle=False
    )
    mixed = build_cnn_gru_model(
        "convnext_tiny",
        9,
        hidden_dim=16,
        proj_dim=32,
        mixstyle=True,
        mixstyle_p=1.0,
        mixstyle_alpha=0.1,
    )
    mixed.load_state_dict(plain.state_dict(), strict=True)
    assert set(mixed.state_dict()) == set(plain.state_dict())
    assert dict(mixed.named_buffers()).keys() == dict(plain.named_buffers()).keys()

    x = torch.randn(3, 3, 64, 64)
    # MixStyle mutates training forward across batch >= 2, leaves eval & batch=1 unchanged.
    plain.eval()
    mixed.eval()
    with torch.inference_mode():
        torch.testing.assert_close(mixed(x), plain(x), atol=1e-6, rtol=1e-6)

    plain.train()
    mixed.train()
    with torch.no_grad():
        y_plain = plain.extract_features(x)
        y_mixed = mixed.extract_features(x)
        assert (y_plain - y_mixed).abs().max().item() > 1e-4
        y_plain_1 = plain.extract_features(x[:1])
        y_mixed_1 = mixed.extract_features(x[:1])
        torch.testing.assert_close(y_mixed_1, y_plain_1, atol=1e-6, rtol=1e-6)


def test_mixstyle_cooldown_disable_and_single_domain_fallback() -> None:
    model = build_cnn_gru_model(
        "convnext_tiny",
        9,
        stochastic_depth_prob=0.0,
        mixstyle=True,
        mixstyle_p=1.0,
        mixstyle_alpha=0.15,
        mixstyle_cross_domain=True,
    )
    assert model.mixstyle is not None and model.mixstyle.enabled is True
    model.train()
    x = torch.randn(4, 3, 64, 64)
    # Single-domain batch and batch_size=1 must not crash or emit NaN
    out_single_dom = model(x, domain_ids=torch.zeros(4, dtype=torch.long))
    assert torch.isfinite(out_single_dom).all()
    assert torch.isfinite(
        model(x[:1], domain_ids=torch.zeros(1, dtype=torch.long))
    ).all()
    # Cross-domain batch mixes different domains without changing state_dict keys
    out_cross = model(x, domain_ids=torch.tensor([0, 0, 1, 1]))
    assert torch.isfinite(out_cross).all()
    # Cross-domain pairing mixes across domain boundary even when within-domain samples match
    x_dom0 = torch.randn(1, 3, 64, 64)
    x_dom1 = torch.randn(1, 3, 64, 64) * 3.0 + 2.0
    x_paired = torch.cat([x_dom0, x_dom0, x_dom1, x_dom1], dim=0)
    with torch.no_grad():
        f_cross = model.extract_features(
            x_paired, domain_ids=torch.tensor([0, 0, 1, 1])
        )
        model.mixstyle.enabled = False
        f_disabled = model.extract_features(
            x_paired, domain_ids=torch.tensor([0, 0, 1, 1])
        )
    assert (f_cross - f_disabled).abs().max().item() > 1e-4
    # Disabling MixStyle for cooldown makes forward deterministic in train mode
    f1 = model.extract_features(x, domain_ids=torch.tensor([0, 0, 1, 1]))
    f2 = model.extract_features(x, domain_ids=torch.tensor([0, 0, 1, 1]))
    assert torch.equal(f1, f2)
    # Parameter-free invariant: state_dict keys identical to mixstyle=False
    ref = build_cnn_gru_model("convnext_tiny", 9, mixstyle=False)
    assert model.state_dict().keys() == ref.state_dict().keys()


def test_init_checkpoint_warm_start_and_mutual_exclusion(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    src = build_cnn_gru_model("convnext_tiny", 9, hidden_dim=16, proj_dim=32)
    ckpt_pt = tmp_path / "best-epoch-25-ema.pt"
    torch.save({"model": src.state_dict(), "epoch": 25, "variant": "ema"}, ckpt_pt)
    ckpt_st = tmp_path / "model.safetensors"
    save_file({k: v.cpu().contiguous() for k, v in src.state_dict().items()}, ckpt_st)

    for ckpt in (ckpt_pt, ckpt_st):
        loaded = build_cnn_gru_model(
            "convnext_tiny", 9, hidden_dim=16, proj_dim=32, init_checkpoint=ckpt
        )
        for k, v in src.state_dict().items():
            assert torch.equal(loaded.state_dict()[k], v)

    # Reject mutual exclusion with convnext_checkpoint / pretrained_weights
    with pytest.raises(ValueError, match="init_checkpoint"):
        build_cnn_gru_model(
            "convnext_tiny",
            9,
            hidden_dim=16,
            proj_dim=32,
            init_checkpoint=ckpt_pt,
            pretrained_weights="DEFAULT",
        )
    with pytest.raises(ValueError, match="init_checkpoint"):
        build_cnn_gru_model(
            "convnext_tiny",
            9,
            hidden_dim=16,
            proj_dim=32,
            init_checkpoint=ckpt_pt,
            convnext_checkpoint=ckpt_pt,
        )
    # Reject mismatched class_count, missing key, or non-finite tensor
    with pytest.raises(ValueError, match="mismatch|shape"):
        build_cnn_gru_model(
            "convnext_tiny", 8, hidden_dim=16, proj_dim=32, init_checkpoint=ckpt_pt
        )
    missing_key_state = {
        k: v for k, v in src.state_dict().items() if k != "classifier.1.bias"
    }
    missing_pt = tmp_path / "missing.pt"
    torch.save({"model": missing_key_state}, missing_pt)
    with pytest.raises(ValueError, match="mismatch|key"):
        build_cnn_gru_model(
            "convnext_tiny", 9, hidden_dim=16, proj_dim=32, init_checkpoint=missing_pt
        )
    bad = {k: v.clone() for k, v in src.state_dict().items()}
    bad["classifier.1.bias"][0] = float("nan")
    bad_pt = tmp_path / "bad.pt"
    torch.save({"model": bad}, bad_pt)
    with pytest.raises(ValueError, match="finite"):
        build_cnn_gru_model(
            "convnext_tiny", 9, hidden_dim=16, proj_dim=32, init_checkpoint=bad_pt
        )


def test_convnext_tiny_384_grid_and_weight_budget() -> None:
    model = build_cnn_gru_model("convnext_tiny", 9).eval()
    x = torch.randn(2, 3, 384, 384)
    with torch.inference_mode():
        feat = model.extract_features(x)
        logits = model(x)
    assert feat.shape == (2, 768, 12, 12)
    assert logits.shape == (2, 9)
    total_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    assert total_bytes <= 256_000_000


def test_convert_convnext_to_torchvision_maps_dinov3_hf_keys_with_exact_parity(
    tmp_path: Path,
) -> None:
    from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel

    torch.manual_seed(13)
    hf_model = DINOv3ConvNextModel(DINOv3ConvNextConfig()).eval()  # type: ignore[no-untyped-call]
    # Use non-trivial layer_scale (0.5 instead of 1e-6) so every residual block contributes materially.
    with torch.no_grad():
        for name, param in hf_model.named_parameters():
            if name.endswith(".gamma"):
                param.fill_(0.5)
    hf_state = hf_model.state_dict()
    assert len(hf_state) == 180

    converted = convert_convnext_to_torchvision(hf_state)
    assert len(converted) == 180
    assert "classifier.0.weight" in converted and "classifier.0.bias" in converted
    assert "classifier.2.weight" not in converted
    # Also accept optional "model." wrapper prefix (Transformers 5.x compatibility).
    prefixed = convert_convnext_to_torchvision({f"model.{k}": v for k, v in hf_state.items()})
    assert set(prefixed) == set(converted)

    ckpt_path = tmp_path / "dinov3_convnext_tiny.pt"
    torch.save(hf_state, ckpt_path)
    gap_model = build_cnn_gru_model(
        "convnext_tiny", 9, use_gru_head=False, convnext_checkpoint=ckpt_path
    ).eval()

    probe = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        hf_pool = hf_model(pixel_values=probe).pooler_output
        tv_emb = gap_model.encode_image(probe)
    assert (hf_pool - tv_emb).abs().max().item() < 1e-6


def test_mixstyle_excludes_negative_domain_and_detaches_before_norm() -> None:
    from ai.cnn_gru_model import _MixStyle

    torch.manual_seed(19)
    ms = _MixStyle(
        p=1.0, alpha=0.15, cross_domain=True, exclude_domain_ids=(4,)
    ).train()

    x_pos0 = torch.randn(1, 8, 4, 4)
    x_pos1 = torch.randn(1, 8, 4, 4) * 1.5 + 0.5
    x_neg = torch.randn(2, 8, 4, 4) * 50.0 + 100.0
    x = torch.cat([x_pos0, x_pos1, x_neg], dim=0)
    dom = torch.tensor([0, 1, 4, 4], dtype=torch.long)

    with torch.no_grad():
        out = ms(x, domain_ids=dom)
    # Excluded negative rows stay bit-for-bit identical.
    assert torch.equal(out[2:], x[2:])
    # Positive rows mix only with each other, never contaminated by +100 OOS shift.
    assert out[:2].abs().max().item() < 20.0
    assert (out[:2] - x[:2]).abs().max().item() > 1e-4

    # Single positive domain + negative must NOT fall back to randperm across OOS.
    dom_single_pos = torch.tensor([0, 0, 4, 4], dtype=torch.long)
    with torch.no_grad():
        out_single = ms(x, domain_ids=dom_single_pos)
    assert torch.equal(out_single, x)

    # Calling with domain_ids=None when cross_domain or exclude_domain_ids is active must fail deterministically
    # even at very low p (before random skip).
    ms_low_p = _MixStyle(p=0.01, alpha=0.15, cross_domain=True, exclude_domain_ids=(4,)).train()
    for _ in range(5):
        with pytest.raises(ValueError, match="domain_ids"):
            ms_low_p(x, domain_ids=None)

    # Detach-before-norm check (Zhou et al.): gradient is pure scaling sig_mix / sig_det.
    x_grad = torch.tensor(
        [
            [[[1.0, 3.0], [5.0, 7.0]]],
            [[[10.0, 14.0], [18.0, 22.0]]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    ms_det = _MixStyle(p=1.0, alpha=0.5, cross_domain=True).train()
    y = ms_det(x_grad, domain_ids=torch.tensor([0, 1], dtype=torch.long))
    # Sum over spatial dims of row 0: if mu/sig are detached before norm, d(sum(y[0]))/d(x[0]) is constant > 0.
    y[0].sum().backward()
    assert x_grad.grad is not None
    grad0 = x_grad.grad[0, 0]
    assert torch.allclose(grad0, grad0[0, 0].expand_as(grad0), atol=1e-6)
    assert grad0[0, 0].item() > 0.5

    # Wiring through build_cnn_gru_model keeps state_dict parameter-free.
    model = build_cnn_gru_model(
        "convnext_tiny",
        9,
        mixstyle=True,
        mixstyle_p=1.0,
        mixstyle_cross_domain=True,
        mixstyle_exclude_domain_ids=(4,),
    )
    assert model.mixstyle is not None and model.mixstyle.exclude_domain_ids == (4,)
    ref = build_cnn_gru_model("convnext_tiny", 9, mixstyle=False)
    assert model.state_dict().keys() == ref.state_dict().keys()


def test_inference_only_convnext_tiny_matches_torchvision_bitwise() -> None:
    import io

    from PIL import Image
    from torchvision import transforms as T

    from ai.cnn_gru_model import IMAGENET_MEAN, IMAGENET_STD, cnn_gru_eval_transform

    tv_model = build_cnn_gru_model("convnext_tiny", 9, inference_only=False).eval()
    pure_model = build_cnn_gru_model("convnext_tiny", 9, inference_only=True).eval()

    tv_sd = tv_model.state_dict()
    pure_sd = pure_model.state_dict()
    assert list(tv_sd.keys()) == list(pure_sd.keys())
    for k in tv_sd:
        assert tv_sd[k].shape == pure_sd[k].shape
        assert tv_sd[k].dtype == pure_sd[k].dtype
    pure_model.load_state_dict(tv_sd, strict=True)

    img = Image.new("RGB", (640, 360), (40, 120, 60))
    exif = img.getexif()
    exif[274] = 6
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95, exif=exif.tobytes())
    buf.seek(0)
    loaded = Image.open(buf)
    loaded.load()

    fast_t = cnn_gru_eval_transform(384, IMAGENET_MEAN, IMAGENET_STD)(loaded)
    from PIL import ImageOps

    with ImageOps.exif_transpose(loaded) as oriented:
        padded = ImageOps.pad(
            oriented.convert("RGB"),
            (384, 384),
            method=Image.Resampling.BICUBIC,
            color=tuple(round(v * 255) for v in IMAGENET_MEAN),
        )
        ref_t = T.Compose(
            [
                T.PILToTensor(),
                T.ConvertImageDtype(torch.float32),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )(padded)
    assert torch.equal(fast_t, ref_t)

    x = fast_t.unsqueeze(0)
    with torch.inference_mode():
        assert torch.equal(tv_model.extract_features(x), pure_model.extract_features(x))
        assert torch.equal(tv_model(x), pure_model(x))

    # inference_only rejects training options.
    for kwargs in (
        {"pretrained_weights": "DEFAULT"},
        {"mixstyle": True},
        {"stochastic_depth_prob": 0.1},
    ):
        with pytest.raises(ValueError, match="inference_only"):
            build_cnn_gru_model("convnext_tiny", 9, inference_only=True, **kwargs)
