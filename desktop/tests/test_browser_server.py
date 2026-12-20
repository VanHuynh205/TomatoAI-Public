"""The real smoke label must never accept fixture weights."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from desktop.tests import browser_server
from tests.ai.cnn_gru_bundle import write_cnn_gru_bundle


@pytest.mark.parametrize("mode", ["fixture-bundle", "cnn-gru"])
def test_fixture_bundle_mode_uses_cnn_gru_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    monkeypatch.delenv("TOMATO_E2E_REQUIRE_TRAINED", raising=False)
    if mode == "fixture-bundle":
        monkeypatch.delenv("TOMATO_E2E_MODEL_DIR", raising=False)
    else:
        bundle = write_cnn_gru_bundle(
            tmp_path, artifact_kind="fixture", use_gru_head=False
        )
        monkeypatch.setenv("TOMATO_E2E_MODEL_DIR", str(bundle))
    monkeypatch.setenv(
        "TOMATO_E2E_CARE_PATH",
        str(browser_server.ROOT / "infra/knowledge/care-v1.json"),
    )
    app = browser_server.create_browser_app(
        mode, "test-session", "http://127.0.0.1:8765"
    )
    assert not app.state.runtime.stopping.is_set()
    assert app.state.runtime.predictor.model_version == "cnn-gru-test-v1"


@pytest.mark.parametrize("mode", ["real", "cnn-gru"])
def test_trained_mode_rejects_fixture_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    bundle = write_cnn_gru_bundle(tmp_path, artifact_kind="fixture", use_gru_head=False)
    monkeypatch.setenv("TOMATO_E2E_MODEL_DIR", str(bundle))
    monkeypatch.setenv("TOMATO_E2E_REQUIRE_TRAINED", "1" if mode == "cnn-gru" else "0")
    monkeypatch.setenv("TOMATO_E2E_CARE_PATH", "unused-care.json")
    composition = Mock()
    monkeypatch.setattr(browser_server, "create_desktop_app", composition)
    with pytest.raises(ValueError, match="fixture CNN-GRU bundle forbidden"):
        browser_server.create_browser_app(mode, "test-session", "http://127.0.0.1:8765")
    composition.assert_not_called()
