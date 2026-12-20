"""A candidate must carry the local resources required by its runtime."""

from pathlib import Path

import pytest

from desktop import release
from desktop.tests.test_package import release_dir as release_dir  # noqa: PLC0414


def test_manifest_rejects_external_base(release_dir: Path) -> None:
    index = release_dir / "_internal/frontend/index.html"
    index.write_text(
        '<base href="https://example.invalid/"><script src="/assets/app.js"></script>',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="frontend.*base"):
        release.build_manifest(release_dir)


@pytest.mark.parametrize("dependency", ["safetensors", "numpy"])
def test_manifest_requires_bundled_cnn_gru_runtime(
    release_dir: Path, dependency: str
) -> None:
    internal = release_dir / "_internal"
    metadata = next(internal.glob(f"{dependency}-*.dist-info/METADATA"))
    metadata.unlink()
    # An empty dist-info directory is rejected before checking the dependency set.
    with pytest.raises(ValueError, match="invalid or duplicate bundled dependency metadata"):
        release.build_manifest(release_dir)
