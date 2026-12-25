"""Tests for Slice 0 bundled/staged data loaders and asset semantics."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from meringue.data import load_bundled_dataset, load_staged_dataset


def test_bundled_datasets_load_python_native_semantics() -> None:
    purkinje = load_bundled_dataset("purkinje")
    assert isinstance(purkinje, dict)
    assert all(isinstance(value, pd.DataFrame) for value in purkinje.values())
    reduced = load_bundled_dataset("reduced_datasets")
    assert set(reduced) == {"mOB", "BCL", "drosophila", "mouseCoronal", "mPOA"}
    for dataset in reduced.values():
        assert dataset["expression"].shape == (10, 20)


def test_schema_edge_cases_preserve_na_and_unused_levels() -> None:
    edge = load_bundled_dataset("schema_edge_cases")
    serialized = repr(edge)
    assert "NA" in serialized
    categoricals = [value for value in edge.values() if isinstance(value, pd.Series) and isinstance(value.dtype, pd.CategoricalDtype)]
    assert categoricals
    assert any(len(value.cat.categories) > value.nunique() for value in categoricals)


def test_staged_remote_asset_resolution() -> None:
    dataset = load_staged_dataset("pattern_drosophila")
    assert dataset["distM"].shape == (8, 8)
    assert dataset["hclust"]["labels"].tolist() == dataset["distM"].index.tolist()
    assert dataset["distM"].index.tolist() == dataset["inputs"]["scc"].index.tolist()


@pytest.mark.parametrize("name", ["../purkinje", "purkinje.zip", "", "/tmp/purkinje"])
def test_loader_rejects_paths(name: str) -> None:
    with pytest.raises(ValueError):
        load_bundled_dataset(name)


def test_test_fixture_matches_bundled_reduced_data() -> None:
    fixture = load_bundled_dataset("test_fixtures")
    assert isinstance(fixture, dict)
    assert fixture
    reduced = load_bundled_dataset("reduced_datasets")
    for dataset in reduced.values():
        assert np.isfinite(dataset["expression"].to_numpy(dtype=float)).all()


def test_staged_manifest_checksums() -> None:
    """Maintainer check: the local staging directory matches its manifest."""
    from meringue._download import _PKG_ROOT
    import json
    manifest_path = _PKG_ROOT.parent / "MERINGUE_data" / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("no local MERINGUE_data/ staging directory (maintainer-only check)")
    manifest = json.loads(manifest_path.read_text())
    assets = manifest["files"]
    for entry in assets:
        path = _PKG_ROOT.parent / "MERINGUE_data" / entry["filename"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]


class _FakeResponse:
    """Minimal ``urlopen`` result that can drop the connection part-way."""

    def __init__(self, payload: bytes, drop: bool) -> None:
        self.headers = {"Content-Length": str(len(payload))}
        self._chunks = [payload[: len(payload) // 2]] if drop else [payload]
        self._drop = drop

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self, _size: int = -1) -> bytes:
        if self._chunks:
            return self._chunks.pop(0)
        if self._drop:
            raise ConnectionResetError("simulated network drop")
        return b""


def test_failed_download_never_becomes_a_cache_hit(tmp_path, monkeypatch) -> None:
    from meringue import _download

    good = b"payload" * 100
    monkeypatch.setattr(_download.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setitem(
        _download.REGISTRY,
        "unit-test.zip",
        {"url": "https://example.invalid/unit-test.zip", "sha256": hashlib.sha256(good).hexdigest()},
    )
    cache = tmp_path / ".cache" / _download.CACHE_DIR_NAME

    def respond(payload: bytes, drop: bool = False) -> None:
        monkeypatch.setattr(_download.urllib.request, "urlopen", lambda url: _FakeResponse(payload, drop))

    respond(good, drop=True)
    with pytest.raises(ConnectionResetError):
        _download.resolve_data_path("unit-test.zip")
    assert list(cache.iterdir()) == []

    respond(b"corrupt")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch for unit-test.zip"):
        _download.resolve_data_path("unit-test.zip")
    assert list(cache.iterdir()) == []

    respond(good)
    assert _download.resolve_data_path("unit-test.zip").read_bytes() == good
    assert [path.name for path in cache.iterdir()] == ["unit-test.zip"]
