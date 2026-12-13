"""Shared pytest fixtures for modoforge-image-generation-minimax-h3-runtime."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from modoforge_image_generation_minimax_h3_runtime import manifest
from modoforge_image_generation_minimax_h3_runtime.runtime import RUNTIME

_ISOLATED_PREFIXES = ("MODOFORGE_", "HF_", "TORCH_")
_ISOLATED_KEYS = frozenset({
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_CACHE",
    "MODELSCOPE_CACHE",
    "XDG_CACHE_HOME",
})


def _is_isolated_env(key: str) -> bool:
    return key.startswith(_ISOLATED_PREFIXES) or key in _ISOLATED_KEYS


@pytest.fixture(autouse=True)
def _isolate_runtime_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    for key in list(os.environ):
        if _is_isolated_env(key):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MODOFORGE_HOME", str(tmp_path / ".modoforge"))
    try:
        yield
    finally:
        for key in list(os.environ):
            if _is_isolated_env(key):
                os.environ.pop(key, None)


@pytest.fixture
def models_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point ``RUNTIME.models_root`` at a temporary models directory for one test."""
    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path))
    return RUNTIME.models_root


def _materialize_component(root: Path, component_id: str) -> None:
    catalog = manifest.component_catalog(root)
    directory = catalog.directory(component_id)
    directory.mkdir(parents=True, exist_ok=True)
    for name in catalog.files(component_id):
        (directory / name).write_bytes(b"x")


@pytest.fixture
def materialize_component() -> Callable[[Path, str], None]:
    return _materialize_component


@pytest.fixture
def materialize_model_components() -> Callable[..., dict[str, str]]:
    def _materialize(
        root: Path, model_id: str = manifest.DEFAULT_MODEL, **component_options: str,
    ) -> dict[str, str]:
        catalog = manifest.component_catalog(root)
        components = catalog.select(model_id, component_options)[1]
        for component_id in components.values():
            _materialize_component(root, component_id)
        return components

    return _materialize


@pytest.fixture
def wait_generation() -> Callable[[TestClient, str, dict[str, str]], dict]:
    def _wait(client: TestClient, generation_id: str, headers: dict[str, str]) -> dict:
        payload: dict = {}
        for _ in range(200):
            response = client.get(f"/v1/image/generations/{generation_id}", headers=headers)
            assert response.status_code == 200, response.text
            payload = response.json()
            if payload.get("status") in {"completed", "failed"}:
                return payload
            time.sleep(0.01)
        raise AssertionError(f"generation {generation_id!r} did not finish in time: {payload!r}")

    return _wait
