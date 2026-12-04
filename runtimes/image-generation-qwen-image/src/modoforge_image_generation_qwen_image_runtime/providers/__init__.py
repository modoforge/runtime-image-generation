"""Qwen-Image provider registry."""

from __future__ import annotations

from modoforge_image_generation_qwen_image_runtime.errors import InvalidArgumentError
from modoforge_image_generation_qwen_image_runtime.manifest import PROVIDER
from modoforge_image_generation_qwen_image_runtime.providers.base import (
    QwenImage21Provider,
    QwenImageEngine,
)
from modoforge_image_generation_qwen_image_runtime.providers.request import (
    QwenImageGenerationRequest,
)

_PROVIDER_CLASSES: dict[str, type[QwenImage21Provider]] = {PROVIDER: QwenImage21Provider}


def get_qwen_image_provider(name: str) -> QwenImage21Provider:
    provider_class = _PROVIDER_CLASSES.get(name)
    if provider_class is None:
        raise InvalidArgumentError(
            f"unknown Qwen-Image provider: {name!r}; supported: {sorted(_PROVIDER_CLASSES)}",
            reason="unknown_provider",
        )
    return provider_class()


__all__ = [
    "QwenImage21Provider", "QwenImageEngine", "QwenImageGenerationRequest", "get_qwen_image_provider",
]
