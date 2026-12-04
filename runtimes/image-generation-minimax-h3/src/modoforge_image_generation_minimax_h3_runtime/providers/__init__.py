"""MiniMax-H3-Image provider registry."""

from __future__ import annotations

from modoforge_image_generation_minimax_h3_runtime.errors import InvalidArgumentError
from modoforge_image_generation_minimax_h3_runtime.manifest import PROVIDER
from modoforge_image_generation_minimax_h3_runtime.providers.base import (
    H3ImageEngine,
    MiniMaxH3ImageProvider,
)
from modoforge_image_generation_minimax_h3_runtime.providers.request import (
    H3ImageGenerationRequest,
)

_PROVIDER_CLASSES: dict[str, type[MiniMaxH3ImageProvider]] = {PROVIDER: MiniMaxH3ImageProvider}


def get_h3_image_provider(name: str) -> MiniMaxH3ImageProvider:
    provider_class = _PROVIDER_CLASSES.get(name)
    if provider_class is None:
        raise InvalidArgumentError(
            f"unknown MiniMax-H3-Image provider: {name!r}; supported: {sorted(_PROVIDER_CLASSES)}",
            reason="unknown_provider",
        )
    return provider_class()


__all__ = [
    "H3ImageEngine", "H3ImageGenerationRequest", "MiniMaxH3ImageProvider", "get_h3_image_provider",
]
