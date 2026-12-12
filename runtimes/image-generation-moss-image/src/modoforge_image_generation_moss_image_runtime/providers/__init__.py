"""MOSS-Image provider registry."""

from __future__ import annotations

from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_image_generation_moss_image_runtime.manifest import PROVIDER
from modoforge_image_generation_moss_image_runtime.providers.provider import (
    MossImageEngine,
    MossImageProvider,
)
from modoforge_image_generation_moss_image_runtime.providers.request import (
    MossImageGenerationRequest,
)

_PROVIDER_CLASSES: dict[str, type[MossImageProvider]] = {PROVIDER: MossImageProvider}


def get_moss_image_provider(name: str) -> MossImageProvider:
    provider_class = _PROVIDER_CLASSES.get(name)
    if provider_class is None:
        raise InvalidArgumentError(
            f"unknown provider {name!r}; supported: {sorted(_PROVIDER_CLASSES)}",
            reason="unknown_provider",
        )
    return provider_class()


__all__ = ["MossImageEngine", "MossImageGenerationRequest", "MossImageProvider", "get_moss_image_provider"]
