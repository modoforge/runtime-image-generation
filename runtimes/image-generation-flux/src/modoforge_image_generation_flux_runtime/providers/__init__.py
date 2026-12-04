"""FLUX provider registry."""

from __future__ import annotations

from modoforge_image_generation_flux_runtime.errors import InvalidArgumentError
from modoforge_image_generation_flux_runtime.manifest import PROVIDER
from modoforge_image_generation_flux_runtime.providers.base import (
    FluxEngine,
    FluxProvider,
)
from modoforge_image_generation_flux_runtime.providers.request import (
    FluxGenerationRequest,
)

_PROVIDER_CLASSES: dict[str, type[FluxProvider]] = {PROVIDER: FluxProvider}


def get_flux_provider(name: str) -> FluxProvider:
    provider_class = _PROVIDER_CLASSES.get(name)
    if provider_class is None:
        raise InvalidArgumentError(
            f"unknown FLUX provider: {name!r}; supported: {sorted(_PROVIDER_CLASSES)}",
            reason="unknown_provider",
        )
    return provider_class()


__all__ = ["FluxEngine", "FluxGenerationRequest", "FluxProvider", "get_flux_provider"]
