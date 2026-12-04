"""Registered MOSS-Image image generation runtime assembled from modular declarations."""

from __future__ import annotations

import os

from modoforge_runtime_common.components import COMPONENTS_DIRNAME
from modoforge_runtime_common.runtime import create_runtime

from modoforge_image_generation_moss_image_runtime.manifest import PROVIDERS, loras_dir
from modoforge_image_generation_moss_image_runtime.param import COMMANDS, PARAMS

RUNTIME = create_runtime(
    name="image-generation-moss-image",
    package=__package__,
    description=(
        "Standalone local MOSS-Image text-to-image runtime (Base and SFT models, "
        "Comfy-Org comfy-kitchen quantized components, layout prompts, managed LoRAs, "
        "optional prompt enhancer)."
    ),
    providers=PROVIDERS,
    params=PARAMS,
    commands=COMMANDS,
)


def configure_runtime_environment() -> None:
    cache_root = RUNTIME.models_root / "_cache"
    cache_env = {
        "XDG_CACHE_HOME": cache_root,
        "HF_HOME": cache_root / "huggingface",
        "HF_HUB_CACHE": cache_root / "huggingface" / "hub",
        "HUGGINGFACE_HUB_CACHE": cache_root / "huggingface" / "hub",
        "TORCH_HOME": cache_root / "torch",
    }
    for key, path in cache_env.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    (RUNTIME.models_root / COMPONENTS_DIRNAME).mkdir(parents=True, exist_ok=True)
    loras_dir(RUNTIME.models_root).mkdir(parents=True, exist_ok=True)


__all__ = ["RUNTIME", "configure_runtime_environment"]
