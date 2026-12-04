"""Validated generation request shared by the engines and the component stores."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modoforge_image_generation_flux_runtime.providers.lora import LoraSelection


@dataclass(frozen=True)
class FluxGenerationRequest:
    """One validated generation, independent of the model that runs it."""

    prompt: str
    output: Path
    workflow: str
    canvas: tuple[int, int] | None
    seed: int | None
    num_inference_steps: int
    guidance_scale: float | None
    references: tuple[Path, ...] = ()
    negative_prompt: str | None = None
    boxes: tuple[dict[str, Any], ...] = ()
    loras: tuple[LoraSelection, ...] = ()


__all__ = ["FluxGenerationRequest"]
