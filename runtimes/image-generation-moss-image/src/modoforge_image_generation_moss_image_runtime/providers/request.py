"""Validated generation request shared by the engine and the component store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from modoforge_image_generation_moss_image_runtime.providers.lora import LoraSelection


@dataclass(frozen=True)
class MossImageGenerationRequest:
    """One validated generation, independent of the weights that run it."""

    prompt: str
    output: Path
    workflow: str
    canvas: tuple[int, int]  # (height, width)
    seed: int | None
    negative_prompt: str = ""
    guidance_scale: float = 3.0
    num_inference_steps: int = 50
    uncond_skip_layers: tuple[int, ...] = (22,)
    slg_layers: tuple[int, ...] = ()
    slg_scale: float = 0.0
    # True when ``prompt`` is a layout JSON object; the enhancer never rewrites those.
    layout: bool = False
    loras: tuple[LoraSelection, ...] = ()


__all__ = ["MossImageGenerationRequest"]
