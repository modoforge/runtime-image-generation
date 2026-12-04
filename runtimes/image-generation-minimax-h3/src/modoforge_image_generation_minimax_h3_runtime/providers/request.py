"""Validated generation request shared by the engine and the component store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from modoforge_image_generation_minimax_h3_runtime.providers.lora import LoraSelection


@dataclass(frozen=True)
class H3ImageGenerationRequest:
    """One validated generation, independent of the weights that run it.

    ``canvas`` is ``(height, width)``; an edit without one takes the ratio of its first
    reference image at ``canvas_pixels``.
    """

    prompt: str
    output: Path
    canvas: tuple[int, int] | None
    canvas_pixels: int
    seed: int | None
    references: tuple[Path, ...] = ()
    loras: tuple[LoraSelection, ...] = ()


__all__ = ["H3ImageGenerationRequest"]
