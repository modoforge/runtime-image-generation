"""Validated generation request shared by the engine and the component store."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from modoforge_image_generation_qwen_image_runtime.providers.lora import LoraSelection


@dataclass(frozen=True)
class QwenImageGenerationRequest:
    """One validated generation, independent of the weights that run it."""

    prompt: str
    output: Path
    workflow: str
    canvas: tuple[int, int] | None
    output_resolution: int
    seed: int | None
    references: tuple[Path, ...] = ()
    negative_prompt: str | None = None
    true_cfg_scale: float = 1.0
    cfg_start: float = 0.0
    num_inference_steps: int | None = None
    kv_cache: bool = True
    loras: tuple[LoraSelection, ...] = ()


__all__ = ["QwenImageGenerationRequest"]
