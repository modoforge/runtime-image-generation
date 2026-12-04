"""Canvas presets and reference-image arithmetic for MiniMax-H3-Image.

The pipeline resizes a request before it runs the model: a canvas below the generation
floor is denoised larger and scaled back, and every reference image is bounded by its short
edge once for the VAE and once for the conditioner. The same arithmetic is kept here so a
request can be sized, and admitted to the device, before anything is loaded.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from modoforge_image_generation_minimax_h3_runtime.errors import InvalidArgumentError
from modoforge_image_generation_minimax_h3_runtime.manifest import (
    ASPECT_RATIOS,
    CANVAS_MULTIPLE,
    DEFAULT_RESOLUTION_TIER,
    MAX_CANVAS_PIXELS,
    MAX_REFERENCE_IMAGES,
    MIN_GENERATION_PIXELS,
    REFERENCE_SHORT_EDGE,
    RESOLUTION_TIERS,
    VISION_SHORT_EDGE,
)

# MiniMax's 16-megapixel sizes as (width, height).
PRESETS_4K = {
    "1:1": (4096, 4096), "4:3": (4736, 3552), "3:4": (3552, 4736), "3:2": (5024, 3360),
    "2:3": (3360, 5024), "16:9": (5472, 3072), "9:16": (3072, 5472), "21:9": (6272, 2688),
    "9:21": (2688, 6272),
}
# The same ratios just above the 4-megapixel generation floor, on the 32-pixel grid.
PRESETS_2K = {
    "1:1": (2048, 2048), "4:3": (2400, 1792), "3:4": (1792, 2400), "3:2": (2528, 1696),
    "2:3": (1696, 2528), "16:9": (2752, 1536), "9:16": (1536, 2752), "21:9": (3136, 1344),
    "9:21": (1344, 3136),
}
PRESETS = {"2K": PRESETS_2K, "4K": PRESETS_4K}
# Area of an edit canvas that follows its first reference image.
TIER_PIXELS = {"2K": 2048 * 2048, "4K": 4096 * 4096}


def preset_canvas(aspect_ratio: str, resolution_tier: str) -> tuple[int, int]:
    """Return ``(height, width)`` for an aspect-ratio preset at a resolution tier."""
    if resolution_tier not in PRESETS:
        raise InvalidArgumentError(
            f"resolution tier must be one of {RESOLUTION_TIERS}; got {resolution_tier!r}",
            reason="resolution_tier_invalid",
        )
    try:
        width, height = PRESETS[resolution_tier][aspect_ratio]
    except KeyError as exc:
        raise InvalidArgumentError(
            f"aspect ratio must be one of {ASPECT_RATIOS}; got {aspect_ratio!r}",
            reason="aspect_ratio_invalid",
        ) from exc
    return height, width


def validate_canvas(height: int | None, width: int | None) -> tuple[int, int] | None:
    if (height is None) != (width is None):
        raise InvalidArgumentError(
            "height and width must be passed together", reason="canvas_incomplete",
        )
    if height is None or width is None:
        return None
    if height <= 0 or width <= 0 or height % CANVAS_MULTIPLE or width % CANVAS_MULTIPLE:
        raise InvalidArgumentError(
            f"height and width must be positive multiples of {CANVAS_MULTIPLE}; got {width}x{height}",
            reason="canvas_invalid",
        )
    if height * width > MAX_CANVAS_PIXELS:
        raise InvalidArgumentError(
            f"an image holds at most {MAX_CANVAS_PIXELS} pixels; got {width}x{height}",
            reason="canvas_too_large",
        )
    return height, width


def resolve_canvas(
    *,
    height: int | None,
    width: int | None,
    aspect_ratio: str | None,
    resolution_tier: str | None,
    has_references: bool,
) -> tuple[tuple[int, int] | None, int]:
    """Resolve ``((height, width) | None, tier pixels)``.

    An explicit size wins; otherwise an aspect-ratio preset at the tier; otherwise text-to-image
    falls back to the square preset while an edit leaves the canvas open: it takes the ratio of
    the first reference image at the tier's area (``reference_canvas``).
    """
    tier = resolution_tier or DEFAULT_RESOLUTION_TIER
    if tier not in PRESETS:
        raise InvalidArgumentError(
            f"resolution tier must be one of {RESOLUTION_TIERS}; got {tier!r}",
            reason="resolution_tier_invalid",
        )
    explicit = validate_canvas(height, width)
    if explicit is not None:
        if aspect_ratio is not None:
            raise InvalidArgumentError(
                "pass either height/width or aspect_ratio, not both", reason="canvas_conflict",
            )
        return explicit, TIER_PIXELS[tier]
    if aspect_ratio is not None:
        return preset_canvas(aspect_ratio, tier), TIER_PIXELS[tier]
    if has_references:
        return None, TIER_PIXELS[tier]
    return preset_canvas("1:1", tier), TIER_PIXELS[tier]


def reference_canvas(width: int, height: int, pixels: int) -> tuple[int, int]:
    """``(height, width)`` of about ``pixels`` in the ratio of a ``width x height`` image, on the canvas grid."""
    scale = math.sqrt(pixels / (width * height))
    return _snap(height * scale), _snap(width * scale)


def generation_canvas(height: int, width: int) -> tuple[int, int]:
    """``(height, width)`` the pipeline denoises for a requested image: at least the generation floor."""
    scale = max(1.0, math.sqrt(MIN_GENERATION_PIXELS / (width * height)))
    return _snap(height * scale), _snap(width * scale)


def bounded_size(width: int, height: int, short_edge: tuple[int, int]) -> tuple[int, int]:
    """``(width, height)`` the pipeline resizes a reference to: its short edge moved into ``short_edge`` bounds."""
    low, high = short_edge
    edge = min(width, height)
    if low <= edge <= high:
        return width, height
    scale = (low if edge < low else high) / edge
    return _snap(width * scale), _snap(height * scale)


def request_pixels(
    canvas: tuple[int, int], reference_sizes: Sequence[tuple[int, int]],
) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Pixels one request puts through the model: the denoised canvas, then each reference for the VAE and the conditioner.

    ``canvas`` is ``(height, width)``; ``reference_sizes`` are the ``(width, height)`` of the reference files.
    """
    height, width = generation_canvas(*canvas)
    kept = [bounded_size(*size, REFERENCE_SHORT_EDGE) for size in reference_sizes]
    seen = [bounded_size(*size, VISION_SHORT_EDGE) for size in reference_sizes]
    return (
        height * width,
        tuple(reference_width * reference_height for reference_width, reference_height in kept),
        tuple(vision_width * vision_height for vision_width, vision_height in seen),
    )


def validate_references(references: tuple[Path, ...]) -> None:
    if len(references) > MAX_REFERENCE_IMAGES:
        raise InvalidArgumentError(
            f"at most {MAX_REFERENCE_IMAGES} reference images; got {len(references)}",
            reason="reference_limit",
        )


def _snap(value: float) -> int:
    return max(CANVAS_MULTIPLE, round(value / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)


__all__ = [
    "PRESETS", "PRESETS_2K", "PRESETS_4K", "TIER_PIXELS", "bounded_size", "generation_canvas", "preset_canvas",
    "reference_canvas", "request_pixels", "resolve_canvas", "validate_canvas", "validate_references",
]
