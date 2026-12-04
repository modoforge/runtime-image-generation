"""Canvas presets and validation for MOSS-Image (16-pixel grid, 0.25-4 megapixel range)."""

from __future__ import annotations

import math

from modoforge_image_generation_moss_image_runtime.errors import InvalidArgumentError
from modoforge_image_generation_moss_image_runtime.manifest import (
    ASPECT_RATIOS,
    CANVAS_MULTIPLE,
    DEFAULT_RESOLUTION_TIER,
    MAX_CANVAS_PIXELS,
    MIN_CANVAS_PIXELS,
    RESOLUTION_TIERS,
)

# Pixel budget per tier; the user guide recommends 1M, 1.5M or 2M total pixels.
TIER_PIXELS = {"1M": 1024 * 1024, "1.5M": 1536 * 1024, "2M": 2048 * 1024}


def _ratio(aspect_ratio: str) -> float:
    try:
        width, height = (int(part) for part in aspect_ratio.split(":"))
    except ValueError as exc:
        raise InvalidArgumentError(
            f"aspect ratio must be one of {ASPECT_RATIOS}; got {aspect_ratio!r}", reason="aspect_ratio_invalid",
        ) from exc
    return width / height


def _snap(value: float) -> int:
    return max(CANVAS_MULTIPLE, int(round(value / CANVAS_MULTIPLE)) * CANVAS_MULTIPLE)


def preset_canvas(aspect_ratio: str, resolution_tier: str) -> tuple[int, int]:
    """Return ``(height, width)`` on the 16-pixel grid closest to the tier's pixel budget."""
    if resolution_tier not in TIER_PIXELS:
        raise InvalidArgumentError(
            f"resolution tier must be one of {RESOLUTION_TIERS}; got {resolution_tier!r}",
            reason="resolution_tier_invalid",
        )
    if aspect_ratio not in ASPECT_RATIOS:
        raise InvalidArgumentError(
            f"aspect ratio must be one of {ASPECT_RATIOS}; got {aspect_ratio!r}", reason="aspect_ratio_invalid",
        )
    ratio = _ratio(aspect_ratio)
    pixels = TIER_PIXELS[resolution_tier]
    width = _snap(math.sqrt(pixels * ratio))
    height = _snap(width / ratio)
    return height, width


def validate_canvas(height: int | None, width: int | None) -> tuple[int, int] | None:
    if (height is None) != (width is None):
        raise InvalidArgumentError("height and width must be passed together", reason="canvas_incomplete")
    if height is None or width is None:
        return None
    if height <= 0 or width <= 0 or height % CANVAS_MULTIPLE or width % CANVAS_MULTIPLE:
        raise InvalidArgumentError(
            f"height and width must be positive multiples of {CANVAS_MULTIPLE}; got {width}x{height}",
            reason="canvas_invalid",
        )
    pixels = height * width
    if not MIN_CANVAS_PIXELS <= pixels <= MAX_CANVAS_PIXELS:
        raise InvalidArgumentError(
            f"canvas must hold between {MIN_CANVAS_PIXELS} and {MAX_CANVAS_PIXELS} pixels; got {width}x{height}",
            reason="canvas_out_of_range",
        )
    return height, width


def resolve_canvas(
    *,
    height: int | None,
    width: int | None,
    aspect_ratio: str | None,
    resolution_tier: str | None,
) -> tuple[int, int]:
    """An explicit size wins; otherwise the aspect-ratio preset at the tier; otherwise a 1:1 preset."""
    tier = resolution_tier or DEFAULT_RESOLUTION_TIER
    if tier not in TIER_PIXELS:
        raise InvalidArgumentError(
            f"resolution tier must be one of {RESOLUTION_TIERS}; got {tier!r}", reason="resolution_tier_invalid",
        )
    explicit = validate_canvas(height, width)
    if explicit is not None:
        if aspect_ratio is not None:
            raise InvalidArgumentError("pass either height/width or aspect_ratio, not both", reason="canvas_conflict")
        return explicit
    return preset_canvas(aspect_ratio or "1:1", tier)


__all__ = ["TIER_PIXELS", "preset_canvas", "resolve_canvas", "validate_canvas"]
