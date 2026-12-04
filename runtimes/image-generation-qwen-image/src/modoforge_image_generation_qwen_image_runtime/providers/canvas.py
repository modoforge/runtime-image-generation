"""Canvas presets and reference-image arithmetic for Qwen-Image 2.1."""

from __future__ import annotations

from pathlib import Path

from modoforge_image_generation_qwen_image_runtime.errors import InvalidArgumentError
from modoforge_image_generation_qwen_image_runtime.manifest import (
    ASPECT_RATIOS,
    CANVAS_MULTIPLE,
    DEFAULT_RESOLUTION_TIER,
    MAX_REFERENCE_IMAGES,
    RESOLUTION_TIERS,
)

# Official Qwen-Image 2.1 presets as (width, height); the 2K tier is the native grid.
PRESETS_2K = {
    "1:1": (2048, 2048), "4:3": (2400, 1792), "3:4": (1792, 2400), "3:2": (2528, 1696),
    "2:3": (1696, 2528), "16:9": (2752, 1536), "9:16": (1536, 2752),
}
# Half the native presets rounded to the 32-pixel grid.
PRESETS_1K = {
    "1:1": (1024, 1024), "4:3": (1216, 896), "3:4": (896, 1216), "3:2": (1280, 864),
    "2:3": (864, 1280), "16:9": (1376, 768), "9:16": (768, 1376),
}
PRESETS = {"1K": PRESETS_1K, "2K": PRESETS_2K}
# Side length the pipeline uses to derive an edit canvas from the condition images.
OUTPUT_RESOLUTION = {"1K": 1024, "2K": 2048}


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
    return height, width


def resolve_canvas(
    *,
    height: int | None,
    width: int | None,
    aspect_ratio: str | None,
    resolution_tier: str | None,
    has_references: bool,
) -> tuple[tuple[int, int] | None, int]:
    """Resolve ``((height, width) | None, output_resolution)``.

    An explicit size wins; otherwise an aspect-ratio preset at the tier; otherwise text-to-image
    falls back to the square preset while edits leave the canvas to the pipeline, which derives
    it from the last condition image at ``output_resolution``.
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
        return explicit, OUTPUT_RESOLUTION[tier]
    if aspect_ratio is not None:
        return preset_canvas(aspect_ratio, tier), OUTPUT_RESOLUTION[tier]
    if has_references:
        return None, OUTPUT_RESOLUTION[tier]
    return preset_canvas("1:1", tier), OUTPUT_RESOLUTION[tier]


def validate_references(references: tuple[Path, ...]) -> None:
    if len(references) > MAX_REFERENCE_IMAGES:
        raise InvalidArgumentError(
            f"at most {MAX_REFERENCE_IMAGES} condition images; got {len(references)}",
            reason="reference_limit",
        )
    for path in references:
        if not str(path):
            raise InvalidArgumentError("condition image path must not be empty", reason="reference_invalid")


__all__ = [
    "OUTPUT_RESOLUTION", "PRESETS", "PRESETS_1K", "PRESETS_2K", "preset_canvas", "resolve_canvas",
    "validate_canvas", "validate_references",
]
