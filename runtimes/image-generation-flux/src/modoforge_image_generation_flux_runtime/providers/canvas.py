"""Canvas presets and reference-image rules shared by both FLUX providers."""

from __future__ import annotations

from pathlib import Path

from modoforge_image_generation_flux_runtime.errors import InvalidArgumentError
from modoforge_image_generation_flux_runtime.manifest import (
    ASPECT_RATIOS,
    CANVAS_MULTIPLE,
    DEFAULT_RESOLUTION_TIER,
    MAX_REFERENCE_IMAGES,
    RESOLUTION_TIERS,
)

# (width, height) on the 16-pixel grid; 1K is the native 1024-side scale of both families.
PRESETS_1K = {
    "1:1": (1024, 1024), "4:3": (1152, 864), "3:4": (864, 1152), "3:2": (1248, 832),
    "2:3": (832, 1248), "16:9": (1360, 768), "9:16": (768, 1360),
}
PRESETS_2K = {ratio: (width * 2, height * 2) for ratio, (width, height) in PRESETS_1K.items()}
PRESETS = {"1K": PRESETS_1K, "2K": PRESETS_2K}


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
) -> tuple[int, int] | None:
    """Resolve the output canvas or ``None`` when the pipeline should derive it from the references.

    An explicit size wins; otherwise an aspect-ratio preset at the tier; otherwise text-to-image
    falls back to the square preset while edits keep the (first) reference image's size.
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
        return explicit
    if aspect_ratio is not None:
        return preset_canvas(aspect_ratio, tier)
    if has_references:
        return None
    return preset_canvas("1:1", tier)


def validate_references(references: tuple[Path, ...]) -> None:
    if len(references) > MAX_REFERENCE_IMAGES:
        raise InvalidArgumentError(
            f"at most {MAX_REFERENCE_IMAGES} reference images; got {len(references)}",
            reason="reference_limit",
        )
    for path in references:
        if not str(path):
            raise InvalidArgumentError("reference image path must not be empty", reason="reference_invalid")


__all__ = ["PRESETS", "PRESETS_1K", "PRESETS_2K", "preset_canvas", "resolve_canvas", "validate_canvas", "validate_references"]
