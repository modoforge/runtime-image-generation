"""MOSS-Image layout prompts: compile a pixel draft or validate a compiled layout.

Two JSON shapes are accepted. A *draft* (the schema of the official prompt-enhancer skill)
carries ``width``/``height`` and ``[x_min, y_min, x_max, y_max]`` pixel boxes from the
canvas top-left (``bbox_coord_space: abs``, ``bbox_format: xyxy``); compiling it yields the
model prompt and pins the canvas to its dimensions. A *compiled* layout is what the model
consumes: ``summary`` + flat ``items`` with ``[y_min, x_min, y_max, x_max]`` boxes relative
to the canvas centre (``abs_centralized`` / ``yxyx``) and no canvas metadata.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modoforge_image_generation_moss_image_runtime.errors import InvalidArgumentError
from modoforge_image_generation_moss_image_runtime.manifest import CANVAS_MULTIPLE

DRAFT_FIELDS = frozenset({"width", "height", "bbox_coord_space", "bbox_format", "summary", "items"})
COMPILED_FIELDS = frozenset({"bbox_coord_space", "bbox_format", "summary", "items"})
SUMMARY_FIELDS = frozenset({"caption", "meta", "canvas", "palette"})
ITEM_FIELDS = frozenset({"label", "caption", "bbox", "text", "tags", "palette"})
LABELS = ("object", "character", "text")
CANVAS_KINDS = ("single", "multi_panel", "collage")
DRAFT_SPACE, DRAFT_FORMAT = "abs", "xyxy"
COMPILED_SPACE, COMPILED_FORMAT = "abs_centralized", "yxyx"


@dataclass(frozen=True)
class LayoutPrompt:
    """A model-ready layout prompt and, for drafts, the canvas it was authored for."""

    prompt: str
    canvas: tuple[int, int] | None  # (height, width)
    item_count: int


def _fail(message: str) -> InvalidArgumentError:
    return InvalidArgumentError(message, reason="layout_invalid")


def _object(value: Any, allowed: frozenset[str], required: frozenset[str], location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _fail(f"{location} must be a JSON object")
    unknown = sorted(set(value) - allowed)
    missing = sorted(required - set(value))
    if unknown:
        raise _fail(f"{location}: unknown fields {unknown}")
    if missing:
        raise _fail(f"{location}: missing fields {missing}")
    return value


def _text(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _fail(f"{location} must be non-empty text")
    return value


def _strings(value: Any, location: str) -> None:
    if not isinstance(value, list):
        raise _fail(f"{location} must be an array of strings")
    for index, item in enumerate(value):
        _text(item, f"{location}[{index}]")


def _numbers(value: Any, location: str) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise _fail(f"{location} must hold four numbers")
    if not all(type(item) in (int, float) and math.isfinite(item) for item in value):
        raise _fail(f"{location} must hold four finite numbers")
    return tuple(float(item) for item in value)  # type: ignore[return-value]


def _validate_summary(summary: Any) -> None:
    payload = _object(summary, SUMMARY_FIELDS, frozenset({"caption"}), "summary")
    _text(payload["caption"], "summary.caption")
    if "canvas" in payload and payload["canvas"] not in CANVAS_KINDS:
        raise _fail(f"summary.canvas must be one of {list(CANVAS_KINDS)}")
    for key in ("meta", "palette"):
        if key in payload:
            _strings(payload[key], f"summary.{key}")


def _validate_item(item: Any, location: str) -> Mapping[str, Any]:
    payload = _object(item, ITEM_FIELDS, frozenset({"label", "caption", "bbox"}), location)
    if payload["label"] not in LABELS:
        raise _fail(f"{location}.label must be one of {list(LABELS)}")
    _text(payload["caption"], f"{location}.caption")
    if payload["label"] == "text" and "text" not in payload:
        raise _fail(f"{location}: text items require literal text")
    if "text" in payload:
        _text(payload["text"], f"{location}.text")
    for key in ("tags", "palette"):
        if key in payload:
            _strings(payload[key], f"{location}.{key}")
    return payload


def _centred_box(box: Any, width: int, height: int, location: str) -> list[int]:
    x1, y1, x2, y2 = _numbers(box, location)
    if not (x1 < x2 and y1 < y2):
        raise _fail(f"{location} must have positive width and height")
    if not (0 <= x1 and x2 <= width and 0 <= y1 and y2 <= height):
        raise _fail(f"{location} exceeds the {width}x{height} canvas")
    # Enclose fractional edges in whole pixels before moving the origin to the centre.
    result = [
        math.floor(round(y1, 9)) - height // 2,
        math.floor(round(x1, 9)) - width // 2,
        math.ceil(round(y2, 9)) - height // 2,
        math.ceil(round(x2, 9)) - width // 2,
    ]
    if not (result[0] < result[2] and result[1] < result[3]):
        raise _fail(f"{location} is too small at pixel precision")
    return result


def _dimension(value: Any, name: str) -> int:
    if type(value) is not int or value <= 0 or value % CANVAS_MULTIPLE:
        raise _fail(f"{name} must be a positive integer multiple of {CANVAS_MULTIPLE}")
    return value


def compile_layout_draft(draft: Mapping[str, Any]) -> LayoutPrompt:
    """Turn an absolute-pixel draft into the compact centred layout the model consumes."""
    payload = _object(draft, DRAFT_FIELDS, DRAFT_FIELDS, "layout draft")
    width, height = _dimension(payload["width"], "width"), _dimension(payload["height"], "height")
    if payload["bbox_coord_space"] != DRAFT_SPACE or payload["bbox_format"] != DRAFT_FORMAT:
        raise _fail(f"layout draft must declare bbox_coord_space {DRAFT_SPACE!r} and bbox_format {DRAFT_FORMAT!r}")
    _validate_summary(payload["summary"])
    items = payload["items"]
    if not isinstance(items, list) or not items:
        raise _fail("items must be a non-empty array")
    compiled_items = []
    for index, item in enumerate(items):
        location = f"items[{index}]"
        validated = _validate_item(item, location)
        compiled_items.append({
            key: _centred_box(value, width, height, f"{location}.bbox") if key == "bbox" else value
            for key, value in validated.items()
        })
    result = {
        "summary": payload["summary"], "items": compiled_items,
        "bbox_coord_space": COMPILED_SPACE, "bbox_format": COMPILED_FORMAT,
    }
    prompt = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return LayoutPrompt(prompt=prompt, canvas=(height, width), item_count=len(compiled_items))


def validate_compiled_layout(layout: Mapping[str, Any]) -> LayoutPrompt:
    """Check a model-ready layout and re-serialise it compactly."""
    payload = _object(layout, COMPILED_FIELDS, COMPILED_FIELDS, "layout")
    if payload["bbox_coord_space"] != COMPILED_SPACE or payload["bbox_format"] != COMPILED_FORMAT:
        raise _fail(f"compiled layout must declare bbox_coord_space {COMPILED_SPACE!r} and bbox_format {COMPILED_FORMAT!r}")
    _validate_summary(payload["summary"])
    items = payload["items"]
    if not isinstance(items, list) or not items:
        raise _fail("items must be a non-empty array")
    for index, item in enumerate(items):
        location = f"items[{index}]"
        validated = _validate_item(item, location)
        y1, x1, y2, x2 = _numbers(validated["bbox"], f"{location}.bbox")
        if not (y1 < y2 and x1 < x2):
            raise _fail(f"{location}.bbox must be [y_min, x_min, y_max, x_max] with positive extent")
    prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return LayoutPrompt(prompt=prompt, canvas=None, item_count=len(items))


def layout_prompt(payload: Mapping[str, Any]) -> LayoutPrompt:
    """Dispatch on the JSON shape: drafts carry canvas dimensions, compiled layouts do not."""
    if "width" in payload or "height" in payload or payload.get("bbox_coord_space") == DRAFT_SPACE:
        return compile_layout_draft(payload)
    return validate_compiled_layout(payload)


def load_layout_file(path: Path) -> LayoutPrompt:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise InvalidArgumentError(f"cannot read layout file {path}: {exc}", reason="layout_unreadable") from exc
    except ValueError as exc:
        raise _fail(f"layout file {path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise _fail(f"layout file {path} must contain a JSON object")
    return layout_prompt(payload)


def parse_layout_prompt(prompt: str) -> LayoutPrompt | None:
    """Return the validated layout when ``prompt`` is a layout JSON object, else ``None``."""
    stripped = prompt.strip()
    if not stripped.startswith("{"):
        return None
    try:
        payload = json.loads(stripped)
    except ValueError:
        return None
    if not isinstance(payload, Mapping) or "items" not in payload:
        return None
    return layout_prompt(payload)


__all__ = [
    "COMPILED_FORMAT", "COMPILED_SPACE", "DRAFT_FORMAT", "DRAFT_SPACE", "LayoutPrompt",
    "compile_layout_draft", "layout_prompt", "load_layout_file", "parse_layout_prompt",
    "validate_compiled_layout",
]
