"""FLUX 3 Image Klein layout boxes: parsing and validation of the ``boxes`` input.

Each box is a mapping with ``id`` and ``desc``; a text-to-image box carries ``bbox``, an
edit box carries ``from`` (``"target"`` or ``"ref_image_N"``) with ``src_bbox`` /
``tgt_bbox``. Boxes are ``[top, left, bottom, right]`` in 0-1 with the origin top-left,
as the diffusers pipeline expects (it rescales them to the model's 0-1000 grid).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from modoforge_image_generation_flux_runtime.errors import InvalidArgumentError
from modoforge_image_generation_flux_runtime.manifest import MAX_BOXES

_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_FROM_PATTERN = re.compile(r"^(target|ref_image_\d+)$")
_BOX_KEYS = {"id", "desc", "bbox", "from", "src_bbox", "tgt_bbox"}


def parse_boxes(values: Sequence[Any] | None, *, reference_count: int) -> tuple[dict[str, Any], ...]:
    """Normalize CLI JSON strings or request mappings into validated box dicts."""
    if not values:
        return ()
    if len(values) > MAX_BOXES:
        raise InvalidArgumentError(f"at most {MAX_BOXES} layout boxes; got {len(values)}", reason="boxes_limit")
    boxes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in values:
        box = _normalize_box(value, reference_count=reference_count)
        if box["id"] in seen:
            raise InvalidArgumentError(f"duplicate box id {box['id']!r}", reason="boxes_invalid")
        seen.add(box["id"])
        boxes.append(box)
    kinds = {"edit" if "from" in box else "layout" for box in boxes}
    if len(kinds) > 1:
        raise InvalidArgumentError(
            "boxes must all be layout boxes (bbox) or all be edit boxes (from/src_bbox/tgt_bbox)",
            reason="boxes_invalid",
        )
    return tuple(boxes)


def _normalize_box(value: Any, *, reference_count: int) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise InvalidArgumentError(f"box is not valid JSON: {value!r}", reason="boxes_invalid") from exc
    if not isinstance(value, Mapping):
        raise InvalidArgumentError("each box must be a JSON object", reason="boxes_invalid")
    unknown = sorted(set(value) - _BOX_KEYS)
    if unknown:
        raise InvalidArgumentError(f"box has unknown keys {unknown}", reason="boxes_invalid")
    box_id = value.get("id")
    desc = value.get("desc")
    if not isinstance(box_id, str) or not _ID_PATTERN.match(box_id):
        raise InvalidArgumentError(
            f"box id must be an identifier (letters, digits, underscores); got {box_id!r}", reason="boxes_invalid",
        )
    if not isinstance(desc, str) or not desc.strip():
        raise InvalidArgumentError(f"box {box_id!r} needs a non-empty desc", reason="boxes_invalid")
    box: dict[str, Any] = {"id": box_id, "desc": desc.strip()}
    if "from" in value:
        origin = value["from"]
        if not isinstance(origin, str) or not _FROM_PATTERN.match(origin):
            raise InvalidArgumentError(
                f"box {box_id!r} from must be 'target' or 'ref_image_N'; got {origin!r}", reason="boxes_invalid",
            )
        if origin != "target":
            index = int(origin.rsplit("_", 1)[1])
            if index >= reference_count:
                raise InvalidArgumentError(
                    f"box {box_id!r} refers to {origin} but only {reference_count} reference image(s) were given",
                    reason="boxes_invalid",
                )
        if "bbox" in value:
            raise InvalidArgumentError(f"edit box {box_id!r} uses src_bbox/tgt_bbox, not bbox", reason="boxes_invalid")
        src = value.get("src_bbox")
        tgt = value.get("tgt_bbox")
        if origin == "target" and src is not None:
            raise InvalidArgumentError(f"box {box_id!r} from target cannot have src_bbox", reason="boxes_invalid")
        if origin != "target" and src is None:
            raise InvalidArgumentError(f"box {box_id!r} from {origin} needs src_bbox", reason="boxes_invalid")
        if src is None and tgt is None:
            raise InvalidArgumentError(f"box {box_id!r} needs a tgt_bbox", reason="boxes_invalid")
        box["from"] = origin
        box["src_bbox"] = _validate_bbox(src, box_id) if src is not None else None
        box["tgt_bbox"] = _validate_bbox(tgt, box_id) if tgt is not None else None
        return box
    if "src_bbox" in value or "tgt_bbox" in value:
        raise InvalidArgumentError(f"box {box_id!r} needs from when using src_bbox/tgt_bbox", reason="boxes_invalid")
    if "bbox" not in value:
        raise InvalidArgumentError(f"box {box_id!r} needs bbox", reason="boxes_invalid")
    box["bbox"] = _validate_bbox(value["bbox"], box_id)
    return box


def _validate_bbox(raw: Any, box_id: str) -> list[float]:
    if not isinstance(raw, Sequence) or isinstance(raw, str) or len(raw) != 4:
        raise InvalidArgumentError(f"box {box_id!r} bbox must be [top, left, bottom, right]", reason="boxes_invalid")
    try:
        top, left, bottom, right = (float(item) for item in raw)
    except (TypeError, ValueError) as exc:
        raise InvalidArgumentError(f"box {box_id!r} bbox values must be numbers", reason="boxes_invalid") from exc
    values = (top, left, bottom, right)
    if any(not 0.0 <= item <= 1.0 for item in values):
        raise InvalidArgumentError(f"box {box_id!r} bbox values must lie in [0, 1]", reason="boxes_invalid")
    if top >= bottom or left >= right:
        raise InvalidArgumentError(f"box {box_id!r} bbox must have top < bottom and left < right", reason="boxes_invalid")
    return [top, left, bottom, right]


__all__ = ["parse_boxes"]
