"""FLUX LoRA selection, analysis and model compatibility.

Key-layout conversion (ComfyUI / kohya -> diffusers PEFT) is left to diffusers'
``Flux2LoraLoaderMixin`` / ``Flux3LoraLoaderMixin``; this module only classifies what a
file targets so a request can be rejected before any weight is loaded.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from modoforge_runtime_common.lora import (
    LoraAnalysis,
    LoraCatalog,
    LoraRecord,
    lora_module_names,
    lora_rank,
    sniff_lora_format,
)

from modoforge_image_generation_flux_runtime.errors import InvalidArgumentError
from modoforge_image_generation_flux_runtime.manifest import (
    COMPOSABLE_STACK_LIMIT,
    LORA_CATEGORIES,
    LORAS,
    WORKFLOWS,
    loras_dir,
)
from modoforge_image_generation_flux_runtime.runtime import RUNTIME

TARGET_ATTENTION = "attention"
TARGET_MLP = "mlp"
TARGET_EMBEDDER = "embedder"
TARGET_TEXT_ENCODER = "text_encoder"
TARGET_OTHER = "other"

TEXT_ENCODER_PREFIXES = ("text_encoder.", "lora_te", "lora_te1_", "transformer.text_encoder.")
BLOCK_PATTERN = re.compile(
    r"^(?:transformer\.|diffusion_model\.|lora_unet_)?"
    r"(?:transformer_blocks|single_transformer_blocks|double_blocks|single_blocks|blocks)[._](?P<block>\d+)[._]"
)
_EMBEDDER_PREFIXES = (
    "time_", "x_embedder", "context_embedder", "img_in", "txt_in", "guidance_in", "vector_in",
    "norm_out", "proj_out", "final_layer",
)


@dataclass(frozen=True)
class LoraSelection:
    """One composable LoRA chosen for a request."""

    id: str
    scale: float


def parse_lora_selection(value: str) -> LoraSelection:
    lora_id, separator, raw_scale = value.partition(":")
    if not lora_id:
        raise InvalidArgumentError(f"invalid LoRA selection {value!r}", reason="lora_selection_invalid")
    if not separator:
        return LoraSelection(id=lora_id, scale=1.0)
    try:
        scale = float(raw_scale)
    except ValueError as exc:
        raise InvalidArgumentError(
            f"LoRA scale must be a number: {value!r}", reason="lora_selection_invalid",
        ) from exc
    return LoraSelection(id=lora_id, scale=scale)


def parse_lora_selections(values: Sequence[Any] | None) -> tuple[LoraSelection, ...]:
    """Accept CLI ``id[:scale]`` strings or request ``{"id", "scale"}`` objects."""
    if not values:
        return ()
    selections: list[LoraSelection] = []
    for value in values:
        if isinstance(value, LoraSelection):
            selections.append(value)
        elif isinstance(value, str):
            selections.append(parse_lora_selection(value))
        elif isinstance(value, Mapping) and "id" in value:
            scale = value.get("scale", 1.0)
            if not isinstance(scale, (int, float)) or isinstance(scale, bool):
                raise InvalidArgumentError("LoRA scale must be numeric", reason="lora_selection_invalid")
            selections.append(LoraSelection(id=str(value["id"]), scale=float(scale)))
        else:
            raise InvalidArgumentError(
                f"invalid LoRA selection {value!r}", reason="lora_selection_invalid",
            )
    ids = [selection.id for selection in selections]
    if len(ids) != len(set(ids)):
        raise InvalidArgumentError("duplicate LoRA ids in selection", reason="lora_selection_invalid")
    if len(selections) > COMPOSABLE_STACK_LIMIT:
        raise InvalidArgumentError(
            f"at most {COMPOSABLE_STACK_LIMIT} composable LoRAs per request",
            reason="lora_stack_limit",
        )
    return tuple(selections)


def classify_target(module_name: str) -> str:
    """Map one LoRA module name (any common key layout) onto the part of the model it edits."""
    name = module_name
    if name.startswith(TEXT_ENCODER_PREFIXES):
        return TARGET_TEXT_ENCODER
    for prefix in ("transformer.", "diffusion_model.", "lora_unet_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    if name.startswith(_EMBEDDER_PREFIXES):
        return TARGET_EMBEDDER
    normalized = name.replace("_", ".")
    if ".attn." in normalized or normalized.endswith(".attn") or ".qkv" in normalized:
        return TARGET_ATTENTION
    if any(marker in normalized for marker in (".ff.", ".mlp.", ".mlp", ".linear1", ".linear2", ".proj.mlp")):
        return TARGET_MLP
    return TARGET_OTHER


def analyze_lora(header: Mapping[str, Mapping[str, Any]]) -> LoraAnalysis:
    keys = tuple(header)
    modules = lora_module_names(keys)
    targets = tuple(sorted({classify_target(name) for name in modules}))
    blocks = sorted({
        int(match.group("block")) for name in modules for match in (BLOCK_PATTERN.match(name),) if match
    })
    return LoraAnalysis(
        format=sniff_lora_format(keys),
        rank=lora_rank(header),
        key_count=len(keys),
        targets=targets,
        details={"module_count": len(modules), "block_count": len(blocks)},
    )


def lora_catalog() -> LoraCatalog:
    """The runtime's managed LoRA catalogue rooted at ``<models_root>/loras``."""
    return LoraCatalog(
        root=loras_dir(RUNTIME.models_root),
        builtin=LORAS,
        categories=LORA_CATEGORIES,
        workflows=WORKFLOWS,
        analyze=analyze_lora,
    )


def check_model_compatibility(
    *,
    record: LoraRecord,
    analysis: Mapping[str, Any],
    workflow: str,
) -> None:
    """Reject a LoRA that cannot run on the selected model."""
    if workflow not in record.workflows:
        raise InvalidArgumentError(
            f"LoRA {record.id!r} supports workflows {list(record.workflows)}, the model runs {workflow!r}",
            reason="lora_workflow_mismatch",
        )
    targets = set(analysis.get("targets") or ())
    if TARGET_TEXT_ENCODER in targets:
        raise InvalidArgumentError(
            f"LoRA {record.id!r} carries text-encoder weights; only transformer LoRAs are supported",
            reason="lora_targets_unsupported",
        )


__all__ = [
    "LoraSelection", "TARGET_ATTENTION", "TARGET_EMBEDDER", "TARGET_MLP", "TARGET_OTHER",
    "TARGET_TEXT_ENCODER", "analyze_lora", "check_model_compatibility", "classify_target",
    "lora_catalog", "parse_lora_selection", "parse_lora_selections",
]
