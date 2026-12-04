"""MOSS-Image LoRA selection, analysis, key conversion and model compatibility.

Adapters are loaded through diffusers' ``PeftAdapterMixin`` on the vendored transformer,
which expects the PEFT layout with a ``transformer.`` prefix. This module converts the
common MOSS layouts (PEFT ``transformer.layers.N.proj.q.lora_A.weight`` as published by
trainers, ComfyUI ``diffusion_model.`` files with ``lora_down``/``lora_up``) into that layout
and classifies what a file targets so a request can be rejected before weights load.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from modoforge_runtime_common.lora import (
    LoraAnalysis,
    LoraCatalog,
    LoraRecord,
    lora_module_names,
    lora_rank,
    sniff_lora_format,
)

from modoforge_image_generation_moss_image_runtime.errors import InvalidArgumentError
from modoforge_image_generation_moss_image_runtime.manifest import (
    COMPOSABLE_STACK_LIMIT,
    LORA_CATEGORIES,
    LORAS,
    WORKFLOWS,
    loras_dir,
)
from modoforge_image_generation_moss_image_runtime.runtime import RUNTIME

T = TypeVar("T")

TARGET_ATTENTION = "attention"
TARGET_MLP = "mlp"
TARGET_EMBEDDER = "embedder"
TARGET_TEXT_ENCODER = "text_encoder"
TARGET_OTHER = "other"

DIFFUSERS_PREFIX = "transformer."
STRIPPED_PREFIXES = ("transformer.", "diffusion_model.")
TEXT_ENCODER_PREFIXES = ("text_encoder.", "lora_te", "transformer.text_encoder.")
KOHYA_PREFIXES = ("lora_unet_", "lora_transformer_")
BLOCK_PATTERN = re.compile(r"^layers\.(?P<block>\d+)\.")
ATTENTION_PATTERN = re.compile(r"^layers\.\d+\.proj\.(q|k|v|o)$")
FUSED_QKV_PATTERN = re.compile(r"^layers\.\d+\.proj\.qkv$")
MLP_PATTERN = re.compile(r"^layers\.\d+\.proj\.ffn_(up_gate|down)$")
EMBEDDER_PREFIXES = (
    "text_embedder", "video_embedder", "time_embedding", "shared_block_modulation",
    "video_head_modulation", "final_linear_video", "final_norm_video",
)
SUFFIX_MAP = {
    ".lora_down.weight": ".lora_A.weight",
    ".lora_up.weight": ".lora_B.weight",
    ".lora_A.default.weight": ".lora_A.weight",
    ".lora_B.default.weight": ".lora_B.weight",
    ".lora_A.weight": ".lora_A.weight",
    ".lora_B.weight": ".lora_B.weight",
}
ALPHA_SUFFIX = ".alpha"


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
        raise InvalidArgumentError(f"LoRA scale must be a number: {value!r}", reason="lora_selection_invalid") from exc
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
            raise InvalidArgumentError(f"invalid LoRA selection {value!r}", reason="lora_selection_invalid")
    ids = [selection.id for selection in selections]
    if len(ids) != len(set(ids)):
        raise InvalidArgumentError("duplicate LoRA ids in selection", reason="lora_selection_invalid")
    if len(selections) > COMPOSABLE_STACK_LIMIT:
        raise InvalidArgumentError(
            f"at most {COMPOSABLE_STACK_LIMIT} composable LoRAs per request", reason="lora_stack_limit",
        )
    return tuple(selections)


def strip_model_prefix(module_name: str) -> str:
    for prefix in STRIPPED_PREFIXES:
        if module_name.startswith(prefix):
            return module_name[len(prefix):]
    return module_name


def classify_target(module_name: str) -> str:
    """Map one LoRA module name (any common key layout) onto the part of the model it edits."""
    if module_name.startswith(TEXT_ENCODER_PREFIXES):
        return TARGET_TEXT_ENCODER
    name = strip_model_prefix(module_name)
    if ATTENTION_PATTERN.match(name) or FUSED_QKV_PATTERN.match(name):
        return TARGET_ATTENTION
    if MLP_PATTERN.match(name):
        return TARGET_MLP
    if name.startswith(EMBEDDER_PREFIXES):
        return TARGET_EMBEDDER
    return TARGET_OTHER


def analyze_lora(header: Mapping[str, Mapping[str, Any]]) -> LoraAnalysis:
    keys = tuple(header)
    modules = lora_module_names(keys)
    targets = tuple(sorted({classify_target(name) for name in modules}))
    blocks = sorted({
        int(match.group("block"))
        for name in modules
        for match in (BLOCK_PATTERN.match(strip_model_prefix(name)),)
        if match
    })
    return LoraAnalysis(
        format=sniff_lora_format(keys),
        rank=lora_rank(header),
        key_count=len(keys),
        targets=targets,
        details={
            "module_count": len(modules),
            "block_count": len(blocks),
            "fused_qkv": any(FUSED_QKV_PATTERN.match(strip_model_prefix(name)) for name in modules),
        },
    )


def to_diffusers_state_dict(tensors: Mapping[str, T]) -> tuple[dict[str, T], dict[str, T]]:
    """Rename a MOSS LoRA state dict into diffusers' ``transformer.<module>.lora_{A,B}.weight`` layout.

    Returns ``(weights, alphas)`` where ``alphas`` maps ``transformer.<module>.alpha`` to the
    stored alpha tensors (empty for PEFT files, which carry alpha in metadata or default to rank).
    """
    weights: dict[str, T] = {}
    alphas: dict[str, T] = {}
    for key, tensor in tensors.items():
        if key.startswith(KOHYA_PREFIXES):
            raise InvalidArgumentError(
                "kohya-style MOSS LoRA keys are ambiguous for this model; export the PEFT layout",
                reason="lora_format_unsupported",
            )
        if key.startswith(TEXT_ENCODER_PREFIXES):
            raise InvalidArgumentError(
                "text-encoder LoRA weights are not supported", reason="lora_targets_unsupported",
            )
        if key.endswith(ALPHA_SUFFIX):
            module = strip_model_prefix(key[: -len(ALPHA_SUFFIX)])
            alphas[f"{DIFFUSERS_PREFIX}{module}{ALPHA_SUFFIX}"] = tensor
            continue
        for suffix, replacement in SUFFIX_MAP.items():
            if key.endswith(suffix):
                module = strip_model_prefix(key[: -len(suffix)])
                break
        else:
            raise InvalidArgumentError(f"unrecognised LoRA tensor {key!r}", reason="lora_format_unsupported")
        if FUSED_QKV_PATTERN.match(module):
            raise InvalidArgumentError(
                "LoRAs on the fused ComfyUI qkv projection are not supported; use the per-projection PEFT export",
                reason="lora_format_unsupported",
            )
        weights[f"{DIFFUSERS_PREFIX}{module}{replacement}"] = tensor
    if not weights:
        raise InvalidArgumentError("LoRA file holds no adapter weights", reason="lora_format_unsupported")
    return weights, alphas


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
    if analysis.get("fused_qkv"):
        raise InvalidArgumentError(
            f"LoRA {record.id!r} targets the fused ComfyUI qkv projection; use the PEFT export",
            reason="lora_format_unsupported",
        )


__all__ = [
    "DIFFUSERS_PREFIX", "LoraSelection", "TARGET_ATTENTION", "TARGET_EMBEDDER", "TARGET_MLP",
    "TARGET_OTHER", "TARGET_TEXT_ENCODER", "analyze_lora", "check_model_compatibility",
    "classify_target", "lora_catalog", "parse_lora_selection", "parse_lora_selections",
    "strip_model_prefix", "to_diffusers_state_dict",
]
