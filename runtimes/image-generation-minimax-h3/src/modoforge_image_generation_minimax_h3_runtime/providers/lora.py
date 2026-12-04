"""MiniMax-H3-Image LoRA analysis, key-layout conversion and model compatibility.

A LoRA's compatibility depends on which modules it targets. Attention and MLP adapters
load on both models. The pruned model replaces ``time_embedder`` with a sampled curve and
pre-composes every AdaLN projection with its basis, so adapters on either cannot be
represented there. Adapters on the per-step output heads are not supported.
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

from modoforge_image_generation_minimax_h3_runtime.errors import InvalidArgumentError
from modoforge_image_generation_minimax_h3_runtime.manifest import (
    COMPOSABLE_STACK_LIMIT,
    LORA_CATEGORIES,
    LORAS,
    WORKFLOWS,
    loras_dir,
)
from modoforge_image_generation_minimax_h3_runtime.runtime import RUNTIME

TARGET_ATTENTION = "attention"
TARGET_MLP = "mlp"
TARGET_ADALN = "adaln"
TARGET_TIME_EMBEDDER = "time_embedder"
TARGET_OTHER = "other"

DIFFUSERS_PREFIX = "transformer."
COMFY_PREFIX = "diffusion_model."

# Comfy module -> diffusers module(s): qkv is "block diagonal B; concat A", fc1 holds SwiGLU rows
# as [gate;value] where diffusers ff.net.0.proj holds [value;gate].
COMFY_BLOCK_MODULES = {
    "attn.qkv_proj": ("attn.to_q", "attn.to_k", "attn.to_v"),
    "attn.out_proj": ("attn.to_out.0",),
    "mlp.fc1": ("ff.net.0.proj",),
    "mlp.fc2": ("ff.net.2",),
}
COMFY_SWIGLU_MODULE = "mlp.fc1"
COMFY_BLOCK_PATTERN = re.compile(r"^diffusion_model\.(?P<refiner>token_refiner\.)?blocks\.(?P<block>\d+)\.(?P<module>.+)$")
DIFFUSERS_BLOCK_PATTERN = re.compile(
    r"^(?:transformer\.)?(?:transformer_blocks|token_refiner\.refiner_blocks)\.(?P<block>\d+)\.(?P<module>.+)$"
)

_DOWN_SUFFIXES = (".lora_A.weight", ".lora_down.weight", ".lora_A.default.weight")
_UP_SUFFIXES = (".lora_B.weight", ".lora_up.weight", ".lora_B.default.weight")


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
    """Map one LoRA module name (either key layout) onto the part of the model it edits."""
    name = module_name
    for prefix in (DIFFUSERS_PREFIX, COMFY_PREFIX):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    if name.startswith("time_embedder") or name.startswith("time_proj"):
        return TARGET_TIME_EMBEDDER
    if ".adaln_proj" in name or name.startswith("norm_out"):
        return TARGET_ADALN
    if ".attn." in name:
        return TARGET_ATTENTION
    if ".ff." in name or ".mlp." in name:
        return TARGET_MLP
    return TARGET_OTHER


def analyze_lora(header: Mapping[str, Mapping[str, Any]]) -> LoraAnalysis:
    keys = tuple(header)
    modules = lora_module_names(keys)
    targets = tuple(sorted({classify_target(name) for name in modules}))
    blocks = sorted({
        int(match.group("block"))
        for name in modules
        for match in (COMFY_BLOCK_PATTERN.match(name) or DIFFUSERS_BLOCK_PATTERN.match(name),)
        if match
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


def check_model_compatibility(*, record: LoraRecord, analysis: Mapping[str, Any], workflow: str, pruned: bool) -> None:
    """Reject a LoRA that cannot run on the selected model."""
    if workflow not in record.workflows:
        raise InvalidArgumentError(
            f"LoRA {record.id!r} supports workflows {list(record.workflows)}, the model runs {workflow!r}",
            reason="lora_workflow_mismatch",
        )
    targets = set(analysis.get("targets") or ())
    if pruned and targets & {TARGET_TIME_EMBEDDER, TARGET_ADALN}:
        raise InvalidArgumentError(
            f"LoRA {record.id!r} edits the time embedder or AdaLN projections, which the pruned model "
            "holds in curve form; use the minimax-h3-image model",
            reason="lora_pruned_incompatible",
        )
    if TARGET_OTHER in targets:
        raise InvalidArgumentError(
            f"LoRA {record.id!r} targets modules outside the transformer blocks",
            reason="lora_targets_unsupported",
        )


def normalize_state_dict(state: Mapping[str, Any], metadata: Mapping[str, str]) -> dict[str, Any]:
    """Rewrite any supported LoRA layout into diffusers PEFT keys with alpha folded into ``lora_B``.

    Native PEFT dumps lose their ``.default`` adapter segment and gain the ``transformer.``
    prefix; a metadata ``alpha`` or per-module ``.alpha`` scalars are folded so the loader's
    implicit ``alpha == rank`` scale is exact. Comfy dumps are remapped per
    :data:`COMFY_BLOCK_MODULES` with their ``.alpha`` scalars folded the same way.
    Works on any array type supporting ``shape``, slicing, fancy row indexing and ``*``.
    """
    keys = tuple(state)
    layout = sniff_lora_format(keys)
    if layout == "comfy":
        return _normalize_comfy(state)
    if layout == "peft":
        return _normalize_peft(state, metadata)
    raise InvalidArgumentError(
        f"unsupported LoRA key layout {layout!r}; expected diffusers PEFT or ComfyUI keys",
        reason="lora_layout_unsupported",
    )


def _normalize_peft(state: Mapping[str, Any], metadata: Mapping[str, str]) -> dict[str, Any]:
    modules = _group_modules(state)
    alpha = float(metadata["alpha"]) if metadata.get("alpha") else None
    normalized: dict[str, Any] = {}
    for module, parts in modules.items():
        name = module[len(DIFFUSERS_PREFIX):] if module.startswith(DIFFUSERS_PREFIX) else module
        lora_a, lora_b = parts["A"], parts["B"]
        scale = alpha / lora_a.shape[0] if alpha is not None else 1.0
        if parts.get("alpha") is not None:
            scale = float(parts["alpha"]) / lora_a.shape[0]
        normalized[f"{DIFFUSERS_PREFIX}{name}.lora_A.weight"] = lora_a
        normalized[f"{DIFFUSERS_PREFIX}{name}.lora_B.weight"] = lora_b * scale if scale != 1.0 else lora_b
    return normalized


def _normalize_comfy(state: Mapping[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    unknown: list[str] = []
    for module, parts in _group_modules(state).items():
        match = COMFY_BLOCK_PATTERN.match(module)
        targets = COMFY_BLOCK_MODULES.get(match.group("module")) if match else None
        if match is None or targets is None:
            unknown.append(module)
            continue
        comfy_name = match.group("module")
        stack = "token_refiner.refiner_blocks" if match.group("refiner") else "transformer_blocks"
        prefix = f"{DIFFUSERS_PREFIX}{stack}.{match.group('block')}."
        lora_a, lora_b = parts["A"], parts["B"]
        scale = float(parts["alpha"]) / lora_a.shape[0] if parts.get("alpha") is not None else 1.0
        if comfy_name == COMFY_SWIGLU_MODULE:
            half = lora_b.shape[0] // 2
            lora_b = lora_b[list(range(half, 2 * half)) + list(range(half))]
        for target, (target_a, target_b) in zip(targets, _split_fused(lora_a, lora_b, len(targets), module)):
            normalized[f"{prefix}{target}.lora_A.weight"] = target_a
            normalized[f"{prefix}{target}.lora_B.weight"] = target_b * scale if scale != 1.0 else target_b
    if unknown:
        raise InvalidArgumentError(
            f"LoRA has {len(unknown)} modules this runtime cannot map: {sorted(unknown)[:5]}",
            reason="lora_keys_unmapped",
        )
    return normalized


def _split_fused(lora_a: Any, lora_b: Any, parts: int, module: str) -> list[tuple[Any, Any]]:
    """Split a fused projection: block-diagonal B with concatenated A, or shared A with stacked B."""
    if parts == 1:
        return [(lora_a, lora_b)]
    rows = lora_b.shape[0]
    if rows % parts:
        raise InvalidArgumentError(
            f"fused LoRA module {module!r} has {rows} output rows, not divisible by {parts}",
            reason="lora_fused_shape_invalid",
        )
    out = rows // parts
    rank = lora_a.shape[0]
    if rank % parts == 0 and _is_block_diagonal(lora_b, parts, out, rank // parts):
        step = rank // parts
        return [
            (lora_a[index * step:(index + 1) * step], lora_b[index * out:(index + 1) * out, index * step:(index + 1) * step])
            for index in range(parts)
        ]
    return [(lora_a, lora_b[index * out:(index + 1) * out]) for index in range(parts)]


def _is_block_diagonal(lora_b: Any, parts: int, out: int, step: int) -> bool:
    for row in range(parts):
        for column in range(parts):
            if row == column:
                continue
            block = lora_b[row * out:(row + 1) * out, column * step:(column + 1) * step]
            if float(abs(block).sum()) != 0.0:
                return False
    return True


def _group_modules(state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Group ``{module: {"A", "B", "alpha"}}``; rejects keys outside the LoRA suffix set."""
    modules: dict[str, dict[str, Any]] = {}
    unknown: list[str] = []
    for key, tensor in state.items():
        module, suffix = _split_lora_key(key)
        if module is None:
            unknown.append(key)
            continue
        slot = "A" if suffix in _DOWN_SUFFIXES else "B" if suffix in _UP_SUFFIXES else "alpha"
        modules.setdefault(module, {})[slot] = tensor
    if unknown:
        raise InvalidArgumentError(
            f"LoRA has {len(unknown)} keys this runtime cannot map: {sorted(unknown)[:5]}",
            reason="lora_keys_unmapped",
        )
    incomplete = sorted(name for name, parts in modules.items() if "A" not in parts or "B" not in parts)
    if incomplete:
        raise InvalidArgumentError(
            f"LoRA modules missing lora_A or lora_B: {incomplete[:5]}", reason="lora_keys_unmapped",
        )
    return modules


def _split_lora_key(key: str) -> tuple[str | None, str]:
    for suffix in _DOWN_SUFFIXES + _UP_SUFFIXES + (".alpha",):
        if key.endswith(suffix):
            return key[: -len(suffix)], suffix
    return None, ""


__all__ = [
    "COMFY_BLOCK_MODULES", "LoraSelection", "TARGET_ADALN", "TARGET_ATTENTION", "TARGET_MLP",
    "TARGET_OTHER", "TARGET_TIME_EMBEDDER", "analyze_lora", "check_model_compatibility",
    "classify_target", "lora_catalog", "normalize_state_dict", "parse_lora_selection",
    "parse_lora_selections",
]
