"""Published MOSS-Image weight files -> the runtime's module trees.

Transformer files: the official diffusers shards and Comfy-Org's single file share every
name except that Comfy fuses ``layers.N.proj.{q,k,v}`` into ``layers.N.proj.qkv``.
Text encoder files: Comfy-Org and the Heretic release ship the complete Qwen3.5-9B in the
``Qwen3_5ForConditionalGeneration`` layout (``model.language_model.*``, ``model.visual.*``,
``lm_head``, ``mtp.*``); the runtime loads either that class (prompt enhancer on) or the
bare ``Qwen3_5Model`` (``language_model.*`` / ``visual.*``, prompt enhancer off).

Both models are block stacks behind a ``BlockStreamer``: the loaders only build the module
shell and bind it to its files; weights reach the device when the pipeline reaches the
model. Plain bf16 and comfy-kitchen quantized files take the same path. Key translation and
block indexing are pure Python; torch is imported inside the loaders.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

from modoforge_runtime_common.block_layout import block_layout, cast_parameters
from modoforge_runtime_common.block_stream import BlockStreamer
from modoforge_runtime_common.comfy_quant import WeightFiles

FUSED_QKV = re.compile(r"^(layers\.\d+\.proj)\.qkv$")
QKV_TARGETS = ("q", "k", "v")
_TRANSFORMER_LAYER = re.compile(r"^layers\.(?P<index>\d+)\.")
_TEXT_LAYER = re.compile(r"^(?:model\.)?language_model\.layers\.(?P<index>\d+)\.")

TEXT_ENCODER_MODEL = "model"
TEXT_ENCODER_CAUSAL_LM = "causal_lm"
TEXT_ENCODER_TARGETS = (TEXT_ENCODER_MODEL, TEXT_ENCODER_CAUSAL_LM)
# Multi-token-prediction head: part of the released checkpoint, absent from both target classes.
MTP_PREFIX = "mtp."
LM_HEAD_PREFIX = "lm_head"
FULL_MODEL_PREFIX = "model."
TRUNK_PREFIXES = ("language_model.", "visual.")


def translate_transformer_key(key: str) -> tuple[str, ...]:
    """Map a transformer file key or quantized module prefix onto ``MOSSImageTransformer`` names."""
    fused = FUSED_QKV.match(key)
    if fused:
        return tuple(f"{fused.group(1)}.{name}" for name in QKV_TARGETS)
    return (key,)


def translate_text_encoder_key(key: str, *, target: str) -> tuple[str, ...]:
    """Map a Qwen3.5-9B file key or quantized module prefix onto the chosen target class.

    ``model``: ``Qwen3_5Model`` (drops ``lm_head`` and ``mtp``). ``causal_lm``:
    ``Qwen3_5ForConditionalGeneration`` (drops ``mtp``). Bare-trunk files (official
    ``text_encoder`` shards) are accepted for both targets.
    """
    if target not in TEXT_ENCODER_TARGETS:
        raise ValueError(f"unknown text encoder target {target!r}")
    if key.startswith(MTP_PREFIX):
        return ()
    if key == LM_HEAD_PREFIX or key.startswith(f"{LM_HEAD_PREFIX}."):
        return (key,) if target == TEXT_ENCODER_CAUSAL_LM else ()
    trunk = key[len(FULL_MODEL_PREFIX):] if key.startswith(FULL_MODEL_PREFIX) else key
    if not trunk.startswith(TRUNK_PREFIXES):
        raise ValueError(f"unexpected text encoder key {key!r}")
    return (trunk,) if target == TEXT_ENCODER_MODEL else (f"{FULL_MODEL_PREFIX}{trunk}",)


def transformer_layer_index(key: str) -> int | None:
    match = _TRANSFORMER_LAYER.match(key)
    return int(match.group("index")) if match else None


def text_encoder_layer_index(key: str) -> int | None:
    match = _TEXT_LAYER.match(key)
    return int(match.group("index")) if match else None


def load_transformer(paths: Sequence[Path], config_dir: Path, *, transformer_class: Any, device: str, dtype: Any) -> Any:
    """``MOSSImageTransformer`` built from its config and bound to the official shards or Comfy-Org's file."""
    from accelerate import init_empty_weights

    with init_empty_weights(include_buffers=False):
        transformer = transformer_class.from_config(transformer_class.load_config(str(config_dir)))
    cast_parameters(transformer, dtype)
    files = WeightFiles(paths)
    BlockStreamer(
        transformer, list(transformer.layers), files, block_layout(files.header, transformer_layer_index),
        translate=translate_transformer_key, compute_dtype=dtype, device=device,
    )
    return transformer.eval()


def load_text_model(paths: Sequence[Path], config_dir: Path, *, with_head: bool, device: str, dtype: Any) -> Any:
    """The Qwen3.5-9B text model bound to its files.

    ``with_head`` selects ``Qwen3_5ForConditionalGeneration`` (the prompt enhancer generates
    with it) over the bare ``Qwen3_5Model``.
    """
    import transformers
    from accelerate import init_empty_weights

    config = transformers.AutoConfig.from_pretrained(str(config_dir))
    model_class = transformers.Qwen3_5ForConditionalGeneration if with_head else transformers.Qwen3_5Model
    target = TEXT_ENCODER_CAUSAL_LM if with_head else TEXT_ENCODER_MODEL
    with init_empty_weights(include_buffers=False):
        model = model_class._from_config(config, dtype=dtype)
    cast_parameters(model, dtype)
    language_model = model.model.language_model if with_head else model.language_model
    translate = partial(translate_text_encoder_key, target=target)
    files = WeightFiles(paths)
    # The unit is what the target class loads; the head and the prediction head it drops cost nothing.
    kept = {key: entry for key, entry in files.header.items() if translate(key)}
    BlockStreamer(
        model, list(language_model.layers), files, block_layout(kept, text_encoder_layer_index),
        translate=translate, compute_dtype=dtype, device=device,
    )
    return model.eval()


__all__ = [
    "TEXT_ENCODER_CAUSAL_LM", "TEXT_ENCODER_MODEL", "TEXT_ENCODER_TARGETS", "load_text_model", "load_transformer",
    "text_encoder_layer_index", "transformer_layer_index", "translate_text_encoder_key", "translate_transformer_key",
]
