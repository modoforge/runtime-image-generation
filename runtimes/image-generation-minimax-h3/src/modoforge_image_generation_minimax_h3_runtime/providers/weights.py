"""Published MiniMax-H3-Image transformer and conditioner checkpoints -> streamer-backed module trees.

MiniMaxAI publishes the original transformer and the bf16 conditioner as diffusers /
transformers shards; Comfy-Org publishes the pruned transformer (AdaLN curve form) and
quantized conditioners as single safetensors files in ComfyUI's module layout. This module
maps all of them onto the diffusers transformer (``MiniMaxH3ImageTransformer2DModel`` with
adapters, or its curve form) and the transformers ``Qwen3VLForConditionalGeneration`` the
pipeline consumes:

- Comfy's fused ``attn.qkv_proj`` splits into ``to_q``/``to_k``/``to_v`` (per-row scales keep
  quantized rows exact), ``mlp.fc1`` swaps its SwiGLU halves (``[gate; value]`` ->
  diffusers ``[value; gate]``);
- the curve table ``adaln_t_table`` and the pre-composed ``adaln_proj`` linears fill the
  curve transformer's ``time_embedder.table`` and ``adaln_proj.linear``;
- Comfy's ``final_layer.video_out`` stacks the six per-step heads: its first 96 rows are the
  first step's head and every later block is that step's offset from it, which is how the
  curve transformer's ``pdd_proj_out`` holds them;
- the conditioner is Qwen3-VL-32B read at ``hidden_states[50]``: only decoder layers 0-49, the
  embeddings and the vision tower are loaded (``TEXT_ENCODER_LAYER``), whatever the file holds.
  The official shards carry all 64 layers, ``lm_head`` and the final norm; Comfy-Org's files
  are already cut at layer 50. The final norm becomes an identity and the config declares 51
  layers so that index 50 is the unnormalized output of layer 50 (diffusers rejects a stack
  whose last declared state would be post-norm).

Both models are block stacks behind a ``BlockStreamer``: the loaders only build the module
shell and bind it to its files; weights reach the device when the pipeline reaches the model.
The transformer's blocks run their feed-forward in row blocks (``RowFeedForward``).

Torch, diffusers, transformers and comfy-kitchen are imported inside functions; the key
translation and block layout are pure Python so tests cover them without the inference stack.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from modoforge_runtime_common.block_layout import BlockLayout, block_layout, cast_parameters
from modoforge_runtime_common.block_stream import BlockStreamer, same_names
from modoforge_runtime_common.comfy_quant import Reorder, Translate, WeightFiles, swap_halves

# MiniMax-H3-Image conditions on the Qwen3-VL-32B decoder output at this layer; deeper layers are never run.
TEXT_ENCODER_LAYER = 50
TRANSFORMER_FFN_ROWS = 2 * 14336

_TRANSFORMER_PLAIN = {
    "adaln_t_table": ("time_embedder.table",),
    "video_patch_proj.weight": ("proj_in.weight",),
    "video_patch_proj.bias": ("proj_in.bias",),
    "condition_proj.weight": ("context_embedder.weight",),
    "condition_proj.bias": ("context_embedder.bias",),
    "rope.inv_freq": ("rope.inv_freq",),
    "token_refiner.final_norm.weight": ("token_refiner.final_norm.weight",),
    "final_layer.norm.weight": ("norm_out.norm.weight",),
    "final_layer.adaln_proj.linear.weight": ("norm_out.linear.weight",),
    "final_layer.adaln_proj.linear.bias": ("norm_out.linear.bias",),
    "final_layer.video_out.weight": (
        "pdd_proj_out.0.weight", "pdd_proj_out.1.weight", "pdd_proj_out.2.weight",
        "pdd_proj_out.3.weight", "pdd_proj_out.4.weight", "pdd_proj_out.5.weight",
    ),
    "final_layer.video_out.bias": (
        "pdd_proj_out.0.bias", "pdd_proj_out.1.bias", "pdd_proj_out.2.bias",
        "pdd_proj_out.3.bias", "pdd_proj_out.4.bias", "pdd_proj_out.5.bias",
    ),
}
_TRANSFORMER_BLOCK_MODULES = {
    "attn.qkv_proj": ("attn.to_q", "attn.to_k", "attn.to_v"),
    "attn.out_proj": ("attn.to_out.0",),
    "attn.q_norm": ("attn.norm_q",),
    "attn.k_norm": ("attn.norm_k",),
    "mlp.fc1": ("ff.net.0.proj",),
    "mlp.fc2": ("ff.net.2",),
    "norm1": ("norm1",),
    "norm2": ("norm2",),
    "adaln_proj.linear": ("adaln_proj.linear",),
}
_TRANSFORMER_BLOCK = re.compile(r"^(?P<refiner>token_refiner\.)?blocks\.(?P<index>\d+)\.(?P<rest>.+)$")
_DIFFUSERS_TRANSFORMER_BLOCK = re.compile(r"^transformer_blocks\.(?P<index>\d+)\.")
# Decoder layer in either conditioner layout: transformers ``model.language_model.layers.N`` or Comfy ``model.layers.N``.
_TEXT_LAYER = re.compile(r"^model\.(?:language_model\.)?layers\.(?P<index>\d+)\.")
_TEXT_LANGUAGE_PREFIX = "model.language_model."


def translate_transformer(key: str) -> tuple[str, ...]:
    """Comfy transformer key (or quantized module prefix) -> curve transformer names."""
    if key in _TRANSFORMER_PLAIN:
        return _TRANSFORMER_PLAIN[key]
    # A quantized trunk Linear arrives as its module prefix.
    weights = _TRANSFORMER_PLAIN.get(f"{key}.weight")
    if weights is not None:
        return tuple(name[: -len(".weight")] for name in weights)
    match = _TRANSFORMER_BLOCK.match(key)
    if match is None:
        return ()
    stack = "token_refiner.refiner_blocks" if match.group("refiner") else "transformer_blocks"
    rest = match.group("rest")
    module, _, attribute = rest.rpartition(".")
    if rest in _TRANSFORMER_BLOCK_MODULES:
        module, attribute = rest, ""
    targets = _TRANSFORMER_BLOCK_MODULES.get(module)
    if targets is None:
        return ()
    suffix = f".{attribute}" if attribute else ""
    return tuple(f"{stack}.{match.group('index')}.{target}{suffix}" for target in targets)


def reorder_transformer(key: str) -> Sequence[tuple[int, int]] | None:
    """``mlp.fc1`` rows are stored ``[gate; value]``; diffusers' SwiGLU wants ``[value; gate]``."""
    match = _TRANSFORMER_BLOCK.match(key)
    if match is None or not match.group("rest").startswith("mlp.fc1"):
        return None
    return swap_halves(TRANSFORMER_FFN_ROWS)


def translate_text_encoder(key: str, *, keep_layers: int = TEXT_ENCODER_LAYER) -> tuple[str, ...]:
    """Conditioner file key (or quantized module prefix) -> ``Qwen3VLForConditionalGeneration`` names.

    Accepts the official transformers layout (``model.language_model.layers.N``,
    ``model.visual``) and the Comfy-Org layout (``model.layers.N``, ``visual``). Drops
    ``lm_head``, the final norm and every decoder layer at or beyond ``keep_layers``.
    """
    name = key[len(_TEXT_LANGUAGE_PREFIX):] if key.startswith(_TEXT_LANGUAGE_PREFIX) else key
    if name.startswith("model."):
        name = name[len("model."):]
    if name.startswith("visual."):
        return (f"model.{name}",)
    if name.startswith(("lm_head", "norm.")):
        return ()
    if name.startswith("layers."):
        index = text_encoder_layer_index(f"model.{name}")
        return () if index is None or index >= keep_layers else (f"{_TEXT_LANGUAGE_PREFIX}{name}",)
    # A quantized embedding table arrives as its module prefix.
    if name == "embed_tokens" or name.startswith("embed_tokens."):
        return (f"{_TEXT_LANGUAGE_PREFIX}{name}",)
    return ()


def text_encoder_layer_index(key: str) -> int | None:
    match = _TEXT_LAYER.match(key)
    return int(match.group("index")) if match else None


def text_encoder_layout(header: Mapping[str, Mapping[str, Any]], *, keep_layers: int = TEXT_ENCODER_LAYER) -> BlockLayout:
    """Block layout of the conditioner tensors that are actually loaded (layers beyond the tap are dropped)."""
    kept = {key: entry for key, entry in header.items() if translate_text_encoder(key, keep_layers=keep_layers)}
    return block_layout(kept, text_encoder_layer_index)


def transformer_block_index(key: str) -> int | None:
    """Index of the main-stack block a Comfy transformer key belongs to; refiner and trunk keys give ``None``."""
    match = _TRANSFORMER_BLOCK.match(key)
    if match is None or match.group("refiner"):
        return None
    return int(match.group("index"))


def diffusers_transformer_block_index(key: str) -> int | None:
    match = _DIFFUSERS_TRANSFORMER_BLOCK.match(key)
    return int(match.group("index")) if match else None


def transformer_curve(header: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """AdaLN curve shape declared by a Comfy pruned checkpoint (``adaln_t_table`` is ``[grid, rank]``)."""
    table = header.get("adaln_t_table")
    if table is None:
        raise ValueError("not a pruned (AdaLN curve) MiniMax-H3-Image checkpoint")
    grid, rank = (int(dim) for dim in table["shape"])
    return {"rank": rank, "grid": grid}


def load_transformer(paths: Sequence[Path], config_dir: Path, *, device: str, dtype: Any) -> Any:
    """The original transformer from MiniMaxAI's diffusers-layout shards."""
    from accelerate import init_empty_weights

    from modoforge_image_generation_minimax_h3_runtime.providers.curve_transformer import (
        transformer_class,
    )

    model_class = transformer_class()
    with init_empty_weights(include_buffers=False):
        transformer = model_class.from_config(model_class.load_config(str(config_dir)))
    files = WeightFiles(paths)
    return _stream_transformer(
        transformer, files, block_layout(files.header, diffusers_transformer_block_index),
        translate=same_names, reorder=None, device=device, dtype=dtype,
    )


def load_comfy_transformer(path: Path, *, device: str, dtype: Any) -> Any:
    """The pruned curve transformer from a Comfy-Org single file (ComfyUI layout, optionally quantized)."""
    from accelerate import init_empty_weights

    from modoforge_image_generation_minimax_h3_runtime.providers.curve_transformer import (
        curve_transformer_class,
    )

    files = WeightFiles([path])
    with init_empty_weights(include_buffers=False):
        transformer = curve_transformer_class()(adaln_curve=transformer_curve(files.header), stack_dtype=dtype)
    return _stream_transformer(
        transformer, files, block_layout(files.header, transformer_block_index),
        translate=translate_transformer, reorder=reorder_transformer, device=device, dtype=dtype,
    )


def _stream_transformer(
    transformer: Any, files: WeightFiles, layout: BlockLayout, *,
    translate: Translate, reorder: Reorder | None, device: str, dtype: Any,
) -> Any:
    from modoforge_image_generation_minimax_h3_runtime.providers.feed_forward import RowFeedForward

    for block in transformer.transformer_blocks:
        block.ff = RowFeedForward(block.ff)
    cast_parameters(transformer, dtype, keep_fp32=tuple(type(transformer)._keep_in_fp32_modules or ()))
    BlockStreamer(
        transformer, list(transformer.transformer_blocks), files, layout,
        translate=translate, reorder=reorder, compute_dtype=dtype, device=device, cast_to_model_dtype=True,
    )
    return transformer.eval()


def build_text_encoder(config_dir: Path, *, num_layers: int, dtype: Any) -> Any:
    """``Qwen3VLForConditionalGeneration`` shell truncated to ``num_layers`` decoder layers.

    Parameters live on the meta device until a loader fills them; buffers (rotary tables)
    are real. ``config_dir`` is the official ``text_encoder/`` config (64 layers declared).
    """
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration

    config = AutoConfig.from_pretrained(str(config_dir))
    config.text_config.num_hidden_layers = num_layers
    config.tie_word_embeddings = True
    config.text_config.tie_word_embeddings = True
    with init_empty_weights(include_buffers=False):
        model = Qwen3VLForConditionalGeneration(config)
    cast_parameters(model, dtype)
    model.model.language_model.norm = torch.nn.Identity()
    # diffusers reads hidden_states[50] and rejects stacks of 50 declared layers because their last
    # state would be post-norm; with the norm gone that slot is layer 50's raw output, so declare 51.
    model.config.text_config.num_hidden_layers = num_layers + 1
    return model


def load_text_encoder(
    paths: Sequence[Path], config_dir: Path, *, device: str, dtype: Any, keep_layers: int = TEXT_ENCODER_LAYER,
) -> Any:
    """The conditioner from the official shards or a Comfy-Org single file.

    Only decoder layers ``< keep_layers`` belong to it; the official checkpoint's layers 50-63,
    ``lm_head`` and final norm are never touched (the same tensors Comfy-Org's cut omits), so
    the bf16 shards cost the same device memory and read volume as the pre-cut file.
    """
    files = WeightFiles(paths)
    layout = text_encoder_layout(files.header, keep_layers=keep_layers)
    if layout.blocks != keep_layers:
        raise ValueError(
            f"{paths[0]}: conditioner holds {layout.blocks} decoder layers, MiniMax-H3-Image taps layer {keep_layers}"
        )
    model = build_text_encoder(config_dir, num_layers=keep_layers, dtype=dtype)
    BlockStreamer(
        model, list(model.model.language_model.layers), files, layout,
        translate=partial(translate_text_encoder, keep_layers=keep_layers), compute_dtype=dtype, device=device,
        tie=model.tie_weights,
    )
    return model.eval()


__all__ = [
    "TEXT_ENCODER_LAYER", "build_text_encoder", "diffusers_transformer_block_index", "load_comfy_transformer",
    "load_text_encoder", "load_transformer", "reorder_transformer", "text_encoder_layer_index",
    "text_encoder_layout", "transformer_block_index", "transformer_curve", "translate_text_encoder",
    "translate_transformer",
]
