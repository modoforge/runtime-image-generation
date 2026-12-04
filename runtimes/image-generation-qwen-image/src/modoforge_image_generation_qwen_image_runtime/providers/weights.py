"""Published Qwen-Image 2.1 checkpoints -> streamer-backed diffusers/transformers module trees.

The official repositories publish the DiT and the Qwen3-VL-8B text encoder as diffusers /
transformers shards; Comfy-Org and the community publish them, and the Qwen3.5 PE rewriters,
as single comfy-kitchen quantized safetensors files. Keys follow the diffusers / transformers
module layout everywhere, with two exceptions of the ComfyUI files this module maps:

- the DiT's SwiGLU ``img_mlp.gate_up`` is one fused GEMM with the gate rows first; diffusers
  keeps ``img_mlp.gate_layer`` and ``img_mlp.proj`` apart (an even row split);
- the text encoder drops the ``language_model`` level (``model.layers.N`` instead of
  ``model.language_model.layers.N``); the vision tower and ``lm_head`` keep their names.

The DiT and the text encoder are block stacks behind a ``BlockStreamer``; the rewriter
generates token by token and is bound as one piece. The loaders only build the module shell
and bind it to its files; weights reach the device when the pipeline reaches the model.
Quantized embeddings are dequantized by the shared loader (gathered, not multiplied).

Torch, diffusers, transformers and comfy-kitchen are imported inside functions; key
translation and block indexing are pure Python so tests cover them without the stack.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from modoforge_runtime_common.block_layout import block_layout, cast_parameters
from modoforge_runtime_common.block_stream import BlockStreamer, stream_module
from modoforge_runtime_common.comfy_quant import WeightFiles

_TRANSFORMER_BLOCK = re.compile(r"^transformer_blocks\.(?P<index>\d+)\.")
# Decoder layer in either text encoder layout: transformers ``model.language_model.layers.N`` or Comfy ``model.layers.N``.
_TEXT_LAYER = re.compile(r"^model\.(?:language_model\.)?layers\.(?P<index>\d+)\.")
_GATE_UP = ".img_mlp.gate_up"
_TEXT_LANGUAGE = re.compile(r"^model\.(layers|embed_tokens|norm)(\.|$)")


def translate_transformer(key: str) -> tuple[str, ...]:
    """DiT key (or quantized module prefix) -> ``QwenImage21Transformer2DModel`` names."""
    for attribute in ("", ".weight"):
        marker = f"{_GATE_UP}{attribute}"
        if key.endswith(marker):
            stem = key[: -len(marker)]
            return (f"{stem}.img_mlp.gate_layer{attribute}", f"{stem}.img_mlp.proj{attribute}")
    return (key,)


def translate_text_encoder(key: str) -> tuple[str, ...]:
    """Encoder key -> ``Qwen3VLForConditionalGeneration`` names (Comfy's ``model.`` regains ``language_model.``)."""
    if _TEXT_LANGUAGE.match(key):
        return (f"model.language_model.{key[len('model.'):]}",)
    return (key,)


def translate_rewriter(key: str) -> tuple[str, ...]:
    """Qwen3.5 files use the transformers layout; the multi-token-prediction head is not part of the model."""
    return () if key.startswith("mtp.") else (key,)


def transformer_block_index(key: str) -> int | None:
    match = _TRANSFORMER_BLOCK.match(key)
    return int(match.group("index")) if match else None


def text_encoder_layer_index(key: str) -> int | None:
    match = _TEXT_LAYER.match(key)
    return int(match.group("index")) if match else None


def load_transformer(paths: Sequence[Path], config_dir: Path, *, device: str, dtype: Any) -> Any:
    """The DiT, built from its diffusers config and bound to the official shards or a ComfyUI-layout file."""
    from accelerate import init_empty_weights
    from diffusers import QwenImage21Transformer2DModel

    with init_empty_weights(include_buffers=False):
        transformer = QwenImage21Transformer2DModel.from_config(QwenImage21Transformer2DModel.load_config(str(config_dir)))
    cast_parameters(transformer, dtype, keep_fp32=tuple(QwenImage21Transformer2DModel._keep_in_fp32_modules or ()))
    files = WeightFiles(paths)
    BlockStreamer(
        transformer, list(transformer.transformer_blocks), files, block_layout(files.header, transformer_block_index),
        translate=translate_transformer, compute_dtype=dtype, device=device, cast_to_model_dtype=True,
    )
    return transformer.eval()


def load_text_encoder(paths: Sequence[Path], config_dir: Path, *, device: str, dtype: Any) -> Any:
    """The Qwen3-VL-8B encoder, bound to the official shards or a ComfyUI-layout file."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration

    with init_empty_weights(include_buffers=False):
        model = Qwen3VLForConditionalGeneration(AutoConfig.from_pretrained(str(config_dir)))
    cast_parameters(model, dtype)
    files = WeightFiles(paths)
    BlockStreamer(
        model, list(model.model.language_model.layers), files, block_layout(files.header, text_encoder_layer_index),
        translate=translate_text_encoder, compute_dtype=dtype, device=device, tie=model.tie_weights,
    )
    return model.eval()


def load_rewriter(paths: Sequence[Path], config_dir: Path, *, device: str, dtype: Any) -> Any:
    """A Qwen3.5 PE rewriter as one piece (Comfy-Org's files already use the transformers layout)."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForImageTextToText

    with init_empty_weights(include_buffers=False):
        model = AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(str(config_dir)))
    cast_parameters(model, dtype)
    return stream_module(
        model, paths, translate=translate_rewriter, compute_dtype=dtype, device=device, tie=model.tie_weights,
    )


__all__ = [
    "load_rewriter", "load_text_encoder", "load_transformer", "text_encoder_layer_index",
    "transformer_block_index", "translate_rewriter", "translate_text_encoder", "translate_transformer",
]
