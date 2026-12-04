"""Published FLUX weight files -> the runtime's module trees.

Transformers: the official diffusers shards already use the diffusers names; BFL's
comfy-kitchen files (FLUX 3 INT8 ConvRot / NVFP4) use the original BFL layout, which
``translate_flux3_transformer`` maps the way diffusers' single-file converter does.
Text encoders: the pipelines read a handful of hidden states, so each encoder is built with
``keep_layers`` decoder layers and only those layers' tensors are read, from the official
HF shards, the abliterated shards or Comfy-Org's mixed-precision files alike. FLUX 3 encodes
text only, so its Qwen3-VL loads as the bare text model without the vision tower.

Both model kinds are block stacks behind a ``BlockStreamer``: the loaders only build the
module shell and bind it to its files; weights reach the device when the pipeline reaches
the model. Key translation and block indexing are pure Python; torch is imported inside the
loaders.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from modoforge_runtime_common.block_layout import BlockLayout, block_layout, cast_parameters
from modoforge_runtime_common.block_stream import BlockStreamer, same_names, stream_module
from modoforge_runtime_common.comfy_quant import WeightFiles, swap_halves

from modoforge_image_generation_flux_runtime.manifest import FAMILY_FLUX2, FAMILY_FLUX3

MODEL_TYPE_QWEN3 = "qwen3"
MODEL_TYPE_QWEN3_VL = "qwen3_vl"

_PARAMETER_SUFFIXES = (".weight", ".bias", ".scale")
_TEXT_LAYER = re.compile(r"^layers\.(?P<index>\d+)\.")
_FLUX2_DOUBLE = re.compile(r"^transformer_blocks\.(?P<index>\d+)\.")
_FLUX2_SINGLE = re.compile(r"^single_transformer_blocks\.(?P<index>\d+)\.")
_FLUX3_BLOCK = re.compile(r"^(?P<stack>txt_mode_blocks|mode_blocks\.image|mode_blocks\.image_cond|single_transformer_blocks)\.(?P<index>\d+)\.")
FLUX3_MODE_STACKS = ("txt_mode_blocks", "mode_blocks.image", "mode_blocks.image_cond")

# BFL FLUX 3 layout -> diffusers ``Flux3Transformer2DModel`` (diffusers' single-file converter).
_FLUX3_EXACT = {
    "txt_in": "context_embedder",
    "time_in.in_layer": "timestep_embedder.linear_1",
    "time_in.out_layer": "timestep_embedder.linear_2",
    "ref_time_in.in_layer": "target_timestep_embedder.linear_1",
    "ref_time_in.out_layer": "target_timestep_embedder.linear_2",
    "final_layer.image.linear": "proj_out",
    "final_layer.image.adaLN_modulation.1": "norm_out.linear",
}
_FLUX3_PREFIXES = (
    ("emb_in.", "x_embedders."),
    ("content_mode_blocks.", "mode_blocks."),
    ("single_blocks.", "single_transformer_blocks."),
)
_FLUX3_LEAVES = (
    (".q_proj", ".attn.to_q"), (".k_proj", ".attn.to_k"), (".v_proj", ".attn.to_v"), (".attn_out", ".attn.to_out.0"),
    (".norm.query_norm", ".attn.norm_q"), (".norm.key_norm", ".attn.norm_k"),
    (".mlp_in", ".ff.linear_in"), (".mlp_out", ".ff.linear_out"), (".lin", ".linear"),
)
# Training-only REPA projection heads shipped in some BFL checkpoints.
_FLUX3_DROPPED = ("repa_projectors.",)
# The INT8 ConvRot files fuse the attention projections into one GEMM, rows ordered q, k, v.
_FLUX3_FUSED_QKV = ".qkv"
_FLUX3_QKV_TARGETS = ("to_q", "to_k", "to_v")
FLUX3_BFL_MARKER = "single_blocks."
FLUX3_ADALN_MODULE = "final_layer.image.adaLN_modulation.1"


def _split_parameter(key: str) -> tuple[str, str]:
    """``module.weight`` -> (``module``, ``.weight``); a quantized module prefix has no suffix."""
    for suffix in _PARAMETER_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], ".weight" if suffix == ".scale" else suffix
    return key, ""


def translate_flux3_transformer(key: str) -> tuple[str, ...]:
    """BFL FLUX 3 key (or quantized module prefix) -> ``Flux3Transformer2DModel`` names."""
    module, suffix = _split_parameter(key)
    if module.startswith(_FLUX3_DROPPED):
        return ()
    if module in _FLUX3_EXACT:
        return (f"{_FLUX3_EXACT[module]}{suffix}",)
    for old, new in _FLUX3_PREFIXES:
        if module.startswith(old):
            module = new + module[len(old):]
            break
    if module.endswith(_FLUX3_FUSED_QKV):
        stem = module[: -len(_FLUX3_FUSED_QKV)]
        return tuple(f"{stem}.attn.{target}{suffix}" for target in _FLUX3_QKV_TARGETS)
    for old, new in _FLUX3_LEAVES:
        if module.endswith(old):
            module = module[: -len(old)] + new
            break
    return (f"{module}{suffix}",)


def reorder_flux3_transformer(key: str, *, rows: int) -> Sequence[tuple[int, int]] | None:
    """BFL stores the output modulation as ``[shift; scale]``; diffusers wants ``[scale; shift]``."""
    module, _suffix = _split_parameter(key)
    return swap_halves(rows) if module == FLUX3_ADALN_MODULE else None


def translate_text_encoder(key: str, *, keep_layers: int) -> tuple[str, ...]:
    """Qwen3 / Qwen3-VL file key -> bare text model names (``layers.N``, ``embed_tokens``, ``norm``).

    Accepts the transformers layouts (``model.layers.N``, ``model.language_model.layers.N``)
    and the Comfy-Org layout (``model.layers.N`` for Qwen3-VL too). Drops the vision tower,
    ``lm_head`` and every decoder layer at or beyond ``keep_layers``.
    """
    name = key[len("model."):] if key.startswith("model.") else key
    if name.startswith("language_model."):
        name = name[len("language_model."):]
    if name.startswith(("visual.", "lm_head")):
        return ()
    match = _TEXT_LAYER.match(name)
    if match is not None and int(match.group("index")) >= keep_layers:
        return ()
    return (name,)


def translate_upsampler(key: str) -> tuple[str, ...]:
    """Qwen3.5 files use the transformers layout; the multi-token-prediction head is not part of the model."""
    return () if key.startswith("mtp.") else (key,)


def text_layer_index(key: str) -> int | None:
    match = _TEXT_LAYER.match(key)
    return int(match.group("index")) if match else None


def flux2_block_index(key: str, *, num_layers: int) -> int | None:
    """Execution order of ``Flux2Transformer2DModel``: double-stream blocks, then single-stream blocks."""
    double = _FLUX2_DOUBLE.match(key)
    if double:
        return int(double.group("index"))
    single = _FLUX2_SINGLE.match(key)
    return num_layers + int(single.group("index")) if single else None


def flux3_block_index(key: str, *, num_layers: int) -> int | None:
    """Execution order of ``Flux3Transformer2DModel``: txt, image and image_cond mode blocks, then single blocks."""
    match = _FLUX3_BLOCK.match(key)
    if match is None:
        return None
    stack, index = match.group("stack"), int(match.group("index"))
    if stack == "single_transformer_blocks":
        return len(FLUX3_MODE_STACKS) * num_layers + index
    return FLUX3_MODE_STACKS.index(stack) * num_layers + index


def translated_layout(
    header: dict[str, dict[str, Any]], translate: Callable[[str], tuple[str, ...]], index_of: Callable[[str], int | None],
) -> BlockLayout:
    """Block layout over the model's names: dropped keys leave the header, split keys index by their first target."""
    kept = {key: entry for key, entry in header.items() if translate(key)}
    return block_layout(kept, lambda key: index_of(translate(key)[0]))


def load_transformer(paths: Sequence[Path], config_dir: Path, *, family: str, device: str, dtype: Any) -> Any:
    """The family's DiT, built from its diffusers config and bound to official shards or a BFL comfy-kitchen file."""
    import diffusers
    from accelerate import init_empty_weights

    files = WeightFiles(paths)
    if family == FAMILY_FLUX2:
        transformer_class = diffusers.Flux2Transformer2DModel
        translate: Callable[[str], tuple[str, ...]] = same_names
        reorder = None
    elif family == FAMILY_FLUX3:
        transformer_class = diffusers.Flux3Transformer2DModel
        bfl = any(key.startswith(FLUX3_BFL_MARKER) for key in files.header)
        translate = translate_flux3_transformer if bfl else same_names
        reorder = None
    else:
        raise ValueError(f"unknown FLUX family {family!r}")
    config = transformer_class.load_config(str(config_dir))
    num_layers = int(config["num_layers"])
    if family == FAMILY_FLUX2:
        index_of = partial(flux2_block_index, num_layers=num_layers)
    else:
        index_of = partial(flux3_block_index, num_layers=num_layers)
        if translate is translate_flux3_transformer:
            inner_dim = int(config["num_attention_heads"]) * int(config["attention_head_dim"])
            reorder = partial(reorder_flux3_transformer, rows=2 * inner_dim)
    with init_empty_weights(include_buffers=False):
        transformer = transformer_class.from_config(config)
    cast_parameters(transformer, dtype, keep_fp32=tuple(getattr(transformer_class, "_keep_in_fp32_modules", None) or ()))
    BlockStreamer(
        transformer, _transformer_blocks(transformer, family), files,
        translated_layout(files.header, translate, index_of), translate=translate, reorder=reorder,
        compute_dtype=dtype, device=device, cast_to_model_dtype=True,
    )
    return transformer.eval()


def _transformer_blocks(transformer: Any, family: str) -> list[Any]:
    if family == FAMILY_FLUX2:
        return [*transformer.transformer_blocks, *transformer.single_transformer_blocks]
    return [
        *transformer.txt_mode_blocks, *transformer.mode_blocks["image"], *transformer.mode_blocks["image_cond"],
        *transformer.single_transformer_blocks,
    ]


def load_text_encoder(
    paths: Sequence[Path], config_dir: Path, *, model_type: str, keep_layers: int, device: str, dtype: Any,
) -> Any:
    """The text model truncated to ``keep_layers`` decoder layers, bound to its files.

    ``qwen3`` -> ``Qwen3Model``; ``qwen3_vl`` -> ``Qwen3VLTextModel`` (FLUX 3 never feeds the
    encoder pixels).
    """
    import transformers
    from accelerate import init_empty_weights

    config = transformers.AutoConfig.from_pretrained(str(config_dir))
    if model_type == MODEL_TYPE_QWEN3:
        model_class = transformers.Qwen3Model
    elif model_type == MODEL_TYPE_QWEN3_VL:
        model_class = transformers.Qwen3VLTextModel
        config = config.text_config
    else:
        raise ValueError(f"unknown text encoder model type {model_type!r}")
    config.num_hidden_layers = keep_layers
    translate = partial(translate_text_encoder, keep_layers=keep_layers)
    with init_empty_weights(include_buffers=False):
        model = model_class._from_config(config, dtype=dtype)
    cast_parameters(model, dtype)
    files = WeightFiles(paths)
    BlockStreamer(
        model, list(model.layers), files, translated_layout(files.header, translate, text_layer_index),
        translate=translate, compute_dtype=dtype, device=device, cast_to_model_dtype=True,
    )
    return model.eval()


def load_upsampler(paths: Sequence[Path], config_dir: Path, *, device: str, dtype: Any) -> Any:
    """The Qwen3.5 prompt upsampler as one piece: it generates token by token, so it only runs whole."""
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForImageTextToText

    config = AutoConfig.from_pretrained(str(config_dir))
    with init_empty_weights(include_buffers=False):
        model = AutoModelForImageTextToText.from_config(config)
    cast_parameters(model, dtype)
    return stream_module(
        model, paths, translate=translate_upsampler, compute_dtype=dtype, device=device, tie=model.tie_weights,
    )


__all__ = [
    "FLUX3_MODE_STACKS", "MODEL_TYPE_QWEN3", "MODEL_TYPE_QWEN3_VL", "flux2_block_index", "flux3_block_index",
    "load_text_encoder", "load_transformer", "load_upsampler", "reorder_flux3_transformer", "text_layer_index",
    "translate_flux3_transformer", "translate_text_encoder", "translate_upsampler", "translated_layout",
]
