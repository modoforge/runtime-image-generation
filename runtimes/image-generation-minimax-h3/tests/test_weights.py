"""Checkpoint key translation, block layouts and curve-shape discovery (no inference stack)."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from modoforge_image_generation_minimax_h3_runtime.providers import weights
from modoforge_runtime_common.block_layout import block_layout
from modoforge_runtime_common.comfy_quant import WeightFiles
from modoforge_runtime_common.lora import read_safetensors_header


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]]) -> None:
    header = {name: {"dtype": dtype, "shape": shape, "data_offsets": [0, 0]} for name, (dtype, shape) in tensors.items()}
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _write_sized(path: Path, sizes: dict[str, int]) -> None:
    header: dict = {}
    offset = 0
    for name, size in sizes.items():
        header[name] = {"dtype": "BF16", "shape": [size // 2], "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(offset))


def test_transformer_block_keys_map_to_diffusers_names() -> None:
    translate = weights.translate_transformer
    assert translate("blocks.3.attn.qkv_proj") == (
        "transformer_blocks.3.attn.to_q", "transformer_blocks.3.attn.to_k", "transformer_blocks.3.attn.to_v",
    )
    assert translate("blocks.3.attn.qkv_proj.weight") == (
        "transformer_blocks.3.attn.to_q.weight", "transformer_blocks.3.attn.to_k.weight",
        "transformer_blocks.3.attn.to_v.weight",
    )
    assert translate("blocks.3.attn.out_proj") == ("transformer_blocks.3.attn.to_out.0",)
    assert translate("blocks.3.attn.q_norm.weight") == ("transformer_blocks.3.attn.norm_q.weight",)
    assert translate("blocks.3.mlp.fc1") == ("transformer_blocks.3.ff.net.0.proj",)
    assert translate("blocks.3.mlp.fc2.weight") == ("transformer_blocks.3.ff.net.2.weight",)
    assert translate("blocks.3.norm2.weight") == ("transformer_blocks.3.norm2.weight",)
    assert translate("blocks.3.adaln_proj.linear.bias") == ("transformer_blocks.3.adaln_proj.linear.bias",)
    assert translate("token_refiner.blocks.1.mlp.fc1.weight") == ("token_refiner.refiner_blocks.1.ff.net.0.proj.weight",)
    assert translate("token_refiner.blocks.0.attn.qkv_proj") == (
        "token_refiner.refiner_blocks.0.attn.to_q", "token_refiner.refiner_blocks.0.attn.to_k",
        "token_refiner.refiner_blocks.0.attn.to_v",
    )


def test_transformer_trunk_keys_and_unknowns() -> None:
    translate = weights.translate_transformer
    assert translate("adaln_t_table") == ("time_embedder.table",)
    assert translate("video_patch_proj.weight") == ("proj_in.weight",)
    assert translate("condition_proj.weight") == ("context_embedder.weight",)
    assert translate("condition_proj") == ("context_embedder",)
    assert translate("final_layer.norm.weight") == ("norm_out.norm.weight",)
    assert translate("final_layer.adaln_proj.linear.weight") == ("norm_out.linear.weight",)
    assert translate("rope.inv_freq") == ("rope.inv_freq",)
    assert translate("blocks.3.attn.comfy_attention.config") == ()
    assert translate("something.else") == ()
    # The image model has no audio stream.
    assert translate("audio_patch_proj.weight") == () and translate("final_layer.audio_out.weight") == ()


def test_fused_output_heads_split_into_one_head_per_step() -> None:
    translate = weights.translate_transformer
    heads = tuple(f"pdd_proj_out.{step}" for step in range(6))
    assert translate("final_layer.video_out.weight") == tuple(f"{head}.weight" for head in heads)
    assert translate("final_layer.video_out.bias") == tuple(f"{head}.bias" for head in heads)
    assert translate("final_layer.video_out") == heads


def test_swiglu_rows_are_swapped_only_for_fc1() -> None:
    assert weights.reorder_transformer("blocks.7.mlp.fc1") == ((14336, 28672), (0, 14336))
    assert weights.reorder_transformer("token_refiner.blocks.0.mlp.fc1.weight") == ((14336, 28672), (0, 14336))
    assert weights.reorder_transformer("blocks.7.mlp.fc2") is None
    assert weights.reorder_transformer("blocks.7.attn.qkv_proj") is None
    assert weights.reorder_transformer("final_layer.video_out.weight") is None


def test_text_encoder_keys_map_to_transformers_names() -> None:
    translate = weights.translate_text_encoder
    # Comfy-Org layout
    assert translate("model.layers.12.self_attn.q_proj") == ("model.language_model.layers.12.self_attn.q_proj",)
    assert translate("model.layers.12.input_layernorm.weight") == ("model.language_model.layers.12.input_layernorm.weight",)
    assert translate("model.embed_tokens.weight") == ("model.language_model.embed_tokens.weight",)
    # The NVFP4 file quantizes the embedding table: its module prefix maps like any quantized Linear's.
    assert translate("model.embed_tokens") == ("model.language_model.embed_tokens",)
    assert translate("visual.blocks.2.attn.qkv.weight") == ("model.visual.blocks.2.attn.qkv.weight",)
    assert translate("model.norm.weight") == ()
    assert translate("lm_head.weight") == ()
    # official transformers layout: same targets, layers past the conditioning tap are dropped
    assert translate("model.language_model.layers.12.self_attn.q_proj.weight") == (
        "model.language_model.layers.12.self_attn.q_proj.weight",
    )
    assert translate("model.language_model.embed_tokens.weight") == ("model.language_model.embed_tokens.weight",)
    assert translate("model.visual.blocks.2.attn.qkv.weight") == ("model.visual.blocks.2.attn.qkv.weight",)
    assert translate("model.language_model.norm.weight") == ()
    assert translate("model.language_model.layers.49.mlp.up_proj.weight") != ()
    assert translate("model.language_model.layers.50.mlp.up_proj.weight") == ()
    assert translate("model.layers.63.mlp.up_proj.weight") == ()
    assert translate("model.layers.2.mlp.up_proj.weight", keep_layers=2) == ()
    assert weights.text_encoder_layer_index("model.layers.49.mlp.up_proj.weight") == 49
    assert weights.text_encoder_layer_index("model.language_model.layers.63.mlp.up_proj.weight") == 63
    assert weights.text_encoder_layer_index("visual.blocks.49.attn.qkv.weight") is None


def test_official_shards_layout_stops_at_the_conditioning_tap(tmp_path: Path) -> None:
    """The 64-layer official checkpoint budgets and loads like Comfy-Org's 50-layer cut."""
    first, second = tmp_path / "model-00001-of-00002.safetensors", tmp_path / "model-00002-of-00002.safetensors"
    _write_sized(first, {
        "model.language_model.embed_tokens.weight": 40,
        **{f"model.language_model.layers.{index}.mlp.up_proj.weight": 10 for index in range(0, 3)},
        "model.visual.blocks.0.attn.qkv.weight": 7,
    })
    _write_sized(second, {
        **{f"model.language_model.layers.{index}.mlp.up_proj.weight": 10 for index in range(3, 6)},
        "model.language_model.norm.weight": 5,
        "lm_head.weight": 40,
    })
    header = WeightFiles([first, second]).header
    layout = weights.text_encoder_layout(header, keep_layers=4)
    assert layout.blocks == 4 and layout.block_bytes == (10, 10, 10, 10)
    assert set(layout.trunk_keys) == {"model.language_model.embed_tokens.weight", "model.visual.blocks.0.attn.qkv.weight"}
    assert layout.trunk_bytes == 47 and layout.total_bytes == 47 + 40
    # the full stack is still visible when nothing is cut
    assert weights.text_encoder_layout(header, keep_layers=6).blocks == 6


def test_curve_shape_is_read_from_the_header(tmp_path: Path) -> None:
    transformer = tmp_path / "pruned.safetensors"
    _write_safetensors(transformer, {"adaln_t_table": ("F32", [1025, 8]), "rope.inv_freq": ("F32", [16])})
    header, _ = read_safetensors_header(transformer)
    assert weights.transformer_curve(header) == {"rank": 8, "grid": 1025}
    with pytest.raises(ValueError, match="not a pruned"):
        weights.transformer_curve({"rope.inv_freq": {"shape": [16]}})


def test_transformer_block_index_separates_refiner_and_trunk() -> None:
    header = {
        "adaln_t_table": {"data_offsets": [0, 100]},
        "token_refiner.blocks.0.mlp.fc1.weight": {"data_offsets": [100, 150]},
        "final_layer.video_out.weight": {"data_offsets": [150, 170]},
        "blocks.0.attn.qkv_proj.weight": {"data_offsets": [170, 470]},
        "blocks.0.attn.qkv_proj.weight_scale": {"data_offsets": [470, 480]},
        "blocks.1.attn.qkv_proj.weight": {"data_offsets": [480, 780]},
    }
    layout = block_layout(header, weights.transformer_block_index)
    assert layout.trunk_keys == ("adaln_t_table", "token_refiner.blocks.0.mlp.fc1.weight", "final_layer.video_out.weight")
    assert layout.trunk_bytes == 170 and layout.block_bytes == (310, 300)
    assert layout.block_keys[0] == ("blocks.0.attn.qkv_proj.weight", "blocks.0.attn.qkv_proj.weight_scale")


def test_official_transformer_shards_index_their_main_stack() -> None:
    header = {
        "proj_in.weight": {"data_offsets": [0, 100]},
        "token_refiner.refiner_blocks.0.ff.net.2.weight": {"data_offsets": [100, 150]},
        "pdd_proj_out.5.weight": {"data_offsets": [150, 160]},
        "transformer_blocks.0.attn.to_q.weight": {"data_offsets": [160, 460]},
        "transformer_blocks.1.attn.to_q.weight": {"data_offsets": [460, 760]},
    }
    layout = block_layout(header, weights.diffusers_transformer_block_index)
    assert layout.trunk_keys == ("proj_in.weight", "token_refiner.refiner_blocks.0.ff.net.2.weight", "pdd_proj_out.5.weight")
    assert layout.block_bytes == (300, 300)
