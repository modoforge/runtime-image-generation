"""Qwen-Image 2.1 key translation and block indexing for official and ComfyUI-layout files."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from modoforge_image_generation_qwen_image_runtime.providers import weights
from modoforge_runtime_common.block_layout import block_layout
from modoforge_runtime_common.comfy_quant import WeightFiles


def _write_safetensors(path: Path, entries: dict[str, tuple[str, list[int], int]]) -> None:
    header: dict[str, object] = {}
    offset = 0
    for name, (dtype, shape, length) in entries.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + length]}
        offset += length
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)


def test_transformer_keys_are_identity_except_fused_swiglu() -> None:
    translate = weights.translate_transformer
    assert translate("transformer_blocks.3.attn.to_q") == ("transformer_blocks.3.attn.to_q",)
    assert translate("transformer_blocks.3.attn.to_out.0") == ("transformer_blocks.3.attn.to_out.0",)
    assert translate("transformer_blocks.3.img_mlp.out") == ("transformer_blocks.3.img_mlp.out",)
    assert translate("transformer_blocks.3.img_mlp.gate_up") == (
        "transformer_blocks.3.img_mlp.gate_layer",
        "transformer_blocks.3.img_mlp.proj",
    )
    assert translate("transformer_blocks.3.img_mlp.gate_up.weight") == (
        "transformer_blocks.3.img_mlp.gate_layer.weight",
        "transformer_blocks.3.img_mlp.proj.weight",
    )
    for key in (
        "img_in.weight",
        "txt_in.text_norm.weight",
        "modulation.1.weight",
        "norm_out.linear.weight",
        "proj_out.weight",
    ):
        assert translate(key) == (key,)
    assert weights.transformer_block_index("transformer_blocks.31.attn.to_k.weight") == 31
    assert weights.transformer_block_index("modulation.1.weight") is None


def test_text_encoder_keys_regain_the_language_model_level() -> None:
    translate = weights.translate_text_encoder
    assert translate("model.layers.12.self_attn.q_proj") == (
        "model.language_model.layers.12.self_attn.q_proj",
    )
    assert translate("model.layers.12.input_layernorm.weight") == (
        "model.language_model.layers.12.input_layernorm.weight",
    )
    assert translate("model.embed_tokens") == ("model.language_model.embed_tokens",)
    assert translate("model.norm.weight") == ("model.language_model.norm.weight",)
    assert translate("model.visual.blocks.2.attn.qkv.weight") == (
        "model.visual.blocks.2.attn.qkv.weight",
    )
    assert translate("lm_head") == ("lm_head",)
    assert weights.text_encoder_layer_index("model.layers.35.mlp.up_proj.weight") == 35
    assert weights.text_encoder_layer_index("model.visual.blocks.35.attn.qkv.weight") is None
    official = "model.language_model.layers.35.mlp.up_proj.weight"
    assert translate(official) == (official,)
    assert weights.text_encoder_layer_index(official) == 35


def test_rewriter_keys_drop_the_multi_token_prediction_head() -> None:
    translate = weights.translate_rewriter
    assert translate("mtp.layers.0.mlp.down_proj.weight_scale") == ()
    assert translate("model.visual.blocks.2.attn.qkv") == ("model.visual.blocks.2.attn.qkv",)
    assert translate("lm_head") == ("lm_head",)


def test_block_layout_from_header(tmp_path: Path) -> None:
    path = tmp_path / "dit.safetensors"
    _write_safetensors(path, {
        "img_in.weight": ("BF16", [4096, 64], 100),
        "transformer_blocks.0.attn.to_q.weight": ("I8", [4096, 4096], 300),
        "transformer_blocks.0.attn.to_q.weight_scale": ("F32", [4096, 1], 10),
        "transformer_blocks.1.attn.to_q.weight": ("I8", [4096, 4096], 300),
    })
    layout = block_layout(WeightFiles([path]).header, weights.transformer_block_index)
    assert layout.total_bytes == 710
    assert layout.trunk_keys == ("img_in.weight",)
    assert layout.block_bytes == (310, 300)
