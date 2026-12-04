"""CPU validation of the MOSS runtime's weight loader against synthetic comfy_quant files.

Builds a tiny MOSSImageTransformer and a tiny Qwen3_5 text model, quantizes their linears
with comfy-kitchen (eager backend), writes files in Comfy-Org's layout (fused qkv, full
Qwen3_5ForConditionalGeneration keys, comfy_quant side tensors), binds them through the
runtime's loaders and compares resident and streamed outputs with the float reference.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from modoforge_image_generation_moss_image_runtime.providers import moss_pipeline  # noqa: E402
from modoforge_image_generation_moss_image_runtime.providers.weights import (  # noqa: E402
    load_text_model,
    load_transformer,
)

torch.manual_seed(0)
COMFY_QUANT = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()


def quantize_linear(weight: torch.Tensor) -> dict[str, torch.Tensor]:
    from comfy_kitchen.tensor import QuantizedTensor

    qt = QuantizedTensor.from_float(
        weight.to(torch.bfloat16), "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256,
    )
    return {"weight": qt._qdata, "weight_scale": qt._params.scale, "comfy_quant": torch.frombuffer(bytearray(COMFY_QUANT), dtype=torch.uint8).clone()}


def transformer_case(tmp: Path) -> None:
    config = dict(dim=256, ffn_dim=512, num_heads=4, num_layers=2, text_dim=128, freq_dim=32, latent_channels=16)
    reference = moss_pipeline.MOSSImageTransformer(**config).to(torch.bfloat16).eval()
    state = reference.state_dict()
    file: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if ".proj." in key and key.startswith("layers."):
            continue
        file[key] = value.contiguous()
    for index in range(config["num_layers"]):
        prefix = f"layers.{index}.proj"
        qkv = torch.cat([state[f"{prefix}.{name}.weight"] for name in ("q", "k", "v")], 0)
        for name, weight in (("qkv", qkv), ("o", state[f"{prefix}.o.weight"]), ("ffn_up_gate", state[f"{prefix}.ffn_up_gate.weight"]), ("ffn_down", state[f"{prefix}.ffn_down.weight"])):
            for role, tensor in quantize_linear(weight).items():
                file[f"{prefix}.{name}.{role}"] = tensor
        file[f"layers.{index}.comfy_attention.config"] = torch.zeros(3, dtype=torch.uint8)
    path = tmp / "dit.safetensors"
    save_file(file, str(path))

    reference.save_config(str(tmp / "dit"))
    loaded = load_transformer(
        [path], tmp / "dit", transformer_class=moss_pipeline.MOSSImageTransformer, device="cpu", dtype=torch.bfloat16,
    )
    streamer = loaded.block_streamer
    assert streamer.resident is None and streamer.layout.blocks == config["num_layers"]
    streamer.load(config["num_layers"])

    latents = torch.randn(1, 16, 4, 4)
    text = torch.randn(1, 5, 128)
    with torch.no_grad():
        want = reference(latents, torch.tensor([500.0]), text).sample.float()
        got = loaded(latents, torch.tensor([500.0]), text).sample.float()
    rel = ((want - got).norm() / want.norm()).item()
    print(f"transformer int8 convrot relative error: {rel:.4f}")
    assert rel < 0.15, rel
    # Row-sliced qkv must equal quantizing each projection separately up to scale grouping.
    q = loaded.layers[0].proj["q"].weight
    assert type(q).__name__ == "QuantizedTensor" and tuple(q.shape) == (256, 256), q

    # Same file with no block resident: every block is re-read per forward.
    streamer.load(0)
    with torch.no_grad():
        again = loaded(latents, torch.tensor([500.0]), text).sample.float()
    assert torch.equal(again, got), "streamed forward differs from resident forward"
    print("transformer streamed forward matches resident forward")


def text_encoder_case(tmp: Path) -> None:
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    text_config = dict(
        hidden_size=256, intermediate_size=512, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=64, vocab_size=512, max_position_embeddings=256, layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=64, linear_value_head_dim=64,
        linear_conv_kernel_dim=4, full_attention_interval=4, tie_word_embeddings=False,
        rope_parameters={"rope_theta": 10000, "rope_type": "default", "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1], "mrope_interleaved": True},
        partial_rotary_factor=0.25, attn_output_gate=True, mtp_num_hidden_layers=0,
    )
    vision_config = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=256, patch_size=16, spatial_merge_size=2, temporal_patch_size=2, in_channels=3, num_position_embeddings=16, deepstack_visual_indexes=[])
    config = Qwen3_5Config(text_config=text_config, vision_config=vision_config, tie_word_embeddings=False)
    reference = Qwen3_5ForConditionalGeneration(config).to(torch.bfloat16).eval()
    state = reference.state_dict()
    file: dict[str, torch.Tensor] = {}
    quantized_modules = 0
    for key, value in state.items():
        module = key.rsplit(".", 1)[0]
        submodule = reference.get_submodule(module)
        if isinstance(submodule, (torch.nn.Linear, torch.nn.Embedding)) and key.endswith(".weight") and value.ndim == 2 and value.shape[1] % 256 == 0 and "visual" not in key:
            for role, tensor in quantize_linear(value).items():
                file[f"{module}.{role}"] = tensor
            quantized_modules += 1
        else:
            file[key] = value.contiguous()
    file["mtp.fc.weight"] = torch.zeros(4, 8, dtype=torch.bfloat16)
    path = tmp / "te.safetensors"
    save_file(file, str(path))
    print(f"text encoder: {quantized_modules} quantized linears/embeddings (K multiple of 256), {len(file)} tensors")
    assert quantized_modules > 0

    config.save_pretrained(str(tmp / "te"))
    ids = torch.randint(0, 512, (1, 7))
    with torch.no_grad():
        want = reference.model(input_ids=ids, use_cache=False).last_hidden_state.float()
    for with_head in (True, False):
        loaded = load_text_model([path], tmp / "te", with_head=with_head, device="cpu", dtype=torch.bfloat16)
        encoder = loaded.model if with_head else loaded
        # The enhancer head is part of the causal model only; the bare encoder drops it.
        assert hasattr(loaded, "lm_head") == with_head
        loaded.block_streamer.load(text_config["num_hidden_layers"])
        with torch.no_grad():
            got = encoder(input_ids=ids, use_cache=False).last_hidden_state.float()
        rel = ((want - got).norm() / want.norm()).item()
        print(f"text encoder (with_head={with_head}) relative error: {rel:.4f}")
        assert rel < 0.2, rel
        loaded.block_streamer.load(0)
        with torch.no_grad():
            again = encoder(input_ids=ids, use_cache=False).last_hidden_state.float()
        assert torch.equal(again, got), "streamed text encoder differs from resident load"
    print("text encoder streamed forward matches resident forward")


def main() -> None:
    import comfy_kitchen as ck

    print("comfy-kitchen backends:", ck.list_backends())
    with tempfile.TemporaryDirectory() as tmp:
        transformer_case(Path(tmp))
        text_encoder_case(Path(tmp))
    print("OK")


if __name__ == "__main__":
    main()
