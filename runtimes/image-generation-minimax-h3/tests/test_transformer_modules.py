"""Modules this runtime puts into the diffusers transformer (requires torch + diffusers)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch.nn")
torch = pytest.importorskip("torch")

TINY = dict(
    num_attention_heads=4,
    attention_head_dim=96,
    hidden_size=384,
    num_layers=1,
    num_refiner_layers=1,
    ffn_dim=512,
    text_dim=64,
    freq_dim=64,
    time_embed_hidden_dim=64,
    time_embed_dim=32,
)


def test_row_feed_forward_equals_the_whole_sequence_and_keeps_parameter_names() -> None:
    from modoforge_image_generation_minimax_h3_runtime.providers.feed_forward import (
        FEED_FORWARD_ROWS,
        RowFeedForward,
    )

    torch.manual_seed(0)
    whole = torch.nn.Module()
    whole.net = torch.nn.ModuleList([
        torch.nn.Linear(6, 12), torch.nn.SiLU(), torch.nn.Linear(12, 6),
    ])
    states = torch.randn(2, FEED_FORWARD_ROWS // 2 + 150, 6)
    expected = whole.net[2](whole.net[1](whole.net[0](states)))
    rows_seen: list[tuple[int, ...]] = []
    whole.net[0].register_forward_hook(
        lambda _module, args, _output: rows_seen.append(tuple(args[0].shape)),
    )

    feed_forward = RowFeedForward(whole)
    output = feed_forward(states)

    assert rows_seen == [(FEED_FORWARD_ROWS, 6), (300, 6)]
    assert output.shape == expected.shape and torch.allclose(output, expected, atol=1e-6)
    assert [name for name, _ in feed_forward.named_parameters()] == [
        "net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias",
    ]


def test_adapter_transformer_keeps_the_upstream_parameters_and_takes_a_lora() -> None:
    pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3_image")
    pytest.importorskip("peft")
    from diffusers import MiniMaxH3ImageTransformer2DModel
    from modoforge_image_generation_minimax_h3_runtime.providers.curve_transformer import (
        transformer_class,
    )

    torch.manual_seed(0)
    model_class = transformer_class()
    assert model_class is transformer_class()
    assert issubclass(model_class, MiniMaxH3ImageTransformer2DModel)
    model = model_class(**TINY)
    upstream = MiniMaxH3ImageTransformer2DModel(**TINY)
    assert list(model.state_dict()) == list(upstream.state_dict())
    state = {
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.randn(4, 384),
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.randn(384, 4),
    }
    model.load_lora_adapter(state, prefix="transformer", adapter_name="style:test")
    model.set_adapters(["style:test"], [0.5])
    assert "style:test" in model.transformer_blocks[0].attn.to_q.lora_A


def test_curve_transformer_runs_offset_heads_and_float32_projections() -> None:
    pytest.importorskip("diffusers.models.transformers.transformer_minimax_h3_image")
    from modoforge_image_generation_minimax_h3_runtime.providers.curve_transformer import (
        curve_transformer_class,
        transformer_class,
    )
    from modoforge_runtime_common.block_layout import cast_parameters

    torch.manual_seed(0)
    model_class = curve_transformer_class()
    assert model_class is curve_transformer_class()
    assert issubclass(model_class, transformer_class())
    model = model_class(**TINY, adaln_curve={"rank": 8, "grid": 1025}, stack_dtype=torch.bfloat16)
    cast_parameters(model, torch.bfloat16, keep_fp32=tuple(model_class._keep_in_fp32_modules))
    assert "stack_dtype" not in model.config and model.config.num_pdd_heads == 6
    names = [name for name, _ in model.named_parameters()]
    assert [name for name in names if name.startswith("pdd_proj_out")] == [
        f"pdd_proj_out.{step}.{part}" for step in range(6) for part in ("weight", "bias")
    ]
    assert not any(name.startswith(("time_proj", "time_embedder.linear")) for name in names)

    block = model.transformer_blocks[0]
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter, dtype=torch.float32) * 0.05)
        temb = model.time_embedder(torch.tensor([0.5]))
        modulation = block.adaln_proj(temb)
        assert block.adaln_proj.linear.weight.dtype == temb.dtype == torch.float32
        assert {part.dtype for part in modulation} == {torch.bfloat16}

        first, third = model.pdd_proj_out[0], model.pdd_proj_out[2]
        assert first.weight.dtype == third.weight.dtype == torch.float32
        states = torch.randn(1, 5, 384)
        expected = torch.nn.functional.linear(
            states, first.weight + third.weight, first.bias + third.bias,
        )
        assert torch.equal(first(states), torch.nn.functional.linear(states, first.weight, first.bias))
        assert torch.allclose(third(states), expected, atol=1e-6)

        text, image = 3, 4
        positions = torch.zeros(text + image, 3, dtype=torch.float64)
        positions[:text, 0] = torch.arange(text)
        positions[text:, 0] = text
        positions[text:, 1:] = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
        inputs = dict(
            hidden_states=torch.randn(1, image, 96),
            encoder_hidden_states=torch.randn(1, text, 64, dtype=torch.bfloat16),
            timestep=torch.tensor([0.25]),
            timestep_indices=torch.zeros(text + image, dtype=torch.long),
            token_tags=torch.tensor([1] * text + [0] * image),
            position_ids=positions,
            image_indices=torch.arange(text, text + image),
            text_indices=torch.arange(text),
            return_dict=False,
        )
        outputs = [model(**inputs, pdd_step_index=step)[0] for step in range(6)]
    assert all(output.shape == (1, image, 96) and output.dtype == torch.float32 for output in outputs)
    assert all(bool(torch.isfinite(output).all()) for output in outputs)
    assert not torch.equal(outputs[0], outputs[1])
