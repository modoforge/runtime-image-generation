from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from modoforge_image_generation_minimax_h3_runtime import manifest
from modoforge_image_generation_minimax_h3_runtime.errors import InvalidArgumentError
from modoforge_image_generation_minimax_h3_runtime.providers import canvas, lora
from modoforge_runtime_common.lora import LoraRecord, LoraSource

# -- canvas -----------------------------------------------------------------

def test_presets_sit_on_the_canvas_grid_inside_the_working_range() -> None:
    assert set(canvas.PRESETS) == set(manifest.RESOLUTION_TIERS)
    for tier, presets in canvas.PRESETS.items():
        assert set(presets) == set(manifest.ASPECT_RATIOS)
        for ratio, (width, height) in presets.items():
            assert width % 32 == 0 and height % 32 == 0, (tier, ratio)
            # Every preset is generated at its own size: none falls below the generation floor.
            assert manifest.MIN_GENERATION_PIXELS <= width * height <= manifest.MAX_CANVAS_PIXELS
            assert canvas.generation_canvas(height, width) == (height, width)
            numerator, denominator = (int(part) for part in ratio.split(":"))
            assert abs(width / height - numerator / denominator) < 0.05 * numerator / denominator
            mirrored = presets[f"{denominator}:{numerator}"]
            assert mirrored == (height, width)
    assert canvas.preset_canvas("16:9", "4K") == (3072, 5472)
    assert canvas.preset_canvas("9:16", "2K") == (2752, 1536)
    assert canvas.preset_canvas("21:9", "2K") == (1344, 3136)
    with pytest.raises(InvalidArgumentError):
        canvas.preset_canvas("5:4", "2K")
    with pytest.raises(InvalidArgumentError):
        canvas.preset_canvas("1:1", "1K")


def test_canvas_resolution_and_validation() -> None:
    resolve = canvas.resolve_canvas
    blank = {"height": None, "width": None, "aspect_ratio": None, "resolution_tier": None}
    assert resolve(**blank, has_references=False) == ((2048, 2048), 2048 * 2048)
    assert resolve(**{**blank, "resolution_tier": "4K"}, has_references=False) == ((4096, 4096), 4096 * 4096)
    assert resolve(**blank, has_references=True) == (None, 2048 * 2048)
    assert resolve(**{**blank, "resolution_tier": "4K"}, has_references=True) == (None, 4096 * 4096)
    assert resolve(**{**blank, "aspect_ratio": "4:3"}, has_references=True) == ((1792, 2400), 2048 * 2048)
    assert resolve(**{**blank, "height": 1024, "width": 768}, has_references=False) == ((1024, 768), 2048 * 2048)
    assert canvas.validate_canvas(None, None) is None
    assert canvas.validate_canvas(2688, 6272) == (2688, 6272)
    for height, width in ((1024, None), (1000, 1024), (0, 1024), (-32, 1024), (4096, 8192)):
        with pytest.raises(InvalidArgumentError):
            canvas.validate_canvas(height, width)
    with pytest.raises(InvalidArgumentError):
        resolve(**{**blank, "height": 1024, "width": 1024, "aspect_ratio": "1:1"}, has_references=False)
    with pytest.raises(InvalidArgumentError):
        resolve(**{**blank, "resolution_tier": "8K"}, has_references=False)


def test_edit_canvas_follows_the_first_reference() -> None:
    megapixels = 2048 * 2048
    assert canvas.reference_canvas(1024, 1024, megapixels) == (2048, 2048)
    assert canvas.reference_canvas(4000, 3000, megapixels) == (1760, 2368)
    assert canvas.reference_canvas(3000, 4000, megapixels) == (2368, 1760)
    assert canvas.reference_canvas(1920, 1080, 4096 * 4096) == (3072, 5472)
    height, width = canvas.reference_canvas(301, 977, megapixels)
    assert height % 32 == 0 and width % 32 == 0 and abs(height * width - megapixels) < 0.02 * megapixels
    # A sliver still gets a canvas the model can pack.
    assert canvas.reference_canvas(100000, 10, megapixels)[0] == 32


def test_pipeline_resize_rules() -> None:
    # A request below the generation floor is denoised at the floor in its own ratio.
    assert canvas.generation_canvas(1024, 1024) == (2048, 2048)
    assert canvas.generation_canvas(1024, 1536) == (1664, 2496)
    assert canvas.generation_canvas(4096, 4096) == (4096, 4096)
    # A reference keeps its pixels while its short edge is inside the bounds.
    assert canvas.bounded_size(1536, 1200, manifest.REFERENCE_SHORT_EDGE) == (1536, 1200)
    assert canvas.bounded_size(800, 600, manifest.REFERENCE_SHORT_EDGE) == (1376, 1024)
    assert canvas.bounded_size(6000, 4000, manifest.REFERENCE_SHORT_EDGE) == (3072, 2048)
    # The conditioner always reads it at a short edge of 1024.
    assert canvas.bounded_size(6000, 4000, manifest.VISION_SHORT_EDGE) == (1536, 1024)
    assert canvas.bounded_size(1024, 2048, manifest.VISION_SHORT_EDGE) == (1024, 2048)
    assert canvas.request_pixels((1024, 1024), ()) == (2048 * 2048, (), ())
    assert canvas.request_pixels((3072, 5472), [(800, 600), (6000, 4000)]) == (
        3072 * 5472, (1376 * 1024, 3072 * 2048), (1376 * 1024, 1536 * 1024),
    )


def test_reference_limits() -> None:
    canvas.validate_references(tuple(Path(f"/refs/{index}.png") for index in range(16)))
    with pytest.raises(InvalidArgumentError):
        canvas.validate_references(tuple(Path(f"/refs/{index}.png") for index in range(17)))


# -- lora -------------------------------------------------------------------

def test_lora_selection_parsing() -> None:
    assert lora.parse_lora_selection("style:0.7") == lora.LoraSelection("style", 0.7)
    assert lora.parse_lora_selection("style") == lora.LoraSelection("style", 1.0)
    assert lora.parse_lora_selections(None) == ()
    assert lora.parse_lora_selections(["a", {"id": "b", "scale": 2}]) == (
        lora.LoraSelection("a", 1.0), lora.LoraSelection("b", 2.0),
    )
    for bad in ([":0.5"], ["a:x"], ["a", "a"], [{"id": "a", "scale": True}], [3], ["a", "b", "c", "d", "e"]):
        with pytest.raises(InvalidArgumentError):
            lora.parse_lora_selections(bad)


def test_target_classification_and_analysis() -> None:
    assert lora.classify_target("transformer.transformer_blocks.3.attn.to_q") == "attention"
    assert lora.classify_target("diffusion_model.blocks.3.attn.qkv_proj") == "attention"
    assert lora.classify_target("transformer.transformer_blocks.3.ff.net.0.proj") == "mlp"
    assert lora.classify_target("diffusion_model.blocks.3.mlp.fc1") == "mlp"
    assert lora.classify_target("transformer.transformer_blocks.3.adaln_proj.linear") == "adaln"
    assert lora.classify_target("transformer.norm_out.linear") == "adaln"
    assert lora.classify_target("transformer.time_embedder.linear_1") == "time_embedder"
    assert lora.classify_target("transformer.pdd_proj_out.2") == "other"
    assert lora.classify_target("diffusion_model.final_layer.video_out") == "other"
    header = {
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": {"shape": [128, 5376]},
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": {"shape": [7168, 128]},
        "transformer.transformer_blocks.7.ff.net.2.lora_A.weight": {"shape": [128, 14336]},
        "transformer.transformer_blocks.7.ff.net.2.lora_B.weight": {"shape": [5376, 128]},
    }
    analysis = lora.analyze_lora(header)
    assert analysis.format == "peft" and analysis.rank == 128 and analysis.targets == ("attention", "mlp")
    assert analysis.details == {"module_count": 2, "block_count": 2}


def test_comfy_layout_normalization() -> None:
    rng = np.random.default_rng(0)
    shared_a = rng.normal(size=(2, 5)).astype(np.float32)
    stacked_b = rng.normal(size=(9, 2)).astype(np.float32)
    concat_a = rng.normal(size=(6, 5)).astype(np.float32)
    block_b = np.zeros((9, 6), dtype=np.float32)
    for part in range(3):
        block_b[part * 3:(part + 1) * 3, part * 2:(part + 1) * 2] = rng.normal(size=(3, 2))
    fc1_a = rng.normal(size=(2, 5)).astype(np.float32)
    fc1_b = rng.normal(size=(8, 2)).astype(np.float32)

    normalized = lora.normalize_state_dict(
        {
            "diffusion_model.blocks.2.attn.qkv_proj.lora_A.weight": shared_a,
            "diffusion_model.blocks.2.attn.qkv_proj.lora_B.weight": stacked_b,
            "diffusion_model.blocks.5.attn.qkv_proj.lora_A.weight": concat_a,
            "diffusion_model.blocks.5.attn.qkv_proj.lora_B.weight": block_b,
            "diffusion_model.blocks.5.attn.qkv_proj.alpha": np.array(3.0, dtype=np.float32),
            "diffusion_model.blocks.5.mlp.fc1.lora_A.weight": fc1_a,
            "diffusion_model.blocks.5.mlp.fc1.lora_B.weight": fc1_b,
            "diffusion_model.blocks.5.mlp.fc1.alpha": np.array(1.0, dtype=np.float32),
            "diffusion_model.token_refiner.blocks.1.attn.out_proj.lora_A.weight": shared_a,
            "diffusion_model.token_refiner.blocks.1.attn.out_proj.lora_B.weight": stacked_b,
        },
        {},
    )
    b2 = "transformer.transformer_blocks.2.attn."
    b5 = "transformer.transformer_blocks.5."
    assert set(normalized) == {
        f"{b2}{name}.lora_{kind}.weight" for name in ("to_q", "to_k", "to_v") for kind in ("A", "B")
    } | {
        f"{b5}attn.{name}.lora_{kind}.weight" for name in ("to_q", "to_k", "to_v") for kind in ("A", "B")
    } | {f"{b5}ff.net.0.proj.lora_{kind}.weight" for kind in ("A", "B")} | {
        f"transformer.token_refiner.refiner_blocks.1.attn.to_out.0.lora_{kind}.weight" for kind in ("A", "B")
    }
    np.testing.assert_array_equal(normalized[f"{b2}to_k.lora_A.weight"], shared_a)
    np.testing.assert_array_equal(normalized[f"{b2}to_v.lora_B.weight"], stacked_b[6:9])
    # Block-diagonal split keeps each head's own rank-2 factors and folds alpha 3 / rank 6 = 0.5.
    np.testing.assert_array_equal(normalized[f"{b5}attn.to_k.lora_A.weight"], concat_a[2:4])
    np.testing.assert_allclose(normalized[f"{b5}attn.to_k.lora_B.weight"], block_b[3:6, 2:4] * 0.5)
    # Full product is preserved: (B_block @ A_concat)[k rows] == B_k @ A_k.
    np.testing.assert_allclose(
        normalized[f"{b5}attn.to_k.lora_B.weight"] @ normalized[f"{b5}attn.to_k.lora_A.weight"],
        (block_b @ concat_a)[3:6] * 0.5, atol=1e-6,
    )
    # SwiGLU rows swap [gate;value] -> [value;gate]; alpha 1 / rank 2 = 0.5.
    np.testing.assert_allclose(normalized[f"{b5}ff.net.0.proj.lora_B.weight"][:4], fc1_b[4:] * 0.5)
    np.testing.assert_allclose(normalized[f"{b5}ff.net.0.proj.lora_B.weight"][4:], fc1_b[:4] * 0.5)
    with pytest.raises(InvalidArgumentError):
        lora.normalize_state_dict({
            "diffusion_model.blocks.0.mlp.mystery.lora_A.weight": shared_a,
            "diffusion_model.blocks.0.mlp.mystery.lora_B.weight": stacked_b,
        }, {})
    with pytest.raises(InvalidArgumentError):
        lora.normalize_state_dict({"diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": shared_a}, {})
    with pytest.raises(InvalidArgumentError):
        lora.normalize_state_dict({
            "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": shared_a,
            "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": np.zeros((10, 2), dtype=np.float32),
        }, {})


def test_peft_layout_normalization_strips_default_and_folds_alpha() -> None:
    lora_a = np.ones((4, 6), dtype=np.float32)
    lora_b = np.ones((7, 4), dtype=np.float32)
    native = lora.normalize_state_dict(
        {
            "transformer_blocks.0.attn.to_q.lora_A.default.weight": lora_a,
            "transformer_blocks.0.attn.to_q.lora_B.default.weight": lora_b,
            "token_refiner.refiner_blocks.1.ff.net.2.lora_A.default.weight": lora_a,
            "token_refiner.refiner_blocks.1.ff.net.2.lora_B.default.weight": lora_b,
        },
        {"format": "pt", "alpha": "1"},
    )
    assert set(native) == {
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
        "transformer.token_refiner.refiner_blocks.1.ff.net.2.lora_A.weight",
        "transformer.token_refiner.refiner_blocks.1.ff.net.2.lora_B.weight",
    }
    np.testing.assert_allclose(native["transformer.transformer_blocks.0.attn.to_q.lora_B.weight"], lora_b * 0.25)
    # No alpha -> alpha == rank, weights untouched; already-prefixed keys stay.
    prefixed = lora.normalize_state_dict(
        {
            "transformer.transformer_blocks.3.attn.to_v.lora_A.weight": lora_a,
            "transformer.transformer_blocks.3.attn.to_v.lora_B.weight": lora_b,
        },
        {"format": "pt"},
    )
    np.testing.assert_array_equal(prefixed["transformer.transformer_blocks.3.attn.to_v.lora_B.weight"], lora_b)
    with pytest.raises(InvalidArgumentError):
        lora.normalize_state_dict({"lora_unet_blocks_0.lora_down.weight": lora_a, "lora_unet_blocks_0.lora_up.weight": lora_b}, {})


def test_model_compatibility_rules() -> None:
    record = LoraRecord(
        id="x", display_name="x", role="composable", category="style", workflows=("image",),
        source=LoraSource(repo="a/b", revision="r", filename="x.safetensors"),
    )
    check = lora.check_model_compatibility
    check(record=record, analysis={"targets": ["attention", "mlp"]}, workflow="image", pruned=True)
    check(record=record, analysis={"targets": ["attention", "adaln", "time_embedder"]}, workflow="image", pruned=False)
    with pytest.raises(InvalidArgumentError):
        check(record=record, analysis={"targets": ["attention"]}, workflow="video", pruned=False)
    for target in ("time_embedder", "adaln"):
        with pytest.raises(InvalidArgumentError):
            check(record=record, analysis={"targets": ["attention", target]}, workflow="image", pruned=True)
    with pytest.raises(InvalidArgumentError):
        check(record=record, analysis={"targets": ["other"]}, workflow="image", pruned=False)
