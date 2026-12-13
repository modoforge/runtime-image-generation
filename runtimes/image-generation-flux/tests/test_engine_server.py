"""Engine, weight translation, LoRA, and HTTP server tests for FLUX runtime."""

from __future__ import annotations

import json
import struct
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import modoforge_image_generation_flux_runtime.providers.components_common as common
from modoforge_image_generation_flux_runtime import manifest
from modoforge_image_generation_flux_runtime.commands import server as server_command
from modoforge_image_generation_flux_runtime.param import PARAMS
from modoforge_image_generation_flux_runtime.providers import get_flux_provider, weights
from modoforge_image_generation_flux_runtime.providers.boxes import parse_boxes
from modoforge_image_generation_flux_runtime.providers.canvas import (
    preset_canvas,
    resolve_canvas,
)
from modoforge_image_generation_flux_runtime.providers.components_flux2 import (
    Flux2KleinComponentStore,
)
from modoforge_image_generation_flux_runtime.providers.components_flux3 import (
    Flux3KleinComponentStore,
)
from modoforge_image_generation_flux_runtime.providers.lora import (
    LoraSelection,
    analyze_lora,
    classify_target,
    parse_lora_selections,
)
from modoforge_image_generation_flux_runtime.providers.request import FluxGenerationRequest
from modoforge_runtime_common.comfy_quant import WeightFiles
from modoforge_runtime_common.errors import InvalidArgumentError, MissingDependencyError
from modoforge_runtime_common.lora import LoraCatalog, LoraRecord, LoraSource
from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
from modoforge_runtime_server_common.image_generation.server import create_app
from modoforge_runtime_server_common.image_generation.service import EngineSession

STYLE = LoraRecord(
    id="my-style",
    display_name="My style",
    role="composable",
    category="style",
    workflows=manifest.WORKFLOWS,
    source=LoraSource(repo="org/repo", revision="abc", filename="style.safetensors"),
)
FLUX2_ONLY = LoraRecord(
    id="flux2-only",
    display_name="FLUX.2 4B only",
    role="composable",
    category="concept",
    workflows=(manifest.WORKFLOW_FLUX2_4B,),
    source=LoraSource(repo="org/repo", revision="abc", filename="f2.safetensors"),
)


class FakeStore:
    def __init__(self, catalog: LoraCatalog) -> None:
        self.catalog = catalog
        self.calls: list[tuple[str, object]] = []
        self.closed = 0

    def load_components(self, **kwargs) -> None:
        self.calls.append(("load_components", kwargs))

    def attach_loras(self, selections) -> None:
        self.calls.append(("loras", tuple(selections)))

    def plan_placement(self):
        self.calls.append(("plan", None))
        return {
            "memory_plan": "staged",
            "units": {"transformer": {"blocks": 8, "resident_blocks": 8}},
        }

    def warm(self) -> None:
        self.calls.append(("warm", None))

    def run(self, request):
        self.calls.append(("run", request))
        request.output.parent.mkdir(parents=True, exist_ok=True)
        request.output.write_bytes(b"png")
        return {
            "seed": request.seed if request.seed is not None else 7,
            "width": 1024,
            "height": 1024,
            "caption": None,
        }

    def close(self) -> None:
        self.closed += 1

    def calls_of(self, kind: str) -> list[object]:
        return [payload for event, payload in self.calls if event == kind]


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


def _write_lora(path: Path, names: tuple[str, ...]) -> None:
    _write_safetensors(path, {name: ("BF16", [2, 2], 8) for name in names})


def _catalog(
    root: Path,
    *downloaded: str,
    keys: tuple[str, ...] = (
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
    ),
) -> LoraCatalog:
    catalog = LoraCatalog(
        root=manifest.loras_dir(root),
        builtin=(STYLE, FLUX2_ONLY),
        categories=manifest.LORA_CATEGORIES,
        workflows=manifest.WORKFLOWS,
        analyze=analyze_lora,
        download=lambda record, target: None,
    )
    for lora_id in downloaded:
        record, _status = catalog.record(lora_id)
        _write_lora(catalog.file_path(record), keys)
        catalog.pull(lora_id)
    return catalog


def _engine(store: FakeStore, *, model: str, loras=(), **component_options: str):
    return get_flux_provider("flux").create_engine(
        model=model,
        component_options=component_options,
        device="cuda:0",
        memory_plan="staged",
        loras=loras,
        store=store,
    )


def test_canvas_presets_and_resolution() -> None:
    assert preset_canvas("16:9", "1K") == (768, 1360)
    assert preset_canvas("9:16", "2K") == (2720, 1536)
    for tier in manifest.RESOLUTION_TIERS:
        for ratio in manifest.ASPECT_RATIOS:
            height, width = preset_canvas(ratio, tier)
            assert height % 16 == 0 and width % 16 == 0
    assert resolve_canvas(
        height=None, width=None, aspect_ratio=None, resolution_tier=None, has_references=False,
    ) == (1024, 1024)
    assert resolve_canvas(
        height=None, width=None, aspect_ratio=None, resolution_tier="2K", has_references=True,
    ) is None
    assert resolve_canvas(
        height=None, width=None, aspect_ratio="3:2", resolution_tier="2K", has_references=True,
    ) == (1664, 2496)
    assert resolve_canvas(
        height=512, width=768, aspect_ratio=None, resolution_tier=None, has_references=False,
    ) == (512, 768)
    for bad in (
        {"height": 500, "width": 768},
        {"height": 512, "width": None},
        {"height": 512, "width": 768, "aspect_ratio": "1:1"},
        {"resolution_tier": "4K"},
    ):
        with pytest.raises(InvalidArgumentError):
            resolve_canvas(**{
                "height": None,
                "width": None,
                "aspect_ratio": None,
                "resolution_tier": None,
                "has_references": False,
                **bad,
            })
    with pytest.raises(InvalidArgumentError):
        preset_canvas("5:4", "1K")


def test_boxes_validation() -> None:
    layout = parse_boxes(
        [
            '{"id": "fox_1", "desc": "a red fox", "bbox": [0.2, 0.1, 0.9, 0.6]}',
            {"id": "En_Text_1", "desc": '"HELLO"', "bbox": [0, 0, 0.2, 1]},
        ],
        reference_count=0,
    )
    assert layout[0] == {"id": "fox_1", "desc": "a red fox", "bbox": [0.2, 0.1, 0.9, 0.6]}
    edit = parse_boxes(
        [
            {
                "id": "cup_1",
                "desc": "a cup",
                "from": "ref_image_0",
                "src_bbox": [0.1, 0.1, 0.5, 0.5],
                "tgt_bbox": [0.1, 0.5, 0.5, 0.9],
            },
            {
                "id": "lamp_1",
                "desc": "a lamp",
                "from": "target",
                "tgt_bbox": [0.1, 0.1, 0.5, 0.3],
            },
        ],
        reference_count=1,
    )
    assert edit[1]["src_bbox"] is None and edit[1]["from"] == "target"
    assert parse_boxes(None, reference_count=0) == ()
    assert parse_boxes([], reference_count=2) == ()
    for bad in (
        ["not json"],
        [{"id": "a", "desc": "d"}],
        [{"id": "a", "desc": "d", "bbox": [0, 0, 1]}],
        [{"id": "a", "desc": "d", "bbox": [0.5, 0, 0.2, 1]}],
        [{"id": "a", "desc": "d", "bbox": [0, 0, 1, 2]}],
        [{"id": "1a", "desc": "d", "bbox": [0, 0, 1, 1]}],
        [{"id": "a", "desc": " ", "bbox": [0, 0, 1, 1]}],
        [{"id": "a", "desc": "d", "bbox": [0, 0, 1, 1], "extra": 1}],
        [{"id": "a", "desc": "d", "bbox": [0, 0, 1, 1]}, {"id": "a", "desc": "d", "bbox": [0, 0, 1, 1]}],
        [
            {"id": "a", "desc": "d", "bbox": [0, 0, 1, 1]},
            {"id": "b", "desc": "d", "from": "target", "tgt_bbox": [0, 0, 1, 1]},
        ],
        [{"id": "a", "desc": "d", "from": "ref_image_3", "src_bbox": [0, 0, 1, 1]}],
        [{"id": "a", "desc": "d", "from": "target", "src_bbox": [0, 0, 1, 1], "tgt_bbox": [0, 0, 1, 1]}],
        [{"id": "a", "desc": "d", "from": "ref_image_0", "tgt_bbox": [0, 0, 1, 1]}],
        [{"id": "a", "desc": "d", "src_bbox": [0, 0, 1, 1]}],
        [{"id": f"b{index}", "desc": "d", "bbox": [0, 0, 1, 1]} for index in range(manifest.MAX_BOXES + 1)],
    ):
        with pytest.raises(InvalidArgumentError):
            parse_boxes(bad, reference_count=1)


def test_flux2_base_engine_preload_generate_and_guidance(
    models_root: Path, materialize_model_components, tmp_path: Path,
) -> None:
    options = {"text_encoder": "abliterated", "vae_decoder": "small"}
    components = materialize_model_components(models_root, "flux2-klein-base-4b", **options)
    assert components == {
        "transformer": "transformer-flux2-klein-base-4b-bf16",
        "text_encoder": "text_encoder-qwen3-4b-abliterated-bf16",
        "vae": "vae-flux2-small-decoder",
        "tokenizer": "tokenizer-flux2",
        "scheduler": "scheduler-flux2",
        "pipeline_index": "pipeline-index-flux2-klein-base",
    }
    store = FakeStore(_catalog(models_root, "my-style"))
    engine = _engine(
        store, model="flux2-klein-base-4b", loras=(LoraSelection("my-style", 0.8),), **options,
    )
    completed = {
        "model_precision": "bf16",
        "text_encoder": "abliterated",
        "text_encoder_precision": "bf16",
        "vae_decoder": "small",
        "prompt_enhancer": "off",
        "prompt_enhancer_precision": None,
    }
    assert engine.component_options == completed
    assert engine.components == components

    engine.preload()
    assert store.calls == [
        ("load_components", {
            "model": "flux2-klein-base-4b",
            "components": components,
            "device": "cuda:0",
            "memory_plan": "staged",
            "shared_gpu_memory": 0,
        }),
        ("loras", (LoraSelection("my-style", 0.8),)),
        ("plan", None),
    ]
    assert engine.placement == {
        "memory_plan": "staged",
        "units": {"transformer": {"blocks": 8, "resident_blocks": 8}},
    }

    engine.warm()
    assert store.calls_of("warm") == [None]

    output = tmp_path / "out" / "image.png"
    result = engine.generate(
        prompt="fox", output=output, aspect_ratio="3:2", resolution_tier="2K", seed=3,
    )
    request = store.calls_of("run")[-1]
    assert request.canvas == (1664, 2496)
    assert (request.num_inference_steps, request.guidance_scale) == (50, 4.0)
    assert result["output_path"] == str(output)
    assert result["seed"] == 3
    assert result["workflow"] == "flux2-klein-4b"
    assert result["provider"] == "flux"
    assert result["family"] == "flux2"
    assert result["model"] == "flux2-klein-base-4b"
    assert {key: result[key] for key in completed} == completed
    assert result["components"] == components
    assert result["loras"] == [{"id": "my-style", "scale": 0.8}]

    engine.generate(prompt="sign", output=output, num_inference_steps=25, guidance_scale=2.5)
    request = store.calls_of("run")[-1]
    assert (request.guidance_scale, request.num_inference_steps) == (2.5, 25)

    reference = tmp_path / "ref.png"
    reference.write_bytes(b"png")
    engine.generate(prompt="edit", output=output, references=(str(reference),))
    request = store.calls_of("run")[-1]
    assert request.references == (reference,) and request.canvas is None

    for bad in (
        {"negative_prompt": "x"},
        {"guidance_scale": 0.5},
        {"num_inference_steps": 0},
        {"seed": -1},
        {"loras": ("flux2-only",)},
        {"references": tuple(str(reference) for _ in range(11))},
        {"boxes": ({"id": "a", "desc": "d", "bbox": [0, 0, 1, 1]},)},
    ):
        with pytest.raises(InvalidArgumentError):
            engine.generate(prompt="x", output=output, **bad)

    engine.validate_generation_options(
        loras=({"id": "my-style", "scale": 0.5},), aspect_ratio="1:1",
    )
    engine.close()
    engine.close()
    assert store.closed == 1

    for unsupported in (
        {"prompt_enhancer": "official"},
        {"text_encoder_precision": "fp8"},
        {"model_precision": "int8"},
    ):
        with pytest.raises(InvalidArgumentError) as excinfo:
            _engine(store, model="flux2-klein-base-4b", **unsupported)
        assert excinfo.value.reason == "unsupported_component_option"


def test_flux2_distilled_engine_fixes_sampler(
    models_root: Path, materialize_model_components, tmp_path: Path,
) -> None:
    materialize_model_components(models_root, "flux2-klein-9b", text_encoder_precision="fp4")
    store = FakeStore(_catalog(models_root, "my-style"))
    engine = _engine(
        store,
        model="flux2-klein-9b",
        loras=(LoraSelection("my-style", 1.0),),
        text_encoder_precision="fp4",
    )
    engine.preload()
    assert store.calls_of("load_components")[0]["components"]["text_encoder"] == (
        "text_encoder-qwen3-8b-fp4"
    )
    output = tmp_path / "o.png"
    result = engine.generate(prompt="p", output=output)
    assert result["num_inference_steps"] == 4
    assert result["guidance_scale"] is None
    assert result["workflow"] == "flux2-klein-9b"

    explicit = engine.generate(prompt="p", output=output, num_inference_steps=4, guidance_scale=1.0)
    assert explicit["num_inference_steps"] == 4
    assert explicit["guidance_scale"] is None

    for bad in ({"num_inference_steps": 8}, {"negative_prompt": "x"}, {"guidance_scale": 3.0}):
        with pytest.raises(InvalidArgumentError):
            engine.generate(prompt="p", output=output, **bad)


def test_flux3_engines_contracts(
    models_root: Path, materialize_model_components, tmp_path: Path,
) -> None:
    enhanced = {"text_encoder": "abliterated", "prompt_enhancer": "abliterated"}
    components = materialize_model_components(models_root, "flux3-klein", **enhanced)
    base_options = {"model_precision": "int8", "text_encoder_precision": "int8"}
    materialize_model_components(models_root, "flux3-klein-base", **base_options)
    output = tmp_path / "o.png"
    reference = tmp_path / "ref.png"
    reference.write_bytes(b"png")
    layout = ({"id": "fox_1", "desc": "a fox", "bbox": [0.1, 0.1, 0.9, 0.9]},)
    edit_boxes = (
        {
            "id": "cup_1",
            "desc": "a cup",
            "from": "ref_image_0",
            "src_bbox": [0, 0, 0.5, 0.5],
            "tgt_bbox": [0.5, 0.5, 1, 1],
        },
    )

    store = FakeStore(_catalog(models_root, "my-style"))
    distilled = _engine(
        store, model="flux3-klein", loras=(LoraSelection("my-style", 1.0),), **enhanced,
    )
    distilled.preload()
    assert components == {
        "transformer": "transformer-flux3-klein-bf16",
        "text_encoder": "text_encoder-qwen3vl-4b-abliterated-bf16",
        "vae": "vae-flux3",
        "prompt_upsampler": "prompt_upsampler-flux3-pup-abliterated-bf16",
        "pipeline_index": "pipeline-index-flux3-klein",
    }
    assert store.calls_of("load_components")[0] == {
        "model": "flux3-klein",
        "components": components,
        "device": "cuda:0",
        "memory_plan": "staged",
        "shared_gpu_memory": 0,
    }
    result = distilled.generate(prompt="p", output=output, boxes=layout)
    request = store.calls_of("run")[-1]
    assert result["num_inference_steps"] == 16
    assert result["guidance_scale"] is None
    assert result["workflow"] == "flux3-klein"
    assert result["family"] == "flux3"
    assert (result["prompt_enhancer"], result["prompt_enhancer_precision"]) == (
        "abliterated", "bf16",
    )
    assert request.boxes == layout and result["boxes"] == list(layout)

    distilled.generate(
        prompt="p",
        output=output,
        num_inference_steps=4,
        references=(str(reference),),
        boxes=edit_boxes,
    )
    assert store.calls_of("run")[-1].num_inference_steps == 4

    for bad in (
        {"num_inference_steps": 3},
        {"num_inference_steps": 17},
        {"negative_prompt": "x"},
        {"guidance_scale": 3.5},
        {"boxes": edit_boxes},
    ):
        with pytest.raises(InvalidArgumentError):
            distilled.generate(prompt="p", output=output, **bad)

    plain = _engine(
        FakeStore(_catalog(models_root)), model="flux3-klein", text_encoder="abliterated",
    )
    plain.preload()
    plain_result = plain.generate(prompt="p", output=output)
    assert plain_result["num_inference_steps"] == 16 and plain_result["guidance_scale"] is None
    with pytest.raises(InvalidArgumentError) as excinfo:
        plain.generate(prompt="p", output=output, boxes=layout)
    assert excinfo.value.reason == "boxes_need_prompt_enhancer"

    base_store = FakeStore(_catalog(models_root, "my-style"))
    with pytest.raises(MissingDependencyError, match="--component prompt_upsampler-flux3-pup-w4a8"):
        _engine(
            base_store,
            model="flux3-klein-base",
            **base_options,
            prompt_enhancer="official",
            prompt_enhancer_precision="w4a8",
        ).preload()
    base = _engine(base_store, model="flux3-klein-base", **base_options)
    base.preload()
    result = base.generate(prompt="p", output=output, negative_prompt="blurry")
    request = base_store.calls_of("run")[-1]
    assert (result["num_inference_steps"], result["guidance_scale"], request.negative_prompt) == (
        50, 3.5, "blurry",
    )
    override_result = base.generate(prompt="p", output=output, num_inference_steps=30, guidance_scale=2.0)
    override_req = base_store.calls_of("run")[-1]
    assert (
        override_result["num_inference_steps"],
        override_result["guidance_scale"],
        override_req.num_inference_steps,
        override_req.guidance_scale,
    ) == (30, 2.0, 30, 2.0)
    for bad in (
        {"guidance_scale": 0.9},
        {"negative_prompt": "x", "guidance_scale": 1.0},
        {"num_inference_steps": 0},
    ):
        with pytest.raises(InvalidArgumentError):
            base.generate(prompt="p", output=output, **bad)

    quantized = _engine(
        base_store, model="flux3-klein-base", loras=(LoraSelection("my-style", 1.0),), **base_options,
    )
    quantized.preload()
    assert base_store.calls_of("loras")[-1] == (LoraSelection("my-style", 1.0),)


def test_engine_rejects_missing_components_and_incompatible_loras(
    models_root: Path, materialize_model_components,
) -> None:
    store = FakeStore(_catalog(models_root, "my-style", "flux2-only"))
    with pytest.raises(MissingDependencyError) as missing:
        _engine(store, model="flux2-klein-4b").preload()
    assert missing.value.reason == "model_not_downloaded"

    materialize_model_components(models_root, "flux2-klein-4b")
    materialize_model_components(models_root, "flux2-klein-9b")
    with pytest.raises(MissingDependencyError, match="--component text_encoder-qwen3-4b-fp4"):
        _engine(store, model="flux2-klein-4b", text_encoder_precision="fp4").preload()
    with pytest.raises(MissingDependencyError):
        _engine(
            FakeStore(_catalog(models_root / "empty")),
            model="flux2-klein-4b",
            loras=(LoraSelection("my-style", 1.0),),
        ).preload()
    _engine(store, model="flux2-klein-4b", loras=(LoraSelection("flux2-only", 1.0),)).preload()
    with pytest.raises(InvalidArgumentError) as excinfo:
        _engine(store, model="flux2-klein-9b", loras=(LoraSelection("flux2-only", 1.0),)).preload()
    assert excinfo.value.reason == "lora_workflow_mismatch"

    text_encoder_store = FakeStore(_catalog(
        models_root / "te",
        "my-style",
        keys=(
            "text_encoder.layers.0.q_proj.lora_A.weight",
            "text_encoder.layers.0.q_proj.lora_B.weight",
        ),
    ))
    with pytest.raises(InvalidArgumentError):
        _engine(
            text_encoder_store, model="flux2-klein-4b", loras=(LoraSelection("my-style", 1.0),),
        ).preload()
    for given_store in (store, None):
        with pytest.raises(InvalidArgumentError) as unknown:
            get_flux_provider("flux").create_engine(
                model="flux2-klein-4b-bf16",
                component_options={},
                device="cuda:0",
                memory_plan="auto",
                store=given_store,
            )
        assert unknown.value.reason == "unsupported_model"
    with pytest.raises(InvalidArgumentError):
        get_flux_provider("flux2-klein")


def test_provider_creates_store_by_family() -> None:
    provider = get_flux_provider("flux")
    assert type(provider.create_store("flux2-klein-9b")) is Flux2KleinComponentStore
    assert type(provider.create_store("flux3-klein-base")) is Flux3KleinComponentStore


def test_flux3_bfl_key_translation_and_block_order() -> None:
    translate = weights.translate_flux3_transformer
    assert translate("content_mode_blocks.image.2.q_proj.weight") == (
        "mode_blocks.image.2.attn.to_q.weight",
    )
    assert translate("single_blocks.5.qkv") == (
        "single_transformer_blocks.5.attn.to_q",
        "single_transformer_blocks.5.attn.to_k",
        "single_transformer_blocks.5.attn.to_v",
    )
    assert translate("txt_mode_blocks.1.qkv.weight")[2] == "txt_mode_blocks.1.attn.to_v.weight"
    assert translate("content_mode_blocks.image_cond.0.attn_out") == (
        "mode_blocks.image_cond.0.attn.to_out.0",
    )
    assert translate("txt_mode_blocks.4.norm.key_norm.scale") == (
        "txt_mode_blocks.4.attn.norm_k.weight",
    )
    assert translate("single_blocks.27.mlp_in.weight") == (
        "single_transformer_blocks.27.ff.linear_in.weight",
    )
    assert translate("single_blocks.3.mlp_out") == ("single_transformer_blocks.3.ff.linear_out",)
    assert translate("emb_in.image_cond.weight") == ("x_embedders.image_cond.weight",)
    assert translate("txt_in.weight") == ("context_embedder.weight",)
    assert translate("early_stream_modulations.txt.lin.weight") == (
        "early_stream_modulations.txt.linear.weight",
    )
    assert translate("single_stream_modulations.image.lin") == (
        "single_stream_modulations.image.linear",
    )
    assert translate("time_in.in_layer.weight") == ("timestep_embedder.linear_1.weight",)
    assert translate("ref_time_in.out_layer.weight") == ("target_timestep_embedder.linear_2.weight",)
    assert translate("final_layer.image.linear.weight") == ("proj_out.weight",)
    assert translate("final_layer.image.adaLN_modulation.1.weight") == ("norm_out.linear.weight",)
    assert translate("repa_projectors.0.weight") == ()
    assert weights.reorder_flux3_transformer(
        "final_layer.image.adaLN_modulation.1.weight", rows=6144,
    ) == ((3072, 6144), (0, 3072))
    assert weights.reorder_flux3_transformer(
        "final_layer.image.adaLN_modulation.1", rows=6144,
    ) == ((3072, 6144), (0, 3072))
    assert weights.reorder_flux3_transformer("single_blocks.0.mlp_in.weight", rows=6144) is None

    index = {
        "txt_mode_blocks.1.attn.to_q.weight": 1,
        "mode_blocks.image.0.ff.linear_in.weight": 5,
        "mode_blocks.image_cond.4.attn.norm_q.weight": 14,
        "single_transformer_blocks.0.attn.to_k.weight": 15,
        "single_transformer_blocks.27.ff.linear_out.weight": 42,
        "proj_out.weight": None,
        "x_embedders.image.weight": None,
    }
    for key, expected in index.items():
        assert weights.flux3_block_index(key, num_layers=5) == expected, key
    assert weights.flux2_block_index("transformer_blocks.4.attn.to_q.weight", num_layers=5) == 4
    assert weights.flux2_block_index(
        "single_transformer_blocks.19.attn.to_out.weight", num_layers=5,
    ) == 24
    assert weights.flux2_block_index("norm_out.linear.weight", num_layers=5) is None


def test_text_encoder_translation_truncates_and_counts_bytes(tmp_path: Path) -> None:
    translate = weights.translate_text_encoder
    assert translate("model.layers.27.self_attn.q_proj.weight", keep_layers=28) == (
        "layers.27.self_attn.q_proj.weight",
    )
    assert translate("model.layers.28.self_attn.q_proj.weight", keep_layers=28) == ()
    assert translate("model.layers.3.mlp.gate_proj", keep_layers=28) == ("layers.3.mlp.gate_proj",)
    assert translate("model.embed_tokens.weight", keep_layers=28) == ("embed_tokens.weight",)
    assert translate("model.norm.weight", keep_layers=28) == ("norm.weight",)
    assert translate("lm_head.weight", keep_layers=28) == ()
    assert translate("model.language_model.layers.32.mlp.up_proj.weight", keep_layers=33) == (
        "layers.32.mlp.up_proj.weight",
    )
    assert translate("model.language_model.layers.33.mlp.up_proj.weight", keep_layers=33) == ()
    assert translate("model.language_model.embed_tokens.weight", keep_layers=33) == (
        "embed_tokens.weight",
    )
    assert translate("model.visual.blocks.0.attn.qkv.weight", keep_layers=33) == ()
    assert weights.text_layer_index("layers.12.self_attn.k_proj.weight") == 12
    assert weights.text_layer_index("embed_tokens.weight") is None
    assert weights.translate_upsampler(
        "model.language_model.layers.0.self_attn.q_proj.weight",
    ) == ("model.language_model.layers.0.self_attn.q_proj.weight",)
    assert weights.translate_upsampler("lm_head.weight") == ("lm_head.weight",)
    assert weights.translate_upsampler("mtp.layers.0.weight") == ()

    first = tmp_path / "model-00001-of-00002.safetensors"
    second = tmp_path / "model-00002-of-00002.safetensors"
    _write_safetensors(first, {
        "model.embed_tokens.weight": ("BF16", [4, 2], 16),
        "model.layers.0.self_attn.q_proj.weight": ("BF16", [2, 2], 8),
        "model.layers.1.self_attn.q_proj.weight": ("BF16", [2, 2], 8),
        "lm_head.weight": ("BF16", [4, 2], 16),
    })
    _write_safetensors(second, {
        "model.layers.2.self_attn.q_proj.weight": ("BF16", [2, 2], 8),
        "model.layers.3.self_attn.q_proj.weight": ("BF16", [2, 2], 8),
        "model.norm.weight": ("BF16", [2], 4),
    })
    header = WeightFiles((first, second)).header
    assert sum(end - start for start, end in (entry["data_offsets"] for entry in header.values())) == 68
    for keep_layers, expected in ((2, 16 + 8 + 8 + 4), (4, 16 + 4 * 8 + 4)):
        layout = weights.translated_layout(
            header, partial(translate, keep_layers=keep_layers), weights.text_layer_index,
        )
        assert (layout.blocks, layout.total_bytes) == (keep_layers, expected)


def test_store_registers_its_block_stacks_as_units_in_pipeline_order(
    models_root: Path, materialize_model_components, monkeypatch: pytest.MonkeyPatch,
) -> None:
    components = materialize_model_components(models_root, "flux2-klein-9b")
    loads: list[dict] = []
    events: list[tuple] = []

    class FakeResidency:
        environment = SimpleNamespace(device_bytes=6 * 1024**3)
        vae_shortfall = 0

        def __init__(self, *, device: str, plan: str, shared_gpu_memory: int) -> None:
            events.append(("residency", device, plan, shared_gpu_memory))

        def add(self, name, module, *, demand, activation_bytes, declaration) -> None:
            events.append(("add", name, module, demand, activation_bytes, declaration["memory_plans"]))

        def shortfall(self, name) -> int:
            return self.vae_shortfall if name == "vae" else 0

        def activate(self, name) -> None:
            events.append(("activate", name))

    def fake_load_transformer(paths, config_dir, **kwargs):
        loads.append({"kind": "transformer", "paths": paths, "config_dir": config_dir, **kwargs})
        return "transformer"

    def fake_load_text_encoder(paths, config_dir, **kwargs):
        loads.append({"kind": "text_encoder", **kwargs})
        return "text_encoder"

    vae = SimpleNamespace(block_streamer=SimpleNamespace(fixed_bytes=1024**3))
    monkeypatch.setattr(common, "PhaseResidency", FakeResidency)
    monkeypatch.setattr(common, "load_transformer", fake_load_transformer)
    monkeypatch.setattr(common, "load_text_encoder", fake_load_text_encoder)
    monkeypatch.setattr(common, "stream_diffusers_model", lambda *_args, **_kwargs: vae)
    monkeypatch.setattr(
        common.FluxComponentStore,
        "_import",
        staticmethod(lambda _name: SimpleNamespace(AutoencoderKLFlux2=None)),
    )

    store = get_flux_provider("flux").create_store("flux2-klein-9b")
    store.begin(
        model="flux2-klein-9b",
        components=components,
        device="cuda:0",
        memory_plan="streamed",
        shared_gpu_memory=1024**3,
    )
    assert store.kernel_info is None and store.warnings == []
    assert (store.family, store.workflow, store.distilled) == ("flux2", "flux2-klein-9b", True)

    store.add_pipeline_units(dtype="bf16", vae_dtype="bf16")
    encoder_load, transformer_load = loads
    directory = models_root / "components" / "transformer-flux2-klein-9b-bf16"
    assert transformer_load == {
        "kind": "transformer",
        "config_dir": directory,
        "family": "flux2",
        "device": "cuda:0",
        "dtype": "bf16",
        "paths": tuple(
            directory / f"diffusion_pytorch_model-0000{index}-of-00002.safetensors"
            for index in (1, 2)
        ),
    }
    assert encoder_load["model_type"] == "qwen3" and encoder_load["keep_layers"] == 28

    megapixel = 1024 * 1024
    stack, whole = ("resident", "staged", "streamed"), ("resident", "staged")
    assert events == [
        ("residency", "cuda:0", "streamed", 1024**3),
        ("add", "text_encoder", "text_encoder", "yield", 1024**3, stack),
        ("add", "transformer", "transformer", "claim", 1700 * megapixel, stack),
        ("add", "vae", vae, "whole", 4400 * megapixel, whole),
    ]
    assert vae.use_tiling is False

    assert store.size_request(4 * megapixel, (), FakeResidency.environment) == {
        "text_encoder": 1024**3,
        "transformer": 1700 * 4 * megapixel,
        "vae": 4400 * megapixel,
    }
    assert (vae.use_tiling, vae.tile_sample_min_size, vae.tile_latent_min_size) == (True, 1024, 128)

    assert store.size_request(megapixel, (megapixel // 4, 9 * megapixel), FakeResidency.environment) == {
        "text_encoder": 1024**3,
        "transformer": 1700 * (megapixel + megapixel // 4 + megapixel),
        "vae": 4400 * megapixel,
    }
    assert vae.use_tiling is False

    FakeResidency.vae_shortfall = 2 * 1024**3
    assert store.size_request(megapixel, (), FakeResidency.environment)["vae"] == 4400 * megapixel // 4
    assert (vae.use_tiling, vae.tile_sample_min_size) == (True, 512)

    store.warm()
    assert events[-1] == ("activate", "transformer")


def test_a_request_run_again_after_running_out_of_memory_starts_from_the_same_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[object] = []

    class FakeGenerator:
        def __init__(self, device: str) -> None:
            pass

        def manual_seed(self, seed: int) -> None:
            events.append(seed)

    class FakeResidency:
        def __init__(self) -> None:
            self.warnings: list[str] = []

        def run(self, _estimate, attempt):
            attempt()
            return attempt()

    image = SimpleNamespace(
        width=1024,
        height=768,
        mode="RGB",
        save=lambda target: Path(target).write_bytes(b"image"),
    )
    monkeypatch.setattr(
        common.FluxComponentStore,
        "_import",
        staticmethod(lambda _name: SimpleNamespace(Generator=FakeGenerator)),
    )
    for idx, (store_class, workflow, result) in enumerate((
        (Flux2KleinComponentStore, "flux2-klein-9b", SimpleNamespace(images=[image])),
        (Flux3KleinComponentStore, "flux3-klein", [image]),
    )):
        events.clear()
        out_path = tmp_path / f"fox-{idx}.png"
        request = FluxGenerationRequest(
            prompt="a fox",
            output=out_path,
            workflow=workflow,
            canvas=(768, 1024),
            seed=7,
            num_inference_steps=4,
            guidance_scale=None,
        )
        store = store_class(models_root=tmp_path, catalog=None)
        store.residency, store.distilled = FakeResidency(), True
        store.pipeline = lambda result=result, **_kwargs: events.append("pipeline") or result
        outcome = store.run(request)
        assert (outcome["seed"], outcome["width"], outcome["height"]) == (7, 1024, 768)
        assert events == [7, 7, "pipeline", 7, "pipeline"]
        assert out_path.read_bytes() == b"image"


def test_lora_selection_and_target_classification() -> None:
    assert parse_lora_selections(("a", "b:0.5", {"id": "c", "scale": 2})) == (
        LoraSelection("a", 1.0),
        LoraSelection("b", 0.5),
        LoraSelection("c", 2.0),
    )
    for bad in (
        ("a", "a"),
        ("x:nope",),
        (":1",),
        ({"id": "a", "scale": "1"},),
        tuple(f"l{i}" for i in range(5)),
    ):
        with pytest.raises(InvalidArgumentError):
            parse_lora_selections(bad)
    assert classify_target("transformer.transformer_blocks.3.attn.to_q") == "attention"
    assert classify_target("transformer.single_transformer_blocks.3.attn.to_qkv") == "attention"
    assert classify_target("diffusion_model.double_blocks.3.img_mlp.0") == "mlp"
    assert classify_target("diffusion_model.single_blocks.3.linear1") == "mlp"
    assert classify_target("transformer.transformer_blocks.3.ff.net.0.proj") == "mlp"
    assert classify_target("lora_unet_double_blocks_3_img_attn_qkv") == "attention"
    assert classify_target("transformer.x_embedder") == "embedder"
    assert classify_target("transformer.time_guidance_embed.linear_1") == "embedder"
    assert classify_target("text_encoder.layers.0.q_proj") == "text_encoder"
    assert classify_target("lora_te1_layers_0_q_proj") == "text_encoder"
    assert classify_target("transformer.something_else") == "other"
    analysis = analyze_lora({
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": {
            "dtype": "BF16", "shape": [16, 3072], "data_offsets": [0, 8],
        },
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": {
            "dtype": "BF16", "shape": [3072, 16], "data_offsets": [8, 16],
        },
        "transformer.single_transformer_blocks.2.proj_mlp.lora_A.weight": {
            "dtype": "BF16", "shape": [16, 3072], "data_offsets": [16, 24],
        },
    })
    assert analysis.rank == 16
    assert analysis.key_count == 3
    assert analysis.details["block_count"] == 2
    assert analysis.targets == ("attention", "mlp")


def test_server_load_options_merge_and_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_command, "resolve_device", lambda value: value)
    assert server_command.LOAD_OPTION_KEYS == (
        "device", "memory_plan", "shared_gpu_memory", *manifest.COMPONENT_OPTION_KEYS, "loras",
    )
    unset = dict.fromkeys(manifest.COMPONENT_OPTION_KEYS)
    resolved = server_command.resolve_load_options(
        {
            "memory_plan": "streamed",
            "shared_gpu_memory": "6G",
            "loras": ["my-style:0.6"],
            "prompt_enhancer_precision": "w4a8",
        },
        device="cuda",
        memory_plan="auto",
        shared_gpu_memory="512M",
        component_options={**unset, "model_precision": "int8", "prompt_enhancer": "official"},
        loras=(),
    )
    assert resolved["memory_plan"] == "streamed"
    assert resolved["shared_gpu_memory"] == 6 * 1024**3
    assert resolved["component_options"] == {
        **unset,
        "model_precision": "int8",
        "prompt_enhancer": "official",
        "prompt_enhancer_precision": "w4a8",
    }
    assert resolved["loras"] == (LoraSelection("my-style", 0.6),)
    for bad in (
        {"memory_plan": "nope"},
        {"unknown": 1},
        {"loras": "x"},
        {"device": 3},
        {"shared_gpu_memory": 6},
    ):
        with pytest.raises(server_command.InvalidRequestError):
            server_command.resolve_load_options(
                bad,
                device="cuda",
                memory_plan="auto",
                shared_gpu_memory=None,
                component_options=unset,
                loras=(),
            )


def test_http_generation_uses_preloaded_engine(
    models_root: Path, materialize_model_components, wait_generation, tmp_path: Path,
) -> None:
    options = {"text_encoder": "abliterated", "prompt_enhancer": "abliterated"}
    materialize_model_components(models_root, "flux3-klein-base", **options)
    store = FakeStore(_catalog(models_root, "my-style"))
    engine = _engine(
        store, model="flux3-klein-base", loras=(LoraSelection("my-style", 1.0),), **options,
    )
    engine.preload()
    session = EngineSession(provider_name="flux", model=engine.model, engine=engine, params=PARAMS)
    service = session.create_service()
    reference = tmp_path / "ref.png"
    reference.write_bytes(b"png")
    output = tmp_path / "out.png"
    boxes = [{
        "id": "cup_1",
        "desc": "a cup",
        "from": "ref_image_0",
        "src_bbox": [0, 0, 0.5, 0.5],
        "tgt_bbox": [0.5, 0.5, 1, 1],
    }]
    with TestClient(
        create_app(
            service,
            runtime="image-generation-flux",
            requested_device="cuda:0",
            resolved_device="cuda:0",
            auth_token="secret",
            state_file=tmp_path / "state.json",
            endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8765},
            parent_pid=0,
            lifecycle=ServerLifecycle(
                shutdown_hooks=(service.begin_shutdown,),
                close_hooks=(service.close, session.close),
            ),
        )
    ) as client:
        headers = {"Authorization": "Bearer secret"}
        info = client.get("/v1/modoforge/runtime/model", headers=headers).json()
        accepted = client.post(
            "/v1/image/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "move the cup",
                "output_path": str(output),
                "images": [{"path": str(reference)}],
                "negative_prompt": "blurry",
                "seed": 11,
                "resolution_tier": "2K",
                "aspect_ratio": "4:3",
                "loras": [{"id": "my-style", "scale": 0.5}],
                "extra_body": {
                    "modoforge": {
                        "num_inference_steps": 30,
                        "guidance_scale": 4.0,
                        "boxes": boxes,
                    }
                },
            },
        )
        assert accepted.status_code == 202, accepted.text
        completed = wait_generation(client, accepted.json()["generation_id"], headers)
        missing_image = client.post(
            "/v1/image/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "x",
                "output_path": str(output),
                "images": [{"path": str(tmp_path / "nope.png")}],
            },
        )
        conflict = client.post(
            "/v1/image/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "x",
                "output_path": str(output),
                "height": 512,
                "width": 512,
                "aspect_ratio": "1:1",
            },
        )
        bad_boxes = client.post(
            "/v1/image/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "x",
                "output_path": str(output),
                "extra_body": {"modoforge": {"boxes": [{"id": "a"}]}},
            },
        )
        unknown_option = client.post(
            "/v1/image/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "x",
                "output_path": str(output),
                "extra_body": {"modoforge": {"true_cfg_scale": 2}},
            },
        )

    assert completed["status"] == "completed", completed
    assert info["served_provider_identities"] == ["image-generation:flux"]
    assert info["protocols"] == ["image-generation-v1"]
    request = store.calls_of("run")[-1]
    assert request.references == (reference,) and request.canvas == (1728, 2304)
    assert request.seed == 11 and request.loras == (LoraSelection("my-style", 0.5),)
    assert (request.num_inference_steps, request.guidance_scale, request.negative_prompt) == (
        30, 4.0, "blurry",
    )
    assert request.boxes == tuple(boxes)
    assert missing_image.status_code == 400 and "nope.png" in missing_image.text
    assert conflict.status_code == 422
    assert bad_boxes.status_code == 400 and "box 'a'" in bad_boxes.text
    assert unknown_option.status_code == 400 and "true_cfg_scale" in unknown_option.text
    assert output.read_bytes() == b"png"
    assert store.closed == 1
