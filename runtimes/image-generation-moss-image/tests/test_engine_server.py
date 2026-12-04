from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from modoforge_image_generation_moss_image_runtime import manifest
from modoforge_image_generation_moss_image_runtime.commands import (
    server as server_command,
)
from modoforge_image_generation_moss_image_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_image_generation_moss_image_runtime.param import PARAMS
from modoforge_image_generation_moss_image_runtime.providers import (
    get_moss_image_provider,
)
from modoforge_image_generation_moss_image_runtime.providers.canvas import (
    preset_canvas,
    resolve_canvas,
)
from modoforge_image_generation_moss_image_runtime.providers.layout import (
    compile_layout_draft,
    parse_layout_prompt,
    validate_compiled_layout,
)
from modoforge_image_generation_moss_image_runtime.providers.lora import (
    LoraSelection,
    analyze_lora,
    classify_target,
    to_diffusers_state_dict,
)
from modoforge_image_generation_moss_image_runtime.providers.prompt_enhancer import (
    build_messages,
    parse_enhancer_output,
)
from modoforge_image_generation_moss_image_runtime.providers.weights import (
    translate_text_encoder_key,
    translate_transformer_key,
)
from modoforge_image_generation_moss_image_runtime.runtime import RUNTIME
from modoforge_runtime_common.lora import LoraCatalog, LoraRecord, LoraSource
from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
from modoforge_runtime_server_common.image_generation.server import create_app
from modoforge_runtime_server_common.image_generation.service import EngineSession

STYLE = LoraRecord(
    id="my-style", display_name="My style", role="composable", category="style",
    workflows=("base", "sft"), source=LoraSource(repo="org/repo", revision="abc", filename="style.safetensors"),
)
SFT_ONLY = LoraRecord(
    id="sft-only", display_name="SFT only", role="composable", category="style",
    workflows=("sft",), source=LoraSource(repo="org/repo", revision="abc", filename="sft.safetensors"),
)
PEFT_KEYS = ("transformer.layers.0.proj.q.lora_A.weight", "transformer.layers.0.proj.q.lora_B.weight")
DRAFT = {
    "width": 1536, "height": 1024, "bbox_coord_space": "abs", "bbox_format": "xyxy",
    "summary": {"meta": ["product campaign"], "canvas": "single", "caption": "A warm studio campaign."},
    "items": [
        {"label": "object", "caption": "An ivory ceramic cup.", "bbox": [176, 224, 800, 864]},
        {"label": "text", "caption": "Large dark-green title.", "text": "把日常，过成诗。", "bbox": [928, 272, 1408, 448]},
    ],
}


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
        return {"memory_plan": "staged"}

    def warm(self) -> None:
        self.calls.append(("warm", None))

    def run(self, request):
        self.calls.append(("run", request))
        request.output.parent.mkdir(parents=True, exist_ok=True)
        request.output.write_bytes(b"png")
        height, width = request.canvas
        return {"seed": request.seed if request.seed is not None else 7, "width": width, "height": height, "caption": None}

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def models_root(tmp_path: Path) -> Path:
    root = tmp_path / "image_generation_moss_image"
    original = RUNTIME.models_root
    object.__setattr__(RUNTIME, "models_root", root)
    try:
        yield root
    finally:
        object.__setattr__(RUNTIME, "models_root", original)


def _download(root: Path, model: str = "moss-image-sft", **component_options: str) -> None:
    catalog = manifest.component_catalog(root)
    for component_id in catalog.select(model, component_options)[1].values():
        directory = catalog.directory(component_id)
        directory.mkdir(parents=True, exist_ok=True)
        for name in catalog.files(component_id):
            (directory / name).write_bytes(b"x")


def _write_safetensors(path: Path, names: tuple[str, ...]) -> None:
    header = {name: {"dtype": "BF16", "shape": [2, 2], "data_offsets": [index * 8, index * 8 + 8]} for index, name in enumerate(names)}
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * (8 * len(names)))


def _catalog(root: Path, *downloaded: str, keys: tuple[str, ...] = PEFT_KEYS) -> LoraCatalog:
    catalog = LoraCatalog(
        root=manifest.loras_dir(root), builtin=(STYLE, SFT_ONLY), categories=manifest.LORA_CATEGORIES,
        workflows=manifest.WORKFLOWS, analyze=analyze_lora, download=lambda record, target: None,
    )
    for lora_id in downloaded:
        record, _status = catalog.record(lora_id)
        _write_safetensors(catalog.file_path(record), keys)
        catalog.pull(lora_id)
    return catalog


def _engine(
    store: FakeStore, *, model: str = "moss-image-sft", loras=(), prompt_enhancer: str = "off", **component_options: str,
):
    return get_moss_image_provider("moss-image").create_engine(
        model=model, component_options=component_options, device="cuda:0", memory_plan="staged",
        prompt_enhancer=prompt_enhancer, loras=loras, store=store,
    )


def test_canvas_presets_and_limits() -> None:
    assert preset_canvas("1:1", "1M") == (1024, 1024)
    assert preset_canvas("16:9", "1M") == (768, 1360)
    for tier, budget in (("1M", 1024 * 1024), ("1.5M", 1536 * 1024), ("2M", 2048 * 1024)):
        for ratio in manifest.ASPECT_RATIOS:
            height, width = preset_canvas(ratio, tier)
            assert height % 16 == 0 and width % 16 == 0
            assert 0.9 <= (height * width) / budget <= 1.1
            assert manifest.MIN_CANVAS_PIXELS <= height * width <= manifest.MAX_CANVAS_PIXELS
    assert resolve_canvas(height=None, width=None, aspect_ratio=None, resolution_tier=None) == (1024, 1024)
    assert resolve_canvas(height=None, width=None, aspect_ratio="9:16", resolution_tier="2M") == preset_canvas("9:16", "2M")
    assert resolve_canvas(height=512, width=1024, aspect_ratio=None, resolution_tier=None) == (512, 1024)
    for bad in (
        {"height": 500, "width": 768},
        {"height": 512, "width": 768, "aspect_ratio": "1:1"},
        {"height": 256, "width": 256},
        {"height": 2048, "width": 2064},
        {"height": 512, "width": None},
    ):
        with pytest.raises(InvalidArgumentError):
            resolve_canvas(**{"height": None, "width": None, "aspect_ratio": None, "resolution_tier": None, **bad})
    with pytest.raises(InvalidArgumentError):
        preset_canvas("5:4", "1M")


def test_layout_draft_compiles_to_centered_yxyx() -> None:
    compiled = compile_layout_draft(DRAFT)
    assert compiled.canvas == (1024, 1536) and compiled.item_count == 2
    payload = json.loads(compiled.prompt)
    assert payload["bbox_coord_space"] == "abs_centralized" and payload["bbox_format"] == "yxyx"
    assert payload["items"][0]["bbox"] == [-288, -592, 352, 32]
    assert payload["items"][1]["text"] == "把日常，过成诗。"
    assert "width" not in payload and "\n" not in compiled.prompt
    assert validate_compiled_layout(payload).canvas is None
    assert parse_layout_prompt(compiled.prompt).prompt == compiled.prompt
    assert parse_layout_prompt("plain caption") is None and parse_layout_prompt('{"caption": "x"}') is None
    for mutate in (
        lambda draft: draft.update(width=1000),
        lambda draft: draft["items"][0].update(bbox=[0, 0, 2000, 10]),
        lambda draft: draft["items"][1].pop("text"),
        lambda draft: draft["items"][0].update(label="panel"),
        lambda draft: draft.update(extra=1),
        lambda draft: draft["items"].clear(),
    ):
        draft = json.loads(json.dumps(DRAFT))
        mutate(draft)
        with pytest.raises(InvalidArgumentError):
            compile_layout_draft(draft)
    with pytest.raises(InvalidArgumentError):
        validate_compiled_layout({**payload, "bbox_format": "xyxy"})


def test_engine_preload_generate_and_sampler_validation(models_root: Path, tmp_path: Path) -> None:
    _download(models_root)
    store = FakeStore(_catalog(models_root, "my-style"))
    engine = _engine(store, loras=(LoraSelection("my-style", 0.8),))
    engine.preload()
    assert store.calls[0][0] == "load_components" and store.calls[0][1]["model"] == "moss-image-sft"
    assert store.calls[0][1]["components"] == {
        "transformer": "transformer-sft-int8", "text_encoder": "text_encoder-qwen3.5-9b-int8",
        "tokenizer": "tokenizer", "vae": "vae", "scheduler": "scheduler",
    }
    assert store.calls[0][1]["prompt_enhancer"] == "off" and store.calls[0][1]["memory_plan"] == "staged"
    assert store.calls[1] == ("loras", (LoraSelection("my-style", 0.8),))
    output = tmp_path / "out" / "image.png"
    result = engine.generate(prompt="fox", output=output, aspect_ratio="3:2", resolution_tier="2M", seed=3)
    request = store.calls[-1][1]
    assert request.canvas == preset_canvas("3:2", "2M") and request.layout is False
    assert (request.num_inference_steps, request.guidance_scale, request.uncond_skip_layers) == (50, 3.0, (22,))
    assert request.slg_layers == () and request.slg_scale == 0.0 and request.negative_prompt == ""
    assert result["output_path"] == str(output) and result["seed"] == 3 and result["workflow"] == "sft"
    # The result names the weights that ran: the model, its completed options and the components behind them.
    assert {key: result[key] for key in ("model", *manifest.COMPONENT_OPTION_KEYS)} == {
        "model": "moss-image-sft", "model_precision": "int8", "text_encoder": "official",
        "text_encoder_precision": "int8",
    }
    assert result["components"] == store.calls[0][1]["components"]
    assert result["loras"] == [{"id": "my-style", "scale": 0.8}] and result["uncond_skip_layers"] == [22]
    engine.generate(
        prompt="sign", output=output, negative_prompt="blurry", num_inference_steps=30, guidance_scale=4.5,
        uncond_skip_layers="22, 24", slg_layers="26", slg_scale=3.0,
    )
    request = store.calls[-1][1]
    assert (request.guidance_scale, request.num_inference_steps, request.negative_prompt) == (4.5, 30, "blurry")
    assert request.uncond_skip_layers == (22, 24) and request.slg_layers == (26,) and request.slg_scale == 3.0
    engine.generate(prompt="plain", output=output, uncond_skip_layers="none", guidance_scale=1.0)
    request = store.calls[-1][1]
    assert request.uncond_skip_layers == () and request.guidance_scale == 1.0
    for bad in (
        {"negative_prompt": "x", "guidance_scale": 1.0},
        {"guidance_scale": -1.0},
        {"num_inference_steps": 0},
        {"uncond_skip_layers": "42"},
        {"uncond_skip_layers": "a"},
        {"slg_layers": "24"},
        {"slg_scale": 2.0},
        {"slg_scale": -1.0, "slg_layers": "24"},
        {"seed": -1},
        {"loras": ("sft-only",)},
        {"height": 500, "width": 512},
    ):
        with pytest.raises(InvalidArgumentError):
            engine.generate(prompt="x", output=output, **bad)
    with pytest.raises(InvalidArgumentError):
        engine.generate(prompt="", output=output)
    engine.validate_generation_options(loras=({"id": "my-style", "scale": 0.5},), aspect_ratio="1:1")
    engine.close()
    engine.close()
    assert store.closed == 1


def test_engine_layout_prompts(models_root: Path, tmp_path: Path) -> None:
    _download(models_root, "moss-image-base", model_precision="bf16", text_encoder_precision="bf16")
    store = FakeStore(_catalog(models_root))
    engine = _engine(store, model="moss-image-base", model_precision="bf16", text_encoder_precision="bf16")
    engine.preload()
    output = tmp_path / "o.png"
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(json.dumps(DRAFT, ensure_ascii=False), encoding="utf-8")
    result = engine.generate(prompt=None, output=output, layout=str(draft_path))
    request = store.calls[-1][1]
    assert request.layout is True and request.canvas == (1024, 1536) and result["layout"] is True
    assert json.loads(request.prompt)["bbox_format"] == "yxyx"
    engine.generate(prompt=None, output=output, layout=str(draft_path), height=1024, width=1536)
    for bad in (
        {"prompt": "also a prompt", "layout": str(draft_path)},
        {"prompt": None, "layout": str(draft_path), "height": 1024, "width": 1024},
        {"prompt": None, "layout": str(draft_path), "aspect_ratio": "1:1"},
        {"prompt": None, "layout": str(tmp_path / "missing.json")},
    ):
        with pytest.raises(InvalidArgumentError):
            engine.generate(output=output, **bad)
    compiled = json.loads(request.prompt)
    engine.generate(prompt=json.dumps(compiled), output=output, aspect_ratio="3:2")
    request = store.calls[-1][1]
    assert request.layout is True and request.canvas == preset_canvas("3:2", "1M")
    with pytest.raises(InvalidArgumentError):
        engine.generate(prompt=json.dumps({**compiled, "bbox_format": "xyxy"}), output=output)


def test_engine_rejects_missing_components_and_incompatible_loras(models_root: Path) -> None:
    store = FakeStore(_catalog(models_root, "my-style", "sft-only"))
    with pytest.raises(MissingDependencyError):
        _engine(store).preload()
    _download(models_root)
    _download(models_root, "moss-image-base")
    _download(models_root, text_encoder_precision="w4a8")
    with pytest.raises(MissingDependencyError):
        _engine(FakeStore(_catalog(models_root / "empty")), loras=(LoraSelection("my-style", 1.0),)).preload()
    with pytest.raises(InvalidArgumentError):
        _engine(store, model="moss-image-base", loras=(LoraSelection("sft-only", 1.0),)).preload()
    # Quantized components take LoRAs: comfy-kitchen weights stay as the PEFT base layer.
    _engine(store, loras=(LoraSelection("my-style", 1.0),), text_encoder_precision="w4a8").preload()
    assert store.calls[-3][1]["components"]["text_encoder"] == "text_encoder-qwen3.5-9b-w4a8"
    # Only the selected components count, and the error names the ones to pull.
    with pytest.raises(MissingDependencyError, match="models pull --component text_encoder-heretic-bf16`"):
        _engine(store, text_encoder="heretic", text_encoder_precision="bf16").preload()
    text_encoder_store = FakeStore(_catalog(
        models_root / "te", "my-style",
        keys=("text_encoder.layers.0.q_proj.lora_A.weight", "text_encoder.layers.0.q_proj.lora_B.weight"),
    ))
    with pytest.raises(InvalidArgumentError):
        _engine(text_encoder_store, loras=(LoraSelection("my-style", 1.0),)).preload()
    fused_store = FakeStore(_catalog(
        models_root / "fused", "my-style",
        keys=("diffusion_model.layers.0.proj.qkv.lora_down.weight", "diffusion_model.layers.0.proj.qkv.lora_up.weight"),
    ))
    with pytest.raises(InvalidArgumentError):
        _engine(fused_store, loras=(LoraSelection("my-style", 1.0),)).preload()


@pytest.mark.parametrize(("model", "component_options", "message"), [
    ("moss-image-pro", {}, "unknown model"),
    ("moss-image-sft", {"model_precision": "w4a8"}, r"no model_precision='w4a8'; available: \['int8', 'bf16'\]"),
    (
        "moss-image-base", {"text_encoder": "heretic", "text_encoder_precision": "w4a8"},
        "no text_encoder_precision='w4a8' with text_encoder='heretic'",
    ),
    ("moss-image-sft", {"text_encoder": "abliterated"}, "no text_encoder='abliterated'"),
])
def test_engine_rejects_component_options_the_model_does_not_offer(
    models_root: Path, model: str, component_options: dict, message: str,
) -> None:
    with pytest.raises(InvalidArgumentError, match=message):
        _engine(FakeStore(_catalog(models_root)), model=model, **component_options)


def test_lora_classification_and_conversion() -> None:
    assert classify_target("transformer.layers.3.proj.q") == "attention"
    assert classify_target("diffusion_model.layers.3.proj.ffn_up_gate") == "mlp"
    assert classify_target("layers.3.proj.qkv") == "attention"
    assert classify_target("transformer.text_embedder.blocks.0.qkv") == "embedder"
    assert classify_target("text_encoder.layers.0.q_proj") == "text_encoder"
    assert classify_target("transformer.something_else") == "other"
    analysis = analyze_lora({
        "transformer.layers.0.proj.q.lora_A.weight": {"shape": [16, 3072]},
        "transformer.layers.0.proj.q.lora_B.weight": {"shape": [3072, 16]},
        "transformer.layers.41.proj.ffn_down.lora_A.weight": {"shape": [16, 8192]},
        "transformer.layers.41.proj.ffn_down.lora_B.weight": {"shape": [3072, 16]},
    })
    assert analysis.format == "peft" and analysis.rank == 16 and analysis.targets == ("attention", "mlp")
    assert analysis.details == {"module_count": 2, "block_count": 2, "fused_qkv": False}
    weights, alphas = to_diffusers_state_dict({
        "diffusion_model.layers.0.proj.q.lora_down.weight": "A",
        "diffusion_model.layers.0.proj.q.lora_up.weight": "B",
        "diffusion_model.layers.0.proj.q.alpha": "a",
        "transformer.layers.1.proj.o.lora_A.default.weight": "A2",
        "transformer.layers.1.proj.o.lora_B.default.weight": "B2",
    })
    assert weights == {
        "transformer.layers.0.proj.q.lora_A.weight": "A", "transformer.layers.0.proj.q.lora_B.weight": "B",
        "transformer.layers.1.proj.o.lora_A.weight": "A2", "transformer.layers.1.proj.o.lora_B.weight": "B2",
    }
    assert alphas == {"transformer.layers.0.proj.q.alpha": "a"}
    for bad in (
        {"lora_unet_layers_0_proj_q.lora_down.weight": "A"},
        {"text_encoder.layers.0.q_proj.lora_A.weight": "A"},
        {"transformer.layers.0.proj.qkv.lora_A.weight": "A"},
        {"transformer.layers.0.proj.q.weird": "A"},
        {},
    ):
        with pytest.raises(InvalidArgumentError):
            to_diffusers_state_dict(bad)


def test_weight_key_translation() -> None:
    assert translate_transformer_key("layers.3.proj.qkv") == ("layers.3.proj.q", "layers.3.proj.k", "layers.3.proj.v")
    assert translate_transformer_key("layers.3.proj.ffn_down") == ("layers.3.proj.ffn_down",)
    assert translate_transformer_key("rope.bands") == ("rope.bands",)
    assert translate_text_encoder_key("model.language_model.layers.0.mlp.up_proj", target="model") == ("language_model.layers.0.mlp.up_proj",)
    assert translate_text_encoder_key("model.visual.blocks.0.attn.qkv", target="causal_lm") == ("model.visual.blocks.0.attn.qkv",)
    assert translate_text_encoder_key("language_model.norm.weight", target="causal_lm") == ("model.language_model.norm.weight",)
    assert translate_text_encoder_key("lm_head", target="model") == ()
    assert translate_text_encoder_key("lm_head.weight", target="causal_lm") == ("lm_head.weight",)
    assert translate_text_encoder_key("mtp.layers.0.mlp.up_proj", target="causal_lm") == ()
    with pytest.raises(ValueError):
        translate_text_encoder_key("decoder.layers.0", target="model")
    with pytest.raises(ValueError):
        translate_text_encoder_key("lm_head", target="nope")


def test_weight_layer_indexing() -> None:
    from modoforge_image_generation_moss_image_runtime.providers.weights import (
        text_encoder_layer_index,
        transformer_layer_index,
    )

    assert transformer_layer_index("layers.41.proj.qkv.weight") == 41
    assert transformer_layer_index("shared_block_modulation.weight") is None
    assert text_encoder_layer_index("model.language_model.layers.7.mlp.up_proj") == 7
    assert text_encoder_layer_index("language_model.layers.7.mlp.up_proj.weight") == 7
    assert text_encoder_layer_index("mtp.layers.0.mlp.up_proj.weight") is None
    assert text_encoder_layer_index("model.visual.blocks.0.attn.qkv.weight") is None
    assert text_encoder_layer_index("lm_head.weight") is None


def test_prompt_enhancer_messages_and_parsing() -> None:
    messages = build_messages("a cup")
    assert messages[0]["role"] == "system" and messages[1] == {"role": "user", "content": "a cup"}
    assert "caption only" in messages[0]["content"]
    assert parse_enhancer_output("<think>plan</think>\n\"A warm studio shot of a cup.\"") == "A warm studio shot of a cup."
    assert parse_enhancer_output("thinking...</think>Plain caption") == "Plain caption"
    with pytest.raises(ProviderExecutionError):
        parse_enhancer_output("<think>only</think>")


def test_a_request_run_again_after_running_out_of_memory_starts_from_the_same_noise(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    from modoforge_image_generation_moss_image_runtime.providers.components import MossImageComponentStore
    from modoforge_image_generation_moss_image_runtime.providers.request import MossImageGenerationRequest

    events: list[object] = []

    class FakeGenerator:
        def __init__(self, device: str) -> None:
            pass

        def manual_seed(self, seed: int) -> None:
            events.append(seed)

    class FakeResidency:
        warnings: list[str] = []

        def run(self, _estimate, attempt):
            attempt()  # the attempt that ran out of device memory
            return attempt()

    image = SimpleNamespace(width=1024, height=1024, save=lambda target: Path(target).write_bytes(b"image"))

    class FakePipeline:
        def encode_prompt(self, prompt, _length):
            return prompt, "mask"

        def __call__(self, **kwargs):
            events.append(("pipeline", kwargs["prompt_embeds"]))
            return SimpleNamespace(images="latents")

        def decode_latents(self, _latents, _kind):
            return [image]

    monkeypatch.setattr(MossImageComponentStore, "_import", staticmethod(lambda _name: SimpleNamespace(Generator=FakeGenerator)))
    store = MossImageComponentStore(models_root=tmp_path, catalog=None)
    store.residency, store.pipeline = FakeResidency(), FakePipeline()
    outcome = store.run(MossImageGenerationRequest(
        prompt="a fox", output=tmp_path / "fox.png", workflow="base", canvas=(1024, 1024), seed=7,
    ))
    assert (outcome["seed"], outcome["width"], outcome["caption"]) == (7, 1024, None)
    assert events == [7, ("pipeline", "a fox"), 7, ("pipeline", "a fox")]
    assert (tmp_path / "fox.png").read_bytes() == b"image"


def test_server_load_options_merge_and_validate(monkeypatch) -> None:
    monkeypatch.setattr(server_command, "resolve_device", lambda value: value)
    unset = dict.fromkeys(manifest.COMPONENT_OPTION_KEYS)
    resolved = server_command.resolve_load_options(
        {
            "memory_plan": "resident", "shared_gpu_memory": "6G", "loras": ["my-style:0.6"], "prompt_enhancer": "on",
            "text_encoder_precision": "w4a8",
        },
        device="cuda", memory_plan="auto", shared_gpu_memory="512M", prompt_enhancer="off",
        component_options={**unset, "model_precision": "bf16", "text_encoder_precision": "int8"}, loras=(),
    )
    assert resolved["memory_plan"] == "resident" and resolved["prompt_enhancer"] == "on"
    # The file wins over a flag; what neither sets is left to the model's tables.
    assert resolved["component_options"] == {
        "model_precision": "bf16", "text_encoder": None, "text_encoder_precision": "w4a8",
    }
    assert resolved["shared_gpu_memory"] == 6 * 1024**3
    assert resolved["loras"] == (LoraSelection("my-style", 0.6),)
    for bad in (
        {"memory_plan": "nope"}, {"prompt_enhancer": "staged"}, {"unknown": 1}, {"loras": "x"}, {"device": 3},
        {"shared_gpu_memory": 6},
    ):
        with pytest.raises(server_command.InvalidRequestError):
            server_command.resolve_load_options(
                bad, device="cuda", memory_plan="auto", shared_gpu_memory=None, prompt_enhancer="off",
                component_options=unset, loras=(),
            )


def _wait(client: TestClient, generation_id: str, headers: dict[str, str]) -> dict:
    payload: dict = {}
    for _ in range(200):
        payload = client.get(f"/v1/image/generations/{generation_id}", headers=headers).json()
        if payload["status"] in {"completed", "failed"}:
            return payload
        time.sleep(0.01)
    return payload


def test_http_generation_uses_preloaded_engine(models_root: Path, tmp_path: Path) -> None:
    _download(models_root)
    store = FakeStore(_catalog(models_root, "my-style"))
    engine = _engine(store, loras=(LoraSelection("my-style", 1.0),))
    engine.preload()
    session = EngineSession(provider_name="moss-image", model=engine.model, engine=engine, params=PARAMS)
    service = session.create_service()
    output = tmp_path / "out.png"
    compiled = compile_layout_draft(DRAFT).prompt
    with TestClient(
        create_app(
            service, runtime="image-generation-moss-image", requested_device="cuda:0", resolved_device="cuda:0",
            auth_token="secret", state_file=tmp_path / "state.json",
            endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8765}, parent_pid=0,
            lifecycle=ServerLifecycle(shutdown_hooks=(service.begin_shutdown,), close_hooks=(service.close, session.close)),
        )
    ) as client:
        headers = {"Authorization": "Bearer secret"}
        info = client.get("/v1/modoforge/runtime/model", headers=headers).json()
        accepted = client.post(
            "/v1/image/generations", headers=headers,
            json={
                "model": engine.model, "prompt": "a fox", "output_path": str(output),
                "negative_prompt": "blurry", "seed": 11, "aspect_ratio": "16:9", "resolution_tier": "2M",
                "loras": [{"id": "my-style", "scale": 0.5}],
                "extra_body": {"modoforge": {
                    "num_inference_steps": 30, "guidance_scale": 4.0, "uncond_skip_layers": "22,26",
                    "slg_layers": "24", "slg_scale": 2.0,
                }},
            },
        )
        assert accepted.status_code == 202, accepted.text
        completed = _wait(client, accepted.json()["generation_id"], headers)
        layout_accepted = client.post(
            "/v1/image/generations", headers=headers,
            json={"model": engine.model, "prompt": compiled, "output_path": str(output), "height": 1024, "width": 1536},
        )
        assert layout_accepted.status_code == 202, layout_accepted.text
        layout_done = _wait(client, layout_accepted.json()["generation_id"], headers)
        with_images = client.post(
            "/v1/image/generations", headers=headers,
            json={"model": engine.model, "prompt": "x", "output_path": str(output), "images": [{"path": str(tmp_path / "ref.png")}]},
        )
        bad_guidance = client.post(
            "/v1/image/generations", headers=headers,
            json={"model": engine.model, "prompt": "x", "output_path": str(output), "negative_prompt": "n", "extra_body": {"modoforge": {"guidance_scale": 1.0}}},
        )
        unknown_option = client.post(
            "/v1/image/generations", headers=headers,
            json={"model": engine.model, "prompt": "x", "output_path": str(output), "extra_body": {"modoforge": {"strength": 2}}},
        )
        bad_layers = client.post(
            "/v1/image/generations", headers=headers,
            json={"model": engine.model, "prompt": "x", "output_path": str(output), "extra_body": {"modoforge": {"uncond_skip_layers": [22]}}},
        )
    assert completed["status"] == "completed", completed
    assert layout_done["status"] == "completed", layout_done
    assert info["served_provider_identities"] == ["image-generation:moss-image"]
    assert info["protocols"] == ["image-generation-v1"]
    first, second = store.calls[-2][1], store.calls[-1][1]
    assert first.canvas == preset_canvas("16:9", "2M") and first.seed == 11 and first.loras == (LoraSelection("my-style", 0.5),)
    assert (first.num_inference_steps, first.guidance_scale, first.negative_prompt) == (30, 4.0, "blurry")
    assert first.uncond_skip_layers == (22, 26) and first.slg_layers == (24,) and first.slg_scale == 2.0
    assert second.layout is True and second.canvas == (1024, 1536) and json.loads(second.prompt)["bbox_format"] == "yxyx"
    assert with_images.status_code == 400
    assert bad_guidance.status_code == 400
    assert unknown_option.status_code == 400
    assert bad_layers.status_code == 400
    assert output.read_bytes() == b"png"
    assert store.closed == 1
